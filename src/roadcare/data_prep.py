"""Dataset validation, Pascal VOC XML conversion, perceptual deduplication, leakage guards, and audit visualizations for RDD2022."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from roadcare.config import (
    CLASSES,
    CLASS_NAMES,
    CODE_TO_ID,
    EXCLUDED_RDD_CODES,
    NAME_TO_ID,
    SUPPORTED_IMAGE_EXTS,
)

logger = logging.getLogger(__name__)


@dataclass
class SampleRecord:
    image_path: Path
    label_path: Path | None
    xml_path: Path | None
    country: str
    sha256: str
    dhash: str | None
    width: int
    height: int
    boxes: list[tuple[int, float, float, float, float]]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> str | None:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection.

    Returns None for low-variance / uniform-color frames so flat synthetic test fixtures
    are not erroneously collapsed as perceptual duplicates.
    """
    if image_bgr is None or image_bgr.ndim < 2:
        return None
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    if float(np.std(resized)) < 2.0:
        return None
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def infer_country_from_filename(filename: str) -> str:
    lower = filename.lower()
    if lower.startswith("japan_"):
        return "Japan"
    if lower.startswith("india_"):
        return "India"
    if lower.startswith("czech_"):
        return "Czech Republic"
    if lower.startswith("norway_"):
        return "Norway"
    if lower.startswith("united_states_"):
        return "United States"
    if lower.startswith("china_"):
        return "China"
    return "Unknown"


def _norm_box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0, a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1, bx2, by2 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0, b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] * a[3])
    area_b = max(0.0, b[2] * b[3])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _deduplicate_intra_image_boxes(
    boxes: list[tuple[int, float, float, float, float]],
    iou_thresh: float = 0.95,
) -> tuple[list[tuple[int, float, float, float, float]], int]:
    kept: list[tuple[int, float, float, float, float]] = []
    removed = 0
    for box in boxes:
        cid, cx, cy, nw, nh = box
        is_dup = any(
            k[0] == cid and _norm_box_iou((cx, cy, nw, nh), (k[1], k[2], k[3], k[4])) >= iou_thresh
            for k in kept
        )
        if is_dup:
            removed += 1
        else:
            kept.append(box)
    return kept, removed


def parse_voc_xml(
    xml_path: Path,
    img_width: int,
    img_height: int,
    min_box_area_ratio: float = 1e-5,
    max_aspect_ratio: float = 50.0,
) -> tuple[list[tuple[int, float, float, float, float]], Counter]:
    skipped: Counter = Counter()
    boxes: list[tuple[int, float, float, float, float]] = []
    try:
        tree = ET.parse(xml_path)
    except (ET.ParseError, OSError):
        skipped["malformed_xml_file"] += 1
        return boxes, skipped
    root = tree.getroot()

    size_node = root.find("size")
    if size_node is not None:
        w_node = size_node.find("width")
        h_node = size_node.find("height")
        if w_node is not None and h_node is not None and w_node.text and h_node.text:
            try:
                xml_w = int(float(w_node.text))
                xml_h = int(float(h_node.text))
                if xml_w > 0 and xml_h > 0:
                    img_width, img_height = xml_w, xml_h
            except ValueError:
                skipped["invalid_xml_size"] += 1

    if img_width <= 0 or img_height <= 0:
        skipped["invalid_image_dimensions"] += 1
        return boxes, skipped

    for obj in root.findall("object"):
        name_node = obj.find("name")
        bndbox = obj.find("bndbox")
        if name_node is None or bndbox is None or not name_node.text:
            skipped["malformed_object"] += 1
            continue

        raw_cls = name_node.text.strip()
        if raw_cls in CODE_TO_ID:
            cls_id = CODE_TO_ID[raw_cls]
        elif raw_cls in NAME_TO_ID:
            cls_id = NAME_TO_ID[raw_cls]
        elif raw_cls in EXCLUDED_RDD_CODES:
            skipped[f"excluded_code_{raw_cls}"] += 1
            continue
        else:
            skipped[f"unknown_class_{raw_cls}"] += 1
            continue

        try:
            xmin = float(bndbox.findtext("xmin", default="0"))
            ymin = float(bndbox.findtext("ymin", default="0"))
            xmax = float(bndbox.findtext("xmax", default="0"))
            ymax = float(bndbox.findtext("ymax", default="0"))
        except ValueError:
            skipped["non_numeric_bbox"] += 1
            continue

        if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
            skipped["non_numeric_bbox"] += 1
            continue

        if xmax <= xmin or ymax <= ymin:
            skipped["degenerate_box"] += 1
            continue

        xmin = max(0.0, min(float(img_width), xmin))
        xmax = max(0.0, min(float(img_width), xmax))
        ymin = max(0.0, min(float(img_height), ymin))
        ymax = max(0.0, min(float(img_height), ymax))

        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 1.0 or bh <= 1.0:
            skipped["degenerate_box"] += 1
            continue

        cx = (xmin + xmax) / (2.0 * img_width)
        cy = (ymin + ymax) / (2.0 * img_height)
        nw = bw / img_width
        nh = bh / img_height
        if (nw * nh) < min_box_area_ratio:
            skipped["tiny_degenerate_box"] += 1
            continue
        aspect = max(nw / max(nh, 1e-9), nh / max(nw, 1e-9))
        if aspect > max_aspect_ratio:
            skipped["extreme_aspect_box"] += 1
            continue
        boxes.append((cls_id, round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6)))

    deduped, dup_count = _deduplicate_intra_image_boxes(boxes)
    if dup_count > 0:
        skipped["duplicate_intra_image_box"] += dup_count
    return deduped, skipped


def parse_yolo_label(
    label_path: Path,
    min_box_area_ratio: float = 1e-5,
    max_aspect_ratio: float = 50.0,
) -> tuple[list[tuple[int, float, float, float, float]], Counter]:
    skipped: Counter = Counter()
    boxes: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        skipped["missing_label_file"] += 1
        return boxes, skipped

    content = label_path.read_text(encoding="utf-8").strip()
    if not content:
        return boxes, skipped

    for line in content.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            skipped["malformed_yolo_line"] += 1
            continue
        try:
            cls_id = int(parts[0])
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            skipped["non_numeric_yolo_line"] += 1
            continue

        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            skipped["non_numeric_yolo_line"] += 1
            continue
        if cls_id not in CLASSES:
            skipped[f"out_of_range_class_{cls_id}"] += 1
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            skipped["out_of_bounds_yolo_box"] += 1
            continue
        if w <= 0.002 or h <= 0.002 or (w * h) < min_box_area_ratio:
            skipped["tiny_degenerate_box"] += 1
            continue
        aspect = max(w / max(h, 1e-9), h / max(w, 1e-9))
        if aspect > max_aspect_ratio:
            skipped["extreme_aspect_box"] += 1
            continue
        boxes.append((cls_id, cx, cy, w, h))

    deduped, dup_count = _deduplicate_intra_image_boxes(boxes)
    if dup_count > 0:
        skipped["duplicate_intra_image_box"] += dup_count
    return deduped, skipped


def validate_image(image_path: Path) -> tuple[bool, int, int, str]:
    if not image_path.exists() or image_path.stat().st_size == 0:
        return False, 0, 0, "empty_or_missing"
    img = cv2.imread(str(image_path))
    if img is None or img.ndim < 2:
        return False, 0, 0, "unreadable_image"
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return False, w, h, "too_small"
    return True, w, h, "ok"


def write_yolo_label(label_path: Path, boxes: Iterable[tuple[int, float, float, float, float]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cls_id, cx, cy, w, h in boxes]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _stratification_key(rec: SampleRecord) -> str:
    if not rec.boxes:
        return f"{rec.country}__clean"
    # Prioritize rarest damage class present in the image for balanced splitting
    priority_order = [3, 2, 1, 0]
    present = {b[0] for b in rec.boxes}
    dominant = next((cid for cid in priority_order if cid in present), rec.boxes[0][0])
    return f"{rec.country}__cls{dominant}"


def _summarize_box_areas(areas: list[float]) -> dict[str, float | int]:
    if not areas:
        return {
            "count": 0,
            "min": 0.0,
            "p10": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p90": 0.0,
            "max": 0.0,
            "small_lt_1pct": 0,
            "medium_1_to_5pct": 0,
            "large_gt_5pct": 0,
        }
    arr = np.asarray(areas, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "p10": round(float(np.percentile(arr, 10)), 6),
        "median": round(float(np.median(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "max": round(float(np.max(arr)), 6),
        "small_lt_1pct": int(np.sum(arr < 0.01)),
        "medium_1_to_5pct": int(np.sum((arr >= 0.01) & (arr <= 0.05))),
        "large_gt_5pct": int(np.sum(arr > 0.05)),
    }


def plot_dataset_distributions(
    report: dict[str, object],
    box_areas_by_class: dict[str, list[float]],
    out_path: Path,
) -> Path:
    splits = report["splits"]  # type: ignore[assignment]
    split_names = [s for s in ("train", "val", "test") if s in splits]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=130)

    # Panel 1: Per-split class proportions (%)
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    colors = {"train": "#0284c7", "val": "#f59e0b", "test": "#16a34a"}
    for idx, sname in enumerate(split_names):
        dist = splits[sname]["class_distribution"]
        total_b = max(1, int(splits[sname]["num_boxes"]))
        pcts = [100.0 * float(dist.get(c, 0)) / total_b for c in CLASS_NAMES]
        axes[0].bar(x + (idx - 1) * width, pcts, width=width, label=sname.upper(), color=colors.get(sname, "#64748b"))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{CLASSES[i]['code']}\n{CLASS_NAMES[i].replace('_', ' ')}" for i in range(len(CLASS_NAMES))], fontsize=8)
    axes[0].set_ylabel("Share of Boxes (%)")
    axes[0].set_title("Class Balance Across Splits")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Country / domain image representation (%)
    all_countries = sorted({c for s in split_names for c in splits[s].get("country_distribution", {})})
    cx = np.arange(len(all_countries))
    for idx, sname in enumerate(split_names):
        cdist = splits[sname].get("country_distribution", {})
        total_i = max(1, int(splits[sname]["num_images"]))
        pcts = [100.0 * float(cdist.get(c, 0)) / total_i for c in all_countries]
        axes[1].bar(cx + (idx - 1) * width, pcts, width=width, label=sname.upper(), color=colors.get(sname, "#64748b"))
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels([c.replace(" ", "\n") for c in all_countries], fontsize=7.5)
    axes[1].set_ylabel("Share of Images (%)")
    axes[1].set_title("Country / Domain Coverage")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Normalized bounding-box area (%) distribution by class
    area_data = [
        [a * 100.0 for a in box_areas_by_class.get(cname, [])] or [0.0]
        for cname in CLASS_NAMES
    ]
    bp = axes[2].boxplot(
        area_data,
        tick_labels=[str(CLASSES[i]["code"]) for i in range(len(CLASS_NAMES))],
        patch_artist=True,
        showfliers=False,
    )
    box_colors = ["#38bdf8", "#facc15", "#fb923c", "#f87171"]
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[2].set_ylabel("Normalized BBox Area (% of Image)")
    axes[2].set_title("Bounding-Box Scale by Class")
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def build_oversampled_train_list(
    output_dir: Path,
    rare_class_ids: tuple[int, ...] = (3, 2),
    max_repeat: int = 3,
    list_filename: str = "train_balanced.txt",
) -> dict[str, object]:
    """Create an oversampled image-path manifest strictly from the train split.

    Never touches val or test splits. Repeats train images containing minority classes
    (e.g. D40 pothole, D20 alligator crack) up to `max_repeat` times to counter class imbalance.
    """
    train_img_dir = output_dir / "images" / "train"
    train_lbl_dir = output_dir / "labels" / "train"
    if not train_img_dir.exists():
        raise FileNotFoundError(f"Train image directory not found: {train_img_dir}")

    lines: list[str] = []
    class_counts_before: Counter = Counter()
    class_counts_after: Counter = Counter()
    repeated_images = 0

    for img_p in sorted(p for p in train_img_dir.iterdir() if p.is_file()):
        lbl_p = train_lbl_dir / f"{img_p.stem}.txt"
        boxes, _ = parse_yolo_label(lbl_p)
        cids = [b[0] for b in boxes]
        for cid in cids:
            class_counts_before[CLASS_NAMES[cid]] += 1

        repeat = 1
        if any(cid == 3 for cid in cids) and 3 in rare_class_ids:
            repeat = max(1, min(max_repeat, 3))
        elif any(cid == 2 for cid in cids) and 2 in rare_class_ids:
            repeat = max(1, min(max_repeat, 2))

        if repeat > 1:
            repeated_images += 1
        resolved = str(img_p.resolve())
        for _ in range(repeat):
            lines.append(resolved)
            for cid in cids:
                class_counts_after[CLASS_NAMES[cid]] += 1

    manifest_path = output_dir / list_filename
    manifest_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "manifest_path": str(manifest_path),
        "unique_train_images": len(list(p for p in train_img_dir.iterdir() if p.is_file())),
        "manifest_entries": len(lines),
        "oversampled_images": repeated_images,
        "max_repeat": max_repeat,
        "box_counts_before": {name: int(class_counts_before.get(name, 0)) for name in CLASS_NAMES},
        "box_counts_after": {name: int(class_counts_after.get(name, 0)) for name in CLASS_NAMES},
    }


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    preserve_existing_splits: bool = False,
    dedup_hamming_threshold: int = 3,
    plot_path: Path | None = None,
) -> dict[str, object]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    image_files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )
    if not image_files:
        raise FileNotFoundError(f"No supported images found under {raw_dir}")

    skip_reasons: Counter = Counter()
    seen_hashes: dict[str, str] = {}
    seen_dhashes: list[tuple[str, str]] = []
    records: list[tuple[str | None, SampleRecord]] = []

    for img_path in image_files:
        ok, w, h, status = validate_image(img_path)
        if not ok:
            skip_reasons[status] += 1
            continue

        file_hash = compute_sha256(img_path)
        if file_hash in seen_hashes:
            skip_reasons["duplicate_image_hash"] += 1
            continue

        img_bgr = cv2.imread(str(img_path))
        dhash = compute_dhash(img_bgr)
        if dhash is not None and dedup_hamming_threshold >= 0:
            is_near_dup = any(
                hamming_distance_hex(dhash, prev_hash) <= dedup_hamming_threshold
                for prev_hash, _ in seen_dhashes
            )
            if is_near_dup:
                skip_reasons["near_duplicate_dhash"] += 1
                continue

        seen_hashes[file_hash] = str(img_path)
        if dhash is not None:
            seen_dhashes.append((dhash, str(img_path)))

        stem = img_path.stem
        rel_parts = img_path.relative_to(raw_dir).parts
        assigned_split: str | None = None
        if preserve_existing_splits:
            for part in rel_parts:
                low = part.lower()
                if low == "train":
                    assigned_split = "train"
                    break
                if low in {"val", "valid", "validation"}:
                    assigned_split = "val"
                    break
                if low == "test":
                    assigned_split = "test"
                    break

        candidate_txt = [
            Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt"),
            img_path.with_suffix(".txt"),
            raw_dir / "labels" / f"{stem}.txt",
        ]
        candidate_xml = [
            Path(str(img_path).replace("/images/", "/annotations/")).with_suffix(".xml"),
            Path(str(img_path).replace("/JPEGImages/", "/Annotations/")).with_suffix(".xml"),
            img_path.with_suffix(".xml"),
            raw_dir / "annotations" / f"{stem}.xml",
        ]

        txt_path = next((p for p in candidate_txt if p.exists()), None)
        xml_path = next((p for p in candidate_xml if p.exists()), None)

        if xml_path is not None:
            boxes, ann_skips = parse_voc_xml(xml_path, w, h)
            skip_reasons.update(ann_skips)
        elif txt_path is not None:
            boxes, ann_skips = parse_yolo_label(txt_path)
            skip_reasons.update(ann_skips)
        else:
            skip_reasons["missing_annotation"] += 1
            continue

        country = infer_country_from_filename(img_path.name)
        records.append(
            (
                assigned_split,
                SampleRecord(
                    image_path=img_path,
                    label_path=txt_path,
                    xml_path=xml_path,
                    country=country,
                    sha256=file_hash,
                    dhash=dhash,
                    width=w,
                    height=h,
                    boxes=boxes,
                ),
            )
        )

    if not records:
        raise RuntimeError("No valid annotated samples remained after validation.")

    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}
    if preserve_existing_splits and all(s in {"train", "val", "test"} for s, _ in records):
        for s, rec in records:
            assert s is not None
            splits[s].append(rec)
    else:
        rng = random.Random(seed)
        strata: dict[str, list[SampleRecord]] = defaultdict(list)
        for _, rec in records:
            strata[_stratification_key(rec)].append(rec)

        for stratum_key in sorted(strata):
            items = strata[stratum_key]
            rng.shuffle(items)
            n = len(items)
            if n == 1:
                splits["train"].append(items[0])
                continue
            if n == 2:
                splits["train"].append(items[0])
                splits["val"].append(items[1])
                continue
            n_val = max(1, round(n * val_ratio))
            n_test = max(1, round(n * test_ratio))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            n_train = n - n_val - n_test
            splits["train"].extend(items[:n_train])
            splits["val"].extend(items[n_train : n_train + n_val])
            splits["test"].extend(items[n_train + n_val :])

    split_hashes = {s: {r.sha256 for r in recs} for s, recs in splits.items()}
    split_stems = {s: {r.image_path.stem for r in recs} for s, recs in splits.items()}
    split_dhashes = {s: [r.dhash for r in recs if r.dhash is not None] for s, recs in splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        hash_overlap = split_hashes[a] & split_hashes[b]
        stem_overlap = split_stems[a] & split_stems[b]
        near_dup_overlap = 0
        if dedup_hamming_threshold >= 0 and split_dhashes[a] and split_dhashes[b]:
            for ha in split_dhashes[a]:
                if any(hamming_distance_hex(ha, hb) <= dedup_hamming_threshold for hb in split_dhashes[b]):
                    near_dup_overlap += 1
        if hash_overlap or stem_overlap or near_dup_overlap:
            raise AssertionError(
                f"Data leakage detected between {a} and {b}: "
                f"{len(hash_overlap)} shared hashes, {len(stem_overlap)} shared stems, "
                f"{near_dup_overlap} near-duplicate dHash matches"
            )

    if output_dir.exists():
        shutil.rmtree(output_dir)

    split_stats: dict[str, dict[str, object]] = {}
    all_areas_by_class: dict[str, list[float]] = defaultdict(list)

    for split_name, recs in splits.items():
        img_out_dir = output_dir / "images" / split_name
        lbl_out_dir = output_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        class_counts: Counter = Counter()
        country_counts: Counter = Counter()
        split_areas: list[float] = []
        empty_images = 0

        for rec in recs:
            dst_img = img_out_dir / rec.image_path.name
            dst_lbl = lbl_out_dir / f"{rec.image_path.stem}.txt"
            shutil.copy2(rec.image_path, dst_img)
            write_yolo_label(dst_lbl, rec.boxes)
            country_counts[rec.country] += 1
            if not rec.boxes:
                empty_images += 1
            for box in rec.boxes:
                cname = CLASS_NAMES[box[0]]
                class_counts[cname] += 1
                area = float(box[3] * box[4])
                split_areas.append(area)
                all_areas_by_class[cname].append(area)

        total_boxes = sum(class_counts.values())
        dist_map = {name: int(class_counts.get(name, 0)) for name in CLASS_NAMES}
        share_map = {
            name: round((100.0 * count / total_boxes), 2) if total_boxes > 0 else 0.0
            for name, count in dist_map.items()
        }
        nonzero_counts = [c for c in dist_map.values() if c > 0]
        imbalance_ratio = (
            round(max(nonzero_counts) / min(nonzero_counts), 2)
            if len(nonzero_counts) >= 2
            else 1.0
        )
        damaged_count = len(recs) - empty_images

        split_stats[split_name] = {
            "num_images": len(recs),
            "empty_clean_images": empty_images,
            "damaged_images": damaged_count,
            "num_boxes": total_boxes,
            "mean_boxes_per_damaged_image": round(total_boxes / damaged_count, 2) if damaged_count > 0 else 0.0,
            "imbalance_ratio_max_to_min": imbalance_ratio,
            "class_distribution": dist_map,
            "class_share_pct": share_map,
            "country_distribution": dict(sorted(country_counts.items())),
            "box_area_stats": _summarize_box_areas(split_areas),
        }

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    data_yaml_path = output_dir / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    oversample_info = build_oversampled_train_list(output_dir)

    report = {
        "dataset": "RDD2022 (4-class CRDDC'2022 taxonomy)",
        "source_citation": "Arya et al. (2022), arXiv:2209.08538",
        "license": "CC BY-SA 4.0",
        "seed": seed,
        "preserve_existing_splits": preserve_existing_splits,
        "dedup_hamming_threshold": dedup_hamming_threshold,
        "total_raw_images_scanned": len(image_files),
        "total_valid_unique_images": sum(len(v) for v in splits.values()),
        "skipped_or_filtered": dict(skip_reasons),
        "leakage_check_passed": True,
        "splits": split_stats,
        "box_area_by_class": {cname: _summarize_box_areas(all_areas_by_class.get(cname, [])) for cname in CLASS_NAMES},
        "train_oversampling_manifest": oversample_info,
        "data_yaml": str(data_yaml_path),
        "limitations": [
            "RDD2022 official CRDDC'2022 test set (~9,035 images) has no public ground-truth labels; evaluation uses a held-out test split from the publicly labelled corpus.",
            "Class distribution is naturally imbalanced toward longitudinal_crack (D00) over pothole (D40).",
            "Camera viewpoints vary across countries (dashcam, smartphone, motorbike, drone), introducing domain shift.",
            "Auxiliary RDD2022 labels (D01, D11, D43, D44, D50) are excluded under the standard 4-class CRDDC'2022 taxonomy.",
        ],
    }

    chart_out = plot_path or (output_dir / "dataset_distributions.png")
    plot_dataset_distributions(report, all_areas_by_class, chart_out)
    report["distribution_plot"] = str(chart_out)

    report_path = output_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
