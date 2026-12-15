"""Dataset validation, Pascal VOC XML conversion, deduplication, and reproducible splitting for RDD2022."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import yaml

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
    width: int
    height: int
    boxes: list[tuple[int, float, float, float, float]]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def parse_voc_xml(
    xml_path: Path,
    img_width: int,
    img_height: int,
) -> tuple[list[tuple[int, float, float, float, float]], Counter]:
    skipped: Counter = Counter()
    boxes: list[tuple[int, float, float, float, float]] = []
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    if size_node is not None:
        w_node = size_node.find("width")
        h_node = size_node.find("height")
        if w_node is not None and h_node is not None and w_node.text and h_node.text:
            xml_w = int(float(w_node.text))
            xml_h = int(float(h_node.text))
            if xml_w > 0 and xml_h > 0:
                img_width, img_height = xml_w, xml_h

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
        boxes.append((cls_id, round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6)))

    return boxes, skipped


def parse_yolo_label(label_path: Path) -> tuple[list[tuple[int, float, float, float, float]], Counter]:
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

        if cls_id not in CLASSES:
            skipped[f"out_of_range_class_{cls_id}"] += 1
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            skipped["out_of_bounds_yolo_box"] += 1
            continue
        boxes.append((cls_id, cx, cy, w, h))

    return boxes, skipped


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
    dominant = max(b[0] for b in rec.boxes)
    return f"{rec.country}__cls{dominant}"


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    preserve_existing_splits: bool = False,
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
        seen_hashes[file_hash] = str(img_path)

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
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        hash_overlap = split_hashes[a] & split_hashes[b]
        stem_overlap = split_stems[a] & split_stems[b]
        if hash_overlap or stem_overlap:
            raise AssertionError(
                f"Data leakage detected between {a} and {b}: "
                f"{len(hash_overlap)} shared hashes, {len(stem_overlap)} shared stems"
            )

    if output_dir.exists():
        shutil.rmtree(output_dir)

    split_stats: dict[str, dict[str, object]] = {}
    for split_name, recs in splits.items():
        img_out_dir = output_dir / "images" / split_name
        lbl_out_dir = output_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        class_counts: Counter = Counter()
        country_counts: Counter = Counter()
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
                class_counts[CLASS_NAMES[box[0]]] += 1

        split_stats[split_name] = {
            "num_images": len(recs),
            "empty_clean_images": empty_images,
            "damaged_images": len(recs) - empty_images,
            "num_boxes": sum(class_counts.values()),
            "class_distribution": {name: int(class_counts.get(name, 0)) for name in CLASS_NAMES},
            "country_distribution": dict(sorted(country_counts.items())),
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

    report = {
        "dataset": "RDD2022 (4-class CRDDC'2022 taxonomy)",
        "source_citation": "Arya et al. (2022), arXiv:2209.08538",
        "license": "CC BY-SA 4.0",
        "seed": seed,
        "preserve_existing_splits": preserve_existing_splits,
        "total_raw_images_scanned": len(image_files),
        "total_valid_unique_images": sum(len(v) for v in splits.values()),
        "skipped_or_filtered": dict(skip_reasons),
        "leakage_check_passed": True,
        "splits": split_stats,
        "data_yaml": str(data_yaml_path),
        "limitations": [
            "RDD2022 official CRDDC'2022 test set (~9,035 images) has no public ground-truth labels; evaluation uses a held-out test split from the publicly labelled corpus.",
            "Class distribution is naturally imbalanced toward longitudinal_crack (D00).",
            "Camera viewpoints vary across countries (dashcam, smartphone, motorbike, drone), introducing domain shift.",
            "Auxiliary RDD2022 labels (D01, D11, D43, D44, D50) are excluded under the standard 4-class CRDDC'2022 taxonomy.",
        ],
    }
    report_path = output_dir / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
