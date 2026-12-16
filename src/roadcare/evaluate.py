"""Rigorous validation threshold calibration, untruncated mAP evaluation, confusion/error analysis, and plots."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from roadcare.config import CLASSES, CLASS_NAMES, EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("roadcare.evaluate")


def compute_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def load_ground_truth_xyxy(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, np.ndarray]]:
    if not label_path.exists():
        return []
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    gt_boxes: list[tuple[int, np.ndarray]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        if cls_id not in CLASSES:
            continue
        cx, cy, w, h = (float(x) for x in parts[1:])
        x1 = (cx - w / 2.0) * img_w
        y1 = (cy - h / 2.0) * img_h
        x2 = (cx + w / 2.0) * img_w
        y2 = (cy + h / 2.0) * img_h
        gt_boxes.append((cls_id, np.array([x1, y1, x2, y2], dtype=np.float32)))
    return gt_boxes


def match_predictions_to_ground_truth(
    predictions: list[tuple[int, float, np.ndarray]],
    ground_truths: list[tuple[int, np.ndarray]],
    conf_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[int, dict[str, int]]:
    counts = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in CLASSES}
    filtered = [p for p in predictions if p[1] >= conf_threshold]
    filtered.sort(key=lambda x: x[1], reverse=True)

    matched_gt_indices: set[int] = set()
    for pred_cls, _conf, pred_box in filtered:
        best_iou = 0.0
        best_gt_idx = -1
        for idx, (gt_cls, gt_box) in enumerate(ground_truths):
            if idx in matched_gt_indices or gt_cls != pred_cls:
                continue
            iou = compute_iou_xyxy(pred_box, gt_box)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = idx
        if best_gt_idx >= 0:
            matched_gt_indices.add(best_gt_idx)
            if pred_cls in counts:
                counts[pred_cls]["tp"] += 1
        elif pred_cls in counts:
            counts[pred_cls]["fp"] += 1

    for idx, (gt_cls, _gt_box) in enumerate(ground_truths):
        if idx not in matched_gt_indices and gt_cls in counts:
            counts[gt_cls]["fn"] += 1

    return counts


def _fbeta(precision: float, recall: float, beta: float = 1.0) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    return ((1.0 + b2) * precision * recall / denom) if denom > 0.0 else 0.0


def summarize_counts(per_class_counts: dict[int, dict[str, int]]) -> dict[str, object]:
    per_class: dict[str, dict[str, float | int]] = {}
    total_tp = total_fp = total_fn = 0

    for cid, c in sorted(per_class_counts.items()):
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = _fbeta(prec, rec, beta=1.0)
        f2 = _fbeta(prec, rec, beta=2.0)
        per_class[CLASS_NAMES[cid]] = {
            "code": str(CLASSES[cid]["code"]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "f2": round(f2, 4),
        }

    overall_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = _fbeta(overall_prec, overall_rec, beta=1.0)
    overall_f2 = _fbeta(overall_prec, overall_rec, beta=2.0)
    return {
        "overall": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "support": total_tp + total_fn,
            "precision": round(overall_prec, 4),
            "recall": round(overall_rec, 4),
            "f1": round(overall_f1, 4),
            "f2": round(overall_f2, 4),
        },
        "per_class": per_class,
    }


def evaluate_split_at_threshold(
    records: list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]], int, int]]
    | list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]]]],
    conf_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, object]:
    agg = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in CLASSES}
    for rec in records:
        preds, gt = rec[0], rec[1]
        c = match_predictions_to_ground_truth(preds, gt, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
        for cid in CLASSES:
            agg[cid]["tp"] += c[cid]["tp"]
            agg[cid]["fp"] += c[cid]["fp"]
            agg[cid]["fn"] += c[cid]["fn"]
    return summarize_counts(agg)


def compute_confusion_matrix(
    records: list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]], int, int]]
    | list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]]]],
    conf_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, object]:
    """Build a 5x5 confusion matrix (rows=true, cols=predicted; index 4 = Background)."""
    num_cls = len(CLASS_NAMES)
    bg_idx = num_cls
    labels = [f"{CLASSES[i]['code']} ({CLASS_NAMES[i]})" for i in range(num_cls)] + ["Background"]
    mat = np.zeros((num_cls + 1, num_cls + 1), dtype=int)

    for rec in records:
        preds, gt = rec[0], rec[1]
        filtered = [p for p in preds if p[1] >= conf_threshold]
        filtered.sort(key=lambda x: x[1], reverse=True)

        matched_gt: set[int] = set()
        unmatched_preds: list[tuple[int, float, np.ndarray]] = []

        # Pass 1: same-class matches first (consistent with per-class TP/FP accounting)
        for pred_cls, conf, pred_box in filtered:
            best_iou = 0.0
            best_idx = -1
            for idx, (gt_cls, gt_box) in enumerate(gt):
                if idx in matched_gt or gt_cls != pred_cls:
                    continue
                iou = compute_iou_xyxy(pred_box, gt_box)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                matched_gt.add(best_idx)
                mat[pred_cls, pred_cls] += 1
            else:
                unmatched_preds.append((pred_cls, conf, pred_box))

        # Pass 2: cross-class confusion vs background hallucination
        for pred_cls, _conf, pred_box in unmatched_preds:
            best_iou = 0.0
            best_idx = -1
            for idx, (gt_cls, gt_box) in enumerate(gt):
                if idx in matched_gt:
                    continue
                iou = compute_iou_xyxy(pred_box, gt_box)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                matched_gt.add(best_idx)
                true_cls = gt[best_idx][0]
                mat[true_cls, pred_cls] += 1
            else:
                mat[bg_idx, pred_cls] += 1

        # Remaining unmatched GT boxes -> missed (Background predictions)
        for idx, (gt_cls, _gt_box) in enumerate(gt):
            if idx not in matched_gt and gt_cls in CLASSES:
                mat[gt_cls, bg_idx] += 1

    return {"labels": labels, "matrix": mat.tolist()}


def analyze_errors(
    records: list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]], int, int]],
    conf_threshold: float,
    iou_threshold: float = 0.50,
    loc_iou_floor: float = 0.10,
) -> dict[str, object]:
    """Categorize every False Positive and False Negative to guide model & data improvements."""
    fp_causes: Counter = Counter()
    fp_by_class: Counter = Counter()
    fp_confs: list[float] = []

    fn_by_class: Counter = Counter()
    fn_by_scale: Counter = Counter()
    fn_causes: Counter = Counter()

    for preds, gt, img_w, img_h in records:
        img_area = max(1.0, float(img_w * img_h))
        filtered = sorted([p for p in preds if p[1] >= conf_threshold], key=lambda x: x[1], reverse=True)
        sub_threshold_preds = [p for p in preds if p[1] < conf_threshold]

        matched_gt: set[int] = set()
        unmatched_preds: list[tuple[int, float, np.ndarray]] = []

        for pred_cls, conf, pred_box in filtered:
            best_iou = 0.0
            best_idx = -1
            for idx, (gt_cls, gt_box) in enumerate(gt):
                if idx in matched_gt or gt_cls != pred_cls:
                    continue
                iou = compute_iou_xyxy(pred_box, gt_box)
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0:
                matched_gt.add(best_idx)
            else:
                unmatched_preds.append((pred_cls, conf, pred_box))

        # Classify each False Positive
        for pred_cls, conf, pred_box in unmatched_preds:
            fp_confs.append(float(conf))
            fp_by_class[CLASS_NAMES[pred_cls]] += 1

            same_cls_matched_iou = max(
                (compute_iou_xyxy(pred_box, gt[idx][1]) for idx in matched_gt if gt[idx][0] == pred_cls),
                default=0.0,
            )
            other_cls_unmatched_iou = max(
                (
                    compute_iou_xyxy(pred_box, gt[idx][1])
                    for idx in range(len(gt))
                    if idx not in matched_gt and gt[idx][0] != pred_cls
                ),
                default=0.0,
            )
            same_cls_unmatched_iou = max(
                (
                    compute_iou_xyxy(pred_box, gt[idx][1])
                    for idx in range(len(gt))
                    if idx not in matched_gt and gt[idx][0] == pred_cls
                ),
                default=0.0,
            )

            if same_cls_matched_iou >= iou_threshold:
                fp_causes["duplicate_box"] += 1
            elif other_cls_unmatched_iou >= iou_threshold:
                fp_causes["class_confusion"] += 1
            elif same_cls_unmatched_iou >= loc_iou_floor:
                fp_causes["localization_iou_lt_0_5"] += 1
            else:
                fp_causes["background_hallucination"] += 1

        # Classify each False Negative
        for idx, (gt_cls, gt_box) in enumerate(gt):
            if idx in matched_gt:
                continue
            fn_by_class[CLASS_NAMES[gt_cls]] += 1
            box_area = max(0.0, float(gt_box[2] - gt_box[0])) * max(0.0, float(gt_box[3] - gt_box[1]))
            rel_area = box_area / img_area
            if rel_area < 0.01:
                fn_by_scale["small_lt_1pct"] += 1
            elif rel_area <= 0.05:
                fn_by_scale["medium_1_to_5pct"] += 1
            else:
                fn_by_scale["large_gt_5pct"] += 1

            above_thresh_same = max(
                (compute_iou_xyxy(p[2], gt_box) for p in unmatched_preds if p[0] == gt_cls),
                default=0.0,
            )
            below_thresh_any = max(
                (compute_iou_xyxy(p[2], gt_box) for p in sub_threshold_preds if p[0] == gt_cls),
                default=0.0,
            )
            if above_thresh_same >= loc_iou_floor:
                fn_causes["poor_localization_iou_lt_0_5"] += 1
            elif below_thresh_any >= iou_threshold:
                fn_causes["suppressed_below_conf_threshold"] += 1
            else:
                fn_causes["completely_missed"] += 1

    return {
        "false_positive_analysis": {
            "total_fp": len(fp_confs),
            "mean_fp_confidence": round(float(np.mean(fp_confs)), 4) if fp_confs else 0.0,
            "max_fp_confidence": round(float(np.max(fp_confs)), 4) if fp_confs else 0.0,
            "root_causes": {
                "background_hallucination": int(fp_causes.get("background_hallucination", 0)),
                "localization_iou_lt_0_5": int(fp_causes.get("localization_iou_lt_0_5", 0)),
                "class_confusion": int(fp_causes.get("class_confusion", 0)),
                "duplicate_box": int(fp_causes.get("duplicate_box", 0)),
            },
            "by_class": {name: int(fp_by_class.get(name, 0)) for name in CLASS_NAMES},
        },
        "false_negative_analysis": {
            "total_fn": int(sum(fn_by_class.values())),
            "root_causes": {
                "completely_missed": int(fn_causes.get("completely_missed", 0)),
                "suppressed_below_conf_threshold": int(fn_causes.get("suppressed_below_conf_threshold", 0)),
                "poor_localization_iou_lt_0_5": int(fn_causes.get("poor_localization_iou_lt_0_5", 0)),
            },
            "by_class": {name: int(fn_by_class.get(name, 0)) for name in CLASS_NAMES},
            "by_box_scale": {
                "small_lt_1pct": int(fn_by_scale.get("small_lt_1pct", 0)),
                "medium_1_to_5pct": int(fn_by_scale.get("medium_1_to_5pct", 0)),
                "large_gt_5pct": int(fn_by_scale.get("large_gt_5pct", 0)),
            },
        },
    }


def evaluate_iou_sensitivity(
    records: list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]], int, int]]
    | list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]]]],
    conf_threshold: float,
    iou_thresholds: tuple[float, ...] = (0.30, 0.50, 0.75),
) -> list[dict[str, float | int]]:
    results: list[dict[str, float | int]] = []
    for iou_t in iou_thresholds:
        summary = evaluate_split_at_threshold(records, conf_threshold=conf_threshold, iou_threshold=iou_t)["overall"]
        results.append(
            {
                "iou_threshold": iou_t,
                "precision": float(summary["precision"]),
                "recall": float(summary["recall"]),
                "f1": float(summary["f1"]),
                "tp": int(summary["tp"]),
                "fp": int(summary["fp"]),
                "fn": int(summary["fn"]),
            }
        )
    return results


def _collect_split_predictions(
    model: YOLO,
    data_dir: Path,
    split: str,
    imgsz: int,
    min_conf: float = 0.001,
    device: str = "cpu",
) -> list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]], int, int]]:
    img_dir = data_dir / "images" / split
    lbl_dir = data_dir / "labels" / split
    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file())
    records = []

    for img_p in img_paths:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_ground_truth_xyxy(lbl_dir / f"{img_p.stem}.txt", w, h)
        res = model.predict(source=img, imgsz=imgsz, conf=min_conf, iou=0.50, verbose=False, device=device)[0]
        preds: list[tuple[int, float, np.ndarray]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls_id in zip(xyxy, confs, clss):
                preds.append((int(cls_id), float(conf), box.astype(np.float32)))
        records.append((preds, gt, w, h))

    return records


def select_threshold_on_validation(
    val_records: list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]], int, int]]
    | list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]]]],
    thresholds: list[float] | None = None,
    iou_threshold: float = 0.50,
    optimize_for: str = "f1",
    min_precision: float = 0.0,
) -> tuple[float, list[dict[str, float | int]]]:
    if thresholds is None:
        thresholds = [0.01, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]

    sweep: list[dict[str, float | int]] = []
    best_thresh = thresholds[0]
    best_score = -1.0
    best_fallback_thresh = thresholds[0]
    best_fallback_score = -1.0

    score_key = "f2" if optimize_for == "f2" else "f1"

    for thresh in thresholds:
        overall = evaluate_split_at_threshold(val_records, conf_threshold=thresh, iou_threshold=iou_threshold)["overall"]
        row = {
            "threshold": thresh,
            "precision": overall["precision"],
            "recall": overall["recall"],
            "f1": overall["f1"],
            "f2": overall["f2"],
            "tp": overall["tp"],
            "fp": overall["fp"],
            "fn": overall["fn"],
        }
        sweep.append(row)

        candidate_score = float(overall[score_key])
        if candidate_score > best_fallback_score:
            best_fallback_score = candidate_score
            best_fallback_thresh = thresh
        if float(overall["precision"]) >= min_precision and candidate_score > best_score:
            best_score = candidate_score
            best_thresh = thresh

    if best_score < 0.0:
        best_thresh = best_fallback_thresh
    return best_thresh, sweep


def _plot_training_curves(results_csv: Path, out_path: Path) -> bool:
    if not results_csv.exists():
        return False
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    if "epoch" not in df.columns:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    epochs = df["epoch"]

    if "train/box_loss" in df.columns:
        axes[0].plot(epochs, df["train/box_loss"], label="Train Box Loss", linewidth=2, color="#1f77b4")
    if "val/box_loss" in df.columns:
        axes[0].plot(epochs, df["val/box_loss"], label="Val Box Loss", linewidth=2, color="#ff7f0e")
    if "train/cls_loss" in df.columns:
        axes[0].plot(epochs, df["train/cls_loss"], label="Train Cls Loss", linestyle="--", color="#2ca02c")
    if "val/cls_loss" in df.columns:
        axes[0].plot(epochs, df["val/cls_loss"], label="Val Cls Loss", linestyle="--", color="#d62728")
    axes[0].set_title("Training & Validation Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    if "metrics/mAP50(B)" in df.columns:
        axes[1].plot(epochs, df["metrics/mAP50(B)"], label="Val mAP@50", linewidth=2.2, color="#0ea5e9")
    if "metrics/mAP50-95(B)" in df.columns:
        axes[1].plot(epochs, df["metrics/mAP50-95(B)"], label="Val mAP@50-95", linewidth=2.2, color="#f59e0b")
    axes[1].set_title("Validation Detection Accuracy (mAP)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def _plot_threshold_sweep(sweep: list[dict[str, float | int]], selected_thresh: float, out_path: Path) -> None:
    df = pd.DataFrame(sweep)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=130)
    ax.plot(df["threshold"], df["precision"], marker="o", label="Precision", linewidth=2, color="#0284c7")
    ax.plot(df["threshold"], df["recall"], marker="s", label="Recall", linewidth=2, color="#16a34a")
    ax.plot(df["threshold"], df["f1"], marker="^", label="F1-Score", linewidth=2.4, color="#f59e0b")
    if "f2" in df.columns:
        ax.plot(df["threshold"], df["f2"], marker="d", linestyle=":", label="F2-Score", linewidth=1.8, color="#7c3aed")
    ax.axvline(selected_thresh, color="#dc2626", linestyle="--", label=f"Selected Threshold ({selected_thresh:.2f})")
    ax.set_title("Validation Confidence Threshold Selection")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_per_class_metrics(per_class: dict[str, dict[str, float | int]], out_path: Path) -> None:
    names = list(per_class.keys())
    codes = [f"{per_class[n]['code']}\n{n.replace('_', ' ')}" for n in names]
    prec = [float(per_class[n]["precision"]) for n in names]
    rec = [float(per_class[n]["recall"]) for n in names]
    ap50 = [float(per_class[n].get("ap50", 0.0)) for n in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=130)
    ax.bar(x - w, prec, width=w, label="Precision", color="#0284c7")
    ax.bar(x, rec, width=w, label="Recall", color="#16a34a")
    ax.bar(x + w, ap50, width=w, label="AP@50 (untruncated)", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(codes, fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Held-Out Test Metrics by Damage Class")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_confusion_matrix(cm: dict[str, object], out_path: Path) -> None:
    mat = np.asarray(cm["matrix"], dtype=int)
    labels = [str(x).split(" ")[0] for x in cm["labels"]]  # type: ignore[index]

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=130)
    im = ax.imshow(mat, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground Truth Class")
    ax.set_title("Held-Out Test Confusion Matrix (Count)")

    thresh = mat.max() / 2.0 if mat.size > 0 else 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                str(mat[i, j]),
                ha="center",
                va="center",
                color="white" if mat[i, j] > thresh else "#0f172a",
                fontsize=9,
                fontweight="bold",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_error_analysis(error_report: dict[str, object], out_path: Path) -> None:
    fp_causes = error_report["false_positive_analysis"]["root_causes"]  # type: ignore[index]
    fn_scale = error_report["false_negative_analysis"]["by_box_scale"]  # type: ignore[index]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=130)

    fp_labels = ["Background\nHallucination", "Localization\n(IoU < 0.5)", "Class\nConfusion", "Duplicate\nBox"]
    fp_vals = [
        fp_causes["background_hallucination"],
        fp_causes["localization_iou_lt_0_5"],
        fp_causes["class_confusion"],
        fp_causes["duplicate_box"],
    ]
    axes[0].bar(fp_labels, fp_vals, color=["#ef4444", "#f59e0b", "#8b5cf6", "#64748b"])
    axes[0].set_title(f"False Positive Root Causes (Total FP={sum(fp_vals)})")
    axes[0].set_ylabel("Count")
    axes[0].grid(True, axis="y", alpha=0.3)

    fn_labels = ["Small\n(<1% area)", "Medium\n(1–5% area)", "Large\n(>5% area)"]
    fn_vals = [fn_scale["small_lt_1pct"], fn_scale["medium_1_to_5pct"], fn_scale["large_gt_5pct"]]
    axes[1].bar(fn_labels, fn_vals, color=["#0284c7", "#0ea5e9", "#38bdf8"])
    axes[1].set_title(f"False Negatives by GT Box Scale (Total FN={sum(fn_vals)})")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _plot_iou_sensitivity(iou_rows: list[dict[str, float | int]], out_path: Path) -> None:
    df = pd.DataFrame(iou_rows)
    x = np.arange(len(df))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=130)
    ax.bar(x - w, df["precision"], width=w, label="Precision", color="#0284c7")
    ax.bar(x, df["recall"], width=w, label="Recall", color="#16a34a")
    ax.bar(x + w, df["f1"], width=w, label="F1-Score", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels([f"IoU ≥ {r:.2f}" for r in df["iou_threshold"]], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("IoU Matching Threshold Sensitivity (Held-Out Test)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def evaluate_model(
    checkpoint_path: Path,
    data_yaml: Path,
    imgsz: int = 320,
    output_dir: Path = EVAL_DIR,
    device: str | None = None,
    optimize_for: str = "f1",
    min_precision: float = 0.0,
    report_filename: str = "evaluation_report.json",
) -> dict[str, object]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    resolved_device = device or ("0" if torch.cuda.is_available() else "cpu")
    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    data_root = Path(data_cfg["path"])

    model = YOLO(str(checkpoint_path))

    # IMPORTANT: Standard mAP@50 and mAP@50-95 must be computed over untruncated predictions (conf=0.001)
    # so operating confidence thresholds do not clip the Precision-Recall integration curve.
    val_metrics_obj = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        conf=0.001,
        iou=0.50,
        device=resolved_device,
        verbose=False,
        plots=False,
    )
    val_records = _collect_split_predictions(model, data_root, "val", imgsz=imgsz, min_conf=0.001, device=resolved_device)
    selected_conf, sweep = select_threshold_on_validation(
        val_records, optimize_for=optimize_for, min_precision=min_precision
    )
    val_at_threshold = evaluate_split_at_threshold(val_records, conf_threshold=selected_conf, iou_threshold=0.50)

    test_metrics_obj = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        conf=0.001,
        iou=0.50,
        device=resolved_device,
        verbose=False,
        plots=False,
    )
    test_records = _collect_split_predictions(model, data_root, "test", imgsz=imgsz, min_conf=0.001, device=resolved_device)
    test_box_summary = evaluate_split_at_threshold(test_records, conf_threshold=selected_conf, iou_threshold=0.50)

    ap50_per_cls = test_metrics_obj.box.ap50.tolist() if hasattr(test_metrics_obj.box, "ap50") else []
    ap_per_cls = test_metrics_obj.box.ap.tolist() if hasattr(test_metrics_obj.box, "ap") else []
    val_ap50_per_cls = val_metrics_obj.box.ap50.tolist() if hasattr(val_metrics_obj.box, "ap50") else []
    for idx, cname in enumerate(CLASS_NAMES):
        if cname in test_box_summary["per_class"]:
            test_box_summary["per_class"][cname]["ap50"] = (
                round(float(ap50_per_cls[idx]), 4) if idx < len(ap50_per_cls) else 0.0
            )
            test_box_summary["per_class"][cname]["ap50_95"] = (
                round(float(ap_per_cls[idx]), 4) if idx < len(ap_per_cls) else 0.0
            )
        if cname in val_at_threshold["per_class"]:
            val_at_threshold["per_class"][cname]["ap50"] = (
                round(float(val_ap50_per_cls[idx]), 4) if idx < len(val_ap50_per_cls) else 0.0
            )

    confusion = compute_confusion_matrix(test_records, conf_threshold=selected_conf, iou_threshold=0.50)
    errors = analyze_errors(test_records, conf_threshold=selected_conf, iou_threshold=0.50)
    iou_sensitivity = evaluate_iou_sensitivity(test_records, conf_threshold=selected_conf)

    val_map50 = round(float(val_metrics_obj.box.map50), 4)
    val_map50_95 = round(float(val_metrics_obj.box.map), 4)
    test_map50 = round(float(test_metrics_obj.box.map50), 4)
    test_map50_95 = round(float(test_metrics_obj.box.map), 4)

    val_vs_test = {
        "validation": {
            "num_images": len(val_records),
            "map50_untruncated": val_map50,
            "map50_95_untruncated": val_map50_95,
            **val_at_threshold["overall"],
        },
        "test": {
            "num_images": len(test_records),
            "map50_untruncated": test_map50,
            "map50_95_untruncated": test_map50_95,
            **test_box_summary["overall"],
        },
        "generalization_gap_val_minus_test": {
            "map50_delta": round(val_map50 - test_map50, 4),
            "f1_delta": round(
                float(val_at_threshold["overall"]["f1"]) - float(test_box_summary["overall"]["f1"]), 4
            ),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_training_curves(output_dir / "training_results.csv", output_dir / "training_curves.png")
    _plot_threshold_sweep(sweep, selected_conf, output_dir / "threshold_sweep.png")
    _plot_per_class_metrics(test_box_summary["per_class"], output_dir / "per_class_metrics.png")
    _plot_confusion_matrix(confusion, output_dir / "confusion_matrix.png")
    _plot_error_analysis(errors, output_dir / "error_analysis.png")
    _plot_iou_sensitivity(iou_sensitivity, output_dir / "iou_sensitivity.png")

    report = {
        "evaluation_protocol": "Untruncated mAP@50/50-95 (conf=0.001) + validation-calibrated operating threshold (P/R/F1/Confusion/Errors)",
        "checkpoint": str(checkpoint_path),
        "imgsz": imgsz,
        "iou_match_threshold": 0.50,
        "validation_threshold_selection": {
            "optimize_for": optimize_for,
            "min_precision_constraint": min_precision,
            "selected_confidence_threshold": selected_conf,
            "val_map50": val_map50,
            "val_map50_95": val_map50_95,
            "val_at_selected_threshold": val_at_threshold,
            "threshold_sweep": sweep,
        },
        "held_out_test_metrics": {
            "num_test_images": len(test_records),
            "ultralytics_map50": test_map50,
            "ultralytics_map50_95": test_map50_95,
            "ultralytics_mean_precision": round(float(test_metrics_obj.box.mp), 4),
            "ultralytics_mean_recall": round(float(test_metrics_obj.box.mr), 4),
            "at_selected_threshold": test_box_summary,
        },
        "val_vs_test_comparison": val_vs_test,
        "confusion_matrix": confusion,
        "error_analysis": errors,
        "iou_sensitivity": iou_sensitivity,
    }

    (output_dir / report_filename).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RoadCare AI detector on val and held-out test.")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best.pt")
    parser.add_argument("--data", type=Path, default=PROCESSED_DATA_DIR / "data.yaml")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--output-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--optimize-for", choices=["f1", "f2"], default="f1")
    parser.add_argument("--min-precision", type=float, default=0.0)
    parser.add_argument("--report-filename", type=str, default="evaluation_report.json")
    args = parser.parse_args()

    report = evaluate_model(
        checkpoint_path=args.checkpoint,
        data_yaml=args.data,
        imgsz=args.imgsz,
        output_dir=args.output_dir,
        device=args.device,
        optimize_for=args.optimize_for,
        min_precision=args.min_precision,
        report_filename=args.report_filename,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
