"""Honest validation threshold selection, held-out test evaluation, and curve generation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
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
            counts[pred_cls]["tp"] += 1
        else:
            counts[pred_cls]["fp"] += 1

    for idx, (gt_cls, _gt_box) in enumerate(ground_truths):
        if idx not in matched_gt_indices and gt_cls in counts:
            counts[gt_cls]["fn"] += 1

    return counts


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
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[CLASS_NAMES[cid]] = {
            "code": str(CLASSES[cid]["code"]),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    overall_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = (
        2 * overall_prec * overall_rec / (overall_prec + overall_rec)
        if (overall_prec + overall_rec) > 0
        else 0.0
    )
    return {
        "overall": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(overall_prec, 4),
            "recall": round(overall_rec, 4),
            "f1": round(overall_f1, 4),
        },
        "per_class": per_class,
    }


def _collect_split_predictions(
    model: YOLO,
    data_dir: Path,
    split: str,
    imgsz: int,
    min_conf: float = 0.03,
) -> list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]]]]:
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
        res = model.predict(source=img, imgsz=imgsz, conf=min_conf, iou=0.5, verbose=False, device="cpu")[0]
        preds: list[tuple[int, float, np.ndarray]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls_id in zip(xyxy, confs, clss):
                preds.append((int(cls_id), float(conf), box.astype(np.float32)))
        records.append((preds, gt))

    return records


def select_threshold_on_validation(
    val_records: list[tuple[list[tuple[int, float, np.ndarray]], list[tuple[int, np.ndarray]]]],
    thresholds: list[float] | None = None,
    iou_threshold: float = 0.50,
) -> tuple[float, list[dict[str, float | int]]]:
    if thresholds is None:
        thresholds = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]

    sweep: list[dict[str, float | int]] = []
    best_thresh = thresholds[0]
    best_f1 = -1.0

    for thresh in thresholds:
        agg = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in CLASSES}
        for preds, gt in val_records:
            c = match_predictions_to_ground_truth(preds, gt, conf_threshold=thresh, iou_threshold=iou_threshold)
            for cid in CLASSES:
                agg[cid]["tp"] += c[cid]["tp"]
                agg[cid]["fp"] += c[cid]["fp"]
                agg[cid]["fn"] += c[cid]["fn"]
        summary = summarize_counts(agg)["overall"]
        row = {
            "threshold": thresh,
            "precision": summary["precision"],
            "recall": summary["recall"],
            "f1": summary["f1"],
            "tp": summary["tp"],
            "fp": summary["fp"],
            "fn": summary["fn"],
        }
        sweep.append(row)
        if float(summary["f1"]) > best_f1:
            best_f1 = float(summary["f1"])
            best_thresh = thresh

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
    ax.bar(x + w, ap50, width=w, label="AP@50", color="#f59e0b")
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


def evaluate_model(
    checkpoint_path: Path,
    data_yaml: Path,
    imgsz: int = 320,
    output_dir: Path = EVAL_DIR,
) -> dict[str, object]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    data_root = Path(data_cfg["path"])

    model = YOLO(str(checkpoint_path))
    val_metrics_obj = model.val(data=str(data_yaml), split="val", imgsz=imgsz, device="cpu", verbose=False)
    val_records = _collect_split_predictions(model, data_root, "val", imgsz=imgsz, min_conf=0.03)
    selected_conf, sweep = select_threshold_on_validation(val_records)

    test_metrics_obj = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        conf=selected_conf,
        device="cpu",
        verbose=False,
    )
    test_records = _collect_split_predictions(model, data_root, "test", imgsz=imgsz, min_conf=0.03)

    agg_test = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in CLASSES}
    for preds, gt in test_records:
        c = match_predictions_to_ground_truth(preds, gt, conf_threshold=selected_conf, iou_threshold=0.50)
        for cid in CLASSES:
            agg_test[cid]["tp"] += c[cid]["tp"]
            agg_test[cid]["fp"] += c[cid]["fp"]
            agg_test[cid]["fn"] += c[cid]["fn"]
    test_box_summary = summarize_counts(agg_test)

    ap50_per_cls = test_metrics_obj.box.ap50.tolist() if hasattr(test_metrics_obj.box, "ap50") else []
    ap_per_cls = test_metrics_obj.box.ap.tolist() if hasattr(test_metrics_obj.box, "ap") else []
    for idx, cname in enumerate(CLASS_NAMES):
        if cname in test_box_summary["per_class"]:
            test_box_summary["per_class"][cname]["ap50"] = round(float(ap50_per_cls[idx]), 4) if idx < len(ap50_per_cls) else 0.0
            test_box_summary["per_class"][cname]["ap50_95"] = round(float(ap_per_cls[idx]), 4) if idx < len(ap_per_cls) else 0.0

    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_training_curves(output_dir / "training_results.csv", output_dir / "training_curves.png")
    _plot_threshold_sweep(sweep, selected_conf, output_dir / "threshold_sweep.png")
    _plot_per_class_metrics(test_box_summary["per_class"], output_dir / "per_class_metrics.png")

    report = {
        "checkpoint": str(checkpoint_path),
        "imgsz": imgsz,
        "iou_match_threshold": 0.50,
        "validation_threshold_selection": {
            "selected_confidence_threshold": selected_conf,
            "val_map50": round(float(val_metrics_obj.box.map50), 4),
            "val_map50_95": round(float(val_metrics_obj.box.map), 4),
            "threshold_sweep": sweep,
        },
        "held_out_test_metrics": {
            "num_test_images": len(test_records),
            "ultralytics_map50": round(float(test_metrics_obj.box.map50), 4),
            "ultralytics_map50_95": round(float(test_metrics_obj.box.map), 4),
            "ultralytics_mean_precision": round(float(test_metrics_obj.box.mp), 4),
            "ultralytics_mean_recall": round(float(test_metrics_obj.box.mr), 4),
            "at_selected_threshold": test_box_summary,
        },
    }

    (output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RoadCare AI detector on val and held-out test.")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best.pt")
    parser.add_argument("--data", type=Path, default=PROCESSED_DATA_DIR / "data.yaml")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--output-dir", type=Path, default=EVAL_DIR)
    args = parser.parse_args()

    report = evaluate_model(
        checkpoint_path=args.checkpoint,
        data_yaml=args.data,
        imgsz=args.imgsz,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
