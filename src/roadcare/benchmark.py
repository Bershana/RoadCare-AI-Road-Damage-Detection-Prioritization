"""Manual-versus-AI-assisted inspection benchmark using real held-out test images."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from roadcare.config import (
    BENCHMARK_DIR,
    BenchmarkAssumptions,
    CLASSES,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PrioritizationConfig,
)
from roadcare.evaluate import load_ground_truth_xyxy, match_predictions_to_ground_truth
from roadcare.inference import get_model_metadata, run_inference

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("roadcare.benchmark")


def compute_workflow_metrics(
    per_image_rows: list[dict[str, object]],
    assumptions: BenchmarkAssumptions,
) -> dict[str, object]:
    if not per_image_rows:
        raise ValueError("Benchmark requires at least one sample image.")

    n = len(per_image_rows)
    manual_total_sec = sum(float(r["manual_time_sec"]) for r in per_image_rows)
    ai_inf_total_sec = sum(float(r["ai_inference_time_sec"]) for r in per_image_rows)
    human_verify_total_sec = sum(float(r["human_verification_time_sec"]) for r in per_image_rows)
    ai_workflow_total_sec = ai_inf_total_sec + human_verify_total_sec

    total_gt_boxes = sum(int(r["gt_boxes"]) for r in per_image_rows)
    total_tp = sum(int(r["tp"]) for r in per_image_rows)
    total_fp = sum(int(r["fp"]) for r in per_image_rows)
    total_fn = sum(int(r["fn"]) for r in per_image_rows)

    damaged_images = [r for r in per_image_rows if int(r["gt_boxes"]) > 0]
    flagged_damaged = [r for r in damaged_images if int(r["num_detections"]) > 0]

    box_coverage_pct = (total_tp / total_gt_boxes * 100.0) if total_gt_boxes > 0 else 0.0
    image_flag_coverage_pct = (len(flagged_damaged) / len(damaged_images) * 100.0) if damaged_images else 0.0

    time_reduction_pct = (
        (manual_total_sec - ai_workflow_total_sec) / manual_total_sec * 100.0 if manual_total_sec > 0 else 0.0
    )

    manual_throughput_iph = (n / manual_total_sec) * 3600.0 if manual_total_sec > 0 else 0.0
    ai_throughput_iph = (n / ai_workflow_total_sec) * 3600.0 if ai_workflow_total_sec > 0 else 0.0
    throughput_improvement_pct = (
        (ai_throughput_iph - manual_throughput_iph) / manual_throughput_iph * 100.0
        if manual_throughput_iph > 0
        else 0.0
    )

    return {
        "num_images": n,
        "damaged_images_in_sample": len(damaged_images),
        "clean_images_in_sample": n - len(damaged_images),
        "total_gt_boxes": total_gt_boxes,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "box_detection_coverage_pct": round(box_coverage_pct, 2),
        "image_level_flag_coverage_pct": round(image_flag_coverage_pct, 2),
        "manual_inspection_time_sec": round(manual_total_sec, 2),
        "ai_inference_time_sec": round(ai_inf_total_sec, 3),
        "mean_ai_inference_ms_per_image": round((ai_inf_total_sec / n) * 1000.0, 2),
        "human_verification_time_sec": round(human_verify_total_sec, 2),
        "total_ai_assisted_time_sec": round(ai_workflow_total_sec, 2),
        "inspection_time_reduction_pct": round(time_reduction_pct, 2),
        "manual_throughput_images_per_hour": round(manual_throughput_iph, 1),
        "ai_assisted_throughput_images_per_hour": round(ai_throughput_iph, 1),
        "throughput_improvement_pct": round(throughput_improvement_pct, 2),
        "human_review_flagged_images": sum(1 for r in per_image_rows if bool(r["human_verification_required"])),
        "timing_assumptions": {
            "note": "AI inference latency is measured directly on CPU; human baseline and verification times use explicit configurable municipal inspection parameters.",
            "manual_base_sec_per_image": assumptions.manual_base_sec_per_image,
            "manual_sec_per_box": assumptions.manual_sec_per_box,
            "ai_clean_spotcheck_sec": assumptions.ai_clean_spotcheck_sec,
            "ai_confirmed_review_sec": assumptions.ai_confirmed_review_sec,
            "ai_uncertain_full_review_sec": assumptions.ai_uncertain_full_review_sec,
        },
    }


def run_benchmark(
    test_images_dir: Path,
    test_labels_dir: Path,
    checkpoint_path: Path = MODELS_DIR / "best.pt",
    imgsz: int = 320,
    prio_config: PrioritizationConfig | None = None,
    assumptions: BenchmarkAssumptions | None = None,
    output_dir: Path = BENCHMARK_DIR,
    max_images: int | None = None,
) -> dict[str, object]:
    if not test_images_dir.exists():
        raise FileNotFoundError(f"Test images directory not found: {test_images_dir}")

    cfg = prio_config or PrioritizationConfig(confirm_threshold=0.25, uncertain_low_threshold=0.10)
    timing = assumptions or BenchmarkAssumptions()

    img_paths = sorted(p for p in test_images_dir.iterdir() if p.is_file())
    if max_images is not None:
        img_paths = img_paths[:max_images]
    if not img_paths:
        raise FileNotFoundError(f"No test images found in {test_images_dir}")

    rows: list[dict[str, object]] = []
    for img_p in img_paths:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_ground_truth_xyxy(test_labels_dir / f"{img_p.stem}.txt", w, h)

        inf = run_inference(img, checkpoint_path=checkpoint_path, imgsz=imgsz, config=cfg)

        preds = [
            (d.class_id, d.confidence, np.array(d.bbox_xyxy, dtype=np.float32))
            for d in inf.detections
        ]
        counts = match_predictions_to_ground_truth(
            preds, gt, conf_threshold=cfg.uncertain_low_threshold, iou_threshold=0.50
        )
        tp = sum(counts[c]["tp"] for c in CLASSES)
        fp = sum(counts[c]["fp"] for c in CLASSES)
        fn = sum(counts[c]["fn"] for c in CLASSES)

        manual_sec = timing.manual_base_sec_per_image + timing.manual_sec_per_box * len(gt)
        if inf.decision.human_verification_required:
            verify_sec = timing.ai_uncertain_full_review_sec
        elif inf.detections:
            verify_sec = timing.ai_confirmed_review_sec
        else:
            verify_sec = timing.ai_clean_spotcheck_sec

        ai_inf_sec = inf.inference_time_ms / 1000.0
        rows.append(
            {
                "image": img_p.name,
                "gt_boxes": len(gt),
                "num_detections": len(inf.detections),
                "confirmed_detections": inf.decision.confirmed_count,
                "above_threshold_detections": inf.decision.above_threshold_count,
                "uncertain_detections": inf.decision.uncertain_count,
                "priority": inf.decision.priority,
                "human_verification_required": inf.decision.human_verification_required,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "manual_time_sec": round(manual_sec, 2),
                "ai_inference_time_sec": round(ai_inf_sec, 4),
                "human_verification_time_sec": round(verify_sec, 2),
                "total_ai_assisted_time_sec": round(ai_inf_sec + verify_sec, 4),
            }
        )

    summary = compute_workflow_metrics(rows, timing)
    meta = get_model_metadata(checkpoint_path)
    summary["benchmark_timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    summary["model_version_sha256"] = meta.get("version_tag")
    summary["prioritization_thresholds"] = {
        "uncertain_low_threshold": cfg.uncertain_low_threshold,
        "confirm_threshold": cfg.confirm_threshold,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(output_dir / "benchmark_per_image.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run manual-vs-AI road inspection benchmark.")
    parser.add_argument("--images-dir", type=Path, default=PROCESSED_DATA_DIR / "images" / "test")
    parser.add_argument("--labels-dir", type=Path, default=PROCESSED_DATA_DIR / "labels" / "test")
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "best.pt")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--uncertain-low", type=float, default=0.10)
    parser.add_argument("--confirm-thresh", type=float, default=0.25)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    summary = run_benchmark(
        test_images_dir=args.images_dir,
        test_labels_dir=args.labels_dir,
        checkpoint_path=args.checkpoint,
        imgsz=args.imgsz,
        prio_config=PrioritizationConfig(
            confirm_threshold=args.confirm_thresh,
            uncertain_low_threshold=args.uncertain_low,
        ),
        max_images=args.max_images,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
