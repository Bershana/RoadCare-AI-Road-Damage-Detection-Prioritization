"""Unit tests for manual-vs-AI workflow benchmark math."""

from __future__ import annotations

from roadcare.benchmark import compute_workflow_metrics
from roadcare.config import BenchmarkAssumptions


def test_compute_workflow_metrics_exact_math() -> None:
    assumptions = BenchmarkAssumptions(
        manual_base_sec_per_image=12.0,
        manual_sec_per_box=3.0,
        ai_clean_spotcheck_sec=1.5,
        ai_confirmed_review_sec=3.0,
        ai_uncertain_full_review_sec=10.0,
    )
    rows = [
        {
            "image": "a.jpg",
            "gt_boxes": 2,
            "num_detections": 2,
            "tp": 1,
            "fp": 1,
            "fn": 1,
            "human_verification_required": False,
            "manual_time_sec": 18.0,
            "ai_inference_time_sec": 0.1,
            "human_verification_time_sec": 3.0,
        },
        {
            "image": "b.jpg",
            "gt_boxes": 0,
            "num_detections": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "human_verification_required": False,
            "manual_time_sec": 12.0,
            "ai_inference_time_sec": 0.1,
            "human_verification_time_sec": 1.5,
        },
    ]
    summary = compute_workflow_metrics(rows, assumptions)
    assert summary["manual_inspection_time_sec"] == 30.0
    assert summary["ai_inference_time_sec"] == 0.2
    assert summary["human_verification_time_sec"] == 4.5
    assert summary["total_ai_assisted_time_sec"] == 4.7
    assert summary["box_detection_coverage_pct"] == 50.0
    assert summary["image_level_flag_coverage_pct"] == 100.0
    assert abs(summary["inspection_time_reduction_pct"] - 84.33) < 0.05
    assert summary["throughput_improvement_pct"] > 500.0
