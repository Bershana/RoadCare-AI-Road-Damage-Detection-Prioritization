"""Unit tests for IoU matching, TP/FP/FN counting, confusion matrix, error analysis, and threshold calibration."""

from __future__ import annotations

import numpy as np

from roadcare.evaluate import (
    analyze_errors,
    compute_confusion_matrix,
    compute_iou_xyxy,
    evaluate_iou_sensitivity,
    match_predictions_to_ground_truth,
    select_threshold_on_validation,
    summarize_counts,
)


def test_iou_computation() -> None:
    a = np.array([0.0, 0.0, 100.0, 100.0], dtype=np.float32)
    b = np.array([50.0, 0.0, 150.0, 100.0], dtype=np.float32)
    assert abs(compute_iou_xyxy(a, b) - (1.0 / 3.0)) < 1e-5


def test_match_predictions_tp_fp_fn() -> None:
    gt = [
        (3, np.array([10.0, 10.0, 60.0, 60.0], dtype=np.float32)),
        (0, np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32)),
    ]
    preds = [
        (3, 0.80, np.array([12.0, 12.0, 58.0, 58.0], dtype=np.float32)),
        (3, 0.55, np.array([14.0, 14.0, 56.0, 56.0], dtype=np.float32)),
        (1, 0.15, np.array([300.0, 300.0, 350.0, 350.0], dtype=np.float32)),
    ]
    counts = match_predictions_to_ground_truth(preds, gt, conf_threshold=0.40, iou_threshold=0.50)
    assert counts[3] == {"tp": 1, "fp": 1, "fn": 0}
    assert counts[0] == {"tp": 0, "fp": 0, "fn": 1}

    summary = summarize_counts(counts)
    assert summary["overall"]["tp"] == 1
    assert summary["overall"]["fp"] == 1
    assert summary["overall"]["fn"] == 1
    assert summary["overall"]["precision"] == 0.5
    assert summary["overall"]["recall"] == 0.5
    assert summary["overall"]["f1"] == 0.5


def test_threshold_selection_picks_best_f1() -> None:
    gt = [(3, np.array([0.0, 0.0, 50.0, 50.0], dtype=np.float32))]
    preds = [
        (3, 0.65, np.array([0.0, 0.0, 50.0, 50.0], dtype=np.float32)),
        (3, 0.25, np.array([200.0, 200.0, 250.0, 250.0], dtype=np.float32)),
    ]
    best_thresh, sweep = select_threshold_on_validation([(preds, gt)], thresholds=[0.20, 0.50])
    assert best_thresh == 0.50
    assert len(sweep) == 2


def test_confusion_matrix_and_error_analysis_breakdown() -> None:
    # Image 640x480
    gt = [
        (3, np.array([20.0, 20.0, 120.0, 120.0], dtype=np.float32)),   # TP (pothole)
        (2, np.array([200.0, 200.0, 300.0, 300.0], dtype=np.float32)), # confused as class 0
        (0, np.array([400.0, 400.0, 420.0, 420.0], dtype=np.float32)), # small FN (missed)
    ]
    preds = [
        (3, 0.80, np.array([22.0, 22.0, 118.0, 118.0], dtype=np.float32)),   # TP class 3
        (3, 0.70, np.array([21.0, 21.0, 119.0, 119.0], dtype=np.float32)),   # duplicate_box class 3
        (0, 0.60, np.array([202.0, 202.0, 298.0, 298.0], dtype=np.float32)), # class_confusion (true=2, pred=0)
        (1, 0.55, np.array([500.0, 10.0, 560.0, 70.0], dtype=np.float32)),   # background_hallucination
    ]
    records = [(preds, gt, 640, 480)]

    cm = compute_confusion_matrix(records, conf_threshold=0.40, iou_threshold=0.50)
    mat = cm["matrix"]
    assert mat[3][3] == 1  # TP pothole
    assert mat[2][0] == 1  # alligator confused as longitudinal
    assert mat[4][1] == 1  # background -> transverse hallucination
    assert mat[4][3] == 1  # duplicate pothole box -> background FP
    assert mat[0][4] == 1  # missed longitudinal -> background FN

    errs = analyze_errors(records, conf_threshold=0.40, iou_threshold=0.50)
    assert errs["false_positive_analysis"]["total_fp"] == 3
    assert errs["false_positive_analysis"]["root_causes"]["duplicate_box"] == 1
    assert errs["false_positive_analysis"]["root_causes"]["class_confusion"] == 1
    assert errs["false_positive_analysis"]["root_causes"]["background_hallucination"] == 1
    assert errs["false_negative_analysis"]["total_fn"] == 2
    assert errs["false_negative_analysis"]["by_box_scale"]["small_lt_1pct"] == 1

    iou_rows = evaluate_iou_sensitivity(records, conf_threshold=0.40, iou_thresholds=(0.30, 0.50, 0.75))
    assert [r["iou_threshold"] for r in iou_rows] == [0.30, 0.50, 0.75]
    assert iou_rows[0]["tp"] >= iou_rows[2]["tp"]
