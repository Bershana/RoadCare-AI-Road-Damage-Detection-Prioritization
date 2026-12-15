"""Unit tests for IoU matching, TP/FP/FN counting, and validation threshold selection."""

from __future__ import annotations

import numpy as np

from roadcare.evaluate import (
    compute_iou_xyxy,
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
