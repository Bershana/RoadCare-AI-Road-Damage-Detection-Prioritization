"""Unit tests for configurable YOLO training and systematic experiment comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from roadcare.experiments import (
    build_leaderboard,
    promote_best_experiment,
    register_baseline_experiment,
)
from roadcare.train import AUGMENTATION_PRESETS, resolve_training_data_yaml


def test_augmentation_presets_contain_expected_keys() -> None:
    expected = {"baseline_light", "road_standard", "road_heavy_imbalance"}
    assert set(AUGMENTATION_PRESETS.keys()) == expected
    for name, cfg in AUGMENTATION_PRESETS.items():
        assert cfg["flipud"] == 0.0, f"{name} must not invert road gravity orientation"
        assert 0.0 <= cfg["mosaic"] <= 1.0
        assert cfg["close_mosaic"] >= 1


def test_resolve_training_data_yaml_oversamples_train_only(tmp_path: Path) -> None:
    data_root = tmp_path / "processed"
    data_root.mkdir(parents=True)
    data_yaml = data_root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(data_root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "longitudinal_crack", 1: "transverse_crack", 2: "alligator_crack", 3: "pothole"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # Disabled oversampling keeps original data.yaml
    resolved, applied = resolve_training_data_yaml(data_yaml, use_oversampled_train=False)
    assert resolved == data_yaml
    assert applied is False

    # Missing train_balanced.txt falls back cleanly
    resolved_fallback, applied_fallback = resolve_training_data_yaml(data_yaml, use_oversampled_train=True)
    assert resolved_fallback == data_yaml
    assert applied_fallback is False

    # Present train_balanced.txt rewrites train only, leaving val & test untouched
    manifest = data_root / "train_balanced.txt"
    manifest.write_text("/tmp/a.jpg\n/tmp/a.jpg\n/tmp/b.jpg\n", encoding="utf-8")
    out_dir = tmp_path / "exp_out"
    resolved_bal, applied_bal = resolve_training_data_yaml(
        data_yaml, use_oversampled_train=True, output_dir=out_dir
    )
    assert applied_bal is True
    assert resolved_bal == out_dir / "data_balanced.yaml"
    bal_cfg = yaml.safe_load(resolved_bal.read_text(encoding="utf-8"))
    assert bal_cfg["train"] == str(manifest.resolve())
    assert bal_cfg["val"] == "images/val"
    assert bal_cfg["test"] == "images/test"


def test_register_baseline_and_leaderboard_validation_ranking(tmp_path: Path) -> None:
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    (baseline_dir / "train_config.json").write_text(
        json.dumps(
            {
                "base_weights": "yolo11n.pt",
                "checkpoint_path": str(baseline_dir / "best.pt"),
                "training_duration_sec": 198.88,
                "hyperparameters": {"imgsz": 320, "epochs": 6, "batch": 8, "optimizer": "auto", "lr0": 0.01},
            }
        ),
        encoding="utf-8",
    )
    (baseline_dir / "evaluation_report_audited.json").write_text(
        json.dumps(
            {
                "validation_threshold_selection": {
                    "selected_confidence_threshold": 0.05,
                    "val_map50": 0.0388,
                    "val_map50_95": 0.009,
                    "val_at_selected_threshold": {"overall": {"f1": 0.08}},
                },
                "held_out_test_metrics": {
                    "ultralytics_map50": 0.0311,
                    "ultralytics_map50_95": 0.0076,
                    "at_selected_threshold": {
                        "overall": {"precision": 0.0611, "recall": 0.0620, "f1": 0.0615, "f2": 0.0618},
                        "per_class": {"pothole": {"ap50": 0.0082}},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    exp_dir = tmp_path / "experiments"
    rec_path = register_baseline_experiment(baseline_dir=baseline_dir, experiments_dir=exp_dir)
    assert rec_path is not None and rec_path.exists()

    # Add a synthetic completed challenger with higher val_map50 (even if test_map50 weren't looked at for ranking)
    challenger_dir = exp_dir / "exp01_challenger"
    challenger_dir.mkdir(parents=True)
    (challenger_dir / "best.pt").write_bytes(b"fake_ckpt")
    (challenger_dir / "train_config.json").write_text(json.dumps({"base_weights": "yolo11n.pt"}), encoding="utf-8")
    (challenger_dir / "evaluation_report.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (challenger_dir / "experiment_record.json").write_text(
        json.dumps(
            {
                "exp_id": "exp01_challenger",
                "status": "completed",
                "is_baseline": False,
                "target_hardware": "cpu",
                "description": "Challenger",
                "val_map50": 0.125,
                "val_f1": 0.15,
                "test_map50": 0.11,
                "test_precision": 0.2,
                "test_recall": 0.12,
                "test_f1": 0.15,
            }
        ),
        encoding="utf-8",
    )

    summary = build_leaderboard(experiments_dir=exp_dir, include_planned_colab_specs=True)
    assert summary["completed_count"] == 2
    assert summary["planned_unexecuted_count"] == 4
    assert summary["best_completed_exp_id"] == "exp01_challenger"
    assert (exp_dir / "experiment_leaderboard.csv").exists()
    assert (exp_dir / "experiment_comparison.png").exists()

    # Promote winner to temporary models/eval dirs without touching baseline
    models_dir = tmp_path / "models"
    eval_dir = tmp_path / "evaluation"
    promo = promote_best_experiment(experiments_dir=exp_dir, models_dir=models_dir, eval_dir=eval_dir)
    assert promo["promoted"] is True
    assert promo["active_exp_id"] == "exp01_challenger"
    assert (models_dir / "best.pt").read_bytes() == b"fake_ckpt"
    assert (eval_dir / "evaluation_report.json").exists()
    assert (baseline_dir / "evaluation_report_audited.json").exists()

    # Noisy challenger with higher val_map50 (0.20) but worse val_f1 (0.03 < 0.08) must be blocked
    (challenger_dir / "experiment_record.json").write_text(
        json.dumps(
            {
                "exp_id": "exp01_challenger",
                "status": "completed",
                "is_baseline": False,
                "target_hardware": "cpu",
                "description": "Noisy challenger",
                "val_map50": 0.20,
                "val_f1": 0.03,
            }
        ),
        encoding="utf-8",
    )
    build_leaderboard(experiments_dir=exp_dir, include_planned_colab_specs=False)
    blocked = promote_best_experiment(experiments_dir=exp_dir, models_dir=models_dir, eval_dir=eval_dir)
    assert blocked["promoted"] is False
    assert blocked["active_exp_id"] == "exp00_baseline_cpu"
