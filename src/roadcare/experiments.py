"""Systematic experiment tracking, reproducibility, and model comparison for RoadCare AI."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from roadcare.config import ARTIFACTS_DIR, EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from roadcare.evaluate import evaluate_model
from roadcare.train import train_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("roadcare.experiments")

BASELINE_DIR = ARTIFACTS_DIR / "baseline"
EXPERIMENTS_DIR = ARTIFACTS_DIR / "experiments"


@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    description: str
    weights: str
    imgsz: int
    epochs: int
    batch: int
    optimizer: str
    lr0: float
    lrf: float
    augment_preset: str
    cls_gain: float
    use_oversampled_train: bool
    patience: int = 15
    seed: int = 42
    target_hardware: str = "cpu"
    dataset_note: str = ""


CPU_LIGHTWEIGHT_SUITE: list[ExperimentSpec] = [
    ExperimentSpec(
        exp_id="exp01_cpu_yolo11n_320_balanced",
        description="Lightweight CPU verification: yolo11n, 320px, 10 epochs, AdamW + country-balanced 180/60/60 + minority oversampling + cls_gain=1.0",
        weights="yolo11n.pt",
        imgsz=320,
        epochs=10,
        batch=8,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        augment_preset="road_standard",
        cls_gain=1.0,
        use_oversampled_train=True,
        patience=8,
        target_hardware="cpu",
        dataset_note="Country-balanced RDD2022 CPU subset (180 train / 60 val / 60 test)",
    ),
]

COLAB_T4_GPU_SUITE: list[ExperimentSpec] = [
    ExperimentSpec(
        exp_id="exp_gpu_01_yolo11n_640_std",
        description="YOLO11n 640px baseline architecture scaled to 50 epochs on Colab T4",
        weights="yolo11n.pt",
        imgsz=640,
        epochs=50,
        batch=16,
        optimizer="auto",
        lr0=0.01,
        lrf=0.01,
        augment_preset="road_standard",
        cls_gain=0.5,
        use_oversampled_train=False,
        patience=15,
        target_hardware="colab_t4_gpu",
        dataset_note="RDD2022 4000/800/800 country-balanced",
    ),
    ExperimentSpec(
        exp_id="exp_gpu_02_yolo11n_640_imbalance",
        description="YOLO11n 640px with AdamW, minority oversampling, heavy road aug, cls_gain=1.0",
        weights="yolo11n.pt",
        imgsz=640,
        epochs=50,
        batch=16,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        augment_preset="road_heavy_imbalance",
        cls_gain=1.0,
        use_oversampled_train=True,
        patience=15,
        target_hardware="colab_t4_gpu",
        dataset_note="RDD2022 4000/800/800 country-balanced",
    ),
    ExperimentSpec(
        exp_id="exp_gpu_03_yolo11s_640_imbalance",
        description="Higher-capacity YOLO11s 640px with AdamW, minority oversampling, heavy road aug",
        weights="yolo11s.pt",
        imgsz=640,
        epochs=60,
        batch=16,
        optimizer="AdamW",
        lr0=0.0015,
        lrf=0.01,
        augment_preset="road_heavy_imbalance",
        cls_gain=1.0,
        use_oversampled_train=True,
        patience=15,
        target_hardware="colab_t4_gpu",
        dataset_note="RDD2022 4000/800/800 country-balanced",
    ),
    ExperimentSpec(
        exp_id="exp_gpu_04_yolov8s_640_imbalance",
        description="Cross-family comparison: YOLOv8s 640px with AdamW, minority oversampling, heavy road aug",
        weights="yolov8s.pt",
        imgsz=640,
        epochs=60,
        batch=16,
        optimizer="AdamW",
        lr0=0.0015,
        lrf=0.01,
        augment_preset="road_heavy_imbalance",
        cls_gain=1.0,
        use_oversampled_train=True,
        patience=15,
        target_hardware="colab_t4_gpu",
        dataset_note="RDD2022 4000/800/800 country-balanced",
    ),
]


def _extract_metrics_row(
    exp_id: str,
    description: str,
    status: str,
    is_baseline: bool,
    train_cfg: dict[str, object],
    eval_report: dict[str, object] | None,
    dataset_split: str,
    target_hardware: str,
) -> dict[str, object]:
    hp = train_cfg.get("hyperparameters", {}) if isinstance(train_cfg, dict) else {}
    row: dict[str, object] = {
        "exp_id": exp_id,
        "status": status,
        "is_baseline": is_baseline,
        "target_hardware": target_hardware,
        "description": description,
        "architecture": train_cfg.get("base_weights", ""),
        "imgsz": hp.get("imgsz", 0),
        "epochs": hp.get("epochs", 0),
        "batch": hp.get("batch", 0),
        "optimizer": hp.get("optimizer", ""),
        "lr0": hp.get("lr0", 0.0),
        "augment_preset": train_cfg.get("augment_preset", "baseline_light"),
        "oversampled_train": bool(train_cfg.get("oversampling_applied", False)),
        "cls_gain": hp.get("cls", 0.5),
        "dataset_split": dataset_split,
        "training_duration_sec": train_cfg.get("training_duration_sec", 0.0),
        "checkpoint_path": train_cfg.get("checkpoint_path", ""),
        "selected_conf": None,
        "val_map50": None,
        "val_map50_95": None,
        "val_f1": None,
        "test_map50": None,
        "test_map50_95": None,
        "test_precision": None,
        "test_recall": None,
        "test_f1": None,
        "test_f2": None,
        "test_d40_ap50": None,
    }
    if eval_report:
        val_sel = eval_report.get("validation_threshold_selection", {})
        val_at = val_sel.get("val_at_selected_threshold", {}).get("overall", {})
        test_m = eval_report.get("held_out_test_metrics", {})
        test_overall = test_m.get("at_selected_threshold", {}).get("overall", {})
        pothole = test_m.get("at_selected_threshold", {}).get("per_class", {}).get("pothole", {})
        row.update(
            {
                "selected_conf": val_sel.get("selected_confidence_threshold"),
                "val_map50": val_sel.get("val_map50"),
                "val_map50_95": val_sel.get("val_map50_95"),
                "val_f1": val_at.get("f1"),
                "test_map50": test_m.get("ultralytics_map50"),
                "test_map50_95": test_m.get("ultralytics_map50_95"),
                "test_precision": test_overall.get("precision"),
                "test_recall": test_overall.get("recall"),
                "test_f1": test_overall.get("f1"),
                "test_f2": test_overall.get("f2"),
                "test_d40_ap50": pothole.get("ap50"),
            }
        )
    return row


def register_baseline_experiment(
    baseline_dir: Path = BASELINE_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
) -> Path | None:
    """Import preserved baseline into the experiment leaderboard without modifying baseline files."""
    train_cfg_path = baseline_dir / "train_config.json"
    eval_path = baseline_dir / "evaluation_report_audited.json"
    if not eval_path.exists():
        eval_path = baseline_dir / "evaluation_report_original.json"
    if not train_cfg_path.exists() or not eval_path.exists():
        return None

    train_cfg = json.loads(train_cfg_path.read_text(encoding="utf-8"))
    eval_report = json.loads(eval_path.read_text(encoding="utf-8"))

    exp_dir = experiments_dir / "exp00_baseline_cpu"
    exp_dir.mkdir(parents=True, exist_ok=True)
    record = _extract_metrics_row(
        exp_id="exp00_baseline_cpu",
        description="Original baseline: yolo11n, 320px, 6 epochs on 180 train / 60 val / 60 test (audited mAP)",
        status="completed",
        is_baseline=True,
        train_cfg=train_cfg,
        eval_report=eval_report,
        dataset_split="180 train / 60 val / 60 test (pre-fix 5-country train)",
        target_hardware="cpu",
    )
    record_path = exp_dir / "experiment_record.json"
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record_path


def run_experiment(
    spec: ExperimentSpec,
    data_yaml: Path,
    experiments_dir: Path = EXPERIMENTS_DIR,
    device: str | None = None,
    optimize_for: str = "f1",
    min_precision: float = 0.0,
    dataset_split_summary: str = "",
) -> dict[str, object]:
    exp_dir = experiments_dir / spec.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = train_model(
        data_yaml=data_yaml,
        weights=spec.weights,
        epochs=spec.epochs,
        imgsz=spec.imgsz,
        batch=spec.batch,
        device=device,
        seed=spec.seed,
        optimizer=spec.optimizer,
        lr0=spec.lr0,
        lrf=spec.lrf,
        patience=spec.patience,
        cls_gain=spec.cls_gain,
        augment_preset=spec.augment_preset,
        use_oversampled_train=spec.use_oversampled_train,
        run_name=spec.exp_id,
        experiment_dir=exp_dir,
        promote_to_models=False,
    )

    # Always evaluate on clean un-oversampled val and held-out test splits in data_yaml
    eval_report = evaluate_model(
        checkpoint_path=exp_dir / "best.pt",
        data_yaml=data_yaml,
        imgsz=spec.imgsz,
        output_dir=exp_dir,
        device=device,
        optimize_for=optimize_for,
        min_precision=min_precision,
        report_filename="evaluation_report.json",
    )

    split_desc = dataset_split_summary or spec.dataset_note
    record = _extract_metrics_row(
        exp_id=spec.exp_id,
        description=spec.description,
        status="completed",
        is_baseline=False,
        train_cfg=train_cfg,
        eval_report=eval_report,
        dataset_split=split_desc,
        target_hardware=spec.target_hardware,
    )
    record["spec"] = asdict(spec)
    (exp_dir / "experiment_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _plot_experiment_comparison(completed_df: pd.DataFrame, out_path: Path) -> None:
    if completed_df.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=130)

    labels = [str(x).replace("exp00_", "").replace("exp01_", "") for x in completed_df["exp_id"]]
    x = np.arange(len(labels))
    w = 0.32

    val_map50 = completed_df["val_map50"].fillna(0.0).astype(float)
    test_map50 = completed_df["test_map50"].fillna(0.0).astype(float)
    axes[0].bar(x - w / 2, val_map50, width=w, label="Val mAP@50", color="#0284c7")
    axes[0].bar(x + w / 2, test_map50, width=w, label="Test mAP@50", color="#16a34a")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("mAP@50 (untruncated)")
    axes[0].set_title("Validation vs. Held-Out Test mAP@50")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)

    w3 = 0.25
    axes[1].bar(x - w3, completed_df["test_precision"].fillna(0.0).astype(float), width=w3, label="Test Precision", color="#0ea5e9")
    axes[1].bar(x, completed_df["test_recall"].fillna(0.0).astype(float), width=w3, label="Test Recall", color="#f59e0b")
    axes[1].bar(x + w3, completed_df["test_f1"].fillna(0.0).astype(float), width=w3, label="Test F1", color="#8b5cf6")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Score (at Val-calibrated Threshold)")
    axes[1].set_title("Held-Out Test Precision / Recall / F1")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def build_leaderboard(
    experiments_dir: Path = EXPERIMENTS_DIR,
    include_planned_colab_specs: bool = True,
) -> dict[str, object]:
    experiments_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for rec_path in sorted(experiments_dir.glob("*/experiment_record.json")):
        rows.append(json.loads(rec_path.read_text(encoding="utf-8")))

    existing_ids = {r["exp_id"] for r in rows}
    if include_planned_colab_specs:
        for spec in COLAB_T4_GPU_SUITE:
            if spec.exp_id in existing_ids:
                continue
            rows.append(
                {
                    "exp_id": spec.exp_id,
                    "status": "planned_gpu_not_executed",
                    "is_baseline": False,
                    "target_hardware": spec.target_hardware,
                    "description": spec.description,
                    "architecture": spec.weights,
                    "imgsz": spec.imgsz,
                    "epochs": spec.epochs,
                    "batch": spec.batch,
                    "optimizer": spec.optimizer,
                    "lr0": spec.lr0,
                    "augment_preset": spec.augment_preset,
                    "oversampled_train": spec.use_oversampled_train,
                    "cls_gain": spec.cls_gain,
                    "dataset_split": spec.dataset_note,
                    "training_duration_sec": None,
                    "checkpoint_path": None,
                    "selected_conf": None,
                    "val_map50": None,
                    "val_map50_95": None,
                    "val_f1": None,
                    "test_map50": None,
                    "test_map50_95": None,
                    "test_precision": None,
                    "test_recall": None,
                    "test_f1": None,
                    "test_f2": None,
                    "test_d40_ap50": None,
                }
            )

    df = pd.DataFrame(rows)
    completed_df = df[df["status"] == "completed"].copy()
    if not completed_df.empty:
        # Model selection strictly uses validation metrics (val_map50, then val_f1)
        completed_df = completed_df.sort_values(
            by=["val_map50", "val_f1"], ascending=[False, False], na_position="last"
        )
        best_exp_id = str(completed_df.iloc[0]["exp_id"])
    else:
        best_exp_id = None

    planned_df = df[df["status"] != "completed"].copy()
    ordered_df = pd.concat([completed_df, planned_df], ignore_index=True)

    csv_path = experiments_dir / "experiment_leaderboard.csv"
    ordered_df.to_csv(csv_path, index=False)

    chart_path = experiments_dir / "experiment_comparison.png"
    _plot_experiment_comparison(completed_df, chart_path)

    summary = {
        "selection_criterion": "Strict validation-first ranking (val_map50, tie-breaker val_f1)",
        "completed_count": int(len(completed_df)),
        "planned_unexecuted_count": int(len(planned_df)),
        "best_completed_exp_id": best_exp_id,
        "leaderboard_csv": str(csv_path),
        "comparison_chart": str(chart_path) if chart_path.exists() else None,
        "experiments": ordered_df.replace({np.nan: None}).to_dict(orient="records"),
    }
    (experiments_dir / "experiment_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def promote_best_experiment(
    experiments_dir: Path = EXPERIMENTS_DIR,
    models_dir: Path = MODELS_DIR,
    eval_dir: Path = EVAL_DIR,
    force: bool = False,
) -> dict[str, object]:
    comp_path = experiments_dir / "experiment_comparison.json"
    if not comp_path.exists():
        raise FileNotFoundError(f"Comparison report not found: {comp_path}")
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    best_id = comp.get("best_completed_exp_id")
    if not best_id:
        raise RuntimeError("No completed experiments available to promote.")
    if best_id in {"exp00_baseline_cpu", "exp00b_baseline_6country_eval"}:
        return {"promoted": False, "reason": "Baseline remains top-ranked completed model.", "active_exp_id": best_id}

    experiments = comp.get("experiments", [])
    best_row = next((r for r in experiments if r.get("exp_id") == best_id), None)
    baseline_rows = [r for r in experiments if r.get("is_baseline") and r.get("status") == "completed"]
    if not force and best_row and baseline_rows:
        best_val_f1 = float(best_row.get("val_f1") or 0.0)
        max_base_val_f1 = max(float(r.get("val_f1") or 0.0) for r in baseline_rows)
        if best_val_f1 < max_base_val_f1:
            return {
                "promoted": False,
                "reason": (
                    f"Promotion gate blocked '{best_id}': val_f1 ({best_val_f1:.4f}) is below "
                    f"baseline val_f1 ({max_base_val_f1:.4f}) despite higher val_map50."
                ),
                "candidate_exp_id": best_id,
                "active_exp_id": "exp00_baseline_cpu",
            }

    src_dir = experiments_dir / best_id
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("best.pt", "train_config.json"):
        if (src_dir / fname).exists():
            shutil.copy2(src_dir / fname, models_dir / fname)
    for fname in (
        "evaluation_report.json",
        "training_results.csv",
        "training_curves.png",
        "threshold_sweep.png",
        "per_class_metrics.png",
        "confusion_matrix.png",
        "error_analysis.png",
        "iou_sensitivity.png",
    ):
        if (src_dir / fname).exists():
            shutil.copy2(src_dir / fname, eval_dir / fname)

    return {"promoted": True, "active_exp_id": best_id}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and compare RoadCare AI training experiments.")
    parser.add_argument("--suite", choices=["cpu_lightweight", "colab_t4_gpu", "leaderboard_only"], default="cpu_lightweight")
    parser.add_argument("--data", type=Path, default=PROCESSED_DATA_DIR / "data.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dataset-note", type=str, default="")
    parser.add_argument("--promote-best", action="store_true")
    args = parser.parse_args()

    register_baseline_experiment()
    if args.suite == "cpu_lightweight":
        for spec in CPU_LIGHTWEIGHT_SUITE:
            run_experiment(spec, data_yaml=args.data, device=args.device, dataset_split_summary=args.dataset_note)
    elif args.suite == "colab_t4_gpu":
        for spec in COLAB_T4_GPU_SUITE:
            run_experiment(spec, data_yaml=args.data, device=args.device or "0", dataset_split_summary=args.dataset_note)

    summary = build_leaderboard()
    if args.promote_best:
        summary["promotion"] = promote_best_experiment()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
