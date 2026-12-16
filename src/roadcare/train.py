"""Configurable YOLO training pipeline for RoadCare AI (strictly separate from inference)."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

from roadcare.config import EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("roadcare.train")

AUGMENTATION_PRESETS: dict[str, dict[str, float]] = {
    "baseline_light": {
        "hsv_h": 0.015,
        "hsv_s": 0.4,
        "hsv_v": 0.35,
        "degrees": 5.0,
        "translate": 0.1,
        "scale": 0.3,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
        "mosaic": 0.5,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "erasing": 0.0,
        "close_mosaic": 5,
    },
    "road_standard": {
        "hsv_h": 0.015,
        "hsv_s": 0.5,
        "hsv_v": 0.4,
        "degrees": 6.0,
        "translate": 0.1,
        "scale": 0.4,
        "shear": 1.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
        "mosaic": 0.75,
        "mixup": 0.05,
        "copy_paste": 0.0,
        "erasing": 0.1,
        "close_mosaic": 8,
    },
    "road_heavy_imbalance": {
        "hsv_h": 0.02,
        "hsv_s": 0.6,
        "hsv_v": 0.45,
        "degrees": 8.0,
        "translate": 0.12,
        "scale": 0.5,
        "shear": 2.0,
        "perspective": 0.0003,
        "fliplr": 0.5,
        "flipud": 0.0,
        "mosaic": 0.85,
        "mixup": 0.1,
        "copy_paste": 0.15,
        "erasing": 0.15,
        "close_mosaic": 10,
    },
}


def resolve_training_data_yaml(
    data_yaml: Path,
    use_oversampled_train: bool = False,
    output_dir: Path | None = None,
) -> tuple[Path, bool]:
    """Optionally point the train split to train_balanced.txt while leaving val/test intact."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    if not use_oversampled_train:
        return data_yaml, False

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    data_root = Path(cfg["path"])
    manifest = data_root / "train_balanced.txt"
    if not manifest.exists():
        logger.warning("Oversampled manifest %s not found; falling back to standard %s", manifest, data_yaml)
        return data_yaml, False

    balanced_cfg = dict(cfg)
    balanced_cfg["train"] = str(manifest.resolve())
    target_dir = output_dir or data_root
    target_dir.mkdir(parents=True, exist_ok=True)
    balanced_yaml = target_dir / "data_balanced.yaml"
    balanced_yaml.write_text(yaml.safe_dump(balanced_cfg, sort_keys=False), encoding="utf-8")
    return balanced_yaml, True


def train_model(
    data_yaml: Path,
    weights: str = "yolo11n.pt",
    epochs: int = 8,
    imgsz: int = 320,
    batch: int = 8,
    device: str | None = None,
    seed: int = 42,
    optimizer: str = "auto",
    lr0: float = 0.01,
    lrf: float = 0.01,
    warmup_epochs: float = 2.0,
    patience: int = 12,
    freeze: int = 0,
    workers: int = 0,
    cls_gain: float = 0.5,
    box_gain: float = 7.5,
    augment_preset: str = "road_standard",
    use_oversampled_train: bool = False,
    project_dir: Path | None = None,
    run_name: str = "roadcare_yolo",
    experiment_dir: Path | None = None,
    promote_to_models: bool = False,
) -> dict[str, object]:
    if augment_preset not in AUGMENTATION_PRESETS:
        raise ValueError(f"Unknown augment_preset '{augment_preset}'. Valid: {sorted(AUGMENTATION_PRESETS)}")

    resolved_device = device or ("0" if torch.cuda.is_available() else "cpu")
    runs_dir = project_dir or Path("/tmp/roadcare_runs")

    # Resolve optional train-only oversampled manifest without altering val/test
    effective_data_yaml, oversampling_applied = resolve_training_data_yaml(
        data_yaml=data_yaml,
        use_oversampled_train=use_oversampled_train,
        output_dir=experiment_dir,
    )

    aug_params = dict(AUGMENTATION_PRESETS[augment_preset])
    if epochs <= int(aug_params["close_mosaic"]):
        aug_params["close_mosaic"] = max(1, epochs // 3)

    train_kwargs: dict[str, object] = {
        "data": str(effective_data_yaml.resolve()),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": resolved_device,
        "seed": seed,
        "optimizer": optimizer,
        "lr0": lr0,
        "lrf": lrf,
        "warmup_epochs": min(warmup_epochs, max(0.5, epochs * 0.2)),
        "patience": patience,
        "freeze": freeze,
        "workers": workers,
        "cls": cls_gain,
        "box": box_gain,
        "project": str(runs_dir),
        "name": run_name,
        "exist_ok": True,
        "pretrained": True,
        "cos_lr": True,
        "plots": True,
        "verbose": False,
        **aug_params,
    }

    t0 = time.perf_counter()
    model = YOLO(weights)
    model.train(**train_kwargs)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    run_output_dir = runs_dir / run_name
    best_pt = run_output_dir / "weights" / "best.pt"
    last_pt = run_output_dir / "weights" / "last.pt"
    source_ckpt = best_pt if best_pt.exists() else last_pt
    if not source_ckpt.exists():
        raise FileNotFoundError(f"Training completed without checkpoint in {run_output_dir / 'weights'}")

    dest_model_dir = experiment_dir or MODELS_DIR
    dest_eval_dir = experiment_dir or EVAL_DIR
    dest_model_dir.mkdir(parents=True, exist_ok=True)
    dest_eval_dir.mkdir(parents=True, exist_ok=True)

    target_ckpt = dest_model_dir / "best.pt"
    shutil.copy2(source_ckpt, target_ckpt)

    results_csv = run_output_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, dest_eval_dir / "training_results.csv")

    config_record = {
        "base_weights": weights,
        "checkpoint_path": str(target_ckpt),
        "device_used": resolved_device,
        "training_duration_sec": elapsed_sec,
        "augment_preset": augment_preset,
        "oversampling_applied": oversampling_applied,
        "hyperparameters": train_kwargs,
    }
    (dest_model_dir / "train_config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    if promote_to_models and experiment_dir is not None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target_ckpt, MODELS_DIR / "best.pt")
        shutil.copy2(dest_model_dir / "train_config.json", MODELS_DIR / "train_config.json")
        if results_csv.exists():
            shutil.copy2(results_csv, EVAL_DIR / "training_results.csv")

    return config_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RoadCare AI YOLO detector.")
    parser.add_argument("--data", type=Path, default=PROCESSED_DATA_DIR / "data.yaml")
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optimizer", type=str, default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cls-gain", type=float, default=0.5)
    parser.add_argument("--box-gain", type=float, default=7.5)
    parser.add_argument("--augment-preset", choices=sorted(AUGMENTATION_PRESETS), default="road_standard")
    parser.add_argument("--oversample-minority", action="store_true")
    parser.add_argument("--experiment-dir", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default="roadcare_yolo")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()

    summary = train_model(
        data_yaml=args.data,
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        freeze=args.freeze,
        workers=args.workers,
        cls_gain=args.cls_gain,
        box_gain=args.box_gain,
        augment_preset=args.augment_preset,
        use_oversampled_train=args.oversample_minority,
        run_name=args.run_name,
        experiment_dir=args.experiment_dir,
        promote_to_models=args.promote,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
