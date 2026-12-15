"""Training entrypoint for RoadCare AI (kept strictly separate from application inference)."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

from roadcare.config import EVAL_DIR, MODELS_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("roadcare.train")


def train_model(
    data_yaml: Path,
    weights: str = "yolo11n.pt",
    epochs: int = 8,
    imgsz: int = 320,
    batch: int = 8,
    device: str | None = None,
    seed: int = 42,
    lr0: float = 0.01,
    patience: int = 10,
    freeze: int = 0,
    workers: int = 0,
    project_dir: Path | None = None,
    run_name: str = "roadcare_yolo",
) -> dict[str, object]:
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    resolved_device = device or ("0" if torch.cuda.is_available() else "cpu")
    runs_dir = project_dir or (PROJECT_ROOT / "runs" / "detect")

    train_kwargs: dict[str, object] = {
        "data": str(data_yaml.resolve()),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": resolved_device,
        "seed": seed,
        "lr0": lr0,
        "patience": patience,
        "freeze": freeze,
        "workers": workers,
        "project": str(runs_dir),
        "name": run_name,
        "exist_ok": True,
        "pretrained": True,
        "optimizer": "auto",
        "cos_lr": True,
        "hsv_h": 0.015,
        "hsv_s": 0.4,
        "hsv_v": 0.35,
        "degrees": 5.0,
        "translate": 0.1,
        "scale": 0.3,
        "fliplr": 0.5,
        "flipud": 0.0,
        "mosaic": 0.5,
        "mixup": 0.0,
        "plots": True,
        "verbose": False,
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

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    target_ckpt = MODELS_DIR / "best.pt"
    shutil.copy2(source_ckpt, target_ckpt)

    results_csv = run_output_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, EVAL_DIR / "training_results.csv")

    config_record = {
        "base_weights": weights,
        "checkpoint_path": str(target_ckpt),
        "device_used": resolved_device,
        "training_duration_sec": elapsed_sec,
        "hyperparameters": train_kwargs,
    }
    (MODELS_DIR / "train_config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")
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
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    summary = train_model(
        data_yaml=args.data,
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        lr0=args.lr0,
        freeze=args.freeze,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
