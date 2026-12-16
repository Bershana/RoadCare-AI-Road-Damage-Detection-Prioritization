"""CPU inference, MLOps model metadata, input guards, and annotation rendering."""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from roadcare.config import CLASSES, MODELS_DIR, PrioritizationConfig
from roadcare.prioritization import Detection, PrioritizationDecision, prioritize_detections

logger = logging.getLogger("roadcare.inference")

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB per uploaded image
MIN_IMAGE_SIDE = 32
MAX_IMAGE_SIDE = 4096


@dataclass
class InferenceResult:
    image_width: int
    image_height: int
    inference_time_ms: float
    detections: list[Detection]
    decision: PrioritizationDecision
    annotated_bgr: np.ndarray
    model_version: str = "unknown"


@lru_cache(maxsize=8)
def get_file_sha256(file_path: str, mtime_ns: int, size_bytes: int) -> str:
    """Compute SHA-256 digest cached by path + stat metadata."""
    _ = (mtime_ns, size_bytes)
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_model_metadata(
    checkpoint_path: Path | None = None,
    train_config: dict[str, object] | None = None,
) -> dict[str, object]:
    ckpt = checkpoint_path or (MODELS_DIR / "best.pt")
    if not ckpt.exists():
        return {"exists": False, "path": str(ckpt), "sha256": None, "version_tag": "missing"}

    stat = ckpt.stat()
    sha = get_file_sha256(str(ckpt.resolve()), stat.st_mtime_ns, stat.st_size)
    hp = train_config.get("hyperparameters", {}) if isinstance(train_config, dict) else {}
    return {
        "exists": True,
        "path": str(ckpt),
        "sha256": sha,
        "version_tag": sha[:12],
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "base_weights": train_config.get("base_weights", "yolo11n.pt") if isinstance(train_config, dict) else "unknown",
        "imgsz": hp.get("imgsz", 320) if isinstance(hp, dict) else 320,
        "epochs": hp.get("epochs", 0) if isinstance(hp, dict) else 0,
        "optimizer": hp.get("optimizer", "auto") if isinstance(hp, dict) else "auto",
    }


@lru_cache(maxsize=2)
def load_detector(checkpoint_path: str) -> YOLO:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {path}")
    logger.info("Loading YOLO checkpoint for CPU inference: %s", path)
    return YOLO(str(path))


def decode_image_bytes(
    raw_bytes: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_side: int = MAX_IMAGE_SIDE,
) -> np.ndarray:
    if not raw_bytes:
        raise ValueError("Uploaded image is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Uploaded image exceeds max allowed size ({len(raw_bytes) / (1024 * 1024):.1f} MB > {max_bytes / (1024 * 1024):.0f} MB)."
        )
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3:
        raise ValueError("Unable to decode image. Please upload a valid JPG, PNG, BMP, or WebP file.")

    h, w = img.shape[:2]
    if min(h, w) < MIN_IMAGE_SIDE:
        raise ValueError(f"Image dimensions ({w}x{h}) are below minimum {MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE} px.")
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        new_w = max(MIN_IMAGE_SIDE, int(round(w * scale)))
        new_h = max(MIN_IMAGE_SIDE, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        logger.info("Resized oversized input image from %dx%d to %dx%d", w, h, new_w, new_h)
    return img


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 10,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for sx, sy, ex, ey in [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]:
        dist = max(1, int(np.hypot(ex - sx, ey - sy)))
        for start in range(0, dist, dash_len * 2):
            end = min(dist, start + dash_len)
            p_start = (int(sx + (ex - sx) * start / dist), int(sy + (ey - sy) * start / dist))
            p_end = (int(sx + (ex - sx) * end / dist), int(sy + (ey - sy) * end / dist))
            cv2.line(img, p_start, p_end, color, thickness)


def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    font_scale = max(0.45, min(0.75, w / 900.0))
    thickness = max(2, int(round(w / 320.0)))

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        color = CLASSES[det.class_id]["color_bgr"]
        if det.verification_status.startswith("Uncertain") or det.verification_status == "Needs Human Verification":
            box_color = (0, 180, 255)
            _draw_dashed_rect(canvas, (x1, y1), (x2, y2), box_color, thickness=thickness)
            tag = f"{det.code} {det.confidence:.2f} [VERIFY]"
        else:
            box_color = color  # type: ignore[assignment]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, thickness=thickness)
            tag = f"{det.code} {det.label} {det.confidence:.2f}"

        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        label_y = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, label_y - th - 6), (min(w, x1 + tw + 8), label_y + baseline), box_color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 23, 42),
            thickness=1,
            lineType=cv2.LINE_AA,
        )
    return canvas


def run_inference(
    image_bgr: np.ndarray,
    checkpoint_path: Path | None = None,
    imgsz: int = 320,
    config: PrioritizationConfig | None = None,
    road_tier: str = "local",
    road_location: str = "",
) -> InferenceResult:
    if image_bgr is None or image_bgr.ndim != 3:
        raise ValueError("Expected a valid 3-channel BGR image array.")

    ckpt = checkpoint_path or (MODELS_DIR / "best.pt")
    cfg = config or PrioritizationConfig()
    resolved_ckpt = ckpt.resolve()
    model = load_detector(str(resolved_ckpt))
    stat = resolved_ckpt.stat()
    version_tag = get_file_sha256(str(resolved_ckpt), stat.st_mtime_ns, stat.st_size)[:12]

    h, w = image_bgr.shape[:2]
    t0 = time.perf_counter()
    yolo_res = model.predict(
        source=image_bgr,
        imgsz=imgsz,
        conf=cfg.uncertain_low_threshold,
        iou=0.50,
        device="cpu",
        verbose=False,
    )[0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    raw_detections: list[dict[str, object]] = []
    if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
        xyxy = yolo_res.boxes.xyxy.cpu().numpy()
        confs = yolo_res.boxes.conf.cpu().numpy()
        clss = yolo_res.boxes.cls.cpu().numpy().astype(int)
        for box, conf, cid in zip(xyxy, confs, clss):
            if int(cid) in CLASSES:
                raw_detections.append(
                    {
                        "class_id": int(cid),
                        "confidence": float(conf),
                        "bbox_xyxy": [float(x) for x in box],
                    }
                )

    detections, decision = prioritize_detections(
        raw_detections,
        image_width=w,
        image_height=h,
        config=cfg,
        road_tier=road_tier,
        road_location=road_location,
    )
    annotated = draw_detections(image_bgr, detections)
    logger.info(
        "inference model=%s imgsz=%d size=%dx%d dets=%d prio=%s unc=%.3f latency_ms=%.2f",
        version_tag,
        imgsz,
        w,
        h,
        len(detections),
        decision.priority,
        decision.image_uncertainty_score,
        elapsed_ms,
    )
    return InferenceResult(
        image_width=w,
        image_height=h,
        inference_time_ms=elapsed_ms,
        detections=detections,
        decision=decision,
        annotated_bgr=annotated,
        model_version=version_tag,
    )
