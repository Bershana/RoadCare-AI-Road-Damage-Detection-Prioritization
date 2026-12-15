"""CPU inference and annotation rendering for RoadCare AI (strictly separate from training)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from roadcare.config import CLASSES, MODELS_DIR, PrioritizationConfig
from roadcare.prioritization import Detection, PrioritizationDecision, prioritize_detections


@dataclass
class InferenceResult:
    image_width: int
    image_height: int
    inference_time_ms: float
    detections: list[Detection]
    decision: PrioritizationDecision
    annotated_bgr: np.ndarray


@lru_cache(maxsize=2)
def load_detector(checkpoint_path: str) -> YOLO:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {path}")
    return YOLO(str(path))


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        raise ValueError("Uploaded image is empty.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3:
        raise ValueError("Unable to decode image. Please upload a valid JPG, PNG, or WebP file.")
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
        if det.verification_status == "Needs Human Verification":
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
) -> InferenceResult:
    if image_bgr is None or image_bgr.ndim != 3:
        raise ValueError("Expected a valid 3-channel BGR image array.")

    ckpt = checkpoint_path or (MODELS_DIR / "best.pt")
    cfg = config or PrioritizationConfig()
    model = load_detector(str(ckpt.resolve()))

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

    detections, decision = prioritize_detections(raw_detections, image_width=w, image_height=h, config=cfg)
    annotated = draw_detections(image_bgr, detections)
    return InferenceResult(
        image_width=w,
        image_height=h,
        inference_time_ms=elapsed_ms,
        detections=detections,
        decision=decision,
        annotated_bgr=annotated,
    )
