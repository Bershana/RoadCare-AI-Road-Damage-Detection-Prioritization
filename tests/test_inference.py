"""Unit tests for image decoding guards, MLOps metadata, drawing, and CPU inference."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from roadcare.config import MODELS_DIR, PrioritizationConfig
from roadcare.inference import (
    decode_image_bytes,
    draw_detections,
    get_model_metadata,
    run_inference,
)
from roadcare.prioritization import Detection


def test_decode_image_bytes_valid_invalid_and_guards() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    decoded = decode_image_bytes(buf.tobytes())
    assert decoded.shape == (64, 64, 3)

    # Size limit guard
    with pytest.raises(ValueError, match="max allowed size"):
        decode_image_bytes(buf.tobytes(), max_bytes=10)

    # Minimum dimension guard (<32 px)
    tiny = np.zeros((16, 64, 3), dtype=np.uint8)
    ok_tiny, buf_tiny = cv2.imencode(".png", tiny)
    assert ok_tiny
    with pytest.raises(ValueError, match="below minimum"):
        decode_image_bytes(buf_tiny.tobytes())

    # Oversized side auto-downscales safely
    big = np.zeros((200, 400, 3), dtype=np.uint8)
    ok_big, buf_big = cv2.imencode(".png", big)
    assert ok_big
    scaled = decode_image_bytes(buf_big.tobytes(), max_side=120)
    assert max(scaled.shape[:2]) == 120

    with pytest.raises(ValueError):
        decode_image_bytes(b"")
    with pytest.raises(ValueError):
        decode_image_bytes(b"corrupt-bytes")


def test_draw_detections_handles_confirmed_and_uncertain() -> None:
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    dets = [
        Detection(
            class_id=3,
            code="D40",
            class_name="pothole",
            label="Pothole",
            confidence=0.82,
            bbox_xyxy=[20.0, 20.0, 90.0, 90.0],
            rel_area=0.1225,
            verification_status="AI-Detected (Unverified)",
            risk_contribution=5.0,
        ),
        Detection(
            class_id=0,
            code="D00",
            class_name="longitudinal_crack",
            label="Longitudinal Crack",
            confidence=0.18,
            bbox_xyxy=[110.0, 30.0, 140.0, 170.0],
            rel_area=0.105,
            verification_status="Uncertain (Review Required)",
            risk_contribution=1.125,
        ),
    ]
    out = draw_detections(img, dets)
    assert out.shape == img.shape
    assert np.any(out != img)


def test_get_model_metadata_and_run_inference() -> None:
    ckpt = MODELS_DIR / "best.pt"
    if not ckpt.exists():
        pytest.skip("Trained checkpoint not present yet")
    meta = get_model_metadata(ckpt, {"base_weights": "yolo11n.pt", "hyperparameters": {"imgsz": 320, "epochs": 6}})
    assert meta["exists"] is True
    assert len(str(meta["sha256"])) == 64
    assert meta["version_tag"] == str(meta["sha256"])[:12]

    sample = np.full((320, 320, 3), 110, dtype=np.uint8)
    res = run_inference(
        sample,
        checkpoint_path=ckpt,
        imgsz=320,
        config=PrioritizationConfig(confirm_threshold=0.25, uncertain_low_threshold=0.10),
    )
    assert res.image_width == 320
    assert res.image_height == 320
    assert res.inference_time_ms > 0.0
    assert res.model_version == meta["version_tag"]
    assert res.annotated_bgr.shape == (320, 320, 3)
