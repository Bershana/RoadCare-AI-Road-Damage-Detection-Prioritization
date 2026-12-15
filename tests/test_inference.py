"""Unit tests for image decoding, drawing, and CPU inference."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from roadcare.config import MODELS_DIR, PrioritizationConfig
from roadcare.inference import decode_image_bytes, draw_detections, run_inference
from roadcare.prioritization import Detection


def test_decode_image_bytes_valid_and_invalid() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    decoded = decode_image_bytes(buf.tobytes())
    assert decoded.shape == (64, 64, 3)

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
            verification_status="Auto-Confirmed",
            severity_contribution=12.35,
        ),
        Detection(
            class_id=0,
            code="D00",
            class_name="longitudinal_crack",
            label="Longitudinal Crack",
            confidence=0.18,
            bbox_xyxy=[110.0, 30.0, 140.0, 170.0],
            rel_area=0.105,
            verification_status="Needs Human Verification",
            severity_contribution=2.54,
        ),
    ]
    out = draw_detections(img, dets)
    assert out.shape == img.shape
    assert np.any(out != img)


def test_run_inference_on_trained_checkpoint() -> None:
    ckpt = MODELS_DIR / "best.pt"
    if not ckpt.exists():
        pytest.skip("Trained checkpoint not present yet")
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
    assert res.annotated_bgr.shape == (320, 320, 3)
