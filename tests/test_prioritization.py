"""Unit tests for transparent inspection prioritization rules."""

from __future__ import annotations

from roadcare.config import PrioritizationConfig
from roadcare.prioritization import prioritize_detections


def test_clean_road_returns_routine_without_human_review() -> None:
    detections, decision = prioritize_detections([], image_width=640, image_height=480)
    assert detections == []
    assert decision.priority == "ROUTINE"
    assert decision.human_verification_required is False


def test_confirmed_pothole_escalates_to_high_and_human_signoff() -> None:
    cfg = PrioritizationConfig(confirm_threshold=0.40, uncertain_low_threshold=0.15)
    raw = [{"class_id": 3, "confidence": 0.72, "bbox_xyxy": [100, 100, 220, 220]}]
    detections, decision = prioritize_detections(raw, image_width=640, image_height=480, config=cfg)
    assert len(detections) == 1
    assert detections[0].verification_status == "Auto-Confirmed"
    assert decision.priority == "HIGH"
    assert decision.human_verification_required is True
    assert decision.confirmed_count == 1
    assert decision.uncertain_count == 0


def test_uncertain_detection_requires_human_verification() -> None:
    cfg = PrioritizationConfig(confirm_threshold=0.40, uncertain_low_threshold=0.15)
    raw = [{"class_id": 0, "confidence": 0.24, "bbox_xyxy": [50, 50, 100, 200]}]
    detections, decision = prioritize_detections(raw, image_width=640, image_height=480, config=cfg)
    assert len(detections) == 1
    assert detections[0].verification_status == "Needs Human Verification"
    assert decision.human_verification_required is True
    assert decision.uncertain_count == 1
    assert decision.priority == "LOW"
