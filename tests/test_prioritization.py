"""Unit tests for decoupled multi-factor road damage prioritization rules."""

from __future__ import annotations

import pytest

from roadcare.config import PrioritizationConfig
from roadcare.prioritization import prioritize_detections


def test_clean_road_returns_routine_without_human_review() -> None:
    detections, decision = prioritize_detections([], image_width=640, image_height=480)
    assert detections == []
    assert decision.priority == "ROUTINE"
    assert decision.human_verification_required is False
    assert decision.image_uncertainty_score == 0.0
    assert decision.spatial_dispersion == 0.0


def test_above_threshold_pothole_is_unverified_and_escalates_to_high() -> None:
    cfg = PrioritizationConfig(confirm_threshold=0.40, uncertain_low_threshold=0.15)
    raw = [{"class_id": 3, "confidence": 0.72, "bbox_xyxy": [100, 100, 220, 220]}]
    detections, decision = prioritize_detections(raw, image_width=640, image_height=480, config=cfg)
    assert len(detections) == 1
    assert detections[0].verification_status == "AI-Detected (Unverified)"
    assert "Auto-Confirmed" not in detections[0].verification_status
    assert "safety hazard" not in " ".join(decision.reasons).lower()
    assert decision.priority == "HIGH"
    assert decision.human_verification_required is True
    assert decision.above_threshold_count == 1
    assert decision.uncertain_count == 0


def test_uncertain_detection_requires_human_verification_and_scores_uncertainty() -> None:
    cfg = PrioritizationConfig(confirm_threshold=0.40, uncertain_low_threshold=0.15)
    raw = [{"class_id": 0, "confidence": 0.24, "bbox_xyxy": [50, 50, 100, 200]}]
    detections, decision = prioritize_detections(raw, image_width=640, image_height=480, config=cfg)
    assert len(detections) == 1
    assert detections[0].verification_status == "Uncertain (Review Required)"
    assert decision.human_verification_required is True
    assert decision.uncertain_count == 1
    assert decision.image_uncertainty_score > 0.5
    assert decision.priority == "LOW"


def test_priority_score_decoupled_from_raw_bbox_pixel_area() -> None:
    cfg = PrioritizationConfig(confirm_threshold=0.40, uncertain_low_threshold=0.15)
    small_box = [{"class_id": 2, "confidence": 0.65, "bbox_xyxy": [10, 10, 40, 40]}]
    large_box = [{"class_id": 2, "confidence": 0.65, "bbox_xyxy": [10, 10, 300, 300]}]
    _, dec_small = prioritize_detections(small_box, image_width=640, image_height=480, config=cfg)
    _, dec_large = prioritize_detections(large_box, image_width=640, image_height=480, config=cfg)
    assert dec_small.priority_score == dec_large.priority_score


def test_spatial_dispersion_and_road_tier_amplify_urgency() -> None:
    cfg = PrioritizationConfig(confirm_threshold=0.40, uncertain_low_threshold=0.15)
    clustered = [
        {"class_id": 1, "confidence": 0.60, "bbox_xyxy": [20, 20, 60, 60]},
        {"class_id": 1, "confidence": 0.60, "bbox_xyxy": [30, 30, 70, 70]},
    ]
    dispersed = [
        {"class_id": 1, "confidence": 0.60, "bbox_xyxy": [20, 20, 60, 60]},
        {"class_id": 1, "confidence": 0.60, "bbox_xyxy": [500, 400, 580, 460]},
    ]
    _, dec_cluster = prioritize_detections(clustered, image_width=640, image_height=480, config=cfg, road_tier="local")
    _, dec_disp = prioritize_detections(
        dispersed, image_width=640, image_height=480, config=cfg, road_tier="arterial", road_location="Oak Ave & 5th"
    )
    assert dec_cluster.grid_cells_occupied == 1
    assert dec_disp.grid_cells_occupied == 2
    assert dec_disp.spatial_dispersion > dec_cluster.spatial_dispersion
    assert dec_disp.priority_score > dec_cluster.priority_score
    assert dec_disp.road_tier == "arterial"
    assert dec_disp.road_location == "Oak Ave & 5th"


def test_invalid_road_tier_raises() -> None:
    with pytest.raises(ValueError):
        prioritize_detections([], image_width=320, image_height=320, road_tier="highway_invalid")
