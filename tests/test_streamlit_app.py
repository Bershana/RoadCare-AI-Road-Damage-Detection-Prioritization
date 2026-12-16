"""Integration tests for the RoadCare AI Streamlit dashboard, queue sorting, and exports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import build_inspection_export, sort_inspection_queue


def test_sort_inspection_queue_and_export() -> None:
    records = [
        {
            "item_id": "1",
            "timestamp_utc": "2026-12-16 00:00:00 UTC",
            "image_name": "low.jpg",
            "road_location": "Elm St",
            "road_tier": "local",
            "priority": "LOW",
            "priority_score": 1.5,
            "detection_count": 1,
            "uncertain_count": 1,
            "image_uncertainty_score": 0.6,
            "spatial_dispersion": 0.111,
            "inference_time_ms": 42.0,
            "model_version": "abc123",
            "inspector_status": "Pending Inspector Verification",
            "inspector_notes": "",
        },
        {
            "item_id": "2",
            "timestamp_utc": "2026-12-16 00:00:01 UTC",
            "image_name": "high.jpg",
            "road_location": "Main Ave",
            "road_tier": "arterial",
            "priority": "HIGH",
            "priority_score": 7.2,
            "detection_count": 2,
            "uncertain_count": 0,
            "image_uncertainty_score": 0.12,
            "spatial_dispersion": 0.222,
            "inference_time_ms": 44.0,
            "model_version": "abc123",
            "inspector_status": "Verified — Schedule Repair",
            "inspector_notes": "Dispatched patching crew",
        },
    ]
    ranked = sort_inspection_queue(records)
    assert [r["image_name"] for r in ranked] == ["high.jpg", "low.jpg"]

    csv_text, json_text = build_inspection_export(ranked)
    assert "high.jpg" in csv_text
    assert "Dispatched patching crew" in csv_text
    parsed = json.loads(json_text)
    assert len(parsed) == 2
    assert parsed[0]["priority"] == "HIGH"


def test_streamlit_app_renders_without_exceptions() -> None:
    app_path = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "RoadCare AI" in at.title[0].value
    assert "inspection_history" in at.session_state
    assert len(at.session_state["inspection_history"]) >= 1
