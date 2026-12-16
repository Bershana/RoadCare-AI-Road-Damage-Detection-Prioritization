"""Central configuration and domain taxonomy for RoadCare AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "samples"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
EVAL_DIR = ARTIFACTS_DIR / "evaluation"
BENCHMARK_DIR = ARTIFACTS_DIR / "benchmark"

CLASSES: dict[int, dict[str, object]] = {
    0: {
        "code": "D00",
        "name": "longitudinal_crack",
        "label": "Longitudinal Crack",
        "severity_weight": 1.5,
        "color_bgr": (255, 191, 0),
        "color_hex": "#00BFFF",
        "description": "Wheel-path linear crack running parallel to road direction.",
    },
    1: {
        "code": "D10",
        "name": "transverse_crack",
        "label": "Transverse Crack",
        "severity_weight": 2.0,
        "color_bgr": (0, 215, 255),
        "color_hex": "#FFD700",
        "description": "Lateral crack running perpendicular to traffic flow.",
    },
    2: {
        "code": "D20",
        "name": "alligator_crack",
        "label": "Alligator Crack",
        "severity_weight": 3.5,
        "color_bgr": (0, 128, 255),
        "color_hex": "#FF8000",
        "description": "Interconnected fatigue cracking indicating structural sub-base stress.",
    },
    3: {
        "code": "D40",
        "name": "pothole",
        "label": "Pothole",
        "severity_weight": 5.0,
        "color_bgr": (48, 48, 255),
        "color_hex": "#FF3030",
        "description": "Surface cavity/depression in pavement wearing course warranting prioritized field inspection.",
    },
}

CLASS_NAMES: list[str] = [str(CLASSES[i]["name"]) for i in sorted(CLASSES)]
NAME_TO_ID: dict[str, int] = {str(v["name"]): k for k, v in CLASSES.items()}
CODE_TO_ID: dict[str, int] = {str(v["code"]): k for k, v in CLASSES.items()}
EXCLUDED_RDD_CODES: set[str] = {"D01", "D11", "D43", "D44", "D50"}
SUPPORTED_IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


ROAD_TIER_MULTIPLIERS: dict[str, dict[str, object]] = {
    "local": {"label": "Local / Residential Street", "multiplier": 1.00},
    "collector": {"label": "Urban Collector / Transit Route", "multiplier": 1.15},
    "arterial": {"label": "Primary Arterial / Emergency Corridor", "multiplier": 1.35},
}


@dataclass(frozen=True)
class PrioritizationConfig:
    confirm_threshold: float = 0.40
    uncertain_low_threshold: float = 0.20
    high_priority_score: float = 6.5
    medium_priority_score: float = 2.8
    count_saturation_cap: float = 0.35
    spatial_dispersion_weight: float = 0.30
    uncertainty_escalation_threshold: float = 0.55


@dataclass(frozen=True)
class BenchmarkAssumptions:
    manual_base_sec_per_image: float = 12.0
    manual_sec_per_box: float = 3.5
    ai_clean_spotcheck_sec: float = 1.5
    ai_confirmed_review_sec: float = 3.0
    ai_uncertain_full_review_sec: float = 10.0
