"""Transparent multi-factor inspection prioritization and human-in-the-loop verification rules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from roadcare.config import CLASSES, ROAD_TIER_MULTIPLIERS, PrioritizationConfig


@dataclass
class Detection:
    class_id: int
    code: str
    class_name: str
    label: str
    confidence: float
    bbox_xyxy: list[float]
    rel_area: float
    verification_status: str
    risk_contribution: float
    spatial_cell: str = "r1c1"

    @property
    def severity_contribution(self) -> float:
        """Backward-compatible alias referencing risk contribution."""
        return self.risk_contribution


@dataclass
class PrioritizationDecision:
    priority: str
    priority_score: float
    human_verification_required: bool
    human_review_state: str
    uncertain_count: int
    above_threshold_count: int
    detection_count: int
    spatial_dispersion: float
    grid_cells_occupied: int
    image_uncertainty_score: float
    road_tier: str
    road_tier_multiplier: float
    road_location: str
    reasons: list[str]
    score_breakdown: dict[str, float] = field(default_factory=dict)

    @property
    def confirmed_count(self) -> int:
        """Backward-compatible alias for detections above confidence threshold (still unverified by human)."""
        return self.above_threshold_count

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _compute_grid_cell(bbox_xyxy: list[float], image_width: int, image_height: int) -> str:
    x1, y1, x2, y2 = bbox_xyxy
    cx = max(0.0, min(float(image_width), 0.5 * (x1 + x2)))
    cy = max(0.0, min(float(image_height), 0.5 * (y1 + y2)))
    col = min(2, max(0, int((3.0 * cx) / max(1, image_width))))
    row = min(2, max(0, int((3.0 * cy) / max(1, image_height))))
    return f"r{row}c{col}"


def prioritize_detections(
    raw_detections: list[dict[str, object]],
    image_width: int,
    image_height: int,
    config: PrioritizationConfig | None = None,
    road_tier: str = "local",
    road_location: str = "",
) -> tuple[list[Detection], PrioritizationDecision]:
    cfg = config or PrioritizationConfig()
    tier_key = road_tier.strip().lower()
    if tier_key not in ROAD_TIER_MULTIPLIERS:
        raise ValueError(f"Unsupported road_tier '{road_tier}'. Valid: {sorted(ROAD_TIER_MULTIPLIERS)}")
    tier_meta = ROAD_TIER_MULTIPLIERS[tier_key]
    tier_mult = float(tier_meta["multiplier"])

    img_area = max(1, image_width * image_height)
    detections: list[Detection] = []
    reasons: list[str] = []

    base_risk_sum = 0.0
    uncertain_count = 0
    above_threshold_count = 0
    has_high_conf_pothole = False
    occupied_cells: set[str] = set()
    det_uncertainties: list[float] = []

    for det in raw_detections:
        conf = float(det["confidence"])
        if conf < cfg.uncertain_low_threshold:
            continue

        cid = int(det["class_id"])
        if cid not in CLASSES:
            continue
        cls_meta = CLASSES[cid]
        x1, y1, x2, y2 = (float(v) for v in det["bbox_xyxy"])  # type: ignore[iterable]
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        rel_area = min(1.0, box_area / img_area)
        cell = _compute_grid_cell([x1, y1, x2, y2], image_width=image_width, image_height=image_height)
        occupied_cells.add(cell)

        is_above_thresh = conf >= cfg.confirm_threshold
        # AI detections are never treated as human-confirmed prior to inspector review.
        status = "AI-Detected (Unverified)" if is_above_thresh else "Uncertain (Review Required)"
        if is_above_thresh:
            above_threshold_count += 1
            conf_factor = 1.0
            det_unc = max(0.0, 0.25 * (1.0 - min(1.0, conf)))
            if cid == 3:
                has_high_conf_pothole = True
        else:
            uncertain_count += 1
            conf_ratio = conf / max(1e-6, cfg.confirm_threshold)
            conf_factor = 0.55 + 0.45 * min(1.0, max(0.0, conf_ratio))
            det_unc = min(1.0, max(0.0, 1.0 - conf_ratio * 0.65))

        det_uncertainties.append(det_unc)
        weight = float(cls_meta["severity_weight"])
        # Intentionally decoupled from raw bbox pixel area (which depends on camera zoom/angle, not physical depth).
        contribution = round(weight * conf_factor, 3)
        base_risk_sum += contribution

        detections.append(
            Detection(
                class_id=cid,
                code=str(cls_meta["code"]),
                class_name=str(cls_meta["name"]),
                label=str(cls_meta["label"]),
                confidence=round(conf, 4),
                bbox_xyxy=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                rel_area=round(rel_area, 4),
                verification_status=status,
                risk_contribution=contribution,
                spatial_cell=cell,
            )
        )

    detections.sort(key=lambda d: (d.risk_contribution, d.confidence), reverse=True)
    det_count = len(detections)
    grid_cells = len(occupied_cells)
    spatial_dispersion = round(grid_cells / 9.0, 3)

    if det_count == 0:
        count_density_factor = 1.0
        spatial_factor = 1.0
        image_uncertainty = 0.0
        priority_score = 0.0
        priority = "ROUTINE"
        reasons.append("No road distress detected above inspection confidence floor.")
    else:
        count_density_factor = round(1.0 + min(cfg.count_saturation_cap, 0.08 * max(0, det_count - 1)), 3)
        spatial_factor = round(1.0 + cfg.spatial_dispersion_weight * (max(0, grid_cells - 1) / 8.0), 3)
        priority_score = round(base_risk_sum * count_density_factor * spatial_factor * tier_mult, 3)

        uncertain_frac = uncertain_count / det_count
        mean_det_unc = sum(det_uncertainties) / det_count
        image_uncertainty = round(min(1.0, max(0.0, 0.60 * mean_det_unc + 0.40 * uncertain_frac)), 3)

        if has_high_conf_pothole or priority_score >= cfg.high_priority_score:
            priority = "HIGH"
            if has_high_conf_pothole:
                reasons.append(
                    "High-confidence Pothole (D40) candidate flagged — prioritized field inspection recommended."
                )
            if priority_score >= cfg.high_priority_score:
                reasons.append(
                    f"Composite inspection urgency score ({priority_score:.2f}) >= HIGH threshold ({cfg.high_priority_score:.2f})."
                )
        elif priority_score >= cfg.medium_priority_score:
            priority = "MEDIUM"
            reasons.append(
                f"Composite inspection urgency score ({priority_score:.2f}) >= MEDIUM threshold ({cfg.medium_priority_score:.2f})."
            )
        else:
            priority = "LOW"
            reasons.append(
                f"Localized or lower-risk distress candidate (score {priority_score:.2f} < {cfg.medium_priority_score:.2f}); schedule routine verification."
            )

        if tier_key != "local":
            reasons.append(
                f"Corridor priority adjusted for {tier_meta['label']} ({tier_mult:.2f}× weight)."
            )
        if grid_cells > 1:
            reasons.append(
                f"Spatial distribution spans {grid_cells}/9 road-frame zones (dispersion {spatial_dispersion:.2f})."
            )

    human_review = False
    if uncertain_count > 0:
        human_review = True
        reasons.append(
            f"{uncertain_count} detection(s) fell in uncertain band "
            f"[{cfg.uncertain_low_threshold:.2f}, {cfg.confirm_threshold:.2f}) — human verification required."
        )
    if image_uncertainty >= cfg.uncertainty_escalation_threshold:
        human_review = True
        reasons.append(
            f"Image-level uncertainty index ({image_uncertainty:.2f}) >= {cfg.uncertainty_escalation_threshold:.2f} — inspector review required."
        )
    if priority == "HIGH":
        human_review = True
        reasons.append("HIGH priority candidate requires human inspector verification before dispatch.")

    human_review_state = (
        "Pending Inspector Verification" if human_review else "Optional Spot-Check (AI Unverified)"
    )

    decision = PrioritizationDecision(
        priority=priority,
        priority_score=priority_score,
        human_verification_required=human_review,
        human_review_state=human_review_state,
        uncertain_count=uncertain_count,
        above_threshold_count=above_threshold_count,
        detection_count=det_count,
        spatial_dispersion=spatial_dispersion,
        grid_cells_occupied=grid_cells,
        image_uncertainty_score=image_uncertainty,
        road_tier=tier_key,
        road_tier_multiplier=tier_mult,
        road_location=road_location.strip(),
        reasons=reasons,
        score_breakdown={
            "base_risk_sum": round(base_risk_sum, 3),
            "count_density_factor": count_density_factor,
            "spatial_factor": spatial_factor,
            "road_tier_multiplier": tier_mult,
            "image_uncertainty_score": image_uncertainty,
        },
    )
    return detections, decision
