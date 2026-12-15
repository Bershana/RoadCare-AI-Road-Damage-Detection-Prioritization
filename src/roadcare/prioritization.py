"""Transparent rule-based inspection prioritization and uncertain-detection human review logic."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from roadcare.config import CLASSES, PrioritizationConfig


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
    severity_contribution: float


@dataclass
class PrioritizationDecision:
    priority: str
    priority_score: float
    human_verification_required: bool
    uncertain_count: int
    confirmed_count: int
    reasons: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def prioritize_detections(
    raw_detections: list[dict[str, object]],
    image_width: int,
    image_height: int,
    config: PrioritizationConfig | None = None,
) -> tuple[list[Detection], PrioritizationDecision]:
    cfg = config or PrioritizationConfig()
    img_area = max(1, image_width * image_height)

    detections: list[Detection] = []
    reasons: list[str] = []
    total_score = 0.0
    uncertain_count = 0
    confirmed_count = 0
    has_confirmed_pothole = False

    for det in raw_detections:
        conf = float(det["confidence"])
        if conf < cfg.uncertain_low_threshold:
            continue

        cid = int(det["class_id"])
        cls_meta = CLASSES[cid]
        x1, y1, x2, y2 = (float(v) for v in det["bbox_xyxy"])  # type: ignore[iterable]
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        rel_area = min(1.0, box_area / img_area)

        is_confirmed = conf >= cfg.confirm_threshold
        status = "Auto-Confirmed" if is_confirmed else "Needs Human Verification"
        if is_confirmed:
            confirmed_count += 1
            if cid == 3:
                has_confirmed_pothole = True
        else:
            uncertain_count += 1

        weight = float(cls_meta["severity_weight"])
        conf_factor = 1.0 if is_confirmed else 0.75
        contribution = round(weight * (1.0 + cfg.area_multiplier * rel_area) * conf_factor, 3)
        total_score += contribution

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
                severity_contribution=contribution,
            )
        )

    detections.sort(key=lambda d: (d.severity_contribution, d.confidence), reverse=True)
    total_score = round(total_score, 3)

    if not detections:
        priority = "ROUTINE"
        reasons.append("No road distress detected above uncertain threshold.")
    elif has_confirmed_pothole or total_score >= cfg.high_priority_score:
        priority = "HIGH"
        if has_confirmed_pothole:
            reasons.append("Confirmed Pothole (D40) detected — immediate safety hazard escalation.")
        if total_score >= cfg.high_priority_score:
            reasons.append(
                f"Cumulative severity score ({total_score:.2f}) >= HIGH threshold ({cfg.high_priority_score:.2f})."
            )
    elif total_score >= cfg.medium_priority_score:
        priority = "MEDIUM"
        reasons.append(
            f"Cumulative severity score ({total_score:.2f}) >= MEDIUM threshold ({cfg.medium_priority_score:.2f})."
        )
    else:
        priority = "LOW"
        reasons.append(
            f"Minor distress detected (score {total_score:.2f} < {cfg.medium_priority_score:.2f}); schedule routine patching."
        )

    human_review = False
    if uncertain_count > 0:
        human_review = True
        reasons.append(
            f"{uncertain_count} detection(s) fell in uncertain band "
            f"[{cfg.uncertain_low_threshold:.2f}, {cfg.confirm_threshold:.2f}) — human verification required."
        )
    if priority == "HIGH":
        human_review = True
        reasons.append("HIGH priority dispatch requires human inspector sign-off before crew allocation.")

    decision = PrioritizationDecision(
        priority=priority,
        priority_score=total_score,
        human_verification_required=human_review,
        uncertain_count=uncertain_count,
        confirmed_count=confirmed_count,
        reasons=reasons,
    )
    return detections, decision
