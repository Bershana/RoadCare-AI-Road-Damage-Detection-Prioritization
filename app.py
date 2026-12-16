"""RoadCare AI — Streamlit Dashboard for Road Damage Detection, Prioritization & MLOps."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from roadcare.benchmark import compute_workflow_metrics, run_benchmark
from roadcare.config import (
    ARTIFACTS_DIR,
    BENCHMARK_DIR,
    BenchmarkAssumptions,
    CLASSES,
    EVAL_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PrioritizationConfig,
    ROAD_TIER_MULTIPLIERS,
    SAMPLE_DATA_DIR,
)
from roadcare.evaluate import load_ground_truth_xyxy
from roadcare.inference import decode_image_bytes, get_model_metadata, run_inference

st.set_page_config(
    page_title="RoadCare AI — Road Damage Inspection",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .priority-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.04em;
    }
    .prio-HIGH { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .prio-MEDIUM { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
    .prio-LOW { background: #E0F2FE; color: #075985; border: 1px solid #7DD3FC; }
    .prio-ROUTINE { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
</style>
""",
    unsafe_allow_html=True,
)

PRIORITY_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "ROUTINE": 3}
REVIEW_OPTIONS = [
    "Pending Inspector Verification",
    "Verified — Schedule Repair",
    "Verified — Monitor Only",
    "Dismissed — False Positive",
]


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _draw_ground_truth_overlay(image_bgr: np.ndarray, label_path: Path) -> np.ndarray:
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    gt_boxes = load_ground_truth_xyxy(label_path, w, h)
    for cid, box in gt_boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (34, 197, 94), 2)
        tag = f"GT {CLASSES[cid]['code']}"
        cv2.putText(canvas, tag, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (34, 197, 94), 2)
    return canvas


def _bgr_to_data_uri(image_bgr: np.ndarray, max_width: int = 1280) -> str:
    h, w = image_bgr.shape[:2]
    resized = image_bgr
    if w > max_width:
        new_h = max(1, int(round(h * (max_width / w))))
        resized = cv2.resize(image_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("Failed to encode image frame for display.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _file_to_data_uri(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def sort_inspection_queue(items: list[dict[str, object]]) -> list[dict[str, object]]:
    """Sort inspection records highest urgency first, then score, then uncertainty."""
    return sorted(
        items,
        key=lambda r: (
            PRIORITY_RANK.get(str(r.get("priority", "ROUTINE")), 9),
            -float(r.get("priority_score", 0.0)),
            -float(r.get("image_uncertainty_score", 0.0)),
        ),
    )


def build_inspection_export(records: list[dict[str, object]]) -> tuple[str, str]:
    """Serialize ranked inspection & human verification records into CSV and JSON strings."""
    if not records:
        return "", "[]"
    flat_rows = [
        {
            "item_id": r["item_id"],
            "timestamp_utc": r["timestamp_utc"],
            "image": r["image_name"],
            "road_location": r["road_location"],
            "road_tier": r["road_tier"],
            "priority": r["priority"],
            "priority_score": r["priority_score"],
            "detections": r["detection_count"],
            "uncertain_detections": r["uncertain_count"],
            "image_uncertainty_score": r["image_uncertainty_score"],
            "spatial_dispersion": r["spatial_dispersion"],
            "cpu_latency_ms": r["inference_time_ms"],
            "model_version": r["model_version"],
            "inspector_status": r["inspector_status"],
            "inspector_notes": r["inspector_notes"],
        }
        for r in records
    ]
    csv_text = pd.DataFrame(flat_rows).to_csv(index=False)
    json_text = json.dumps(records, indent=2)
    return csv_text, json_text


def main() -> None:
    st.title("RoadCare AI — Road Damage Detection & Prioritization")
    st.caption(
        "AI-assisted pavement distress inspection on RDD2022 (CPU inference) with multi-factor maintenance prioritization, human-in-the-loop verification, and MLOps diagnostics."
    )

    if "inspection_history" not in st.session_state:
        st.session_state["inspection_history"] = {}
    if "human_reviews" not in st.session_state:
        st.session_state["human_reviews"] = {}
    if "latency_history" not in st.session_state:
        st.session_state["latency_history"] = []

    eval_report = _load_json(EVAL_DIR / "evaluation_report.json")
    dataset_report = _load_json(PROCESSED_DATA_DIR / "dataset_report_v2.json") or _load_json(
        PROCESSED_DATA_DIR / "dataset_report.json"
    )
    train_config = _load_json(MODELS_DIR / "train_config.json")
    exp_comparison = _load_json(ARTIFACTS_DIR / "experiments" / "experiment_comparison.json")
    checkpoint_path = MODELS_DIR / "best.pt"
    model_meta = get_model_metadata(checkpoint_path, train_config)

    default_uncertain_low = 0.10
    if eval_report:
        default_uncertain_low = float(
            eval_report.get("validation_threshold_selection", {}).get("selected_confidence_threshold", 0.10)
        )

    with st.sidebar:
        st.header("Inspection Controls")
        uncertain_low = st.slider(
            "Detection Floor (Uncertain Low)",
            min_value=0.05,
            max_value=0.50,
            value=default_uncertain_low,
            step=0.01,
            help="Detections below this confidence are filtered out. Defaults to validation F1-calibrated threshold.",
        )
        verify_split = st.slider(
            "Verification Split Threshold",
            min_value=0.10,
            max_value=0.80,
            value=max(0.25, uncertain_low + 0.10),
            step=0.05,
            help="Detections in [Uncertain Low, Verification Split) are flagged Uncertain (Review Required); higher scores stay AI-Detected (Unverified) until human sign-off.",
        )
        if verify_split <= uncertain_low:
            verify_split = round(min(0.90, uncertain_low + 0.05), 2)

        tier_keys = list(ROAD_TIER_MULTIPLIERS.keys())
        selected_tier = st.selectbox(
            "Road Corridor Tier",
            tier_keys,
            format_func=lambda k: f"{ROAD_TIER_MULTIPLIERS[k]['label']} ({ROAD_TIER_MULTIPLIERS[k]['multiplier']:.2f}×)",
        )
        road_location = st.text_input(
            "Road Segment / Location (Optional)",
            value="",
            placeholder="e.g., Main St & 4th Ave (NB)",
        )

        imgsz = int(model_meta.get("imgsz", 320))

        st.divider()
        st.subheader("Prioritization Formula")
        st.markdown(
            """
- **Category Risk Weights**: `D40` Pothole **5.0** | `D20` Alligator **3.5** | `D10` Transverse **2.0** | `D00` Longitudinal **1.5**
- **Decoupled Factors**: `sum(weight × conf_factor) × count_density × spatial_dispersion × road_tier`
- **Pixel Area Policy**: Box area ratio is logged as visual metadata only — never treated as physical distress depth.
- **Urgency Tiers**: **HIGH** (`≥ 6.5` or high-conf `D40`) | **MEDIUM** (`≥ 2.8`) | **LOW** (`> 0`) | **ROUTINE** (`0`)
- **Human Sign-Off**: Mandatory for any uncertain box, high uncertainty index (`≥ 0.55`), or `HIGH` priority.
"""
        )

    prio_cfg = PrioritizationConfig(confirm_threshold=verify_split, uncertain_low_threshold=uncertain_low)

    tab_inspect, tab_benchmark, tab_eval = st.tabs(
        ["🔍 Inspect & Prioritize", "⏱️ Manual vs. AI Benchmark", "📊 Evaluation, Experiments & MLOps"]
    )

    with tab_inspect:
        if not checkpoint_path.exists():
            st.error(f"Trained checkpoint not found at `{checkpoint_path}`. Run training before inference.")
        else:
            col_src_a, col_src_b = st.columns([1.2, 1.0])
            sample_imgs = sorted((SAMPLE_DATA_DIR / "images").glob("*.jpg")) if (SAMPLE_DATA_DIR / "images").exists() else []

            with col_src_a:
                uploaded = st.file_uploader(
                    "Upload single or batch road surface image(s)",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                    accept_multiple_files=True,
                )
            with col_src_b:
                sample_names = ["(None — use uploaded image)"] + [p.name for p in sample_imgs]
                selected_sample = st.selectbox("Or inspect a held-out RDD2022 test sample", sample_names)
                show_gt = st.checkbox("Overlay Ground-Truth boxes (for sample images)", value=False)

            targets: list[tuple[str, str, np.ndarray, Path | None]] = []
            if uploaded:
                for f in uploaded:
                    raw = f.read()
                    try:
                        img_bgr = decode_image_bytes(raw)
                        uid = hashlib.sha1(raw).hexdigest()[:10]
                        targets.append((f"{f.name}_{uid}", f.name, img_bgr, None))
                    except ValueError as exc:
                        st.error(f"{f.name}: {exc}")
            elif selected_sample != "(None — use uploaded image)":
                img_path = SAMPLE_DATA_DIR / "images" / selected_sample
                img_bgr = cv2.imread(str(img_path))
                lbl_path = SAMPLE_DATA_DIR / "labels" / f"{img_path.stem}.txt"
                if img_bgr is not None:
                    targets.append((f"sample_{selected_sample}", selected_sample, img_bgr, lbl_path if lbl_path.exists() else None))
            elif sample_imgs:
                img_path = sample_imgs[0]
                img_bgr = cv2.imread(str(img_path))
                lbl_path = SAMPLE_DATA_DIR / "labels" / f"{img_path.stem}.txt"
                if img_bgr is not None:
                    targets.append((f"sample_{img_path.name}", img_path.name, img_bgr, lbl_path if lbl_path.exists() else None))

            batch_entries: list[dict[str, object]] = []
            for item_id, name, img_bgr, gt_lbl_path in targets:
                result = run_inference(
                    img_bgr,
                    checkpoint_path=checkpoint_path,
                    imgsz=imgsz,
                    config=prio_cfg,
                    road_tier=selected_tier,
                    road_location=road_location,
                )
                dec = result.decision
                st.session_state["latency_history"].append(result.inference_time_ms)
                st.session_state["latency_history"] = st.session_state["latency_history"][-200:]

                review_key = f"{item_id}|{selected_tier}|{road_location.strip()}"
                saved_review = st.session_state["human_reviews"].get(
                    review_key,
                    {
                        "status": "Pending Inspector Verification"
                        if dec.human_verification_required
                        else "Optional Spot-Check (AI Unverified)",
                        "notes": "",
                    },
                )

                entry_record = {
                    "item_id": review_key,
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "image_name": name,
                    "road_location": dec.road_location or "Unspecified",
                    "road_tier": dec.road_tier,
                    "priority": dec.priority,
                    "priority_score": dec.priority_score,
                    "detection_count": dec.detection_count,
                    "uncertain_count": dec.uncertain_count,
                    "image_uncertainty_score": dec.image_uncertainty_score,
                    "spatial_dispersion": dec.spatial_dispersion,
                    "grid_cells_occupied": dec.grid_cells_occupied,
                    "inference_time_ms": result.inference_time_ms,
                    "model_version": result.model_version,
                    "inspector_status": saved_review["status"],
                    "inspector_notes": saved_review["notes"],
                    "score_breakdown": dec.score_breakdown,
                    "reasons": dec.reasons,
                    "detections": [
                        {
                            "code": d.code,
                            "class_name": d.class_name,
                            "confidence": d.confidence,
                            "verification_status": d.verification_status,
                            "risk_contribution": d.risk_contribution,
                            "spatial_cell": d.spatial_cell,
                            "bbox_xyxy": d.bbox_xyxy,
                        }
                        for d in result.detections
                    ],
                }
                st.session_state["inspection_history"][review_key] = entry_record
                batch_entries.append(
                    {
                        **entry_record,
                        "img_bgr": img_bgr,
                        "gt_lbl_path": gt_lbl_path,
                        "result": result,
                    }
                )

            ranked_entries = sort_inspection_queue(batch_entries)

            if ranked_entries:
                st.subheader(f"Ranked Inspection Queue ({len(ranked_entries)} image(s))")
                queue_df = pd.DataFrame(
                    [
                        {
                            "Rank": idx,
                            "Image": r["image_name"],
                            "Location": r["road_location"],
                            "Tier": str(r["road_tier"]).title(),
                            "Priority": r["priority"],
                            "Urgency Score": r["priority_score"],
                            "Uncertainty": r["image_uncertainty_score"],
                            "Spatial Zones": f"{r['grid_cells_occupied']}/9",
                            "Boxes (Uncertain)": f"{r['detection_count']} ({r['uncertain_count']})",
                            "CPU (ms)": r["inference_time_ms"],
                            "Human Verification": r["inspector_status"],
                        }
                        for idx, r in enumerate(ranked_entries, start=1)
                    ]
                )
                st.dataframe(queue_df, width="stretch", hide_index=True)

                all_history = sort_inspection_queue(list(st.session_state["inspection_history"].values()))
                csv_data, json_data = build_inspection_export(all_history)
                dl_col1, dl_col2, dl_col3 = st.columns([1, 1, 2])
                dl_col1.download_button(
                    "Download Inspection Report (CSV)",
                    data=csv_data,
                    file_name="roadcare_inspection_report.csv",
                    mime="text/csv",
                )
                dl_col2.download_button(
                    "Download Inspection Report (JSON)",
                    data=json_data,
                    file_name="roadcare_inspection_report.json",
                    mime="application/json",
                )
                dl_col3.caption(f"Includes {len(all_history)} inspected frame(s) and saved inspector decisions from this session.")

            for idx, item in enumerate(ranked_entries, start=1):
                result = item["result"]
                dec = result.decision
                name = str(item["image_name"])
                review_key = str(item["item_id"])
                img_bgr = item["img_bgr"]
                gt_lbl_path = item["gt_lbl_path"]

                header = f"#{idx} [{dec.priority}] {name} — Score {dec.priority_score:.2f} | {item['inspector_status']}"
                expanded = idx == 1 or len(ranked_entries) <= 2
                with st.expander(header, expanded=expanded):
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Inspection Priority", dec.priority, f"{dec.road_tier.title()} ({dec.road_tier_multiplier:.2f}×)")
                    m2.metric("Urgency Score", f"{dec.priority_score:.2f}", f"Base Risk {dec.score_breakdown.get('base_risk_sum', 0):.2f}")
                    m3.metric("Uncertainty / Dispersion", f"{dec.image_uncertainty_score:.2f}", f"{dec.grid_cells_occupied}/9 grid zones")
                    m4.metric("CPU Inference", f"{result.inference_time_ms:.1f} ms", f"Model {result.model_version}")

                    st.markdown(
                        f'<span class="priority-badge prio-{dec.priority}">PRIORITY: {dec.priority}</span> '
                        f'&nbsp; <strong>Review State:</strong> {item["inspector_status"]}',
                        unsafe_allow_html=True,
                    )

                    if dec.human_verification_required:
                        st.warning("Human Inspector Verification Required: " + " | ".join(dec.reasons))
                    else:
                        st.info("Workflow Rationale: " + " | ".join(dec.reasons))

                    c_orig, c_pred = st.columns(2)
                    orig_vis = (
                        _draw_ground_truth_overlay(img_bgr, gt_lbl_path)
                        if (show_gt and gt_lbl_path is not None)
                        else img_bgr
                    )
                    with c_orig:
                        st.image(
                            _bgr_to_data_uri(orig_vis),
                            caption="Input Image" + (" (with Green GT Boxes)" if show_gt and gt_lbl_path else ""),
                            width="stretch",
                        )
                    with c_pred:
                        st.image(
                            _bgr_to_data_uri(result.annotated_bgr),
                            caption="AI Detections (Dashed Amber = Uncertain / Review Required)",
                            width="stretch",
                        )

                    if result.detections:
                        det_df = pd.DataFrame(
                            [
                                {
                                    "Code": d.code,
                                    "Damage Class": d.label,
                                    "Confidence": round(d.confidence, 3),
                                    "AI Status": d.verification_status,
                                    "Risk Contribution": d.risk_contribution,
                                    "Grid Zone": d.spatial_cell,
                                    "Box Area Ratio (Metadata)": f"{d.rel_area * 100:.2f}%",
                                    "Box [x1, y1, x2, y2]": str(d.bbox_xyxy),
                                }
                                for d in result.detections
                            ]
                        )
                        st.dataframe(det_df, width="stretch", hide_index=True)
                    else:
                        st.caption("No damage boxes detected above the selected confidence floor.")

                    # Interactive Human-in-the-Loop Verification Form
                    v_col1, v_col2, v_col3 = st.columns([1.2, 1.8, 0.8])
                    current_status = str(item["inspector_status"])
                    default_idx = REVIEW_OPTIONS.index(current_status) if current_status in REVIEW_OPTIONS else 0
                    chosen_status = v_col1.selectbox(
                        "Inspector Verification Decision",
                        REVIEW_OPTIONS,
                        index=default_idx,
                        key=f"status_{review_key}",
                    )
                    chosen_notes = v_col2.text_input(
                        "Inspector Notes",
                        value=str(item["inspector_notes"]),
                        placeholder="Confirm damage class, dispatch ticket, or dismiss false positive...",
                        key=f"notes_{review_key}",
                    )
                    v_col3.write("")
                    if v_col3.button("Save Verification", key=f"save_{review_key}"):
                        st.session_state["human_reviews"][review_key] = {
                            "status": chosen_status,
                            "notes": chosen_notes,
                        }
                        if review_key in st.session_state["inspection_history"]:
                            st.session_state["inspection_history"][review_key]["inspector_status"] = chosen_status
                            st.session_state["inspection_history"][review_key]["inspector_notes"] = chosen_notes
                        st.success(f"Saved decision for `{name}`: {chosen_status}")

            with st.expander("Session Prediction & Human Verification History", expanded=False):
                history_rows = sort_inspection_queue(list(st.session_state["inspection_history"].values()))
                if history_rows:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Timestamp (UTC)": r["timestamp_utc"],
                                    "Image": r["image_name"],
                                    "Location": r["road_location"],
                                    "Tier": r["road_tier"],
                                    "Priority": r["priority"],
                                    "Score": r["priority_score"],
                                    "Uncertainty": r["image_uncertainty_score"],
                                    "Boxes": r["detection_count"],
                                    "Inspector Status": r["inspector_status"],
                                    "Notes": r["inspector_notes"],
                                }
                                for r in history_rows
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.caption("No inspections recorded in this session yet.")

    with tab_benchmark:
        st.subheader("Manual vs. AI-Assisted Inspection Benchmark (Held-Out Test Set)")
        st.caption(
            "AI inference latency is measured directly on CPU. Human inspection and verification times use explicit municipal baseline parameters that you can adjust below."
        )

        b_col1, b_col2, b_col3, b_col4, b_col5 = st.columns(5)
        manual_base = b_col1.number_input("Manual base (sec/img)", min_value=2.0, max_value=60.0, value=12.0, step=1.0)
        manual_box = b_col2.number_input("Manual box (sec/box)", min_value=0.5, max_value=20.0, value=3.5, step=0.5)
        ai_clean = b_col3.number_input("AI clean check (sec)", min_value=0.5, max_value=15.0, value=1.5, step=0.5)
        ai_conf = b_col4.number_input("AI confirmed review (sec)", min_value=1.0, max_value=20.0, value=3.0, step=0.5)
        ai_uncert = b_col5.number_input("Uncertain full review (sec)", min_value=2.0, max_value=60.0, value=10.0, step=1.0)

        assumptions = BenchmarkAssumptions(
            manual_base_sec_per_image=manual_base,
            manual_sec_per_box=manual_box,
            ai_clean_spotcheck_sec=ai_clean,
            ai_confirmed_review_sec=ai_conf,
            ai_uncertain_full_review_sec=ai_uncert,
        )

        if st.button("Re-run Live CPU Benchmark on Held-Out Test Images"):
            test_img_dir = PROCESSED_DATA_DIR / "images" / "test"
            test_lbl_dir = PROCESSED_DATA_DIR / "labels" / "test"
            if not test_img_dir.exists() or not any(test_img_dir.glob("*.jpg")):
                with st.spinner("Fetching held-out RDD2022 test split from Hugging Face..."):
                    subprocess.run(
                        [sys.executable, str(PROJECT_ROOT / "scripts" / "download_rdd2022.py"), "--test-only", "--n-test", "60", "--seed", "42"],
                        check=True,
                        env={**os.environ, "PYTHONPATH": str(SRC_DIR)},
                    )
            with st.spinner("Running real CPU inference across held-out test images..."):
                run_benchmark(
                    test_images_dir=test_img_dir,
                    test_labels_dir=test_lbl_dir,
                    checkpoint_path=checkpoint_path,
                    imgsz=imgsz,
                    prio_config=prio_cfg,
                    assumptions=assumptions,
                )
            st.success("Benchmark updated from live CPU measurements.")

        csv_path = BENCHMARK_DIR / "benchmark_per_image.csv"
        if csv_path.exists():
            df_bench = pd.read_csv(csv_path)
            updated_rows = []
            for _, r in df_bench.iterrows():
                manual_t = assumptions.manual_base_sec_per_image + assumptions.manual_sec_per_box * int(r["gt_boxes"])
                if bool(r["human_verification_required"]):
                    ver_t = assumptions.ai_uncertain_full_review_sec
                elif int(r["num_detections"]) > 0:
                    ver_t = assumptions.ai_confirmed_review_sec
                else:
                    ver_t = assumptions.ai_clean_spotcheck_sec
                row_dict = r.to_dict()
                row_dict["manual_time_sec"] = round(manual_t, 2)
                row_dict["human_verification_time_sec"] = round(ver_t, 2)
                row_dict["total_ai_assisted_time_sec"] = round(float(r["ai_inference_time_sec"]) + ver_t, 4)
                updated_rows.append(row_dict)

            summary = compute_workflow_metrics(updated_rows, assumptions)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Manual Time", f"{summary['manual_inspection_time_sec']:.1f} s", f"{summary['manual_throughput_images_per_hour']} img/hr")
            k2.metric("AI-Assisted Total Time", f"{summary['total_ai_assisted_time_sec']:.1f} s", f"{summary['ai_assisted_throughput_images_per_hour']} img/hr")
            k3.metric("Time Reduction", f"{summary['inspection_time_reduction_pct']:.1f}%", f"+{summary['throughput_improvement_pct']:.1f}% throughput")
            k4.metric("Image Flag Coverage vs GT", f"{summary['image_level_flag_coverage_pct']:.1f}%", f"Box IoU@0.5 Recall: {summary['box_detection_coverage_pct']:.1f}%")

            k5, k6, k7, k8 = st.columns(4)
            k5.metric("Measured AI Inference Total", f"{summary['ai_inference_time_sec']:.2f} s", f"{summary['mean_ai_inference_ms_per_image']} ms/img")
            k6.metric("Human Verification Time", f"{summary['human_verification_time_sec']:.1f} s", f"{summary['human_review_flagged_images']}/{summary['num_images']} flagged")
            k7.metric("Damaged / Clean Images", f"{summary['damaged_images_in_sample']} / {summary['clean_images_in_sample']}", f"{summary['total_gt_boxes']} GT boxes")
            k8.metric("TP / FP / FN", f"{summary['true_positives']} / {summary['false_positives']} / {summary['false_negatives']}")

            chart_df = pd.DataFrame(
                {
                    "Workflow": ["Manual Inspection", "AI-Assisted (Inference + Verification)"],
                    "AI Inference (s)": [0.0, summary["ai_inference_time_sec"]],
                    "Human Time (s)": [summary["manual_inspection_time_sec"], summary["human_verification_time_sec"]],
                }
            ).set_index("Workflow")
            st.bar_chart(chart_df)

            with st.expander("Per-Image Benchmark Measurements"):
                st.dataframe(pd.DataFrame(updated_rows), width="stretch", hide_index=True)
        else:
            st.info("No benchmark report found yet. Click the button above to run the held-out test benchmark.")

    with tab_eval:
        st.subheader("Active Model Provenance & Runtime Telemetry (MLOps)")
        latencies = st.session_state.get("latency_history", [])
        mean_lat = f"{np.mean(latencies):.1f} ms" if latencies else "N/A"
        p95_lat = f"{np.percentile(latencies, 95):.1f} ms" if latencies else "N/A"
        ml1, ml2, ml3, ml4 = st.columns(4)
        ml1.metric("Checkpoint Version (SHA-256)", str(model_meta.get("version_tag", "missing")), f"{model_meta.get('size_mb', 0)} MB")
        ml2.metric("Architecture / Input", str(model_meta.get("base_weights", "unknown")), f"imgsz={imgsz} | epochs={model_meta.get('epochs', 0)}")
        ml3.metric("Session CPU Latency (Mean / P95)", mean_lat, f"P95: {p95_lat} ({len(latencies)} calls)")
        ml4.metric("Checkpoint Updated (UTC)", str(model_meta.get("modified_utc", "N/A")))

        st.divider()
        st.subheader("Model Evaluation (Untruncated mAP + Val-Calibrated Held-Out Test)")
        if eval_report:
            val_sel = eval_report["validation_threshold_selection"]
            test_m = eval_report["held_out_test_metrics"]
            overall = test_m["at_selected_threshold"]["overall"]
            val_vs_test = eval_report.get("val_vs_test_comparison", {})
            gap = val_vs_test.get("generalization_gap_val_minus_test", {})

            e1, e2, e3, e4, e5 = st.columns(5)
            e1.metric("Selected Val Threshold", f"{val_sel['selected_confidence_threshold']:.2f}")
            e2.metric("Test mAP@50", f"{test_m['ultralytics_map50']:.4f}", f"Val: {val_sel.get('val_map50', 0):.4f}")
            e3.metric("Test mAP@50-95", f"{test_m['ultralytics_map50_95']:.4f}", f"Gap: {gap.get('map50_delta', 0):+.4f}")
            e4.metric("Test Precision / Recall", f"{overall['precision']:.3f} / {overall['recall']:.3f}")
            e5.metric("Test F1 (TP/FP/FN)", f"{overall['f1']:.3f}", f"{overall['tp']}/{overall['fp']}/{overall['fn']}")

            per_class_rows = []
            for cname, vals in test_m["at_selected_threshold"]["per_class"].items():
                per_class_rows.append(
                    {
                        "Code": vals["code"],
                        "Class": cname,
                        "Support (GT)": vals["support"],
                        "TP": vals["tp"],
                        "FP": vals["fp"],
                        "FN": vals["fn"],
                        "Precision": vals["precision"],
                        "Recall": vals["recall"],
                        "F1": vals["f1"],
                        "AP@50": vals.get("ap50", 0.0),
                        "AP@50-95": vals.get("ap50_95", 0.0),
                    }
                )
            st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)

            p_col1, p_col2 = st.columns(2)
            curves_png = EVAL_DIR / "training_curves.png"
            sweep_png = EVAL_DIR / "threshold_sweep.png"
            per_cls_png = EVAL_DIR / "per_class_metrics.png"
            conf_png = EVAL_DIR / "confusion_matrix.png"
            err_png = EVAL_DIR / "error_analysis.png"
            iou_png = EVAL_DIR / "iou_sensitivity.png"
            if curves_png.exists():
                p_col1.image(_file_to_data_uri(curves_png), caption="Training & Validation Curves", width="stretch")
            if sweep_png.exists():
                p_col2.image(_file_to_data_uri(sweep_png), caption="Validation Confidence Threshold Selection", width="stretch")

            d_col1, d_col2 = st.columns(2)
            if conf_png.exists():
                d_col1.image(_file_to_data_uri(conf_png), caption="Held-Out Test Confusion Matrix (incl. Background)", width="stretch")
            if err_png.exists():
                d_col2.image(_file_to_data_uri(err_png), caption="False Positive & False Negative Error Breakdown", width="stretch")

            s_col1, s_col2 = st.columns(2)
            if per_cls_png.exists():
                s_col1.image(_file_to_data_uri(per_cls_png), caption="Held-Out Test Per-Class Metrics", width="stretch")
            if iou_png.exists():
                s_col2.image(_file_to_data_uri(iou_png), caption="IoU Threshold Sensitivity (0.30 / 0.50 / 0.75)", width="stretch")
        else:
            st.info("Run `python -m roadcare.evaluate` to populate held-out test metrics.")

        st.divider()
        st.subheader("Experiment Leaderboard & Promotion Gate")
        if exp_comparison and exp_comparison.get("experiments"):
            exp_rows = exp_comparison["experiments"]
            completed_rows = [r for r in exp_rows if r.get("status") == "completed"]
            planned_rows = [r for r in exp_rows if r.get("status") != "completed"]
            st.caption(
                f"Ranking Criterion: {exp_comparison.get('selection_criterion', 'val_map50')} | "
                f"Completed runs: {len(completed_rows)} | Planned Colab T4 GPU configs (not executed): {len(planned_rows)}"
            )
            if completed_rows:
                st.markdown("**Executed CPU Experiments**")
                st.dataframe(
                    pd.DataFrame(completed_rows)[
                        [
                            "exp_id",
                            "architecture",
                            "imgsz",
                            "epochs",
                            "optimizer",
                            "oversampled_train",
                            "val_map50",
                            "val_f1",
                            "selected_conf",
                            "test_map50",
                            "test_precision",
                            "test_recall",
                            "test_f1",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )
            exp_png = ARTIFACTS_DIR / "experiments" / "experiment_comparison.png"
            if exp_png.exists():
                st.image(_file_to_data_uri(exp_png), caption="Executed Experiment Comparison (Validation vs. Test)", width="stretch")
            if planned_rows:
                with st.expander("Planned Colab T4 GPU Suite (Not Yet Executed)"):
                    st.dataframe(
                        pd.DataFrame(planned_rows)[
                            [
                                "exp_id",
                                "status",
                                "architecture",
                                "imgsz",
                                "epochs",
                                "optimizer",
                                "augment_preset",
                                "oversampled_train",
                                "cls_gain",
                                "dataset_split",
                            ]
                        ],
                        width="stretch",
                        hide_index=True,
                    )
        else:
            st.info("Run `python -m roadcare.experiments` to generate experiment comparison artifacts.")

        st.divider()
        st.subheader("RDD2022 Dataset Audit, Licensing & Limitations")
        if dataset_report:
            st.write(
                f"**Source:** {dataset_report['source_citation']} | "
                f"**License:** `{dataset_report['license']}` | "
                f"**Zero-Leakage Check:** `{dataset_report['leakage_check_passed']}`"
            )
            split_rows = []
            for sname, sinfo in dataset_report["splits"].items():
                split_rows.append(
                    {
                        "Split": sname,
                        "Images": sinfo["num_images"],
                        "Damaged": sinfo["damaged_images"],
                        "Clean Frames": sinfo["empty_clean_images"],
                        "Total Boxes": sinfo["num_boxes"],
                        **sinfo["class_distribution"],
                    }
                )
            st.dataframe(pd.DataFrame(split_rows), width="stretch", hide_index=True)
            dist_v2_png = PROCESSED_DATA_DIR / "dataset_distributions_v2.png"
            dist_png = dist_v2_png if dist_v2_png.exists() else (PROCESSED_DATA_DIR / "dataset_distributions.png")
            if dist_png.exists():
                st.image(_file_to_data_uri(dist_png), caption="Dataset Class & Country Split Distribution", width="stretch")
            for lim in dataset_report.get("limitations", []):
                st.markdown(f"- {lim}")
        st.markdown(
            "- **Prototype Scope Note:** Local weights were fine-tuned on CPU (`180` train images, `320px`) for reproducibility without a GPU. Use `notebooks/train_colab.ipynb` on a free Colab T4 GPU (`4,000+` images, `640px`, `50-60` epochs) for production-scale recall."
        )


if __name__ == "__main__":
    main()
