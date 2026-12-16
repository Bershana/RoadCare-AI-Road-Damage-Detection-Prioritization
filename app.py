"""RoadCare AI — Streamlit Dashboard for Road Damage Detection & Maintenance Prioritization."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TORCH_NUM_THREADS", "2")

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
    BENCHMARK_DIR,
    BenchmarkAssumptions,
    CLASSES,
    EVAL_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PrioritizationConfig,
    SAMPLE_DATA_DIR,
)
from roadcare.evaluate import load_ground_truth_xyxy
from roadcare.inference import decode_image_bytes, run_inference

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


def main() -> None:
    st.title("RoadCare AI — Road Damage Detection & Prioritization")
    st.caption(
        "AI-assisted pavement distress inspection on RDD2022 (CPU inference) with transparent maintenance prioritization and human-in-the-loop verification."
    )

    eval_report = _load_json(EVAL_DIR / "evaluation_report.json")
    dataset_report = _load_json(PROCESSED_DATA_DIR / "dataset_report.json")
    train_config = _load_json(MODELS_DIR / "train_config.json")
    checkpoint_path = MODELS_DIR / "best.pt"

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
            help="Detections below this confidence are ignored. Defaults to validation F1-calibrated threshold.",
        )
        confirm_thresh = st.slider(
            "Auto-Confirm Threshold",
            min_value=0.10,
            max_value=0.80,
            value=max(0.25, uncertain_low + 0.10),
            step=0.05,
            help="Detections between Uncertain Low and Auto-Confirm require mandatory human verification.",
        )
        if confirm_thresh <= uncertain_low:
            confirm_thresh = round(min(0.90, uncertain_low + 0.05), 2)

        imgsz = int(train_config.get("hyperparameters", {}).get("imgsz", 320)) if train_config else 320

        st.divider()
        st.subheader("Prioritization Rules")
        st.markdown(
            """
- **Severity Weights**:
  - `D40` Pothole: **5.0**
  - `D20` Alligator Crack: **3.5**
  - `D10` Transverse Crack: **2.0**
  - `D00` Longitudinal Crack: **1.5**
- **Score**: `sum(weight × (1 + 12 × area_ratio) × conf_factor)`
- **HIGH**: Score ≥ 6.0 or confirmed `D40` pothole
- **MEDIUM**: Score ≥ 2.5 | **LOW**: Score > 0
- **Human Review**: Mandatory whenever any box is in `[Uncertain Low, Auto-Confirm)` or priority is `HIGH`.
"""
        )

    prio_cfg = PrioritizationConfig(confirm_threshold=confirm_thresh, uncertain_low_threshold=uncertain_low)

    tab_inspect, tab_benchmark, tab_eval = st.tabs(
        ["🔍 Inspect & Prioritize", "⏱️ Manual vs. AI Benchmark", "📊 Evaluation & Dataset"]
    )

    with tab_inspect:
        if not checkpoint_path.exists():
            st.error(f"Trained checkpoint not found at `{checkpoint_path}`. Run training before inference.")
        else:
            col_src_a, col_src_b = st.columns([1.2, 1.0])
            sample_imgs = sorted((SAMPLE_DATA_DIR / "images").glob("*.jpg")) if (SAMPLE_DATA_DIR / "images").exists() else []

            with col_src_a:
                uploaded = st.file_uploader(
                    "Upload road surface image(s)",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
                )
            with col_src_b:
                sample_names = ["(None — use uploaded image)"] + [p.name for p in sample_imgs]
                selected_sample = st.selectbox("Or inspect a held-out RDD2022 test sample", sample_names)
                show_gt = st.checkbox("Overlay Ground-Truth boxes (for sample images)", value=False)

            targets: list[tuple[str, np.ndarray, Path | None]] = []
            if uploaded:
                for f in uploaded:
                    try:
                        img_bgr = decode_image_bytes(f.read())
                        targets.append((f.name, img_bgr, None))
                    except ValueError as exc:
                        st.error(f"{f.name}: {exc}")
            elif selected_sample != "(None — use uploaded image)":
                img_path = SAMPLE_DATA_DIR / "images" / selected_sample
                img_bgr = cv2.imread(str(img_path))
                lbl_path = SAMPLE_DATA_DIR / "labels" / f"{img_path.stem}.txt"
                if img_bgr is not None:
                    targets.append((selected_sample, img_bgr, lbl_path if lbl_path.exists() else None))
            elif sample_imgs:
                img_path = sample_imgs[0]
                img_bgr = cv2.imread(str(img_path))
                lbl_path = SAMPLE_DATA_DIR / "labels" / f"{img_path.stem}.txt"
                if img_bgr is not None:
                    targets.append((img_path.name, img_bgr, lbl_path if lbl_path.exists() else None))

            for name, img_bgr, gt_lbl_path in targets:
                st.subheader(f"Inspection: `{name}`")
                result = run_inference(img_bgr, checkpoint_path=checkpoint_path, imgsz=imgsz, config=prio_cfg)
                dec = result.decision

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Inspection Priority", dec.priority)
                m2.metric("Priority Score", f"{dec.priority_score:.2f}")
                m3.metric("Detections", f"{len(result.detections)} ({dec.uncertain_count} uncertain)")
                m4.metric("CPU Inference", f"{result.inference_time_ms:.1f} ms")

                st.markdown(
                    f'<span class="priority-badge prio-{dec.priority}">PRIORITY: {dec.priority}</span>',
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
                        cv2.cvtColor(orig_vis, cv2.COLOR_BGR2RGB),
                        caption="Input Image" + (" (with Green GT Boxes)" if show_gt and gt_lbl_path else ""),
                        width="stretch",
                    )
                with c_pred:
                    st.image(
                        cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB),
                        caption="AI Detections (Dashed Amber = Needs Human Verification)",
                        width="stretch",
                    )

                if result.detections:
                    det_df = pd.DataFrame(
                        [
                            {
                                "Code": d.code,
                                "Damage Class": d.label,
                                "Confidence": round(d.confidence, 3),
                                "Verification Status": d.verification_status,
                                "Severity Score": d.severity_contribution,
                                "Area Ratio": f"{d.rel_area * 100:.2f}%",
                                "Box [x1, y1, x2, y2]": str(d.bbox_xyxy),
                            }
                            for d in result.detections
                        ]
                    )
                    st.dataframe(det_df, width="stretch", hide_index=True)
                else:
                    st.caption("No damage boxes detected above the selected confidence floor.")
                st.divider()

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
        st.subheader("Model Evaluation (Validation Threshold Calibration + Held-Out Test)")
        if eval_report:
            val_sel = eval_report["validation_threshold_selection"]
            test_m = eval_report["held_out_test_metrics"]
            overall = test_m["at_selected_threshold"]["overall"]

            e1, e2, e3, e4, e5 = st.columns(5)
            e1.metric("Selected Val Threshold", f"{val_sel['selected_confidence_threshold']:.2f}")
            e2.metric("Test mAP@50", f"{test_m['ultralytics_map50']:.4f}")
            e3.metric("Test mAP@50-95", f"{test_m['ultralytics_map50_95']:.4f}")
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
            if curves_png.exists():
                p_col1.image(str(curves_png), caption="Training & Validation Curves", width="stretch")
            if sweep_png.exists():
                p_col2.image(str(sweep_png), caption="Validation Confidence Threshold Selection", width="stretch")
            if per_cls_png.exists():
                st.image(str(per_cls_png), caption="Held-Out Test Per-Class Metrics", width="content")
        else:
            st.info("Run `python -m roadcare.evaluate` to populate held-out test metrics.")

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
            for lim in dataset_report.get("limitations", []):
                st.markdown(f"- {lim}")
        st.markdown(
            "- **Prototype Scope Note:** Local weights were fine-tuned on CPU (`180` train images, `8` epochs, `imgsz=320`) for reproducibility without a GPU. Use `notebooks/train_colab.ipynb` on a free Colab T4 GPU (`4,000+` images, `50` epochs, `imgsz=640`) for production-scale recall."
        )


if __name__ == "__main__":
    main()
