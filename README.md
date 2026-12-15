# RoadCare AI

**RoadCare AI** is a lightweight, end-to-end deep-learning portfolio project for automated road damage detection, transparent maintenance prioritization, and manual-versus-AI inspection benchmarking using the **RDD2022** dataset.

---

## Architecture

Training is strictly decoupled from application inference and business logic:

```text
├── app.py                        # Streamlit inspection & prioritization dashboard
├── Dockerfile                    # CPU-only container (runs Streamlit on port 8501)
├── requirements.txt              # Pinned CPU PyTorch + Ultralytics + Streamlit deps
├── .dockerignore                 # Keeps Docker build lean (excludes raw data & train/val caches)
├── notebooks/
│   └── train_colab.ipynb         # Google Colab T4 GPU training notebook (50 epochs, imgsz=640)
├── scripts/
│   └── download_rdd2022.py       # Stratified multi-country RDD2022 downloader + prep runner
├── src/roadcare/
│   ├── config.py                 # 4-class RDD2022 taxonomy, severity weights, timing assumptions
│   ├── data_prep.py              # Pascal VOC XML & YOLO validation, SHA-256 dedup, zero-leakage splits
│   ├── train.py                  # Ultralytics YOLO transfer learning with road-aware augmentations
│   ├── evaluate.py               # Val confidence threshold selection + held-out test metrics & curves
│   ├── prioritization.py         # Transparent rule-based priority scoring & uncertain-box escalation
│   ├── inference.py              # Standalone CPU inference & OpenCV annotation renderer
│   └── benchmark.py              # Manual-vs-AI workflow timing & ground-truth coverage benchmark
├── artifacts/
│   ├── models/                   # best.pt checkpoint & train_config.json
│   ├── evaluation/               # evaluation_report.json, training_results.csv, PNG curves
│   └── benchmark/                # benchmark_report.json, benchmark_per_image.csv
└── tests/                        # Unit & Streamlit integration tests (pytest)
```

---

## Dataset: RDD2022 (4-Class CRDDC'2022 Taxonomy)

- **Source**: Arya et al., *"RDD2022: A multi-national image dataset for automatic Road Damage Detection"*, `arXiv:2209.08538` (`sekilab/RoadDamageDetector`, distributed via `dronefreak/RDD2022` YOLO export).
- **License**: **CC BY-SA 4.0** (Attribution-ShareAlike 4.0 International).
- **Annotation Formats Supported**:
  - Official **Pascal VOC `.xml`** (`D00`, `D10`, `D20`, `D40`; auxiliary codes `D01`, `D11`, `D43`, `D44`, `D50` are explicitly logged and excluded per CRDDC'2022).
  - Normalized **YOLO `.txt`** labels (empty `.txt` files retained for clean-road background frames).
- **Classes**:
  - `0` / `D00`: `longitudinal_crack` (severity weight `1.5`)
  - `1` / `D10`: `transverse_crack` (severity weight `2.0`)
  - `2` / `D20`: `alligator_crack` (severity weight `3.5`)
  - `3` / `D40`: `pothole` (severity weight `5.0`)
- **Dataset Limitations**:
  - The official CRDDC'2022 challenge test split (~9,035 images) has no public ground-truth labels; evaluation uses a held-out test slice of the publicly labelled corpus.
  - Natural class imbalance skews heavily toward `longitudinal_crack` (`D00`).
  - Camera viewpoints and resolution vary across countries (smartphone, dashcam, motorbike, drone).

---

## Training & Evaluation

Run data preparation, CPU prototype training, evaluation, and benchmarking locally (or use `notebooks/train_colab.ipynb` on a free Colab T4 GPU for 50-epoch full-scale training):

```bash
python scripts/download_rdd2022.py --n-train 180 --n-val 60 --n-test 60 --seed 42
PYTHONPATH=src python -m roadcare.train --weights yolo11n.pt --epochs 8 --imgsz 320 --batch 8 --device cpu
PYTHONPATH=src python -m roadcare.evaluate --checkpoint artifacts/models/best.pt --imgsz 320
PYTHONPATH=src python -m roadcare.benchmark --imgsz 320 --uncertain-low 0.10 --confirm-thresh 0.25
```

All reported metrics in the dashboard (`artifacts/evaluation/evaluation_report.json`) and benchmark (`artifacts/benchmark/benchmark_report.json`) are measured directly from validation threshold calibration and held-out test evaluation.

---

## Local Setup & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
PYTHONPATH=src pytest tests/ -v
PYTHONPATH=src streamlit run app.py --server.port=8501 --server.address=0.0.0.0
```

---

## Docker (CPU Inference)

```bash
docker build -t roadcare-ai .
docker run --rm -p 8501:8501 roadcare-ai
```

### Free Public Docker Hosting Investigation
Public zero-cost Docker tiers **do not guarantee always-on deployment**:
- **Hugging Face Spaces (Docker SDK, `cpu-basic`)**: Free tier provides 2 vCPU, automatically sleeps after hours of inactivity (causing cold-start delays on wake), uses an ephemeral filesystem outside `/tmp` (this `Dockerfile` sets `YOLO_CONFIG_DIR=/tmp/Ultralytics`), and requires listening on port `7860`.
- **Render / Koyeb / Fly.io free tiers**: Spin down web services after ~15 minutes of inactivity or cap monthly compute/credit allowances.
