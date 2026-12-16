# RoadCare AI

**RoadCare AI** is an end-to-end Computer Vision and MLOps system for **4-class road damage detection** (RDD2022), **multi-factor maintenance prioritization**, **human-in-the-loop inspector verification**, and **manual-versus-AI workflow benchmarking**.

---

## Architecture & Module Separation

Training, evaluation, experiment tracking, inference, and UI are strictly decoupled:

```text
├── app.py                        # Streamlit inspection queue, human verification & MLOps dashboard
├── server.ts                     # Node HTTP/WebSocket reverse proxy with health/startup handling
├── Dockerfile                    # CPU-only container (runs Streamlit on port 8501)
├── requirements.txt              # Pinned CPU PyTorch, Ultralytics YOLO, OpenCV & Streamlit deps
├── .dockerignore                 # Excludes raw data, caches, notebooks & non-active checkpoints
├── notebooks/
│   └── train_colab.ipynb         # Google Colab T4 GPU suite (4000/800/800 country-balanced, 640px)
├── scripts/
│   └── download_rdd2022.py       # Parallel multi-shard country-balanced downloader + dedup runner
├── docs/
│   └── EXPERIMENT_REPORT.md      # Audited dataset, baseline, experiment & benchmark evidence
├── src/roadcare/
│   ├── config.py                 # 4-class CRDDC'2022 taxonomy, road tiers & prioritization params
│   ├── data_prep.py              # VOC/YOLO validation, SHA-256 + 64-bit dHash dedup, oversampling
│   ├── train.py                  # Configurable YOLO training presets & train-only oversampling YAML
│   ├── evaluate.py               # Untruncated mAP@50/50-95 (conf=0.001), CM, FP/FN & IoU analysis
│   ├── experiments.py            # Reproducible experiment runner, leaderboard & promotion gate
│   ├── prioritization.py         # Decoupled multi-factor urgency scoring + continuous uncertainty
│   ├── inference.py              # CPU inference, SHA-256 model provenance, upload/dimension guards
│   └── benchmark.py              # Measured CPU latency & manual-vs-AI workflow coverage benchmark
├── artifacts/
│   ├── baseline/                 # Immutable original baseline checkpoint & audited evaluation
│   ├── models/                   # Active promoted checkpoint (best.pt) & train_config.json
│   ├── evaluation/               # Active evaluation JSON & diagnostic PNG plots
│   ├── experiments/              # Experiment leaderboard CSV/JSON & comparison plot
│   └── benchmark/                # Held-out test benchmark report & per-image CSV
└── tests/                        # Unit & Streamlit integration test suite (26 tests via pytest)
```

---

## 1. Dataset Pipeline (`RDD2022` — CRDDC'2022 4-Class Taxonomy)

- **Citation & License**: Arya et al. (2022), *"RDD2022: A multi-national image dataset for automatic Road Damage Detection"*, `arXiv:2209.08538`, licensed **CC BY-SA 4.0**.
- **Taxonomy**: `D00` (`longitudinal_crack`), `D10` (`transverse_crack`), `D20` (`alligator_crack`), `D40` (`pothole`). Auxiliary codes (`D01`, `D11`, `D43`, `D44`, `D50`) are logged and excluded.
- **Multi-Shard Country Balancing**: Fetches metadata across all shards (fixing a shard truncation bug that previously omitted all 1,962 Czech Republic training images) and balances sampling across all 6 countries (`China`, `Czech Republic`, `India`, `Japan`, `Norway`, `United States`).
- **Validation & Leakage Prevention**: Enforces exact SHA-256 and perceptual 64-bit dHash (`hamming_distance <= 3`) deduplication across splits, rejects corrupted/NaN/tiny/extreme-aspect boxes, deduplicates intra-image boxes (`IoU >= 0.95`), and writes train-only minority oversampling manifests (`train_balanced.txt`, max `3×` repeat) without touching `val` or `test`.
- **Verified 540-Image Audit (`data/processed/dataset_report_v2.json`)**: `539` unique valid images (`1` cross-split near-duplicate filtered), `0` cross-split leakage, `60` train / `15` val / `14–15` test per country, and train `pothole` (`D40`) box representation lifted from `44` (`6.66%`) to `132` entries in `train_balanced.txt`.

---

## 2. Training, Evaluation & Experiment Governance

- **Untruncated Evaluation (`src/roadcare/evaluate.py`)**: Fixes the `conf`-threshold PR-curve truncation bug by computing `mAP@50` and `mAP@50-95` at `conf=0.001` separately from validation-calibrated operating threshold selection (`F1`/`F2` with optional precision constraint), plus a 5-class confusion matrix (with Background), FP/FN error breakdown, IoU sensitivity (`0.30 / 0.50 / 0.75`), and Val-vs-Test generalization delta.
- **CPU Baseline vs. Challenger Summary** *(2 vCPU, `imgsz=320`, no GPU; full tables in [`docs/EXPERIMENT_REPORT.md`](docs/EXPERIMENT_REPORT.md))*:
  - **`exp00_baseline_cpu`** (6 ep, `180/60/60`, audited at `conf=0.001`): Val `mAP@50 = 0.0388`, Test `mAP@50 = 0.0311`, Test `F1 = 0.0615` (`P = 0.0611`, `R = 0.0620`).
  - **`exp00b_baseline_6country_eval`** (baseline evaluated on identical 6-country `60 val / 60 test`): Val `mAP@50 = 0.0380` (`val F1 = 0.0426`), Test `mAP@50 = 0.0293`, Test `F1 = 0.0606` (`P = 0.1333`, `R = 0.0392`).
  - **`exp01_cpu_yolo11n_320_balanced`** (`AdamW`, `road_standard`, `cls_gain=1.0`, `train_balanced`, 10 ep on 6-country `180/60/60`): Validation `mAP@50` improved to **`0.0571`** (`mAP@50-95 = 0.0245`), **but** small-corpus oversampling triggered `449` held-out FPs at `conf=0.03` (`test mAP@50 = 0.0038`, `test F1 = 0.0197`, `val F1 = 0.0380`). The validation-F1 promotion gate blocked overwriting `artifacts/models/best.pt`.
- **Planned Colab T4 GPU Suite (`notebooks/train_colab.ipynb`)**: Pre-configured 4-model GPU matrix (`yolo11n`, `yolo11s`, `yolov8s`, `640px`, `50–60` epochs on `4000/800/800` images) — tracked as `planned_gpu_not_executed` until run on GPU hardware.

---

## 3. Prioritization Engine & Human Verification Workflow

`src/roadcare/prioritization.py` decouples inspection urgency from raw bounding-box pixel area (which varies with camera mount/zoom rather than physical cavity depth):
- **Factors**: Category risk weight (`D40=5.0`, `D20=3.5`, `D10=2.0`, `D00=1.5`) × continuous confidence factor × diminishing-returns detection count density (`count_density_factor`) × 3×3 frame grid dispersion (`spatial_dispersion`) × user road corridor tier (`local=1.00×`, `collector=1.15×`, `arterial=1.35×`).
- **Verification Discipline**: AI outputs are labeled `"AI-Detected (Unverified)"` or `"Uncertain (Review Required)"` (never auto-confirmed). Mandatory human verification triggers on any uncertain detection, high image-level uncertainty index (`≥ 0.55`), or `HIGH` priority.
- **Dashboard (`app.py`)**: Supports single/batch uploads ranked in a priority queue (`HIGH → ROUTINE`), interactive inspector sign-off (`Verified` / `Monitor Only` / `Dismissed FP` + notes), downloadable CSV/JSON inspection reports, inline `data:image/*` delivery, and MLOps provenance (checkpoint SHA-256, session latency percentiles).

---

## Local Setup, Tests & Docker

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
PYTHONPATH=src pytest tests/ -v
PYTHONPATH=src streamlit run app.py --server.port=8501 --server.address=0.0.0.0 --server.enableWebsocketCompression=false
```

### Streamlit Community Cloud (`share.streamlit.io`)
1. Push the repository to GitHub (`.gitignore` excludes `node_modules/`, `runs/`, raw/processed image splits, and non-active `.pt` weights while keeping `app.py`, `src/`, `requirements.txt`, `packages.txt`, `data/samples/`, and `artifacts/models/best.pt`).
2. Create a new app in Streamlit Community Cloud pointing to **`app.py`** and select **Python 3.11** in Advanced Settings.
3. `packages.txt` installs `libgl1`, `libglib2.0-0`, and `libgomp1` for OpenCV/Ultralytics, and `requirements.txt` installs CPU-only PyTorch. *(Keep batch uploads small under Streamlit Cloud's `~1 GB` free RAM ceiling.)*

### Containerized CPU Deployment (`Dockerfile`)
```bash
docker build -t roadcare-ai .
docker run --rm -p 8501:8501 roadcare-ai
```
*(Note: Docker syntax and `.dockerignore` exclusions were audited against the container runtime; `docker` CLI execution was not run in this sandbox because the `docker` binary is not installed.)*
