# RoadCare AI — Verified Experiment & Engineering Audit Report

All metrics in this document come directly from executed scripts and persisted artifacts in this repository. Planned GPU configurations are explicitly marked as **not yet executed**.

---

## 1. Audited Dataset Preparation (`data/processed/dataset_report_v2.json`)

- **Corpus**: RDD2022 (`arXiv:2209.08538`, **CC BY-SA 4.0**), sampled across all 9 training shards and validation/test shards using 2-level country-balanced + class-stratified sampling (`seed=42`).
- **Quality & Leakage Verification**:
  - Images scanned: **540** (`360 train / 90 val / 90 test`)
  - Unique valid images retained: **539** (**1** cross-split near-duplicate filtered by 64-bit perceptual dHash at Hamming distance `<= 3`)
  - Cross-split leakage check: **`true` (0 exact SHA-256 or dHash overlaps)**
  - Country distribution per split: `China` (`60 / 15 / 14`), `Czech Republic` (`60 / 15 / 15`), `India` (`60 / 15 / 15`), `Japan` (`60 / 15 / 15`), `Norway` (`60 / 15 / 15`), `United States` (`60 / 15 / 15`).
  - Training split class distribution (`661` boxes): `longitudinal_crack` **359** (`54.31%`), `transverse_crack` **145** (`21.94%`), `alligator_crack` **113** (`17.10%`), `pothole` **44** (`6.66%`) — imbalance ratio **8.16:1**.
  - Train-only minority oversampling (`train_balanced.txt`, max repeat `3×`): expanded `360` unique training images to **513** manifest entries, lifting `pothole` boxes `44 → 132` and `alligator_crack` `113 → 241` while leaving `val` and `test` untouched.

---

## 2. Evaluation Methodology Fix (`artifacts/baseline/evaluation_report_audited.json`)

- **Bug Identified & Fixed**: Original evaluation passed `conf=selected_conf (0.05)` into `model.val()`, truncating Precision-Recall curves and artificially deflating `mAP@50` (`0.0260 → 0.0311` on test, `D40 AP@50: 0.0000 → 0.0082`). `src/roadcare/evaluate.py` now runs Ultralytics validation at `conf=0.001` for `mAP@50` and `mAP@50-95`, separate from operating-threshold (`P/R/F1/F2`) calibration.
- **Baseline Diagnostics (`artifacts/baseline/best.pt`, 60 held-out test images, 129 GT boxes)**:
  - `ultralytics_map50`: **0.0311** (`val_map50 = 0.0388`, generalization delta `+0.0077`)
  - `ultralytics_map50_95`: **0.0076**
  - Operating metrics (`conf=0.05`, `IoU=0.50`): `TP = 8`, `FP = 123`, `FN = 121`, `Precision = 0.0611`, `Recall = 0.0620`, `F1 = 0.0615`.
  - False Positive root causes (`123` total): **109** `background_hallucination` (`88.6%`), **14** `localization_iou_lt_0_5`.
  - False Negative root causes (`121` total): **83** `completely_missed`, **28** `suppressed_below_conf_threshold`, **10** `poor_localization_iou_lt_0_5`; **67 / 121** (`55.4%`) are small boxes (`< 1%` frame area).
  - IoU sensitivity (`F1`): `IoU=0.30 → 0.0923`, `IoU=0.50 → 0.0615`, `IoU=0.75 → 0.0077`.

---

## 3. Executed CPU Experiments vs. Planned GPU Suite (`artifacts/experiments/experiment_comparison.json`)

| `exp_id` | Status | Hardware | Config | Val `mAP@50` | Val `F1` | Selected `conf` | Test `mAP@50` | Test `P` | Test `R` | Test `F1` |
|---|---|---|---|---|---|---|---|---|---|---|
| `exp00_baseline_cpu` | `completed` | CPU (`2 vCPU`) | `yolo11n`, `320px`, 6 ep, `auto`, `180/60/60` pre-fix (`198.88s`) | 0.0388 | **0.0458** | 0.05 | **0.0311** | 0.0611 | **0.0620** | **0.0615** |
| `exp00b_baseline_6country_eval` | `completed` | CPU (`2 vCPU`) | Baseline checkpoint on identical 6-country `60 val / 60 test` | 0.0380 | 0.0426 | 0.10 | 0.0293 | **0.1333** | 0.0392 | 0.0606 |
| `exp01_cpu_yolo11n_320_balanced` | `completed` | CPU (`2 vCPU`) | `yolo11n`, `320px`, 10 ep, `AdamW` (`lr0=0.002`), `road_standard`, `cls=1.0`, `train_balanced`, 6-country `180/60/60` (`599.88s`) | **0.0571** | 0.0380 | 0.03 | 0.0038 | 0.0132 | 0.0392 | 0.0197 |
| `exp_gpu_01_yolo11n_640_std` | `planned_gpu_not_executed` | Colab T4 GPU | `yolo11n`, `640px`, 50 ep, `auto`, `road_standard`, `4000/800/800` | — | — | — | — | — | — | — |
| `exp_gpu_02_yolo11n_640_imbalance` | `planned_gpu_not_executed` | Colab T4 GPU | `yolo11n`, `640px`, 50 ep, `AdamW`, `road_heavy_imbalance`, `cls=1.0`, `train_balanced` | — | — | — | — | — | — | — |
| `exp_gpu_03_yolo11s_640_imbalance` | `planned_gpu_not_executed` | Colab T4 GPU | `yolo11s`, `640px`, 60 ep, `AdamW`, `road_heavy_imbalance`, `cls=1.0`, `train_balanced` | — | — | — | — | — | — | — |
| `exp_gpu_04_yolov8s_640_imbalance` | `planned_gpu_not_executed` | Colab T4 GPU | `yolov8s`, `640px`, 60 ep, `AdamW`, `road_heavy_imbalance`, `cls=1.0`, `train_balanced` | — | — | — | — | — | — | — |

**Conclusion & MLOps Gate**: Although `exp01` improved validation `mAP@50` from `0.0380` to `0.0571` (`+50.3%`) on the identical 6-country split, aggressive `3×` minority oversampling on `180` unique images caused `449` false positives on held-out test (`test F1 = 0.0197`). The MLOps validation-F1 promotion gate blocked promotion (`0.0380 < 0.0458`), keeping the baseline active in `artifacts/models/best.pt`.

---

## 4. Measured Workflow Benchmark (`artifacts/benchmark/benchmark_report.json`)

- **Measured CPU Inference** (`60` held-out test images, `conf_low=0.10`, `verify_split=0.25`): **`2.93 s` total** (**`48.84 ms/image`** average).
- **Coverage on Damaged Sample (`47` damaged / `13` clean images, `129` GT boxes)**:
  - Image-level damaged-frame flag rate: **55.32%** (`26 / 47`)
  - Box-level IoU@0.50 recall: **4.65%** (`6 TP / 37 FP / 123 FN`)
- **Modeled Time Savings** *(explicit timing parameters: `12.0s + 3.5s/box` manual vs. `1.5s` clean / `3.0s` unverified-above-thresh / `10.0s` uncertain human review)*: `1,171.5 s` manual vs. `339.43 s` AI-assisted (`2.93s` inference + `336.5s` human verification across `29/60` flagged frames), representing **71.03%** modeled time reduction (`184.4 → 636.4 img/hr`), constrained in production deployment by the CPU prototype's low box recall until GPU training is executed.
