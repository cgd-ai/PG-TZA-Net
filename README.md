# PG-TZA-Net: Physics-Guided Tri-Zone Collaborative Network with Calibrated Uncertainty for Cross-Center Breast Ultrasound Recognition

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](environment.yml)
[![Reproducibility](https://img.shields.io/badge/Multi--Center_Cohorts-4_Public_Datasets_(N%3D3,594)-2E8B57.svg)](#3-public-multi-center-datasets--anti-leakage-protocol)

Official PyTorch implementation, anti-leakage multi-center curation pipeline, statistical evaluation suite, and complete experiment logs for the manuscript:

> **Physics-Guided Tri-Zone Collaborative Network with Calibrated Uncertainty for Cross-Center Breast Ultrasound Recognition**

<p align="center">
  <img src="assets/graphical_abstract.png" width="96%" alt="PG-TZA-Net Graphical Abstract"/>
</p>

---

## Table of Contents
- [1. Methodological Highlights](#1-methodological-highlights)
- [2. Repository Architecture](#2-repository-architecture)
- [3. Public Multi-Center Datasets & Anti-Leakage Protocol](#3-public-multi-center-datasets--anti-leakage-protocol)
- [4. Environment Installation](#4-environment-installation)
- [5. Step-by-Step Reproducibility Guide](#5-step-by-step-reproducibility-guide)
  - [Step 1: 10-Second Unit & Complexity Verification](#step-1-10-second-unit--complexity-verification)
  - [Step 2: Automated Download & Leakage-Audited Curation](#step-2-automated-download--leakage-audited-curation)
  - [Step 3: Training PG-TZA-Net or Any Single Baseline](#step-3-training-pg-tza-net-or-any-single-baseline)
  - [Step 4: Reproducing the Full 34-Experiment Multi-GPU Suite](#step-4-reproducing-the-full-34-experiment-multi-gpu-suite)
  - [Step 5: Regenerating Statistical Reports, Figures & LaTeX Tables](#step-5-regenerating-statistical-reports-figures--latex-tables)
  - [Step 6: Annotation-Free Single-Image Clinical Inference](#step-6-annotation-free-single-image-clinical-inference)
- [6. Main Benchmark Results Summary](#6-main-benchmark-results-summary)
- [7. Citation & Acknowledgements](#7-citation--acknowledgements)

---

## 1. Methodological Highlights

<p align="center">
  <img src="assets/fig1_architecture.png" width="96%" alt="PG-TZA-Net Overall Architecture"/>
</p>

Unlike natural optical images, clinical B-mode breast ultrasound (BUS) suffers from **multiplicative Rayleigh speckle noise**, **anisotropic infiltrative boundaries**, **directional axial acoustic shadowing/enhancement**, and **scanner-dependent domain shift**. **PG-TZA-Net** embeds domain-specific acoustic physics and ACR BI-RADS radiological priors into an annotation-free inference pipeline:

1. **Wavelet-Frequency Speckle Suppression Module (`WF-SSM`)**: Applies exact orthogonal 2D Haar Discrete Wavelet Transforms (`DWT2D` / `IDWT2D`, reconstruction error $< 10^{-6}$) on shallow feature stages to decouple low-frequency parenchymal macro-structure ($X_{LL}$) from directional high-frequency subbands ($X_{LH, HL, HH}$) via cross-subband energy-conditioned soft-thresholding shrinkage and anisotropic edge modulation.
2. **Annotation-Free FPN Segmentation & Tri-Zone Anatomical Collaborative Attention (`TZ-ACA`)**: Predicts soft lesion probability maps $\hat{M}$ automatically at test time (**zero manual ROI or bounding-box prompts required during inference**) to differentiably partition scans into:
   - **Intralesional Core ($W_{\mathrm{in}}$)**: Internal hypoechogenicity, heterogeneity, and microcalcifications;
   - **Perilesional Halo ($W_{\mathrm{peri}} = \mathcal{D}_k(\hat{M}) - \mathcal{E}_k(\hat{M})$)**: Spiculated margins and desmoplastic stromal infiltration;
   - **Axial Posterior Acoustic Corridor ($W_{\mathrm{post}}$)**: Downward ($+y$) exponentially attenuated beam propagation capturing acoustic shadowing versus enhancement;
   - **Global Parenchyma Fallback ($\mathbf{z}_{\mathrm{glob}}$)**: Smoothly handles lesion-free normal breast scans ($\hat{M} \to \mathbf{0}$) without degenerate division.
3. **Decoupled Subjective Logic Dirichlet Evidential Head**: Factorizes Dirichlet concentrations $\alpha_k = s_{\mathrm{ev}} \cdot \pi_k(\tilde{\mathbf{z}}/\tau^*) + 1$ using zero-mean centered logits and a gradient-damped evidence-strength branch, achieving top discriminative accuracy alongside **2.49% multi-center Expected Calibration Error (ECE)** and closed-form epistemic vacuity $u = K/S$ for selective clinical deferral.

---

## 2. Repository Architecture

```text
PG-TZA-Net/
├── configs/
│   └── default_hyperparams.yaml      # Complete training & architectural hyperparameters
├── pg_tza/                           # Core PyTorch package
│   ├── __init__.py
│   ├── wavelet_physics.py            # HaarDWT2D, HaarIDWT2D, WFSSM & TZ-ACA modules
│   ├── models.py                     # PGTZANet + 9 CNN / ViT / Multi-Task SOTA baselines
│   ├── losses.py                     # Decoupled Dirichlet Evidential, Hybrid Dice-BCE & JS loss
│   ├── datasets.py                   # Physics-preserving augmentation & anti-leakage splits
│   ├── metrics.py                    # Stratified 5-fold DeLong test, ECE, Brier, AURC, DCA, DSC
│   └── engine.py                     # Cross-platform 5-fold CV & external zero-shot engine
├── scripts/
│   ├── smoke_test.py                 # 10-second unit test (DWT invertibility + all 10 models)
│   ├── download_datasets.py          # Automated downloader for BUS-BRA, BUSI, BrEaST, BUS-UCLM
│   ├── prepare_datasets.py           # Anti-leakage audit, dHash grouping & 256x256 curation
│   ├── train_eval.py                 # Single-experiment 5-fold training & external eval CLI
│   ├── run_benchmark_suite.py        # Multi-GPU orchestrator for all 34 5-fold runs (170 models)
│   ├── export_interpretability.py    # Grad-CAM, Tri-Zone overlays & BrEaST BI-RADS audit
│   ├── generate_figures.py           # Reproduces statistical report & publication Figures 3–8
│   ├── generate_tables.py            # Auto-generates LaTeX booktabs Tables 2–6
│   └── infer_single_image.py         # Annotation-free single-image clinical inference demo
├── results/                          # Pre-populated JSON logs from all 34 5-fold experiments
│   ├── dataset_audit_summary.json    # Verified cohort & scanner counts (N = 3,594)
│   ├── model_complexity.json         # Measured #Params (M), latency (ms), and throughput (FPS)
│   ├── birads_alignment_stats.json   # BrEaST ACR BI-RADS statistical alignment results
│   ├── master_statistical_report.json# Aggregated 5-fold, external, per-scanner & DeLong stats
│   └── runs/                         # Individual fold-wise JSON logs for all 34 experiments
├── assets/                           # Figures rendered in this README
├── environment.yml                   # Conda environment specification
├── requirements.txt                  # Pip dependency list
├── CITATION.cff                      # Citation metadata
└── LICENSE                           # MIT License
```

---

## 3. Public Multi-Center Datasets & Anti-Leakage Protocol

All **3,594** B-mode ultrasound scans used in this study originate from four publicly accessible international clinical benchmarks:

| Cohort | Country & Center | Scanners & Annotations | Total | Normal | Benign | Malig. | Role & Anti-Leakage Protocol |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **BUS-BRA** ([DOI](https://doi.org/10.1002/mp.16812)) | Brazil (INCA, Rio de Janeiro) | GE Logiq 7/5, Toshiba Aplio 300, U-Systems; Biopsy, Mask, BI-RADS 2–5 | 1,875 | 0 | 1,268 | 607 | **Primary 2-Cls 5-Fold CV**; Official outer `kFold` + patient-disjoint (`Case`) inner validation ($1,064$ patients) |
| **BUSI** ([DOI](https://doi.org/10.1016/j.dib.2019.104863)) | Egypt (Baheya Hospital, Cairo) | LOGIQ E9 / E9 Agile; Pathology, Pixel Mask(s) | 780 | 133 | 437 | 210 | **Primary 3-Cls 5-Fold CV** & Ext. 2-Cls; 17 multi-lesion masks merged via OR + 64-bit `dHash` duplicate-group protection ($753$ groups) |
| **BrEaST** ([DOI](https://doi.org/10.1038/s41597-024-02984-z)) | Poland (Multi-Center Med. Univ.) | Multi-vendor linear probes; Biopsy, Mask, 21 BI-RADS Columns | 256 | 4 | 154 | 98 | **Zero-Shot External Test** & ACR BI-RADS Lexicon Alignment ($256$ patients) |
| **BUS-UCLM** ([DOI](https://doi.org/10.1038/s41597-025-04562-3)) | Spain (Hosp. Gen. Ciudad Real) | Siemens ACUSON S2000 (18L6 HD); Pathology, Expert RGB Mask | 683 | 419 | 174 | 90 | **Zero-Shot External Test** (both 2-Cls & 3-Cls; $38$ patients) |

> **Physics-Preserving Augmentation Rule**: Vertical flipping (`VerticalFlip`) is **strictly disabled** across all models because inverting the vertical axis reverses the physical transducer-to-chest-wall propagation axis ($+y$), placing deep posterior acoustic shadows above superficial skin layers.

---

## 4. Environment Installation

**Option A — Conda (Recommended):**
```bash
git clone <YOUR_GITLAB_REPO_URL> PG-TZA-Net
cd PG-TZA-Net
conda env create -f environment.yml
conda activate pg-tza-net
```

**Option B — Pip / Virtualenv:**
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 5. Step-by-Step Reproducibility Guide

### Step 1: 10-Second Unit & Complexity Verification
Before downloading any dataset, verify your PyTorch/CUDA installation, exact 2D Haar wavelet invertibility ($\|\mathcal{W}^{-1}(\mathcal{W}(X)) - X\|_\infty < 10^{-6}$), and forward/backward passes of **PG-TZA-Net** plus all 9 baselines:

```bash
python scripts/smoke_test.py
```

---

### Step 2: Automated Download & Leakage-Audited Curation
Download all four open-access cohorts (`BUS-BRA`, `BUSI`, `BrEaST`, and `BUS-UCLM`) and build standardized $256 \times 256$ `.npz` + `_meta.csv` archives under `./data/processed/`:

```bash
# Standard global download:
python scripts/download_datasets.py

# (Optional) If located in Mainland China, pass Hugging Face mirror for faster download:
python scripts/download_datasets.py --hf-endpoint https://hf-mirror.com

# Curate 256x256 arrays, merge multi-lesion masks, and verify zero patient/dHash leakage:
python scripts/prepare_datasets.py
```
*(Optional on high-RAM Linux servers: add `--ram-cache /dev/shm/pg_tza_data` and export `PG_TZA_DATA_DIR=/dev/shm/pg_tza_data` for zero-I/O-overhead multi-GPU training.)*

---

### Step 3: Training PG-TZA-Net or Any Single Baseline
Train and evaluate a 5-fold cross-validation model (automatically evaluating zero-shot cross-center generalization at the end of every fold):

```bash
# 1. Proposed PG-TZA-Net on BUS-BRA (5-fold patient-disjoint CV + zero-shot BrEaST, BUS-UCLM, BUSI)
python scripts/train_eval.py --dataset bus_bra --arch pg_tza_net --gpu 0 --save-f0-ckpt

# 2. Proposed PG-TZA-Net on BUSI 3-Class (Normal vs. Benign vs. Malignant + zero-shot BUS-UCLM 3-Cls)
python scripts/train_eval.py --dataset busi --num-classes 3 --arch pg_tza_net --gpu 0 --save-f0-ckpt

# 3. Any competing SOTA baseline:
#    Supported --arch choices:
#    pg_tza_net | resnet50 | densenet201 | efficientnetv2_s | convnext_tiny |
#    pvt_v2_b2  | swinv2_tiny | inception_unet_mt | emcad_mt | ukan_mt
python scripts/train_eval.py --dataset bus_bra --arch emcad_mt --gpu 0
```

---

### Step 4: Reproducing the Full 34-Experiment Multi-GPU Suite
To reproduce the entire experimental matrix reported in the paper (**10 BUS-BRA models + 10 BUSI-3Cls models + 6 progressive ablations + 8 hyperparameter sensitivity runs = 34 five-fold runs / 170 trained models**):

```bash
# Auto-detects all available CUDA GPUs (e.g. 2 x NVIDIA RTX 3090 takes ~2.2 hours total)
python scripts/run_benchmark_suite.py --gpus 0,1

# Export BrEaST ACR BI-RADS statistical alignment & multi-center Grad-CAM / Tri-Zone maps
python scripts/export_interpretability.py
```
*Note: `run_benchmark_suite.py` is idempotent—any completed experiment found in `results/runs/*.json` is automatically skipped upon resume.*

---

### Step 5: Regenerating Statistical Reports, Figures & LaTeX Tables
*(Note: Pre-computed JSON run summaries from our dual-RTX-3090 benchmark are already included under `results/runs/`, so you can inspect fold-wise results or regenerate the LaTeX tables immediately!)*

```bash
# Generate LaTeX booktabs Tables 2–6 into results/latex_tables/
python scripts/generate_tables.py

# Generate master_statistical_report.json and high-resolution PDF/PNG Figures 3–8
# (Requires oof_preds/*.npz generated during Step 3 / Step 4)
python scripts/generate_figures.py
```

---

### Step 6: Annotation-Free Single-Image Clinical Inference
Run inference on any standalone 2D B-mode breast ultrasound image without any manual ROI mask:

```bash
python scripts/infer_single_image.py \
  --image path/to/ultrasound_scan.png \
  --checkpoint checkpoints/busbra_pg_tza_net_f0.pt \
  --out-vis demo_prediction.png
```

<p align="center">
  <img src="assets/fig8_qualitative_matrix.png" width="96%" alt="Multi-Center Qualitative Comparison"/>
</p>

---

## 6. Main Benchmark Results Summary

### A. Five-Fold Patient-Disjoint Cross-Validation on BUS-BRA ($N = 1,875$, $1,064$ Patients)

| Method | Params (M) | FPS | AUC (%) $\uparrow$ | Acc (%) $\uparrow$ | F1 (%) $\uparrow$ | Sens (%) $\uparrow$ | ECE (%) $\downarrow$ | Aux. Dice (%) $\uparrow$ | Stratified DeLong $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 23.51 | 191.2 | 86.49 ± 2.29 | 81.10 ± 1.92 | 70.49 ± 1.51 | 69.56 ± 2.93 | 7.10 ± 3.20 | — | $< 0.001$ |
| DenseNet-201 | 18.10 | 42.5 | 90.20 ± 2.32 | 84.53 ± 2.06 | 76.75 ± 3.00 | 79.21 ± 8.45 | 7.10 ± 2.03 | — | $< 0.001$ |
| EfficientNetV2-S | 20.18 | 68.8 | 90.05 ± 2.06 | 85.39 ± 2.64 | 76.59 ± 4.21 | 73.92 ± 5.67 | 6.81 ± 1.10 | — | $< 0.001$ |
| ConvNeXt-Tiny | 27.82 | 219.1 | 89.80 ± 3.68 | 82.82 ± 3.45 | 73.71 ± 4.64 | 74.53 ± 9.69 | 8.35 ± 5.07 | — | $< 0.001$ |
| PVT-v2-B2 | 24.85 | 106.0 | 90.81 ± 1.90 | 85.13 ± 2.63 | 77.10 ± 3.93 | 77.23 ± 4.27 | 8.12 ± 2.24 | — | $0.012$ |
| SwinV2-Tiny | 27.58 | 83.6 | 90.72 ± 2.39 | 84.12 ± 4.92 | 77.05 ± 5.19 | 80.88 ± 5.17 | 8.03 ± 2.62 | — | $0.009$ |
| Inception-UNet-MT | 9.67 | 110.5 | 90.77 ± 2.25 | 85.11 ± 1.74 | 77.07 ± 2.52 | 77.26 ± 3.55 | 9.08 ± 1.53 | 87.41 ± 0.58 | $0.009$ |
| EMCAD-MT (CVPR'24) | 13.99 | 146.5 | 91.63 ± 2.48 | 85.01 ± 2.94 | 77.91 ± 2.68 | 81.06 ± 8.20 | 7.77 ± 3.22 | 87.39 ± 1.36 | $0.276$ |
| U-KAN-MT (AAAI'25) | 22.48 | 174.8 | 89.53 ± 1.53 | 83.51 ± 2.28 | 74.26 ± 3.47 | 73.52 ± 5.43 | 7.13 ± 3.18 | 78.28 ± 2.67 | $< 0.001$ |
| **PG-TZA-Net (Ours)** | **29.83** | **90.6** | **92.32 ± 2.76** | **85.95 ± 3.15** | **79.10 ± 4.19** | **81.90 ± 6.02** | **4.95 ± 1.42** | **88.65 ± 0.45** | — |

### B. Key Multi-Center & Clinical Reliability Highlights
- **BUSI 3-Class (Normal / Benign / Malignant, 5-Fold Group-Disjoint CV)**: **90.26 ± 1.35% Accuracy (#1)**, **94.64 ± 0.76% Macro-Specificity (#1)**, **97.29 ± 0.50% Macro-AUC**, **3.80 ± 1.05% ECE**.
- **Zero-Shot External Generalization (Trained Only on Brazilian BUS-BRA)**: **86.81% AUC / 77.29% F1 (#1)** on Polish **BrEaST**, **90.77% AUC** on Egyptian **BUSI**, and **89.17% AUC** on Spanish Siemens **BUS-UCLM**.
- **Multi-Center Calibration & ACR BI-RADS Alignment**: **2.49% Multi-Center ECE (#1)**; Kruskal–Wallis posterior acoustic alignment **$p = 6.75 \times 10^{-10}$**; Mann–Whitney margin spiculation alignment **$p = 2.03 \times 10^{-10}$**; BI-RADS 2–5 malignancy risk correlation **$\rho = 0.631\ (p = 2.33 \times 10^{-29})$**.

---

## 7. Citation & Acknowledgements

If you use this codebase or benchmark configuration in your research, please cite our paper:

```bibtex
@article{Yi2026PGTZANet,
  title   = {Physics-Guided Tri-Zone Collaborative Network with Calibrated Uncertainty for Cross-Center Breast Ultrasound Recognition},
  author  = {Yi, Songjia},
  journal = {Biomedical Signal Processing and Control},
  year    = {2026}
}
```

We gratefully acknowledge the clinical investigators who curated and publicly released the **BUS-BRA**, **BUSI**, **BrEaST**, and **BUS-UCLM** datasets.
