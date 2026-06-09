# Hybrid MI-EEG Classification Pipeline

A pipeline for classifying Motor Imagery EEG signals using a meta-ensemble of three feature extraction methods: Filter Bank CSP, Riemannian Tangent Space, and EEGNet. All features are extracted out-of-fold to avoid leakage, then fed into an XGBoost meta-classifier.

Tested on BCI Competition IV datasets (2a and 2b) and a custom 32-channel saline-electrode dataset recorded with the EMOTIV Flex2.

---

## How it works

Single-method EEG classifiers tend to plateau because each approach only sees part of the signal. FBCSP is good at picking up band-specific spatial patterns, Riemannian features capture covariance structure that CSP misses, and EEGNet learns spatio-temporal representations directly from data. Rather than picking one, this pipeline runs all three in parallel and lets XGBoost figure out how to weight them per subject.

The critical part is the OOF extraction: base models are fit on K-1 folds, then used to extract features for the held-out fold. This means the meta-classifier never trains on features derived from samples it already saw during fitting — something a lot of stacking implementations get wrong.

**Pipeline stages:**

```
Raw EEG
  │
  ▼
Preprocessing
  resample → 128 Hz
  epoch: −0.2 s to +4.0 s from cue
  baseline correction, EOG removal
  │
  ▼
Parallel feature extraction  (per OOF fold)
  ├── FBCSP        — 9 sub-bands, 8 CSP components each  → 72 features
  ├── Tangent Space — 9 sub-bands, OAS covariance + log-map → 2,277 features
  └── EEGNet       — 256-d embeddings (PCA→64) + softmax  → 68 features
  │
  ▼
Meta-feature matrix  (5-fold stratified OOF, StandardScaler)
  │
  ▼
XGBoost meta-classifier
```

### Feature dimensionality by dataset

| Feature | BCI-IV 2a (22ch) | BCI-IV 2b (3ch) | EMOTIV (32ch) |
|---|---|---|---|
| FBCSP | 72 | 18 | 72 |
| Tangent Space | 2,277 | 54 | 4,752 |
| EEGNet (emb + softmax) | 68 | 66 | 68 |
| **Total** | **2,417** | **138** | **4,892** |

---

## Results

| Dataset | Classes | Channels | Mean Accuracy | κ |
|---|---|---|---|---|
| BCI-IV 2a | 4 | 22 | 91.59% | 0.888 |
| BCI-IV 2b | 2 | 3 (bipolar) | 84.41% | 0.688 |
| EMOTIV Flex2 | 4 | 32 (saline) | 70.64% | 0.609 |

Against individual baselines on BCI-IV 2a:

| Method | Accuracy |
|---|---|
| FBCSP + Logistic Regression | 64.62% |
| Tangent Space + Logistic Regression | 73.30% |
| EEGNet standalone | 88.00% |
| This pipeline | **91.59%** |

All differences are statistically significant under both paired t-test and Wilcoxon signed-rank test (p < 0.05, n=9 subjects).

### Feature ablation (BCI-IV 2a)

| Removed | Mean Accuracy | Drop |
|---|---|---|
| Nothing (full model) | 91.59% | — |
| FBCSP | 89.93% | −1.66 pp |
| Tangent Space | 89.12% | −2.47 pp |
| EEGNet | 85.31% | −6.28 pp |

EEGNet contributes the most individually; Tangent Space and FBCSP add on top.

---

## Installation

**Conda (recommended)**
```bash
conda env create -f environment.yml
conda activate eeg_env
```

**pip**
```bash
pip install -r requirements.txt
```

Key packages: `mne >= 1.6`, `pyriemann >= 0.4`, `tensorflow >= 2.15`, `xgboost >= 2.0`, `scikit-learn >= 1.4`.

---

## Usage

```bash
python main.py --dataset {2a,2b,emotiv,all} [--debug] [--base-dir DIR] [--no-cache]
```

| Flag | Default | Description |
|---|---|---|
| `--dataset` | required | `2a`, `2b`, `emotiv`, or `all` |
| `--debug` | off | Cuts hyperparameters down for fast iteration |
| `--base-dir` | `.` | Root folder containing the dataset directories |
| `--no-cache` | off | Recompute everything, ignore cached intermediates |

```bash
# Standard run on 2a
python main.py --dataset 2a

# Quick sanity check before a long run
python main.py --dataset 2a --debug

# Full evaluation across all three datasets
python main.py --dataset all --base-dir /path/to/data
```

---

## Datasets

Datasets are not included here — they need to be placed in the same directory as the script (or pointed to with `--base-dir`).

**BCI Competition IV — Dataset 2a**
9 subjects, 4-class (left hand, right hand, feet, tongue), 22 EEG channels at 250 Hz. Two sessions, 288 trials each. Files are in `.gdf` format.

**BCI Competition IV — Dataset 2b**
9 subjects, 2-class (left hand vs right hand), 3 bipolar channels (C3, Cz, C4) at 250 Hz. Five sessions; pipeline trains on sessions 1–3 and evaluates on 4–5. Files are in `.gdf` format.

**EMOTIV Flex2 (custom)**
9 subjects, 4-class, 32 saline-based channels at 256 Hz (downsampled to 128 Hz). Six runs of 48 trials each. Paradigm matches BCI-IV 2a. Files are `.csv` exported from EMOTIV PRO.

Marker synchronization for the EMOTIV recording was handled by a dual-microcontroller bridge: a timing controller (MCU A) receives a run-start trigger from the host and forwards the run number to a marker generator (MCU B), which steps through the trial schedule and emits coded event markers over hardware serial. This was necessary because EMOTIV PRO doesn't support external trigger input natively.

Trial structure: 2 s fixation → 1 s cue → 3 s motor imagery → 2 s rest.

---

## Methodology

### Preprocessing

No global broadband filter is applied before epoching. Frequency-selective filtering happens inside each FBCSP and TS sub-band. All signals are resampled to 128 Hz. Epochs run from −0.2 s to +4.0 s relative to cue onset; the pre-stimulus interval is used for baseline correction. EOG channels are dropped before feature extraction.

### FBCSP

The EEG is filtered into 9 sub-bands: (4–8), (8–12), (10–14), (12–16), (16–20), (20–24), (24–28), (28–32), (32–40) Hz. CSP is applied to each band independently (8 components, regularization λ=0.1), and the resulting features are concatenated. For the 3-channel 2b dataset, components are capped at C−1=2 to keep the covariance matrix full rank.

### Tangent Space

Per-trial covariance matrices are estimated using OAS shrinkage (keeps things numerically stable when the trial length is short relative to channel count). The Riemannian geometric mean of the training covariances is computed as the reference point, and each matrix is projected to the tangent plane via the log-map. This is done separately for each of the 9 sub-bands; results are concatenated.

### EEGNet

Standard EEGNet architecture: temporal conv (F₁=16) → depthwise spatial conv (D=1, F₂=32) → separable conv → 256-unit dense layer → softmax. The dense layer output is PCA-reduced to 64 dimensions (PCA fit on training fold only). Both the 64-d embeddings and the softmax probabilities are used as features.

Pretraining uses pooled data from all subjects. Data augmentation during pretraining: Gaussian noise (σ = 0.01 × std(X)) and random temporal shifts up to ±6 samples, applied to generate two extra copies of the training set. Training runs for up to 120 epochs (Adam, lr=1e-3, batch=32, early stopping patience=12).

### OOF procedure

For each subject, the training data is split into 5 stratified folds. In each iteration, FBCSP filters, the TS reference covariance, and the EEGNet model are all fit exclusively on the 4 training folds, then used to extract features for the held-out fold. After all 5 iterations, every sample has OOF features that were generated without it being in the fit data.

### XGBoost hyperparameters

| Parameter | Value |
|---|---|
| max_depth | 6 |
| learning_rate | 0.03 |
| n_estimators | 1200 |
| subsample / colsample_bytree | 0.8 / 0.8 |
| reg_alpha (L1) | 0.1 |
| reg_lambda (L2) | 1.0 |

---

## Repository

```
.
├── main.py   # main script
├── environment.yml
├── requirements.txt
└── README.md
```

---

## License

Pipeline code only. Datasets are not redistributed and must be obtained from their respective sources. Shared for research use.
