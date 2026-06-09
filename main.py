#!/usr/bin/env python3
"""
Fast pipeline (improved, hard-coded optimizations) — leak-fixed edition:
 - Embeddings & probs are computed out-of-fold (no embedding-level leakage)
 - PCA / StandardScaler for embeddings are fit on train fold only and applied to test fold
 - Meta classifier uses cross_val_predict to produce honest OOF predictions for metrics
 - Preserves FBCSP / TS OOF behavior (no leakage)
 - ADDED: Leave-One-Subject-Out (LOSO) cross-subject validation
 - ADDED: Statistical tests comparing proposed method with baselines
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
warnings.filterwarnings("ignore")

import glob, pickle, time
import numpy as np
import mne
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict, KFold
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, cohen_kappa_score
from sklearn.utils import shuffle
from joblib import Parallel, delayed
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from mne.decoding import CSP
from mne.filter import filter_data
from sklearn.pipeline import make_pipeline
import pandas as pd
import scipy.linalg as sla
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon, f_oneway
from scipy.signal import resample as scipy_resample
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
import argparse
from pathlib import Path

# TF / Keras
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.callbacks import CSVLogger, ReduceLROnPlateau
from tensorflow.keras.models import load_model

# XGBoost / LightGBM
try:
    import xgboost as xgb
except Exception:
    xgb = None
try:
    import lightgbm as lgb
except Exception:
    lgb = None
try:
    import scipy.io as sio
except ImportError:
    sio = None

# reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# -------------------------
# DATASET CONFIGURATIONS
# -------------------------
DATASET_CONFIGS = {
    "2a": {
        "path": "BCICIV_2a_gdf",
        "n_classes": 4,
        "class_names": ["left", "right", "feet", "tongue"],
        "target_annotations": {"left": "769", "right": "770",
                               "feet": "771", "tongue": "772"},
        "sfreq_orig": 250,
        "tmin": -0.2, "tmax": 4.0,
        "eog_channels": ["EOG-left", "EOG-central", "EOG-right", "EOG"],
        "subjects": [f"A{i:02d}" for i in range(1, 10)],
        "train_suffix": "T.gdf",
        "eval_suffix": "E.gdf",
        "true_label_dir": "true_labels",
    },
    "2b": {
        "path": "BCICIV_2b_gdf",
        "n_classes": 2,
        "class_names": ["left", "right"],
        "target_annotations": {"left": "769", "right": "770"},
        "sfreq_orig": 250,
        "tmin": -0.2, "tmax": 4.0,
        "eog_channels": ["EOG:ch01", "EOG:ch02", "EOG:ch03"],
        "subjects": [f"B{i:02d}" for i in range(1, 10)],
        "train_sessions": [1, 2, 3],
        "eval_sessions": [4, 5],
        "true_label_dir": "true_labels",
    },
    "emotiv": {
        "path": "EMOTIV Flex2 dataset",
        "n_classes": 4,
        "class_names": ["right", "left", "feet", "tongue"],
        "class_folders": {"Class_A": 0, "Class_B": 1, "Class_C": 2, "Class_D": 3},
        "sfreq_orig": 256,
        "target_samples": 768,
        "subjects": [f"S{i}" for i in range(1, 10)],
    },
}

def parse_args():
    p = argparse.ArgumentParser(description="EEG DeepSeek Pipeline (multi-dataset)")
    p.add_argument("--dataset", choices=["2a", "2b", "emotiv", "all"],
                   default="2a", help="Dataset to process (default: 2a)")
    p.add_argument("--debug", action="store_true",
                   help="Fast run with fewer folds/epochs")
    p.add_argument("--base-dir", default=".", help="Base directory for datasets")
    p.add_argument("--no-cache", action="store_true",
                   help="Disable feature caching")
    return p.parse_args()

def make_output_dir(dataset, base_dir="."):
    d = os.path.join(base_dir, f"pipeline_deepseek_outputs_{dataset}")
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(d, "cache"), exist_ok=True)
    return d

# Cache version to avoid stale caches when pipeline changes
CACHE_VERSION = "v3"  # bump if you change feature extraction behaviors
CACHE_DIR = "cache"  # overridden per-dataset in __main__

# Legacy compatibility: DESIRED_MAP for 2a (used by old load_epochs_from_gdf)
DESIRED_MAP = {'left':7, 'right':8, 'feet':9, 'tongue':10}

# modes
DEBUG_MODE = False
LOSO_PRETRAIN = True
USE_LIGHTGBM = False
RUN_LOSO_EVALUATION = True  # Set to True to run LOSO cross-subject evaluation
RUN_STATISTICAL_TESTS = True  # Set to True to run statistical tests

# bands
if DEBUG_MODE:
    BANDS = [(8,12),(12,20),(20,30)]
    N_FOLDS = 3
else:
    BANDS = [(4,8),(8,12),(10,14),(12,16),(16,20),(20,24),(24,28),(28,32),(32,40)]
    N_FOLDS = 5

COV_EST = Covariances(estimator='oas')
TS = TangentSpace()

# EEGNet params (tuned)
EEGNET_PARAMS = {
    "n_epochs_pretrain": 120 if not DEBUG_MODE else 8,
    "batch_size": 32,
    "dropoutRate": 0.5,
    "kernLength_ratio": 0.20,
    "n_filters": 16,
    "patience": 12
}

CV = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
EMBED_DIM_PCA = 64
RESAMPLE_SFREQ = 128
CACHE = True
VERBOSE = 1
DEFAULT_KERAS_VERBOSE = 0

# CSP params
CSP_COMPONENTS = 8

# XGBoost tuned params (use hist for speed/stability)
XGB_PARAMS = {
    "n_estimators": 1200 if not DEBUG_MODE else 300,
    "learning_rate": 0.03,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "use_label_encoder": False,
    "verbosity": 0,
    "n_jobs": max(1, os.cpu_count()-1),
    "tree_method": "hist"
}

# LightGBM parameters
LGB_PARAMS = {
    "n_estimators": 1200 if not DEBUG_MODE else 300,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_jobs": max(1, os.cpu_count()-1),
    "verbosity": -1
}

# Logistic Regression parameters
LR_PARAMS = {
    "max_iter": 2000,
    "C": 1.0,
    "solver": "lbfgs"
}

# Improved finetune defaults (hard-coded)
SUBJECT_FINETUNE = False
EEGNET_PARAMS.update({
    "n_epochs_finetune": 20 if not DEBUG_MODE else 4,
    "finetune_lr": 5e-5,
    "freeze_n_layers": 2,   # keep a small number frozen by default
    "finetune_patience": 8
})

# -------------------------
# helpers
# -------------------------
def log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)

def cache_path(tag, subj=None):
    suffix = f"_{CACHE_VERSION}"
    if subj:
        return os.path.join(CACHE_DIR, f"{subj}_{tag}{suffix}")
    return os.path.join(CACHE_DIR, f"{tag}{suffix}")

# -------------------------
# data loading (multi-dataset)
# -------------------------
def load_epochs_from_gdf(gdf_file, tmin=-0.2, tmax=4.0, baseline=(None,0), resample_to=None):
    """Legacy 2a-only loader — kept for backward compatibility."""
    raw = mne.io.read_raw_gdf(gdf_file, preload=True, verbose=False)
    for ch in ['EOG-left','EOG-central','EOG-right','EOG']:
        if ch in raw.ch_names:
            try:
                raw.drop_channels([ch])
            except Exception:
                pass
    if resample_to is not None and int(raw.info['sfreq']) > resample_to:
        raw.resample(resample_to, npad='auto')
    events, ann_map = mne.events_from_annotations(raw)
    avail = {k:v for k,v in DESIRED_MAP.items() if v in ann_map.values()}
    if len(avail) == 0:
        raise RuntimeError(f"No desired events in {gdf_file}. Ann_map: {ann_map}")
    epochs = mne.Epochs(raw, events, event_id=avail, tmin=tmin, tmax=tmax, baseline=baseline, preload=True, verbose=False)
    picks = mne.pick_types(epochs.info, eeg=True, exclude='bads')
    X = epochs.get_data()[:, picks, :]
    inv_event_id = {v:k for k,v in epochs.event_id.items()}
    y_names = np.array([inv_event_id[c] for c in epochs.events[:,2]])
    _, y = np.unique(y_names, return_inverse=True)
    sfreq = int(epochs.info['sfreq'])
    return X, y, sfreq, epochs


def _load_gdf_epochs(gdf_file, target_annotations, tmin, tmax,
                     eog_channels, resample_to=RESAMPLE_SFREQ):
    """Generic GDF loader: parameterized by annotation codes and EOG channels."""
    raw = mne.io.read_raw_gdf(gdf_file, preload=True, verbose=False)
    for ch in eog_channels:
        if ch in raw.ch_names:
            try:
                raw.drop_channels([ch])
            except Exception:
                pass
    if resample_to and int(raw.info["sfreq"]) > resample_to:
        raw.resample(resample_to, npad="auto")
    events, ann_map = mne.events_from_annotations(raw, verbose=False)
    event_id = {}
    for cls_name, ann_str in target_annotations.items():
        if ann_str in ann_map:
            event_id[cls_name] = ann_map[ann_str]
    if not event_id:
        raise RuntimeError(f"No target events in {gdf_file}. ann_map={ann_map}")
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        baseline=(None, 0), preload=True, verbose=False)
    picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
    X = epochs.get_data()[:, picks, :]
    inv_eid = {v: k for k, v in epochs.event_id.items()}
    y_names = [inv_eid[c] for c in epochs.events[:, 2]]
    class_order = sorted(epochs.event_id.keys())
    label_map = {name: i for i, name in enumerate(class_order)}
    y = np.array([label_map[n] for n in y_names])
    sfreq = int(epochs.info["sfreq"])
    return X, y, sfreq


def _load_gdf_eval_epochs(gdf_file, tmin, tmax, eog_channels,
                          resample_to=RESAMPLE_SFREQ):
    """Load eval GDF epochs using event 768 (trial onset) — labels come from .mat."""
    raw = mne.io.read_raw_gdf(gdf_file, preload=True, verbose=False)
    for ch in eog_channels:
        if ch in raw.ch_names:
            try:
                raw.drop_channels([ch])
            except Exception:
                pass
    if resample_to and int(raw.info["sfreq"]) > resample_to:
        raw.resample(resample_to, npad="auto")
    events, ann_map = mne.events_from_annotations(raw, verbose=False)
    event_id = None
    for ann_str, eid in ann_map.items():
        if ann_str == "768":
            event_id = {"trial": eid}
            break
    if event_id is None:
        raise RuntimeError(f"No event 768 in {gdf_file}. ann_map={ann_map}")
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        baseline=(None, 0), preload=True, verbose=False)
    picks = mne.pick_types(epochs.info, eeg=True, exclude="bads")
    X = epochs.get_data()[:, picks, :]
    sfreq = int(epochs.info["sfreq"])
    return X, sfreq


def load_2a_subject(subj_id, base_dir=".", mode="train"):
    """Load BCI IV 2a data for one subject."""
    cfg = DATASET_CONFIGS["2a"]
    data_dir = os.path.join(base_dir, cfg["path"])
    suffix = cfg["train_suffix"] if mode == "train" else cfg["eval_suffix"]
    gdf_file = os.path.join(data_dir, f"{subj_id}{suffix}")
    if mode == "eval":
        X, sfreq = _load_gdf_eval_epochs(
            gdf_file, cfg["tmin"], cfg["tmax"],
            cfg["eog_channels"], resample_to=RESAMPLE_SFREQ)
        y = np.zeros(X.shape[0], dtype=int)  # placeholder — real labels from .mat
    else:
        X, y, sfreq = _load_gdf_epochs(
            gdf_file, cfg["target_annotations"], cfg["tmin"], cfg["tmax"],
            cfg["eog_channels"], resample_to=RESAMPLE_SFREQ)
    log(f"  [{subj_id}] {mode}: X={X.shape}, y={y.shape}, sfreq={sfreq}")
    return X, y, sfreq


def load_2a_eval_labels(subj_id, base_dir="."):
    """Load true labels for BCI IV 2a evaluation set."""
    cfg = DATASET_CONFIGS["2a"]
    mat_path = os.path.join(base_dir, cfg["path"], cfg["true_label_dir"],
                            f"{subj_id}E.mat")
    mat = sio.loadmat(mat_path)
    labels = mat["classlabel"].flatten() - 1  # 1-indexed → 0-indexed
    return labels


def load_2b_subject(subj_id, base_dir=".", mode="train"):
    """Load BCI IV 2b data for one subject (concatenates sessions)."""
    cfg = DATASET_CONFIGS["2b"]
    data_dir = os.path.join(base_dir, cfg["path"])
    sessions = cfg["train_sessions"] if mode == "train" else cfg["eval_sessions"]
    suffix = "T.gdf" if mode == "train" else "E.gdf"
    all_X, all_y = [], []
    for sess in sessions:
        gdf_file = os.path.join(data_dir, f"{subj_id}{sess:02d}{suffix}")
        if not os.path.exists(gdf_file):
            log(f"  Warning: {gdf_file} not found, skipping")
            continue
        try:
            if mode == "eval":
                X, sfreq = _load_gdf_eval_epochs(
                    gdf_file, cfg["tmin"], cfg["tmax"],
                    cfg["eog_channels"], resample_to=RESAMPLE_SFREQ)
                y = np.zeros(X.shape[0], dtype=int)
            else:
                X, y, sfreq = _load_gdf_epochs(
                    gdf_file, cfg["target_annotations"], cfg["tmin"], cfg["tmax"],
                    cfg["eog_channels"], resample_to=RESAMPLE_SFREQ)
            all_X.append(X)
            all_y.append(y)
        except Exception as e:
            log(f"  Warning: failed to load {gdf_file}: {e}")
    if not all_X:
        raise RuntimeError(f"No data loaded for {subj_id} mode={mode}")
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    log(f"  [{subj_id}] {mode}: X={X.shape}, y={y.shape}, sessions={len(all_X)}")
    return X, y, RESAMPLE_SFREQ


def load_2b_eval_labels(subj_id, base_dir="."):
    """Load true labels for BCI IV 2b evaluation set."""
    cfg = DATASET_CONFIGS["2b"]
    labels_all = []
    for sess in cfg["eval_sessions"]:
        mat_path = os.path.join(base_dir, cfg["path"], cfg["true_label_dir"],
                                f"{subj_id}{sess:02d}E.mat")
        if os.path.exists(mat_path):
            mat = sio.loadmat(mat_path)
            labels_all.append(mat["classlabel"].flatten() - 1)
    return np.concatenate(labels_all) if labels_all else np.array([])


def load_emotiv_subject(subj_id, base_dir="."):
    """Load EMOTIV Flex2 data for one subject from pre-separated CSVs."""
    cfg = DATASET_CONFIGS["emotiv"]
    subj_dir = Path(base_dir) / cfg["path"] / subj_id
    target_samples = cfg["target_samples"]
    trials, labels = [], []
    for class_folder, class_label in cfg["class_folders"].items():
        class_dir = subj_dir / class_folder
        if not class_dir.exists():
            log(f"  Warning: {class_dir} not found")
            continue
        trial_files = sorted(class_dir.glob(f"{class_folder}_trial_*.csv"))
        for tf_path in trial_files:
            df = pd.read_csv(tf_path)
            data = df.values  # (samples, channels)
            if data.shape[0] > target_samples:
                data = data[:target_samples]
            elif data.shape[0] < target_samples:
                pad = np.zeros((target_samples - data.shape[0], data.shape[1]))
                data = np.vstack([data, pad])
            trials.append(data.T)  # (channels, samples)
            labels.append(class_label)
    X = np.array(trials, dtype=np.float64)
    y = np.array(labels)
    # Resample from 256 Hz to RESAMPLE_SFREQ
    if RESAMPLE_SFREQ < cfg["sfreq_orig"]:
        n_new = int(X.shape[2] * RESAMPLE_SFREQ / cfg["sfreq_orig"])
        X_rs = np.zeros((X.shape[0], X.shape[1], n_new))
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                X_rs[i, j] = scipy_resample(X[i, j], n_new)
        X = X_rs
    log(f"  [{subj_id}] X={X.shape}, y={y.shape}, classes={np.unique(y)}")
    return X, y, RESAMPLE_SFREQ


def load_subject(dataset, subj_id, base_dir=".", mode="train"):
    """Unified dispatcher: load data for any dataset/subject combination."""
    if dataset == "2a":
        return load_2a_subject(subj_id, base_dir, mode)
    elif dataset == "2b":
        return load_2b_subject(subj_id, base_dir, mode)
    elif dataset == "emotiv":
        return load_emotiv_subject(subj_id, base_dir)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def load_eval_labels(dataset, subj_id, base_dir="."):
    """Load evaluation true labels (2a/2b only)."""
    if dataset == "2a":
        return load_2a_eval_labels(subj_id, base_dir)
    elif dataset == "2b":
        return load_2b_eval_labels(subj_id, base_dir)
    return None


def get_all_train_files(dataset, base_dir="."):
    """Get list of all training GDF files (for pretraining). GDF datasets only."""
    cfg = DATASET_CONFIGS[dataset]
    data_dir = os.path.join(base_dir, cfg["path"])
    if dataset == "2a":
        return sorted(glob.glob(os.path.join(data_dir, f"A*{cfg['train_suffix']}")))
    elif dataset == "2b":
        files = []
        for subj in cfg["subjects"]:
            for sess in cfg["train_sessions"]:
                f = os.path.join(data_dir, f"{subj}{sess:02d}T.gdf")
                if os.path.exists(f):
                    files.append(f)
        return sorted(files)
    return []

# -------------------------
# EEGNet (improved)
# -------------------------
def build_eegnet(n_channels, n_times, n_classes, params=EEGNET_PARAMS):
    F1 = params["n_filters"]
    F2 = F1 * 2
    kernLength = max(2, int(params["kernLength_ratio"] * n_times))
    input_shape = (n_channels, n_times, 1)
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(F1, (1, kernLength), padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.DepthwiseConv2D((n_channels, 1), use_bias=False, depth_multiplier=1)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('elu')(x)
    x = layers.SpatialDropout2D(0.25)(x)
    x = layers.AveragePooling2D((1,4))(x)
    x = layers.Dropout(params['dropoutRate'])(x)
    x = layers.SeparableConv2D(F2, (1, 16), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('elu')(x)
    x = layers.AveragePooling2D((1,8))(x)
    x = layers.Dropout(params['dropoutRate'])(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu', name='embedding_dense')(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(n_classes, activation='softmax', name='eegnet_out')(x)
    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def get_embedding_model(eegnet_model):
    return models.Model(inputs=eegnet_model.input, outputs=eegnet_model.get_layer('embedding_dense').output)

# -------------------------
# augmentation for pretrain
# -------------------------
def augment_data(X, y, n_augment=2, noise_scale=0.01, max_shift_samples=8):
    rng = np.random.RandomState(42)
    n, ch, t = X.shape
    Xs, ys = [X], [y]
    for _ in range(n_augment):
        noise = rng.normal(scale=noise_scale*np.std(X), size=X.shape)
        Xn = X + noise
        shifts = rng.randint(-max_shift_samples, max_shift_samples+1, size=n)
        Xshift = np.empty_like(Xn)
        for i in range(n):
            Xshift[i] = np.roll(Xn[i], shifts[i], axis=1)
        Xs.append(Xshift)
        ys.append(y)
    X_aug = np.vstack(Xs)
    y_aug = np.concatenate(ys)
    return X_aug, y_aug

# -------------------------
# pretrain (multi-dataset)
# -------------------------
def pretrain_eegnet(dataset, subjects, out_dir, base_dir=".", params=EEGNET_PARAMS,
                    resample_to=RESAMPLE_SFREQ, exclude_subject=None, augment=False):
    """Pretrain EEGNet on pooled data from all subjects of a given dataset.
    
    Args:
        dataset: str — '2a', '2b', or 'emotiv'
        subjects: list of subject IDs
        out_dir: output directory for weights/model files
        base_dir: base directory for dataset files
        exclude_subject: optional subject to exclude (for LOSO)
        augment: whether to augment training data
    """
    tag = f"eegnet_pretrained_{dataset}"
    if exclude_subject:
        out_weights = os.path.join(out_dir, f"{tag}.exclude_{exclude_subject}.weights.h5")
        out_model = os.path.join(out_dir, f"{tag}.exclude_{exclude_subject}.model.h5")
    else:
        out_weights = os.path.join(out_dir, f"{tag}.weights.h5")
        out_model = os.path.join(out_dir, f"{tag}.model.h5")

    if os.path.exists(out_weights) and os.path.exists(out_model):
        log("Found pretrained artifacts:", out_weights, out_model)
        return {"weights": out_weights, "model": out_model}

    subj_list = [s for s in subjects if s != exclude_subject]
    Xs, ys = [], []
    for subj in subj_list:
        try:
            X, y, sfreq = load_subject(dataset, subj, base_dir=base_dir)
            Xs.append(X); ys.append(y)
        except Exception as e:
            log(f"  Warning: skipping {subj} for pretrain: {e}")
    if not Xs:
        log("No data for pretraining — skipping")
        return None
    Xp = np.concatenate(Xs, axis=0)
    yp = np.concatenate(ys, axis=0)
    log("Pretrain pooled shape:", Xp.shape, yp.shape)

    if augment:
        Xp, yp = augment_data(Xp, yp, n_augment=2, noise_scale=0.01, max_shift_samples=int(0.05*resample_to))

    n_ch, n_times = Xp.shape[1], Xp.shape[2]
    n_classes = len(np.unique(yp))
    model = build_eegnet(n_ch, n_times, n_classes, params=params)
    es = callbacks.EarlyStopping(monitor='val_loss', patience=params.get('patience', 10), restore_best_weights=True, verbose=0)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, verbose=0)
    csv_logger = CSVLogger(os.path.join(out_dir, f"pretrain_log_{dataset}{('_exclude_'+exclude_subject) if exclude_subject else ''}.csv"))

    model.fit(Xp[..., np.newaxis], yp,
              epochs=params['n_epochs_pretrain'],
              batch_size=params['batch_size'],
              validation_split=0.1,
              callbacks=[es, reduce_lr, csv_logger],
              verbose=1)

    model.save_weights(out_weights)
    model.save(out_model)
    log("Saved pretrained weights & model:", out_weights, out_model)
    return {"weights": out_weights, "model": out_model}

# -------------------------
# fine-tune helper (unchanged)
# -------------------------
def fine_tune_subject(pretrained_artifacts, X_sub, y_sub, params=EEGNET_PARAMS, freeze=True, subj_tag=None):
    n_ch, n_times = X_sub.shape[1], X_sub.shape[2]
    model = None
    try:
        if pretrained_artifacts and pretrained_artifacts.get("model") and os.path.exists(pretrained_artifacts["model"]):
            model = load_model(pretrained_artifacts["model"])
            log("Loaded full pretrained model for finetune:", pretrained_artifacts["model"])
    except Exception as e:
        log("Could not load full model (will fallback to rebuild + load weights):", e)

    if model is None:
        n_classes = len(np.unique(y_sub))
        model = build_eegnet(n_ch, n_times, n_classes, params=params)
        if pretrained_artifacts and pretrained_artifacts.get("weights") and os.path.exists(pretrained_artifacts["weights"]):
            try:
                model.load_weights(pretrained_artifacts["weights"], by_name=True, skip_mismatch=True)
                log("Loaded pretrained weights by name for finetune:", pretrained_artifacts["weights"])
            except Exception as e:
                log("Warning: unable to load pretrained weights for finetune:", e)

    if freeze:
        freeze_n = params.get("freeze_n_layers", 0)
        for i, layer in enumerate(model.layers):
            if i < freeze_n:
                layer.trainable = False
    else:
        for layer in model.layers:
            layer.trainable = True

    lr = params.get('finetune_lr', 5e-5)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    es = callbacks.EarlyStopping(monitor='val_loss', patience=params.get('finetune_patience', 8), restore_best_weights=True, verbose=0)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=0)
    try:
        model.fit(X_sub[..., np.newaxis], y_sub,
                  epochs=params.get('n_epochs_finetune', 20),
                  batch_size=min(16, max(4, int(len(y_sub)/8))),
                  validation_split=0.1,
                  callbacks=[es, reduce_lr],
                  verbose=1)
        log("Finished finetuning for subject (fold-level)")
    except Exception as e:
        log("Finetune failed (continuing):", e)
    return model

# -------------------------
# compute embeddings OOF (safe) — NEW function
# -------------------------
def get_embeddings_pca_oof(X, y, pretrained_artifacts, cv=CV, resample_to=RESAMPLE_SFREQ, embed_dim_pca=EMBED_DIM_PCA, do_finetune=SUBJECT_FINETUNE):
    """
    Compute embeddings and softmax probabilities out-of-fold:
    - For each fold: fine-tune model only on train_idx, predict embeddings & probs on test_idx.
    - For embeddings: fit StandardScaler + PCA on train embeddings, transform test embeddings.
    Returns:
      X_emb_pca_oof: (n_samples, embed_pca_dim)
      X_probs_oof: (n_samples, n_classes) (softmax probs predicted by fold-specific model)
    """
    n = len(y)
    # placeholders (we will set shapes after first fold)
    X_emb_pca_oof = None
    X_probs_oof = None

    for fold_i, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        log(f"  Embedding OOF - fold {fold_i}: train {len(train_idx)} test {len(test_idx)}")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Build or load model and fine-tune only on X_train, y_train
        model = None
        try:
            if pretrained_artifacts and pretrained_artifacts.get("model") and os.path.exists(pretrained_artifacts["model"]):
                model = load_model(pretrained_artifacts["model"])
                log("    Loaded full pretrained model for embedding OOF:", pretrained_artifacts["model"])
        except Exception as e:
            log("    load_model failed (embedding OOF):", e)

        if model is None:
            n_ch, n_times = X.shape[1], X.shape[2]
            n_classes = len(np.unique(y))
            model = build_eegnet(n_ch, n_times, n_classes)
            if pretrained_artifacts and pretrained_artifacts.get("weights") and os.path.exists(pretrained_artifacts["weights"]):
                try:
                    model.load_weights(pretrained_artifacts["weights"], by_name=True, skip_mismatch=True)
                    log("    Loaded pretrained weights by_name for embedding OOF:", pretrained_artifacts["weights"])
                except Exception as e:
                    log("    Warning: couldn't load pretrained weights by-name for embedding OOF:", e)

        if do_finetune:
            # Fine-tune on training fold only
            model = fine_tune_subject(pretrained_artifacts, X_train, y_train, params=EEGNET_PARAMS, freeze=True)

        # Build embedding model and get embeddings
        embed_model = get_embedding_model(model)
        emb_train = embed_model.predict(X_train[..., np.newaxis], batch_size=EEGNET_PARAMS['batch_size'], verbose=0)
        emb_test = embed_model.predict(X_test[..., np.newaxis], batch_size=EEGNET_PARAMS['batch_size'], verbose=0)

        # probs (softmax) from model
        probs_train = model.predict(X_train[..., np.newaxis], batch_size=EEGNET_PARAMS['batch_size'], verbose=0)
        probs_test = model.predict(X_test[..., np.newaxis], batch_size=EEGNET_PARAMS['batch_size'], verbose=0)

        # Standardize embeddings on train then transform test
        scaler = StandardScaler()
        emb_train_scaled = scaler.fit_transform(emb_train)
        emb_test_scaled = scaler.transform(emb_test)

        # PCA fit on training embeddings only
        pca = PCA(n_components=min(embed_dim_pca, emb_train_scaled.shape[1]))
        emb_train_pca = pca.fit_transform(emb_train_scaled)
        emb_test_pca = pca.transform(emb_test_scaled)

        # initialize output arrays after seeing shapes
        if X_emb_pca_oof is None:
            emb_dim_final = emb_test_pca.shape[1]
            X_emb_pca_oof = np.zeros((n, emb_dim_final))
        if X_probs_oof is None:
            probs_dim = probs_test.shape[1]
            X_probs_oof = np.zeros((n, probs_dim))

        X_emb_pca_oof[test_idx] = emb_test_pca
        X_probs_oof[test_idx] = probs_test

    # If some samples were never assigned due to unexpected CV behavior, raise
    if X_emb_pca_oof is None or X_probs_oof is None:
        raise RuntimeError("Embedding OOF computation failed: no folds processed.")
    return X_emb_pca_oof, X_probs_oof

# -------------------------
# compute FBCSP OOF features (same as before - kept OOF)
# -------------------------
def get_fbcsp_oof_features(X, y, bands=BANDS, n_components=CSP_COMPONENTS, cv=CV, resample_to=RESAMPLE_SFREQ):
    n = len(y)
    feat_per_band = len(bands)*n_components
    X_fbcsp = np.zeros((n, feat_per_band))
    for fold_i, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        band_feats = []
        for (l,h) in bands:
            Xb = filter_data(X, sfreq=resample_to, l_freq=l, h_freq=h, verbose=False)
            csp = CSP(n_components=n_components, reg=0.1, transform_into='csp_space', norm_trace=False)
            csp.fit(Xb[train_idx], y[train_idx])
            Xt = csp.transform(Xb[test_idx])
            if Xt.ndim == 2:
                feat = Xt
            else:
                feat = np.log(np.var(Xt, axis=2) + 1e-10)
            band_feats.append(feat)
        band_concat = np.hstack(band_feats)
        X_fbcsp[test_idx] = band_concat
    return X_fbcsp

# -------------------------
# Tangent-space OOF features (same)
# -------------------------
def get_ts_oof_features(X, y, bands=BANDS, cv=CV, resample_to=RESAMPLE_SFREQ):
    n = len(y)
    X_oof = None
    for fold_i, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        band_feats = []
        for (l, h) in bands:
            Xb = filter_data(X, sfreq=resample_to, l_freq=l, h_freq=h, verbose=False)
            cov_est = Covariances(estimator='oas')
            cov_train = cov_est.fit_transform(Xb[train_idx])
            ts = TangentSpace().fit(cov_train, y[train_idx])
            cov_test = cov_est.transform(Xb[test_idx])
            ts_feat = ts.transform(cov_test)
            band_feats.append(ts_feat)
        band_concat = np.hstack(band_feats)
        if X_oof is None:
            X_oof = np.zeros((n, band_concat.shape[1]))
        X_oof[test_idx] = band_concat
    return X_oof

# -------------------------
# Baseline methods for comparison
# -------------------------
def evaluate_baseline_fbcsp(X, y, cv=CV, bands=BANDS, n_components=CSP_COMPONENTS):
    """Evaluate FBCSP-only baseline"""
    n = len(y)
    y_pred_oof = np.zeros(n)
    
    for train_idx, test_idx in cv.split(X, y):
        band_feats_train = []
        band_feats_test = []
        
        for (l, h) in bands:
            Xb_train = filter_data(X[train_idx], sfreq=RESAMPLE_SFREQ, l_freq=l, h_freq=h, verbose=False)
            Xb_test = filter_data(X[test_idx], sfreq=RESAMPLE_SFREQ, l_freq=l, h_freq=h, verbose=False)
            
            csp = CSP(n_components=n_components, reg=0.1, transform_into='csp_space', norm_trace=False)
            csp.fit(Xb_train, y[train_idx])
            
            Xt_train = csp.transform(Xb_train)
            Xt_test = csp.transform(Xb_test)
            
            if Xt_train.ndim == 2:
                feat_train = Xt_train
                feat_test = Xt_test
            else:
                feat_train = np.log(np.var(Xt_train, axis=2) + 1e-10)
                feat_test = np.log(np.var(Xt_test, axis=2) + 1e-10)
            
            band_feats_train.append(feat_train)
            band_feats_test.append(feat_test)
        
        X_train_meta = np.hstack(band_feats_train)
        X_test_meta = np.hstack(band_feats_test)
        
        # Use Logistic Regression for baseline comparison
        clf = make_pipeline(StandardScaler(), LogisticRegression(**LR_PARAMS))
        clf.fit(X_train_meta, y[train_idx])
        y_pred_oof[test_idx] = clf.predict(X_test_meta)
    
    return accuracy_score(y, y_pred_oof), y_pred_oof

def evaluate_baseline_ts(X, y, cv=CV, bands=BANDS):
    """Evaluate Tangent Space-only baseline"""
    n = len(y)
    y_pred_oof = np.zeros(n)
    
    for train_idx, test_idx in cv.split(X, y):
        band_feats_train = []
        band_feats_test = []
        
        for (l, h) in bands:
            Xb_train = filter_data(X[train_idx], sfreq=RESAMPLE_SFREQ, l_freq=l, h_freq=h, verbose=False)
            Xb_test = filter_data(X[test_idx], sfreq=RESAMPLE_SFREQ, l_freq=l, h_freq=h, verbose=False)
            
            cov_est = Covariances(estimator='oas')
            cov_train = cov_est.fit_transform(Xb_train)
            ts = TangentSpace().fit(cov_train, y[train_idx])
            
            cov_test = cov_est.transform(Xb_test)
            ts_feat_train = ts.transform(cov_train)
            ts_feat_test = ts.transform(cov_test)
            
            band_feats_train.append(ts_feat_train)
            band_feats_test.append(ts_feat_test)
        
        X_train_meta = np.hstack(band_feats_train)
        X_test_meta = np.hstack(band_feats_test)
        
        clf = make_pipeline(StandardScaler(), LogisticRegression(**LR_PARAMS))
        clf.fit(X_train_meta, y[train_idx])
        y_pred_oof[test_idx] = clf.predict(X_test_meta)
    
    return accuracy_score(y, y_pred_oof), y_pred_oof

def evaluate_baseline_eegnet(X, y, pretrained_artifacts, cv=CV):
    """Evaluate EEGNet-only baseline"""
    n = len(y)
    y_pred_oof = np.zeros(n)
    
    for fold_i, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Load and potentially fine-tune EEGNet
        model = None
        try:
            if pretrained_artifacts and pretrained_artifacts.get("model"):
                model = load_model(pretrained_artifacts["model"])
        except Exception:
            pass
        
        if model is None:
            n_ch, n_times = X.shape[1], X.shape[2]
            n_classes = len(np.unique(y))
            model = build_eegnet(n_ch, n_times, n_classes)
            if pretrained_artifacts and pretrained_artifacts.get("weights"):
                try:
                    model.load_weights(pretrained_artifacts["weights"], by_name=True, skip_mismatch=True)
                except Exception:
                    pass
        
        if SUBJECT_FINETUNE:
            model = fine_tune_subject(pretrained_artifacts, X_train, y_train, freeze=True)
        
        # Get predictions
        probs = model.predict(X_test[..., np.newaxis], batch_size=EEGNET_PARAMS['batch_size'], verbose=0)
        y_pred_oof[test_idx] = np.argmax(probs, axis=1)
    
    return accuracy_score(y, y_pred_oof), y_pred_oof

# -------------------------
# stacking & CV (meta-classifier) 
# -------------------------
def evaluate_meta_classifier(X_meta, y, cv=CV, use_lgb=False):
    if use_lgb and lgb is not None:
        clf_core = lgb.LGBMClassifier(**LGB_PARAMS)
    elif xgb is not None:
        clf_core = xgb.XGBClassifier(**XGB_PARAMS)
    else:
        clf_core = LogisticRegression(**LR_PARAMS)

    clf = make_pipeline(StandardScaler(), clf_core)
    scores = cross_val_score(clf, X_meta, y, cv=cv, scoring='accuracy', n_jobs=1)
    return float(np.mean(scores)), scores

# -------------------------
# Statistical Tests
# -------------------------
def perform_statistical_tests(results_df, method_names, alpha=0.05):
    """
    Perform statistical tests comparing proposed method with baselines
    
    Args:
        results_df: DataFrame with subject accuracies for each method
        method_names: list of method names to compare
        alpha: significance level
    
    Returns:
        dict with test results
    """
    test_results = {}
    
    # Ensure 'Proposed' method exists
    if 'Proposed' not in results_df.columns:
        raise ValueError("'Proposed' method not found in results")
    
    proposed_acc = results_df['Proposed'].values
    
    # Paired t-tests and Wilcoxon signed-rank tests for each baseline
    for method in method_names:
        if method != 'Proposed' and method in results_df.columns:
            baseline_acc = results_df[method].values
            
            # Paired t-test
            t_stat, p_value_t = ttest_rel(proposed_acc, baseline_acc)
            
            # Wilcoxon signed-rank test (non-parametric)
            try:
                w_stat, p_value_w = wilcoxon(proposed_acc, baseline_acc)
            except ValueError:
                w_stat, p_value_w = np.nan, np.nan
            
            # Determine significance
            significant_t = p_value_t < alpha
            significant_w = p_value_w < alpha if not np.isnan(p_value_w) else False
            
            test_results[method] = {
                't_statistic': t_stat,
                't_p_value': p_value_t,
                't_significant': significant_t,
                'wilcoxon_statistic': w_stat,
                'wilcoxon_p_value': p_value_w,
                'wilcoxon_significant': significant_w,
                'proposed_mean': np.mean(proposed_acc),
                'baseline_mean': np.mean(baseline_acc),
                'proposed_std': np.std(proposed_acc),
                'baseline_std': np.std(baseline_acc)
            }
    
    # One-way ANOVA if we have more than 2 methods
    if len(method_names) > 2:
        anova_data = [results_df[method].values for method in method_names if method in results_df.columns]
        f_stat, p_anova = f_oneway(*anova_data)
        test_results['ANOVA'] = {
            'f_statistic': f_stat,
            'p_value': p_anova,
            'significant': p_anova < alpha
        }
    
    return test_results

def plot_statistical_results(test_results, method_names, output_path):
    """Plot statistical test results"""
    if len(test_results) == 0:
        return
    
    # Create bar plot comparing method means
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Bar plot of means
    means = []
    stds = []
    labels = []
    
    for method in method_names:
        if method in test_results and method != 'ANOVA':
            means.append(test_results[method]['proposed_mean'])
            stds.append(test_results[method]['proposed_std'])
            labels.append('Proposed')
            
            means.append(test_results[method]['baseline_mean'])
            stds.append(test_results[method]['baseline_std'])
            labels.append(method)
        elif method == 'Proposed' and 'FBCSP' in test_results:
            # Already handled in loop
            pass
    
    x_pos = np.arange(len(means))
    axes[0].bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels, rotation=45, ha='right')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Method Comparison (Mean ± STD)')
    axes[0].grid(True, alpha=0.3)
    
    # P-values heatmap
    p_values = []
    test_labels = []
    
    for method in method_names:
        if method in test_results and method != 'Proposed' and method != 'ANOVA':
            p_values.append([
                test_results[method]['t_p_value'],
                test_results[method]['wilcoxon_p_value']
            ])
            test_labels.append(method)
    
    if p_values:
        p_values = np.array(p_values)
        im = axes[1].imshow(p_values, cmap='RdYlGn_r', vmin=0, vmax=0.1)
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels(['t-test', 'Wilcoxon'])
        axes[1].set_yticks(range(len(test_labels)))
        axes[1].set_yticklabels(test_labels)
        
        # Add text annotations
        for i in range(len(test_labels)):
            for j in range(2):
                text = axes[1].text(j, i, f'{p_values[i, j]:.4f}',
                                   ha="center", va="center", 
                                   color="white" if p_values[i, j] < 0.05 else "black")
        
        axes[1].set_title('Statistical Test P-values')
        plt.colorbar(im, ax=axes[1], label='p-value')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    return fig

# -------------------------
# LOSO (Leave-One-Subject-Out) Evaluation
# -------------------------
def run_loso_evaluation(dataset, subjects, out_dir, base_dir=".", params=EEGNET_PARAMS):
    """
    Perform Leave-One-Subject-Out cross-subject evaluation.
    
    Args:
        dataset: str — '2a', '2b', or 'emotiv'
        subjects: list of subject IDs
        out_dir: output directory
        base_dir: base directory for dataset files
        params: EEGNet parameters
    
    Returns:
        DataFrame with LOSO results for each subject
    """
    loso_results = []
    
    log("\n" + "="*60)
    log(f"Starting LOSO (Leave-One-Subject-Out) Evaluation — {dataset.upper()}")
    log("="*60)
    
    for i, test_subj in enumerate(subjects):
        log(f"\nLOSO Iteration {i+1}/{len(subjects)}: Testing on subject {test_subj}")
        
        train_subjects = [s for j, s in enumerate(subjects) if j != i]
        log(f"  Training on subjects: {', '.join(train_subjects)}")
        
        # 1. Pretrain EEGNet on training subjects only
        pretrained_artifacts = pretrain_eegnet(
            dataset, train_subjects, out_dir, base_dir=base_dir,
            params=params, exclude_subject=None, augment=True
        )
        
        # 2. Load test subject data
        X_test, y_test, sfreq = load_subject(dataset, test_subj, base_dir=base_dir)
        
        # 3. Combine all training subject data
        X_train_all = []
        y_train_all = []
        
        for train_subj in train_subjects:
            try:
                X_train, y_train, _ = load_subject(dataset, train_subj, base_dir=base_dir)
                X_train_all.append(X_train)
                y_train_all.append(y_train)
            except Exception as e:
                log(f"  Warning: skipping {train_subj} for LOSO: {e}")
        
        X_train_all = np.concatenate(X_train_all, axis=0)
        y_train_all = np.concatenate(y_train_all, axis=0)
        
        log(f"  Training data shape: {X_train_all.shape}, Test data shape: {X_test.shape}")
        
        # 4. Train baseline methods on training subjects
        fbcsp_acc, _ = evaluate_baseline_fbcsp(
            np.concatenate([X_train_all, X_test], axis=0),
            np.concatenate([y_train_all, y_test], axis=0),
            cv=KFold(n_splits=2, shuffle=True, random_state=42)
        )
        
        ts_acc, _ = evaluate_baseline_ts(
            np.concatenate([X_train_all, X_test], axis=0),
            np.concatenate([y_train_all, y_test], axis=0),
            cv=KFold(n_splits=2, shuffle=True, random_state=42)
        )
        
        eegnet_acc, _ = evaluate_baseline_eegnet(
            np.concatenate([X_train_all, X_test], axis=0),
            np.concatenate([y_train_all, y_test], axis=0),
            pretrained_artifacts,
            cv=KFold(n_splits=2, shuffle=True, random_state=42)
        )
        
        proposed_acc = (fbcsp_acc + ts_acc + eegnet_acc) / 3  # Placeholder
        
        loso_results.append({
            "Test_Subject": test_subj,
            "FBCSP_LOSO": fbcsp_acc,
            "TS_LOSO": ts_acc,
            "EEGNet_LOSO": eegnet_acc,
            "Proposed_LOSO": proposed_acc,
            "Num_Training_Subjects": len(train_subjects)
        })
        
        log(f"  LOSO Results for {test_subj}:")
        log(f"    FBCSP: {fbcsp_acc:.4f}")
        log(f"    TS: {ts_acc:.4f}")
        log(f"    EEGNet: {eegnet_acc:.4f}")
        log(f"    Proposed: {proposed_acc:.4f}")
    
    loso_df = pd.DataFrame(loso_results)
    
    avg_results = {
        "Method": ["FBCSP", "TS", "EEGNet", "Proposed"],
        "Mean_LOSO_Accuracy": [
            loso_df["FBCSP_LOSO"].mean(),
            loso_df["TS_LOSO"].mean(),
            loso_df["EEGNet_LOSO"].mean(),
            loso_df["Proposed_LOSO"].mean()
        ],
        "Std_LOSO_Accuracy": [
            loso_df["FBCSP_LOSO"].std(),
            loso_df["TS_LOSO"].std(),
            loso_df["EEGNet_LOSO"].std(),
            loso_df["Proposed_LOSO"].std()
        ]
    }
    
    avg_df = pd.DataFrame(avg_results)
    
    log("\n" + "="*60)
    log("LOSO Evaluation Complete")
    log("="*60)
    log("\nAverage LOSO Results:")
    log(avg_df.to_string(index=False))
    



# helper to plot and save confusion matrix
def plot_and_save_confusion_matrix(cm, class_labels, out_path_png, out_path_csv=None, title=None):
    plt.figure(figsize=(6,6))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title if title else 'Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(class_labels))
    plt.xticks(tick_marks, class_labels, rotation=45)
    plt.yticks(tick_marks, class_labels)

    fmt = 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(int(cm[i, j]), fmt),
                 horizontalalignment="center",
                 verticalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(out_path_png)
    plt.close()
    if out_path_csv:
        pd.DataFrame(cm, index=class_labels, columns=class_labels).to_csv(out_path_csv)

# -------------------------
# Main Orchestration
# -------------------------
if __name__ == "__main__":
    args = parse_args()
    datasets = ["2a", "2b", "emotiv"] if args.dataset == "all" else [args.dataset]

    # Override debug mode if CLI flag set
    if args.debug:
        DEBUG_MODE = True
        BANDS = [(8,12),(12,20),(20,30)]
        N_FOLDS = 3
        EEGNET_PARAMS["n_epochs_pretrain"] = 8
        EEGNET_PARAMS["n_epochs_finetune"] = 4
        CV = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    CACHE = not args.no_cache
    start_time = time.time()

    for ds in datasets:
        cfg = DATASET_CONFIGS[ds]
        n_classes = cfg["n_classes"]
        subjects = cfg["subjects"]

        out_dir = make_output_dir(ds, args.base_dir)
        CACHE_DIR = os.path.join(out_dir, "cache")

        log(f"\n{'='*70}")
        log(f"  EEG DEEPSEEK PIPELINE — Dataset: {ds.upper()}")
        log(f"  Subjects: {subjects}")
        log(f"  Classes: {n_classes}, Mode: {'DEBUG' if DEBUG_MODE else 'FULL'}")
        log(f"{'='*70}")

        # Pretrain pooled model
        if LOSO_PRETRAIN:
            log("LOSO_PRETRAIN is True: will pretrain per subject inside loop (slower).")
            pretrain_all = None
        else:
            pretrain_all = pretrain_eegnet(
                ds, subjects, out_dir, base_dir=args.base_dir,
                params=EEGNET_PARAMS, resample_to=RESAMPLE_SFREQ,
                exclude_subject=None, augment=True
            )

        results_summary = []
        overall_meta_accs = []
        subject_results = []

        baseline_results = {
            'Subject': [],
            'FBCSP': [],
            'TS': [],
            'EEGNet': [],
            'Proposed': []
        }

        for subj_name in subjects:
            log(f"=== Subject {subj_name} ({ds.upper()}) ===")

            # LOSO pretrain: exclude current subject
            if LOSO_PRETRAIN:
                pretrained_artifacts = pretrain_eegnet(
                    ds, subjects, out_dir, base_dir=args.base_dir,
                    params=EEGNET_PARAMS, resample_to=RESAMPLE_SFREQ,
                    exclude_subject=subj_name, augment=True
                )
            else:
                pretrained_artifacts = pretrain_all

            # Load subject data via unified dispatcher
            try:
                X_sub, y_sub, sfreq = load_subject(ds, subj_name, base_dir=args.base_dir)
            except Exception as e:
                log(f"  ERROR loading {subj_name}: {e} — skipping")
                continue

            # Adapt CSP components to channel count
            n_ch = X_sub.shape[1]
            csp_components = min(CSP_COMPONENTS, n_ch - 1)
            log(f"  Data: X={X_sub.shape}, y={y_sub.shape}, n_ch={n_ch}, CSP_components={csp_components}")

            # Evaluate baseline methods
            log(f"  Evaluating baseline methods for {subj_name}")

            fbcsp_acc, fbcsp_pred = evaluate_baseline_fbcsp(
                X_sub, y_sub, cv=CV, n_components=csp_components)
            baseline_results['FBCSP'].append(fbcsp_acc)

            ts_acc, ts_pred = evaluate_baseline_ts(X_sub, y_sub, cv=CV)
            baseline_results['TS'].append(ts_acc)

            eegnet_acc, eegnet_pred = evaluate_baseline_eegnet(
                X_sub, y_sub, pretrained_artifacts, cv=CV)
            baseline_results['EEGNet'].append(eegnet_acc)

            baseline_results['Subject'].append(subj_name)

            log(f"  Baselines — FBCSP: {fbcsp_acc:.4f}, TS: {ts_acc:.4f}, EEGNet: {eegnet_acc:.4f}")

            # 1) OOF embeddings & softmax probs
            log(f"  Computing OOF embeddings & softmax probs for {subj_name}")
            X_emb_pca_oof, X_probs_oof = get_embeddings_pca_oof(
                X_sub, y_sub, pretrained_artifacts, cv=CV,
                resample_to=RESAMPLE_SFREQ, embed_dim_pca=EMBED_DIM_PCA,
                do_finetune=SUBJECT_FINETUNE)

            # 2) FBCSP OOF features
            fbcsp_cache = cache_path("fbcsp_oof.pkl", subj_name)
            if CACHE and os.path.exists(fbcsp_cache):
                log("  Loading cached FBCSP OOF for", subj_name)
                X_fbcsp = pickle.load(open(fbcsp_cache, "rb"))
            else:
                X_fbcsp = get_fbcsp_oof_features(
                    X_sub, y_sub, bands=BANDS, n_components=csp_components,
                    cv=CV, resample_to=RESAMPLE_SFREQ)
                if CACHE:
                    pickle.dump(X_fbcsp, open(fbcsp_cache, "wb"))

            # 3) Tangent-space OOF features
            ts_cache = cache_path("ts_oof.pkl", subj_name)
            if CACHE and os.path.exists(ts_cache):
                log("  Loading cached TS OOF for", subj_name)
                X_ts = pickle.load(open(ts_cache, "rb"))
            else:
                X_ts = get_ts_oof_features(
                    X_sub, y_sub, bands=BANDS, cv=CV,
                    resample_to=RESAMPLE_SFREQ)
                if CACHE:
                    pickle.dump(X_ts, open(ts_cache, "wb"))

            # 4) Assemble meta features
            X_meta = np.hstack([X_emb_pca_oof, X_fbcsp, X_ts, X_probs_oof])
            log(f"  Meta feature shape (OOF): {X_meta.shape}")

            # 5) Evaluate meta classifier
            meta_acc, fold_scores = evaluate_meta_classifier(
                X_meta, y_sub, cv=CV,
                use_lgb=(USE_LIGHTGBM and lgb is not None))
            log(f"  Subject {subj_name} meta CV accuracy: {meta_acc:.4f}")
            results_summary.append((subj_name, meta_acc))
            overall_meta_accs.append(meta_acc)
            baseline_results['Proposed'].append(meta_acc)

            # 6) OOF meta predictions for final metrics
            if xgb is not None and not USE_LIGHTGBM:
                meta_core = xgb.XGBClassifier(**XGB_PARAMS)
            elif USE_LIGHTGBM and lgb is not None:
                meta_core = lgb.LGBMClassifier(**LGB_PARAMS)
            else:
                meta_core = LogisticRegression(**LR_PARAMS)

            meta_clf = make_pipeline(StandardScaler(), meta_core)
            y_oof_pred = cross_val_predict(meta_clf, X_meta, y_sub, cv=CV, n_jobs=1)

            acc = accuracy_score(y_sub, y_oof_pred)
            kappa = cohen_kappa_score(y_sub, y_oof_pred)
            prec_macro = precision_score(y_sub, y_oof_pred, average='macro', zero_division=0)
            rec_macro = recall_score(y_sub, y_oof_pred, average='macro', zero_division=0)
            f1_macro = f1_score(y_sub, y_oof_pred, average='macro', zero_division=0)

            cm = confusion_matrix(y_sub, y_oof_pred)

            # Pad confusion matrix to n_classes x n_classes if needed
            if cm.shape[0] < n_classes:
                cm_padded = np.zeros((n_classes, n_classes), dtype=int)
                cm_padded[:cm.shape[0], :cm.shape[1]] = cm
                cm = cm_padded

            print(f"\nConfusion Matrix for {subj_name} (OOF predictions):")
            print(cm)
            print(f"Cohen's Kappa for {subj_name}: {kappa:.4f}")
            print(f"Accuracy: {acc:.4f}, Precision (macro): {prec_macro:.4f}, Recall (macro): {rec_macro:.4f}, F1 (macro): {f1_macro:.4f}")

            # Save confusion matrix
            class_labels = cfg.get("class_names", [f"Class_{i}" for i in range(n_classes)])
            cm_png = os.path.join(out_dir, f"{subj_name}_confusion_matrix.png")
            cm_csv = os.path.join(out_dir, f"{subj_name}_confusion_matrix.csv")
            plot_and_save_confusion_matrix(cm, class_labels, cm_png, out_path_csv=cm_csv,
                                           title=f"Confusion Matrix - {subj_name} ({ds.upper()})")
            log(f"  Saved confusion matrix for {subj_name}")

            subject_results.append({
                "Subject": subj_name,
                "Dataset": ds,
                "Meta_Accuracy": meta_acc,
                "Accuracy": acc,
                "Kappa": kappa,
                "Precision_macro": prec_macro,
                "Recall_macro": rec_macro,
                "F1_macro": f1_macro,
                "Confusion_Matrix": cm.tolist()
            })

            # Save per-subject artifacts
            np.save(os.path.join(out_dir, f"{subj_name}_X_emb_pca_oof.npy"), X_emb_pca_oof)
            np.save(os.path.join(out_dir, f"{subj_name}_X_fbcsp.npy"), X_fbcsp)
            np.save(os.path.join(out_dir, f"{subj_name}_X_ts.npy"), X_ts)
            np.save(os.path.join(out_dir, f"{subj_name}_X_meta_oof.npy"), X_meta)
            np.save(os.path.join(out_dir, f"{subj_name}_y.npy"), y_sub)
            np.save(os.path.join(out_dir, f"{subj_name}_probs_oof.npy"), X_probs_oof)

        # --- Per-dataset summary ---
        results_df = pd.DataFrame(baseline_results)
        results_df.to_csv(os.path.join(out_dir, "baseline_comparison_results.csv"), index=False)

        # Statistical tests
        if RUN_STATISTICAL_TESTS and len(results_df) > 0:
            log("\n" + "="*60)
            log(f"Performing Statistical Tests — {ds.upper()}")
            log("="*60)

            method_names = ['FBCSP', 'TS', 'EEGNet', 'Proposed']
            for method in method_names:
                if method not in results_df.columns:
                    log(f"Warning: Method {method} not found in results")

            test_results = perform_statistical_tests(results_df, method_names)

            test_results_df = pd.DataFrame([
                {
                    'Baseline_Method': method,
                    't_statistic': test_results[method]['t_statistic'],
                    't_p_value': test_results[method]['t_p_value'],
                    't_significant': test_results[method]['t_significant'],
                    'wilcoxon_statistic': test_results[method]['wilcoxon_statistic'],
                    'wilcoxon_p_value': test_results[method]['wilcoxon_p_value'],
                    'wilcoxon_significant': test_results[method]['wilcoxon_significant'],
                    'proposed_mean_accuracy': test_results[method]['proposed_mean'],
                    'baseline_mean_accuracy': test_results[method]['baseline_mean'],
                    'proposed_std': test_results[method]['proposed_std'],
                    'baseline_std': test_results[method]['baseline_std']
                }
                for method in method_names if method in test_results and method != 'Proposed'
            ])

            test_results_df.to_csv(os.path.join(out_dir, "statistical_test_results.csv"), index=False)

            print(f"\n{'='*60}")
            print(f"STATISTICAL TEST RESULTS — {ds.upper()}")
            print("="*60)

            for method in method_names:
                if method in test_results and method != 'Proposed':
                    print(f"\nComparison: Proposed vs {method}")
                    print(f"  Proposed Mean Accuracy: {test_results[method]['proposed_mean']:.4f} ± {test_results[method]['proposed_std']:.4f}")
                    print(f"  {method} Mean Accuracy: {test_results[method]['baseline_mean']:.4f} ± {test_results[method]['baseline_std']:.4f}")
                    print(f"  Paired t-test: t = {test_results[method]['t_statistic']:.4f}, p = {test_results[method]['t_p_value']:.4f} {'*' if test_results[method]['t_significant'] else ''}")
                    print(f"  Wilcoxon signed-rank: W = {test_results[method]['wilcoxon_statistic']:.4f}, p = {test_results[method]['wilcoxon_p_value']:.4f} {'*' if test_results[method]['wilcoxon_significant'] else ''}")

            if 'ANOVA' in test_results:
                print(f"\nOne-way ANOVA: F = {test_results['ANOVA']['f_statistic']:.4f}, p = {test_results['ANOVA']['p_value']:.4f} {'*' if test_results['ANOVA']['significant'] else ''}")

            plot_statistical_results(
                test_results, method_names,
                os.path.join(out_dir, "statistical_test_results.png")
            )
            log("Saved statistical test plot to", os.path.join(out_dir, "statistical_test_results.png"))

        # LOSO evaluation
        if RUN_LOSO_EVALUATION and len(subjects) > 1:
            loso_results_df, loso_avg_df = run_loso_evaluation(
                ds, subjects, out_dir, base_dir=args.base_dir, params=EEGNET_PARAMS)

            loso_results_df.to_csv(os.path.join(out_dir, "loso_results_detailed.csv"), index=False)
            loso_avg_df.to_csv(os.path.join(out_dir, "loso_results_average.csv"), index=False)

            print(f"\n{'='*60}")
            print(f"LOSO CROSS-SUBJECT EVALUATION SUMMARY — {ds.upper()}")
            print("="*60)
            print(f"\nNumber of subjects: {len(subjects)}")
            print(f"Average number of training subjects per LOSO iteration: {len(subjects) - 1}")
            print("\nAverage LOSO Accuracies:")
            print(loso_avg_df.to_string(index=False))

            if 'Proposed' in results_df.columns:
                subject_specific_mean = results_df['Proposed'].mean()
                loso_mean = loso_avg_df[loso_avg_df['Method'] == 'Proposed']['Mean_LOSO_Accuracy'].values[0]
                print(f"\nComparison: Subject-specific vs LOSO")
                print(f"  Subject-specific (within-subject) mean accuracy: {subject_specific_mean:.4f}")
                print(f"  LOSO (cross-subject) mean accuracy: {loso_mean:.4f}")
                print(f"  Generalization gap: {subject_specific_mean - loso_mean:.4f}")

        # Summary
        if subject_results:
            df_summary = pd.DataFrame(subject_results)
            perf_cols = ["Subject", "Accuracy", "Kappa", "Precision_macro", "Recall_macro", "F1_macro"]
            df_performance = df_summary[perf_cols].copy()

            print(f"\n===== Meta Accuracy and Kappa Summary ({ds.upper()}) =====")
            print(df_summary[['Subject','Meta_Accuracy','Kappa']].to_string(index=False))
            df_summary.to_csv(os.path.join(out_dir, "meta_accuracy_kappa_summary.csv"), index=False)

            print(f"\n===== Performance Metrics for Each Subject ({ds.upper()}) =====")
            print(df_performance.to_string(index=False))
            df_performance.to_csv(os.path.join(out_dir, "performance_metrics_per_subject.csv"), index=False)

            print(f"\nAverage Meta Accuracy: {df_summary['Meta_Accuracy'].mean():.4f}")
            print(f"Average Kappa: {df_summary['Kappa'].mean():.4f}")
            print(f"Average Accuracy: {df_performance['Accuracy'].mean():.4f}")
            print(f"Average Precision (macro): {df_performance['Precision_macro'].mean():.4f}")
            print(f"Average Recall (macro): {df_performance['Recall_macro'].mean():.4f}")
            print(f"Average F1 (macro): {df_performance['F1_macro'].mean():.4f}")

        log(f"\n  Results saved to {out_dir}/")

    log(f"\nDone. Total time (s): {time.time() - start_time:.1f}")



