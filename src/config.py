"""Settings shared by all SSGNet scripts.

Data locations are read from environment variables, so nothing here needs editing:

    export BRAINLAT_ROOT=/path/to/BrainLat_dataset   # folders 1_AD, 2_bvFTD, 3_PD, 5_HC, ...
    export ADFTD_ROOT=/path/to/ds004504              # OpenNeuro ds004504 (contains derivatives/)
"""

import os
from pathlib import Path

# ============================================================
# Data locations
# ============================================================
DATA_ROOT = Path(os.environ.get("BRAINLAT_ROOT", "data/BrainLat_dataset"))
ADFTD_ROOT = Path(os.environ.get("ADFTD_ROOT", "data/ds004504"))

# Feature vers.
FEATURE_VERSION = "v4"

# ============================================================
# BrainLat recording and epoching
# ============================================================
GROUPS = {"5_HC": 0, "1_AD": 1, "3_PD": 2}   # used only by data_utils.discover_subjects

N_CHANNELS = 128
TARGET_SFREQ = 512

WINDOW_SEC = 10.0
STRIDE_SEC = 10.0                     # non-overlapping 10-s epochs
WINDOW_SAMPLES = int(TARGET_SFREQ * WINDOW_SEC)
STRIDE_SAMPLES = int(TARGET_SFREQ * STRIDE_SEC)

# Zero-phase FIR band-pass applied to every recording before epoching.
COMMON_BANDPASS = (1.0, 40.0)

# A recording with up to this many channels missing gets them back by
# spherical-spline interpolation on the BioSemi128 montage.
MAX_INTERPOLATED_CHANNELS = 3

# ============================================================
# Spectral features (Section 3.4): half-open bands, Hann-tapered periodogram
# ============================================================
BANDS = [
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 40.0),
]
N_NODE_FEATURES = 10
FEATURE_EPS = 1e-8
SPECTRAL_TAPER = "hann"

# Folder names kept as in the runs of the paper (the cache holds all BrainLat groups).
CACHE_ROOT = Path(f"cache/brainlat_ssgnet_{FEATURE_VERSION}_AD_PD_HC_{int(WINDOW_SEC)}s_features")
OUT_ROOT = Path(f"outputs/brainlat_ssgnet_{FEATURE_VERSION}_AD_PD_HC_{int(WINDOW_SEC)}s")

# ============================================================
# Graphs k nearest neighbours per node
# ============================================================
GRAPH_K = 8                 # BrainLat (128 channels); ADFTD uses k = 4 in adftd_step3.py
GRAPH_SIGMA_SCALE = 1.0
FUNCTIONAL_GRAPH_K = 8
HYBRID_ALPHA = 0.00         # legacy option of data_utils; the hybrid graph is not used

# ============================================================
# SSGNet and training
# ============================================================
HIDDEN_DIM = 64
GCN_LAYERS = 3
DROPOUT = 0.50
MLP_DIM = 96

BATCH_SIZE = 256
EPOCHS = 80
LR = 5e-4                   # sensitivity run: step3_cv.py --lr 5e-5
WEIGHT_DECAY = 2e-3
PATIENCE = 15
GRAD_CLIP = 2.0

NUM_WORKERS = 2
DEVICE = "cuda"
