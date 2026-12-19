from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.neighbors import NearestNeighbors

from config import (
    DATA_ROOT,
    GROUPS,
    N_CHANNELS,
    TARGET_SFREQ,
    WINDOW_SAMPLES,
    STRIDE_SAMPLES,
    BANDS,
    FEATURE_EPS,
    N_NODE_FEATURES,
    GRAPH_K,
    GRAPH_SIGMA_SCALE,
    CACHE_ROOT,
    HYBRID_ALPHA,
    FUNCTIONAL_GRAPH_K,
    COMMON_BANDPASS,
    SPECTRAL_TAPER,
    MAX_INTERPOLATED_CHANNELS,
)


@dataclass
class SubjectMeta:
    subject_id: str
    group: str
    label: int
    site: str
    path: Path


def canonical_biosemi_order() -> List[str]:
    return [
        f"{block}{i}"
        for block in "ABCD"
        for i in range(1, 33)
    ]


def _site_from_path(
    path: Path,
    group_dir: Path,
) -> str:
    try:
        return path.relative_to(
            group_dir
        ).parts[0]
    except Exception:
        return "UNK"


def _subject_from_path(
    path: Path,
) -> str:
    for p in path.parts:
        if p.startswith("sub-"):
            return p

    return path.stem


def discover_subjects(
    data_root: Path = DATA_ROOT,
) -> pd.DataFrame:

    rows = []

    for group, label in GROUPS.items():

        group_dir = (
            data_root / group
        )

        if not group_dir.exists():
            continue

        for p in sorted(
            group_dir.rglob("*.set")
        ):

            rows.append({
                "subject_id":
                    _subject_from_path(p),

                "group":
                    group,

                "label":
                    int(label),

                "site":
                    _site_from_path(
                        p,
                        group_dir,
                    ),

                "path":
                    str(p),
            })

    df = pd.DataFrame(rows)

    if (
        not df.empty
        and df["subject_id"]
        .duplicated()
        .any()
    ):

        dup = (
            df[
                df["subject_id"]
                .duplicated(False)
            ]["subject_id"]
            .tolist()
        )

        raise RuntimeError(
            f"Duplicate subject IDs discovered: {dup}"
        )

    return df


def _resample(
    data: np.ndarray,
    sfreq: float,
    target: int,
) -> np.ndarray:

    if (
        abs(
            float(sfreq)
            -
            float(target)
        )
        <
        1e-8
    ):

        return data.astype(
            np.float32,
            copy=False,
        )

    sf_int = int(
        round(
            float(sfreq)
        )
    )

    g = gcd(
        sf_int,
        int(target),
    )

    return resample_poly(
        data,
        up=int(target) // g,
        down=sf_int // g,
        axis=1,
    ).astype(
        np.float32,
        copy=False,
    )


def _read_eeglab_any(path: Path):
   

    import shutil
    import tempfile

    def _read(p):
        try:
            raw = mne.io.read_raw_eeglab(str(p), preload=True, verbose=False)
            return raw.get_data(), raw.info["sfreq"], raw.ch_names, "continuous"
        except Exception as exc:
            if "number of trials" not in str(exc).lower():
                raise
        ep = mne.io.read_epochs_eeglab(str(p), verbose=False)
        x = ep.get_data()                      # [trials, ch, times]
        return (np.concatenate(list(x), axis=1), ep.info["sfreq"],
                ep.ch_names, f"epoched:{x.shape[0]}x{x.shape[2] / ep.info['sfreq']:.1f}s")

    try:
        return _read(path)
    except Exception as exc:
        msg = str(exc)
        fdts = sorted(Path(path).parent.glob("*.fdt"))
        if not (".fdt" in msg and ("not find" in msg or "not found" in msg)
                and len(fdts) == 1):
            raise
        from pymatreader import read_mat
        hdr = read_mat(str(path))
        hdr = hdr.get("EEG", hdr)
        expected = Path(str(hdr.get("data", ""))).name
        if not expected.endswith(".fdt"):
            raise
        tmp = Path(tempfile.mkdtemp(prefix="brainlat_fdtfix_"))
        try:
            (tmp / Path(path).name).symlink_to(Path(path).resolve())
            (tmp / expected).symlink_to(fdts[0].resolve())
            out = _read(tmp / Path(path).name)
            return out[0], out[1], out[2], out[3] + "+fdt_renamed"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def load_raw_subject(
    meta: SubjectMeta,
) -> np.ndarray:

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, sfreq, ch_names, kind = _read_eeglab_any(meta.path)

    expected = canonical_biosemi_order()
    extra = [c for c in ch_names if c not in expected]
    if extra:
        raise ValueError(f"{meta.subject_id}: unexpected channels {extra[:8]}")
    missing = [c for c in expected if c not in ch_names]

    if len(missing) > MAX_INTERPOLATED_CHANNELS:
        raise ValueError(
            f"{meta.subject_id}: {len(missing)} channels missing {missing[:8]}"
        )

    full = np.zeros((len(expected), data.shape[1]), dtype=np.float64)
    for i, c in enumerate(expected):
        if c in ch_names:
            full[i] = data[ch_names.index(c)]

    if missing:
        # v4: a recording released with a removed channel (AR_sub-40013 has 127) gets it
        # back by spherical-spline interpolation on the BioSemi128 montage, as BrainLat
        # did for its other recordings.
        info = mne.create_info(expected, float(sfreq), "eeg")
        raw = mne.io.RawArray(full, info, verbose=False)
        raw.set_montage("biosemi128", verbose=False)
        raw.info["bads"] = list(missing)
        raw.interpolate_bads(reset_bads=True, verbose=False)
        full = raw.get_data()
        print(f"  [{meta.subject_id}] interpolated missing channel(s): {missing}")

    data = full * 1e6                                    # volts -> microvolts

    # Common band-pass for every recording (v4), before resampling and epoching.
    if COMMON_BANDPASS is not None:
        data = mne.filter.filter_data(
            data,
            sfreq=float(sfreq),
            l_freq=COMMON_BANDPASS[0],
            h_freq=COMMON_BANDPASS[1],
            method="fir",
            phase="zero",
            fir_design="firwin",
            verbose=False,
        )

    data = _resample(data.astype(np.float32), float(sfreq), TARGET_SFREQ)
    return data


def paper_segment_normalize(
    seg: np.ndarray,
) -> np.ndarray:

  

    x = seg.astype(
        np.float32,
        copy=True,
    )

    x -= x.mean(
        axis=1,
        keepdims=True,
    )

    mu = float(
        x.mean()
    )

    sd = float(
        x.std()
    )

    if sd < 1e-8:
        sd = 1.0

    x = (
        x - mu
    ) / sd

    return x.astype(
        np.float32,
        copy=False,
    )


def segment_starts(
    n_samples: int,
) -> np.ndarray:

    if (
        n_samples
        <
        WINDOW_SAMPLES
    ):

        return np.array(
            [],
            dtype=np.int64,
        )

    return np.arange(
        0,
        n_samples
        -
        WINDOW_SAMPLES
        +
        1,
        STRIDE_SAMPLES,
        dtype=np.int64,
    )


def spectral_shape_features(
    seg: np.ndarray,
) -> np.ndarray:
    
    x = paper_segment_normalize(seg).astype(np.float64)

    if SPECTRAL_TAPER == "hann":
        w = np.hanning(x.shape[1])
        x = x * w[None, :]
    elif SPECTRAL_TAPER is not None:
        raise ValueError(f"Unknown SPECTRAL_TAPER: {SPECTRAL_TAPER}")

    spec = np.fft.rfft(x, axis=1)
    psd = spec.real ** 2 + spec.imag ** 2
    freqs = np.fft.rfftfreq(x.shape[1], d=1.0 / TARGET_SFREQ)

    f_lo = BANDS[0][1]
    f_hi = BANDS[-1][2]
    in_range = (freqs >= f_lo) & (freqs < f_hi)          # [1, 40) Hz
    f = freqs[in_range]
    p = np.maximum(psd[:, in_range], FEATURE_EPS)        # floor only against log(0)

    total = p.sum(axis=1)                                 # > 0 because of the floor
    rel = np.stack(
        [p[:, (f >= lo) & (f < hi)].sum(axis=1) / total for _, lo, hi in BANDS],
        axis=1,
    )                                                     # rows sum to 1

    pn = p / total[:, None]                               # exact probabilities
    entropy = -(pn * np.log(pn)).sum(axis=1) / np.log(pn.shape[1])
    centroid = ((pn * f[None, :]).sum(axis=1) - f_lo) / (f_hi - f_lo)

    delta, theta, alpha, beta = rel[:, 0], rel[:, 1], rel[:, 2], rel[:, 3]
    eps = FEATURE_EPS
    log_theta_alpha = np.log((theta + eps) / (alpha + eps))
    log_slow_fast = np.log((delta + theta + eps) / (alpha + beta + eps))
    log_alpha_beta = np.log((alpha + eps) / (beta + eps))

    feat = np.concatenate(
        [rel, entropy[:, None], centroid[:, None], log_theta_alpha[:, None],
         log_slow_fast[:, None], log_alpha_beta[:, None]],
        axis=1,
    ).astype(np.float32)

    assert feat.shape == (N_CHANNELS, N_NODE_FEATURES)
    return feat


def extract_subject_features(
    meta: SubjectMeta,
) -> np.ndarray:

    data = load_raw_subject(
        meta
    )

    starts = segment_starts(
        data.shape[1]
    )

    feats = np.empty(
        (
            len(starts),
            N_CHANNELS,
            N_NODE_FEATURES,
        ),
        dtype=np.float32,
    )

    for i, s in enumerate(
        starts
    ):

        feats[i] = (
            spectral_shape_features(
                data[
                    :,
                    s:s + WINDOW_SAMPLES
                ]
            )
        )

    return feats


def build_feature_cache(
    metas: List[SubjectMeta],
    force: bool = False,
) -> Dict[str, np.ndarray]:

    CACHE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    out = {}

    for i, meta in enumerate(
        metas,
        1,
    ):

        fp = (
            CACHE_ROOT
            /
            f"{meta.subject_id}.npz"
        )

        if (
            fp.exists()
            and not force
        ):

            arr = (
                np.load(fp)["features"]
                .astype(np.float32)
            )

            source = "cache"

        else:

            arr = extract_subject_features(
                meta
            )

            np.savez_compressed(
                fp,
                features=arr,
            )

            source = "computed"

        out[
            meta.subject_id
        ] = arr

        print(
            f"[features "
            f"{i:02d}/"
            f"{len(metas):02d}] "
            f"{meta.subject_id}: "
            f"{len(arr)} segments "
            f"({source})"
        )

    return out


def fit_train_feature_scaler(
    train_ids: List[str],
    feature_cache: Dict[
        str,
        np.ndarray
    ],
):

    """
    Fit one mean/std per feature dimension
    using TRAIN subjects only.
    """

    sums = np.zeros(
        N_NODE_FEATURES,
        dtype=np.float64,
    )

    sums2 = np.zeros(
        N_NODE_FEATURES,
        dtype=np.float64,
    )

    count = 0

    for sid in train_ids:

        x = (
            feature_cache[sid]
            .astype(np.float64)
        )

        sums += x.sum(
            axis=(0, 1)
        )

        sums2 += (
            x * x
        ).sum(
            axis=(0, 1)
        )

        count += (
            x.shape[0]
            *
            x.shape[1]
        )

    mean = (
        sums
        /
        max(
            count,
            1,
        )
    )

    var = (
        sums2
        /
        max(
            count,
            1,
        )
        -
        mean * mean
    )

    std = np.sqrt(
        np.maximum(
            var,
            1e-8,
        )
    )

    return (
        mean.astype(
            np.float32
        ),
        std.astype(
            np.float32
        ),
    )


def apply_feature_scaler(
    feature_cache: Dict[
        str,
        np.ndarray
    ],
    mean: np.ndarray,
    std: np.ndarray,
):

    return {
        sid:
        (
            (
                x
                -
                mean[
                    None,
                    None,
                    :
                ]
            )
            /
            std[
                None,
                None,
                :
            ]
        ).astype(
            np.float32
        )

        for sid, x
        in feature_cache.items()
    }


# ============================================================
# Geometry graph
# ============================================================

def get_biosemi128_positions() -> Tuple[
    List[str],
    np.ndarray,
]:

    montage = (
        mne.channels
        .make_standard_montage(
            "biosemi128"
        )
    )

    pos = (
        montage
        .get_positions()[
            "ch_pos"
        ]
    )

    names = (
        canonical_biosemi_order()
    )

    xyz = np.stack(
        [
            pos[n]
            for n in names
        ],
        axis=0,
    ).astype(
        np.float32
    )

    return names, xyz


def build_graph_adjacency() -> np.ndarray:

    """
    Fixed BioSemi128 geometry graph.
    """

    _, xyz = (
        get_biosemi128_positions()
    )

    nbrs = NearestNeighbors(
        n_neighbors=GRAPH_K + 1
    ).fit(
        xyz
    )

    distances, indices = (
        nbrs.kneighbors(
            xyz
        )
    )

    d_nonself = (
        distances[
            :,
            1:
        ]
        .reshape(-1)
    )

    sigma = float(
        np.median(
            d_nonself
        )
        *
        GRAPH_SIGMA_SCALE
    )

    sigma = max(
        sigma,
        1e-6,
    )

    A = np.zeros(
        (
            N_CHANNELS,
            N_CHANNELS,
        ),
        dtype=np.float32,
    )

    for i in range(
        N_CHANNELS
    ):

        for d, j in zip(
            distances[
                i,
                1:
            ],
            indices[
                i,
                1:
            ],
        ):

            w = np.exp(
                -(
                    float(d) ** 2
                )
                /
                (
                    2.0
                    *
                    sigma ** 2
                )
            )

            A[
                i,
                j
            ] = max(
                A[
                    i,
                    j
                ],
                w,
            )

            A[
                j,
                i
            ] = max(
                A[
                    j,
                    i
                ],
                w,
            )

    A += np.eye(
        N_CHANNELS,
        dtype=np.float32,
    )

    deg = A.sum(
        axis=1
    )

    D = np.diag(
        1.0
        /
        np.sqrt(
            np.maximum(
                deg,
                1e-8,
            )
        )
    )

    return (
        D
        @
        A
        @
        D
    ).astype(
        np.float32
    )


# ============================================================
# Functional connectivity graph
# TRAIN SUBJECTS ONLY
# ============================================================

def normalize_adjacency(
    A: np.ndarray,
) -> np.ndarray:

    A = np.asarray(
        A,
        dtype=np.float32,
    )

    # Symmetrize
    A = np.maximum(
        A,
        A.T,
    )

    # Self-loops
    A = (
        A
        +
        np.eye(
            A.shape[0],
            dtype=np.float32,
        )
    )

    deg = A.sum(
        axis=1
    )

    D = np.diag(
        1.0
        /
        np.sqrt(
            np.maximum(
                deg,
                1e-8,
            )
        )
    )

    return (
        D
        @
        A
        @
        D
    ).astype(
        np.float32
    )



def _sparsify_topk_symmetric(
    A: np.ndarray,
    top_k: int,
) -> np.ndarray:
    """Keep the strongest top-k connections per node and symmetrize."""
    A = np.asarray(A, dtype=np.float64)
    sparse_A = np.zeros_like(A, dtype=np.float32)

    for i in range(N_CHANNELS):
        row = A[i].copy()
        row[i] = -np.inf
        idx = np.argsort(row)[-top_k:]

        for j in idx:
            if i == j:
                continue

            w = float(A[i, j])

            sparse_A[i, j] = max(
                sparse_A[i, j],
                w,
            )
            sparse_A[j, i] = max(
                sparse_A[j, i],
                w,
            )

    return sparse_A


def build_train_multiband_functional_adjacency(
    train_ids: List[str],
    meta_map: Dict[str, SubjectMeta],
    top_k: int = FUNCTIONAL_GRAPH_K,
) -> np.ndarray:
  

    band_corr_sums = {
        name: np.zeros(
            (N_CHANNELS, N_CHANNELS),
            dtype=np.float64,
        )
        for name, _, _ in BANDS
    }

    n_epochs = 0

    print("\n==========================================")
    print("Building TRAIN-only MULTI-BAND functional graph")
    print(
        "Bands: "
        + ", ".join(
            f"{name}({lo:g}-{hi:g}Hz)"
            for name, lo, hi in BANDS
        )
    )
    print("==========================================")

    # Build filters once and reuse them for every epoch.
    nyquist = 0.5 * float(TARGET_SFREQ)
    band_sos = {}

    for name, lo, hi in BANDS:
        low = max(float(lo) / nyquist, 1e-6)
        high = min(float(hi) / nyquist, 0.999999)

        if not 0.0 < low < high < 1.0:
            raise ValueError(
                f"Invalid band {name}: {lo}-{hi} Hz "
                f"for sampling rate {TARGET_SFREQ} Hz."
            )

        band_sos[name] = butter(
            4,
            [low, high],
            btype="bandpass",
            output="sos",
        )

    for si, sid in enumerate(train_ids, 1):
        meta = meta_map[sid]
        data = load_raw_subject(meta)
        starts = segment_starts(data.shape[1])

        print(
            f"[multiband functional "
            f"{si:02d}/{len(train_ids):02d}] "
            f"{sid}: {len(starts)} epochs"
        )

        for s in starts:
            epoch = data[:, s:s + WINDOW_SAMPLES]
            epoch = paper_segment_normalize(epoch)

            for name, _, _ in BANDS:
                band_epoch = sosfiltfilt(
                    band_sos[name],
                    epoch,
                    axis=1,
                )

                corr = np.corrcoef(band_epoch)

                corr = np.nan_to_num(
                    corr,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )

                corr = np.abs(corr)
                np.fill_diagonal(corr, 0.0)

                band_corr_sums[name] += corr

            n_epochs += 1

    if n_epochs == 0:
        raise RuntimeError(
            "No training epochs available for multi-band functional graph."
        )

    normalized_band_graphs = []

    print(
        f"\nMulti-band graph built from "
        f"{n_epochs} TRAIN epochs."
    )

    for name, _, _ in BANDS:
        mean_A = band_corr_sums[name] / float(n_epochs)

        sparse_A = _sparsify_topk_symmetric(
            mean_A,
            top_k=top_k,
        )

        A_band = normalize_adjacency(sparse_A)
        normalized_band_graphs.append(A_band)

        n_edges = int(
            np.count_nonzero(
                np.triu(sparse_A, k=1)
            )
        )

        print(
            f"  {name:5s}: "
            f"top-k={top_k} | "
            f"undirected edges={n_edges}"
        )

    # Equal-weight fusion across delta/theta/alpha/beta/gamma.
    A_multiband = np.mean(
        np.stack(
            normalized_band_graphs,
            axis=0,
        ),
        axis=0,
    )

    A_multiband = normalize_adjacency(
        A_multiband
    )

    print(
        f"Equal band weights: "
        f"{1.0 / len(BANDS):.2f} each"
    )
    print(
        f"Multi-band functional graph shape: "
        f"{A_multiband.shape}"
    )

    return A_multiband


def build_multiband_hybrid_adjacency(
    train_ids: List[str],
    meta_map: Dict[str, SubjectMeta],
    alpha: float = HYBRID_ALPHA,
    functional_k: int = FUNCTIONAL_GRAPH_K,
) -> np.ndarray:
    """
    Geometry + multi-band functional graph.

        A_final =
            alpha * A_geometry
            +
            (1-alpha) * A_multiband_functional

    alpha=0.0 -> multi-band functional only
    alpha=0.5 -> equal geometry + multi-band functional
    alpha=1.0 -> geometry only
    """

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(
            f"alpha must be in [0,1], got {alpha}"
        )

    print("\n==========================================")
    print("Building MULTI-BAND BrainLat graph")
    print("==========================================")

    A_geometry = build_graph_adjacency()

    A_functional = build_train_multiband_functional_adjacency(
        train_ids=train_ids,
        meta_map=meta_map,
        top_k=functional_k,
    )

    A_final = (
        alpha * A_geometry
        +
        (1.0 - alpha) * A_functional
    )

    A_final = normalize_adjacency(A_final)

    print("\nMulti-band graph complete:")
    print(f"geometry weight   = {alpha:.2f}")
    print(f"multi-band weight = {1.0-alpha:.2f}")
    print(f"functional k      = {functional_k}")
    print(f"graph shape       = {A_final.shape}")

    return A_final



def build_train_alpha_functional_adjacency(
    train_ids: List[str],
    meta_map: Dict[str, SubjectMeta],
    top_k: int = FUNCTIONAL_GRAPH_K,
) -> np.ndarray:
    """
    Build a TRAIN-only alpha-band (8-13 Hz) functional connectivity graph.

    For every 10-second training epoch:
      1) apply the same MTDNet-style normalization;
      2) band-pass filter to alpha, 8-13 Hz;
      3) compute absolute Pearson channel correlation;
      4) average correlation matrices across TRAIN epochs;
      5) keep strongest top-k edges per node;
      6) normalize adjacency.

    Validation and test recordings are never used.
    """

    corr_sum = np.zeros(
        (N_CHANNELS, N_CHANNELS),
        dtype=np.float64,
    )

    n_epochs = 0

    nyquist = 0.5 * float(TARGET_SFREQ)
    low = 8.0 / nyquist
    high = 13.0 / nyquist

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        output="sos",
    )

    print("\n==========================================")
    print("Building TRAIN-only ALPHA functional graph")
    print("Alpha band: 8-13 Hz")
    print("==========================================")

    for si, sid in enumerate(train_ids, 1):

        meta = meta_map[sid]
        data = load_raw_subject(meta)
        starts = segment_starts(data.shape[1])

        print(
            f"[alpha functional "
            f"{si:02d}/{len(train_ids):02d}] "
            f"{sid}: {len(starts)} epochs"
        )

        for s in starts:

            epoch = data[:, s:s + WINDOW_SAMPLES]
            epoch = paper_segment_normalize(epoch)

            alpha_epoch = sosfiltfilt(
                sos,
                epoch,
                axis=1,
            )

            corr = np.corrcoef(alpha_epoch)

            corr = np.nan_to_num(
                corr,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            corr = np.abs(corr)
            np.fill_diagonal(corr, 0.0)

            corr_sum += corr
            n_epochs += 1

    if n_epochs == 0:
        raise RuntimeError(
            "No training epochs available for alpha functional graph."
        )

    A = corr_sum / float(n_epochs)

    sparse_A = _sparsify_topk_symmetric(
        A,
        top_k=top_k,
    )

    print(
        f"\nAlpha functional graph built from "
        f"{n_epochs} TRAIN epochs."
    )
    print(
        f"Alpha functional top-k per node: "
        f"{top_k}"
    )

    return normalize_adjacency(
        sparse_A
    )


def build_alpha_hybrid_adjacency(
    train_ids: List[str],
    meta_map: Dict[str, SubjectMeta],
    alpha: float = HYBRID_ALPHA,
    functional_k: int = FUNCTIONAL_GRAPH_K,
) -> np.ndarray:
    """
    Geometry + alpha-band functional graph.

        A_final =
            alpha * A_geometry
            +
            (1-alpha) * A_alpha_functional

    For alpha-band functional-only use HYBRID_ALPHA = 0.0.
    """

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(
            f"alpha must be in [0,1], got {alpha}"
        )

    print("\n==========================================")
    print("Building ALPHA-BAND BrainLat graph")
    print("==========================================")

    A_geometry = build_graph_adjacency()

    A_functional = build_train_alpha_functional_adjacency(
        train_ids=train_ids,
        meta_map=meta_map,
        top_k=functional_k,
    )

    A_final = (
        alpha * A_geometry
        +
        (1.0 - alpha) * A_functional
    )

    A_final = normalize_adjacency(
        A_final
    )

    print("\nAlpha-band graph complete:")
    print(f"geometry weight   = {alpha:.2f}")
    print(f"alpha-band weight = {1.0-alpha:.2f}")
    print(f"functional k      = {functional_k}")
    print(f"graph shape       = {A_final.shape}")

    return A_final


def build_train_functional_adjacency(
    train_ids: List[str],
    meta_map: Dict[
        str,
        SubjectMeta,
    ],
    top_k: int = FUNCTIONAL_GRAPH_K,
) -> np.ndarray:

    """
    Build a functional connectivity graph using
    TRAIN SUBJECTS ONLY.

    For every training 10-second epoch:
      1) normalize the epoch;
      2) calculate absolute Pearson correlation;
      3) average correlation matrices;
      4) keep strongest top-k connections per node.

    Validation and test recordings are never used.
    """

    corr_sum = np.zeros(
        (
            N_CHANNELS,
            N_CHANNELS,
        ),
        dtype=np.float64,
    )

    n_epochs = 0

    print(
        "\n=========================================="
    )

    print(
        "Building TRAIN-only functional graph"
    )

    print(
        "=========================================="
    )

    for si, sid in enumerate(
        train_ids,
        1,
    ):

        meta = meta_map[
            sid
        ]

        data = load_raw_subject(
            meta
        )

        starts = segment_starts(
            data.shape[1]
        )

        print(
            f"[functional "
            f"{si:02d}/"
            f"{len(train_ids):02d}] "
            f"{sid}: "
            f"{len(starts)} epochs"
        )

        for s in starts:

            epoch = data[
                :,
                s:s
                +
                WINDOW_SAMPLES
            ]

            epoch = (
                paper_segment_normalize(
                    epoch
                )
            )

            corr = np.corrcoef(
                epoch
            )

            corr = np.nan_to_num(
                corr,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

            corr = np.abs(
                corr
            )

            np.fill_diagonal(
                corr,
                0.0,
            )

            corr_sum += corr

            n_epochs += 1

    if n_epochs == 0:

        raise RuntimeError(
            "No training epochs available "
            "for functional graph."
        )

    A = (
        corr_sum
        /
        float(
            n_epochs
        )
    )

    sparse_A = np.zeros_like(
        A,
        dtype=np.float32,
    )

    for i in range(
        N_CHANNELS
    ):

        row = (
            A[i]
            .copy()
        )

        row[i] = -np.inf

        idx = np.argsort(
            row
        )[
            -top_k:
        ]

        for j in idx:

            if i == j:
                continue

            w = float(
                A[
                    i,
                    j
                ]
            )

            sparse_A[
                i,
                j
            ] = max(
                sparse_A[
                    i,
                    j
                ],
                w,
            )

            sparse_A[
                j,
                i
            ] = max(
                sparse_A[
                    j,
                    i
                ],
                w,
            )

    print(
        f"\nFunctional graph built from "
        f"{n_epochs} training epochs."
    )

    print(
        f"Functional top-k per node: "
        f"{top_k}"
    )

    return normalize_adjacency(
        sparse_A
    )


# ============================================================
# Hybrid geometry + functional graph
# ============================================================

def build_hybrid_adjacency(
    train_ids: List[str],
    meta_map: Dict[
        str,
        SubjectMeta,
    ],
    alpha: float = HYBRID_ALPHA,
    functional_k: int = FUNCTIONAL_GRAPH_K,
) -> np.ndarray:

    """
    Hybrid graph:

        A_hybrid =
            alpha * A_geometry
            +
            (1-alpha) * A_functional

    alpha=1.0 -> geometry only
    alpha=0.0 -> functional only
    alpha=0.5 -> equal mixture
    """

    if not (
        0.0
        <=
        alpha
        <=
        1.0
    ):

        raise ValueError(
            f"alpha must be in [0,1], "
            f"got {alpha}"
        )

    print(
        "\n=========================================="
    )

    print(
        "Building hybrid BrainLat graph"
    )

    print(
        "=========================================="
    )

    A_geometry = (
        build_graph_adjacency()
    )

    A_functional = (
        build_train_functional_adjacency(
            train_ids=train_ids,
            meta_map=meta_map,
            top_k=functional_k,
        )
    )

    A_hybrid = (
        alpha
        *
        A_geometry
        +
        (
            1.0
            -
            alpha
        )
        *
        A_functional
    )

    # Normalize once after fusion
    A_hybrid = (
        normalize_adjacency(
            A_hybrid
        )
    )

    print(
        f"\nHybrid graph complete:"
    )

    print(
        f"geometry weight   = "
        f"{alpha:.2f}"
    )

    print(
        f"functional weight = "
        f"{1.0-alpha:.2f}"
    )

    print(
        f"functional k      = "
        f"{functional_k}"
    )

    print(
        f"graph shape       = "
        f"{A_hybrid.shape}"
    )

    return A_hybrid


def dataframe_to_metas(
    df: pd.DataFrame,
) -> List[SubjectMeta]:

    return [
        SubjectMeta(
            subject_id=r.subject_id,
            group=r.group,
            label=int(
                r.label
            ),
            site=r.site,
            path=Path(
                r.path
            ),
        )

        for r in df.itertuples(
            index=False
        )
    ]
