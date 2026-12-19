"""
Step 2d: junction check for the epoched BrainLat PD recordings.

The 12 epoched PD files hold 1-s epochs ("_reject" files, 294-609 epochs each), and
step2 concatenates them before cutting 10-s windows. This script

  1. reports the epoch length and how many junctions between epochs are real
     discontinuities (EEGLAB event metadata, where present, and the size of the
     signal step across each junction compared with ordinary sample-to-sample steps);
  2. compares the features of epoched and continuous PD recordings (and HC, AD),
     both from the existing 10-s cache and from junction-free 1-s windows
     (each original 1-s epoch on its own; continuous PD cut into 1-s windows);
  3. builds junction-free 10-s windows from runs of contiguous epochs and, with
     --rerun, repeats the HC/AD/PD cross-validation with them.

Run from the repository folder, after step2_build_features.py:
    python -u src/step2d_pd_junction_check.py 2>&1 | tee step2d_log.txt
    python -u src/step2d_pd_junction_check.py --rerun                     # logreg only
    python -u src/step2d_pd_junction_check.py --rerun --graphs geometry   # + SSGNet
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data_utils import (  # noqa: E402
    _read_eeglab_any,
    _resample,
    canonical_biosemi_order,
    spectral_shape_features,
)

FEATS = ["rel_delta", "rel_theta", "rel_alpha", "rel_beta", "rel_gamma",
         "entropy", "centroid", "log_theta_alpha", "log_slow_fast", "log_alpha_beta"]
REPO = Path(__file__).resolve().parent.parent
OUT = Path("outputs/step2d_pd_junctions")
JF_CACHE = Path(f"cache/brainlat_ssgnet_{config.FEATURE_VERSION}_junctionfree_features")
JUMP_PCT = 99.9          # a junction step above this percentile of within-epoch steps = discontinuity


# ------------------------------------------------------------------ cohort and reading

def load_cohort() -> pd.DataFrame:
    c = pd.read_csv(REPO / "cohort" / "cohort_v4.csv")
    c = c[c["include"]].copy()
    c["recording_type"] = np.where(c["file"].str.contains("_reject"), "epoched", "continuous")
    c["abs_path"] = [Path(p) if Path(p).is_absolute() else config.DATA_ROOT / p for p in c["path"]]
    return c.reset_index(drop=True)


def read_recording(path: Path):
    """Return (data [µV], sfreq, kind); epoched data come back as [trials, ch, times]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, sfreq, ch_names, kind = _read_eeglab_any(path)
    order = canonical_biosemi_order()
    if any(c not in ch_names for c in order):
        raise ValueError(f"{path.name}: not all 128 BioSemi labels present")
    data = data[[ch_names.index(c) for c in order]] * 1e6
    m = re.match(r"epoched:(\d+)x", kind)
    if m:
        n = int(m.group(1))
        T = data.shape[1] // n
        data = data[:, : n * T].reshape(len(order), n, T).transpose(1, 0, 2)
    return data, float(sfreq), kind


def epoch_onsets_from_metadata(path: Path, n_trials: int):
    """Original-time onset of each epoch from EEG.epoch / EEG.urevent, or None."""
    try:
        from pymatreader import read_mat
        eeg = read_mat(str(path))
        eeg = eeg.get("EEG", eeg)
        ep, ur = eeg.get("epoch"), eeg.get("urevent")
        if ep is None or ur is None:
            return None
        ur_lat = np.ravel(ur["latency"] if isinstance(ur, dict) else [u["latency"] for u in ur]).astype(float)
        if isinstance(ep, dict):
            ep = [{k: ep[k][i] for k in ep} for i in range(n_trials)]
        onsets = []
        for e in ep:
            eur = np.atleast_1d(e["eventurevent"]).astype(float)
            elat = np.atleast_1d(e["eventlatency"]).astype(float)       # ms from time zero
            j = int(np.argmin(np.abs(elat)))
            if not np.isfinite(eur[j]):
                return None
            onsets.append(ur_lat[int(eur[j]) - 1] - elat[j] * 1e-3 * float(np.ravel(eeg["srate"])[0]))
        return np.asarray(onsets)
    except Exception:
        return None


def junction_steps(X: np.ndarray):
    """RMS step across each junction and the within-epoch step distribution."""
    within = np.sqrt((np.diff(X, axis=2) ** 2).mean(axis=1)).ravel()
    jump = np.sqrt(((X[1:, :, 0] - X[:-1, :, -1]) ** 2).mean(axis=1))
    thr = np.percentile(within, JUMP_PCT)
    return jump, within, thr


def runs_of_true(mask: np.ndarray):
    """(start, length) of runs of epochs joined by contiguous junctions."""
    runs, start = [], 0
    for j, ok in enumerate(mask):
        if not ok:
            runs.append((start, j - start + 1))
            start = j + 1
    runs.append((start, len(mask) - start + 1))
    return runs


# ------------------------------------------------------------------ features

def features_1s(X_trials: np.ndarray, sfreq: float) -> np.ndarray:
    """Spectral features of each 1-s epoch on its own (no further filtering)."""
    out = []
    for x in X_trials:
        out.append(spectral_shape_features(_resample(x.astype(np.float32), sfreq, config.TARGET_SFREQ)))
    return np.stack(out)


def features_1s_continuous(data: np.ndarray, sfreq: float) -> np.ndarray:
    x = _resample(data.astype(np.float32), sfreq, config.TARGET_SFREQ)
    T = int(config.TARGET_SFREQ)
    return np.stack([spectral_shape_features(x[:, s:s + T]) for s in range(0, x.shape[1] - T + 1, T)])


def features_10s_runs(X_trials: np.ndarray, sfreq: float, runs) -> np.ndarray:
    """10-s windows inside runs of contiguous epochs, filtered as in step2."""
    out = []
    for start, length in runs:
        seg = np.concatenate(list(X_trials[start:start + length]), axis=1).astype(np.float64)
        if seg.shape[1] / sfreq < config.WINDOW_SEC:
            continue
        seg = mne.filter.filter_data(seg, sfreq, *config.COMMON_BANDPASS, method="fir",
                                     phase="zero", fir_design="firwin", verbose=False)
        seg = _resample(seg.astype(np.float32), sfreq, config.TARGET_SFREQ)
        for s in range(0, seg.shape[1] - config.WINDOW_SAMPLES + 1, config.STRIDE_SAMPLES):
            out.append(spectral_shape_features(seg[:, s:s + config.WINDOW_SAMPLES]))
    return np.stack(out) if out else np.empty((0, config.N_CHANNELS, config.N_NODE_FEATURES), np.float32)


def compare(df: pd.DataFrame, a: str, b: str, label: str) -> pd.DataFrame:
    rows = []
    for f in FEATS:
        xa, xb = df.loc[df["set"] == a, f], df.loc[df["set"] == b, f]
        p = mannwhitneyu(xa, xb).pvalue if len(xa) and len(xb) else np.nan
        rows.append({"comparison": f"{a} vs {b} ({label})", "feature": f,
                     f"{a}_mean": xa.mean(), f"{a}_sd": xa.std(),
                     f"{b}_mean": xb.mean(), f"{b}_sd": xb.std(), "mannwhitney_p": p})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true", help="repeat HC/AD/PD CV with junction-free windows")
    ap.add_argument("--graphs", nargs="*", default=[], help="SSGNet graphs for --rerun (e.g. geometry)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    JF_CACHE.mkdir(parents=True, exist_ok=True)

    c = load_cohort()
    pd_rows = c[c["group"] == "3_PD"]
    summary, part_1s, paired = [], [], []

    for r in pd_rows.itertuples(index=False):
        data, sfreq, kind = read_recording(r.abs_path)
        if r.recording_type == "continuous":
            F1 = features_1s_continuous(data, sfreq)
            part_1s.append({"subject_id": r.subject_id, "set": "PD_continuous",
                            **dict(zip(FEATS, F1.mean(axis=(0, 1))))})
            print(f"{r.subject_id}: continuous, {data.shape[1] / sfreq:.0f} s")
            continue

        X = data                                                   # [trials, ch, T]
        n, T = X.shape[0], X.shape[2]
        jump, within, thr = junction_steps(X)
        emp_ok = jump <= thr
        onsets = epoch_onsets_from_metadata(r.abs_path, n)
        meta_ok = None
        if onsets is not None and len(onsets) == n:
            meta_ok = np.isclose(np.diff(onsets), T, atol=1.0)
        ok = emp_ok & meta_ok if meta_ok is not None else emp_ok
        runs = runs_of_true(ok)
        F10_jf = features_10s_runs(X, sfreq, runs)
        np.savez_compressed(JF_CACHE / f"{r.subject_id}.npz", features=F10_jf)

        F1 = features_1s(X, sfreq)
        part_1s.append({"subject_id": r.subject_id, "set": "PD_epoched",
                        **dict(zip(FEATS, F1.mean(axis=(0, 1))))})
        F10_old = np.load(config.CACHE_ROOT / f"{r.subject_id}.npz")["features"]
        if len(F10_jf):
            paired.append({"subject_id": r.subject_id,
                           **{f"{f}_with_junctions": v for f, v in zip(FEATS, F10_old.mean(axis=(0, 1)))},
                           **{f"{f}_junction_free": v for f, v in zip(FEATS, F10_jf.mean(axis=(0, 1)))}})
        summary.append({
            "subject_id": r.subject_id, "kind": kind, "n_epochs": n, "epoch_s": T / sfreq,
            "n_junctions": n - 1,
            "metadata_contiguous": int(meta_ok.sum()) if meta_ok is not None else "n/a",
            "empirical_contiguous": int(emp_ok.sum()),
            "median_jump_ratio": float(np.median(jump) / np.median(within)),
            "median_jump_ratio_flagged": float(np.median(jump[~emp_ok]) / np.median(within)) if (~emp_ok).any() else np.nan,
            "longest_run_s": max(l for _, l in runs) * T / sfreq,
            "windows_original": len(F10_old), "windows_junction_free": len(F10_jf)})
        print(f"{r.subject_id}: {n} x {T / sfreq:.2f} s epochs | contiguous junctions "
              f"{summary[-1]['metadata_contiguous']} (metadata) / {int(emp_ok.sum())} (signal) of {n - 1} | "
              f"10-s windows {len(F10_old)} -> {len(F10_jf)} junction-free")

    s = pd.DataFrame(summary)
    s.to_csv(OUT / "junction_summary.csv", index=False)
    print("\n=== Junctions in the epoched PD recordings ===")
    print(s.to_string(index=False))

    # Feature comparison, 10-s cache (as used in the paper)
    rows = []
    for r in c[c["group"].isin(["5_HC", "1_AD", "3_PD"])].itertuples(index=False):
        F = np.load(config.CACHE_ROOT / f"{r.subject_id}.npz")["features"]
        st = {"5_HC": "HC", "1_AD": "AD"}.get(r.group, f"PD_{r.recording_type}")
        rows.append({"subject_id": r.subject_id, "set": st, **dict(zip(FEATS, F.mean(axis=(0, 1))))})
    f10 = pd.DataFrame(rows)
    f1 = pd.DataFrame(part_1s)
    tab = pd.concat([compare(f10, "PD_epoched", "PD_continuous", "10-s windows"),
                     compare(f10, "PD_epoched", "HC", "10-s windows"),
                     compare(f10, "PD_continuous", "HC", "10-s windows"),
                     compare(f1, "PD_epoched", "PD_continuous", "1-s windows, no junctions")])
    tab.to_csv(OUT / "feature_comparison.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
        print("\n=== Feature comparison (participant means over epochs and channels) ===")
        print(tab.to_string(index=False))

    if paired:
        pdf = pd.DataFrame(paired)
        pdf.to_csv(OUT / "paired_with_vs_without_junctions.csv", index=False)
        print("\n=== Epoched PD: 10-s features with vs without junctions (Wilcoxon) ===")
        for f in FEATS:
            a, b = pdf[f"{f}_with_junctions"], pdf[f"{f}_junction_free"]
            p = wilcoxon(a, b).pvalue if len(pdf) >= 6 else np.nan
            print(f"{f:16s} {a.mean():8.4f} -> {b.mean():8.4f}  (n={len(pdf)}, p={p:.3g})")

    if args.rerun:
        rerun(c, s, args.graphs)


def rerun(c: pd.DataFrame, s: pd.DataFrame, graphs):
    empty = s.loc[s["windows_junction_free"] == 0, "subject_id"].tolist()
    if empty:
        sys.exit(f"No junction-free 10-s window for {empty}; the 10-s rerun is not possible.")
    for r in c.itertuples(index=False):                       # copy every other participant unchanged
        dst = JF_CACHE / f"{r.subject_id}.npz"
        if not dst.exists():
            shutil.copy(config.CACHE_ROOT / f"{r.subject_id}.npz", dst)

    import step3_cv
    step3_cv.FEAT_DIR = JF_CACHE
    step3_cv.OUT_DIR = Path(f"outputs/step3_cv_{config.FEATURE_VERSION}_pd_junctionfree")
    step3_cv.GRAPHS = list(graphs)          # --graphs in step3_cv needs >= 1 value; set the default instead
    sys.argv = ["step3_cv.py", "--tasks", "AD_PD_HC", "--baselines", "logreg"]
    step3_cv.main()

    pred = pd.read_csv(step3_cv.OUT_DIR / "AD_PD_HC_predictions.csv")
    pcols = [k for k in pred.columns if k.startswith("prob_")]
    print("\n=== HC/AD/PD with junction-free PD windows (probabilities averaged over repeats) ===")
    for model, g in pred.groupby("model"):
        m = g.groupby("subject_id").agg({**{k: "mean" for k in pcols}, "label": "first",
                                         "recording_type": "first"})
        m["pred"] = m[pcols].values.argmax(1)
        rec = {lab: (m.loc[m.label == lab, "pred"] == lab).mean() for lab in range(len(pcols))}
        pdm = m[m.label == 2]
        print(f"{model:18s} recall HC {rec[0]:.3f} | AD {rec[1]:.3f} | PD {rec[2]:.3f} | "
              f"BA {np.mean(list(rec.values())):.3f} | PD epoched "
              f"{(pdm[pdm.recording_type == 'epoched'].pred == 2).sum()}/12, continuous "
              f"{(pdm[pdm.recording_type == 'continuous'].pred == 2).sum()}/6")
    print("Paper (with junctions): PD recall 0.444 (logreg), 0.222 (SSGNet geometry); "
          "logreg 7/12 epoched, 1/6 continuous")


if __name__ == "__main__":
    main()
