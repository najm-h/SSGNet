"""
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

try:
    from pymatreader import read_mat  # installed together with MNE
except ImportError:  # pragma: no cover
    read_mat = None

GROUP_DIRS = ["1_AD", "2_bvFTD", "3_PD", "5_HC"]

HISTORY_KEYS = {
    "filter": r"pop_eegfiltnew|pop_eegfilt|pop_basicfilter|eegfilt|firfilt|pop_firws",
    "reref": r"pop_reref",
    "interp": r"pop_interp|eeg_interp",
    "ica": r"pop_runica|runica|pop_subcomp|ICLabel|pop_iclabel",
    "asr_clean": r"clean_rawdata|clean_artifacts|pop_clean_rawdata",
    "resample": r"pop_resample",
    "epoch": r"pop_epoch|eeg_regepochs|pop_select",
}


def read_header(path: Path) -> dict:
    """Read EEGLAB header fields without loading the signal."""
    out = {}
    if read_mat is None:
        return out
    try:
        m = read_mat(str(path))
        eeg = m.get("EEG", m)
        hist = eeg.get("history", "")
        if isinstance(hist, (list, np.ndarray)):
            hist = "\n".join(map(str, np.ravel(hist)))
        hist = str(hist)
        out["history_chars"] = len(hist)
        for k, pat in HISTORY_KEYS.items():
            out[f"hist_{k}"] = bool(re.search(pat, hist, flags=re.I))
        # Filter cut-offs, if written in the history string
        cut = re.findall(r"pop_eegfiltnew\([^)]*\)", hist)
        out["hist_filter_calls"] = " | ".join(cut)[:300]
        out["ref_field"] = str(eeg.get("ref", ""))[:40]
        out["hdr_srate"] = float(eeg.get("srate", np.nan))
        out["hdr_trials"] = int(np.ravel(eeg.get("trials", [1]))[0])
        out["hdr_pnts"] = int(np.ravel(eeg.get("pnts", [0]))[0])
        out["hdr_nbchan"] = int(np.ravel(eeg.get("nbchan", [0]))[0])
    except Exception as exc:  # header unreadable
        out["header_error"] = str(exc)[:200]
    return out


def load_any(path: Path):
    """Return (data [ch, samples] in volts, sfreq, info dict). Handles epoched files."""
    info = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose=False)
            info["kind"] = "continuous"
            return raw.get_data(), raw.info["sfreq"], info
        except Exception as exc:
            if "number of trials" not in str(exc).lower():
                raise
        ep = mne.io.read_epochs_eeglab(str(path), verbose=False)
    x = ep.get_data()  # [n_trials, ch, n_times]
    sf = ep.info["sfreq"]
    info["kind"] = "epoched"
    info["n_trials"] = x.shape[0]
    info["trial_sec"] = x.shape[2] / sf
    info["tmin"] = float(ep.tmin)
    # Contiguity test: jump across trial boundaries vs. ordinary sample-to-sample change.
    within = np.median(np.abs(np.diff(x, axis=2)))
    across = np.median(np.abs(x[1:, :, 0] - x[:-1, :, -1]))
    info["boundary_jump_ratio"] = float(across / max(within, 1e-30))
    return np.concatenate(list(x), axis=1), sf, info


def signal_checks(data: np.ndarray, sf: float) -> dict:
    out = {"n_channels": data.shape[0], "duration_sec": data.shape[1] / sf, "sfreq": sf}
    # Rank of a 60-s chunk: 128 = full; 127 = average reference;
    # lower = interpolation and/or removed ICA components.
    seg = data[:, : int(min(data.shape[1], 60 * sf))].astype(np.float64)
    seg = seg - seg.mean(axis=1, keepdims=True)
    s = np.linalg.svd(seg, compute_uv=False)
    out["rank"] = int((s > s[0] * 1e-7).sum())
    # Average-reference test: channel mean ~ 0 at every sample if average-referenced.
    out["avgref_ratio"] = float(np.std(seg.mean(axis=0)) / np.mean(np.std(seg, axis=1)))
    # Low-pass test: power above 40 Hz relative to 25-30 Hz (channel-averaged Welch PSD).
    f, p = welch(seg, fs=sf, nperseg=int(2 * sf), axis=1)
    p = p.mean(axis=0)
    band = lambda lo, hi: p[(f >= lo) & (f < hi)].mean()
    out["pow_35_40_over_25_30"] = float(band(35, 40) / band(25, 30))
    out["pow_42_50_over_25_30"] = float(band(42, 50) / band(25, 30))
    out["pow_0p1_0p5_over_1_2"] = float(band(0.1, 0.5) / band(1, 2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("step1_audit_recordings.csv"))
    args = ap.parse_args()

    rows = []
    sets = [p for g in GROUP_DIRS for p in sorted((args.data_root / g).rglob("*.set"))]
    print(f"Found {len(sets)} .set files")
    for i, p in enumerate(sets, 1):
        rel = p.relative_to(args.data_root)
        row = {"group": rel.parts[0], "site": rel.parts[1] if len(rel.parts) > 2 else "UNK",
               "subject": next((q for q in p.parts if q.startswith("sub-")), p.stem),
               "path": str(rel), "fdt_exists": p.with_suffix(".fdt").exists()}
        row.update(read_header(p))
        try:
            data, sf, info = load_any(p)
            row.update(info)
            row.update(signal_checks(data, sf))
            row["status"] = "ok"
        except Exception as exc:
            row["status"] = f"error: {str(exc)[:150]}"
        rows.append(row)
        print(f"[{i:03d}/{len(sets)}] {row['group']}/{row['site']}/{row['subject']}: "
              f"{row['status']} {row.get('kind', '')}")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")

    # Short summary to paste back into the chat
    print("\n=== Status by group x site ===")
    print(df.groupby(["group", "site", "status"]).size())
    ep = df[df.get("kind") == "epoched"] if "kind" in df else df.iloc[0:0]
    if len(ep):
        print("\n=== Epoched files (the excluded PD recordings) ===")
        print(ep[["group", "site", "subject", "n_trials", "trial_sec", "duration_sec",
                  "boundary_jump_ratio"]].to_string(index=False))
    cols = [c for c in ["rank", "avgref_ratio", "pow_35_40_over_25_30", "pow_42_50_over_25_30",
                        "pow_0p1_0p5_over_1_2"] if c in df]
    print("\n=== Signal checks (median by group x site) ===")
    print(df.groupby(["group", "site"])[cols].median().round(4))
    hcols = [c for c in df if c.startswith("hist_") and df[c].dtype == bool]
    if hcols:
        print("\n=== EEGLAB history: fraction of files mentioning each step ===")
        print(df.groupby(["group", "site"])[hcols].mean().round(2))

    # Metadata / demographics files shipped with the dataset
    meta = [str(q.relative_to(args.data_root)) for q in args.data_root.rglob("*")
            if q.suffix.lower() in {".tsv", ".csv", ".xlsx", ".xls", ".json"}
            and "derivatives" not in q.parts][:200]
    mpath = args.out.with_name("step1_audit_metadata_files.txt")
    mpath.write_text("\n".join(meta))
    print(f"\n{len(meta)} metadata-like files listed in {mpath}")


if __name__ == "__main__":
    main()
