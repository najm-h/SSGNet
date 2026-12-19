"""
Step 2: rebuild BrainLat features with the v4 loader and feature code, and check them.
Run from this folder on the workstation:
    python -u step2_build_features.py 2>&1 | tee step2_log.txt
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_ROOT, CACHE_ROOT, WINDOW_SEC, COMMON_BANDPASS, SPECTRAL_TAPER
from data_utils import SubjectMeta, extract_subject_features

GROUP_DIRS = {"5_HC": 0, "1_AD": 1, "2_bvFTD": 3, "3_PD": 2}
FEATURE_NAMES = ["rel_delta", "rel_theta", "rel_alpha", "rel_beta", "rel_gamma",
                 "entropy", "centroid", "log_theta_alpha", "log_slow_fast", "log_alpha_beta"]


def discover() -> pd.DataFrame:
    rows = []
    for group, label in GROUP_DIRS.items():
        for p in sorted((DATA_ROOT / group).rglob("*.set")):
            rel = p.relative_to(DATA_ROOT / group)
            site = rel.parts[0] if len(rel.parts) > 1 else "UNK"
            base = next((q for q in p.parts if q.startswith("sub-")), p.stem)
            rows.append({"subject_id": f"{site}_{base}", "base_subject_id": base,
                         "group": group, "label": label, "site": site,
                         "recording_type": "epoched" if "_reject" in p.name else "continuous",
                         "path": str(p)})
    return pd.DataFrame(rows)


def main():
    print(f"Window {WINDOW_SEC} s | band-pass {COMMON_BANDPASS} | taper {SPECTRAL_TAPER}")
    print(f"Cache: {CACHE_ROOT.resolve()}")
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    recs = discover()
    print(f"Found {len(recs)} recordings")
    out = []
    for i, r in enumerate(recs.itertuples(index=False), 1):
        meta = SubjectMeta(subject_id=r.subject_id, group=r.group, label=int(r.label),
                           site=r.site, path=Path(r.path))
        fp = CACHE_ROOT / f"{r.subject_id}.npz"
        row = r._asdict()
        try:
            if fp.exists():
                F = np.load(fp)["features"]
                src = "cache"
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    F = extract_subject_features(meta)
                np.savez_compressed(fp, features=F)
                src = "computed"
            s = F[:, :, :5].sum(axis=2)
            row.update(status="ok", n_epochs=len(F),
                       band_sum_min=float(s.min()), band_sum_max=float(s.max()))
            row.update({k: float(v) for k, v in zip(FEATURE_NAMES, F.mean(axis=(0, 1)))})
            print(f"[{i:03d}/{len(recs)}] {r.subject_id} ({r.group}, {r.recording_type}): "
                  f"{len(F)} epochs ({src})")
        except Exception as exc:
            row.update(status=f"error: {str(exc)[:150]}")
            print(f"[{i:03d}/{len(recs)}] {r.subject_id}: ERROR {exc}")
        out.append(row)

    df = pd.DataFrame(out)
    df.to_csv("step2_feature_summary.csv", index=False)
    ok = df[df["status"] == "ok"]

    print("\n=== Usable recordings: group x site x recording type ===")
    print(ok.groupby(["group", "site", "recording_type"]).size())
    print(f"\nBand-power sums: min {ok['band_sum_min'].min():.6f}, "
          f"max {ok['band_sum_max'].max():.6f}  (should both be 1.000000)")
    print("\n=== Mean features by group x site x recording type ===")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(ok.groupby(["group", "site", "recording_type"])[FEATURE_NAMES].mean().round(3))
    print("\nFailed:")
    print(df.loc[df["status"] != "ok", ["subject_id", "status"]].to_string(index=False))
    print("\nWrote step2_feature_summary.csv")


if __name__ == "__main__":
    main()
