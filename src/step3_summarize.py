"""
Step 3 summary: metrics from the saved per-participant cross-validation predictions.

    python step3_summarize.py            # reads outputs/step3_cv_v4/
    python step3_summarize.py --vote     # majority-vote proportions instead of mean scores
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, recall_score, roc_auc_score)

import config

OUT_DIR = Path(f"outputs/step3_cv_{config.FEATURE_VERSION}")
CLASS_NAMES = {
    "AD_HC": ["HC", "AD"],
    "AD_bvFTD_HC": ["HC", "AD", "bvFTD"],
    "AD_PD_HC": ["HC", "AD", "PD"],
    "ADFTD_AD_HC": ["HC", "AD"],
    "ADFTD_AD_FTD_HC": ["HC", "AD", "FTD"],
}


def metrics(y, P):
    k = P.shape[1]
    pred = P.argmax(1)
    try:
        auc = roc_auc_score(y, P[:, 1]) if k == 2 else \
            roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(k)))
    except ValueError:
        auc = np.nan
    rec = recall_score(y, pred, labels=list(range(k)), average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "mcc": matthews_corrcoef(y, pred), "roc_auc": auc,
            **{f"recall_{i}": r for i, r in enumerate(rec)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vote", action="store_true")
    ap.add_argument("--dir", default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.dir)
    col = "vote" if args.vote else "prob"
    summary_rows, cm_rows = [], []

    for task, names in CLASS_NAMES.items():
        fp = out_dir / f"{task}_predictions.csv"
        if not fp.exists():
            continue
        df = pd.read_csv(fp)
        k = len(names)
        majority = df.drop_duplicates("subject_id")["label"].value_counts(normalize=True).max()
        print(f"\n================ {task} ({df['subject_id'].nunique()} participants; "
              f"majority-class accuracy {majority:.3f}) ================")
        per_model = []
        for model, dm in df.groupby("model"):
            cols = [f"{col}_{i}" for i in range(k)]
            if not set(cols) <= set(dm.columns) or dm[cols].isna().all().all():
                continue
            reps = []
            for rep, dr in dm.groupby("repeat"):
                m = metrics(dr["label"].values, dr[cols].values)
                m["repeat"] = rep
                reps.append(m)
            reps = pd.DataFrame(reps)
            row = {"task": task, "model": model, "aggregation": col,
                   "n_repeats": len(reps), "n_predictions": len(dm)}
            for c in reps.columns.drop("repeat"):
                row[f"{c}_mean"] = reps[c].mean()
                row[f"{c}_sd"] = reps[c].std(ddof=1)
            per_model.append(row)
            cm = confusion_matrix(dm["label"], dm[cols].values.argmax(1), labels=list(range(k)))
            for i in range(k):
                cm_rows.append({"task": task, "model": model, "true": names[i],
                                **{f"pred_{names[j]}": int(cm[i, j]) for j in range(k)}})
            if task == "AD_PD_HC" and "recording_type" in dm.columns:
                pdm = dm[dm["label"] == 2]
                by_type = pdm.groupby("recording_type").apply(
                    lambda x: (x[cols].values.argmax(1) == 2).mean())
                row.update({f"PD_recall_{t}": v for t, v in by_type.items()})
        res = pd.DataFrame(per_model)
        summary_rows.append(res)
        show = ["model", "accuracy_mean", "accuracy_sd", "balanced_accuracy_mean",
                "balanced_accuracy_sd", "macro_f1_mean", "roc_auc_mean", "roc_auc_sd"] + \
               [f"recall_{i}_mean" for i in range(k)]
        show = [c for c in show if c in res.columns]
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            print(res[show].round(3).rename(
                columns={f"recall_{i}_mean": f"recall_{names[i]}" for i in range(k)}).to_string(index=False))
        ov = out_dir / f"{task}_graph_overlap.csv"
        if ov.exists():
            o = pd.read_csv(ov)
            print("\nGraph edge overlap (mean over folds):")
            print(o.groupby(["graph_a", "graph_b"])[["edges_a", "edges_b", "shared", "jaccard"]]
                  .mean().round(3).to_string())

    if summary_rows:
        pd.concat(summary_rows).to_csv(out_dir / f"summary_{col}.csv", index=False)
        pd.DataFrame(cm_rows).to_csv(out_dir / f"confusion_{col}.csv", index=False)
        print(f"\nWrote {out_dir / f'summary_{col}.csv'} and {out_dir / f'confusion_{col}.csv'}")


if __name__ == "__main__":
    main()
