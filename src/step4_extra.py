"""
Step 4: the last experiments, on the same 10 x 5 folds as step 3.
Usage (from the repository folder, after step 3 and adftd_step3 have run):
    python -u step4_extra.py --part demographics      # ~1 min
    python -u step4_extra.py --part aggregation       # ~20-40 min on the GPU
    python step3_summarize.py                         # new models appear in the tables
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
import step3_cv as cv

AGG_METHODS = ["mean", "median", "trimmed_mean", "log_mean", "entropy_weight", "quantile_lr"]
AGG_GRAPHS = ["geometry", "identity"]
BRAINLAT_TASKS = ["AD_HC", "AD_bvFTD_HC", "AD_PD_HC"]
ADFTD_TASKS = ["ADFTD_AD_HC", "ADFTD_AD_FTD_HC"]


# ------------------------------------------------------------
# Data for one task, from either dataset
# ------------------------------------------------------------

def task_data(task, need_conn=False):
    """Returns sub (DataFrame), labels, feats_raw, conn, build_graph function."""
    if task in ADFTD_TASKS:
        import adftd_step3 as ad
        man = pd.read_csv(ad.MANIFEST)
        groups = ad.TASKS[task]
        sub = man[man["group"].isin(groups)].copy()
        sub["label"] = sub["group"].map(groups).astype(int)
        sub["site"] = "ADFTD"
        sub["recording_type"] = "continuous"
        feats, conn = {}, {}
        for s in sub["subject_id"]:
            z = np.load(ad.CACHE / f"{s}.npz")
            feats[s] = z["features"].astype(np.float32)
            conn[s] = (z["pearson_sum"].astype(np.float64), int(z["n_epochs"]),
                       z["wpli_alpha"].astype(np.float64))
        return sub.reset_index(drop=True), feats, conn, ad.build_graph
    groups = cv.TASKS[task]
    cohort = cv.load_cohort()
    sub = cohort[cohort["group"].isin(groups)].copy()
    sub["label"] = sub["group"].map(groups).astype(int)
    feats = cv.load_features(sub["subject_id"])
    conn = cv.load_connectivity(sub["subject_id"]) if need_conn else None
    return sub.reset_index(drop=True), feats, conn, cv.build_graph


def brainlat_demographics(demo_root: Path) -> pd.DataFrame:
    rows = []
    for g, f in [("5_HC", "Demographics_HC_EEG_data.csv"), ("1_AD", "Demographics_AD_EEG_data.csv"),
                 ("2_bvFTD", "Demographics_bvFTD_EEG_data.csv"),
                 ("3_PD", "Demographics_PD_EEG_data.csv")]:
        fp = demo_root / g / f
        if not fp.exists():
            continue
        if open(fp, "rb").read(15).lower().startswith(b"<!doctype html"):
            print(f"  skipped {fp}: it is a saved web page, not the CSV")
            continue
        t = pd.read_csv(fp)
        t.columns = [c.strip() for c in t.columns]
        idc = "id EEG" if "id EEG" in t.columns else "id_EEG"
        t["subject_id"] = t["path"].astype(str).str.split("/").str[-1].str.strip() + "_" + \
            t[idc].astype(str).str.strip()
        rows.append(t[["subject_id", "sex", "Age", "years_education"]])
    return pd.concat(rows).rename(columns={"Age": "age", "years_education": "education"})


def append(rows, path):
    """Append rows to an existing predictions file, matching its column order exactly."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    if path.exists():
        header = pd.read_csv(path, nrows=0).columns.tolist()
        extra = [c for c in df.columns if c not in header]
        if extra:
            raise RuntimeError(f"{path}: new columns {extra} not in the existing file")
        df = df.reindex(columns=header)
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def done_set(path):
    if not path.exists():
        return set()
    p = pd.read_csv(path)
    return set(zip(p["model"], p["repeat"], p["fold"]))


# ------------------------------------------------------------
# Part A
# ------------------------------------------------------------

def part_demographics(out_dir, demo_root):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    for task in ["AD_HC", "ADFTD_AD_HC", "ADFTD_AD_FTD_HC"]:
        sub, feats, _, _ = task_data(task)
        if task in ADFTD_TASKS:
            sub["sex_num"] = (sub["gender"].astype(str).str.upper() == "M").astype(float)
            demo = sub.set_index("subject_id")[["age", "sex_num"]].astype(float)
        else:
            d = brainlat_demographics(demo_root).set_index("subject_id")
            demo = d.reindex(sub["subject_id"])[["age", "education"]].astype(float)
        keep = demo.dropna().index
        if len(keep) < len(sub):
            print(f"  {task}: {len(sub) - len(keep)} participants without demographics are dropped "
                  f"from this analysis: {sorted(set(sub['subject_id']) - set(keep))}")
        sub = sub[sub["subject_id"].isin(keep)]
        labels = dict(zip(sub["subject_id"], sub["label"]))
        k = sub["label"].nunique()
        path = out_dir / f"{task}_predictions.csv"
        done = done_set(path)
        info = sub.set_index("subject_id")[["group", "site", "recording_type"]]
        for rep, fold, tr, va, te in cv.make_splits(sub):
            rows = []
            X_eeg = {s: feats[s].mean(0).ravel() for s in tr + te}
            # Stacked model (fairer than one penalty over 2 + 1280 features): the EEG enters as
            # ONE score, the out-of-fold probability of an EEG-only logistic regression computed
            # by an inner 5-fold CV on the training participants; the test participants get the
            # score of an EEG model fitted on all training participants. No test data are used.
            if ("demo_plus_eegscore", rep, fold) not in done:
                from sklearn.model_selection import StratifiedKFold
                def eeg_fit(ids):
                    X = np.stack([X_eeg[s] for s in ids]); sc_ = StandardScaler().fit(X)
                    return sc_, LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced").fit(
                        sc_.transform(X), [labels[s] for s in ids])
                def eeg_score(model_, ids):
                    sc_, m_ = model_
                    return m_.predict_proba(sc_.transform(np.stack([X_eeg[s] for s in ids])))[:, 1:]
                oof = np.zeros((len(tr), k - 1))
                ytr_ = np.array([labels[s] for s in tr])
                for itr, iva in StratifiedKFold(5, shuffle=True, random_state=rep * 100 + fold).split(tr, ytr_):
                    oof[iva] = eeg_score(eeg_fit([tr[i] for i in itr]), [tr[i] for i in iva])
                te_score = eeg_score(eeg_fit(tr), te)
                Z_tr = np.hstack([demo.loc[tr].values, oof]); Z_te = np.hstack([demo.loc[te].values, te_score])
                sc2 = StandardScaler().fit(Z_tr)
                m2 = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(sc2.transform(Z_tr), ytr_)
                for s_, p in zip(te, m2.predict_proba(sc2.transform(Z_te))):
                    rows.append({"model": "demo_plus_eegscore", "repeat": rep, "fold": fold, "subject_id": s_,
                                 "label": labels[s_], "n_epochs": len(feats[s_]),
                                 **{f"prob_{i}": p[i] for i in range(k)}, **info.loc[s_].to_dict()})
            for name in ["demo_only", "eeg_only", "demo_plus_eeg"]:
                if (name, rep, fold) in done:
                    continue

                def mat(ids):
                    parts = []
                    if name != "eeg_only":
                        parts.append(demo.loc[ids].values)
                    if name != "demo_only":
                        parts.append(np.stack([X_eeg[s] for s in ids]))
                    return np.hstack(parts)
                sc = StandardScaler().fit(mat(tr))
                C = 1.0 if name == "demo_only" else 0.1
                m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(
                    sc.transform(mat(tr)), [labels[s] for s in tr])
                for s, p in zip(te, m.predict_proba(sc.transform(mat(te)))):
                    rows.append({"model": name, "repeat": rep, "fold": fold, "subject_id": s,
                                 "label": labels[s], "n_epochs": len(feats[s]),
                                 **{f"prob_{i}": p[i] for i in range(k)},
                                 **info.loc[s].to_dict()})
            append(rows, path)
        print(f"[demographics] {task}: done ({len(sub)} participants)")


# ------------------------------------------------------------
# Part B
# ------------------------------------------------------------

def epoch_probs(model, ids, feats, device):
    out = {}
    with torch.no_grad():
        for s in ids:
            out[s] = torch.softmax(model(torch.from_numpy(feats[s]).to(device)), 1).cpu().numpy()
    return out


def aggregate(P, method):
    k = P.shape[1]
    if method == "mean":
        v = P.mean(0)
    elif method == "median":
        v = np.median(P, 0)
    elif method == "trimmed_mean":
        from scipy.stats import trim_mean
        v = trim_mean(P, 0.2, axis=0)
    elif method == "log_mean":
        v = np.exp(np.log(np.clip(P, 1e-6, 1)).mean(0))
    elif method == "entropy_weight":
        H = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(k)
        w = np.clip(1 - H, 1e-6, None)
        v = (P * w[:, None]).sum(0) / w.sum()
    else:
        raise ValueError(method)
    return v / v.sum()


def quantile_features(P):
    return np.concatenate([np.percentile(P[:, c], [10, 25, 50, 75, 90]) for c in range(P.shape[1])])


def part_aggregation(out_dir, tasks, device, max_epochs):
    from sklearn.linear_model import LogisticRegression
    for task in tasks:
        sub, feats_raw, conn, build_graph = task_data(task, need_conn=False)
        labels = dict(zip(sub["subject_id"], sub["label"]))
        k = sub["label"].nunique()
        info = sub.set_index("subject_id")[["group", "site", "recording_type"]]
        path = out_dir / f"{task}_predictions.csv"
        done = done_set(path)
        for rep, fold, tr, va, te in cv.make_splits(sub):
            t0 = time.time()
            names = [f"ssgnet_{g}_agg-{m}" for g in AGG_GRAPHS for m in AGG_METHODS]
            if all((n, rep, fold) in done for n in names):
                continue
            allx = np.concatenate([feats_raw[s] for s in tr]).astype(np.float64)
            mu, sd = allx.mean(axis=(0, 1)), allx.std(axis=(0, 1))
            sd[sd < 1e-8] = 1.0
            feats = {s: ((v - mu) / sd).astype(np.float32) for s, v in feats_raw.items()}
            Xtr, ytr, _ = cv.stack(tr, feats, labels)
            wtr = cv.sampling_weights(tr, feats, labels, k)
            Xva, yva, _ = cv.stack(va, feats, labels)
            rows = []
            for g in AGG_GRAPHS:
                adj, _ = build_graph(g, tr, conn)
                model, vl, bep = cv.train_one(adj, k, Xtr, ytr, wtr, Xva, yva,
                                              1000 * rep + fold, max_epochs, device)
                Pte = epoch_probs(model, te, feats, device)
                Pva = epoch_probs(model, va, feats, device)
                qlr = None
                yv = np.array([labels[s] for s in va])
                if len(set(yv)) == k:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        qlr = LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced").fit(
                            np.stack([quantile_features(Pva[s]) for s in va]), yv)
                for s in te:
                    for m in AGG_METHODS:
                        if m == "quantile_lr":
                            if qlr is None:
                                continue
                            v = qlr.predict_proba(quantile_features(Pte[s])[None])[0]
                        else:
                            v = aggregate(Pte[s], m)
                        rows.append({"model": f"ssgnet_{g}_agg-{m}", "repeat": rep, "fold": fold,
                                     "subject_id": s, "label": labels[s], "n_epochs": len(Pte[s]),
                                     "best_epoch": bep, "val_loss": vl,
                                     **{f"prob_{i}": v[i] for i in range(k)},
                                     **info.loc[s].to_dict()})
            append(rows, path)
            print(f"[aggregation] {task} repeat {rep} fold {fold}: {len(rows)} predictions "
                  f"| {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["demographics", "aggregation"], required=True)
    ap.add_argument("--tasks", nargs="+", default=BRAINLAT_TASKS + ADFTD_TASKS)
    ap.add_argument("--demo-root", type=Path, default=config.DATA_ROOT)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out_dir = cv.OUT_DIR / ("smoke" if args.smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.part == "demographics":
        part_demographics(out_dir, args.demo_root)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.smoke:
            cv.N_REPEATS = 1
        part_aggregation(out_dir, args.tasks[:1] if args.smoke else args.tasks, device,
                         3 if args.smoke else config.EPOCHS)
    print("\nDone. Next: python step3_summarize.py")


if __name__ == "__main__":
    main()
