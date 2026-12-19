"""
Step 4b: additional checks of demographic confounding and of epoch averaging.
Same 10 x 5 participant-level folds as step 3 unless stated otherwise.

  --part confound            BrainLat AD/HC:
                             (a) logistic regression after age and years of education are
                                 regressed out of the participant-mean features within each
                                 training fold (fitted on the training participants only and
                                 applied unchanged to the test participants);
                             (b) logistic regression on an age- and education-matched subsample.
                             About 1 minute on the CPU.
  --part confound --ssgnet   also SSGNet (geometry graph) on residualised epoch features (GPU).
  --part averaged            SSGNet trained on participant-averaged features,
                             all five tasks, one graph per participant. Minutes on the GPU.

Run from the repository folder (ssgnet environment, BRAINLAT_ROOT set):
    python -u src/step4b_confounds.py --part confound 2>&1 | tee step4b_log.txt
    python -u src/step4b_confounds.py --part averaged 2>&1 | tee -a step4b_log.txt
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import t as t_dist, ttest_ind
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import step3_cv as cv  # noqa: E402
import step4_extra as ex  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = Path("outputs/step4b_confounds")
TEST_TRAIN_RATIO = 0.25            # n_test / n_train in five-fold CV (Section 5.4)
ALL_TASKS = ["AD_HC", "AD_bvFTD_HC", "AD_PD_HC", "ADFTD_AD_HC", "ADFTD_AD_FTD_HC"]


# ------------------------------------------------------------------ summaries

def corrected_t(d: np.ndarray, ratio: float = TEST_TRAIN_RATIO):
    """Nadeau-Bengio corrected resampled t-test on per-fold differences d."""
    d = np.asarray(d, float)
    J = len(d)
    se = np.sqrt((1.0 / J + ratio) * d.var(ddof=1))
    tval = d.mean() / se if se > 0 else 0.0
    p = 2 * t_dist.sf(abs(tval), J - 1)
    half = t_dist.ppf(0.975, J - 1) * se
    return d.mean(), d.mean() - half, d.mean() + half, p


def summarise(pred: pd.DataFrame, model: str) -> dict:
    g = pred[pred["model"] == model]
    pcols = sorted(c for c in g.columns if c.startswith("prob_") and g[c].notna().any())
    k = len(pcols)
    ba, auc = [], []
    for _, r in g.groupby("repeat"):
        P = r[pcols].values
        ba.append(balanced_accuracy_score(r["label"], P.argmax(1)))
        auc.append(roc_auc_score(r["label"], P[:, 1]) if k == 2 else
                   roc_auc_score(r["label"], P, multi_class="ovr", average="macro"))
    fold_ba = g.groupby(["repeat", "fold"]).apply(
        lambda r: balanced_accuracy_score(r["label"], r[pcols].values.argmax(1)), include_groups=False)
    m = g.groupby("subject_id").agg({**{c: "mean" for c in pcols}, "label": "first"})
    m["pred"] = m[pcols].values.argmax(1)
    recall = [(m.loc[m.label == c, "pred"] == c).mean() for c in range(k)]
    return {"model": model, "n": g["subject_id"].nunique(),
            "BA_mean": np.mean(ba), "BA_sd": np.std(ba, ddof=1),
            "AUC_mean": np.mean(auc), "AUC_sd": np.std(auc, ddof=1),
            "recall_repeat_avg": " / ".join(f"{x:.2f}" for x in recall),
            "_fold_ba": fold_ba.sort_index().values}


def print_summary(rows, title):
    print(f"\n=== {title} ===")
    for r in rows:
        print(f"{r['model']:28s} n={r['n']:3d} | BA {100 * r['BA_mean']:5.1f} ± {100 * r['BA_sd']:.1f} | "
              f"AUC {100 * r['AUC_mean']:5.1f} ± {100 * r['AUC_sd']:.1f} | recall {r['recall_repeat_avg']}")


def print_test(label, d):
    m, lo, hi, p = corrected_t(d)
    print(f"  {label:45s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  p_t = {p:.3g}")


# ------------------------------------------------------------------ age and education

def fit_confound(D_tr: np.ndarray, X_tr: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of X on [1, D], training participants only."""
    Z = np.hstack([np.ones((len(D_tr), 1)), D_tr])
    return np.linalg.lstsq(Z, X_tr, rcond=None)[0]


def remove_confound(X: np.ndarray, D: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return X - np.hstack([np.ones((len(D), 1)), D]) @ beta


def lr_probs(A_tr, y_tr, A_te, C):
    sc = StandardScaler().fit(A_tr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(sc.transform(A_tr), y_tr)
    return m.predict_proba(sc.transform(A_te))


def part_confound(run_ssgnet: bool, device, caliper: float = 0.5):
    sub, feats, _, _ = ex.task_data("AD_HC")
    demo = ex.brainlat_demographics(config.DATA_ROOT).set_index("subject_id")
    demo = demo.reindex(sub["subject_id"])[["age", "education"]].astype(float)
    keep = demo.dropna().index
    if len(keep) < len(sub):
        print(f"Dropped {len(sub) - len(keep)} participants without age/education")
    sub = sub[sub["subject_id"].isin(keep)].reset_index(drop=True)
    ids = sub["subject_id"].tolist()
    labels = dict(zip(ids, sub["label"]))
    M = {s: feats[s].mean(0).ravel().astype(np.float64) for s in ids}
    D = demo.loc[ids]
    print("BrainLat AD/HC, participants with age and education:",
          sub.groupby("group").size().to_dict())
    print(D.groupby(sub.set_index("subject_id")["group"]).agg(["mean", "std"]).round(1))

    rows = []
    for rep, fold, tr, va, te in cv.make_splits(sub):
        Xtr, Xte = np.stack([M[s] for s in tr]), np.stack([M[s] for s in te])
        Dtr, Dte = D.loc[tr].values, D.loc[te].values
        ytr = np.array([labels[s] for s in tr])
        beta = fit_confound(Dtr, Xtr)
        out = {
            "demo_only": lr_probs(Dtr, ytr, Dte, 1.0),
            "eeg_only": lr_probs(Xtr, ytr, Xte, 0.1),
            "eeg_resid_age_edu": lr_probs(remove_confound(Xtr, Dtr, beta), ytr,
                                          remove_confound(Xte, Dte, beta), 0.1),
        }
        if run_ssgnet:
            out["ssgnet_geometry_resid_age_edu"] = ssgnet_resid(tr, va, te, feats, labels, D, beta, rep, fold, device)
        for name, P in out.items():
            for s, p in zip(te, P):
                rows.append({"model": name, "repeat": rep, "fold": fold, "subject_id": s,
                             "label": labels[s], "prob_0": p[0], "prob_1": p[1]})
    pred = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(OUT / "AD_HC_confound_predictions.csv", index=False)

    models = list(pred["model"].unique())
    S = {m: summarise(pred, m) for m in models}
    print_summary(S.values(), "BrainLat AD/HC: confound regression within each training fold (10 x 5 CV)")
    print("Per-fold BA differences, corrected resampled t-test:")
    print_test("EEG residualised vs chance (0.5)", S["eeg_resid_age_edu"]["_fold_ba"] - 0.5)
    print_test("EEG residualised vs EEG only", S["eeg_resid_age_edu"]["_fold_ba"] - S["eeg_only"]["_fold_ba"])
    print_test("EEG residualised vs demographics only", S["eeg_resid_age_edu"]["_fold_ba"] - S["demo_only"]["_fold_ba"])
    if run_ssgnet:
        print_test("SSGNet residualised vs chance (0.5)", S["ssgnet_geometry_resid_age_edu"]["_fold_ba"] - 0.5)

    part_matched(sub, M, D, labels, caliper)
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in S.values()]).to_csv(
        OUT / "AD_HC_confound_summary.csv", index=False)


def ssgnet_resid(tr, va, te, feats, labels, D, beta, rep, fold, device):
    """SSGNet (geometry) on epoch features shifted by the training-fold confound fit."""
    B = beta[1:]                                                    # [2, 1280]
    d0 = D.loc[tr].values.mean(0)
    shifted = {s: feats[s] - ((D.loc[s].values - d0) @ B).reshape(config.N_CHANNELS, config.N_NODE_FEATURES)
               for s in tr + va + te}
    allx = np.concatenate([shifted[s] for s in tr]).astype(np.float64)
    mu, sd = allx.mean(axis=(0, 1)), allx.std(axis=(0, 1))
    sd[sd < 1e-8] = 1.0
    f = {s: ((v - mu) / sd).astype(np.float32) for s, v in shifted.items()}
    Xtr, ytr, _ = cv.stack(tr, f, labels)
    Xva, yva, _ = cv.stack(va, f, labels)
    adj, _ = cv.build_graph("geometry", tr, None)
    model, _, _ = cv.train_one(adj, 2, Xtr, ytr, cv.sampling_weights(tr, f, labels, 2), Xva, yva,
                               1000 * rep + fold, config.EPOCHS, device)
    return np.stack([pavg for _, pavg, _, _ in cv.predict_subjects(model, te, f, 2, device)])


def part_matched(sub, M, D, labels, caliper=0.5):
    """1:1 nearest-neighbour matching on standardised age and education (caliper in SD units)."""
    z = (D - D.mean()) / D.std()
    ad = [s for s in sub["subject_id"] if labels[s] == 1]
    hc = [s for s in sub["subject_id"] if labels[s] == 0]
    cand = []
    for a in ad:
        for h in hc:
            diff = np.abs(z.loc[a].values - z.loc[h].values)
            if diff.max() <= caliper:
                cand.append((float(np.sqrt((diff ** 2).sum())), a, h))
    used, pairs = set(), []
    for dist, a, h in sorted(cand):
        if a not in used and h not in used:
            used |= {a, h}
            pairs.append((a, h))
    ids = [s for p in pairs for s in p]
    print(f"\n=== Matched subsample (caliper {caliper} SD on age and education): {len(pairs)} AD-HC pairs ===")
    if not pairs:
        print("No pairs within the caliper; matched analysis not possible.")
        return
    Dm = D.loc[ids].copy()
    Dm["label"] = [labels[s] for s in ids]
    for v in ["age", "education"]:
        a, h = Dm.loc[Dm.label == 1, v], Dm.loc[Dm.label == 0, v]
        print(f"  {v:9s} AD {a.mean():5.1f} ± {a.std():.1f} | HC {h.mean():5.1f} ± {h.std():.1f} | "
              f"Welch p = {ttest_ind(a, h, equal_var=False).pvalue:.3f}")
    if len(pairs) < 10:
        print("Fewer than 10 pairs: too few participants for repeated five-fold CV; report the balance only.")
        return
    y = np.array([labels[s] for s in ids])
    X = np.stack([M[s] for s in ids])
    Dv = D.loc[ids].values
    rows = []
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=cv.CV_SEED)
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        rep, fold = divmod(k, 5)
        for name, (A, C) in {"matched_eeg_only": (X, 0.1), "matched_demo_only": (Dv, 1.0)}.items():
            P = lr_probs(A[tr], y[tr], A[te], C)
            for i, p in zip(te, P):
                rows.append({"model": name, "repeat": rep, "fold": fold, "subject_id": ids[i],
                             "label": y[i], "prob_0": p[0], "prob_1": p[1]})
    pred = pd.DataFrame(rows)
    pred.to_csv(OUT / "AD_HC_matched_predictions.csv", index=False)
    S = {m: summarise(pred, m) for m in pred["model"].unique()}
    print_summary(S.values(), f"Matched subsample ({len(ids)} participants, 10 x 5 CV stratified by class)")
    print_test("matched EEG vs chance (0.5)", S["matched_eeg_only"]["_fold_ba"] - 0.5)
    print_test("matched demographics vs chance (0.5)", S["matched_demo_only"]["_fold_ba"] - 0.5)
    pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in S.values()]).to_csv(
        OUT / "AD_HC_matched_summary.csv", index=False)


# ------------------------------------------------------------------ participant averaging

def part_averaged(tasks, graphs, device):
    ref = pd.read_csv(REPO / "results" / "statistics" / "table4_main_results.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        need_conn = task.startswith("ADFTD") or any(g in ("pearson", "wpli_alpha") for g in graphs)
        sub, feats_raw, conn, build_graph = ex.task_data(task, need_conn=need_conn)
        labels = dict(zip(sub["subject_id"], sub["label"]))
        k = sub["label"].nunique()
        rows = []
        for rep, fold, tr, va, te in cv.make_splits(sub):
            allx = np.concatenate([feats_raw[s] for s in tr]).astype(np.float64)
            mu, sd = allx.mean(axis=(0, 1)), allx.std(axis=(0, 1))
            sd[sd < 1e-8] = 1.0
            avg = {s: ((feats_raw[s] - mu) / sd).mean(0, keepdims=True).astype(np.float32)
                   for s in tr + va + te}                      # one [1, C, 10] graph per participant
            Xtr, ytr, _ = cv.stack(tr, avg, labels)
            Xva, yva, _ = cv.stack(va, avg, labels)
            n_c = {c: int((ytr == c).sum()) for c in range(k)}
            w = np.array([1.0 / (k * n_c[c]) for c in ytr])
            for g in graphs:
                adj, _ = build_graph(g, tr, conn)
                model, vl, bep = cv.train_one(adj, k, Xtr, ytr, w, Xva, yva, 1000 * rep + fold,
                                              config.EPOCHS, device)
                for s, pavg, _, _ in cv.predict_subjects(model, te, avg, k, device):
                    rows.append({"model": f"ssgnet_{g}_participant_avg", "repeat": rep, "fold": fold,
                                 "subject_id": s, "label": labels[s], "best_epoch": bep,
                                 **{f"prob_{i}": pavg[i] for i in range(k)}})
        pred = pd.DataFrame(rows)
        pred.to_csv(OUT / f"{task}_participant_avg_predictions.csv", index=False)
        S = [summarise(pred, m) for m in pred["model"].unique()]
        print_summary(S, f"{task}: SSGNet trained on participant-averaged features")
        r = ref[ref["task"] == task].set_index("model")
        for mname in [f"ssgnet_{g}" for g in graphs] + ["logreg"]:
            if mname in r.index:
                print(f"  Table 4 {mname:24s} BA {r.loc[mname, 'BA_mean']:.1f} ± {r.loc[mname, 'BA_sd']:.1f} | "
                      f"AUC {r.loc[mname, 'AUC_mean']:.1f}")
        print(f"  median best pass: {pred.groupby(['repeat', 'fold'])['best_epoch'].first().median():.0f}")
        pd.DataFrame([{k_: v for k_, v in x.items() if not k_.startswith('_')} for x in S]).to_csv(
            OUT / f"{task}_participant_avg_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["confound", "averaged"], required=True)
    ap.add_argument("--ssgnet", action="store_true", help="confound part: also SSGNet on residualised features")
    ap.add_argument("--caliper", type=float, default=0.5, help="confound part: matching caliper (SD units)")
    ap.add_argument("--tasks", nargs="+", default=ALL_TASKS, help="averaged part: tasks")
    ap.add_argument("--graphs", nargs="+", default=["geometry", "identity"], help="averaged part: graphs")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.part == "confound":
        part_confound(args.ssgnet, device, args.caliper)
    else:
        part_averaged(args.tasks, args.graphs, device)


if __name__ == "__main__":
    main()
