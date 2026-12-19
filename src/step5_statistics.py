"""Step 5: tables, statistical tests and figure data of the paper, from the saved predictions.

Reads the participant-level predictions written by step3_cv.py, adftd_step3.py and
step4_extra.py (one row per model, repeat, fold and test participant) and writes:

    python step5_statistics.py --pred-dir results/predictions --out-dir results/statistics
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

CLASSES = {
    "AD_HC": ["HC", "AD"],
    "AD_bvFTD_HC": ["HC", "AD", "bvFTD"],
    "AD_PD_HC": ["HC", "AD", "PD"],
    "ADFTD_AD_HC": ["HC", "AD"],
    "ADFTD_AD_FTD_HC": ["HC", "AD", "FTD"],
}
MAIN_MODELS = ["ssgnet_identity", "ssgnet_geometry", "ssgnet_pearson", "ssgnet_wpli_alpha",
               "logreg", "random_forest", "svm_rbf", "mlp", "demo_only"]
GRAPHS = ["ssgnet_geometry", "ssgnet_pearson", "ssgnet_wpli_alpha"]
AGG_RULES = ["median", "trimmed_mean", "log_mean", "entropy_weight", "quantile_lr"]
N_BOOT = 2000


def prob_cols(task):
    return [f"prob_{i}" for i in range(len(CLASSES[task]))]


def auc(y, p, k):
    try:
        if k == 2:
            return roc_auc_score(y, p[:, 1])
        return roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(k)))
    except ValueError:
        return np.nan


def per_fold_ba(d, task):
    """Balanced accuracy of every (repeat, fold), one column per model."""
    pc = prob_cols(task)
    d = d.assign(pred=d[pc].values.argmax(1))
    return (d.groupby(["model", "repeat", "fold"])
             .apply(lambda x: balanced_accuracy_score(x.label, x.pred))
             .unstack("model"))


def averaged_correct(d, task):
    """Correctness of each participant after averaging probabilities over the repeats."""
    pc = prob_cols(task)
    e = d.groupby(["model", "subject_id"]).agg(label=("label", "first"), **{c: (c, "mean") for c in pc}).reset_index()
    e["ok"] = (e[pc].values.argmax(1) == e.label).astype(int)
    return e.pivot(index="subject_id", columns="model", values="ok")


def compare(d, task, model, ref):
    """Nadeau-Bengio corrected resampled t-test on the 50 fold BAs, and exact McNemar test."""
    d = d[d.model.isin([model, ref])]
    fb = per_fold_ba(d, task).dropna()
    diff = fb[model] - fb[ref]
    J = len(diff)
    se = np.sqrt((1 / J + 0.25) * diff.var(ddof=1))       # variance factor 1/J + n_test/n_train
    t = diff.mean() / se if se > 0 else 0.0
    tq = stats.t.ppf(0.975, J - 1)
    E = averaged_correct(d, task).dropna()
    n01 = int(((E[model] == 1) & (E[ref] == 0)).sum())
    n10 = int(((E[model] == 0) & (E[ref] == 1)).sum())
    return dict(task=task, model=model, reference=ref, n_folds=J, BA_diff=diff.mean(),
                ci_low=diff.mean() - tq * se, ci_high=diff.mean() + tq * se,
                p_corrected_t=2 * stats.t.sf(abs(t), J - 1),
                n_model_only=n01, n_reference_only=n10,
                p_mcnemar=binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)


def main_table(P):
    rows = []
    for task, d in P.items():
        k, pc = len(CLASSES[task]), prob_cols(task)
        for m in MAIN_MODELS:
            x = d[d.model == m]
            if x.empty:
                continue
            reps = []
            for _, g in x.groupby("repeat"):
                pred = g[pc].values.argmax(1)
                reps.append([balanced_accuracy_score(g.label, pred),
                             f1_score(g.label, pred, average="macro"),
                             auc(g.label.values, g[pc].values, k)])
            r = 100 * np.array(reps)
            rows.append(dict(task=task, model=m, n_repeats=len(r),
                             BA_mean=r[:, 0].mean(), BA_sd=r[:, 0].std(ddof=1),
                             F1_mean=r[:, 1].mean(), F1_sd=r[:, 1].std(ddof=1),
                             AUC_mean=r[:, 2].mean(), AUC_sd=r[:, 2].std(ddof=1)))
    return pd.DataFrame(rows)


def bootstrap_ci(y, p, k, fn, rng):
    idx = [np.where(y == c)[0] for c in range(k)]
    v = [fn(y[ii], p[ii]) for ii in (np.concatenate([rng.choice(ix, len(ix)) for ix in idx])
                                     for _ in range(N_BOOT))]
    return np.nanpercentile(v, [2.5, 97.5])


def averaged_probs(x, task):
    pc = prob_cols(task)
    e = x.groupby("subject_id").agg(label=("label", "first"), **{c: (c, "mean") for c in pc})
    return e.label.values, e[pc].values


def figure4_data(P):
    rng = np.random.default_rng(7)
    rec = []
    for task in ["AD_bvFTD_HC", "AD_PD_HC", "ADFTD_AD_FTD_HC"]:
        for m in ["logreg", "ssgnet_geometry"]:
            y, p = averaged_probs(P[task][P[task].model == m], task)
            for c, name in enumerate(CLASSES[task]):
                fn = lambda yy, pp, c=c: (pp[yy == c].argmax(1) == c).mean()
                lo, hi = bootstrap_ci(y, p, 3, fn, rng)
                rec.append(dict(task=task, model=m, cls=name, recall=fn(y, p), lo=lo, hi=hi, n=int((y == c).sum())))
    dem = []
    for task in ["AD_HC", "ADFTD_AD_HC", "ADFTD_AD_FTD_HC"]:
        k = len(CLASSES[task])
        for m in ["demo_only", "eeg_only", "demo_plus_eegscore"]:
            y, p = averaged_probs(P[task][P[task].model == m], task)
            fn = lambda yy, pp: balanced_accuracy_score(yy, pp.argmax(1))
            lo, hi = bootstrap_ci(y, p, k, fn, rng)
            dem.append(dict(task=task, model=m, ba=fn(y, p), lo=lo, hi=hi, n=len(y)))
    return pd.DataFrame(rec), pd.DataFrame(dem)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred-dir", default="results/predictions")
    ap.add_argument("--out-dir", default="results/statistics")
    args = ap.parse_args()
    pdir, out = Path(args.pred_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    P = {t: pd.read_csv(pdir / f"{t}_predictions.csv") for t in CLASSES}

    T4 = main_table(P)
    T4.round(1).to_csv(out / "table4_main_results.csv", index=False)

    rows = [compare(P[t], t, "ssgnet_geometry", "logreg") for t in CLASSES]
    for t in ["AD_HC", "ADFTD_AD_HC", "ADFTD_AD_FTD_HC"]:
        for m in ["eeg_only", "demo_plus_eegscore"]:
            rows.append(compare(P[t], t, m, "demo_only"))
    rows += [compare(P[t], t, "ssgnet_identity", "logreg") for t in CLASSES]
    pd.DataFrame(rows).round(3).to_csv(out / "table5_comparisons.csv", index=False)

    ov = pd.concat([pd.read_csv(pdir / f"{t}_graph_overlap.csv").assign(task=t) for t in CLASSES])
    ov["pair"] = ov.graph_a + "-" + ov.graph_b
    ov.groupby(["task", "pair"]).jaccard.agg(["mean", "min", "max"]).reset_index().round(3) \
      .to_csv(out / "table6_graph_overlap.csv", index=False)
    G = pd.DataFrame([compare(P[t], t, g, "ssgnet_identity") for t in CLASSES for g in GRAPHS])
    G[["task", "model", "BA_diff", "ci_low", "ci_high", "p_corrected_t"]].round(3) \
      .to_csv(out / "table6_graph_vs_identity.csv", index=False)
    G[["task", "model", "n_model_only", "n_reference_only", "p_mcnemar"]].round(3) \
      .to_csv(out / "graph_mcnemar.csv", index=False)

    agg = [compare(P[t], t, f"ssgnet_{g}_agg-{a}", f"ssgnet_{g}_agg-mean")
           for t in CLASSES for g in ["geometry", "identity"] for a in AGG_RULES
           if f"ssgnet_{g}_agg-{a}" in set(P[t].model)]
    pd.DataFrame(agg).round(3).to_csv(out / "aggregation_vs_mean.csv", index=False)

    lr = []
    for t in ["AD_HC", "AD_bvFTD_HC", "AD_PD_HC"]:
        d = P[t]
        for g in ["identity", "geometry", "pearson", "wpli_alpha"]:
            base, low = f"ssgnet_{g}", f"ssgnet_{g}_lr5e-05"
            if low not in set(d.model):
                continue
            pc = prob_cols(t)
            ba = {m: np.mean([balanced_accuracy_score(x.label, x[pc].values.argmax(1))
                              for _, x in d[d.model == m].groupby("repeat")]) for m in (base, low)}
            ep = d[d.model == low].drop_duplicates(["repeat", "fold"]).best_epoch
            lr.append(dict(task=t, graph=g, BA_default=ba[base], BA_low_lr=ba[low],
                           median_best_epoch_low_lr=ep.median()))
    pd.DataFrame(lr).round(3).to_csv(out / "lr_sensitivity.csv", index=False)

    RC, DM = figure4_data(P)
    RC.round(3).to_csv(out / "figure4_recall.csv", index=False)
    DM.round(3).to_csv(out / "figure4_demographics.csv", index=False)

    pd.set_option("display.width", 200)
    print(T4.round(1).pivot(index="model", columns="task", values="BA_mean").reindex(MAIN_MODELS))
    print(f"\nWrote the tables to {out}/")


if __name__ == "__main__":
    main()
