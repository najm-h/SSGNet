"""
Step 3: repeated, stratified, participant-level cross-validation on the cohort.

Baselines (same outer folds, inner-training participants, participant-mean features,
128 x 10 = 1280 values per participant, standardised on inner-training participants)
  logreg (L2), svm_rbf, random_forest, mlp

Usage
  python -u step3_cv.py --build-connectivity           
  python -u step3_cv.py --smoke                         # 
  python -u step3_cv.py                                 # full run
  python -u step3_cv.py --tasks AD_HC --graphs geometry # subset
"""

from __future__ import annotations

import argparse
import copy
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
from data_utils import (
    SubjectMeta,
    load_raw_subject,
    segment_starts,
    paper_segment_normalize,
    get_biosemi128_positions,
    normalize_adjacency,
)
from model import BrainLatSSGNetV3

TASKS = {
    "AD_HC": {"5_HC": 0, "1_AD": 1},
    "AD_bvFTD_HC": {"5_HC": 0, "1_AD": 1, "2_bvFTD": 2},
    "AD_PD_HC": {"5_HC": 0, "1_AD": 1, "3_PD": 2},
}
GRAPHS = ["identity", "geometry", "pearson", "wpli_alpha"]
BASELINES = ["logreg", "svm_rbf", "random_forest", "mlp"]

N_REPEATS = 10
N_FOLDS = 5
CV_SEED = 2026
VAL_FRACTION = 0.2
K_EDGES = 8
WPLI_BAND = (8.0, 13.0)

FEAT_DIR = config.CACHE_ROOT
CONN_DIR = Path(f"cache/connectivity_{config.FEATURE_VERSION}_{int(config.WINDOW_SEC)}s")
OUT_DIR = Path(f"outputs/step3_cv_{config.FEATURE_VERSION}")


# ============================================================
# Cohort and features
# ============================================================

def load_cohort() -> pd.DataFrame:
    c = pd.read_csv(Path(__file__).resolve().parent.parent / "cohort" / "cohort_v4.csv")
    c = c[c["include"]].copy()
    c["recording_type"] = np.where(c["file"].str.contains("_reject"), "epoched", "continuous")
    return c.reset_index(drop=True)


def load_features(ids) -> dict:
    out = {}
    for sid in ids:
        fp = FEAT_DIR / f"{sid}.npz"
        if not fp.exists():
            raise FileNotFoundError(f"{fp} missing: run step2_build_features.py first")
        out[sid] = np.load(fp)["features"].astype(np.float32)
    return out


# ============================================================
# Connectivity (computed once per participant, averaged per fold)
# ============================================================

def subject_connectivity(meta: SubjectMeta):
    data = load_raw_subject(meta)
    starts = segment_starts(data.shape[1])
    n = config.N_CHANNELS
    pear_sum = np.zeros((n, n))
    f = np.fft.rfftfreq(config.WINDOW_SAMPLES, d=1.0 / config.TARGET_SFREQ)
    band = (f >= WPLI_BAND[0]) & (f < WPLI_BAND[1])
    num = np.zeros((n, n, band.sum()))
    den = np.zeros((n, n, band.sum()))
    win = np.hanning(config.WINDOW_SAMPLES)
    for s in starts:
        ep = paper_segment_normalize(data[:, s:s + config.WINDOW_SAMPLES]).astype(np.float64)
        r = np.nan_to_num(np.corrcoef(ep))
        r = np.abs(r)
        np.fill_diagonal(r, 0.0)
        pear_sum += r
        X = np.fft.rfft((ep - ep.mean(1, keepdims=True)) * win, axis=1)[:, band]
        im = np.imag(X[:, None, :] * np.conj(X[None, :, :]))      # [n, n, f]
        num += im
        den += np.abs(im)
    wpli = np.abs(num) / np.maximum(den, 1e-20)                     # per frequency
    wpli = wpli.mean(axis=2)
    np.fill_diagonal(wpli, 0.0)
    return pear_sum, len(starts), wpli


def build_connectivity_cache(cohort: pd.DataFrame):
    CONN_DIR.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(cohort.itertuples(index=False), 1):
        fp = CONN_DIR / f"{r.subject_id}.npz"
        if fp.exists():
            print(f"[conn {i:03d}/{len(cohort)}] {r.subject_id}: cache")
            continue
        p = Path(r.path)
        meta = SubjectMeta(r.subject_id, r.group, 0, r.site, p if p.is_absolute() else config.DATA_ROOT / p)
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ps, ne, wp = subject_connectivity(meta)
        np.savez_compressed(fp, pearson_sum=ps.astype(np.float32), n_epochs=ne,
                            wpli_alpha=wp.astype(np.float32))
        print(f"[conn {i:03d}/{len(cohort)}] {r.subject_id}: {ne} epochs ({time.time() - t:.0f} s)")


def load_connectivity(ids) -> dict:
    out = {}
    for sid in ids:
        fp = CONN_DIR / f"{sid}.npz"
        if not fp.exists():
            raise FileNotFoundError(f"{fp} missing: run with --build-connectivity first")
        z = np.load(fp)
        out[sid] = (z["pearson_sum"].astype(np.float64), int(z["n_epochs"]),
                    z["wpli_alpha"].astype(np.float64))
    return out


# ============================================================
# Graphs
# ============================================================

def topk_symmetric(W: np.ndarray, k: int) -> np.ndarray:
    W = np.array(W, dtype=np.float64)
    np.fill_diagonal(W, -np.inf)
    S = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in np.argsort(W[i])[-k:]:
            S[i, j] = max(S[i, j], W[i, j])
            S[j, i] = max(S[j, i], W[i, j])
    np.fill_diagonal(S, 0.0)
    return S


_GEOMETRY_RAW = None


def geometry_raw() -> np.ndarray:
    global _GEOMETRY_RAW
    if _GEOMETRY_RAW is None:
        _, xyz = get_biosemi128_positions()
        D = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2).astype(np.float64)
        Dk = D.copy()
        np.fill_diagonal(Dk, np.inf)
        nn_idx = np.argsort(Dk, axis=1)[:, :K_EDGES]
        sigma = np.median(np.take_along_axis(D, nn_idx, axis=1))
        W = np.zeros_like(D)
        for i in range(D.shape[0]):
            for j in nn_idx[i]:
                w = np.exp(-D[i, j] ** 2 / (2 * sigma ** 2))
                W[i, j] = max(W[i, j], w)
                W[j, i] = max(W[j, i], w)
        _GEOMETRY_RAW = W
    return _GEOMETRY_RAW


def build_graph(kind: str, train_ids, conn) -> tuple[np.ndarray, np.ndarray]:
    """Returns (normalised adjacency, raw sparse weights without self-loops)."""
    n = config.N_CHANNELS
    if kind == "identity":
        raw = np.zeros((n, n))
    elif kind == "geometry":
        raw = geometry_raw()
    elif kind == "pearson":
        tot = sum(conn[s][0] for s in train_ids)
        ne = sum(conn[s][1] for s in train_ids)
        raw = topk_symmetric(tot / ne, K_EDGES)
    elif kind == "wpli_alpha":
        raw = topk_symmetric(np.mean([conn[s][2] for s in train_ids], axis=0), K_EDGES)
    else:
        raise ValueError(kind)
    return normalize_adjacency(raw), raw


def edge_set(raw: np.ndarray) -> set:
    i, j = np.nonzero(np.triu(raw, 1))
    return set(zip(i.tolist(), j.tolist()))


# ============================================================
# Splits
# ============================================================

def make_splits(sub: pd.DataFrame):
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
    strat = (sub["label"].astype(str) + "_" + sub["site"]).values
    rskf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=CV_SEED)
    out = []
    for k, (tr, te) in enumerate(rskf.split(np.zeros(len(sub)), strat)):
        rep, fold = divmod(k, N_FOLDS)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_FRACTION,
                                     random_state=CV_SEED + k)
        itr, iva = next(sss.split(np.zeros(len(tr)), strat[tr]))
        out.append((rep, fold, sub["subject_id"].values[tr[itr]].tolist(),
                    sub["subject_id"].values[tr[iva]].tolist(),
                    sub["subject_id"].values[te].tolist()))
    return out


# ============================================================
# Training (GPU tensors, weighted sampling = Eq. 14)
# ============================================================

def stack(ids, feats, labels):
    X = np.concatenate([feats[s] for s in ids], axis=0)
    y = np.concatenate([np.full(len(feats[s]), labels[s]) for s in ids])
    owner = np.concatenate([np.full(len(feats[s]), i) for i, s in enumerate(ids)])
    return X, y, owner


def sampling_weights(ids, feats, labels, n_classes):
    per_class = {c: sum(labels[s] == c for s in ids) for c in range(n_classes)}
    w = []
    for s in ids:
        w.append(np.full(len(feats[s]), 1.0 / (n_classes * per_class[labels[s]] * len(feats[s]))))
    return np.concatenate(w)


def train_one(adj, n_classes, Xtr, ytr, wtr, Xva, yva, seed, max_epochs, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BrainLatSSGNetV3(adj, n_classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    crit = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(ytr).long().to(device)
    w_t = torch.from_numpy(wtr).double()
    Xva_t = torch.from_numpy(Xva).to(device)
    yva_t = torch.from_numpy(yva).long().to(device)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, best_epoch = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        idx = torch.multinomial(w_t, len(ytr), replacement=True, generator=gen).to(device)
        for b in range(0, len(idx), config.BATCH_SIZE):
            bi = idx[b:b + config.BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xtr_t[bi]), ytr_t[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(crit(model(Xva_t[b:b + 1024]), yva_t[b:b + 1024]).item() * len(yva_t[b:b + 1024])
                     for b in range(0, len(yva_t), 1024)) / len(yva_t)
        sch.step(vl)
        if vl < best - 1e-4:
            best, best_state, wait, best_epoch = vl, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            wait += 1
            if wait >= config.PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best, best_epoch


def predict_subjects(model, ids, feats, n_classes, device):
    rows = []
    with torch.no_grad():
        for s in ids:
            x = torch.from_numpy(feats[s]).to(device)
            p = torch.softmax(model(x), dim=1).cpu().numpy()
            votes = np.bincount(p.argmax(1), minlength=n_classes) / len(p)
            rows.append((s, p.mean(0), votes, len(p)))
    return rows


# ============================================================
# Baselines on participant-mean features
# ============================================================

def run_baselines(names, tr_ids, te_ids, feats, labels, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    Xtr = np.stack([feats[s].mean(0).ravel() for s in tr_ids])
    Xte = np.stack([feats[s].mean(0).ravel() for s in te_ids])
    ytr = np.array([labels[s] for s in tr_ids])
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    models = {
        "logreg": LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"),
        "svm_rbf": SVC(C=1.0, kernel="rbf", gamma="scale", probability=True,
                       class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=seed),
        "mlp": MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=2000,
                             random_state=seed),
    }
    out = {}
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = models[name].fit(Xtr, ytr)
        out[name] = m.predict_proba(Xte)
    return out


# ============================================================
# Main loop
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--graphs", nargs="+", default=GRAPHS)
    ap.add_argument("--baselines", nargs="*", default=BASELINES)
    ap.add_argument("--build-connectivity", action="store_true")
    ap.add_argument("--lr", type=float, default=None,
                    help="sensitivity analysis: SSGNet learning rate (model names get _lr<value>)")
    ap.add_argument("--smoke", action="store_true",
                    help="1 task, 2 folds, 3 training epochs: checks that everything runs")
    args = ap.parse_args()

    cohort = load_cohort()
    tag = ""
    if args.lr is not None:
        config.LR = args.lr
        tag = f"_lr{args.lr:g}"
    if args.build_connectivity:
        build_connectivity_cache(cohort)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = OUT_DIR / ("smoke" if args.smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_epochs = 3 if args.smoke else config.EPOCHS
    tasks = args.tasks[:1] if args.smoke else args.tasks
    need_conn = any(g in ("pearson", "wpli_alpha") for g in args.graphs)
    print(f"Device {device} | tasks {tasks} | graphs {args.graphs} | baselines {args.baselines}")

    for task in tasks:
        groups = TASKS[task]
        sub = cohort[cohort["group"].isin(groups)].copy()
        sub["label"] = sub["group"].map(groups).astype(int)
        n_classes = len(groups)
        labels = dict(zip(sub["subject_id"], sub["label"]))
        feats_raw = load_features(sub["subject_id"])
        conn = load_connectivity(sub["subject_id"]) if need_conn else None
        splits = make_splits(sub)[: (2 if args.smoke else None)]
        info = sub.set_index("subject_id")[["group", "site", "recording_type"]]
        print(f"\n=== {task}: {len(sub)} participants, classes "
              f"{sub.groupby('group').size().to_dict()}, {len(splits)} folds ===")

        pred_path = out_dir / f"{task}_predictions.csv"
        done = set()
        if pred_path.exists():
            prev = pd.read_csv(pred_path)
            done = set(zip(prev["model"], prev["repeat"], prev["fold"]))
        graph_log = []

        for rep, fold, tr, va, te in splits:
            t0 = time.time()
            # scaler on inner-training participants only
            allx = np.concatenate([feats_raw[s] for s in tr], axis=0).astype(np.float64)
            mu = allx.mean(axis=(0, 1))
            sd = allx.std(axis=(0, 1))
            sd[sd < 1e-8] = 1.0
            feats = {s: ((v - mu) / sd).astype(np.float32) for s, v in feats_raw.items()}
            rows = []
            seed = 1000 * rep + fold
            Xtr, ytr, _ = stack(tr, feats, labels)
            wtr = sampling_weights(tr, feats, labels, n_classes)
            Xva, yva, _ = stack(va, feats, labels)
            edges = {}
            for g in args.graphs:
                model_name = f"ssgnet_{g}{tag}"
                adj, raw = build_graph(g, tr, conn)
                edges[g] = edge_set(raw)
                if (model_name, rep, fold) in done:
                    continue
                model, vloss, bep = train_one(adj, n_classes, Xtr, ytr, wtr, Xva, yva,
                                              seed, max_epochs, device)
                for s, pavg, pvote, ne in predict_subjects(model, te, feats, n_classes, device):
                    rows.append({"model": model_name, "repeat": rep, "fold": fold,
                                 "subject_id": s, "label": labels[s], "n_epochs": ne,
                                 "best_epoch": bep, "val_loss": vloss,
                                 **{f"prob_{k}": pavg[k] for k in range(n_classes)},
                                 **{f"vote_{k}": pvote[k] for k in range(n_classes)}})
            todo = [b for b in args.baselines if (b, rep, fold) not in done]
            if todo:
                for name, P in run_baselines(todo, tr, te, feats_raw, labels, seed).items():
                    for s, p in zip(te, P):
                        rows.append({"model": name, "repeat": rep, "fold": fold,
                                     "subject_id": s, "label": labels[s],
                                     "n_epochs": len(feats_raw[s]),
                                     **{f"prob_{k}": p[k] for k in range(n_classes)}})
            for a in edges:
                for b in edges:
                    if a < b and edges[a] and edges[b]:
                        inter = len(edges[a] & edges[b])
                        graph_log.append({"repeat": rep, "fold": fold, "graph_a": a,
                                          "graph_b": b, "edges_a": len(edges[a]),
                                          "edges_b": len(edges[b]), "shared": inter,
                                          "jaccard": inter / len(edges[a] | edges[b])})
            if rows:
                df = pd.DataFrame(rows)
                df = df.join(info, on="subject_id")
                df.to_csv(pred_path, mode="a", header=not pred_path.exists(), index=False)
            print(f"[{task}] repeat {rep} fold {fold}: train {len(tr)} / val {len(va)} / "
                  f"test {len(te)} | {len(rows)} predictions | {time.time() - t0:.0f} s")
        if graph_log:
            pd.DataFrame(graph_log).to_csv(out_dir / f"{task}_graph_overlap.csv", index=False)
    print("\nDone. Next: python step3_summarize.py")


if __name__ == "__main__":
    main()
