"""
ADFTD (OpenNeuro ds004504) under exactly the same protocol as BrainLat step 3.
Usage (from the repository folder):
    python -u adftd_step3.py --build          # features + connectivity, once (~5-10 min)
    python -u adftd_step3.py --smoke          # quick check
    python -u adftd_step3.py                  # full run, resumable
    python step3_summarize.py                 # now also prints the ADFTD tasks
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch

import config
import step3_cv as cv
from data_utils import normalize_adjacency

MANIFEST = Path(__file__).resolve().parent.parent / "cohort" / "adftd_manifest.csv"
CHANNELS = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
            "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
SFREQ = 256
WINDOW_SEC = 10
K_EDGES = 4
BANDS = [("delta", 1.0, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0),
         ("beta", 13.0, 30.0), ("gamma", 30.0, 40.0)]
EPS = 1e-8
CACHE = Path(f"cache/adftd_{config.FEATURE_VERSION}_{WINDOW_SEC}s")
TASKS = {
    "ADFTD_AD_HC": {"C": 0, "A": 1},
    "ADFTD_AD_FTD_HC": {"C": 0, "A": 1, "F": 2},
}


# ------------------------------------------------------------
# Features (same maths as data_utils.spectral_shape_features)
# ------------------------------------------------------------

def normalise_epoch(x):
    x = x - x.mean(axis=1, keepdims=True)
    sd = x.std()
    return (x - x.mean()) / (sd if sd > 1e-8 else 1.0)


def spectral_features(x):
    x = normalise_epoch(x.astype(np.float64)) * np.hanning(x.shape[1])[None, :]
    psd = np.abs(np.fft.rfft(x, axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], d=1.0 / SFREQ)
    keep = (f >= BANDS[0][1]) & (f < BANDS[-1][2])
    f, p = f[keep], np.maximum(psd[:, keep], EPS)
    tot = p.sum(axis=1)
    rel = np.stack([p[:, (f >= lo) & (f < hi)].sum(axis=1) / tot for _, lo, hi in BANDS], axis=1)
    pn = p / tot[:, None]
    ent = -(pn * np.log(pn)).sum(axis=1) / np.log(pn.shape[1])
    cen = ((pn * f).sum(axis=1) - BANDS[0][1]) / (BANDS[-1][2] - BANDS[0][1])
    d, t, a, b = rel[:, 0], rel[:, 1], rel[:, 2], rel[:, 3]
    return np.concatenate([rel, ent[:, None], cen[:, None],
                           np.log((t + EPS) / (a + EPS))[:, None],
                           np.log((d + t + EPS) / (a + b + EPS))[:, None],
                           np.log((a + EPS) / (b + EPS))[:, None]], axis=1).astype(np.float32)


def load_raw(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose=False)
    raw.pick(CHANNELS)
    raw.reorder_channels(CHANNELS)
    data = raw.get_data().astype(np.float64) * 1e6
    sf = raw.info["sfreq"]
    lo, hi = config.COMMON_BANDPASS
    data = mne.filter.filter_data(data, sf, lo, hi, method="fir", phase="zero",
                                  fir_design="firwin", verbose=False)
    if abs(sf - SFREQ) > 1e-6:
        data = mne.filter.resample(data, up=SFREQ, down=sf, axis=1, verbose=False)
    return data


def build(man):
    CACHE.mkdir(parents=True, exist_ok=True)
    w = WINDOW_SEC * SFREQ
    fr = np.fft.rfftfreq(w, d=1.0 / SFREQ)
    band = (fr >= cv.WPLI_BAND[0]) & (fr < cv.WPLI_BAND[1])
    han = np.hanning(w)
    for i, r in enumerate(man.itertuples(index=False), 1):
        fp = CACHE / f"{r.subject_id}.npz"
        if fp.exists():
            continue
        t0 = time.time()
        x = load_raw(config.ADFTD_ROOT / r.eeg_path)
        starts = np.arange(0, x.shape[1] - w + 1, w)
        feats, ps = [], np.zeros((19, 19))
        num = np.zeros((19, 19, band.sum()))
        den = np.zeros_like(num)
        for s in starts:
            ep = x[:, s:s + w]
            feats.append(spectral_features(ep))
            e = normalise_epoch(ep)
            c = np.abs(np.nan_to_num(np.corrcoef(e)))
            np.fill_diagonal(c, 0)
            ps += c
            X = np.fft.rfft((e - e.mean(1, keepdims=True)) * han, axis=1)[:, band]
            im = np.imag(X[:, None, :] * np.conj(X[None, :, :]))
            num += im
            den += np.abs(im)
        wp = (np.abs(num) / np.maximum(den, 1e-20)).mean(axis=2)
        np.fill_diagonal(wp, 0)
        F = np.stack(feats)
        np.savez_compressed(fp, features=F, pearson_sum=ps.astype(np.float32),
                            n_epochs=len(starts), wpli_alpha=wp.astype(np.float32))
        s = F[:, :, :5].sum(axis=2)
        print(f"[{i:02d}/{len(man)}] {r.subject_id} ({r.group}): {len(starts)} epochs, "
              f"band sums {s.min():.6f}-{s.max():.6f} ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------
# Geometry graph for the 19-channel 10-20 montage
# ------------------------------------------------------------

def geometry_raw():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    xyz = np.stack([pos[c] for c in CHANNELS]).astype(np.float64)
    D = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    Dk = D.copy()
    np.fill_diagonal(Dk, np.inf)
    nn = np.argsort(Dk, axis=1)[:, :K_EDGES]
    sigma = np.median(np.take_along_axis(D, nn, axis=1))
    W = np.zeros_like(D)
    for i in range(19):
        for j in nn[i]:
            v = np.exp(-D[i, j] ** 2 / (2 * sigma ** 2))
            W[i, j] = W[j, i] = max(W[i, j], v)
    return W


def build_graph(kind, train_ids, conn):
    if kind == "identity":
        raw = np.zeros((19, 19))
    elif kind == "geometry":
        raw = geometry_raw()
    elif kind == "pearson":
        raw = cv.topk_symmetric(sum(conn[s][0] for s in train_ids) /
                                sum(conn[s][1] for s in train_ids), K_EDGES)
    elif kind == "wpli_alpha":
        raw = cv.topk_symmetric(np.mean([conn[s][2] for s in train_ids], axis=0), K_EDGES)
    else:
        raise ValueError(kind)
    return normalize_adjacency(raw), raw


# ------------------------------------------------------------
# Main loop (mirrors step3_cv.main)
# ------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--graphs", nargs="+", default=cv.GRAPHS)
    ap.add_argument("--baselines", nargs="*", default=cv.BASELINES + ["age_only"])
    ap.add_argument("--lr", type=float, default=None)
    args = ap.parse_args()

    man = pd.read_csv(MANIFEST)
    if args.build:
        build(man)
        return
    tag = ""
    if args.lr is not None:
        config.LR = args.lr
        tag = f"_lr{args.lr:g}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = cv.OUT_DIR / ("smoke" if args.smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_epochs = 3 if args.smoke else config.EPOCHS
    tasks = args.tasks[:1] if args.smoke else args.tasks
    print(f"Device {device} | tasks {tasks} | graphs {args.graphs} | baselines {args.baselines}")

    for task in tasks:
        groups = TASKS[task]
        sub = man[man["group"].isin(groups)].copy()
        sub["label"] = sub["group"].map(groups).astype(int)
        sub["site"] = "ADFTD"
        sub["recording_type"] = "continuous"
        k = len(groups)
        labels = dict(zip(sub["subject_id"], sub["label"]))
        ages = dict(zip(sub["subject_id"], sub["age"].astype(float)))
        feats_raw, conn = {}, {}
        for s in sub["subject_id"]:
            z = np.load(CACHE / f"{s}.npz")
            feats_raw[s] = z["features"].astype(np.float32)
            conn[s] = (z["pearson_sum"].astype(np.float64), int(z["n_epochs"]),
                       z["wpli_alpha"].astype(np.float64))
        splits = cv.make_splits(sub)[: (2 if args.smoke else None)]
        info = sub.set_index("subject_id")[["group", "site", "recording_type"]]
        print(f"\n=== {task}: {len(sub)} participants {sub.groupby('group').size().to_dict()}, "
              f"{len(splits)} folds ===")
        pred_path = out_dir / f"{task}_predictions.csv"
        done = set()
        if pred_path.exists():
            prev = pd.read_csv(pred_path)
            done = set(zip(prev["model"], prev["repeat"], prev["fold"]))
        graph_log = []
        for rep, fold, tr, va, te in splits:
            t0 = time.time()
            allx = np.concatenate([feats_raw[s] for s in tr]).astype(np.float64)
            mu, sd = allx.mean(axis=(0, 1)), allx.std(axis=(0, 1))
            sd[sd < 1e-8] = 1.0
            feats = {s: ((v - mu) / sd).astype(np.float32) for s, v in feats_raw.items()}
            seed = 1000 * rep + fold
            Xtr, ytr, _ = cv.stack(tr, feats, labels)
            wtr = cv.sampling_weights(tr, feats, labels, k)
            Xva, yva, _ = cv.stack(va, feats, labels)
            rows, edges = [], {}
            for g in args.graphs:
                name = f"ssgnet_{g}{tag}"
                adj, raw = build_graph(g, tr, conn)
                edges[g] = cv.edge_set(raw)
                if (name, rep, fold) in done:
                    continue
                model, vl, bep = cv.train_one(adj, k, Xtr, ytr, wtr, Xva, yva, seed,
                                              max_epochs, device)
                for s, pa, pv, ne in cv.predict_subjects(model, te, feats, k, device):
                    rows.append({"model": name, "repeat": rep, "fold": fold, "subject_id": s,
                                 "label": labels[s], "n_epochs": ne, "best_epoch": bep,
                                 "val_loss": vl, **{f"prob_{i}": pa[i] for i in range(k)},
                                 **{f"vote_{i}": pv[i] for i in range(k)}})
            todo = [b for b in args.baselines if (b, rep, fold) not in done]
            feat_base = [b for b in todo if b != "age_only"]
            if feat_base:
                for name, Pm in cv.run_baselines(feat_base, tr, te, feats_raw, labels, seed).items():
                    for s, p in zip(te, Pm):
                        rows.append({"model": name, "repeat": rep, "fold": fold, "subject_id": s,
                                     "label": labels[s], "n_epochs": len(feats_raw[s]),
                                     **{f"prob_{i}": p[i] for i in range(k)}})
            if "age_only" in todo:
                from sklearn.linear_model import LogisticRegression
                m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(
                    np.array([[ages[s]] for s in tr]), [labels[s] for s in tr])
                for s, p in zip(te, m.predict_proba(np.array([[ages[s]] for s in te]))):
                    rows.append({"model": "age_only", "repeat": rep, "fold": fold,
                                 "subject_id": s, "label": labels[s], "n_epochs": len(feats_raw[s]),
                                 **{f"prob_{i}": p[i] for i in range(k)}})
            for a in edges:
                for b in edges:
                    if a < b and edges[a] and edges[b]:
                        inter = len(edges[a] & edges[b])
                        graph_log.append({"repeat": rep, "fold": fold, "graph_a": a, "graph_b": b,
                                          "edges_a": len(edges[a]), "edges_b": len(edges[b]),
                                          "shared": inter,
                                          "jaccard": inter / len(edges[a] | edges[b])})
            if rows:
                df = pd.DataFrame(rows).join(info, on="subject_id")
                df.to_csv(pred_path, mode="a", header=not pred_path.exists(), index=False)
            print(f"[{task}] repeat {rep} fold {fold}: train {len(tr)} / val {len(va)} / "
                  f"test {len(te)} | {len(rows)} predictions | {time.time() - t0:.0f} s")
        if graph_log:
            pd.DataFrame(graph_log).to_csv(out_dir / f"{task}_graph_overlap.csv", index=False)
    print("\nDone. Next: python step3_summarize.py")


if __name__ == "__main__":
    main()
