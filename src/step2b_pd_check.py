"""
    python -u step2b_pd_check.py 2>&1 | tee step2b_log.txt
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from pymatreader import read_mat

from config import DATA_ROOT


def text(v, n=120):
    if isinstance(v, (list, tuple, np.ndarray)):
        v = " ".join(map(str, np.ravel(v)))
    return str(v).replace("\n", " ")[:n]


def header(path: Path) -> dict:
    m = read_mat(str(path))
    eeg = m.get("EEG", m)
    out = {
        "setname": text(eeg.get("setname", "")),
        "filename_field": text(eeg.get("filename", "")),
        "comments": text(eeg.get("comments", ""), 200),
        "srate": float(np.ravel(eeg.get("srate", [np.nan]))[0]),
        "nbchan": int(np.ravel(eeg.get("nbchan", [0]))[0]),
        "trials": int(np.ravel(eeg.get("trials", [1]))[0]),
        "pnts": int(np.ravel(eeg.get("pnts", [0]))[0]),
        "ref": text(eeg.get("ref", ""), 30),
    }
    out["duration_s"] = out["pnts"] * out["trials"] / out["srate"]
    ev = eeg.get("event", None)
    types = []
    if isinstance(ev, dict) and "type" in ev:
        types = [str(t) for t in np.ravel(ev["type"])]
    elif isinstance(ev, list):
        types = [str(e.get("type", "")) for e in ev if isinstance(e, dict)]
    c = Counter(types)
    out["n_events"] = len(types)
    out["event_types"] = "; ".join(f"{k}x{v}" for k, v in c.most_common(8))
    hist = text(eeg.get("history", ""), 300)
    out["history_start"] = hist
    return out


def main():
    rows = []
    targets = sorted((DATA_ROOT / "3_PD").rglob("*.set"))
    for g in ["5_HC", "1_AD"]:
        for site in ["AR", "CL"]:
            targets += sorted((DATA_ROOT / g / site).rglob("*.set"))[:3]
    for p in targets:
        rel = p.relative_to(DATA_ROOT)
        row = {"group": rel.parts[0], "site": rel.parts[1], "file": p.name,
               "type": "epoched" if "_reject" in p.name else "continuous"}
        try:
            row.update(header(p))
        except Exception as exc:
            row["error"] = str(exc)[:150]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv("step2b_pd_headers.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70,
                           "display.max_columns", 30):
        print(df[["group", "site", "type", "file", "setname", "srate", "nbchan",
                  "trials", "duration_s", "n_events", "event_types"]].to_string(index=False))
        print("\nComments / history (first characters):")
        for r in df.itertuples():
            print(f"- {r.group}/{r.site}/{r.file}: comments='{getattr(r, 'comments', '')}' "
                  f"| history='{getattr(r, 'history_start', '')}'")
    print("\nWrote step2b_pd_headers.csv")


if __name__ == "__main__":
    main()
