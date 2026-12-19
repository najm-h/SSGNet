"""
Step 2c: decide which BrainLat recordings are valid resting-state recordings of distinct people.
Run:
    python -u step2c_build_cohort.py 2>&1 | tee step2c_log.txt
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from pymatreader import read_mat

from config import DATA_ROOT

GROUPS = ["5_HC", "1_AD", "2_bvFTD", "3_PD"]
TASK_PAT = re.compile(r"(?:^|[_\-/ ])(NT|SWM|task|oddball|GoNoGo)(?:[_\-. ]|\.bdf|$)", re.I)
REST_PAT = re.compile(r"(rest|resting|_rs[_\-]|_rs$|rs-HEP)", re.I)


def as_text(v) -> str:
    if isinstance(v, (list, tuple, np.ndarray)):
        v = " ".join(map(str, np.ravel(v)))
    return str(v)


def read_info(set_path: Path) -> dict:
    m = read_mat(str(set_path))
    eeg = m.get("EEG", m)
    comments = as_text(eeg.get("comments", ""))
    history = as_text(eeg.get("history", ""))
    setname = as_text(eeg.get("setname", ""))
    labels = []
    cl = eeg.get("chanlocs", None)
    if isinstance(cl, dict) and "labels" in cl:
        labels = [str(x) for x in np.ravel(cl["labels"])]
    orig = ""
    mo = re.search(r"Original file:\s*(\S+\.bdf)", comments, re.I) or \
        re.search(r"pop_biosig\('([^']+\.bdf)'", history, re.I)
    if mo:
        orig = Path(mo.group(1).replace("\\", "/")).name
    parent = ""
    mp = re.search(r"Parent dataset:\s*(\S+)", comments)
    if mp:
        parent = mp.group(1)
    return {"setname": setname[:80], "original_file": orig, "parent_dataset": parent,
            "nbchan": int(np.ravel(eeg.get("nbchan", [0]))[0]),
            "trials": int(np.ravel(eeg.get("trials", [1]))[0]),
            "labels_biosemi": bool(labels) and all(re.fullmatch(r"[A-D]\d{1,2}", x) for x in labels),
            "data_field": as_text(eeg.get("data", ""))[:60]}


def condition_of(r) -> str:
    text = " ".join([r["original_file"], r["setname"], r["file"]])
    if TASK_PAT.search(text):
        return "task"
    if REST_PAT.search(text):
        return "rest"
    if r["trials"] > 1 and "_reject" in r["file"]:
        return "rest (presumed: epoched resting series)"
    return "unknown"


def person_key(r) -> str:
    if r["original_file"]:
        mk = re.match(r"(KSL\d+)", r["original_file"])
        if mk:
            return mk.group(1)
        mk = re.search(r"PD_(\d+)", r["original_file"])
        if mk:
            return f"{r['site']}_PD{mk.group(1)}"
        return Path(r["original_file"]).stem
    return f"{r['site']}_{r['base_subject_id']}"


def main():
    rows = []
    for g in GROUPS:
        for p in sorted((DATA_ROOT / g).rglob("*.set")):
            rel = p.relative_to(DATA_ROOT / g)
            site = rel.parts[0] if len(rel.parts) > 1 else "UNK"
            base = next((q for q in p.parts if q.startswith("sub-")), p.stem)
            r = {"subject_id": f"{site}_{base}", "base_subject_id": base, "group": g,
                 "site": site, "file": p.name, "path": str(p.relative_to(DATA_ROOT)),
                 "fdt_present": any(p.parent.glob("*.fdt"))}
            try:
                r.update(read_info(p))
            except Exception as exc:
                r.update({"setname": "", "original_file": "", "parent_dataset": "",
                          "nbchan": 0, "trials": 0, "labels_biosemi": False,
                          "data_field": f"header error: {exc}"[:60]})
            rows.append(r)

    df = pd.DataFrame(rows)
    df["condition"] = df.apply(condition_of, axis=1)
    df["person_key"] = df.apply(person_key, axis=1)

    include, reason = [], []
    seen = set()
    for r in df.itertuples():
        why = []
        data_inside = r.data_field and not r.data_field.endswith(".fdt")
        if not (r.fdt_present or data_inside):
            why.append("no .fdt data file")
        if r.nbchan != 128 or not r.labels_biosemi:
            why.append(f"{r.nbchan} channels / labels not BioSemi A1-D32")
        if r.condition == "task":
            why.append("task recording, not rest")
        if r.condition == "unknown":
            why.append("condition unknown")
        if not why:
            if r.person_key in seen:
                why.append(f"second recording of {r.person_key}")
            else:
                seen.add(r.person_key)
        include.append(not why)
        reason.append("; ".join(why) if why else "ok")
    df["include"] = include
    df["reason"] = reason
    out = Path(__file__).resolve().parent.parent / "cohort" / "cohort_v4.csv"
    out.parent.mkdir(exist_ok=True)
    df.drop(columns=["original_file"]).to_csv(out, index=False)   # file names can contain personal names

    with pd.option_context("display.width", 250, "display.max_colwidth", 60,
                           "display.max_rows", 300):
        print("=== Condition by group x site ===")
        print(df.groupby(["group", "site", "condition"]).size())
        dup = df[df.duplicated("person_key", keep=False)].sort_values("person_key")
        print(f"\n=== People with more than one recording: {dup['person_key'].nunique()} ===")
        print(dup[["person_key", "subject_id", "group", "original_file", "condition"]]
              .to_string(index=False))
        print("\n=== Excluded recordings ===")
        print(df.loc[~df["include"], ["subject_id", "group", "original_file", "reason"]]
              .to_string(index=False))
        print("\n=== Final cohort: included recordings by group x site ===")
        print(df[df["include"]].groupby(["group", "site"]).size())
        print(f"\nTotal included: {int(df['include'].sum())} of {len(df)}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
