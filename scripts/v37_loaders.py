"""Release 25.0.0 (docs/v37_analysis_plan.md). Loaders of the fresh logs, mapped to the columns used by the pipeline
(user_id, kc, correct, order), restricted to the 400 most frequent KCs, preprocessed as in fuzzykg.construction and
split 70/30 by the hash of scripts/heldout_transitions.split_id. Raw files are read from $FRESH_DATA
(default /home/claude/fresh, downloaded from base.ustc.edu.cn/data). Cached as parquet in results/v37/cache."""
from __future__ import annotations
import glob, hashlib, io, os, sys, zipfile
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from fuzzykg.construction import ConstructionConfig, preprocess  # noqa: E402
from heldout_transitions import split_id  # noqa: E402

RAW = os.environ.get("FRESH_DATA", "/home/claude/fresh")
CACHE = "results/v37/cache"
TOPK = 400


def _kdd(path):
    d = pd.read_csv(path, sep="\t", usecols=["Row", "Anon Student Id", "Correct First Attempt", "KC(SubSkills)"],
                    dtype={"Anon Student Id": "category", "KC(SubSkills)": "string"})
    d = d.dropna(subset=["KC(SubSkills)"])
    d["kc"] = d["KC(SubSkills)"].str.split("~~").str[0].astype("category")
    return pd.DataFrame({"user_id": d["Anon Student Id"].astype(str), "kc": d["kc"], "correct": d["Correct First Attempt"].astype(int),
                         "order": d["Row"].astype(np.int64)})


def _matmat():
    base = f"{RAW}/matmat-2016-10/matmat-2016-10"
    a = pd.read_csv(f"{base}/answers.csv", usecols=["id", "time", "item", "student", "correct"])
    it = pd.read_csv(f"{base}/items.csv", usecols=["id", "skill"]).rename(columns={"id": "item"})
    a = a.merge(it, on="item", how="left")
    a = a.sort_values(["student", "time", "id"])
    return pd.DataFrame({"user_id": a["student"].astype(str), "kc": a["skill"].astype(str), "correct": a["correct"].astype(int),
                         "order": np.arange(len(a), dtype=np.int64)})


def ednet_keep(uid):
    return int(hashlib.md5(("ednet" + str(uid)).encode()).hexdigest(), 16) % 16 == 0


def _ednet():
    q = pd.read_csv(f"{RAW}/EdNet-Contents/contents/questions.csv")
    q["kc"] = q["tags"].astype(str).str.split(";").str[0]
    qmap = dict(zip(q.question_id, zip(q.kc, q.correct_answer)))
    rows = []
    with zipfile.ZipFile(f"{RAW}/EdNet-KT1.zip") as z:
        for name in z.namelist():
            if not name.endswith(".csv"):
                continue
            uid = os.path.basename(name)[:-4]
            if not ednet_keep(uid):
                continue
            t = pd.read_csv(io.BytesIO(z.read(name)), usecols=["timestamp", "question_id", "user_answer"])
            m = t["question_id"].map(qmap)
            ok = m.notna()
            t = t[ok]; m = m[ok]
            rows.append(pd.DataFrame({"user_id": uid, "kc": [x[0] for x in m], "correct": (t["user_answer"].to_numpy() == np.array([x[1] for x in m])).astype(int),
                                      "order": t["timestamp"].to_numpy()}))
    return pd.concat(rows, ignore_index=True)


LOGS = {"bridge06": lambda: _kdd(f"{RAW}/bridge_to_algebra_2006_2007/bridge_to_algebra_2006_2007/bridge_to_algebra_2006_2007_train.txt"),
        "algebra08": lambda: _kdd(f"{RAW}/algebra_2008_2009/algebra_2008_2009/algebra_2008_2009_train.txt"),
        "ednet": _ednet, "matmat": _matmat}


def load_fresh(name):
    os.makedirs(CACHE, exist_ok=True)
    p = f"{CACHE}/{name}.parquet"
    if os.path.exists(p):
        d = pd.read_parquet(p)
    else:
        raw = LOGS[name]()
        raw["kc"] = raw["kc"].astype(str)
        top = raw["kc"].value_counts().index[:TOPK]
        raw = raw[raw["kc"].isin(set(top))]
        d = preprocess(raw, ConstructionConfig())
        d["kc"] = d["kc"].astype(str)
        d.to_parquet(p)
    sm = {u: split_id(u) for u in d["user_id"].unique()}   # same values as mapping every row
    d["split"] = d["user_id"].map(sm)
    return d


if __name__ == "__main__":
    for n in sys.argv[1:] or LOGS:
        d = load_fresh(n)
        print(n, len(d), d.user_id.nunique(), d.kc.nunique(), flush=True)
