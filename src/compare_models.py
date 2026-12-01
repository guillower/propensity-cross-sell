"""Architecture comparison under two different validation schemes.

The point of this script: the choice of model depends on how you validate.

- RANDOM split: the standard in the literature on this dataset. It mixes 2008
  with 2010, so the model sees the future while training. Nearly all the
  architectures end up tied at the top.

- TEMPORAL split: train on 2008, test on 2009-2010. It is the only honest
  validation for a model that will decide who to call next month, and it is
  far harsher: between the two periods there is a structural break in the
  macroeconomic variables (the 2008 financial crisis).

Output: reports/model_comparison.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features as ft
import metrics as mt
import model as md
from data import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
CAPACITY_K = 0.22
TRAIN_QUARTERS = ["2008Q2", "2008Q3", "2008Q4"]
LEVELS: dict[str, list] = {}


def evaluate(name: str, X_tr, y_tr, X_te, y_te, validation: str) -> dict:
    t0 = time.perf_counter()
    _, p = md.fit_predict(md.build(name), X_tr, y_tr, X_te)
    seconds = time.perf_counter() - t0

    m = mt.ranking_scores(y_te, p)
    top = mt.top_k_capture(y_te, p, CAPACITY_K)
    return {
        "model": name,
        "validation": validation,
        "auc": round(m["auc"], 4),
        "logloss": round(m["logloss"], 4),
        "brier": round(m["brier"], 4),
        "capture_top22": round(top["capture"], 4),
        "lift_top22": round(top["lift"], 3),
        "seconds": round(seconds, 1),
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    df["q"] = pd.PeriodIndex(df["period"], freq="M").asfreq("Q").astype(str)
    # Levels fixed on the complete dataset, never per split.
    global LEVELS
    LEVELS = ft.levels_from(df)
    X, y = ft.build(df, LEVELS), df["target"].to_numpy()

    rows = []

    print("Random split (75/25, stratified)")
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=md.SEED
    )
    for name in md.ZOO:
        r = evaluate(name, Xtr, ytr, Xte, yte, "random")
        rows.append(r)
        print(f"  {r['model']:14s} AUC={r['auc']:.4f}  logloss={r['logloss']:.4f}  "
              f"capture22={r['capture_top22']:.1%}  {r['seconds']:>5.1f}s")

    print("\nTemporal split (train 2008Q2-Q4, test 2009-2010)")
    tr = df[df["q"].isin(TRAIN_QUARTERS)]
    te = df[~df["q"].isin(TRAIN_QUARTERS)]
    Xtr2, ytr2 = ft.build(tr, LEVELS), tr["target"].to_numpy()
    Xte2, yte2 = ft.build(te, LEVELS), te["target"].to_numpy()
    for name in md.ZOO:
        r = evaluate(name, Xtr2, ytr2, Xte2, yte2, "temporal")
        rows.append(r)
        print(f"  {r['model']:14s} AUC={r['auc']:.4f}  logloss={r['logloss']:.4f}  "
              f"capture22={r['capture_top22']:.1%}  {r['seconds']:>5.1f}s")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "model_comparison.csv", index=False)

    piv = out.pivot(index="model", columns="validation", values="auc")
    piv["auc_drop"] = (piv["random"] - piv["temporal"]).round(4)
    print("\nAUC by validation scheme (sorted by the temporal one, which counts)")
    print(piv.sort_values("temporal", ascending=False).to_string())


if __name__ == "__main__":
    main()
