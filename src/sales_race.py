"""Which model and which retraining policy would have sold more?

The question this project is built around, stated the way a sales floor would
state it: hand every contender the same month and the same number of calls, let
each one pick whoever it likes best, and count the sales that actually happened.

No hyperparameter search, no attempt to squeeze out the best possible model. The
point is the comparison between reasonable models under a realistic protocol.

Two dimensions race at once:

  architecture  logistic regression, random forest, LightGBM
  policy        expanding  - retrain monthly on every month so far
                rolling 6  - retrain monthly on the last 6 months only
                rolling 12 - retrain monthly on the last 12 months only

Protocol, repeated for every month from March 2009 to November 2010:
  1. Train each contender on the months its policy allows, all strictly before
     the month being scored.
  2. Score that month's customers.
  3. Take the same number of customers from the top of every ranking, set at
     22% of that month's list.
  4. Count how many of them actually bought.

Step 3 is what makes the comparison fair, and the 22% is a comparison device
rather than a logistics claim: the months range from 128 to 5,794 customers, so
it stands for anywhere between 28 and 1,275 calls. What matters is that it is the
same number for every contender inside a given month.

Two floors run alongside: a frozen 2008 model, to price doing nothing, and
random dialling, to price having no model at all.

Output: reports/sales_race.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import features as ft
import metrics as mt
import model as md
from data import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"

CAPACITY_K = 0.22
MIN_SALES_TO_SCORE = 5     # months with fewer sales say nothing
MIN_TRAIN_SALES = 30       # below this a retrain is not meaningful

ARCHITECTURES = ["logistic", "random_forest", "lightgbm"]
# None means an expanding window; an integer is the number of months kept.
POLICIES: dict[str, int | None] = {"expanding": None, "rolling6": 6, "rolling12": 12}


def run() -> pd.DataFrame:
    d = load()
    levels = ft.levels_from(d)
    months = sorted(d["period"].unique())
    train_months = [m for m in months if m < "2009"]
    test_months = [m for m in months if m >= "2009"]

    base = d[d["period"].isin(train_months)]
    frozen = md.build(md.DEFAULT).fit(
        ft.build(base, levels), base["target"].to_numpy()
    )

    rows = []
    for m in test_months:
        act = d[d["period"] == m]
        X_act, y_act = ft.build(act, levels), act["target"].to_numpy()
        if y_act.sum() < MIN_SALES_TO_SCORE or len(np.unique(y_act)) < 2:
            continue

        n_calls = max(1, int(round(CAPACITY_K * len(act))))
        hist = d[d["period"] < m]
        i = months.index(m)

        row = {
            "month": m,
            "customers": len(act),
            "calls": n_calls,
            "sales_available": int(y_act.sum()),
        }

        # Floors.
        p = frozen.predict_proba(X_act)[:, 1]
        row["sales_frozen"] = mt.top_k_capture(y_act, p, CAPACITY_K)["sales_captured"]
        row["auc_frozen"] = mt.ranking_scores(y_act, p)["auc"]
        row["sales_random"] = n_calls * y_act.mean()

        for pol, window in POLICIES.items():
            sub = hist if window is None else hist[hist["period"] >= months[max(0, i - window)]]
            row[f"rows_{pol}"] = len(sub)
            if sub["target"].sum() < MIN_TRAIN_SALES:
                for name in ARCHITECTURES:
                    row[f"sales_{name}_{pol}"] = np.nan
                    row[f"auc_{name}_{pol}"] = np.nan
                continue
            X_h, y_h = ft.build(sub, levels), sub["target"].to_numpy()
            for name in ARCHITECTURES:
                p = md.build(name).fit(X_h, y_h).predict_proba(X_act)[:, 1]
                row[f"sales_{name}_{pol}"] = mt.top_k_capture(
                    y_act, p, CAPACITY_K
                )["sales_captured"]
                row[f"auc_{name}_{pol}"] = mt.ranking_scores(y_act, p)["auc"]

        rows.append(row)
        print(f"  {m}  {len(act):>5} customers  {n_calls:>4} calls  "
              f"{int(y_act.sum()):>4} available", flush=True)

    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Monthly race, same number of calls for every contender", flush=True)
    df = run()
    df.to_csv(OUT / "sales_race.csv", index=False)

    total_av = int(df["sales_available"].sum())
    print(f"\nCalls made by each contender: {int(df['calls'].sum()):,}")
    print(f"Sales available:              {total_av:,}\n")

    board = []
    for name in ARCHITECTURES:
        for pol in POLICIES:
            s = df[f"sales_{name}_{pol}"].sum()
            board.append((f"{name} · {pol}", s, s / total_av))
    for name, col in [("frozen 2008", "sales_frozen"), ("random dialling", "sales_random")]:
        s = df[col].sum()
        board.append((name, s, s / total_av))

    for name, s, share in sorted(board, key=lambda t: -t[1]):
        print(f"  {name:28s} {s:>7,.0f} sales   {share:.1%}")

    print("\nBy policy, averaged over the three architectures")
    for pol in POLICIES:
        s = sum(df[f"sales_{a}_{pol}"].sum() for a in ARCHITECTURES) / len(ARCHITECTURES)
        print(f"  {pol:12s} {s:>8,.0f} sales   last training run: "
              f"{int(df[f'rows_{pol}'].iloc[-1]):,} rows")


if __name__ == "__main__":
    main()
