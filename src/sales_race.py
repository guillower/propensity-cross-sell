"""Which model would have sold more?

The question this project is built around, stated the way a sales floor would
state it: hand every model the same month and the same number of calls, let each
one pick whoever it likes best, and count the sales that actually happened.

No hyperparameter search, no attempt to squeeze out the best possible model. The
point is the comparison between reasonable models under a realistic protocol.

Protocol, repeated for every month from March 2009 to November 2010:
  1. Train each architecture on everything strictly before that month.
  2. Score that month's customers.
  3. Take the same number of customers from the top of every model's ranking,
     set at 22% of that month's list.
  4. Count how many of them actually bought.

Step 3 is the part that makes the comparison fair, and the 22% is a comparison
device, not a logistics claim: the months range from 128 to 5,794 customers, so
the figure represents anywhere from 28 to 1,275 calls. What matters is that it is
the same number for every model within a month.

A frozen 2008 model runs alongside as a floor: not because anyone would deploy
that on purpose, but to price the cost of doing nothing.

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

# The architectures raced against each other. All retrained monthly on an
# expanding window, so the only thing that differs is the model itself.
ARCHITECTURES = ["logistic", "random_forest", "xgboost", "lightgbm", "hist_gbm"]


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

        row = {
            "month": m,
            "customers": len(act),
            "calls": n_calls,
            "sales_available": int(y_act.sum()),
        }

        # Floor: the 2008 model, never retrained.
        p = frozen.predict_proba(X_act)[:, 1]
        row["sales_frozen"] = mt.top_k_capture(y_act, p, CAPACITY_K)["sales_captured"]
        row["auc_frozen"] = mt.ranking_scores(y_act, p)["auc"]

        # Every architecture, retrained on all prior months.
        X_h, y_h = ft.build(hist, levels), hist["target"].to_numpy()
        for name in ARCHITECTURES:
            if y_h.sum() < MIN_TRAIN_SALES:
                row[f"sales_{name}"] = np.nan
                row[f"auc_{name}"] = np.nan
                continue
            p = md.build(name).fit(X_h, y_h).predict_proba(X_act)[:, 1]
            row[f"sales_{name}"] = mt.top_k_capture(y_act, p, CAPACITY_K)["sales_captured"]
            row[f"auc_{name}"] = mt.ranking_scores(y_act, p)["auc"]

        # What a random dialler would have got with the same number of calls.
        row["sales_random"] = n_calls * y_act.mean()

        rows.append(row)
        best = max(ARCHITECTURES, key=lambda k: row[f"sales_{k}"])
        print(f"  {m}  {len(act):>5} customers  {n_calls:>4} calls  "
              f"{int(y_act.sum()):>4} sales available  ->  best: {best} "
              f"({row[f'sales_{best}']})")

    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Monthly race, same number of calls for every model")
    df = run()
    df.to_csv(OUT / "sales_race.csv", index=False)

    print("\nTotals across the whole period")
    print(f"  calls made by each model : {int(df['calls'].sum()):,}")
    print(f"  sales available          : {int(df['sales_available'].sum()):,}")
    print()
    board = []
    for name in ARCHITECTURES + ["frozen", "random"]:
        s = df[f"sales_{name}"].sum()
        board.append((name, s, s / df["sales_available"].sum()))
    for name, s, share in sorted(board, key=lambda t: -t[1]):
        print(f"  {name:16s} {s:>7,.0f} sales   {share:.1%} of everything available")


if __name__ == "__main__":
    main()
