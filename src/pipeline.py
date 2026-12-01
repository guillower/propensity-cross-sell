"""Full pipeline: initial model, quarterly backtest and retraining.

What runs here:

1. An initial model trained on 2008Q2-2008Q4 and evaluated out of sample.
   Logistic baseline against the chosen architecture: AUC, log loss, lift and
   capture in the top 22% of the portfolio.

2. A quarter-by-quarter backtest over 2009Q1-2010Q4, comparing three policies:
      - frozen:    the initial model, untouched, with the 2008 threshold.
      - expanding: retrained before each quarter on everything that came
                   before it, with the threshold recalculated on that quarter.
      - rolling:   retrained the same way but keeping only the last N
                   quarters, to test whether dropping stale data helps.
   Feature drift and score drift are measured in every quarter.

Outputs in reports/: backtest.csv, initial_lift.csv, feature_drift.csv,
importances.csv and metrics.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drift as dr
import features as ft
import metrics as mt
import model as md
import thresholds as th
from data import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"

# --- Business parameters ----------------------------------------------------
# Sales team capacity: the top 22% of the portfolio gets contacted.
CAPACITY_K = 0.22
# Economics of a call. The expected-value threshold is cost / margin = 0.10.
CONTACT_COST = 5.0
SALE_MARGIN = 50.0

TRAIN_QUARTERS = ["2008Q2", "2008Q3", "2008Q4"]
LEVELS: dict[str, list] = {}

# Quarters kept by the rolling-window policy. It tests the hypothesis that old
# data gets in the way: see "Expanding or rolling window" in the README.
ROLLING_WINDOW_Q = 4


def _quarter(df: pd.DataFrame) -> pd.Series:
    return pd.PeriodIndex(df["period"], freq="M").asfreq("Q").astype(str)


def initial_model(df: pd.DataFrame) -> dict:
    """Train on 2008 and evaluate out of sample across all of 2009-2010."""
    tr = df[df["q"].isin(TRAIN_QUARTERS)]
    te = df[~df["q"].isin(TRAIN_QUARTERS)]

    X_tr, y_tr = ft.build(tr, LEVELS), tr["target"].to_numpy()
    X_te, y_te = ft.build(te, LEVELS), te["target"].to_numpy()

    results = {}
    models = {}
    for name in ["logistic", md.DEFAULT]:
        model, p = md.fit_predict(md.build(name), X_tr, y_tr, X_te)
        results[name] = mt.ranking_scores(y_te, p)
        results[name]["top22"] = mt.top_k_capture(y_te, p, CAPACITY_K)
        models[name] = (model, p)

    chosen, p_chosen = models[md.DEFAULT]
    lift = mt.lift_table(y_te, p_chosen)
    lift.to_csv(OUT / "initial_lift.csv", index=False)

    imp = md.permutation_importance_auc(
        chosen,
        X_te.sample(6000, random_state=md.SEED),
        te["target"].sample(6000, random_state=md.SEED).to_numpy(),
    )
    imp.to_csv(OUT / "importances.csv", index=False)

    # Feature drift between the training period and everything after it.
    rep = dr.feature_report(X_tr, X_te, ft.CATEGORICAL)
    rep.to_csv(OUT / "feature_drift.csv", index=False)

    return {"metrics": results, "lift": lift, "importances": imp, "drift": rep}


def backtest(df: pd.DataFrame) -> pd.DataFrame:
    """Quarter by quarter: frozen, expanding window and rolling window."""
    quarters = sorted(df["q"].unique())
    test_quarters = [q for q in quarters if q not in TRAIN_QUARTERS]

    base = df[df["q"].isin(TRAIN_QUARTERS)]
    X_base, y_base = ft.build(base, LEVELS), base["target"].to_numpy()

    frozen = md.build(md.DEFAULT).fit(X_base, y_base)
    base_scores = frozen.predict_proba(X_base)[:, 1]
    fixed_threshold = th.by_capacity(base_scores, CAPACITY_K)

    rows = []
    for q in test_quarters:
        act = df[df["q"] == q]
        X_act, y_act = ft.build(act, LEVELS), act["target"].to_numpy()

        # --- frozen policy: 2008 model, 2008 threshold ----------------------
        p_frozen = frozen.predict_proba(X_act)[:, 1]
        # What leaving the threshold alone costs: it no longer selects 22%.
        eco_fixed = th.expected_profit(
            y_act, p_frozen, fixed_threshold, CONTACT_COST, SALE_MARGIN
        )

        # --- expanding policy: everything before q, threshold recalculated --
        hist = df[df["q"] < q]
        X_h, y_h = ft.build(hist, LEVELS), hist["target"].to_numpy()
        expanding = md.build(md.DEFAULT).fit(X_h, y_h)
        p_exp = expanding.predict_proba(X_act)[:, 1]
        new_threshold = th.by_capacity(p_exp, CAPACITY_K)

        # --- rolling policy: only the last N quarters -----------------------
        # The hypothesis under test: if the 2008 portfolio no longer exists,
        # training on it should hurt, and dropping it should help.
        i = quarters.index(q)
        cutoff = quarters[max(0, i - ROLLING_WINDOW_Q)]
        rolling_df = hist[hist["q"] >= cutoff]
        p_roll = (
            md.build(md.DEFAULT)
            .fit(ft.build(rolling_df, LEVELS), rolling_df["target"].to_numpy())
            .predict_proba(X_act)[:, 1]
        )

        # --- fair comparison: identical call budget -------------------------
        # All three policies contact 22% of the portfolio; what changes is WHO
        # they pick. Without equalising the budget the fixed threshold "wins"
        # purely by calling more people, which is not an available option.
        frozen_cap_threshold = th.by_capacity(p_frozen, CAPACITY_K)
        eco_frozen = th.expected_profit(
            y_act, p_frozen, frozen_cap_threshold, CONTACT_COST, SALE_MARGIN
        )
        eco_exp = th.expected_profit(
            y_act, p_exp, new_threshold, CONTACT_COST, SALE_MARGIN
        )

        # --- drift ----------------------------------------------------------
        sd = dr.score_drift(base_scores, p_frozen)
        rep = dr.feature_report(X_base, X_act, ft.CATEGORICAL)
        psi_max = float(rep["psi"].max())

        m_frozen = mt.ranking_scores(y_act, p_frozen)
        m_exp = mt.ranking_scores(y_act, p_exp)
        m_roll = mt.ranking_scores(y_act, p_roll)

        rows.append({
            "quarter": q,
            "n": len(act),
            "base_rate": m_frozen["base_rate"],
            "n_train_expanding": len(hist),
            "n_train_rolling": len(rolling_df),
            # discrimination
            "auc_frozen": m_frozen["auc"],
            "auc_expanding": m_exp["auc"],
            "auc_rolling": m_roll["auc"],
            "logloss_frozen": m_frozen["logloss"],
            "logloss_expanding": m_exp["logloss"],
            # capture in the top 22%
            "capture22_frozen": mt.top_k_capture(y_act, p_frozen, CAPACITY_K)["capture"],
            "capture22_expanding": mt.top_k_capture(y_act, p_exp, CAPACITY_K)["capture"],
            "capture22_rolling": mt.top_k_capture(y_act, p_roll, CAPACITY_K)["capture"],
            "lift22_expanding": mt.top_k_capture(y_act, p_exp, CAPACITY_K)["lift"],
            # thresholds and economics
            "fixed_threshold": fixed_threshold,
            "recalculated_threshold": new_threshold,
            # How much of the portfolio each threshold selects. The fixed one
            # drifts away from 22% because the score distribution is no longer
            # the one from 2008.
            "pct_portfolio_fixed_threshold": eco_fixed["pct_portfolio"],
            "pct_portfolio_recalc_threshold": eco_exp["pct_portfolio"],
            "profit_fixed_threshold": eco_fixed["profit"],
            # Profit at EQUAL budget (22% under both policies).
            "profit_frozen": eco_frozen["profit"],
            "profit_expanding": eco_exp["profit"],
            # drift
            "psi_score": sd["psi_score"],
            "psi_status": sd["status"],
            "psi_feature_max": psi_max,
            "most_shifted_feature": rep.iloc[0]["variable"],
        })
        print(f"  {q}: n={len(act):>5}  rate={m_frozen['base_rate']:.1%}  "
              f"AUC frozen={m_frozen['auc']:.3f} exp={m_exp['auc']:.3f} "
              f"roll={m_roll['auc']:.3f}({len(rolling_df):,})  PSI={sd['psi_score']:.2f}")

    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    df["q"] = _quarter(df)
    global LEVELS
    LEVELS = ft.levels_from(df)

    print("Initial model (train 2008Q2-Q4, test 2009-2010)")
    ini = initial_model(df)
    for name, m in ini["metrics"].items():
        print(f"  {name:14s} AUC={m['auc']:.4f}  logloss={m['logloss']:.4f}  "
              f"capture top22%={m['top22']['capture']:.1%}  lift={m['top22']['lift']:.2f}")

    print("\nQuarterly backtest")
    bt = backtest(df)
    bt.to_csv(OUT / "backtest.csv", index=False)

    summary = {
        "dataset": {
            "rows": int(len(df)),
            "customers_per_quarter": bt["n"].tolist(),
            "overall_conversion_rate": float(df["target"].mean()),
            "period": f"{df['period'].min()} to {df['period'].max()}",
        },
        "parameters": {
            "capacity_top_k": CAPACITY_K,
            "contact_cost": CONTACT_COST,
            "sale_margin": SALE_MARGIN,
            "expected_value_threshold": th.by_expected_value(CONTACT_COST, SALE_MARGIN),
            "rolling_window_quarters": ROLLING_WINDOW_Q,
        },
        "initial_model": {
            k: {kk: vv for kk, vv in v.items() if kk != "top22"} | {"top22": v["top22"]}
            for k, v in ini["metrics"].items()
        },
        "backtest": {
            "mean_auc_frozen": float(bt["auc_frozen"].mean()),
            "mean_auc_expanding": float(bt["auc_expanding"].mean()),
            "mean_auc_rolling": float(bt["auc_rolling"].mean()),
            "mean_capture_frozen": float(bt["capture22_frozen"].mean()),
            "mean_capture_expanding": float(bt["capture22_expanding"].mean()),
            "mean_capture_rolling": float(bt["capture22_rolling"].mean()),
            "last_train_rows_expanding": int(bt["n_train_expanding"].iloc[-1]),
            "last_train_rows_rolling": int(bt["n_train_rolling"].iloc[-1]),
            "total_profit_frozen": float(bt["profit_frozen"].sum()),
            "total_profit_expanding": float(bt["profit_expanding"].sum()),
            "quarters_with_psi_in_review": int((bt["psi_score"] >= dr.PSI_REVIEW).sum()),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))

    b = summary["backtest"]
    print("\nSummary")
    print(f"  Mean AUC    frozen {b['mean_auc_frozen']:.4f}"
          f"   expanding {b['mean_auc_expanding']:.4f}"
          f"   rolling {b['mean_auc_rolling']:.4f}")
    print(f"  Capture     frozen {b['mean_capture_frozen']:.1%}"
          f"   expanding {b['mean_capture_expanding']:.1%}"
          f"   rolling {b['mean_capture_rolling']:.1%}")
    print(f"  Training rows in the last quarter: "
          f"expanding {b['last_train_rows_expanding']:,}"
          f"   rolling {b['last_train_rows_rolling']:,}")
    print(f"  Profit      frozen {b['total_profit_frozen']:>10,.0f}"
          f"   expanding {b['total_profit_expanding']:>10,.0f}")
    print(f"  Quarters with score PSI in the review band: "
          f"{b['quarters_with_psi_in_review']} of {len(bt)}")


if __name__ == "__main__":
    main()
