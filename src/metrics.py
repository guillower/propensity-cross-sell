"""Metrics for a propensity model.

Discrimination (AUC), probabilistic quality (log loss, Brier) and the business
metrics that actually decide whether the model is useful: lift by decile and
cumulative capture when only the top k% of the portfolio can be contacted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def ranking_scores(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """AUC, log loss and Brier score."""
    return {
        "auc": roc_auc_score(y_true, y_score),
        "logloss": log_loss(y_true, y_score, labels=[0, 1]),
        "brier": brier_score_loss(y_true, y_score),
        "base_rate": float(np.mean(y_true)),
        "n": int(len(y_true)),
    }


def lift_table(y_true: np.ndarray, y_score: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Lift by score decile, from the most to the least propense.

    Columns:
      decile, n, sales, rate, lift (decile rate / base rate),
      cum_capture (% of all sales accumulated up to that decile).
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "score": np.asarray(y_score)})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)

    # Deciles by position, not by value: an even split even when scores tie.
    df["decile"] = (np.arange(len(df)) * bins // len(df)) + 1

    g = df.groupby("decile").agg(n=("y", "size"), sales=("y", "sum"))
    g["rate"] = g["sales"] / g["n"]
    g["lift"] = g["rate"] / df["y"].mean()
    g["cum_capture"] = g["sales"].cumsum() / df["y"].sum()
    g["cum_pct_portfolio"] = g["n"].cumsum() / len(df)
    return g.reset_index()


def top_k_capture(y_true: np.ndarray, y_score: np.ndarray, k: float) -> dict[str, float]:
    """What happens if only the top k% of the portfolio is contacted (k in 0-1).

    This is the real operational question: the sales team has capacity for X
    calls a month, not for all of them.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    n_to_contact = max(1, int(round(k * n)))

    order = np.argsort(-y_score, kind="mergesort")
    sel = y_true[order[:n_to_contact]]

    base_rate = y_true.mean()
    sel_rate = sel.mean()
    return {
        "k": k,
        "n_contacted": n_to_contact,
        "sales_captured": int(sel.sum()),
        "total_sales": int(y_true.sum()),
        "capture": float(sel.sum() / max(1, y_true.sum())),
        "rate_in_selection": float(sel_rate),
        "base_rate": float(base_rate),
        "lift": float(sel_rate / base_rate) if base_rate > 0 else float("nan"),
    }
