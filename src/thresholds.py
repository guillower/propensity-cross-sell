"""Setting and resetting the contact threshold.

A propensity model is not used with the textbook 0.5. The threshold comes from
one of two things:

1. Capacity: the sales team can make N calls a month. The threshold is the
   score of the customer sitting at position N in the ranking. This is the
   criterion that governs when the constraint is operational.

2. Expected value: contacting is worth it as long as the expected margin of
   the sale exceeds the cost of the call, that is while p * margin > cost.
   The theoretical threshold is cost / margin.

The point that matters is that the threshold is NOT constant over time. If the
base rate of the portfolio moves, the score that leaves 78% of customers out
moves with it. Hence the recalculation in every period.
"""

from __future__ import annotations

import numpy as np


def by_capacity(scores: np.ndarray, k: float) -> float:
    """Threshold that selects roughly the top k% of the portfolio (k in 0-1)."""
    if not 0 < k <= 1:
        raise ValueError("k must be between 0 and 1")
    return float(np.quantile(np.asarray(scores), 1 - k))


def by_expected_value(contact_cost: float, sale_margin: float) -> float:
    """Expected-value threshold: contact if p > cost / margin."""
    if sale_margin <= 0:
        raise ValueError("The margin must be positive")
    return float(contact_cost / sale_margin)


def expected_profit(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    contact_cost: float,
    sale_margin: float,
) -> dict[str, float]:
    """Economics of applying a threshold to a period that has already closed."""
    y_true = np.asarray(y_true)
    sel = np.asarray(scores) >= threshold

    contacted = int(sel.sum())
    sales = int(y_true[sel].sum())
    profit = sales * sale_margin - contacted * contact_cost

    return {
        "threshold": float(threshold),
        "contacted": contacted,
        "pct_portfolio": float(contacted / len(y_true)),
        "sales": sales,
        "missed_sales": int(y_true.sum() - sales),
        "profit": float(profit),
        "profit_per_contact": float(profit / contacted) if contacted else 0.0,
    }


def sweep(
    y_true: np.ndarray,
    scores: np.ndarray,
    contact_cost: float,
    sale_margin: float,
    grid: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Threshold sweep, to see where the observed economic optimum falls."""
    if grid is None:
        grid = np.quantile(np.asarray(scores), np.linspace(0.01, 0.99, 99))
    return [
        expected_profit(y_true, scores, t, contact_cost, sale_margin)
        for t in np.unique(grid)
    ]
