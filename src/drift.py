"""Drift detection between the training period and the current one.

Three different things that are easily conflated:

- Feature drift: the distribution of the input variables changes. Measured
  with PSI (numeric and categorical) and KS (numeric).
- Score drift: the distribution of predicted propensity changes. This is the
  signal that breaks a fixed threshold, even when the model still ranks well.
- Target drift: the base rate changes. It only becomes visible with a lag,
  once the period's outcomes have closed.

PSI thresholds in common use across risk teams: <0.10 stable, 0.10-0.25 watch,
>0.25 review the model. These are industry conventions, not a formal test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_WATCH = 0.10
PSI_REVIEW = 0.25


def _psi_from_props(p_ref: np.ndarray, p_act: np.ndarray, eps: float = 1e-6) -> float:
    p_ref = np.clip(p_ref, eps, None)
    p_act = np.clip(p_act, eps, None)
    return float(np.sum((p_act - p_ref) * np.log(p_act / p_ref)))


def psi_numeric(ref: np.ndarray, act: np.ndarray, bins: int = 10) -> float:
    """PSI of a numeric variable, with cut points from the reference quantiles."""
    ref = np.asarray(ref, dtype=float)
    act = np.asarray(act, dtype=float)

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                        # near-constant variable
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    p_ref = np.histogram(ref, bins=edges)[0] / len(ref)
    p_act = np.histogram(act, bins=edges)[0] / len(act)
    return _psi_from_props(p_ref, p_act)


def psi_categorical(ref: pd.Series, act: pd.Series) -> float:
    """PSI of a categorical variable over the union of its categories."""
    cats = sorted(set(ref.dropna().unique()) | set(act.dropna().unique()))
    p_ref = ref.value_counts(normalize=True).reindex(cats).fillna(0).to_numpy()
    p_act = act.value_counts(normalize=True).reindex(cats).fillna(0).to_numpy()
    return _psi_from_props(p_ref, p_act)


def classify(psi: float) -> str:
    if psi < PSI_WATCH:
        return "stable"
    if psi < PSI_REVIEW:
        return "watch"
    return "review"


def feature_report(
    ref: pd.DataFrame, act: pd.DataFrame, categorical: list[str]
) -> pd.DataFrame:
    """PSI (and KS for numerics) variable by variable, sorted by PSI."""
    rows = []
    for col in ref.columns:
        if col in categorical:
            psi = psi_categorical(ref[col].astype(str), act[col].astype(str))
            ks = np.nan
        else:
            psi = psi_numeric(ref[col].to_numpy(), act[col].to_numpy())
            ks = float(ks_2samp(ref[col].to_numpy(), act[col].to_numpy()).statistic)
        rows.append({"variable": col, "psi": psi, "ks": ks, "status": classify(psi)})

    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def score_drift(ref_scores: np.ndarray, act_scores: np.ndarray) -> dict[str, float]:
    """Drift in the distribution of predicted scores."""
    psi = psi_numeric(ref_scores, act_scores)
    return {
        "psi_score": psi,
        "status": classify(psi),
        "ks_score": float(ks_2samp(ref_scores, act_scores).statistic),
        "mean_ref": float(np.mean(ref_scores)),
        "mean_act": float(np.mean(act_scores)),
    }
