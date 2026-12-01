"""Model feature definitions.

One decision matters here: `duration` is excluded.

`duration` is the length of the call in seconds. It is only known AFTER the
call has happened, and a call lasting 0 seconds always ends in "no". It is
leakage: with it in the model the AUC climbs above 0.93 and the model is
useless, because in production the decision of who to call has to be made
BEFORE calling. The dataset's own authors warn about this.

Every other variable is available at the moment the portfolio is built:
customer attributes, history of previous campaigns, and the month's
macroeconomic indicators, which are published ahead of time.
"""

from __future__ import annotations

import pandas as pd

# Leakage: known only after the contact has taken place.
LEAKY = ["duration"]

# Helper columns from the time reconstruction; not features.
NOT_FEATURES = ["target", "period", "year", "month_num"]

CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]

NUMERIC = [
    "age", "campaign", "pdays", "previous",
    "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed",
]

FEATURES = CATEGORICAL + NUMERIC


def levels_from(df: pd.DataFrame) -> dict[str, list]:
    """Levels of each categorical, taken from the COMPLETE dataset.

    They have to be fixed once and reused for train and test. If each split
    infers its own categories they do not line up: the 2008 training block
    starts in May, so it never sees `month == 'apr'`, which does appear in
    2009-2010. Because `apr` is missing, every other month shifts position in
    the sorted category list and therefore receives a different internal code
    in train than in test. XGBoost raises an error; other models fail
    silently, which is worse.
    """
    return {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL}


def build(df: pd.DataFrame, levels: dict[str, list] | None = None) -> pd.DataFrame:
    """Return only the model columns, with categoricals properly typed.

    `levels` should come from `levels_from()` on the complete dataset.
    """
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in the dataframe: {missing}")

    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        cats = levels[c] if levels else sorted(X[c].dropna().unique().tolist())
        X[c] = pd.Categorical(X[c], categories=cats)
    return X


def categorical_mask() -> list[bool]:
    """Mask of categorical columns, in FEATURES order."""
    return [c in CATEGORICAL for c in FEATURES]
