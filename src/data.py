"""Dataset loading and reconstruction of the time axis.

Dataset: Bank Marketing (UCI, Moro et al. 2014). Telephone campaigns run by a
Portuguese bank between May 2008 and November 2010. 41,188 contacts,
20 variables.

The CSV carries no date: only `month` and `day_of_week` as text. The rows are
in chronological order, so the year is reconstructed by detecting the points
where the month number goes backwards (dec -> jan). Without a time axis there
is no backtest, no drift and no retraining: everything else rests on this step.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# GitHub mirror of the bank-additional-full.csv file from UCI. The UCI host is
# unreachable from some environments; the contents are identical.
DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv"

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "bank-additional-full.csv"

MONTH_NUM = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

START_YEAR = 2008  # the campaign starts in May 2008


def download(force: bool = False) -> Path:
    """Fetch the CSV into data/ unless it is already there."""
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists() and not force:
        return RAW_PATH
    urllib.request.urlretrieve(DATA_URL, RAW_PATH)
    return RAW_PATH


def _add_period(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct year and monthly period from the row order.

    Walks the months in order and adds a year every time the month number
    drops below the previous one.
    """
    months = df["month"].str.lower().map(MONTH_NUM).to_numpy()
    if np.isnan(months).any():
        raise ValueError("Some values of 'month' are not recognised")

    years = np.empty(len(months), dtype=int)
    year = START_YEAR
    prev = months[0]
    for i, m in enumerate(months):
        if m < prev:          # dec -> jan: the year rolled over
            year += 1
        years[i] = year
        prev = m

    out = df.copy()
    out["year"] = years
    out["month_num"] = months
    out["period"] = pd.PeriodIndex.from_fields(
        year=out["year"], month=out["month_num"], freq="M"
    ).astype(str)
    return out


def load(force_download: bool = False) -> pd.DataFrame:
    """Return the dataset with a binary target and a `period` column (YYYY-MM)."""
    path = download(force=force_download)
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:                       # in case the mirror uses commas
        df = pd.read_csv(path)

    df.columns = [c.strip().replace(".", "_") for c in df.columns]
    df = _add_period(df)
    df["target"] = (df["y"].str.strip().str.lower() == "yes").astype(int)
    return df.drop(columns=["y"])


if __name__ == "__main__":
    d = load()
    print(f"rows: {len(d):,}  columns: {d.shape[1]}")
    print(f"overall conversion rate: {d['target'].mean():.2%}")
    print()
    print(d.groupby("period").agg(n=("target", "size"), rate=("target", "mean")))
