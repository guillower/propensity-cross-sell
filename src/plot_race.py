"""Figures for the monthly race.

09  leaderboard: total sales won by every contender over the whole period
10  cumulative sales month by month, for the contenders worth tracking
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plots import AQUA, BLUE, GRID, ORANGE, TXT, TXT2, _clean  # noqa: E402
from sales_race import ARCHITECTURES, POLICIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"

GREY = "#9a9a9a"
DARK = "#4a4a4a"

POLICY_COLOUR = {"expanding": BLUE, "rolling12": AQUA, "rolling6": ORANGE}
NICE = {
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
    "expanding": "all months",
    "rolling12": "last 12 months",
    "rolling6": "last 6 months",
}


def leaderboard(df: pd.DataFrame) -> None:
    rows = []
    for arch in ARCHITECTURES:
        for pol in POLICIES:
            rows.append((f"{NICE[arch]} · {NICE[pol]}",
                         df[f"sales_{arch}_{pol}"].sum(), POLICY_COLOUR[pol]))
    rows.append(("Frozen 2008 model · never retrained", df["sales_frozen"].sum(), DARK))
    rows.append(("No model at all · calling at random", df["sales_random"].sum(), GREY))
    rows.sort(key=lambda t: t[1])

    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.68)
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 9, yi, f"{v:,.0f}", va="center", fontsize=9, color=TXT)

    ax.set_yticks(y, [r[0] for r in rows], fontsize=9)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.12)
    ax.set_xlabel("sales won over 19 months, with 2,969 calls each")
    ax.set_title("Same calls, different pickers", loc="left", pad=26)
    ax.text(0, 1.05,
            "Every contender was handed the same number of calls in every month. "
            "The only difference is who it chose to ring.",
            transform=ax.transAxes, ha="left", fontsize=8.5, color=TXT2)
    _clean(ax, y_grid=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "09_leaderboard.png")
    plt.close(fig)


def cumulative(df: pd.DataFrame) -> None:
    x = np.arange(len(df))
    # Four lines only: the winner, the leanest policy that keeps up, and the
    # two floors. Nine lines on one chart would be unreadable and the other
    # five sit inside the gap between these.
    series = [
        ("sales_logistic_expanding", BLUE, "Logistic · all months", "-"),
        ("sales_random_forest_rolling12", AQUA, "Random forest · last 12 months", "--"),
        ("sales_frozen", DARK, "Frozen 2008 model", ":"),
        ("sales_random", GREY, "Calling at random", ":"),
    ]

    fig, ax = plt.subplots(figsize=(10, 5.4))
    ends = []
    for col, colour, label, ls in series:
        cum = df[col].cumsum()
        ax.plot(x, cum, color=colour, linewidth=2.1, linestyle=ls)
        ends.append((cum.iloc[-1], label, colour))

    ends.sort(reverse=True)
    last = None
    for value, label, colour in ends:
        y = value
        if last is not None and last - y < 42:
            y = last - 42
        ax.text(x[-1] + 0.3, y, f"{label} · {value:,.0f}",
                fontsize=9, color=colour, va="center")
        last = y

    ax.set_xticks(x, [m[2:] for m in df["month"]], rotation=45, ha="right")
    ax.set_xlim(-0.4, len(df) + 7.5)
    ax.set_ylabel("sales won, cumulative")
    ax.set_title("Retraining pulls ahead by mid-2009 and never gives it back",
                 loc="left", pad=26)
    ax.text(0, 1.05,
            f"{int(df['calls'].sum()):,} calls each, over {len(df)} months, out of "
            f"{int(df['sales_available'].sum()):,} sales available.",
            transform=ax.transAxes, ha="left", fontsize=8.5, color=TXT2)
    _clean(ax)
    fig.savefig(FIG / "10_cumulative_sales.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(REP / "sales_race.csv")
    leaderboard(df)
    cumulative(df)
    print("Written 09_leaderboard.png and 10_cumulative_sales.png")


if __name__ == "__main__":
    main()
