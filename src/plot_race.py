"""Figure for the monthly race: cumulative sales captured per model.

One line per model. Each point is the running total of sales that model would
have brought in, having made exactly the same number of calls as every other
model. The distance between the lines at the right edge is the whole answer.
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

from plots import BLUE, GRID, ORANGE, RED, TXT, TXT2, _clean  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"

AQUA = "#00b894"
PURPLE = "#8b5cf6"
GREY = "#8c8c8c"

# Colour and display name per model. Every line is also labelled directly at
# its end point, so identity never depends on colour alone.
STYLE = {
    "random_forest": (BLUE, "Random forest", "-"),
    "xgboost": (ORANGE, "XGBoost", "-"),
    "lightgbm": (AQUA, "LightGBM", "-"),
    "hist_gbm": (PURPLE, "HistGradientBoosting", "-"),
    "logistic": (GREY, "Logistic regression", "--"),
    "frozen": (RED, "Frozen 2008 model", ":"),
}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(REP / "sales_race.csv")
    x = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(10, 5.6))

    # Random dialling as the floor the whole exercise is measured against.
    rnd = df["sales_random"].cumsum()
    ax.plot(x, rnd, color=TXT2, linewidth=1.3, linestyle=(0, (1, 2)))
    ax.text(x[-1], rnd.iloc[-1] - 22, f"calling at random · {rnd.iloc[-1]:,.0f}",
            fontsize=8.5, color=TXT2, ha="right", va="top")

    ends = []
    for key, (colour, label, ls) in STYLE.items():
        col = f"sales_{key}"
        if col not in df:
            continue
        cum = df[col].cumsum()
        ax.plot(x, cum, color=colour, linewidth=2.1, linestyle=ls)
        ends.append((cum.iloc[-1], label, colour))

    # Direct labels at the right edge, nudged apart so they never overlap.
    ends.sort(reverse=True)
    last_y = None
    for value, label, colour in ends:
        y = value
        if last_y is not None and last_y - y < 34:
            y = last_y - 34
        ax.text(x[-1] + 0.25, y, f"{label} · {value:,.0f}",
                fontsize=9, color=colour, va="center")
        last_y = y

    ax.set_xticks(x, [m[2:] for m in df["month"]], rotation=45, ha="right")
    ax.set_xlim(-0.4, len(df) + 5.6)
    ax.set_ylabel("sales won, cumulative")
    ax.set_title("Same number of calls every month. Which model sells more?",
                 loc="left", pad=26)
    ax.text(0, 1.04,
            f"{int(df['calls'].sum()):,} calls made by each model over "
            f"{len(df)} months, out of {int(df['sales_available'].sum()):,} "
            f"sales that were there to win.",
            transform=ax.transAxes, ha="left", fontsize=8.5, color=TXT2)
    _clean(ax)
    fig.savefig(FIG / "09_sales_race.png")
    plt.close(fig)
    print(f"Written {FIG / '09_sales_race.png'}")


if __name__ == "__main__":
    main()
