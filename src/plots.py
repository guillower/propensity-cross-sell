"""Report figures.

Rules applied throughout:
- One axis per panel. Two quantities of different scale go into two stacked
  panels, never onto a dual axis.
- Fixed categorical palette (blue, orange, aqua), validated for colour-vision
  deficiency.
- Direct labels on the series, because orange and aqua fall short of 3:1
  contrast on white and colour alone cannot carry identity.
- Grid and axes in light grey, so they do not compete with the data.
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

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "font.size": 9,
    "text.color": TXT,
    "axes.labelcolor": TXT2,
    "axes.edgecolor": GRID,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "xtick.color": TXT2,
    "ytick.color": TXT2,
    "legend.frameon": False,
})


def _clean(ax, y_grid: bool = True) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    if y_grid:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def history(df: pd.DataFrame) -> None:
    """Volume and conversion rate per quarter, in two panels."""
    g = df.groupby("q").agg(n=("target", "size"), sales=("target", "sum"))
    g["rate"] = g["sales"] / g["n"]
    x = np.arange(len(g))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                 gridspec_kw={"hspace": 0.25})

    a1.bar(x, g["n"], color=BLUE, width=0.6)
    for xi, v in zip(x, g["n"]):
        a1.text(xi, v, f"{v:,}", ha="center", va="bottom", fontsize=7.5, color=TXT2)
    a1.set_title("Contacts per quarter")
    a1.set_ylabel("customers called")
    a1.set_ylim(0, g["n"].max() * 1.18)
    _clean(a1)

    a2.plot(x, g["rate"], color=ORANGE, linewidth=2, marker="o", markersize=5)
    for xi, v in zip(x, g["rate"]):
        a2.text(xi, v + 0.025, f"{v:.0%}", ha="center", fontsize=7.5, color=TXT2)
    a2.set_title("Conversion rate")
    a2.set_ylabel("sales / contacts")
    a2.set_ylim(0, g["rate"].max() * 1.3)
    a2.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    a2.set_xticks(x, g.index, rotation=45, ha="right")
    _clean(a2)

    fig.suptitle("The portfolio is not the same one over time", x=0.085,
                 ha="left", fontsize=12, fontweight="bold")
    fig.text(0.085, 0.925,
             "Conversion goes from under 4% to over 50%: any threshold set in 2008 "
             "is obsolete.", ha="left", fontsize=8.5, color=TXT2)
    fig.savefig(FIG / "01_history.png")
    plt.close(fig)


def model_comparison() -> None:
    """AUC of each architecture by validation scheme."""
    c = pd.read_csv(REP / "model_comparison.csv")
    piv = c.pivot(index="model", columns="validation", values="auc")
    piv = piv.sort_values("temporal", ascending=True)
    y = np.arange(len(piv))
    h = 0.38

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(y + h / 2, piv["random"], height=h, color=BLUE, label="Random split")
    ax.barh(y - h / 2, piv["temporal"], height=h, color=ORANGE, label="Temporal split")

    for yi, v in zip(y, piv["random"]):
        ax.text(v + 0.008, yi + h / 2, f"{v:.3f}", va="center", fontsize=7.5, color=TXT2)
    for yi, v in zip(y, piv["temporal"]):
        ax.text(v + 0.008, yi - h / 2, f"{v:.3f}", va="center", fontsize=7.5, color=TXT2)

    ax.axvline(0.5, color=RED, linewidth=1, linestyle=":", zorder=0)
    ax.text(0.505, len(piv) - 0.35, "chance", fontsize=7.5, color=RED)

    ax.set_yticks(y, piv.index)
    ax.set_xlim(0.4, 0.88)
    ax.set_xlabel("AUC")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    _clean(ax, y_grid=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    ax.set_title("The benchmark picks the winner", loc="left", pad=28)
    ax.text(0, 1.045,
            "Under a random split all seven tie. Out of time they separate and the "
            "ordering changes.",
            transform=ax.transAxes, ha="left", fontsize=8.5, color=TXT2)
    fig.savefig(FIG / "02_model_comparison.png")
    plt.close(fig)


def lift_chart() -> None:
    """Lift by decile and cumulative capture, in two panels."""
    lf = pd.read_csv(REP / "initial_lift.csv")
    x = np.arange(len(lf))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 6), sharex=True,
                                 gridspec_kw={"hspace": 0.25})

    a1.bar(x, lf["lift"], color=BLUE, width=0.62)
    for xi, v in zip(x, lf["lift"]):
        a1.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TXT2)
    a1.axhline(1, color=RED, linewidth=1, linestyle=":")
    a1.text(len(lf) - 0.4, 1.02, "no model", fontsize=7.5, color=RED, ha="right")
    a1.set_title("Lift by propensity decile")
    a1.set_ylabel("decile rate / base rate")
    a1.set_ylim(0, lf["lift"].max() * 1.2)
    _clean(a1)

    # The reference line is y = x by construction: call 20% of the list at
    # random and you collect 20% of the sales. Labelling it "random" rather
    # than "portfolio contacted" is what makes the panel readable; the shaded
    # gap between the two curves is the entire value of the model.
    a2.fill_between(x, lf["cum_pct_portfolio"], lf["cum_capture"],
                    color=ORANGE, alpha=0.13, zorder=0)
    a2.plot(x, lf["cum_capture"], color=ORANGE, linewidth=2, marker="o", markersize=5)
    a2.plot(x, lf["cum_pct_portfolio"], color=TXT2, linewidth=1.4, linestyle="--")
    a2.text(2.5, lf["cum_capture"].iloc[2] + 0.07, "calling in model order",
            fontsize=8.5, color=ORANGE, ha="center")
    a2.text(6.2, lf["cum_pct_portfolio"].iloc[6] - 0.11, "calling at random",
            fontsize=8.5, color=TXT2, ha="center")

    # Mark the operating point the whole project uses: the top 22%. It falls
    # between D2 and D3, so without this marker the headline figure of 37.5%
    # cannot be located anywhere on the chart. Position: a portfolio fraction
    # p sits at x = p*10 - 1, so 0.22 lands at x = 1.2.
    cap_k, cap_y = 0.22, 0.375
    cap_x = cap_k * 10 - 1
    a2.plot([cap_x], [cap_y], marker="D", markersize=7, color=RED, zorder=5)
    a2.vlines(cap_x, 0, cap_y, color=RED, linewidth=1, linestyle=":", zorder=1)
    a2.annotate(
        f"team capacity: call the top {cap_k:.0%}\nand you collect {cap_y:.1%} "
        f"of all the sales",
        xy=(cap_x, cap_y), xytext=(cap_x + 0.45, 0.12),
        fontsize=8.5, color=TXT, ha="left",
        arrowprops=dict(arrowstyle="-", color=RED, linewidth=0.9,
                        shrinkA=0, shrinkB=5),
    )

    a2.set_title("Share of all sales collected, calling the deciles in order")
    a2.set_ylabel("cumulative % of sales")
    a2.set_ylim(0, 1.08)
    a2.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    a2.set_xticks(x, [f"D{i}" for i in lf["decile"]])
    _clean(a2)

    fig.suptitle("Model lift out of time", x=0.085, ha="left",
                 fontsize=12, fontweight="bold")
    fig.savefig(FIG / "03_lift_chart.png")
    plt.close(fig)


def backtest_auc(bt: pd.DataFrame) -> None:
    """AUC quarter by quarter: frozen model against retrained."""
    x = np.arange(len(bt))
    fig, ax = plt.subplots(figsize=(9, 4.4))

    ax.plot(x, bt["auc_frozen"], color=ORANGE, linewidth=2, marker="o", markersize=5)
    ax.plot(x, bt["auc_expanding"], color=BLUE, linewidth=2, marker="o", markersize=5)
    ax.axhline(0.5, color=RED, linewidth=1, linestyle=":", zorder=0)
    ax.text(3.5, 0.505, "chance", fontsize=7.5, color=RED, ha="center")

    # Direct labels where the two series have already separated.
    ax.text(4, bt["auc_expanding"].iloc[4] + 0.05, "retrained every quarter",
            color=BLUE, fontsize=8.5, ha="center")
    ax.text(3, bt["auc_frozen"].iloc[3] - 0.05, "frozen model",
            color=ORANGE, fontsize=8.5, ha="center")
    # Only the last point carries a value. In 2009Q1 the two series coincide
    # (there is no new history to retrain on yet).
    i = len(bt) - 1
    ax.text(x[i], bt["auc_expanding"].iloc[i] + 0.025,
            f"{bt['auc_expanding'].iloc[i]:.2f}", ha="center", fontsize=8, color=TXT2)
    ax.text(x[i], bt["auc_frozen"].iloc[i] - 0.04,
            f"{bt['auc_frozen'].iloc[i]:.2f}", ha="center", fontsize=8, color=TXT2)

    ax.set_xticks(x, bt["quarter"], rotation=45, ha="right")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.38, 0.86)
    ax.set_title("A model that is never retrained stops discriminating")
    _clean(ax)
    fig.savefig(FIG / "04_backtest_auc.png")
    plt.close(fig)


def windows(bt: pd.DataFrame) -> None:
    """Expanding against rolling: same AUC, far less data."""
    x = np.arange(len(bt))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                 gridspec_kw={"hspace": 0.3, "height_ratios": [2, 1]})

    # The two series overlap almost everywhere, so a direct label on the line
    # would be unreadable: a legend goes in the empty space at the top.
    a1.plot(x, bt["auc_expanding"], color=BLUE, linewidth=2, marker="o",
            markersize=5, label="expanding window (all history)")
    a1.plot(x, bt["auc_rolling"], color=AQUA, linewidth=2, marker="o",
            markersize=5, linestyle="--", label="rolling window (4 quarters)")
    a1.set_ylabel("AUC")
    a1.set_ylim(0.48, 0.88)
    a1.legend(loc="upper left", fontsize=8.5)
    a1.set_title("Dropping the old data changes nothing")
    _clean(a1)

    # Log scale: the two training sizes separate by a factor of fifteen.
    a2.plot(x, bt["n_train_expanding"], color=BLUE, linewidth=2, marker="o", markersize=4)
    a2.plot(x, bt["n_train_rolling"], color=AQUA, linewidth=2, marker="o",
            markersize=4, linestyle="--")
    i = len(bt) - 1
    a2.text(x[i], bt["n_train_expanding"].iloc[i] * 1.35,
            f"{bt['n_train_expanding'].iloc[i]:,}", ha="right", fontsize=8, color=BLUE)
    a2.text(x[i], bt["n_train_rolling"].iloc[i] * 1.4,
            f"{bt['n_train_rolling'].iloc[i]:,}", ha="right", fontsize=8, color=AQUA)
    a2.set_yscale("log")
    a2.set_ylabel("training rows")
    a2.set_ylim(1500, 90000)
    a2.set_yticks([2000, 10000, 40000], ["2,000", "10,000", "40,000"])
    # No minor ticks: on a log axis matplotlib labels 3x10^3, 6x10^4 and so on,
    # which competes with the three reference lines that actually matter.
    a2.minorticks_off()
    a2.set_xticks(x, bt["quarter"], rotation=45, ha="right")
    _clean(a2)

    fig.savefig(FIG / "08_windows.png")
    plt.close(fig)


def threshold_capacity(bt: pd.DataFrame) -> None:
    """Share of the portfolio selected by a fixed versus a recalculated threshold."""
    x = np.arange(len(bt))
    fig, ax = plt.subplots(figsize=(9, 4.4))

    ax.plot(x, bt["pct_portfolio_fixed_threshold"], color=ORANGE, linewidth=2,
            marker="o", markersize=5)
    ax.plot(x, bt["pct_portfolio_recalc_threshold"], color=BLUE, linewidth=2,
            marker="o", markersize=5)
    ax.axhline(0.22, color=TXT2, linewidth=1, linestyle=":", zorder=0)
    ax.text(len(bt) - 0.5, 0.235, "team capacity: 22%", fontsize=7.5,
            color=TXT2, ha="right")

    fixed = bt["pct_portfolio_fixed_threshold"]
    for i in (int(fixed.idxmin()), int(fixed.idxmax())):
        ax.text(x[i], fixed.iloc[i] + 0.03, f"{fixed.iloc[i]:.0%}",
                ha="center", fontsize=8, color=TXT2)
    ax.text(2.2, 0.47, "2008 fixed threshold", color=ORANGE, fontsize=8.5)
    ax.text(1, bt["pct_portfolio_recalc_threshold"].iloc[1] - 0.07,
            "threshold recalculated each quarter", color=BLUE, fontsize=8.5)

    ax.set_xticks(x, bt["quarter"], rotation=45, ha="right")
    ax.set_ylabel("% of the portfolio contacted")
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("A fixed threshold blows through the call budget")
    _clean(ax)
    fig.savefig(FIG / "05_threshold_capacity.png")
    plt.close(fig)


def drift(bt: pd.DataFrame) -> None:
    """PSI of the score distribution against the training period."""
    x = np.arange(len(bt))
    fig, ax = plt.subplots(figsize=(9, 4.2))

    # Log scale: the reference thresholds (0.10 and 0.25) and the observed
    # values (up to 8.7) are two orders of magnitude apart. On a linear scale
    # the threshold lines sit flat against the axis. Hence a stem marker
    # rather than a bar: a bar on a log scale misleads.
    base = 0.05
    ax.vlines(x, base, bt["psi_score"], color=BLUE, linewidth=1.5)
    ax.scatter(x, bt["psi_score"], color=BLUE, s=52, zorder=3)
    for xi, v in zip(x, bt["psi_score"]):
        ax.text(xi, v * 1.18, f"{v:.1f}", ha="center", fontsize=8, color=TXT2)

    for value, label, colour in [(0.10, "watch  > 0.10", TXT2), (0.25, "review  > 0.25", RED)]:
        ax.axhline(value, color=colour, linewidth=1, linestyle=":", zorder=0)
        ax.text(-0.45, value * 1.12, label, fontsize=7.5, color=colour, ha="left")

    ax.set_yscale("log")
    ax.set_xticks(x, bt["quarter"], rotation=45, ha="right")
    ax.set_xlim(-0.6, len(bt) - 0.4)
    ax.set_ylabel("score PSI (log scale)")
    ax.set_ylim(base, bt["psi_score"].max() * 2.6)
    ax.set_yticks([0.1, 0.25, 1, 3, 10], ["0.10", "0.25", "1", "3", "10"])
    ax.set_title("Score drift against the training period", loc="left", pad=26)
    _clean(ax)

    ax.text(0, 1.045,
            "All 8 quarters land in the review band. Drift shows up without waiting "
            "for the sales results.",
            transform=ax.transAxes, ha="left", fontsize=8.5, color=TXT2)
    fig.savefig(FIG / "06_drift.png")
    plt.close(fig)


def importances() -> None:
    """Permutation importance, measured as a drop in AUC."""
    imp = pd.read_csv(REP / "importances.csv").head(12).iloc[::-1]
    y = np.arange(len(imp))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(y, imp["auc_drop"], color=BLUE, height=0.62)
    for yi, v in zip(y, imp["auc_drop"]):
        ax.text(v + imp["auc_drop"].max() * 0.015, yi, f"{v:.3f}",
                va="center", fontsize=7.5, color=TXT2)

    ax.set_yticks(y, imp["variable"])
    ax.set_xlabel("AUC drop when the variable is permuted")
    ax.set_title("Variables holding the model up")
    _clean(ax, y_grid=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "07_importances.png")
    plt.close(fig)


def main() -> None:
    from data import load
    FIG.mkdir(parents=True, exist_ok=True)

    df = load()
    df["q"] = pd.PeriodIndex(df["period"], freq="M").asfreq("Q").astype(str)
    bt = pd.read_csv(REP / "backtest.csv")

    history(df)
    model_comparison()
    lift_chart()
    backtest_auc(bt)
    windows(bt)
    threshold_capacity(bt)
    drift(bt)
    importances()
    print(f"Figures written to {FIG}")
    for p in sorted(FIG.glob("*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
