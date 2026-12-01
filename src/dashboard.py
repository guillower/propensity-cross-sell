"""Generates docs/index.html: the side-by-side model card.

The format of a production model card: a time series with the training windows
marked, the two configurations set against each other with their window and
dataset, the variables that go in, the architecture and the measured result.

All the SVG is drawn by hand, with no charting library: the HTML ends up as a
single dependency-free file that GitHub Pages can serve.

Inputs:  reports/backtest.csv, reports/metrics.json, the dataset
Output:  docs/index.html
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import features as ft
from data import load

ROOT = SRC.parent
REP = ROOT / "reports"
DOCS = ROOT / "docs"

# --- Palette ----------------------------------------------------------------
# Validated for colour-vision deficiency. The crimson/green pair sits at
# dE 8.0 (deutan), which is the admissible floor: hence every element also
# carries a text label, and identity never rests on colour alone.
CRIMSON = "#b4342c"   # frozen model
GREEN = "#0b7a5e"     # retrained model
OLIVE = "#94811a"     # conversion-rate series
INK = "#1c1b18"
INK2 = "#6b6760"
LINE = "#e3dfd8"
PAPER = "#f7f5f1"

# --- Chart geometry ---------------------------------------------------------
W, H = 1040, 300          # main panel
H2 = 96                   # volume panel
PAD = {"t": 34, "r": 18, "b": 26, "l": 46}

MARK_TRAIN_START = "2008-05"
MARK_TRAIN_END = "2008-12"
MARK_BACKTEST = "2009-03"

# Below this monthly volume the observed rate is too noisy to read as signal:
# those months are drawn with a hollow marker.
NOISE_VOLUME = 300


def n_(x) -> str:
    return f"{x:,.0f}"


def pct(x, d: int = 0) -> str:
    return f"{x * 100:.{d}f}%"


def dec(x, d: int = 3) -> str:
    return f"{x:.{d}f}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def monthly_series() -> pd.DataFrame:
    d = load()
    g = (
        d.groupby("period")
        .agg(n=("target", "size"), sales=("target", "sum"))
        .reset_index()
    )
    g["rate"] = g["sales"] / g["n"]
    g["t"] = pd.PeriodIndex(g["period"], freq="M")
    return g.sort_values("t").reset_index(drop=True)


def summary() -> dict:
    bt = pd.read_csv(REP / "backtest.csv")
    met = json.loads((REP / "metrics.json").read_text())

    total_sales = bt["n"] * bt["base_rate"]
    s_frozen = int((bt["capture22_frozen"] * total_sales).round().sum())
    s_retrained = int((bt["capture22_expanding"] * total_sales).round().sum())

    return {
        "bt": bt,
        "met": met,
        "total_sales": int(total_sales.round().sum()),
        "sales_frozen": s_frozen,
        "sales_retrained": s_retrained,
        "difference": s_retrained - s_frozen,
        "contacts": int((bt["n"] * 0.22).round().sum()),
        "auc_frozen": met["backtest"]["mean_auc_frozen"],
        "auc_retrained": met["backtest"]["mean_auc_expanding"],
        "train_fixed": int(bt["n_train_expanding"].iloc[0]),
        "train_final": int(bt["n_train_expanding"].iloc[-1]),
    }


# ---------------------------------------------------------------------------
# Main chart
# ---------------------------------------------------------------------------
def _scales(g: pd.DataFrame):
    t0, t1 = g["t"].iloc[0], g["t"].iloc[-1]
    span = (t1 - t0).n or 1
    width = W - PAD["l"] - PAD["r"]
    height = H - PAD["t"] - PAD["b"]
    ymax = 0.65

    def x(p) -> float:
        return PAD["l"] + ((p - t0).n / span) * width

    def y(v: float) -> float:
        return PAD["t"] + height - (v / ymax) * height

    return x, y, ymax, height


def chart(g: pd.DataFrame) -> str:
    x, y, ymax, height = _scales(g)
    out: list[str] = []

    for v in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        yy = y(v)
        out.append(
            f'<line x1="{PAD["l"]}" y1="{yy:.1f}" x2="{W - PAD["r"]}" y2="{yy:.1f}" '
            f'stroke="{LINE}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{PAD["l"] - 9}" y="{yy + 3.5:.1f}" text-anchor="end" '
            f'class="ax">{v * 100:.0f}%</text>'
        )

    marks = [
        (MARK_TRAIN_START, "training starts", CRIMSON, "start"),
        (MARK_TRAIN_END, "training ends", INK2, "middle"),
        (MARK_BACKTEST, "quarterly backtest starts", GREEN, "start"),
    ]
    for period, label, colour, anchor in marks:
        xx = x(pd.Period(period, freq="M"))
        out.append(
            f'<line x1="{xx:.1f}" y1="{PAD["t"] - 16}" x2="{xx:.1f}" '
            f'y2="{PAD["t"] + height}" stroke="{colour}" stroke-width="1.2" '
            f'stroke-dasharray="5 4"/>'
        )
        dx = 6 if anchor == "start" else 0
        out.append(
            f'<text x="{xx + dx:.1f}" y="{PAD["t"] - 20}" text-anchor="{anchor}" '
            f'class="mark" fill="{colour}">{label}</text>'
        )

    pts = [(x(r.t), y(r.rate)) for r in g.itertuples()]
    d = "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    out.append(f'<path d="{d}" fill="none" stroke="{OLIVE}" stroke-width="2.2" '
               f'stroke-linejoin="round"/>')

    # Hollow, smaller marker on low-volume months: their rate is noise, not
    # signal. October 2008 reads 62.7% off 67 contacts.
    for (px, py), r in zip(pts, g.itertuples()):
        noisy = r.n < NOISE_VOLUME
        fill = PAPER if noisy else OLIVE
        radius = 3.0 if noisy else 3.8
        out.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{fill}" '
            f'stroke="{OLIVE}" stroke-width="1.8">'
            f"<title>{r.period} · {pct(r.rate, 1)} · {n_(r.n)} contacts"
            f'{" · low volume" if noisy else ""}</title></circle>'
        )

    for r in g.itertuples():
        if r.t.month in (2, 5, 8, 11):
            out.append(
                f'<text x="{x(r.t):.1f}" y="{PAD["t"] + height + 17}" '
                f'text-anchor="middle" class="ax">{r.t.strftime("%y-%m")}</text>'
            )
    return "\n".join(out)


def volume_chart(g: pd.DataFrame) -> str:
    """Monthly volume panel, on a log scale.

    Contacts range from 10 to 8,967 a month, three orders of magnitude. On a
    linear scale every month but two would sit flat against the axis and the
    panel would say nothing.
    """
    import math

    x, _, _, _ = _scales(g)
    height = H2 - 26
    lo, hi = math.log10(max(1, g["n"].min())), math.log10(g["n"].max())

    def yv(n: int) -> float:
        return 16 + height - ((math.log10(max(1, n)) - lo) / (hi - lo)) * height

    out = []
    for ref in (100, 1000):
        out.append(
            f'<line x1="{PAD["l"]}" y1="{yv(ref):.1f}" x2="{W - PAD["r"]}" '
            f'y2="{yv(ref):.1f}" stroke="{LINE}" stroke-width="1" '
            f'stroke-dasharray="3 3"/>'
        )
        out.append(
            f'<text x="{PAD["l"] - 9}" y="{yv(ref) + 3.5:.1f}" text-anchor="end" '
            f'class="ax">{n_(ref)}</text>'
        )

    pts = [(x(r.t), yv(r.n)) for r in g.itertuples()]
    d = "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    out.append(f'<path d="{d}" fill="none" stroke="{INK2}" stroke-width="1.5"/>')
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Training-window bars
# ---------------------------------------------------------------------------
def window_bar(start_frac: float, end_frac: float, colour: str, label: str) -> str:
    left = start_frac * 100
    width = (end_frac - start_frac) * 100
    return (
        f'<div class="track">'
        f'<div class="fill" style="left:{left:.1f}%;width:{width:.1f}%;'
        f'background:{colour}"></div></div>'
        f'<div class="track-ax"><span>May 2008</span><span>{label}</span>'
        f"<span>Nov 2010</span></div>"
    )


def chips() -> str:
    pieces = [f'<span class="chip">{v}</span>' for v in ft.FEATURES]
    pieces.append(
        '<span class="chip chip-out" title="Length of the call in seconds. It is '
        "only known AFTER the call, so it does not exist at the moment of "
        "deciding who to contact. Including it lifts the AUC from 0.804 to 0.951 "
        'and leaves the model useless.">duration <b>excluded</b></span>'
    )
    return "".join(pieces)


def render() -> str:
    g = monthly_series()
    r = summary()
    bt = r["bt"]
    diff = r["difference"]
    diff_pct = diff / r["sales_frozen"]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Propensity model · Frozen vs Retrained</title>
<style>
  :root {{
    --crimson:{CRIMSON}; --green:{GREEN}; --olive:{OLIVE};
    --ink:{INK}; --ink2:{INK2}; --line:{LINE}; --paper:{PAPER};
  }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; background:var(--paper); color:var(--ink);
    font:15px/1.55 ui-sans-serif,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    -webkit-font-smoothing:antialiased;
  }}
  .wrap {{ max-width:1100px; margin:0 auto; padding:40px 16px 72px; }}

  h1 {{ font-size:27px; line-height:1.25; margin:0 0 6px; letter-spacing:-.02em; }}
  .sub {{ color:var(--ink2); margin:0 0 38px; max-width:70ch; }}

  .sec {{ margin:44px 0 0; }}
  .sec-n {{
    font-size:11.5px; font-weight:700; letter-spacing:.1em; text-transform:uppercase;
    color:var(--crimson); margin:0 0 7px;
  }}
  .sec h2 {{ font-size:20px; margin:0 0 6px; letter-spacing:-.01em; }}
  .sec p.lead {{ color:var(--ink2); margin:0 0 20px; max-width:78ch; }}

  .card {{
    background:#fff; border:1px solid var(--line); border-radius:9px; padding:20px 22px;
  }}
  .card.on {{ border-color:var(--green); }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}

  .card h3 {{ font-size:16px; margin:0 0 3px; }}
  .card .meta {{ font-size:12.5px; color:var(--ink2); margin:0 0 15px; }}
  .tag {{ font-weight:600; }}
  .tag.g {{ color:var(--green); }}
  .tag.c {{ color:var(--crimson); }}

  .track {{
    position:relative; height:9px; border-radius:5px;
    background:#eceae4; margin:4px 0 7px;
  }}
  .track .fill {{ position:absolute; top:0; height:9px; border-radius:5px; }}
  .track-ax {{
    display:flex; justify-content:space-between;
    font-size:11.5px; color:var(--ink2);
  }}

  .chips {{ display:flex; flex-wrap:wrap; gap:7px; }}
  .chip {{
    font:12px/1 ui-monospace,SFMono-Regular,Menlo,monospace;
    border:1px solid var(--line); border-radius:14px; padding:6px 11px;
    background:#fff; white-space:nowrap;
  }}
  .chip-out {{
    border-color:var(--crimson); color:var(--crimson); cursor:help;
    font-family:inherit; font-size:12px;
  }}
  .chip-out b {{ font-weight:600; }}

  .tiles {{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }}
  .tile {{
    background:#fff; border:1px solid var(--line); border-radius:9px;
    padding:22px 18px; text-align:center;
  }}
  .tile.on {{ border-color:var(--green); }}
  .tile .cap {{
    font-size:11px; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
    color:var(--ink2); margin-bottom:12px;
  }}
  .tile .big {{ font-size:34px; font-weight:650; letter-spacing:-.02em; line-height:1; }}
  .tile .unit {{ font-size:12.5px; color:var(--ink2); margin-top:7px; }}

  svg {{ display:block; width:100%; height:auto; }}
  text.ax {{ font-size:11px; fill:var(--ink2); }}
  text.mark {{ font-size:11.5px; font-weight:600; }}
  .panel-lab {{ font-size:11px; color:var(--ink2); margin:8px 0 -6px 2px; }}
  .note {{
    font-size:12px; line-height:1.5; color:var(--ink2);
    margin:14px 0 0; padding-top:13px; border-top:1px solid var(--line);
    max-width:88ch;
  }}

  .foot {{
    margin-top:52px; padding-top:20px; border-top:1px solid var(--line);
    font-size:12.5px; color:var(--ink2); max-width:80ch;
  }}
  .foot a {{ color:var(--crimson); }}

  @media (max-width:720px) {{
    .grid2,.tiles {{ grid-template-columns:1fr; }}
    h1 {{ font-size:23px; }}
  }}
</style>
</head>
<body>
<div class="wrap">

  <h1>Propensity model: frozen against retrained</h1>
  <p class="sub">
    Same architecture, same portfolio, same call budget. The only difference is
    whether the model gets retrained and the threshold recalculated. Public data
    from bank telephone campaigns, May 2008 – November 2010.
  </p>

  <!-- 1 · SERIES -->
  <div class="sec">
    <p class="sec-n">1 · The portfolio</p>
    <h2>Conversion goes from 3% to over 50% in two years</h2>
    <p class="lead">
      A model trained on the first eight months never sees a comparable
      portfolio again.
    </p>
    <div class="card">
      <svg viewBox="0 0 {W} {H}" role="img"
           aria-label="Monthly conversion rate, May 2008 to November 2010">
        {chart(g)}
      </svg>
      <p class="panel-lab">contacts per month · log scale</p>
      <svg viewBox="0 0 {W} {H2}" role="img" aria-label="Contacts per month">
        {volume_chart(g)}
      </svg>
      <p class="note">
        Hollow points are months with fewer than {n_(NOISE_VOLUME)} contacts, where
        the rate is noise: the October 2008 spike reads {pct(0.6268, 1)} off just
        67 calls. The series also has no data for January and February of 2009 or
        2010, so those stretches are drawn as a straight line between the
        neighbouring months.
      </p>
    </div>
  </div>

  <!-- 2 · CONFIGURATIONS -->
  <div class="sec">
    <p class="sec-n">2 · The two configurations</p>
    <h2>Training window</h2>
    <div class="grid2">
      <div class="card">
        <h3><span class="tag c">Frozen</span></h3>
        <p class="meta">Trained once · {n_(r['train_fixed'])} rows</p>
        {window_bar(0.0, 0.24, CRIMSON, "fixed window · 8 months")}
      </div>
      <div class="card on">
        <h3><span class="tag g">Retrained</span></h3>
        <p class="meta">
          Retrained every quarter · up to {n_(r['train_final'])} rows
        </p>
        {window_bar(0.0, 1.0, GREEN, "expanding window · 8 retrains")}
      </div>
    </div>
  </div>

  <!-- 3 · VARIABLES -->
  <div class="sec">
    <p class="sec-n">3 · Variables</p>
    <h2>{len(ft.FEATURES)} variables, one dropped for leakage</h2>
    <p class="lead">
      Both configurations use exactly the same set. Hover the variable in crimson
      to see why it does not go in.
    </p>
    <div class="card"><div class="chips">{chips()}</div></div>
  </div>

  <!-- 4 · ARCHITECTURE -->
  <div class="sec">
    <p class="sec-n">4 · Architecture</p>
    <h2>Random forest in both cases</h2>
    <p class="lead">
      Chosen on AUC under temporal validation, not under a random split: with a
      random split the seven architectures tested land between 0.796 and 0.804
      and the choice would be arbitrary.
    </p>
    <div class="grid2">
      <div class="card">
        <h3><span class="tag c">Frozen</span> · model</h3>
        <p class="meta" style="margin:0">
          A random forest trained on 2008 and never updated. The contact
          threshold is set once on that period's score distribution and left
          alone.
        </p>
      </div>
      <div class="card on">
        <h3><span class="tag g">Retrained</span> · model + threshold</h3>
        <p class="meta" style="margin:0">
          The same random forest, retrained at the close of every quarter on all
          the history available. The threshold is recalculated on that quarter's
          portfolio so that it always selects the top 22%.
        </p>
      </div>
    </div>
  </div>

  <!-- 5 · RESULTS -->
  <div class="sec">
    <p class="sec-n">5 · Results</p>
    <h2>Eight quarters, {n_(r['contacts'])} calls under each policy</h2>
    <p class="lead">
      Compared at equal budget: both contact 22% of the portfolio, so what is
      being compared is who they pick, not how many people they call. Out of
      {n_(r['total_sales'])} available sales between 2009Q1 and 2010Q4.
    </p>
    <div class="tiles">
      <div class="tile on">
        <div class="cap">Retrained · top 22%</div>
        <div class="big" style="color:{GREEN}">{n_(r['sales_retrained'])}</div>
        <div class="unit">sales captured · mean AUC {dec(r['auc_retrained'])}</div>
      </div>
      <div class="tile">
        <div class="cap">Frozen · top 22%</div>
        <div class="big" style="color:{CRIMSON}">{n_(r['sales_frozen'])}</div>
        <div class="unit">sales captured · mean AUC {dec(r['auc_frozen'])}</div>
      </div>
      <div class="tile">
        <div class="cap">Difference</div>
        <div class="big">+{n_(diff)}</div>
        <div class="unit">extra sales · +{pct(diff_pct)}</div>
      </div>
    </div>
  </div>

  <!-- 6 · DRIFT -->
  <div class="sec">
    <p class="sec-n">6 · Warning signal</p>
    <h2>Drift raises the flag before sales do</h2>
    <p class="lead">
      The score PSI against the training period is computed on the first day of
      the quarter, without waiting for the results to close. Industry
      convention: below 0.10 stable, 0.10–0.25 watch, above 0.25 review.
    </p>
    <div class="tiles">
      <div class="tile">
        <div class="cap">Quarters under review</div>
        <div class="big" style="color:{CRIMSON}">
          {int((bt['psi_score'] >= 0.25).sum())} / {len(bt)}
        </div>
        <div class="unit">score PSI &gt; 0.25</div>
      </div>
      <div class="tile">
        <div class="cap">Peak PSI</div>
        <div class="big">{dec(bt['psi_score'].max(), 1)}</div>
        <div class="unit">in {bt.loc[bt['psi_score'].idxmax(), 'quarter']} ·
          {bt['psi_score'].max() / 0.25:.0f}× the review threshold</div>
      </div>
      <div class="tile">
        <div class="cap">Portfolio the fixed threshold asked for</div>
        <div class="big">{pct(bt['pct_portfolio_fixed_threshold'].max())}</div>
        <div class="unit">with capacity for 22%</div>
      </div>
    </div>
  </div>

  <p class="foot">
    Data: <a href="https://archive.ics.uci.edu/dataset/222/bank+marketing">Bank
    Marketing</a> (Moro, Cortez and Rita, 2014), UCI Machine Learning Repository,
    CC BY 4.0. Contact cost and sale margin are parameterised assumptions, not
    bank figures. Personal project on public data: it contains no data, code or
    results belonging to any employer.
    <a href="https://github.com/guillower/propensity-cross-sell">Code and
    methodology</a>.
  </p>

</div>
</body>
</html>
"""


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "index.html"
    out.write_text(render(), encoding="utf-8")
    print(f"Written {out}  ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
