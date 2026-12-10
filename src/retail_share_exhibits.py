"""Data-cleaning deliverable: retail volume share by size decile and over time.

Outputs (OUTPUT_DIR)
--------------------
* retail_summary_stats.{tex,csv}   Table I-style pooled stock-day statistics,
                                   paper sample (2010-2015). Every row is
                                   computed on the one sample BJZZ Table I
                                   reports a single N for: stock-days with at
                                   least one identified retail trade. Taking
                                   each row's own non-null rows instead would
                                   put ``vol`` over the whole panel and the
                                   imbalances over a tenth fewer stock-days,
                                   so the rows would not describe one sample.
* retail_share_by_decile.{tex,csv} Retail share and order imbalance by NYSE size
                                   decile, paper sample vs. update period
* retail_share_monthly.{csv,parquet} Monthly series behind the figure (table view)
* retail_share_timeseries.png      Figure: monthly retail volume share,
                                   (A) all vs. round-lot-only, (B) by size group

Retail volume share is reported two ways:
* equal-weighted: the average across stock-days of (mrbvol + mrsvol) / vol
* aggregate:      sum(mrbvol + mrsvol) / sum(vol) over the cell
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
import polars as pl

from build_retail_panel import load_retail_panel
from settings import config
from wrds_utils import as_date

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
DATA_DIR = Path(config("DATA_DIR"))

# Reference palette (dataviz skill), validated for these three slots.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e7e7e7", "#efefef"

_LATEX_SPECIALS = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                   "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def latex_text(text: str) -> str:
    """Escape LaTeX's special characters in plain text, such as a caption."""
    return "".join(_LATEX_SPECIALS.get(c, c) for c in text)


def write_latex_table(df: pd.DataFrame, path: Path, caption: str, label: str, float_format: str = "%.3f", **kw):
    """Write ``df`` as a LaTeX table that compiles.

    pandas leaves cells, headers and captions as they are by default, so a
    column called ``stock_days`` or a caption with a percent sign stops LaTeX.
    Cells and headers are escaped by pandas (``escape=True``), which does not
    touch the caption or the names of the index and column levels (the
    ``size_decile`` printed above the row labels), so those are escaped here.
    """
    df = df.copy()
    df.index.names = [latex_text(n) if isinstance(n, str) else n for n in df.index.names]
    df.columns.names = [latex_text(n) if isinstance(n, str) else n for n in df.columns.names]
    df.to_latex(path, float_format=float_format, na_rep="", caption=latex_text(caption), label=label,
                escape=True, **kw)


SIZE_GROUPS = {"Small (deciles 1-3)": [1, 2, 3], "Mid (4-7)": [4, 5, 6, 7], "Large (8-10)": [8, 9, 10]}

SUMMARY_VARS = {
    "vol": "Share volume (vol)",
    "trd": "Number of trades (trd)",
    "mrbvol": "Retail buy volume (mrbvol)",
    "mrsvol": "Retail sell volume (mrsvol)",
    "mrbtrd": "Retail buy trades (mrbtrd)",
    "mrstrd": "Retail sell trades (mrstrd)",
    "mroibvol": "Order imbalance, volume (mroibvol)",
    "mroibtrd": "Order imbalance, trades (mroibtrd)",
    "retail_share": "Retail volume share",
}

# BJZZ Table I, for side-by-side comparison (means and std. devs.), as printed.
# Table I reports a standard deviation for every row, so none is left out here.
BJZZ_TABLE_I = {
    "vol": (1_229_004, 6_849_849),
    "trd": (5_917, 13_909),
    "mrbvol": (42_481, 280_474),
    "mrsvol": (42_430, 264_704),
    "mrbtrd": (110, 410),
    "mrstrd": (108, 355),
    "mroibvol": (-0.038, 0.464),
    "mroibtrd": (-0.032, 0.437),
}


def summary_stats(panel: pl.DataFrame) -> pd.DataFrame:
    p = panel.filter(pl.col("paper_sample") & pl.col("mroibvol").is_not_null())
    rows = []
    for col, label in SUMMARY_VARS.items():
        s = p[col].drop_nulls()
        paper_mean, paper_sd = BJZZ_TABLE_I.get(col, (None, None))
        rows.append({
            "Variable": label, "N": s.len(),
            "Mean": s.mean(), "Std": s.std(),
            "P25": s.quantile(0.25), "Median": s.median(), "P75": s.quantile(0.75),
            "BJZZ mean": paper_mean, "BJZZ std": paper_sd,
        })
    df = pd.DataFrame(rows).set_index("Variable")
    df.attrs["n_obs"] = p.height
    df.attrs["n_days"] = p["date"].n_unique()
    return df


def by_decile(panel: pl.DataFrame) -> pd.DataFrame:
    start, paper_end = as_date(config("START_DATE")), as_date(config("PAPER_END_DATE"))
    end = panel["date"].max()
    paper = f"{start.year}-{paper_end.year}"
    update = f"{paper_end.year + 1}-{end.year}"
    period = pl.when(pl.col("paper_sample")).then(pl.lit(paper)).otherwise(pl.lit(update))
    t = (
        panel.with_columns(period=period)
        .filter(pl.col("size_decile").is_not_null())  # no prior month-end cap
        .group_by("period", "size_decile")
        .agg(
            stocks_per_day=pl.len() / pl.col("date").n_unique(),
            share_ew=pl.col("retail_share").mean(),
            share_agg=pl.col("retail_vol").sum() / pl.col("vol").sum(),
            mroibvol=pl.col("mroibvol").mean(),
        )
        .sort("period", "size_decile")
        .to_pandas()
    )
    wide = t.pivot(index="size_decile", columns="period")
    wide.columns = [f"{a} {b}" for a, b in wide.columns]
    return wide


def monthly_series(panel: pl.DataFrame) -> pl.DataFrame:
    p = panel.with_columns(month=pl.col("date").dt.truncate("1mo"))
    rl_vol = (pl.col("mrbvol") - pl.col("odd_mrbvol")) + (pl.col("mrsvol") - pl.col("odd_mrsvol"))
    total = p.group_by("month").agg(
        share_all=pl.col("retail_vol").sum() / pl.col("vol").sum(),
        share_round_lot=rl_vol.sum() / (pl.col("vol") - pl.col("odd_vol")).sum(),
        share_ew=pl.col("retail_share").mean(),
        n_stocks=pl.col("permno").n_unique(),
    )
    groups = []
    for name, deciles in SIZE_GROUPS.items():
        g = (
            p.filter(pl.col("size_decile").is_in(deciles))
            .group_by("month")
            .agg((pl.col("retail_vol").sum() / pl.col("vol").sum()).alias(name))
        )
        groups.append(g)
    out = total
    for g in groups:
        out = out.join(g, on="month", how="left")
    return out.sort("month")


def _events(ax, lo, hi, label=True, skip=()):
    """Shade / mark the institutional events that matter for the update.

    `skip` drops event lines by name, for a chart where one of them is noise.
    """
    events = [
        ("2013-12-09", "Odd lots on tape"),
        ("2019-10-01", "Zero commissions"),
        ("2021-01-27", "GME squeeze"),
    ]
    tspp = (pd.Timestamp("2016-10-03"), pd.Timestamp("2018-09-28"))
    if tspp[1] > lo and tspp[0] < hi:
        ax.axvspan(*tspp, color=BAND, zorder=0, lw=0)
        if label:
            ax.text(tspp[0] + (tspp[1] - tspp[0]) / 2, 0.02, "Tick size pilot", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color=INK2)
    for d, name in events:
        if name in skip:
            continue
        d = pd.Timestamp(d)
        if lo <= d <= hi:
            ax.axvline(d, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
            if label:
                ax.annotate(name, xy=(mdates.date2num(d), 0.02), xycoords=ax.get_xaxis_transform(), xytext=(3, 0),
                            textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK2,
                            rotation=90)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))


def _end_labels(ax, items, min_gap_pt=13):
    """Direct-label line ends, nudging labels apart so they never collide.

    items: list of (x, y, text, color)
    """
    fig = ax.figure
    fig.canvas.draw()
    to_px = ax.transData.transform
    pt_per_px = 72 / fig.dpi
    ys_pt = [to_px((mdates.date2num(x), y))[1] * pt_per_px for x, y, _, _ in items]
    order = sorted(range(len(items)), key=lambda i: ys_pt[i])
    placed = {}
    for i in order:  # bottom-up, push each label above the previous one if needed
        y = ys_pt[i]
        if placed:
            y = max(y, max(placed.values()) + min_gap_pt)
        placed[i] = y
    for i, (x, y, text, color) in enumerate(items):
        ax.plot([x], [y], "o", ms=4, color=color, zorder=3)
        ax.annotate(text, (x, y), xytext=(6, placed[i] - ys_pt[i]), textcoords="offset points",
                    va="center", fontsize=9, color=INK)


def plot_timeseries(m: pd.DataFrame, path: Path):
    m = m.assign(month=pd.to_datetime(m["month"])).set_index("month")
    lo, hi = pd.Timestamp(m.index.min()), pd.Timestamp(m.index.max())
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)

    ax = axes[0]
    _events(ax, lo, hi)
    labels = []
    for col, color, name in [("share_all", BLUE, "All sizes"), ("share_round_lot", ORANGE, "Round lots only")]:
        s = m[col].dropna()
        ax.plot(s.index, s.values, color=color, lw=2)
        labels.append((s.index[-1], s.values[-1], name, color))
    ax.set_title("A. Identified retail share of total volume", loc="left", fontsize=11, color=INK)
    _style(ax)
    panel_a_labels = labels

    ax = axes[1]
    _events(ax, lo, hi, label=False)
    panel_b_labels = []
    for (name, _), color in zip(SIZE_GROUPS.items(), [BLUE, ORANGE, AQUA]):
        s = m[name].dropna()
        ax.plot(s.index, s.values, color=color, lw=2)
        panel_b_labels.append((s.index[-1], s.values[-1], name, color))
    ax.set_title("B. By NYSE size group (all sizes)", loc="left", fontsize=11, color=INK)
    _style(ax)

    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.set_xlim(mdates.date2num(lo), mdates.date2num(hi + pd.Timedelta(days=30)))
    fig.tight_layout(rect=(0, 0.02, 0.86, 1))
    _end_labels(axes[0], panel_a_labels)
    _end_labels(axes[1], panel_b_labels)
    fig.text(0.01, 0.005,
             "Monthly sum of BJZZ-identified retail volume (TRF prints, sub-penny rule) over total TAQ volume, "
             "CRSP common stocks, price >= $1.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 0.86, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# Only these columns are read: the full panel with every column needs ~11 GB of memory.
PANEL_COLUMNS = sorted({*SUMMARY_VARS, "permno", "date", "paper_sample", "size_decile", "retail_vol",
                        "odd_vol", "odd_mrbvol", "odd_mrsvol"})


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_retail_panel(columns=PANEL_COLUMNS)

    stats = summary_stats(panel)
    stats.to_csv(OUTPUT_DIR / "retail_summary_stats.csv")
    write_latex_table(stats, OUTPUT_DIR / "retail_summary_stats.tex",
                      f"Stock-day summary statistics, 2010-2015 ({stats.attrs['n_obs']:,} stock-days "
                      "with an identified retail trade)", "tab:retail_summary")

    dec = by_decile(panel)
    dec.to_csv(OUTPUT_DIR / "retail_share_by_decile.csv")
    write_latex_table(dec, OUTPUT_DIR / "retail_share_by_decile.tex",
                      "Retail volume share and order imbalance by NYSE size decile", "tab:retail_by_decile")

    m = monthly_series(panel)
    m.write_parquet(OUTPUT_DIR / "retail_share_monthly.parquet")
    m.write_csv(OUTPUT_DIR / "retail_share_monthly.csv")
    plot_timeseries(m.to_pandas(), OUTPUT_DIR / "retail_share_timeseries.png")

    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(stats)
        print(dec)


if __name__ == "__main__":
    main()
