"""Task 2: descriptive properties of retail order imbalance.

Replicates BJZZ Section I.C for the paper sample (2010-2015) and repeats each
exhibit for the update (2016-2025).

Outputs (OUTPUT_DIR)
--------------------
* oib_summary_stats.{csv,tex}  Table I, both panels: pooled stock-day statistics
                               of volume, trades, retail buys/sells and order
                               imbalance; odd-lot panel from January 2014.
* oib_daily_cross_section.{csv,parquet}, oib_daily_cross_section.png
                               Figure 2: daily cross-sectional mean, median,
                               Q1 and Q3 of the four imbalance measures.
* oib_persistence.{csv,tex}, oib_persistence.png
                               Appendix Figure A2: cross-firm median of each
                               firm's daily autocorrelation of mroibvol (Panel
                               A) and of the correlation of mroibtrd with the
                               return N trading days earlier (Panel B), for all
                               firms and by size tercile.
* oib_by_size_price.{csv,tex}  Distribution of mroibvol by size and by price
                               tercile; oib_size_price_grid.csv: mean mroibvol
                               for each size x price cell.

Definitions
-----------
* Sample: panel stock-days with at least one identified retail trade, so
  that mroibvol is defined (Table I uses one N for every row). The odd-lot
  panel uses stock-days from 2014 with at least one odd-lot retail trade.
* Odd-lot totals: BJZZ's ``oddvol`` and ``oddtrd`` count off-exchange odd lots
  only, not every venue, so they are summed over the TRF Z bins
  (``offex_odd_vol``, ``offex_odd_trd``) rather than read from the panel's
  all-venue ``odd_vol`` and ``odd_trd``. The all-venue totals are 8x and 7x
  larger, while every other row of the odd-lot panel is a TRF measure already.
* Size and price terciles: cross-sectional terciles of all panel stocks each
  month, on market cap and price at the previous month-end.
* Persistence (Figure A2): for each firm, the correlation of x(t) with y(t-N),
  where t counts market trading days (so a gap in a stock's trading does not
  shorten the lag). A firm needs MIN_PAIRS valid pairs. A firm's size group
  is its most frequent tercile in the period.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl

from build_retail_panel import scan_retail_panel
from retail_classification import BIN_NAMES
from retail_share_exhibits import (
    AQUA,
    BLUE,
    GRID,
    INK,
    INK2,
    ORANGE,
    _events,
    write_latex_table,
)
from settings import config
from wrds_utils import as_date

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
PAPER_END = as_date(config("PAPER_END_DATE"))
ODD_START = as_date("2014-01-01")  # Table I: odd-lot measures from January 2014

LAGS = [1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 60, 70, 80]
MIN_PAIRS = 60
TERCILE_NAMES = {1: "Small", 2: "Mid", 3: "Large"}
PRICE_NAMES = {1: "Low price", 2: "Mid price", 3: "High price"}
OIB = ["mroibvol", "mroibtrd", "odd_mroibvol", "odd_mroibtrd"]

# BJZZ Table I: (N, mean, std, median, Q1, Q3)
BJZZ_TABLE_I = {
    "vol": (4_628_957, 1_229_004, 6_849_849, 221_234, 51_768, 819_615),
    "trd": (4_628_957, 5_917, 13_909, 1_505, 312, 5_502),
    "mrbvol": (4_628_957, 42_481, 280_474, 5_165, 1_200, 20_681),
    "mrsvol": (4_628_957, 42_430, 264_704, 5_635, 1_369, 21_828),
    "mrbtrd": (4_628_957, 110, 410, 22, 5, 79),
    "mrstrd": (4_628_957, 108, 355, 24, 6, 81),
    "mroibvol": (4_628_957, -0.038, 0.464, -0.027, -0.301, 0.217),
    "mroibtrd": (4_628_957, -0.032, 0.437, -0.010, -0.276, 0.205),
    "offex_odd_vol": (1_446_749, 6_561, 20_141, 1_811, 629, 5_250),
    "offex_odd_trd": (1_446_749, 222, 669, 64, 21, 186),
    "odd_mrbvol": (1_446_749, 1_108, 5_054, 211, 58, 690),
    "odd_mrsvol": (1_446_749, 968, 3_488, 210, 62, 663),
    "odd_mrbtrd": (1_446_749, 37, 171, 7, 2, 23),
    "odd_mrstrd": (1_446_749, 33, 114, 7, 2, 23),
    "odd_mroibvol": (1_446_749, -0.004, 0.559, 0.014, -0.338, 0.331),
    "odd_mroibtrd": (1_446_749, -0.017, 0.506, 0.000, -0.290, 0.250),
}
PANEL_VARS = {
    "Round lots and odd lots": ["vol", "trd", "mrbvol", "mrsvol", "mrbtrd", "mrstrd", "mroibvol", "mroibtrd"],
    "Odd lots only": ["offex_odd_vol", "offex_odd_trd", "odd_mrbvol", "odd_mrsvol", "odd_mrbtrd", "odd_mrstrd",
                      "odd_mroibvol", "odd_mroibtrd"],
}
ODD_BIN_COLUMNS = [f"{b}_odd_{m}" for b in BIN_NAMES for m in ("vol", "trd")]
COLUMNS = ["permno", "date", "paper_sample", "ret", "lag_me_cap", "lag_me_prc", "retail_share",
           *PANEL_VARS["Round lots and odd lots"], *PANEL_VARS["Odd lots only"][2:6], *ODD_BIN_COLUMNS]


def _imbalance(b: str, s: str) -> pl.Expr:
    tot = pl.col(b) + pl.col(s)
    return pl.when(tot > 0).then((pl.col(b) - pl.col(s)) / tot)


def _offex_odd(measure: str) -> pl.Expr:
    """Off-exchange odd-lot total: the TRF Z bins summed, as in BJZZ's ``oddvol`` and ``oddtrd``."""
    return pl.sum_horizontal([pl.col(f"{b}_odd_{measure}") for b in BIN_NAMES])


def _tercile(col: str) -> pl.Expr:
    """Cross-sectional tercile (1-3) of ``col`` within each month; null where ``col`` is null."""
    r = pl.col(col).rank("ordinal").over("month")
    n = pl.col(col).count().over("month")
    return pl.when(pl.col(col).is_not_null()).then(((r - 1) * 3 // n + 1).cast(pl.Int8))


def period_label(paper_sample: pl.Expr) -> pl.Expr:
    end = scan_retail_panel().select(pl.col("date").max()).collect().item()
    return (pl.when(paper_sample).then(pl.lit(f"2010-{PAPER_END.year}"))
            .otherwise(pl.lit(f"{PAPER_END.year + 1}-{end.year}")))


def prepare(lf: pl.LazyFrame) -> pl.DataFrame:
    """Panel columns needed here, plus odd-lot imbalance, terciles, period and trading-day index."""
    days = lf.select("date").unique().sort("date").with_row_index("day")
    return (
        lf.select(COLUMNS)
        .with_columns(
            offex_odd_vol=_offex_odd("vol"),
            offex_odd_trd=_offex_odd("trd"),
            odd_mroibvol=_imbalance("odd_mrbvol", "odd_mrsvol"),
            odd_mroibtrd=_imbalance("odd_mrbtrd", "odd_mrstrd"),
            month=pl.col("date").dt.truncate("1mo"),
            period=period_label(pl.col("paper_sample")),
        )
        .drop(ODD_BIN_COLUMNS)
        .with_columns(size_tercile=_tercile("lag_me_cap"), price_tercile=_tercile("lag_me_prc"))
        .join(days, on="date")
        .with_columns(pl.col("day").cast(pl.Int64))
        .collect()
    )


def _stats(s: pl.Series) -> dict:
    s = s.drop_nulls()
    return {"N": s.len(), "Mean": s.mean(), "Std": s.std(), "Median": s.median(),
            "Q1": s.quantile(0.25, "linear"), "Q3": s.quantile(0.75, "linear")}


def summary_stats(df: pl.DataFrame) -> pd.DataFrame:
    rows = []
    for period, p in df.partition_by("period", as_dict=True).items():
        period = period[0]
        samples = {
            "Round lots and odd lots": p.filter(pl.col("mroibvol").is_not_null()),
            "Odd lots only": p.filter((pl.col("date") >= ODD_START) & pl.col("odd_mroibvol").is_not_null()),
        }
        for panel, vars_ in PANEL_VARS.items():
            for v in vars_:
                row = {"Period": period, "Panel": panel, "Variable": v, **_stats(samples[panel][v])}
                if period.startswith("2010"):
                    row.update(zip(["BJZZ N", "BJZZ mean", "BJZZ std", "BJZZ median", "BJZZ Q1", "BJZZ Q3"],
                                   BJZZ_TABLE_I[v], strict=True))
                rows.append(row)
    return pd.DataFrame(rows).sort_values("Period", kind="stable").reset_index(drop=True)


def daily_cross_section(df: pl.DataFrame) -> pl.DataFrame:
    """Daily cross-sectional statistics. Odd-lot measures start in ODD_START (not on the tape before)."""
    df = df.with_columns(pl.when(pl.col("date") >= ODD_START).then(pl.col(c)).alias(c)
                         for c in ["odd_mroibvol", "odd_mroibtrd"])
    aggs = []
    for v in OIB:
        aggs += [pl.col(v).mean().alias(f"{v}_mean"), pl.col(v).median().alias(f"{v}_median"),
                 pl.col(v).quantile(0.25, "linear").alias(f"{v}_q1"),
                 pl.col(v).quantile(0.75, "linear").alias(f"{v}_q3")]
    return df.group_by("date").agg(aggs).sort("date")


def persistence(df: pl.DataFrame) -> pd.DataFrame:
    """Cross-firm medians of firm-level lagged correlations, by period and size group."""
    groups = (
        df.filter(pl.col("size_tercile").is_not_null())
        .group_by("period", "permno")
        .agg(size_group=pl.col("size_tercile").mode().sort().first())
    )
    base = df.select("period", "permno", "day", "mroibvol", "mroibtrd", "ret")
    out = []
    for n in LAGS:
        lagged = base.select("period", "permno", (pl.col("day") + n).alias("day"),
                             pl.col("mroibvol").alias("lag_oib"), pl.col("ret").alias("lag_ret"))
        j = base.join(lagged, on=["period", "permno", "day"])
        for name, x, y in [("A. Autocorrelation of mroibvol", "mroibvol", "lag_oib"),
                           ("B. Corr(mroibtrd, past return)", "mroibtrd", "lag_ret")]:
            ok = pl.col(x).is_not_null() & pl.col(y).is_not_null()
            firm = (
                j.group_by("period", "permno")
                .agg(rho=pl.corr(pl.col(x).filter(ok), pl.col(y).filter(ok)), pairs=ok.sum())
                .filter((pl.col("pairs") >= MIN_PAIRS) & pl.col("rho").is_not_nan())
                .join(groups, on=["period", "permno"], how="left")
            )
            all_ = firm.group_by("period").agg(rho=pl.col("rho").median(), firms=pl.len())
            out.append(all_.with_columns(group=pl.lit("All"), panel=pl.lit(name), lag=pl.lit(n)))
            by = firm.filter(pl.col("size_group").is_not_null()).group_by("period", "size_group").agg(
                rho=pl.col("rho").median(), firms=pl.len())
            by = by.with_columns(group=pl.col("size_group").replace_strict(TERCILE_NAMES, return_dtype=pl.String))
            out.append(by.drop("size_group").with_columns(panel=pl.lit(name), lag=pl.lit(n)))
    long = pl.concat(out, how="diagonal").to_pandas()
    wide = long.pivot_table(index=["panel", "period", "lag"], columns="group", values="rho")
    firms = long[long["group"] == "All"].set_index(["panel", "period", "lag"])["firms"].rename("firms (All)")
    return wide.reindex(columns=["All", *TERCILE_NAMES.values()]).join(firms).reset_index()


def by_size_price(df: pl.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for col, names, label in [("size_tercile", TERCILE_NAMES, "Size"), ("price_tercile", PRICE_NAMES, "Price")]:
        t = (
            df.filter(pl.col(col).is_not_null())
            .group_by("period", col)
            .agg(
                stock_days=pl.len(),
                pct_with_retail=pl.col("mroibvol").is_not_null().mean(),
                mean=pl.col("mroibvol").mean(), std=pl.col("mroibvol").std(),
                q1=pl.col("mroibvol").quantile(0.25, "linear"), median=pl.col("mroibvol").median(),
                q3=pl.col("mroibvol").quantile(0.75, "linear"),
                mroibtrd_mean=pl.col("mroibtrd").mean(),
                retail_share=pl.col("retail_share").mean(),
            )
            .with_columns(sort=pl.lit(label), group=pl.col(col).replace_strict(names, return_dtype=pl.String))
            .sort("period", col)
            .drop(col)
        )
        rows.append(t)
    table = pl.concat(rows).select("sort", "period", "group", pl.exclude("sort", "period", "group")).to_pandas()
    grid = (
        df.filter(pl.col("size_tercile").is_not_null() & pl.col("price_tercile").is_not_null())
        .group_by("period", "size_tercile", "price_tercile")
        .agg(mroibvol=pl.col("mroibvol").mean(), stock_days=pl.len())
        .with_columns(size=pl.col("size_tercile").replace_strict(TERCILE_NAMES, return_dtype=pl.String),
                      price=pl.col("price_tercile").replace_strict(PRICE_NAMES, return_dtype=pl.String))
        .to_pandas()
    )
    grid = grid.pivot_table(index=["period", "size"], columns="price", values="mroibvol")
    grid = grid.reindex(columns=list(PRICE_NAMES.values()))
    grid = grid.reindex(pd.MultiIndex.from_product([grid.index.levels[0], TERCILE_NAMES.values()]))
    return table, grid


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_daily(cs: pl.DataFrame, path: Path):
    d = cs.to_pandas().set_index("date")
    d.index = pd.to_datetime(d.index)
    lo, hi = d.index.min(), d.index.max()
    titles = {"mroibvol": "A. mroibvol (shares)", "mroibtrd": "B. mroibtrd (trades)",
              "odd_mroibvol": "C. Odd-lot mroibvol", "odd_mroibtrd": "D. Odd-lot mroibtrd"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    for ax, v in zip(axes.flat, OIB, strict=True):
        s = d[[f"{v}_q1", f"{v}_median", f"{v}_mean", f"{v}_q3"]].dropna()
        _events(ax, lo, hi, label=False)
        ax.axvline(pd.Timestamp(PAPER_END), color=INK, lw=0.8)
        ax.fill_between(s.index, s[f"{v}_q1"], s[f"{v}_q3"], color=BLUE, alpha=0.18, lw=0, label="Q1 to Q3")
        ax.plot(s.index, s[f"{v}_median"], color=BLUE, lw=0.6, label="Median")
        ax.plot(s.index, s[f"{v}_mean"], color=ORANGE, lw=0.6, label="Mean")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(titles[v], loc="left", fontsize=10, color=INK)
        _style(ax)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    axes[0, 0].set_ylim(-0.6, 0.6)
    fig.text(0.01, 0.005,
             "Daily cross-sectional statistics across stocks. Solid line: end of the BJZZ sample (2015). Dashed: "
             "odd lots on tape, zero commissions, GME squeeze. Shaded: tick size pilot.\n"
             "Odd-lot measures start in 2014.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_persistence(p: pd.DataFrame, path: Path):
    periods = sorted(p["period"].unique())
    panels = sorted(p["panel"].unique())
    colors = {"All": INK, "Small": BLUE, "Mid": ORANGE, "Large": AQUA}
    fig, axes = plt.subplots(len(panels), len(periods), figsize=(11, 6.5), sharex=True, sharey="row")
    x = range(len(LAGS))
    for i, panel in enumerate(panels):
        for j, period in enumerate(periods):
            ax = axes[i, j]
            t = p[(p["panel"] == panel) & (p["period"] == period)].set_index("lag").reindex(LAGS)
            for g, c in colors.items():
                ax.plot(x, t[g], color=c, lw=2 if g == "All" else 1.4, marker="o", ms=3, label=g)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_title(f"{panel}, {period}", loc="left", fontsize=10, color=INK)
            ax.set_xticks(list(x), [str(n) for n in LAGS])
            _style(ax)
        axes[i, 0].set_ylabel("Cross-firm median correlation", fontsize=8, color=INK2)
    for ax in axes[-1]:
        ax.set_xlabel("Lag N (trading days)", fontsize=8, color=INK2)
    axes[0, 0].legend(fontsize=8, frameon=False, ncol=4, title="Size tercile", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _latex(df: pd.DataFrame, path: Path, caption: str, label: str, **kw):
    write_latex_table(df, path, caption, label, **kw)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = prepare(scan_retail_panel())

    stats = summary_stats(df)
    stats.to_csv(OUTPUT_DIR / "oib_summary_stats.csv", index=False)
    _latex(stats.set_index(["Period", "Panel", "Variable"]).drop(columns=["BJZZ N"]),
           OUTPUT_DIR / "oib_summary_stats.tex",
           "Retail trading and order imbalance, pooled stock-days (BJZZ Table I)", "tab:oib_summary")

    cs = daily_cross_section(df)
    cs.write_parquet(OUTPUT_DIR / "oib_daily_cross_section.parquet")
    cs.write_csv(OUTPUT_DIR / "oib_daily_cross_section.csv")
    plot_daily(cs, OUTPUT_DIR / "oib_daily_cross_section.png")

    pers = persistence(df)
    pers.to_csv(OUTPUT_DIR / "oib_persistence.csv", index=False)
    _latex(pers.set_index(["panel", "period", "lag"]), OUTPUT_DIR / "oib_persistence.tex",
           "Persistence of retail order imbalance: cross-firm median correlations (BJZZ Figure A2)",
           "tab:oib_persistence")
    plot_persistence(pers, OUTPUT_DIR / "oib_persistence.png")

    table, grid = by_size_price(df)
    table.to_csv(OUTPUT_DIR / "oib_by_size_price.csv", index=False)
    _latex(table.set_index(["sort", "period", "group"]), OUTPUT_DIR / "oib_by_size_price.tex",
           "Retail order imbalance (mroibvol) by size and price tercile", "tab:oib_size_price")
    grid.to_csv(OUTPUT_DIR / "oib_size_price_grid.csv")

    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:,.3f}".format):
        print(stats[stats["Variable"].str.contains("oib")])
        print(pers[pers["lag"].isin([1, 5, 20, 80])])
        print(table)
        print(grid)


if __name__ == "__main__":
    main()
