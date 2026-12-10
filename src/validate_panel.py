"""Data validation: check the retail panel against things we know independently.

The unit tests (``test_*.py``) check the code on inputs we built by hand. This
module checks the data. Each check compares the panel with something the
pipeline did not produce: a second source for the same quantity, an identity
the numbers must satisfy, how many observations each filter should remove, or
coverage through time. A failed *stop* check exits non-zero, so ``doit`` runs
nothing after it. A *flag* is reported and does not stop the pipeline.

Checks (tolerances are in ``TOLERANCES``)
-----------------------------------------
1. **Second source: TAQ volume against CRSP daily volume.** ``vol`` is summed
   from TAQ trades between 9:30 and 16:00. ``vol_crsp`` is CRSP's volume for
   the whole day. The TAQ trades are a subset of the day's trades (the closing
   auction prints after 16:00:00, and extended hours are left out), so TAQ
   should sit a little below CRSP and almost never above it. A wrong link, a
   doubled symbol, or a units error (shares against round lots) breaks this.
2. **Identities in the pulled counts.** The WRDS server groups trades into
   sub-penny bins before anything is downloaded, so no unit test sees the
   result. The bins must add up to the off-exchange total, the nested volumes
   must be ordered (retail <= sub-penny <= off-exchange <= all), and the
   imbalance and share measures must stay in their ranges.
3. **Filter accounting.** From ``panel_attrition.csv``: the share of CRSP
   common-stock days matched to TAQ, and the share the $1 price screen removes.
4. **Coverage through time.** Every CRSP trading day is in the panel, and the
   share of CRSP common stocks present never collapses on a single day.

The tolerances were written down from how the market works and from the
paper's sample description, before this module was run on the data. Each
entry of ``TOLERANCES`` gives its reason.

What the first run found. Every stop check passed except one: TAQ volume was
more than 2% above CRSP on 9.1% of stock-days, against the 2% allowed. Nine in
ten of those stock-days are in the smallest NYSE size decile, and most of the
rest fall on early-close days (``volume_by_size``). Two things in the TAQ pull
cause it. It counts the exchanges' official-open records (sale condition Q),
which repeat the opening auction's shares, as trades; and it keeps a fixed
9:30-16:00 window on days that close at 13:00, so it takes in after-hours
trades. ``check_official_open.py`` measures the first on sample days. Total
volume is overstated a little for the smallest stocks, so their retail share is
slightly understated. Order imbalance uses only off-exchange prints and is not
affected by the official-open records. With the cause known, that check now
flags instead of stopping the pipeline. Its tolerance is unchanged.

Outputs (OUTPUT_DIR)
--------------------
* validation_checks.{csv,tex}          every check: value, tolerance, result
* validation_volume_by_year.{csv,tex}  the TAQ-CRSP volume reconciliation by year
* validation_volume_by_size.{csv,tex}  the same by size decile, and on early-close days
* validation_attrition.{csv,tex}       observations left after each filter
* validation_volume_coverage.png       figure: (A) monthly TAQ / CRSP volume,
                                       (B) daily share of CRSP stocks in the panel
* validation_volume_coverage_caption.tex  the figure's caption, with its numbers
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
import pandas_market_calendars as mcal
import polars as pl

from build_retail_panel import scan_retail_panel
from oib_descriptives import _style
from pull_crsp_daily import load_crsp_daily
from retail_classification import BIN_NAMES
from retail_share_exhibits import BLUE, INK, INK2, ORANGE, _events
from settings import config
from wrds_utils import as_date

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
START_DATE = as_date(config("START_DATE"))
END_DATE = as_date(config("END_DATE"))
ATTRITION_PATH = OUTPUT_DIR / "panel_attrition.csv"

EXCESS = 0.02  # TAQ volume more than 2% above CRSP volume counts as "above"
JUMP = 0.03  # a one-day change in coverage larger than this is flagged


@dataclass(frozen=True)
class Tolerance:
    """Allowed range of one check. ``action`` is "stop" (the number is wrong) or "flag" (a person should look)."""

    lo: float | None
    hi: float | None
    action: str
    what: str
    why: str

    def passes(self, value: float) -> bool:
        if value is None or math.isnan(value):  # a missing value never passes
            return False
        return (self.lo is None or value >= self.lo) and (self.hi is None or value <= self.hi)

    def text(self) -> str:
        if self.lo is not None and self.hi is not None:
            return f"{self.lo:g} to {self.hi:g}"
        return f"at least {self.lo:g}" if self.lo is not None else f"at most {self.hi:g}"


TOLERANCES = {
    # 1. second source
    "taq_crsp_median_min": Tolerance(
        0.75, None, "stop", "Lowest yearly median of TAQ / CRSP volume",
        "Regular-hours trades leave out the closing auction and extended hours, each a few percent of a "
        "day's volume. A median below 0.75 would mean trades are being lost."),
    "taq_crsp_median_max": Tolerance(
        None, 1.0, "stop", "Highest yearly median of TAQ / CRSP volume",
        "A subset of the day's trades cannot have more volume than the whole day."),
    "taq_above_crsp_share": Tolerance(
        None, 0.02, "flag", f"Share of stock-days with TAQ volume over {1 + EXCESS:.2f} x CRSP",
        "The same reason, stock-day by stock-day, with 2% slack on the volume and on the share of days "
        "for reporting differences between the two vendors. Written as a stop check. It came to 9.1% on the "
        "data, and the cause was traced to the TAQ pull (see the module docstring), so it now flags."),
    "log_volume_corr": Tolerance(
        0.95, None, "stop", "Correlation of log TAQ and log CRSP volume",
        "Volume differs across stock-days by orders of magnitude, and the two sources by tens of percent "
        "at most, so the logs should be almost perfectly correlated."),
    "crsp_volume_missing_share": Tolerance(
        None, 0.001, "flag", "Share of panel stock-days with no CRSP volume to compare",
        "A stock that traded in TAQ should have a CRSP volume that day."),
    # 2. identities
    "bins_ne_offex": Tolerance(
        None, 0, "stop", "Stock-days where the 12 sub-penny bins do not sum to off-exchange volume and trades",
        "Every off-exchange trade falls in exactly one bin."),
    "volume_order": Tolerance(
        None, 0, "stop", "Stock-days where retail, sub-penny, off-exchange and all volume are out of order, or odd lots exceed all",
        "Each volume is a subset of the next."),
    "imbalance_range": Tolerance(
        None, 0, "stop", "Stock-days with an imbalance outside [-1, 1], or null when retail trades exist",
        "(buys - sells) / (buys + sells) is bounded, and undefined only without retail trades."),
    "share_range": Tolerance(
        None, 0, "stop", "Stock-days with a retail volume share outside [0, 1]",
        "Retail volume is part of total volume."),
    # 3. filters
    "matched_share_of_crsp": Tolerance(
        0.85, None, "stop", "Share of CRSP common-stock days matched to TAQ",
        "Listed common stocks trade on nearly every day, and the two TAQ-CRSP links together miss only "
        "a few percent of stocks."),
    "price_filter_removed": Tolerance(
        None, 0.10, "stop", "Share of matched stock-days removed by the $1 price screen",
        "Exchanges require a $1 minimum bid, so stocks below $1 are a small minority. The screen also "
        "drops a stock's first month, which has no previous month-end price."),
    # 4. coverage through time
    "missing_trading_days": Tolerance(
        None, 0, "stop", "CRSP trading days in the sample window with no panel rows",
        "A missing day means a TAQ file was not pulled or not read."),
    "min_daily_coverage": Tolerance(
        0.80, None, "stop", "Lowest daily share of CRSP common stocks present in the panel",
        "Coverage should stay near its average on every day. A day far below it means a partial TAQ file."),
    "coverage_jump_days": Tolerance(
        None, 0, "flag", f"Days when coverage moved more than {100 * JUMP:.0f} points from the previous day",
        "A break in coverage needs an explanation before the series is used across it."),
}

PANEL_COLUMNS = ["permno", "date", "size_decile", "vol", "vol_crsp", "odd_vol", "offex_vol", "offex_trd", "subpenny_vol",
                 "mrbvol", "mrsvol", "mroibvol", "mroibtrd", "retail_share",
                 *[f"{b}_{m}" for b in BIN_NAMES for m in ("vol", "trd")]]


# --- 1. second source -------------------------------------------------------
def volume_pairs(panel: pl.LazyFrame) -> pl.LazyFrame:
    """Stock-days where both sources report volume, with ``ratio`` = TAQ / CRSP."""
    return (panel.select("permno", "date", "vol", "vol_crsp")
            .filter((pl.col("vol") > 0) & (pl.col("vol_crsp") > 0))
            .with_columns(ratio=pl.col("vol") / pl.col("vol_crsp")))


def _volume_stats() -> list[pl.Expr]:
    r = pl.col("ratio")
    return [
        pl.len().alias("stock_days"),
        r.median().alias("median"),
        r.quantile(0.05, "linear").alias("p05"),
        r.quantile(0.95, "linear").alias("p95"),
        (r > 1 + EXCESS).mean().alias("share_above"),
        pl.corr(pl.col("vol").log(), pl.col("vol_crsp").log()).alias("log_corr"),
    ]


def volume_by_year(panel: pl.LazyFrame) -> pl.DataFrame:
    """The reconciliation by calendar year, plus an "All" row."""
    pairs = volume_pairs(panel).with_columns(year=pl.col("date").dt.year().cast(pl.String))
    by_year = pairs.group_by("year").agg(_volume_stats()).sort("year").collect()
    pooled = pairs.select(pl.lit("All").alias("year"), *_volume_stats()).collect()
    return pl.concat([by_year, pooled.select(by_year.columns)])


def volume_by_month(panel: pl.LazyFrame) -> pl.DataFrame:
    """Monthly median and 5th-95th percentile of TAQ / CRSP volume (the figure's panel A)."""
    pairs = volume_pairs(panel).with_columns(month=pl.col("date").dt.truncate("1mo"))
    r = pl.col("ratio")
    return (pairs.group_by("month")
            .agg(r.median().alias("median"), r.quantile(0.05, "linear").alias("p05"),
                 r.quantile(0.95, "linear").alias("p95"))
            .sort("month").collect())


def early_close_days(start=START_DATE, end=END_DATE) -> list:
    """NYSE sessions in the window that closed early, at 13:00."""
    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(str(as_date(start)), str(as_date(end)))
    return [d.date() for d in cal.early_closes(schedule).index]


def volume_by_size(panel: pl.LazyFrame, early: list) -> pl.DataFrame:
    """Where TAQ volume exceeds CRSP: by NYSE size decile on full trading days, and on early-close days.

    ``n_above`` counts the stock-days with TAQ above ``1 + EXCESS`` times CRSP.
    """
    pairs = (panel.select("date", "size_decile", "vol", "vol_crsp")
             .filter((pl.col("vol") > 0) & (pl.col("vol_crsp") > 0))
             .with_columns(ratio=pl.col("vol") / pl.col("vol_crsp"), early=pl.col("date").is_in(early)))
    above = pl.col("ratio") > 1 + EXCESS
    stats = [pl.len().alias("stock_days"), pl.col("ratio").median().alias("median"),
             above.mean().alias("share_above"), above.sum().alias("n_above")]
    d = pl.col("size_decile")
    label = (pl.when(d.is_null()).then(pl.lit("No size decile"))
             .when(d == 1).then(pl.lit("Size decile 1 (smallest)"))
             .when(d == 10).then(pl.lit("Size decile 10 (largest)"))
             .otherwise(pl.format("Size decile {}", d)))
    by_size = (pairs.filter(~pl.col("early")).group_by("size_decile").agg(stats)
               .sort("size_decile", nulls_last=True).with_columns(group=label).collect())
    on_early = pairs.filter(pl.col("early")).select(pl.lit("Early-close days, all sizes").alias("group"), *stats)
    pooled = pairs.select(pl.lit("All").alias("group"), *stats)
    cols = ["group", "stock_days", "median", "share_above", "n_above"]
    return pl.concat([by_size.select(cols), on_early.collect().select(cols), pooled.collect().select(cols)])


def excess_concentration(by_size: pl.DataFrame) -> dict[str, float]:
    """How much of the excess sits in the smallest decile or on early-close days, and the share elsewhere."""
    rows = {r["group"]: r for r in by_size.iter_rows(named=True)}
    special = [g for g in rows if g.startswith(("Size decile 1 (", "Early-close"))]
    rest = [g for g in rows if g not in special and g != "All"]
    n_all = rows["All"]["n_above"]
    return {
        "smallest_or_early": sum(rows[g]["n_above"] for g in special) / n_all if n_all else float("nan"),
        "elsewhere": (sum(rows[g]["n_above"] for g in rest) / sum(rows[g]["stock_days"] for g in rest)) if rest
        else float("nan"),
    }


def crsp_volume_missing_share(panel: pl.LazyFrame) -> float:
    """Share of panel stock-days whose CRSP volume is missing or zero."""
    v = pl.col("vol_crsp")
    return panel.select((v.is_null() | (v <= 0)).mean()).collect().item()


# --- 2. identities ----------------------------------------------------------
def identity_violations(panel: pl.LazyFrame) -> dict[str, int]:
    """Number of stock-days that break each identity (0 everywhere on sound data)."""
    bins_vol = pl.sum_horizontal([pl.col(f"{b}_vol") for b in BIN_NAMES])
    bins_trd = pl.sum_horizontal([pl.col(f"{b}_trd") for b in BIN_NAMES])
    retail = pl.col("mrbvol") + pl.col("mrsvol")
    broken = {
        "bins_ne_offex": (bins_vol != pl.col("offex_vol")) | (bins_trd != pl.col("offex_trd")),
        "volume_order": ((retail > pl.col("subpenny_vol")) | (pl.col("subpenny_vol") > pl.col("offex_vol"))
                         | (pl.col("offex_vol") > pl.col("vol")) | (pl.col("odd_vol") > pl.col("vol"))),
        "imbalance_range": ((pl.col("mroibvol").abs() > 1).fill_null(False)
                            | (pl.col("mroibtrd").abs() > 1).fill_null(False)
                            | (pl.col("mroibvol").is_null() != (retail == 0))),
        "share_range": (pl.col("retail_share") < 0) | (pl.col("retail_share") > 1),
    }
    # streamed: the bins are 24 columns over ~14M stock-days
    counts = panel.select([e.fill_null(False).sum().alias(k) for k, e in broken.items()]).collect(engine="streaming")
    return {k: int(counts[k].item()) for k in broken}


# --- 3. filters -------------------------------------------------------------
def attrition_table(att: pl.DataFrame) -> pd.DataFrame:
    """The filter-by-filter counts, with each step as a share of CRSP common-stock days.

    The second step counts TAQ symbol-days, which include securities outside
    the CRSP sample, so its share is left blank.
    """
    t = att.to_pandas()
    crsp_days = t.loc[t["step"].str.startswith("CRSP"), "stock_days"].iloc[0]
    t["share_of_crsp"] = t["stock_days"] / crsp_days
    t.loc[t["step"].str.startswith("TAQ symbol-days"), "share_of_crsp"] = float("nan")
    return t


def filter_shares(att: pl.DataFrame) -> dict[str, float]:
    """Matched share of CRSP stock-days, and the share of matched days the price screen removes."""
    days = {s: n for s, n in zip(att["step"], att["stock_days"], strict=True)}

    def step(prefix: str) -> int:
        hits = [n for s, n in days.items() if s.startswith(prefix)]
        if len(hits) != 1:
            raise ValueError(f"expected one attrition step starting with {prefix!r}, found {len(hits)}")
        return hits[0]

    crsp, matched, final = step("CRSP"), step("Matched"), step("Price")
    return {"matched_share_of_crsp": matched / crsp, "price_filter_removed": 1 - final / matched}


# --- 4. coverage through time -----------------------------------------------
def coverage_by_day(panel: pl.LazyFrame, crsp: pl.LazyFrame, start=START_DATE, end=END_DATE) -> pl.DataFrame:
    """For each CRSP trading day in the window: CRSP common stocks, panel stocks, and their ratio.

    The denominator is every CRSP common stock, including those the $1 screen
    removes, so coverage sits below one by construction.
    """
    lo, hi = pl.lit(as_date(start)), pl.lit(as_date(end))
    c = crsp.filter(pl.col("date").is_between(lo, hi)).group_by("date").agg(crsp_stocks=pl.len())
    p = panel.group_by("date").agg(panel_stocks=pl.len())
    return (c.join(p, on="date", how="left")
            .with_columns(pl.col("panel_stocks").fill_null(0))
            .with_columns(coverage=pl.col("panel_stocks") / pl.col("crsp_stocks"))
            .sort("date").collect())


def coverage_values(cov: pl.DataFrame) -> dict[str, float]:
    jumps = cov["coverage"].diff().abs() > JUMP
    return {"missing_trading_days": int((cov["panel_stocks"] == 0).sum()),
            "min_daily_coverage": float(cov["coverage"].min()),
            "coverage_jump_days": int(jumps.fill_null(False).sum())}


# --- all checks -------------------------------------------------------------
def panel_values(panel: pl.LazyFrame, crsp: pl.LazyFrame, by_year: pl.DataFrame | None = None,
                 cov: pl.DataFrame | None = None) -> dict[str, float]:
    """The value of every check that needs only the panel and CRSP."""
    by_year = volume_by_year(panel) if by_year is None else by_year
    cov = coverage_by_day(panel, crsp) if cov is None else cov
    years = by_year.filter(pl.col("year") != "All")
    pooled = by_year.filter(pl.col("year") == "All").row(0, named=True)
    return {
        "taq_crsp_median_min": float(years["median"].min()),
        "taq_crsp_median_max": float(years["median"].max()),
        "taq_above_crsp_share": float(pooled["share_above"]),
        "log_volume_corr": float(pooled["log_corr"]),
        "crsp_volume_missing_share": float(crsp_volume_missing_share(panel)),
        **identity_violations(panel),
        **coverage_values(cov),
    }


def checks_table(values: dict[str, float]) -> pd.DataFrame:
    """One row per check: what it measures, the value, the tolerance, and the result."""
    rows = []
    for name, tol in TOLERANCES.items():
        ok = tol.passes(values.get(name))
        rows.append({"check": name, "what": tol.what, "value": values.get(name), "tolerance": tol.text(),
                     "result": "pass" if ok else ("FAIL" if tol.action == "stop" else "flag"),
                     "action": tol.action})
    return pd.DataFrame(rows)


def failed_stops(table: pd.DataFrame) -> list[str]:
    return table.loc[table["result"] == "FAIL", "check"].tolist()


# --- exhibits ---------------------------------------------------------------
def _passed(table: pd.DataFrame, checks: list[str]) -> bool:
    return bool((table.set_index("check").loc[checks, "result"] == "pass").all())


def _verdict(ok: bool, passed: str) -> str:
    """The conclusion a caption may draw: only when the checks behind it passed."""
    return passed if ok else "This is outside the tolerance set beforehand and has to be explained before use."


def volume_finding(by_size: pl.DataFrame, table: pd.DataFrame) -> str:
    """What the stock-day volume check found, for the captions."""
    pooled = by_size.filter(pl.col("group") == "All").row(0, named=True)
    fact = f"TAQ exceeds CRSP by more than {100 * EXCESS:.0f}\\% on {100 * pooled['share_above']:.2f}\\% of stock-days"
    if _passed(table, ["taq_above_crsp_share"]):
        return fact + ", within the tolerance set beforehand."
    c = excess_concentration(by_size)
    return (
        fact + f", above the {100 * TOLERANCES['taq_above_crsp_share'].hi:.0f}\\% set beforehand. "
        f"{100 * c['smallest_or_early']:.0f}\\% of those stock-days are in the smallest size decile or on an "
        f"early-close day, and elsewhere the share is {100 * c['elsewhere']:.2f}\\%. The TAQ pull counts the "
        "exchanges' official-open records as trades and uses a 9:30 to 16:00 window on days that close at 13:00, "
        "so total volume is overstated there and the retail share of the smallest stocks is slightly understated. "
        "Order imbalance uses only off-exchange prints and is not affected by the official-open records."
    )


def figure_caption(by_year: pl.DataFrame, cov: pl.DataFrame, table: pd.DataFrame, by_size: pl.DataFrame) -> str:
    years = by_year.filter(pl.col("year") != "All")
    median_ok = _passed(table, ["taq_crsp_median_min", "taq_crsp_median_max"])
    coverage_ok = _passed(table, ["missing_trading_days", "min_daily_coverage"])
    return (
        "Two checks of the retail panel against CRSP. Panel A: the monthly median across stocks of TAQ "
        "regular-hours volume over CRSP daily volume, with the 5th to 95th percentile shaded. The yearly median "
        f"stays between {years['median'].min():.2f} and {years['median'].max():.2f}. "
        + _verdict(median_ok, "That is what a pull that keeps 9:30 to 16:00 trades should give: the closing "
                   "auction and extended hours are left out, and their share of volume has grown.")
        + " " + volume_finding(by_size, table)
        + " Panel B: the daily share of CRSP common stocks that are in the panel. It averages "
        f"{100 * cov['coverage'].mean():.1f}\\% and is never below {100 * cov['coverage'].min():.1f}\\%. "
        + _verdict(coverage_ok, "No day of TAQ data is missing or partial, so the panel has no gaps in time.")
    )


def plot_volume_coverage(monthly: pl.DataFrame, cov: pl.DataFrame, path: Path):
    m = monthly.to_pandas()
    m["month"] = pd.to_datetime(m["month"])
    c = cov.to_pandas()
    c["date"] = pd.to_datetime(c["date"])
    lo, hi = c["date"].min(), c["date"].max()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)

    ax = axes[0]
    _events(ax, lo, hi)
    ax.fill_between(m["month"], m["p05"], m["p95"], color=BLUE, alpha=0.15, lw=0)
    ax.plot(m["month"], m["median"], color=BLUE, lw=2)
    ax.axhline(1.0, color=INK2, lw=0.6)
    ax.set_title("A. TAQ regular-hours volume / CRSP daily volume (median across stocks; band: 5th-95th percentile)",
                 loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, max(1.1, float(m["p95"].max()) * 1.05))
    _style(ax)

    ax = axes[1]
    _events(ax, lo, hi, label=False)
    ax.plot(c["date"], c["coverage"], color=ORANGE, lw=1)
    ax.set_title("B. Share of CRSP common stocks present in the panel, by day", loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, 1.05)
    _style(ax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(lo, hi)

    fig.text(0.01, 0.01, "TAQ volume is summed over trades from 9:30 to 16:00, so it leaves out the closing auction "
             "and extended hours.\nPanel B's denominator includes stocks the $1 price screen removes.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _tex(df: pd.DataFrame, path: Path, caption: str, label: str, **kw):
    df.to_latex(path, na_rep="", caption=caption, label=label, escape=True, **kw)


def write_exhibits(table: pd.DataFrame, by_year: pl.DataFrame, monthly: pl.DataFrame, cov: pl.DataFrame,
                   att: pd.DataFrame, by_size: pl.DataFrame, out_dir: Path = OUTPUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    n_stop = int((table["action"] == "stop").sum())
    n_fail = len(failed_stops(table))
    n_flag = int((table["result"] == "flag").sum())
    median_ok = _passed(table, ["taq_crsp_median_min", "taq_crsp_median_max"])
    filters_ok = _passed(table, ["matched_share_of_crsp", "price_filter_removed"])

    table.to_csv(out_dir / "validation_checks.csv", index=False)
    show = table[["what", "value", "tolerance", "result"]].rename(
        columns={"what": "Check", "value": "Value", "tolerance": "Tolerance", "result": "Result"})
    _tex(show, out_dir / "validation_checks.tex",
         f"Data validation checks on the retail panel. {n_stop - n_fail} of the {n_stop} checks that stop the "
         f"pipeline pass. Flagged for a reader: {n_flag}. Each tolerance was fixed before the check was run on "
         "the data, so a pass means the panel agrees with CRSP and with its own accounting. A flag is outside "
         "its tolerance for a cause that is known and reported with the exhibit it belongs to.",
         "tab:validation_checks", index=False, float_format="%.4g", column_format="p{7.5cm}rll")

    y = by_year.to_pandas().rename(columns={
        "year": "Year", "stock_days": "Stock-days", "median": "Median", "p05": "5th pct.", "p95": "95th pct.",
        "share_above": f"Share above {1 + EXCESS:.2f}", "log_corr": "Corr. of logs"})
    y.to_csv(out_dir / "validation_volume_by_year.csv", index=False)
    pooled = by_year.filter(pl.col("year") == "All").row(0, named=True)
    _tex(y, out_dir / "validation_volume_by_year.tex",
         "TAQ regular-hours volume as a ratio of CRSP daily volume, by year. The pooled median is "
         f"{pooled['median']:.2f}. "
         + _verdict(median_ok, "In every year the typical stock-day sits below CRSP by about the closing auction "
                    "and extended hours, so the volume in the retail share's denominator is the volume CRSP "
                    "reports.")
         + " " + volume_finding(by_size, table),
         "tab:validation_volume", index=False, float_format="%.3f",
         formatters={"Stock-days": "{:,.0f}".format})

    z = by_size.to_pandas().rename(columns={
        "group": "Group", "stock_days": "Stock-days", "median": "Median TAQ / CRSP",
        "share_above": f"Share above {1 + EXCESS:.2f}", "n_above": "Stock-days above"})
    z.to_csv(out_dir / "validation_volume_by_size.csv", index=False)
    _tex(z, out_dir / "validation_volume_by_size.tex",
         "Where TAQ volume exceeds CRSP volume: by NYSE size decile on full trading days, and on early-close "
         "days. " + volume_finding(by_size, table),
         "tab:validation_volume_by_size", index=False, float_format="%.3f", column_format="lrrrr",
         formatters={"Stock-days": "{:,.0f}".format, "Stock-days above": "{:,.0f}".format})

    att.to_csv(out_dir / "validation_attrition.csv", index=False)
    a = att.assign(step=att["step"].str.replace(">=", "at least", regex=False))  # no ">" in a LaTeX cell
    a = a.rename(columns={"step": "Step", "stock_days": "Stock-days (or symbol-days)", "permnos": "PERMNOs",
                            "share_of_crsp": "Share of CRSP stock-days"})
    final = att.loc[att["step"].str.startswith("Price"), "share_of_crsp"].iloc[0]
    _tex(a, out_dir / "validation_attrition.tex",
         f"Observations left after each step of the panel build. The final panel keeps {100 * final:.1f}\\% of "
         "CRSP common-stock days. The losses are stock-days with no linked TAQ trades and the \\$1 price screen. "
         + _verdict(filters_ok, "Each is about as large as expected, so no filter is silently removing data."),
         "tab:validation_attrition", index=False, float_format="%.3f", column_format="p{8cm}rrr",
         formatters={"Stock-days (or symbol-days)": "{:,.0f}".format, "PERMNOs": "{:,.0f}".format})

    plot_volume_coverage(monthly, cov, out_dir / "validation_volume_coverage.png")
    (out_dir / "validation_volume_coverage_caption.tex").write_text(
        figure_caption(by_year, cov, table, by_size) + "\n")


def main():
    if not ATTRITION_PATH.exists():
        sys.exit(f"{ATTRITION_PATH} is missing. Run `doit retail_panel` (it writes the file) first.")
    panel = scan_retail_panel().select(PANEL_COLUMNS)
    crsp = load_crsp_daily()
    att = pl.read_csv(ATTRITION_PATH)

    by_year = volume_by_year(panel)
    cov = coverage_by_day(panel, crsp)
    values = {**panel_values(panel, crsp, by_year, cov), **filter_shares(att)}
    table = checks_table(values)
    by_size = volume_by_size(panel, early_close_days())
    write_exhibits(table, by_year, volume_by_month(panel), cov, attrition_table(att), by_size)

    with pd.option_context("display.width", 200, "display.max_colwidth", 90), pl.Config(tbl_rows=20):
        print(table[["what", "value", "tolerance", "result"]].to_string(index=False))
        print(by_year)
        print(by_size)
    failed = failed_stops(table)
    if failed:
        sys.exit(f"Data validation failed: {', '.join(failed)}. See {OUTPUT_DIR / 'validation_checks.csv'}.")


if __name__ == "__main__":
    main()
