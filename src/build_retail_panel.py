"""Build the stock-day retail trade panel (the data-cleaning deliverable).

Inputs
------
* DATA_DIR/taq_retail/YYYY/YYYYMMDD.parquet  (pull_taq_retail.py)
* DATA_DIR/crsp_daily/YYYY.parquet           (pull_crsp_daily.py)

Steps (BJZZ Section I.A)
------------------------
1. CRSP common stocks (share code 10/11 equivalent) on NYSE/Amex/Nasdaq. The
   CRSP pull is already screened.
2. **Share classes.** Each share class (PERMNO) is its own stock: order flow is
   per traded security (e.g. BRK.A vs BRK.B, GOOG vs GOOGL). Firm-level market
   equity, summed over a PERMCO's classes on each date, is used only for size
   deciles, as in the Fama-French convention. ``cap`` is firm-level ME;
   ``cap_sec`` is the security's own ME.
3. TAQ symbols carry a CRSP PERMNO from the WRDS daily TAQ-CRSP link, attached
   server-side. Where it has none (it ends 2024-12-31 and misses ~4% of stocks
   in every year), the CUSIP link from ``build_taq_cusip_link.py`` is used;
   ``from_cusip`` flags those stock-days. A symbol-day mapped to more than one PERMNO is
   ambiguous and dropped (the WRDS link maps the TDS symbol to both of its
   share classes in 2010-2011). Several symbols mapped to one PERMNO on a day
   are summed.
4. Require |price| >= $1 at the previous month-end.
5. Size deciles: NYSE breakpoints of firm-level ME at the previous month-end,
   applied to all stocks in the current month.
6. Retail measures (BJZZ eqs. 1-2):
       mroibvol = (mrbvol - mrsvol) / (mrbvol + mrsvol)
       mroibtrd = (mrbtrd - mrstrd) / (mrbtrd + mrstrd)
   undefined (null) on days with no identified retail trades.
   Retail volume share = (mrbvol + mrsvol) / vol, where vol is all TAQ volume
   for the stock-day (regular hours, all venues).

Key uniqueness is asserted for CRSP (permno, date), the monthly screens, the
CUSIP link and the final panel, so a join that duplicates rows raises an
error instead.

The pulled TAQ data hold Z-bin counts and volumes (see
``retail_classification``). The BJZZ columns (``mrbvol`` etc.) are derived
from the bins with the paper's cutoff, ``retail_measures(4)``. The bin columns
stay in the panel, so other cutoffs can be computed from the panel directly,
e.g. ``panel.with_columns(retail_measures(3, suffix="_c3"))``.

Odd lots (< 100 shares) appear on the consolidated tape only from December
2013. ``*_rl`` columns drop odd lots from both the retail trades and the
denominator (``vol - odd_vol``), giving series that are consistent through time.

Outputs: DATA_DIR/retail_panel/YYYY.parquet (+ _complete), OUTPUT_DIR/panel_attrition.csv
"""

from __future__ import annotations

import argparse
import shutil
from datetime import date
from pathlib import Path

import polars as pl

from build_taq_cusip_link import LINK_PATH as CUSIP_LINK_PATH
from build_taq_cusip_link import attach_cusip_permno
from pull_crsp_daily import load_crsp_daily
from pull_taq_retail import load_taq_retail
from retail_classification import AGG_COLUMNS, retail_measures
from settings import config
from wrds_utils import as_date

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
START_DATE = as_date(config("START_DATE"))  # .env may give a string
END_DATE = as_date(config("END_DATE"))  # .env may give a string
PAPER_END_DATE = as_date(config("PAPER_END_DATE"))  # .env may give a string

MIN_PRICE = 1.0
PANEL_DIR = DATA_DIR / "retail_panel"  # one parquet per year
SYMBOL_KEY = ["date", "sym_root", "sym_suffix"]
WRDS_LINK_END = date(2024, 12, 31)  # last date of wrdsapps_link_crsp_taqm.taqmclink


def assert_unique(df: pl.DataFrame | pl.LazyFrame, keys: list[str], name: str):
    """Raise if ``keys`` do not uniquely identify rows (pandas validate= analogue)."""
    lf = df.lazy() if isinstance(df, pl.DataFrame) else df
    dups = lf.group_by(keys).len().filter(pl.col("len") > 1).select(pl.len()).collect().item()
    if dups:
        raise ValueError(f"{name}: {dups:,} duplicated {keys} keys")


def add_firm_cap(crsp: pl.LazyFrame) -> pl.LazyFrame:
    """Keep every share class; set ``cap`` to firm-level ME (sum over the PERMCO-date)."""
    by_firm = ["permco", "date"]
    return crsp.with_columns(
        cap_sec=pl.col("cap"),
        cap=pl.when(pl.col("cap").count().over(by_firm) > 0).then(pl.col("cap").sum().over(by_firm)),
    )


def apply_cusip_link(taq: pl.LazyFrame, link: pl.LazyFrame | None) -> pl.LazyFrame:
    """Use the WRDS-link PERMNO where present, else the CUSIP link; flag ``from_cusip``."""
    if link is None:
        return taq.with_columns(from_cusip=pl.lit(False))
    return (
        attach_cusip_permno(taq, link)
        .with_columns(from_cusip=pl.col("permno").is_null() & pl.col("permno_cusip").is_not_null())
        .with_columns(permno=pl.coalesce("permno", "permno_cusip"))
        .drop("permno_cusip")
    )


def taq_by_permno(taq: pl.LazyFrame, keep: pl.LazyFrame | None = None) -> pl.LazyFrame:
    """Sum symbol-level aggregates to PERMNO-day.

    In order: drop unlinked symbols; drop exact duplicate link rows (a repeated
    link row would otherwise double the volume); drop symbol-days linked to more
    than one PERMNO, judged on *all* linked PERMNOs before any sample filter, so
    a symbol shared by a common stock and some other security is dropped rather
    than credited to the common stock; then keep PERMNOs in ``keep``
    (permno, date) and sum.
    """
    linked = (
        taq.filter(pl.col("permno").is_not_null())
        .unique(subset=[*SYMBOL_KEY, "permno"], keep="first")
        .filter(pl.col("permno").n_unique().over(SYMBOL_KEY) == 1)
    )
    if keep is not None:
        linked = linked.join(keep.select("permno", "date"), on=["permno", "date"], how="semi")
    extra = [pl.col("from_cusip").any()] if "from_cusip" in linked.collect_schema().names() else []
    return linked.group_by("permno", "date").agg(pl.col(AGG_COLUMNS).sum(), *extra)


def monthly_screens(crsp: pl.LazyFrame) -> pl.LazyFrame:
    """Prior month-end price and NYSE size decile, keyed to the *following* month.

    Uses the last non-missing price and firm-level cap in the month, so one
    missing final-day price does not fail the $1 screen. NYSE breakpoints count
    each firm (PERMCO) once: ``cap`` is already firm-level, so a firm with two
    NYSE share classes would otherwise enter the breakpoints twice.
    """
    month_end = (
        crsp.with_columns(month=pl.col("date").dt.truncate("1mo"))
        .sort("permno", "date")
        .group_by("permno", "month")
        .agg(
            permco=pl.col("permco").last(),
            me_prc=pl.col("prc").abs().drop_nulls().last(),
            me_cap=pl.col("cap").drop_nulls().last(),
            me_exch=pl.col("primaryexch").last(),
        )
    )
    probs = [i / 10 for i in range(1, 10)]
    bps = (
        month_end.filter((pl.col("me_exch") == "N") & pl.col("me_cap").is_not_null())
        .unique(subset=["permco", "month"], keep="first")
        .group_by("month")
        .agg([pl.col("me_cap").quantile(q, interpolation="linear").alias(f"bp{i}")
              for i, q in enumerate(probs, 1)])
    )
    decile = pl.lit(1, dtype=pl.Int8)
    for i in range(1, 10):
        decile = decile + (pl.col("me_cap") > pl.col(f"bp{i}")).cast(pl.Int8)
    return (
        month_end.join(bps, on="month", how="left")
        .with_columns(size_decile=pl.when(pl.col("me_cap").is_not_null()).then(decile))
        .select(
            "permno",
            month=pl.col("month").dt.offset_by("1mo"),  # screen applies next month
            lag_me_prc=pl.col("me_prc"),
            lag_me_cap=pl.col("me_cap"),
            size_decile=pl.col("size_decile"),
        )
    )


def _ratio(num, den):
    return pl.when(den > 0).then(num / den).otherwise(None)


def _count(lf: pl.LazyFrame | pl.DataFrame, step: str) -> dict:
    """Attrition row. ``permnos`` is a set so rows from separate years can be combined."""
    c = lf.lazy().select(n=pl.len(), permnos=pl.col("permno").drop_nulls().unique().implode()).collect()
    return {"step": step, "stock_days": c["n"].item(), "permnos": set(c["permnos"].item().to_list())}


def _combine_attrition(per_year: list[list[dict]]) -> pl.DataFrame:
    """Sum stock-days and union PERMNOs over yearly attrition lists (same steps in each)."""
    rows = []
    for steps in zip(*per_year, strict=True):
        rows.append({"step": steps[0]["step"],
                     "stock_days": sum(s["stock_days"] for s in steps),
                     "permnos": len(set().union(*(s["permnos"] for s in steps)))})
    return pl.DataFrame(rows)


def build_retail_panel(start=START_DATE, end=END_DATE, data_dir=DATA_DIR, attrition=None):
    """Build the panel. If ``attrition`` is a list, sample-attrition rows are appended to it."""
    lo, hi = pl.lit(as_date(start)), pl.lit(as_date(end))
    crsp_all = load_crsp_daily(data_dir)
    crsp_window = crsp_all.filter(pl.col("date").is_between(lo, hi))
    crsp = add_firm_cap(crsp_all)  # full range: screens need the lead-in month
    cusip_link = pl.scan_parquet(CUSIP_LINK_PATH) if CUSIP_LINK_PATH.exists() else None
    if cusip_link is None:
        print(f"WARNING: {CUSIP_LINK_PATH.name} missing (run build_taq_cusip_link.py); using the WRDS link "
              f"only, which misses ~4% of stocks and ends {WRDS_LINK_END}")
    taq = apply_cusip_link(load_taq_retail(data_dir, start, end), cusip_link)

    assert_unique(crsp_all, ["permno", "date"], "CRSP daily")
    if cusip_link is not None:
        assert_unique(cusip_link, ["date", "symkey"], "CUSIP link")

    screens = monthly_screens(crsp)
    assert_unique(screens, ["permno", "month"], "monthly screens")
    taq_permno = taq_by_permno(taq, keep=crsp).with_columns(retail_measures())

    b, s = pl.col("mrbvol"), pl.col("mrsvol")
    bt, st = pl.col("mrbtrd"), pl.col("mrstrd")
    rl_b = pl.col("mrbvol") - pl.col("odd_mrbvol")
    rl_s = pl.col("mrsvol") - pl.col("odd_mrsvol")
    rl_bt = pl.col("mrbtrd") - pl.col("odd_mrbtrd")
    rl_st = pl.col("mrstrd") - pl.col("odd_mrstrd")

    joined = taq_permno.join(crsp, on=["permno", "date"], how="inner")
    panel = (
        joined.with_columns(month=pl.col("date").dt.truncate("1mo"))
        .join(screens, on=["permno", "month"], how="left")
        .filter(pl.col("lag_me_prc") >= MIN_PRICE)
        .with_columns(
            prc=pl.col("prc").abs(),
            midquote=pl.when((pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid")))
            .then((pl.col("bid") + pl.col("ask")) / 2),
            mroibvol=_ratio(b - s, b + s),
            mroibtrd=_ratio(bt - st, bt + st),
            mroibvol_rl=_ratio(rl_b - rl_s, rl_b + rl_s),
            mroibtrd_rl=_ratio(rl_bt - rl_st, rl_bt + rl_st),
            retail_vol=b + s,
            retail_share=_ratio(b + s, pl.col("vol")),
            retail_share_rl=_ratio(rl_b + rl_s, pl.col("vol") - pl.col("odd_vol")),
            retail_trd_share=_ratio(bt + st, pl.col("trd")),
            offex_share=_ratio(pl.col("offex_vol"), pl.col("vol")),
            subpenny_share=_ratio(pl.col("subpenny_vol"), pl.col("vol")),
            paper_sample=pl.col("date") <= pl.lit(PAPER_END_DATE).cast(pl.Date),
        )
        .drop("month")
        .sort("permno", "date")
        .collect()
    )
    assert_unique(panel, ["permno", "date"], "retail panel")

    if attrition is not None:
        linked = taq.filter(pl.col("permno").is_not_null())
        attrition += [
            _count(crsp_window, "CRSP common stocks, NYSE/Amex/Nasdaq"),
            {**_count(linked, ""), "step": "TAQ symbol-days linked to a PERMNO"},
            _count(taq_permno, "TAQ PERMNO-days (CRSP sample, ambiguous symbol links dropped)"),
            _count(joined, "Matched TAQ x CRSP"),
            _count(panel, "Price >= $1 at previous month-end (final panel)"),
        ]
    return panel


def write_retail_panel(start=START_DATE, end=END_DATE, panel_dir=PANEL_DIR, data_dir=DATA_DIR) -> pl.DataFrame:
    """Build the panel one calendar year at a time into ``panel_dir/YYYY.parquet``.

    The full 2010-2025 panel (~15M rows x ~100 columns) needs ~40 GB to build
    in one pass and ~11 GB to hold, so each year is built and written
    separately. Read the folder as one table with ``scan_retail_panel()`` /
    ``load_retail_panel(columns=...)``. Rows are sorted by (permno, date)
    within each year; sort after selecting columns if a computation needs one
    stock's whole history in order. The years are written to a temporary
    folder that replaces ``panel_dir`` only once all years succeed, followed by
    a ``_complete`` marker. Returns the combined attrition table.
    """
    start, end = as_date(start), as_date(end)
    panel_dir = Path(panel_dir)
    tmp_dir = panel_dir.with_name(panel_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    per_year = []
    for year in range(start.year, end.year + 1):
        lo, hi = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        steps: list[dict] = []
        panel = build_retail_panel(lo, hi, data_dir=data_dir, attrition=steps)
        panel.write_parquet(tmp_dir / f"{year}.parquet")
        print(f"{year}: {panel.height:,} stock-days, {panel['permno'].n_unique():,} permnos", flush=True)
        per_year.append(steps)
        del panel
    if panel_dir.exists():
        shutil.rmtree(panel_dir)
    tmp_dir.rename(panel_dir)
    (panel_dir / "_complete").touch()
    return _combine_attrition(per_year)


def scan_retail_panel(data_dir=DATA_DIR) -> pl.LazyFrame:
    """The panel as one lazy table (all yearly files)."""
    return pl.scan_parquet(Path(data_dir) / PANEL_DIR.name / "*.parquet")


def load_retail_panel(data_dir=DATA_DIR, columns: list[str] | None = None) -> pl.DataFrame:
    """Read the panel. Pass ``columns`` for the full sample: all columns need ~11 GB of memory."""
    lf = scan_retail_panel(data_dir)
    return (lf.select(columns) if columns is not None else lf).collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=START_DATE.strftime("%Y-%m-%d"))
    p.add_argument("--end", default=END_DATE.strftime("%Y-%m-%d"))
    a = p.parse_args()
    att = write_retail_panel(a.start, a.end)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    att.write_csv(OUTPUT_DIR / "panel_attrition.csv")
    with pl.Config(tbl_rows=20, fmt_str_lengths=60, thousands_separator=True):
        print(att)
    s = scan_retail_panel().select(pl.len(), pl.col("date").min().alias("lo"), pl.col("date").max().alias("hi"))
    print(s.collect().row(0), "->", PANEL_DIR)
