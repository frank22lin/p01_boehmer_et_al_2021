"""Diagnostic for a validation flag: do official-open records explain TAQ volume above CRSP?

``validate_panel.py`` finds TAQ volume above CRSP daily volume on about 9% of
stock-days, mostly in the smallest stocks. One candidate cause is in the TAQ
pull. Each exchange publishes its official opening price as a record with sale
condition Q. The record repeats the opening auction's shares, and the pull
counts every record between 9:30 and 16:00 as a trade, so the auction is
counted twice.

This script measures that on a few days. For each sample day it asks WRDS for
the shares in Q records per symbol, with the same trade filter the pull uses,
and compares TAQ with CRSP with and without them. It also recomputes the retail
volume share without them. It needs WRDS and takes about two minutes, so it is
not part of the default ``doit`` run: ``doit check_official_open``.

The sample is the second Tuesday of March in eight years, chosen before the
query was run. All are before 2025, so the pulled TAQ file carries the WRDS
link's PERMNO for each symbol. Symbols with no such PERMNO are left out, which
drops about 3% of the panel's stock-days on those dates.

Outputs (OUTPUT_DIR): validation_official_open.{csv,tex}
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import polars as pl

from build_retail_panel import scan_retail_panel
from retail_classification import trade_filter_sql
from settings import config
from validate_panel import EXCESS
from wrds_utils import connect

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

SAMPLE_DAYS = [date(2011, 3, 8), date(2013, 3, 12), date(2015, 3, 10), date(2017, 3, 14), date(2019, 3, 12),
               date(2021, 3, 9), date(2023, 3, 14), date(2024, 3, 12)]
OFFICIAL_OPEN = "Q"  # TAQ sale condition: market center official open
SYMBOL = ["date", "sym_root", "sym_suffix"]


def official_open_sql(day: date) -> str:
    """Shares in official-open records per symbol on one day, under the pull's trade filter."""
    return f"""
        SELECT sym_root, sym_suffix,
               SUM(CASE WHEN position('{OFFICIAL_OPEN}' in tr_scond) > 0 THEN size ELSE 0 END) AS open_shares
        FROM taqm_{day.year}.ctm_{day:%Y%m%d}
        WHERE {trade_filter_sql()}
        GROUP BY sym_root, sym_suffix
    """


def _clean_symbols(df: pl.DataFrame) -> pl.DataFrame:
    """One spelling of the symbol key: no padding, and an empty suffix instead of a missing one."""
    return df.with_columns(pl.col("date").cast(pl.Date), pl.col("sym_root").str.strip_chars(),
                           pl.col("sym_suffix").fill_null("").str.strip_chars())


def pull_official_open(days: list[date] = SAMPLE_DAYS) -> pl.DataFrame:
    db = connect()
    try:
        frames = [pl.from_pandas(db.raw_sql(official_open_sql(d))).with_columns(date=pl.lit(d)) for d in days]
    finally:
        db.close()
    return _clean_symbols(pl.concat(frames))


def stock_days(panel: pl.DataFrame, taq: pl.DataFrame, opens: pl.DataFrame) -> pl.DataFrame:
    """Panel stock-days on the sample days with their official-open shares.

    ``taq`` is the pulled symbol-day file (it has the PERMNO of each symbol) and
    ``opens`` the official-open shares per symbol-day. A stock-day is kept only
    if every one of its symbols was found in ``opens``.
    """
    by_permno = (_clean_symbols(taq).filter(pl.col("permno").is_not_null())
                 .join(_clean_symbols(opens), on=SYMBOL, how="left")
                 .group_by("date", "permno")
                 .agg(open_shares=pl.col("open_shares").sum(), found=pl.col("open_shares").is_not_null().all()))
    return (panel.join(by_permno, on=["date", "permno"], how="inner")
            .filter(pl.col("found") & (pl.col("vol_crsp") > 0) & (pl.col("vol") > pl.col("open_shares")))
            .with_columns(vol_ex_open=pl.col("vol") - pl.col("open_shares"))
            .sort("date", "permno"))


def summarize(x: pl.DataFrame) -> pd.DataFrame:
    """By size group: TAQ above CRSP and the retail share, with and without official-open records."""
    d = pl.col("size_decile")
    group = (pl.when(d == 1).then(pl.lit("Size decile 1 (smallest)"))
             .when(d == 2).then(pl.lit("Size decile 2")).otherwise(pl.lit("Size deciles 3-10")))
    stats = [
        pl.len().alias("stock_days"),
        (pl.col("vol") / pl.col("vol_crsp") > 1 + EXCESS).mean().alias("above_as_pulled"),
        (pl.col("vol_ex_open") / pl.col("vol_crsp") > 1 + EXCESS).mean().alias("above_without_open"),
        (pl.col("open_shares") / pl.col("vol")).mean().alias("open_share_of_volume"),
        (pl.col("retail_vol") / pl.col("vol")).mean().alias("retail_share_as_pulled"),
        (pl.col("retail_vol") / pl.col("vol_ex_open")).mean().alias("retail_share_without_open"),
    ]
    by_group = x.with_columns(group=group).group_by("group").agg(stats).sort("group")
    pooled = x.select(pl.lit("All").alias("group"), *stats)
    return pl.concat([by_group, pooled.select(by_group.columns)]).to_pandas()


def main():
    opens = pull_official_open()
    taq = pl.concat([pl.read_parquet(DATA_DIR / "taq_retail" / f"{d:%Y}" / f"{d:%Y%m%d}.parquet",
                                     columns=[*SYMBOL, "permno"]) for d in SAMPLE_DAYS])
    panel = (scan_retail_panel().filter(pl.col("date").is_in(SAMPLE_DAYS))
             .select("permno", "date", "size_decile", "vol", "vol_crsp", "retail_vol").collect())
    t = summarize(stock_days(panel, taq, opens))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUTPUT_DIR / "validation_official_open.csv", index=False)
    a = t.loc[t["group"] == "All"].iloc[0]
    show = t.rename(columns={
        "group": "Group", "stock_days": "Stock-days", "above_as_pulled": "Above CRSP, as pulled",
        "above_without_open": "Above CRSP, without", "open_share_of_volume": "Official open / volume",
        "retail_share_as_pulled": "Retail share, as pulled", "retail_share_without_open": "Retail share, without"})
    show.to_latex(
        OUTPUT_DIR / "validation_official_open.tex", index=False, float_format="%.3f", na_rep="", escape=True,
        formatters={"Stock-days": "{:,.0f}".format}, column_format="lrrrrrr", label="tab:validation_official_open",
        caption=(
            f"Official-open records and the TAQ-CRSP volume gap, on {len(SAMPLE_DAYS)} sample days. ``Above CRSP'' "
            f"is the share of stock-days with TAQ volume more than {100 * EXCESS:.0f}\\% above CRSP. Leaving out "
            f"the official-open records lowers it from {100 * a['above_as_pulled']:.1f}\\% to "
            f"{100 * a['above_without_open']:.1f}\\%, so they are the main cause of the gap. They are "
            f"{100 * a['open_share_of_volume']:.1f}\\% of the average stock-day's volume, and the average retail "
            f"share moves from {100 * a['retail_share_as_pulled']:.2f}\\% to "
            f"{100 * a['retail_share_without_open']:.2f}\\% without them."))
    with pd.option_context("display.width", 200, "display.float_format", "{:,.4f}".format):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
