"""Build the CUSIP-based TAQ symbol -> CRSP PERMNO link (fallback to the WRDS link).

The WRDS daily TAQ-CRSP link ends 2024-12-31 and, in every year, misses about
4% of CRSP common stocks (e.g. Nasdaq share-class symbols such as Comcast,
CMCS A). This link fills those gaps:

1. Each daily TAQ master record gives a symbol and its CUSIP. The symbol is
   keyed as ``symkey`` = symbol without spaces (CMCSA), which matches the trade
   files' ``sym_root || sym_suffix`` under both master symbol formats.
2. The 8-character CUSIP is matched to CRSP's security history
   (``crsp.stksecurityinfohist``) valid on that date.
3. A (date, symkey) that matches more than one PERMNO is dropped.

Some early years have no master file on some days (2010: 114 of 252 days, with
gaps of up to 74 days). A trade day then uses the most recent master within
``MAX_STALENESS`` (92 days).

The panel uses the WRDS link where it exists and this link otherwise. Both
are compared on CRSP common-stock days for VALIDATION_YEARS (one year in each
master symbol format).

Inputs (pull_taq_master.py, pull_crsp_daily.py): taq_master/, crsp_secinfo,
taqmclink_YYYY, crsp_daily/.
Outputs: DATA_DIR/taq_cusip_link.parquet, OUTPUT_DIR/cusip_link_validation.csv
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from pull_taq_master import VALIDATION_YEARS, load_taq_master
from settings import config
from wrds_utils import write_parquet_atomic

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
LINK_PATH = DATA_DIR / "taq_cusip_link.parquet"
# WRDS has no master file for 74, 54, and 63 straight days in 2010. Symbol -> CUSIP
# mappings rarely change, and a stale match can only point to a PERMNO that is in
# CRSP on the trade date (the panel inner-joins CRSP), so a quarter is safe.
MAX_STALENESS = "92d"


def symkey_expr(root="sym_root", suffix="sym_suffix") -> pl.Expr:
    return pl.concat_str(pl.col(root), pl.col(suffix).fill_null("")).str.replace_all(" ", "", literal=True)


def build_cusip_link(master: pl.LazyFrame, secinfo: pl.LazyFrame) -> pl.LazyFrame:
    """One PERMNO per (master date, symkey); ambiguous keys dropped."""
    return (
        master.filter(pl.col("cusip8").is_not_null())
        .select("date", "symkey", "cusip8")
        .join(secinfo.select("permno", "cusip", "secinfostartdt", "secinfoenddt"),
              left_on="cusip8", right_on="cusip", how="inner")
        .filter(pl.col("date").is_between(pl.col("secinfostartdt"), pl.col("secinfoenddt")))
        .select("date", "symkey", "permno")
        .unique()
        .filter(pl.col("permno").n_unique().over("date", "symkey") == 1)
    )


def attach_cusip_permno(df: pl.LazyFrame, link: pl.LazyFrame) -> pl.LazyFrame:
    """Add ``permno_cusip`` to rows with (date, sym_root, sym_suffix).

    Each trade date is mapped to the latest master *file* on or before it (within
    MAX_STALENESS), then (master_date, symkey) is looked up exactly. A symbol that
    the latest master drops, reassigns, or leaves ambiguous therefore gets no
    PERMNO, rather than inheriting one from an older master.
    """
    master_dates = link.select(master_date="date").unique().sort("master_date")
    trade_dates = df.select("date").unique().sort("date")
    date_map = trade_dates.join_asof(master_dates, left_on="date", right_on="master_date",
                                     strategy="backward", tolerance=MAX_STALENESS)
    return (
        df.with_columns(symkey=symkey_expr())
        .join(date_map, on="date", how="left")
        .join(link.select(master_date="date", symkey="symkey", permno_cusip="permno"),
              on=["master_date", "symkey"], how="left")
        .drop("symkey", "master_date")
    )


def validate_against_wrds(wrds_link: pl.LazyFrame, link: pl.LazyFrame,
                          common_stock_days: pl.LazyFrame) -> dict:
    """Compare the two links on the WRDS link's symbol-days for CRSP common stocks."""
    keep = common_stock_days.select("permno", "date")
    w = wrds_link.join(keep, on=["permno", "date"], how="semi")
    both = attach_cusip_permno(w, link).collect()
    n = both.height
    agree = (both["permno"] == both["permno_cusip"]).sum()
    missing = both["permno_cusip"].is_null().sum()
    return {"wrds_symbol_days": n, "agree": agree / n, "differ": (n - agree - missing) / n,
            "cusip_missing": missing / n}


def coverage_gain(link: pl.LazyFrame, wrds_link: pl.LazyFrame, crsp_days: pl.LazyFrame) -> dict:
    """Share of CRSP common-stock PERMNO-days linked by WRDS alone vs. WRDS + CUSIP."""
    crsp = crsp_days.select("permno", "date", "cap")
    wrds_p = wrds_link.select("permno", "date").unique()
    days = wrds_link.select("date").unique()
    cus_p = link.join(days, on="date", how="semi").select("permno", "date").unique()
    c = (crsp.join(days, on="date", how="semi")
         .join(wrds_p.with_columns(w=pl.lit(True)), on=["permno", "date"], how="left")
         .join(cus_p.with_columns(c=pl.lit(True)), on=["permno", "date"], how="left")
         .with_columns(pl.col("w", "c").fill_null(False))
         .select(wrds=pl.col("w").mean(), wrds_or_cusip=(pl.col("w") | pl.col("c")).mean(),
                 cap_wrds=(pl.col("cap") * pl.col("w")).sum() / pl.col("cap").sum(),
                 cap_wrds_or_cusip=(pl.col("cap") * (pl.col("w") | pl.col("c"))).sum() / pl.col("cap").sum())
         .collect())
    return c.row(0, named=True)


def main():
    master = load_taq_master()
    secinfo = pl.scan_parquet(DATA_DIR / "crsp_secinfo.parquet")
    link = build_cusip_link(master, secinfo).collect().sort("date", "symkey")
    write_parquet_atomic(link, LINK_PATH)
    print(f"CUSIP link: {link.height:,} (date, symbol) rows, {link['date'].min()} .. {link['date'].max()}, "
          f"{link['date'].n_unique():,} master days")

    rows = []
    for y in VALIDATION_YEARS:
        wrds_link = pl.scan_parquet(DATA_DIR / f"taqmclink_{y}.parquet")
        crsp = pl.scan_parquet(DATA_DIR / "crsp_daily" / f"{y}.parquet")
        v = validate_against_wrds(wrds_link, link.lazy(), crsp)
        g = coverage_gain(link.lazy(), wrds_link, crsp)
        rows.append({"year": y, **v, **{f"coverage_{k}": val for k, val in g.items()}})
    report = pl.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report.write_csv(OUTPUT_DIR / "cusip_link_validation.csv")
    with pl.Config(tbl_cols=20, float_precision=4, thousands_separator=True, tbl_width_chars=200):
        print(report)


if __name__ == "__main__":
    main()
