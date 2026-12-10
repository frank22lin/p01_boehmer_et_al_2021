"""Pull CRSP daily stock data (CIZ format, crsp.dsf_v2) for the BJZZ sample.

Sample screen (BJZZ Section I.A): common stocks (legacy share code 10/11)
listed on the NYSE, NYSE MKT/Amex, or Nasdaq. In the CIZ format, share code
10/11 maps to

    securitytype = 'EQTY', securitysubtype = 'COM', sharetype = 'NS',
    usincflg = 'Y', issuertype IN ('ACOR', 'CORP')

and listing exchange to primaryexch IN ('N', 'A', 'Q'), keeping regular-way
trading (conditionaltype 'RW'/'NW', tradingstatusflg 'A'). See the Tidy Finance
CRSP v2 guide: https://www.tidy-finance.org/blog/crsp-v2-update/

The $1 minimum-price screen at the previous month-end is applied later, in
``build_retail_panel.py``, and the Fama-MacBeth controls in
``oib_predictability.py`` need the return over months m-7..m-2, so this pull
starts LEAD_IN_MONTHS = 7 months before START_DATE.

Output: DATA_DIR/crsp_daily/YYYY.parquet (one file per year, resumable).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import polars as pl
import wrds

from settings import config
from wrds_utils import (
    as_date,
    connect,
    mark_complete,
    parquet_covers,
    write_parquet_atomic,
)

DATA_DIR = Path(config("DATA_DIR"))
START_DATE = as_date(config("START_DATE"))  # .env may give a string
END_DATE = as_date(config("END_DATE"))  # .env may give a string

CRSP_DIR = DATA_DIR / "crsp_daily"
LEAD_IN_MONTHS = 7  # ret(m-7, m-2) control for the first sample month

COMMON_STOCK_FILTER = """
    securitytype = 'EQTY'
    AND securitysubtype = 'COM'
    AND sharetype = 'NS'
    AND usincflg = 'Y'
    AND issuertype IN ('ACOR', 'CORP')
    AND primaryexch IN ('N', 'A', 'Q')
    AND conditionaltype IN ('RW', 'NW')
    AND tradingstatusflg = 'A'
"""


def crsp_daily_sql(start: str, end: str) -> str:
    return f"""
SELECT permno, permco, dlycaldt AS date, ticker, siccd, primaryexch,
       dlyret AS ret, dlyretx AS retx, dlyprc AS prc, dlyclose AS close,
       dlybid AS bid, dlyask AS ask, dlyvol AS vol_crsp, dlynumtrd AS numtrd,
       dlycap AS cap, shrout, dlyprevprc AS prevprc, dlyprevdt AS prevdt,
       dlycumfacpr AS cfacpr, dlycumfacshr AS cfacshr, dlydelflg AS delflg
FROM crsp.dsf_v2
WHERE dlycaldt BETWEEN '{start}' AND '{end}'
  AND {COMMON_STOCK_FILTER}
"""


def pull_crsp_daily_year(year: int, start: str, end: str, db: wrds.Connection) -> pl.DataFrame:
    lo = max(start, f"{year}-01-01")
    hi = min(end, f"{year}-12-31")
    df = pl.from_pandas(db.raw_sql(crsp_daily_sql(lo, hi), date_cols=["date", "prevdt"]))
    return df.with_columns(
        pl.col("date").cast(pl.Date),
        pl.col("prevdt").cast(pl.Date),
        pl.col("permno", "permco").cast(pl.Int64),
        pl.col("ret", "retx", "prc", "close", "bid", "ask", "cap", "prevprc",
               "cfacpr", "cfacshr", "vol_crsp", "numtrd", "shrout").cast(pl.Float64),
    ).sort("permno", "date")


def pull_crsp_daily(start=START_DATE, end=END_DATE, out_dir=CRSP_DIR, overwrite=False):
    """Pull CRSP daily, one year per file. Starts LEAD_IN_MONTHS early for lagged screens and controls."""
    start = start if isinstance(start, datetime) else datetime.strptime(str(start), "%Y-%m-%d")
    end = end if isinstance(end, datetime) else datetime.strptime(str(end), "%Y-%m-%d")
    # lead-in for the previous month-end price screen and the ret(m-7, m-2) control
    m = start.year * 12 + start.month - 1 - LEAD_IN_MONTHS
    lead_in = datetime(m // 12, m % 12 + 1, 1)
    s, e = lead_in.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for y in range(lead_in.year, end.year + 1):
        path = out_dir / f"{y}.parquet"
        lo, hi = max(s, f"{y}-01-01"), min(e, f"{y}-12-31")
        if path.exists() and not overwrite and parquet_covers(path, lo, hi):
            print(f"{y}: exists and covers {lo}..{hi}, skipping")
        else:
            todo.append(y)
    if todo:  # connect only if a year is missing: a folder copied in from a teammate needs no WRDS login
        # keepalives + statement timeout, so a dropped session raises instead of hanging
        db = connect()
        try:
            for y in todo:
                df = pull_crsp_daily_year(y, s, e, db)
                write_parquet_atomic(df, out_dir / f"{y}.parquet")
                print(f"{y}: {df.height:,} rows, {df['permno'].n_unique():,} permnos")
        finally:
            db.close()
    mark_complete(out_dir, start, end)


def load_crsp_daily(data_dir=DATA_DIR) -> pl.LazyFrame:
    return pl.scan_parquet(Path(data_dir) / "crsp_daily" / "*.parquet")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=START_DATE.strftime("%Y-%m-%d"))
    p.add_argument("--end", default=END_DATE.strftime("%Y-%m-%d"))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    pull_crsp_daily(a.start, a.end, overwrite=a.overwrite)
