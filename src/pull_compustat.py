"""Pull Compustat announcement dates, book equity, and the CRSP-Compustat link.

* comp.fundq: quarterly report dates (rdq), the Compustat source of earnings
  announcement dates (Task 4).
* comp.funda: annual book-equity components for the book-to-market control in
  the Fama-MacBeth regressions (Task 3). Book equity follows Fama-French:
  BE = SEQ (or CEQ + PSTK, or AT - LT) + TXDITC - preferred (PSTKRV, PSTKL, PSTK).
* crsp.ccmxpf_lnkhist: CCM link (primary links LC/LU, linkprim P/C).

Outputs: DATA_DIR/comp_fundq.parquet, comp_funda.parquet, ccm_link.parquet
"""

from pathlib import Path

import polars as pl

from settings import config
from wrds_utils import as_date, connect, write_parquet_atomic

DATA_DIR = Path(config("DATA_DIR"))
START_DATE = as_date(config("START_DATE"))  # .env may give a string
END_DATE = as_date(config("END_DATE"))  # .env may give a string

STD_FILTER = "indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C'"


def _pl(df, date_cols):
    out = pl.from_pandas(df)
    return out.with_columns([pl.col(c).cast(pl.Date) for c in date_cols])


def pull_compustat(start=START_DATE, end=END_DATE):
    # Book equity needs fiscal years ending up to ~18 months before the sample starts.
    a_start = f"{start.year - 2}-01-01"
    q_start = f"{start.year - 1}-01-01"
    e = f"{end:%Y-%m-%d}"
    db = connect()
    try:
        fundq = db.raw_sql(
            f"""SELECT gvkey, datadate, fyearq, fqtr, rdq, epspxq, ibq
                FROM comp.fundq
                WHERE {STD_FILTER} AND datadate BETWEEN '{q_start}' AND '{e}'""",
            date_cols=["datadate", "rdq"],
        )
        funda = db.raw_sql(
            f"""SELECT gvkey, datadate, fyear, seq, ceq, at, lt, pstk, pstkrv, pstkl, txditc
                FROM comp.funda
                WHERE {STD_FILTER} AND datadate BETWEEN '{a_start}' AND '{e}'""",
            date_cols=["datadate"],
        )
        link = db.raw_sql(
            """SELECT gvkey, lpermno AS permno, linktype, linkprim, linkdt, linkenddt
               FROM crsp.ccmxpf_lnkhist
               WHERE linktype IN ('LC', 'LU') AND linkprim IN ('P', 'C')""",
            date_cols=["linkdt", "linkenddt"],
        )
    finally:
        db.close()
    fundq = _pl(fundq, ["datadate", "rdq"])
    funda = _pl(funda, ["datadate"])
    link = _pl(link, ["linkdt", "linkenddt"]).with_columns(
        pl.col("permno").cast(pl.Int64),
        pl.col("linkenddt").fill_null(pl.date(2099, 12, 31)),  # open-ended links
    )
    return fundq, funda, link


if __name__ == "__main__":
    fundq, funda, link = pull_compustat()
    write_parquet_atomic(fundq, DATA_DIR / "comp_fundq.parquet")
    write_parquet_atomic(funda, DATA_DIR / "comp_funda.parquet")
    write_parquet_atomic(link, DATA_DIR / "ccm_link.parquet")
    print(f"fundq: {fundq.height:,} rows ({fundq['rdq'].is_not_null().sum():,} with rdq); "
          f"funda: {funda.height:,}; ccm link: {link.height:,}")
