"""Pull I/B/E/S quarterly EPS announcements, consensus forecasts, and the CRSP link.

* ibes.act_epsus: actual quarterly EPS with announcement date and time
  (anndats, anntims). The time lets after-close announcements be shifted to the
  next trading day (Task 4).
* ibes.statsum_epsus: consensus (median) forecast for the quarter being
  announced (fpi = '6'), used for earnings surprises.
* wrdsapps_link_crsp_ibes.ibcrsphist: I/B/E/S ticker -> PERMNO link with score
  (1 = best match).

Outputs: DATA_DIR/ibes_actuals.parquet, ibes_consensus.parquet, ibes_link.parquet
"""

from pathlib import Path

import polars as pl

from settings import config
from wrds_utils import as_date, connect, write_parquet_atomic

DATA_DIR = Path(config("DATA_DIR"))
START_DATE = as_date(config("START_DATE"))  # .env may give a string
END_DATE = as_date(config("END_DATE"))  # .env may give a string


def pull_ibes(start=START_DATE, end=END_DATE):
    s = f"{start.year - 1}-01-01"
    e = f"{end.year + 1}-03-31"  # Q4 of the last year is announced the next spring
    db = connect()
    try:
        actuals = db.raw_sql(
            f"""SELECT ticker, cusip, oftic, pends, anndats, anntims, value AS actual, usfirm
                FROM ibes.act_epsus
                WHERE measure = 'EPS' AND pdicity = 'QTR' AND curr_act = 'USD'
                  AND anndats BETWEEN '{s}' AND '{e}'""",
            date_cols=["pends", "anndats"],
        )
        consensus = db.raw_sql(
            f"""SELECT ticker, statpers, fpedats, medest, meanest, stdev, numest
                FROM ibes.statsum_epsus
                WHERE measure = 'EPS' AND fiscalp = 'QTR' AND fpi = '6' AND curcode = 'USD'
                  AND statpers BETWEEN '{s}' AND '{e}'""",
            date_cols=["statpers", "fpedats"],
        )
        link = db.raw_sql(
            "SELECT ticker, permno, sdate, edate, score FROM wrdsapps_link_crsp_ibes.ibcrsphist",
            date_cols=["sdate", "edate"],
        )
    finally:
        db.close()
    actuals = pl.from_pandas(actuals).with_columns(pl.col("pends", "anndats").cast(pl.Date))
    consensus = pl.from_pandas(consensus).with_columns(pl.col("statpers", "fpedats").cast(pl.Date))
    link = pl.from_pandas(link).with_columns(
        pl.col("sdate", "edate").cast(pl.Date), pl.col("permno").cast(pl.Int64)
    )
    return actuals, consensus, link


if __name__ == "__main__":
    actuals, consensus, link = pull_ibes()
    write_parquet_atomic(actuals, DATA_DIR / "ibes_actuals.parquet")
    write_parquet_atomic(consensus, DATA_DIR / "ibes_consensus.parquet")
    write_parquet_atomic(link, DATA_DIR / "ibes_link.parquet")
    print(f"ibes actuals: {actuals.height:,}; consensus: {consensus.height:,}; link: {link.height:,}; "
          f"actuals through {actuals['anndats'].max()}")
