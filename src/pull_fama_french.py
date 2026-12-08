"""Pull daily Fama-French factors (MKT-RF, SMB, HML, RF, UMD) from WRDS.

Output: DATA_DIR/ff_factors_daily.parquet
"""

from pathlib import Path

import polars as pl

from settings import config
from wrds_utils import as_date, connect, write_parquet_atomic

DATA_DIR = Path(config("DATA_DIR"))
START_DATE = as_date(config("START_DATE"))  # .env may give a string
END_DATE = as_date(config("END_DATE"))  # .env may give a string


def pull_ff_daily(start=START_DATE, end=END_DATE) -> pl.DataFrame:
    db = connect()
    try:
        df = db.raw_sql(
            f"""SELECT date, mktrf, smb, hml, rf, umd FROM ff.factors_daily
                WHERE date BETWEEN '{start:%Y-%m-%d}' AND '{end:%Y-%m-%d}'""",
            date_cols=["date"],
        )
    finally:
        db.close()
    return pl.from_pandas(df).with_columns(pl.col("date").cast(pl.Date)).sort("date")


def load_ff_daily(data_dir=DATA_DIR) -> pl.DataFrame:
    return pl.read_parquet(Path(data_dir) / "ff_factors_daily.parquet")


if __name__ == "__main__":
    df = pull_ff_daily()
    write_parquet_atomic(df, DATA_DIR / "ff_factors_daily.parquet")
    print(f"FF daily: {df.height:,} days, {df['date'].min()} .. {df['date'].max()}")
