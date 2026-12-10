"""Pull TAQ daily master files and the inputs for the CUSIP-based TAQ-CRSP link.

Why
---
The WRDS daily TAQ-CRSP link (``wrdsapps_link_crsp_taqm.taqmclink``) has two
gaps. It ends 2024-12-31, and in every year it misses about 4% of CRSP common
stocks (2-3% of market cap), e.g. Nasdaq share-class symbols such as Comcast
(CMCS A). The TAQ master file gives each symbol's CUSIP, which links to
CRSP's 8-character CUSIP. ``build_taq_cusip_link.py`` builds the fallback link.

Outputs (DATA_DIR; each skipped if already present)
---------------------------------------------------
* taq_master/YYYY.parquet  every daily master in [START_DATE, END_DATE]:
  date, symbol_15, symkey (symbol without spaces), cusip, cusip8, sec_type,
  listed_exchange, tick_pilot_indicator (null before 2016)
* taq_tick_pilot.parquet   first master of each Tick Size Pilot month
  (Oct 2016 - Sep 2018); '1'/'2'/'3' = test groups ($0.05 ticks), 'C' = control
* crsp_secinfo.parquet     CRSP security history (PERMNO <-> CUSIP by date)
* taqmclink_YYYY.parquet   the WRDS link for VALIDATION_YEARS, to check the
  CUSIP link against

Symbol format
-------------
Trade files split symbols into ``sym_root`` + ``sym_suffix`` (CMCS + A). The
master's ``symbol_15`` is "CMCS A" from about 2016 but "CMCSA" before. The
link therefore matches on ``symkey`` = the symbol with spaces removed (CMCSA),
which is the same for every format.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from pull_taq_retail import list_taq_days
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

MASTER_DIR = DATA_DIR / "taq_master"
TSPP_START, TSPP_END = "2016-10-01", "2018-09-30"
VALIDATION_YEARS = (2014, 2024)  # one year in each master symbol format


def _master_tables(db, year) -> set[str]:
    t = db.raw_sql(f"""SELECT table_name FROM information_schema.tables
                        WHERE table_schema = 'taqm_{year}' AND table_name ~ '^mastm_[0-9]{{8}}$'""")
    return {x[6:] for x in t["table_name"]}


WANTED = ["symbol_15", "cusip", "sec_type", "listed_exchange", "tick_pilot_indicator"]


def _select_list(db, day) -> str:
    """Wanted master columns; NULL for ones a year's layout lacks (e.g. sec_type in 2010)."""
    have = set(db.raw_sql(f"""SELECT column_name FROM information_schema.columns
                               WHERE table_schema = 'taqm_{day[:4]}' AND table_name = 'mastm_{day}'""")["column_name"])
    missing = [c for c in ("symbol_15", "cusip") if c not in have]
    if missing:
        raise RuntimeError(f"mastm_{day} lacks required columns {missing}")
    return ", ".join(c if c in have else f"NULL::text AS {c}" for c in WANTED)


def _pull_days(db, days) -> pl.DataFrame:
    if not days:
        return pl.DataFrame()
    frames = []
    for i, d in enumerate(days, 1):
        # layouts change across (and within) years, so check each day
        df = db.raw_sql(f"SELECT date, {_select_list(db, d)} FROM taqm_{d[:4]}.mastm_{d}", date_cols=["date"])
        frames.append(pl.from_pandas(df).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col(WANTED).cast(pl.Utf8),
        ))
        if i % 50 == 0:
            print(f"  {i}/{len(days)} master days")
    return pl.concat(frames, how="vertical_relaxed").with_columns(
        symkey=pl.col("symbol_15").str.replace_all(" ", "", literal=True),
        cusip8=pl.col("cusip").str.slice(0, 8),
    )


def pull_master_year(db, year: int) -> pl.DataFrame:
    lo = max(as_date(START_DATE), as_date(f"{year}-01-01"))
    hi = min(as_date(END_DATE), as_date(f"{year}-12-31"))
    have = _master_tables(db, year)
    days = [d for d in list_taq_days(lo, hi, db) if d in have]
    print(f"{year}: {len(days)} daily masters")
    return _pull_days(db, days)


def pull_tick_pilot(db) -> pl.DataFrame:
    """First master file of each Tick Size Pilot month; pilot securities only."""
    tspp_days, seen = [], set()
    for d in list_taq_days(TSPP_START, TSPP_END, db):
        if d[:6] not in seen and d in _master_tables(db, int(d[:4])):
            seen.add(d[:6])
            tspp_days.append(d)
    print(f"tick pilot masters: {len(tspp_days)} months")
    return _pull_days(db, tspp_days).filter(pl.col("tick_pilot_indicator").is_in(["1", "2", "3", "C"]))


def pull_crsp_secinfo(db) -> pl.DataFrame:
    """CRSP security history (PERMNO <-> 8-char CUSIP by date range)."""
    df = db.raw_sql(
        f"""SELECT permno, permco, cusip, ticker, secinfostartdt, secinfoenddt
            FROM crsp.stksecurityinfohist
            WHERE secinfoenddt >= '{as_date(START_DATE):%Y-%m-%d}'""",
        date_cols=["secinfostartdt", "secinfoenddt"],
    )
    return pl.from_pandas(df).with_columns(
        pl.col("permno", "permco").cast(pl.Int64), pl.col("secinfostartdt", "secinfoenddt").cast(pl.Date)
    )


def pull_wrds_link(db, year: int) -> pl.DataFrame:
    """The official WRDS TAQ-CRSP link for one year (to validate the CUSIP link)."""
    df = db.raw_sql(
        f"""SELECT date, sym_root, COALESCE(sym_suffix, '') AS sym_suffix, permno
            FROM wrdsapps_link_crsp_taqm.taqmclink
            WHERE date BETWEEN '{year}-01-01' AND '{year}-12-31'""",
        date_cols=["date"],
    )
    return pl.from_pandas(df).with_columns(pl.col("date").cast(pl.Date), pl.col("permno").cast(pl.Int64))


def load_taq_master(data_dir=DATA_DIR) -> pl.LazyFrame:
    return pl.scan_parquet(Path(data_dir) / "taq_master" / "*.parquet")


def main(overwrite: bool = False):
    """Pull each output that is not already on disk."""
    outputs = {DATA_DIR / "taq_tick_pilot.parquet": pull_tick_pilot,
               DATA_DIR / "crsp_secinfo.parquet": pull_crsp_secinfo}
    for y in VALIDATION_YEARS:
        outputs[DATA_DIR / f"taqmclink_{y}.parquet"] = lambda db, y=y: pull_wrds_link(db, y)
    for y in range(as_date(START_DATE).year, as_date(END_DATE).year + 1):
        outputs[MASTER_DIR / f"{y}.parquet"] = lambda db, y=y: pull_master_year(db, y)

    def up_to_date(path) -> bool:
        if overwrite or not path.exists():
            return False
        if path.parent == MASTER_DIR:  # a year pulled under a shorter date range is redone
            y = int(path.stem)
            lo = max(as_date(START_DATE), as_date(f"{y}-01-01"))
            hi = min(as_date(END_DATE), as_date(f"{y}-12-31"))
            return parquet_covers(path, lo, hi, slack_days=10)
        return True

    MASTER_DIR.mkdir(parents=True, exist_ok=True)
    todo = {}
    for path, fn in outputs.items():
        if up_to_date(path):
            print(f"{path.relative_to(DATA_DIR)}: exists, skipping")
        else:
            todo[path] = fn
    if todo:  # connect only if a file is missing: files copied in from a teammate need no WRDS login
        db = connect()
        try:
            for path, fn in todo.items():
                df = fn(db)
                write_parquet_atomic(df, path)
                print(f"{path.relative_to(DATA_DIR)}: {df.height:,} rows")
        finally:
            db.close()
    mark_complete(MASTER_DIR, START_DATE, END_DATE)


if __name__ == "__main__":
    main(overwrite="--overwrite" in sys.argv)
