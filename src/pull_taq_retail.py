"""Pull daily TAQ retail aggregates from WRDS, one stock-day row per symbol.

Each trading day is classified and aggregated on the WRDS server with
:func:`retail_classification.daily_aggregation_sql`, so only ~10k rows per day
are transferred, never the raw trades. Days are written to

    DATA_DIR/taq_retail/YYYY/YYYYMMDD.parquet

The pull is resumable (existing days are skipped) and runs several WRDS
connections in parallel.

Examples
--------
Prototype on one year::

    python src/pull_taq_retail.py --start 2013-01-01 --end 2013-12-31

Full sample (paper + update)::

    python src/pull_taq_retail.py --start 2010-01-01 --end 2025-12-31 --workers 6

Quick test on a few symbols (written to a separate directory)::

    python src/pull_taq_retail.py --start 2013-06-10 --end 2013-06-14 --symbols AAPL F GME
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl
import wrds

from retail_classification import daily_aggregation_sql
from settings import config
from wrds_utils import as_date, connect, mark_complete

DATA_DIR = Path(config("DATA_DIR"))
START_DATE = as_date(config("START_DATE"))  # .env may give a string
END_DATE = as_date(config("END_DATE"))  # .env may give a string
N_WORKERS = int(config("TAQ_N_WORKERS"))

TAQ_DIR = DATA_DIR / "taq_retail"

log = logging.getLogger("pull_taq_retail")

_local = threading.local()


def _connection() -> wrds.Connection:
    """One WRDS connection per worker thread."""
    if getattr(_local, "db", None) is None:
        _local.db = connect()
    return _local.db


def _reset_connection():
    db = getattr(_local, "db", None)
    if db is not None:
        with contextlib.suppress(Exception):  # the socket may already be dead
            db.close()
    _local.db = None


def list_taq_days(start, end, db: wrds.Connection | None = None) -> list[str]:
    """Trading days with a TAQ trade table (taqm_YYYY.ctm_YYYYMMDD) in [start, end]."""
    start, end = as_date(start), as_date(end)
    own = db is None
    db = db or connect()
    try:
        days = []
        for y in range(start.year, end.year + 1):
            q = f"""
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'taqm_{y}' AND table_name ~ '^ctm_[0-9]{{8}}$'
            """
            tables = db.raw_sql(q)["table_name"]
            days += [t[4:] for t in tables]
    finally:
        if own:
            db.close()
    lo, hi = start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
    return sorted(d for d in days if lo <= d <= hi)


def day_path(day: str, out_dir: Path = TAQ_DIR) -> Path:
    return out_dir / day[:4] / f"{day}.parquet"


def pull_one_day(day: str, out_dir: Path = TAQ_DIR, symbols=None, retries: int = 7):
    """Pull and save one day. Returns (day, n_rows, seconds)."""
    path = day_path(day, out_dir)
    sql = daily_aggregation_sql(day, symbols=symbols)
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            df = _connection().raw_sql(sql, date_cols=["date"])
            out = pl.from_pandas(df).with_columns(
                pl.col("date").cast(pl.Date),
                pl.col("permno").cast(pl.Int64),
                pl.col("sym_root").cast(pl.Utf8),
                pl.col("sym_suffix").cast(pl.Utf8),
                pl.exclude("date", "permno", "sym_root", "sym_suffix").cast(pl.Int64),
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".parquet.tmp")
            out.write_parquet(tmp)
            tmp.replace(path)  # atomic: a day file is either complete or absent
            return day, out.height, time.time() - t0
        # Broad on purpose: network drops, server restarts, statement timeouts, and the
        # wrds package's interactive login fallback (EOFError) must all be retried.
        except Exception as e:  # noqa: BLE001
            log.warning("day %s attempt %d failed: %s", day, attempt, str(e)[:200])
            _reset_connection()
            # back off 1, 2, 4, 8, 10, 10 min: rides out a ~35 min network/WRDS outage
            # instead of burning through the queue (observed 2026-12-08 ~07:00)
            if attempt < retries:
                time.sleep(min(60 * 2 ** (attempt - 1), 600))
    raise RuntimeError(f"giving up on {day}")


def pull_taq_retail(start=START_DATE, end=END_DATE, out_dir=TAQ_DIR, symbols=None,
                    workers=N_WORKERS, overwrite=False):
    """Pull every missing day in [start, end] in parallel."""
    out_dir = Path(out_dir)
    days = list_taq_days(start, end)
    todo = [d for d in days if overwrite or not day_path(d, out_dir).exists()]
    log.info("%d TAQ days in range, %d to pull, %d workers", len(days), len(todo), workers)
    failed, t_start = [], time.time()
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(pull_one_day, d, out_dir, symbols): d for d in todo}
        for i, f in enumerate(as_completed(futures), 1):
            d = futures[f]
            try:
                _, n, secs = f.result()
                elapsed = time.time() - t_start
                eta = elapsed / i * (len(todo) - i)
                log.info("[%d/%d] %s rows=%d %.0fs | elapsed %.1fm, eta %.1fm",
                         i, len(todo), d, n, secs, elapsed / 60, eta / 60)
            except Exception as e:  # noqa: BLE001 - record the day and keep going
                failed.append(d)
                log.error("FAILED %s: %s", d, e)
    except KeyboardInterrupt:
        # Drop queued days; the in-flight ones (at most `workers`) finish first.
        log.warning("interrupted: cancelling queued days; saved days are kept, rerun to resume")
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        pool.shutdown(wait=True)
    if failed:
        log.error("%d days failed (rerun to retry): %s", len(failed), failed)
    return failed


def load_taq_retail(data_dir=DATA_DIR, start=None, end=None, subdir="taq_retail") -> pl.LazyFrame:
    """Lazily scan the saved daily files, optionally restricted to [start, end]."""
    lf = pl.scan_parquet(Path(data_dir) / subdir / "*" / "*.parquet")
    if start is not None:
        lf = lf.filter(pl.col("date") >= as_date(start))
    if end is not None:
        lf = lf.filter(pl.col("date") <= as_date(end))
    return lf


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default=as_date(START_DATE).isoformat())
    p.add_argument("--end", default=as_date(END_DATE).isoformat())
    p.add_argument("--workers", type=int, default=N_WORKERS)
    p.add_argument("--symbols", nargs="*", default=None,
                   help="restrict to these sym_root values (writes to taq_retail_subset/)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = DATA_DIR / ("taq_retail_subset" if args.symbols else "taq_retail")
    out_dir.mkdir(parents=True, exist_ok=True)  # also creates DATA_DIR for the log file
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(DATA_DIR / "pull_taq_retail.log")])
    failed = pull_taq_retail(args.start, args.end, out_dir, args.symbols, args.workers, args.overwrite)
    # Mark complete only if the saved data reach END (WRDS may not have every day yet).
    saved = sorted(p.stem for p in out_dir.glob("*/*.parquet"))
    reaches_end = bool(saved) and (as_date(args.end) - as_date(f"{saved[-1][:4]}-{saved[-1][4:6]}-{saved[-1][6:]}")).days <= 7
    if not failed and not args.symbols and reaches_end:
        mark_complete(out_dir, args.start, args.end)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
