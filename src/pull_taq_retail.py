"""Pull daily TAQ retail aggregates from WRDS, one stock-day row per symbol.

Each trading day is grouped by symbol, Z bin and odd lot on the WRDS server
(:func:`retail_classification.daily_aggregation_sql`), so ~100k small rows per
day are transferred, never the raw trades; :func:`widen_bins` reshapes them. Days are written to

    DATA_DIR/taq_retail/YYYY/YYYYMMDD.parquet

Each row has the totals and Z-bin columns in
``retail_classification.AGG_COLUMNS``; the BJZZ buy/sell measures are derived
from the bins later (``retail_measures``).

The pull is resumable and runs several WRDS connections in parallel. A saved
day is skipped only if it has every column in ``AGG_COLUMNS``, so files from an
older version of the pull are refetched automatically.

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

from retail_classification import AGG_COLUMNS, daily_aggregation_sql, widen_bins
from settings import config
from wrds_utils import as_date, connect, is_complete, mark_complete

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


def is_current(path: Path) -> bool:
    """True if ``path`` exists and has every column the current pull writes."""
    if not path.exists():
        return False
    try:
        return set(AGG_COLUMNS) <= set(pl.read_parquet_schema(path))
    except Exception:  # noqa: BLE001 - an unreadable file is refetched
        return False


def pull_one_day(day: str, out_dir: Path = TAQ_DIR, symbols=None, retries: int = 7):
    """Pull and save one day. Returns (day, n_rows, seconds)."""
    path = day_path(day, out_dir)
    sql = daily_aggregation_sql(day, symbols=symbols)
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            df = _connection().raw_sql(sql, date_cols=["date"])
            long = pl.from_pandas(df).with_columns(
                pl.col("date").cast(pl.Date),
                pl.col("permno").cast(pl.Int64),
                pl.col("sym_root").cast(pl.Utf8),
                pl.col("sym_suffix").cast(pl.Utf8),
                pl.col("zbin").cast(pl.Int64),
                pl.col("odd").cast(pl.Boolean),
                pl.col("n", "shares").cast(pl.Int64),
            )
            out = widen_bins(long)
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


def saved_days_complete(out_dir, start, end) -> bool:
    """True if ``out_dir`` is marked complete for [start, end] and every saved day in it is current.

    Which days should exist is only known from WRDS, so the ``_complete`` marker
    is what says none is missing. With it, a folder copied in from a teammate
    needs no WRDS login. A day saved in an old format makes this False, and the
    pull then refetches it.
    """
    out_dir = Path(out_dir)
    if not is_complete(out_dir, start, end):
        return False
    lo, hi = as_date(start).strftime("%Y%m%d"), as_date(end).strftime("%Y%m%d")
    files = [f for f in out_dir.glob("*/*.parquet") if lo <= f.stem <= hi]
    return bool(files) and all(is_current(f) for f in files)


def pull_taq_retail(start=START_DATE, end=END_DATE, out_dir=TAQ_DIR, symbols=None,
                    workers=N_WORKERS, overwrite=False):
    """Pull every missing day in [start, end] in parallel."""
    out_dir = Path(out_dir)
    if not overwrite and symbols is None and saved_days_complete(out_dir, start, end):
        log.info("%s is complete for %s..%s and every saved day is current: nothing to pull", out_dir, start, end)
        return []
    days = list_taq_days(start, end)
    todo = [d for d in days if overwrite or not is_current(day_path(d, out_dir))]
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
    """Lazily scan the saved daily files in [start, end] (all days if not given).

    Only files whose YYYYMMDD name falls in the range are read. Raises if any of
    them is from an older version of the pull (missing ``AGG_COLUMNS``): rerun
    ``pull_taq_retail.py`` for that range, which refetches them.
    """
    lo = as_date(start).strftime("%Y%m%d") if start is not None else "00000000"
    hi = as_date(end).strftime("%Y%m%d") if end is not None else "99999999"
    files = sorted(f for f in (Path(data_dir) / subdir).glob("*/*.parquet") if lo <= f.stem <= hi)
    if not files:
        raise FileNotFoundError(f"no TAQ day files in {Path(data_dir) / subdir} for {lo}..{hi}")
    stale = [f.stem for f in files if not is_current(f)]
    if stale:
        raise ValueError(f"{len(stale):,} of {len(files):,} TAQ days in {lo}..{hi} are in an old format "
                         f"(first {stale[0]}, last {stale[-1]}); rerun pull_taq_retail.py for that range")
    return pl.scan_parquet(files)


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
