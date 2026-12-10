"""Monthly disagreement between the BJZZ sub-penny rule and NBBO midpoint signing.

BJZZ (2021, Section I.D) validated their sub-penny rule against proprietary
NASDAQ TRF data for October 2010 and reported that it signed 98% of trades
correctly. Barber, Huang, Jorion, Odean and Schwarz later put the same rule at
about 72%, against about 95% for signing on the NBBO midpoint. Neither paper
says when the rule decayed, because each validates at one point in time.

This module signs every TRF trade on a sampled day twice and reports the share
the two rules sign *differently*, by month, from 2010 to 2025:

* BJZZ: ``Z = 100 * mod(P, 0.01)``; sell if ``0 < Z < 0.4``, buy if
  ``0.6 < Z < 1`` (``retail_classification``, reused here so the two cannot
  drift apart).
* Midpoint: buy if the trade prints above the prevailing NBBO midpoint, sell if
  below.

The rate is a *disagreement* rate, not an accuracy rate: neither rule is ground
truth in TAQ. What makes it readable is BJZZ's own 98%, which pins the series
near 2% at the start, so its rise over the sample is the result.

Source: ``taqm_YYYY.wct_YYYYMMDD``, WRDS Consolidated Trades with the prevailing
NBBO already matched (``nbb``, ``nbo``, ``qtime``). No quote data is
transferred and no as-of join is needed; the trade is signed both ways on the
server and only a small contingency table per stock-day comes back. ``wct`` is
a near-complete copy of ``ctm`` (26,708,215 rows against 26,708,781 on
2015-01-02), the gap being consistent with ``wct`` already excluding corrected
trades, which it carries no ``tr_corr`` column to screen on.

Days are sampled: the 2nd, 3rd and 4th Tuesday of each month, which extends the
"second Tuesday of each month" convention the README already uses for its
average-price measurement. Tuesdays avoid holiday-adjacent Mondays and Fridays
and triple-witching Fridays. A full-universe day costs 24s (2010) to 131s
(2021-01-27, the GME squeeze), so the whole sample is about 1.5 h at 6 workers.

Outputs (DATA_DIR)
------------------
``taq_signing/YYYY/YYYYMMDD.parquet``
    One row per symbol, BJZZ side, midpoint side and average-price flag, with
    trades and shares. Columns are ``OUT_COLUMNS``.

Examples
--------
Prototype one month::

    python src/signing_divergence.py pull --start 2015-01-01 --end 2015-01-31

Full sample::

    python src/signing_divergence.py pull --workers 6
"""

from __future__ import annotations

import argparse
import calendar
import contextlib
import datetime as dt
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import wrds

from build_retail_panel import SYMBOL_KEY, apply_cusip_link, scan_retail_panel
from build_taq_cusip_link import LINK_PATH as CUSIP_LINK_PATH
from retail_classification import (
    BUY_LOWER,
    MARKET_CLOSE,
    MARKET_OPEN,
    OFF_EXCHANGE_CODE,
    PENNY_UNITS,
    SELL_UPPER,
    classify_trades,
)
from retail_share_exhibits import BLUE, INK, INK2, ORANGE, _end_labels, _events, _style
from settings import config
from wrds_utils import as_date, connect, is_complete, mark_complete

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
START_DATE = as_date(config("START_DATE"))
END_DATE = as_date(config("END_DATE"))
N_WORKERS = int(config("TAQ_N_WORKERS"))

SIGNING_DIR = DATA_DIR / "taq_signing"

# The series window: BJZZ's validation month to the end of the update. The pull
# covers the project's whole START_DATE..END_DATE, because wrds_utils.mark_complete
# only writes the doit marker for the full window.
SERIES_START = as_date("2010-10-01")
SERIES_END = as_date("2025-10-31")

# Accuracies the two papers report against signed proprietary data: BJZZ 98% for
# October 2010 (Section I.D), and Barber, Huang, Jorion, Odean and Schwarz 72%
# for the same rule against 95% for midpoint signing.
BJZZ_ACCURACY_2010 = 0.98
BARBER_BJZZ_ACCURACY = 0.72
MIDPOINT_ACCURACY = 0.95

# TAQ sale conditions for prints priced off several executions: W is an
# average-price trade and B a bunched trade. Neither is one retail order, and
# README section 3 attributes about 4% of identified retail volume to them.
AVG_PRICE_CONDS = ("W", "B")

# Sides, as stored. Both rules use -1 sell / +1 buy / 0 unsigned; the midpoint
# rule adds 9 for a trade with no usable quote, kept as its own cell so quote
# coverage stays auditable instead of being silently dropped.
SELL, UNSIGNED, BUY, NO_QUOTE = -1, 0, 1, 9

# The 2nd, 3rd and 4th Tuesday. 0 is Monday in datetime.date.weekday().
TUESDAY = 1
NTH_TUESDAYS = (2, 3, 4)
# How far a sampled day may slide when its Tuesday is a market holiday.
HOLIDAY_SLACK_DAYS = 3

OUT_COLUMNS = ["date", "sym_root", "sym_suffix", "bjzz", "midsd", "avgprice", "n", "shares", "permno"]

log = logging.getLogger("signing_divergence")

_local = threading.local()


def _connection() -> wrds.Connection:
    """One WRDS connection per worker thread, as in `pull_taq_retail`."""
    if getattr(_local, "db", None) is None:
        _local.db = connect()
    return _local.db


def _reset_connection() -> None:
    """Drops this thread's connection so the next call redials. The socket may already be dead."""
    db = getattr(_local, "db", None)
    if db is not None:
        with contextlib.suppress(Exception):
            db.close()
    _local.db = None


def _avg_price_sql() -> str:
    """SQL boolean for a print carrying any of `AVG_PRICE_CONDS` in `tr_scond`."""
    tests = [f"position('{c}' in tr_scond) > 0" for c in AVG_PRICE_CONDS]
    return "(" + " OR ".join(tests) + ")"


def signing_sql(day: str) -> str:
    """SQL that signs one day of TRF trades both ways and aggregates on the server.

    Returns one row per symbol, BJZZ side, midpoint side and average-price flag,
    with trade counts and shares, plus the CRSP PERMNO from the WRDS TAQ-CRSP
    daily link (which ends in 2024; unmatched symbols keep a null PERMNO and are
    linked by CUSIP later). The BJZZ branch mirrors
    `retail_classification.classify_trades` and the thresholds come from that
    module, so the two implementations cannot diverge.

    Args:
        day (str): A trading day as ``YYYYMMDD``.

    Returns:
        str
    """
    year = day[:4]
    iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    return f"""
WITH t AS (
    SELECT sym_root,
           COALESCE(sym_suffix, '') AS sym_suffix,
           size::bigint AS sz,
           price,
           MOD(ROUND(price * 1000000), {PENNY_UNITS})::int AS z,
           CASE WHEN nbb > 0 AND nbo >= nbb THEN (nbb + nbo) / 2 END AS mid,
           {_avg_price_sql()} AS avgprice
    FROM taqm_{year}.wct_{day}
    WHERE price > 0 AND size > 0 AND ex = '{OFF_EXCHANGE_CODE}'
      AND time_m >= '{MARKET_OPEN}' AND time_m <= '{MARKET_CLOSE}'
),
agg AS (
    SELECT sym_root, sym_suffix,
           CASE WHEN z > 0 AND z < {SELL_UPPER} THEN {SELL}
                WHEN z > {BUY_LOWER} THEN {BUY}
                ELSE {UNSIGNED} END AS bjzz,
           CASE WHEN mid IS NULL THEN {NO_QUOTE}
                WHEN price > mid THEN {BUY}
                WHEN price < mid THEN {SELL}
                ELSE {UNSIGNED} END AS midsd,
           avgprice,
           COUNT(*)::bigint AS n,
           SUM(sz)::bigint AS shares
    FROM t
    GROUP BY 1, 2, 3, 4, 5
)
SELECT DATE '{iso}' AS date, agg.*, l.permno
FROM agg
LEFT JOIN wrdsapps_link_crsp_taqm.taqmclink AS l
    ON l.date = DATE '{iso}'
   AND l.sym_root = agg.sym_root
   AND COALESCE(l.sym_suffix, '') = agg.sym_suffix
"""


def midpoint_side(price, nbb, nbo) -> int:
    """Signs one trade against its prevailing NBBO: `BUY` above the midpoint, `SELL` below.

    Exact in `decimal.Decimal`, so a trade sitting precisely on the midpoint is
    `UNSIGNED` rather than rounded to a side. A missing, zero or crossed quote
    gives `NO_QUOTE`.

    Args:
        price: The trade price.
        nbb: National best bid.
        nbo: National best offer.

    Returns:
        int
    """
    if nbb is None or nbo is None:
        return NO_QUOTE
    bid, ask = Decimal(str(nbb)), Decimal(str(nbo))
    if bid <= 0 or ask < bid:
        return NO_QUOTE
    doubled = Decimal(str(price)) * 2
    if doubled > bid + ask:
        return BUY
    if doubled < bid + ask:
        return SELL
    return UNSIGNED


def sign_trades(trades: pl.DataFrame | pl.LazyFrame):
    """Adds `bjzz` and `midsd` columns to a trade table, mirroring `signing_sql`.

    Expects `price`, `ex`, `nbb` and `nbo`. The BJZZ side comes from
    `retail_classification.classify_trades`, so the two rules stay in step.

    The midpoint test runs in integer micro-dollars, comparing twice the price
    against the summed quote, for the reason `retail_classification` scales `Z`
    the same way: in floats ``10.005 * 2`` is 20.01 while ``10.00 + 10.01`` is
    20.009999999999998, so a trade printing exactly on the midpoint would read
    as a buy. On WRDS the comparison is exact without this, the columns being
    `numeric`.

    Args:
        trades (polars.DataFrame | polars.LazyFrame)

    Returns:
        polars.DataFrame | polars.LazyFrame
    """
    bjzz = (
        pl.when(pl.col("side") == "sell").then(SELL)
        .when(pl.col("side") == "buy").then(BUY)
        .otherwise(UNSIGNED)
    )
    price_micro = (pl.col("price").cast(pl.Float64) * 1_000_000).round(0).cast(pl.Int64)
    bid_micro = (pl.col("nbb").cast(pl.Float64) * 1_000_000).round(0).cast(pl.Int64)
    ask_micro = (pl.col("nbo").cast(pl.Float64) * 1_000_000).round(0).cast(pl.Int64)
    doubled = price_micro * 2
    quote = bid_micro + ask_micro
    has_quote = pl.col("nbb").is_not_null() & pl.col("nbo").is_not_null()
    usable = has_quote & (pl.col("nbb") > 0) & (pl.col("nbo") >= pl.col("nbb"))
    midsd = (
        pl.when(~usable).then(NO_QUOTE)
        .when(doubled > quote).then(BUY)
        .when(doubled < quote).then(SELL)
        .otherwise(UNSIGNED)
    )
    out = classify_trades(trades)
    return out.with_columns(bjzz=bjzz.cast(pl.Int8), midsd=midsd.cast(pl.Int8)).drop("side")


def list_wct_days(start, end, db: wrds.Connection | None = None) -> list[str]:
    """Trading days in [start, end] with a WRDS trades-and-quotes table.

    Mirrors `pull_taq_retail.list_taq_days`, which looks for ``ctm_`` instead.

    Args:
        start: A date, or anything `wrds_utils.as_date` accepts.
        end: The same, inclusive.
        db (wrds.Connection | None): An open connection to reuse; one is opened
            and closed when this is `None`.

    Returns:
        list[str]
    """
    start, end = as_date(start), as_date(end)
    own = db is None
    db = db or connect()
    try:
        days: list[str] = []
        for year in range(start.year, end.year + 1):
            q = f"""
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = 'taqm_{year}' AND table_name ~ '^wct_[0-9]{{8}}$'
            """
            days += [t[4:] for t in db.raw_sql(q)["table_name"]]
    finally:
        if own:
            db.close()
    lo, hi = start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
    return sorted(d for d in days if lo <= d <= hi)


def _nth_weekdays(year: int, month: int, weekday: int) -> list[dt.date]:
    """Every date in one month falling on `weekday`, in order."""
    _, ndays = calendar.monthrange(year, month)
    all_days = (dt.date(year, month, d) for d in range(1, ndays + 1))
    return [d for d in all_days if d.weekday() == weekday]


def _nearest_available(target: dt.date, available: set[dt.date]) -> dt.date | None:
    """Closest day in `available` within `HOLIDAY_SLACK_DAYS` of `target`, earlier day winning a tie."""
    offsets = range(HOLIDAY_SLACK_DAYS + 1)
    candidates = [target + dt.timedelta(days=s * sign) for s in offsets for sign in (-1, 1)]
    in_range = [d for d in candidates if d in available]
    if not in_range:
        return None
    return min(in_range, key=lambda d: (abs((d - target).days), d))


def sampled_days(start, end, db: wrds.Connection | None = None) -> list[str]:
    """The sampled trading days in [start, end]: the 2nd, 3rd and 4th Tuesday of each month.

    A Tuesday that is a market holiday slides to the nearest trading day within
    `HOLIDAY_SLACK_DAYS`, so a month yields three days unless TAQ itself is
    missing that week.

    Args:
        start: A date, or anything `wrds_utils.as_date` accepts.
        end: The same, inclusive.
        db (wrds.Connection | None): An open connection to reuse.

    Returns:
        list[str]
    """
    taq_days = list_wct_days(start, end, db=db)
    available = {dt.date(int(d[:4]), int(d[4:6]), int(d[6:])) for d in taq_days}
    start, end = as_date(start), as_date(end)
    picked: list[dt.date] = []
    month = dt.date(start.year, start.month, 1)
    while month <= end:
        tuesdays = _nth_weekdays(month.year, month.month, TUESDAY)
        for nth in NTH_TUESDAYS:
            if nth > len(tuesdays):
                continue
            day = _nearest_available(tuesdays[nth - 1], available)
            if day is not None and start <= day <= end and day not in picked:
                picked.append(day)
        month = dt.date(month.year + month.month // 12, month.month % 12 + 1, 1)
    return [d.strftime("%Y%m%d") for d in sorted(picked)]


def day_path(day: str, out_dir: Path = SIGNING_DIR) -> Path:
    """Where one sampled day is written.

    Args:
        day (str): A trading day as ``YYYYMMDD``.
        out_dir (pathlib.Path)

    Returns:
        pathlib.Path
    """
    return out_dir / day[:4] / f"{day}.parquet"


def is_current(path: Path) -> bool:
    """Whether `path` exists and holds every column this pull writes.

    A day written by an older version of the pull is not current, so rerunning
    refetches it.

    Args:
        path (pathlib.Path)

    Returns:
        bool
    """
    if not path.exists():
        return False
    try:
        return set(OUT_COLUMNS) <= set(pl.read_parquet_schema(path))
    except Exception:  # noqa: BLE001 - an unreadable file is refetched
        return False


def pull_one_day(day: str, out_dir: Path = SIGNING_DIR, retries: int = 7) -> tuple[str, int, float]:
    """Pulls and saves one sampled day, retrying on failure.

    The write is atomic, so a day file on disk is always complete.

    Args:
        day (str): A trading day as ``YYYYMMDD``.
        out_dir (pathlib.Path)
        retries (int): Attempts before giving up, backing off to 10 minutes.

    Returns:
        tuple[str, int, float]: The day, rows written, and seconds taken.

    Raises:
        RuntimeError: Every attempt failed.
    """
    path = day_path(day, out_dir)
    sql = signing_sql(day)
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            raw = _connection().raw_sql(sql, date_cols=["date"])
            out = pl.from_pandas(raw).with_columns(
                pl.col("date").cast(pl.Date),
                pl.col("sym_root", "sym_suffix").cast(pl.Utf8),
                pl.col("bjzz", "midsd").cast(pl.Int8),
                pl.col("avgprice").cast(pl.Boolean),
                pl.col("n", "shares").cast(pl.Int64),
                pl.col("permno").cast(pl.Int64),
            )
            out = out.select(OUT_COLUMNS)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".parquet.tmp")
            out.write_parquet(tmp)
            tmp.replace(path)
            return day, out.height, time.time() - t0
        # Broad on purpose: network drops, server restarts, statement timeouts and
        # the wrds package's interactive login fallback (EOFError) all retry.
        except Exception as e:  # noqa: BLE001
            log.warning("day %s attempt %d failed: %s", day, attempt, str(e)[:200])
            _reset_connection()
            if attempt < retries:
                time.sleep(min(60 * 2 ** (attempt - 1), 600))
    raise RuntimeError(f"giving up on {day}")


def saved_days_complete(out_dir, start, end) -> bool:
    """Whether `out_dir` is marked complete for [start, end] and every saved day is current.

    Which days should exist is only known from WRDS, so the ``_complete`` marker
    is what says none is missing; a folder copied from a teammate then needs no
    WRDS login.

    Args:
        out_dir (pathlib.Path)
        start: A date, or anything `wrds_utils.as_date` accepts.
        end: The same, inclusive.

    Returns:
        bool
    """
    out_dir = Path(out_dir)
    if not is_complete(out_dir, start, end):
        return False
    lo, hi = as_date(start).strftime("%Y%m%d"), as_date(end).strftime("%Y%m%d")
    files = [f for f in out_dir.glob("*/*.parquet") if lo <= f.stem <= hi]
    return bool(files) and all(is_current(f) for f in files)


def pull_signing(start=START_DATE, end=END_DATE, out_dir=SIGNING_DIR, workers=N_WORKERS, overwrite=False) -> list[str]:
    """Pulls every missing sampled day in [start, end] in parallel.

    Resumable: a day already on disk in the current format is skipped, so
    rerunning after an interruption costs only what is left.

    Args:
        start: A date, or anything `wrds_utils.as_date` accepts.
        end: The same, inclusive.
        out_dir (pathlib.Path)
        workers (int): Parallel WRDS connections. WRDS drops sessions when one
            user holds too many; 6 is the most the TAQ pull uses.
        overwrite (bool): Refetch days already on disk.

    Returns:
        list[str]: The days that failed every attempt, empty on a clean run.
    """
    out_dir = Path(out_dir)
    if not overwrite and saved_days_complete(out_dir, start, end):
        log.info("%s is complete for %s..%s: nothing to pull", out_dir, start, end)
        return []
    days = sampled_days(start, end)
    todo = [d for d in days if overwrite or not is_current(day_path(d, out_dir))]
    log.info("%d sampled days in range, %d to pull, %d workers", len(days), len(todo), workers)
    failed: list[str] = []
    t_start = time.time()
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(pull_one_day, d, out_dir): d for d in todo}
        for i, f in enumerate(as_completed(futures), 1):
            day = futures[f]
            try:
                _, n, secs = f.result()
                elapsed = time.time() - t_start
                eta = elapsed / i * (len(todo) - i)
                log.info("[%d/%d] %s rows=%d %.0fs | elapsed %.1fm, eta %.1fm",
                         i, len(todo), day, n, secs, elapsed / 60, eta / 60)
            except Exception as e:  # noqa: BLE001 - record the day and keep going
                failed.append(day)
                log.error("FAILED %s: %s", day, e)
    except KeyboardInterrupt:
        log.warning("interrupted: cancelling queued days; saved days are kept, rerun to resume")
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        pool.shutdown(wait=True)
    if failed:
        log.error("%d days failed (rerun to retry): %s", len(failed), failed)
    return failed


def load_signing(data_dir=DATA_DIR, start=None, end=None, subdir="taq_signing") -> pl.LazyFrame:
    """Lazily scans the saved day files in [start, end], all of them if no range is given.

    Args:
        data_dir (pathlib.Path)
        start: A date, or anything `wrds_utils.as_date` accepts; `None` for no lower bound.
        end: The same, for the upper bound.
        subdir (str): Folder under `data_dir` holding the day files.

    Returns:
        polars.LazyFrame

    Raises:
        FileNotFoundError: No day file falls in the range.
        ValueError: A day file is from an older version of the pull.
    """
    lo = as_date(start).strftime("%Y%m%d") if start is not None else "00000000"
    hi = as_date(end).strftime("%Y%m%d") if end is not None else "99999999"
    files = sorted(f for f in (Path(data_dir) / subdir).glob("*/*.parquet") if lo <= f.stem <= hi)
    if not files:
        raise FileNotFoundError(f"no signing day files in {Path(data_dir) / subdir} for {lo}..{hi}")
    stale = [f.stem for f in files if not is_current(f)]
    if stale:
        raise ValueError(f"{len(stale):,} of {len(files):,} signing days in {lo}..{hi} are in an old format "
                         f"(first {stale[0]}, last {stale[-1]}); rerun the pull for that range")
    return pl.scan_parquet(files)


CELL_KEY = ["bjzz", "midsd", "avgprice"]

MONTHLY_COLUMNS = [
    "month",
    "disagree_rate",
    "disagree_rate_ex_bw",
    "disagree_rate_ew",
    "n_trades_signed",
    "n_stocks",
    "n_days",
    "unsigned_bjzz_share",
    "at_midpoint_share",
    "no_quote_share",
]


def _both_signed() -> pl.Expr:
    """Rows where each rule gave a direction, which is the denominator the series uses."""
    sides = [SELL, BUY]
    return pl.col("bjzz").is_in(sides) & pl.col("midsd").is_in(sides)


def _trades_where(cond: pl.Expr) -> pl.Expr:
    """Trade count summed over rows matching `cond`. Mirrors the conditional sums in `retail_classification.aggregate_stock_day`."""
    return pl.when(cond).then(pl.col("n")).otherwise(0).sum()


def _rate(num: str, den: str) -> pl.Expr:
    """`num` over `den`, null rather than an error where nothing was signed."""
    return pl.when(pl.col(den) > 0).then(pl.col(num) / pl.col(den)).otherwise(None)


def implied_disagreement(bjzz_accuracy: float, midpoint_accuracy: float = MIDPOINT_ACCURACY) -> float:
    """The disagreement rate two rules of the given accuracies would produce.

    Signs are binary, so the rules differ exactly when one of them is wrong: two
    simultaneous errors flip both and agree again. Assumes the errors are
    independent, which is why these are reference points and not predictions --
    both rules misread the same hard trades (wide spreads, stale quotes), and
    correlated errors would put the true figure below this.

    Args:
        bjzz_accuracy (float): Share of trades the sub-penny rule signs correctly.
        midpoint_accuracy (float): The same for midpoint signing.

    Returns:
        float
    """
    a = 1 - bjzz_accuracy
    b = 1 - midpoint_accuracy
    return a * (1 - b) + (1 - a) * b


def signing_by_permno(signing: pl.LazyFrame, link: pl.LazyFrame | None = None,
                      keep: pl.LazyFrame | None = None) -> pl.LazyFrame:
    """Sums the symbol-level cells to PERMNO-day, on the retail panel's universe.

    Follows `build_retail_panel.taq_by_permno` step for step, over this module's
    cells rather than the panel's columns: take the WRDS-link PERMNO where it
    exists and the CUSIP-link PERMNO otherwise, drop unlinked symbols, drop
    repeated link rows, drop symbol-days that map to more than one PERMNO, then
    keep the stock-days in `keep`.

    Args:
        signing (polars.LazyFrame): Day files as `load_signing` returns them.
        link (polars.LazyFrame | None): The CUSIP link; `None` uses the WRDS
            link alone and leaves about 30% of symbol-days unlinked.
        keep (polars.LazyFrame | None): Stock-days to keep, needing `permno` and
            `date`; `None` applies no screen at all.

    Returns:
        polars.LazyFrame
    """
    linked = apply_cusip_link(signing, link)
    linked = linked.filter(pl.col("permno").is_not_null())
    linked = linked.unique(subset=[*SYMBOL_KEY, "permno", *CELL_KEY], keep="first")
    linked = linked.filter(pl.col("permno").n_unique().over(SYMBOL_KEY) == 1)
    if keep is not None:
        linked = linked.join(keep.select("permno", "date"), on=["permno", "date"], how="semi")
    return linked.group_by("permno", "date", *CELL_KEY).agg(pl.col("n", "shares").sum())


def monthly_divergence(by_permno: pl.LazyFrame, start=SERIES_START, end=SERIES_END) -> pl.DataFrame:
    """The monthly share of trades the two rules sign differently, over [start, end].

    `disagree_rate` pools trades across the month (summed disagreements over
    summed both-signed trades); `disagree_rate_ew` averages the per-stock-day
    rate instead, so it weights a thinly traded stock like a heavy one. The
    three `_share` columns are over *all* TRF trades, not the both-signed
    subsample, so they say how much of the tape each rule declines to sign.

    Args:
        by_permno (polars.LazyFrame): As `signing_by_permno` returns it.
        start: A date, or anything `wrds_utils.as_date` accepts.
        end: The same, inclusive.

    Returns:
        polars.DataFrame
    """
    both = _both_signed()
    differ = both & (pl.col("bjzz") != pl.col("midsd"))
    not_bw = ~pl.col("avgprice")
    monthly = by_permno.with_columns(month=pl.col("date").dt.truncate("1mo"))
    monthly = monthly.filter(pl.col("month").is_between(as_date(start), as_date(end)))

    per_stock_day = monthly.group_by("permno", "date", "month").agg(
        signed=_trades_where(both),
        differ=_trades_where(differ),
    )
    per_stock_day = per_stock_day.filter(pl.col("signed") > 0)
    per_stock_day = per_stock_day.with_columns(rate=pl.col("differ") / pl.col("signed"))
    equal_weighted = per_stock_day.group_by("month").agg(disagree_rate_ew=pl.col("rate").mean())

    out = monthly.group_by("month").agg(
        signed=_trades_where(both),
        differ=_trades_where(differ),
        signed_ex_bw=_trades_where(both & not_bw),
        differ_ex_bw=_trades_where(differ & not_bw),
        trd=pl.col("n").sum(),
        bjzz_unsigned=_trades_where(pl.col("bjzz") == UNSIGNED),
        at_midpoint=_trades_where(pl.col("midsd") == UNSIGNED),
        no_quote=_trades_where(pl.col("midsd") == NO_QUOTE),
        n_stocks=pl.col("permno").n_unique(),
        n_days=pl.col("date").n_unique(),
    )
    out = out.join(equal_weighted, on="month", how="left")
    out = out.with_columns(
        disagree_rate=_rate("differ", "signed"),
        disagree_rate_ex_bw=_rate("differ_ex_bw", "signed_ex_bw"),
        n_trades_signed=pl.col("signed"),
        unsigned_bjzz_share=_rate("bjzz_unsigned", "trd"),
        at_midpoint_share=_rate("at_midpoint", "trd"),
        no_quote_share=_rate("no_quote", "trd"),
    )
    return out.select(MONTHLY_COLUMNS).sort("month").collect()


def plot_divergence(m: pd.DataFrame, path: Path) -> None:
    """Draws the monthly disagreement series and saves it to `path`.

    Args:
        m (pandas.DataFrame): As `monthly_divergence` returns it, converted with
            `polars.DataFrame.to_pandas`.
        path (pathlib.Path)
    """
    m = m.assign(month=pd.to_datetime(m["month"]).astype("datetime64[ns]")).set_index("month")
    lo, hi = pd.Timestamp(m.index.min()), pd.Timestamp(m.index.max())
    fig, ax = plt.subplots(figsize=(9, 5.5))

    # The GME squeeze moved retail volume, not how a print is signed.
    _events(ax, lo, hi, skip=("GME squeeze",))
    anchors = [(implied_disagreement(BJZZ_ACCURACY_2010), "BJZZ 2010: 98% vs 95% implies 7%"),
               (implied_disagreement(BARBER_BJZZ_ACCURACY), "Barber et al.: 72% vs 95% implies 30%")]
    for level, name in anchors:
        ax.axhline(level, color=INK2, lw=0.8, ls=(0, (1, 2)), zorder=1)
        ax.annotate(name, xy=(0.005, level), xycoords=ax.get_yaxis_transform(), xytext=(0, 3),
                    textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK2)

    labels = []
    series = [("disagree_rate", BLUE, "All TRF prints"),
              ("disagree_rate_ex_bw", ORANGE, "Excluding average-price")]
    for col, color, name in series:
        s = m[col].dropna()
        ax.plot(s.index, s.values, color=color, lw=2)
        labels.append((s.index[-1], s.values[-1], name, color))

    ax.set_title("Share of TRF trades the BJZZ and midpoint rules sign differently",
                 loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.set_ylim(bottom=0)
    ax.set_xlim(mdates.date2num(lo), mdates.date2num(hi) + 30)  # room for the end labels
    fig.tight_layout(rect=(0, 0.08, 0.81, 1))
    _end_labels(ax, labels)
    fig.text(0.01, 0.005,
             "Monthly share of TRF trades signed oppositely by the BJZZ sub-penny rule and by the NBBO midpoint, "
             "among trades both rules sign.\nCRSP common stocks, price >= $1; the 2nd, 3rd and 4th Tuesday of each "
             "month. Reference lines are what each paper's reported accuracy\nimplies if the two rules erred "
             "independently, taking midpoint signing at 95%; correlated errors would put them lower.",
             fontsize=8, color=INK2)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def build_exhibits(data_dir=DATA_DIR, output_dir=OUTPUT_DIR) -> pl.DataFrame:
    """Builds the monthly series and the figure, and writes both.

    Args:
        data_dir (pathlib.Path)
        output_dir (pathlib.Path)

    Returns:
        polars.DataFrame: The monthly series, as written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    signing = load_signing(data_dir)
    link = pl.scan_parquet(CUSIP_LINK_PATH) if Path(CUSIP_LINK_PATH).exists() else None
    if link is None:
        log.warning("%s is missing: falling back to the WRDS link alone", CUSIP_LINK_PATH)
    universe = scan_retail_panel(data_dir).select("permno", "date")
    by_permno = signing_by_permno(signing, link, universe)
    m = monthly_divergence(by_permno)
    m.write_parquet(output_dir / "signing_divergence_monthly.parquet")
    m.write_csv(output_dir / "signing_divergence_monthly.csv")
    plot_divergence(m.to_pandas(), output_dir / "signing_divergence.png")
    return m


def main() -> None:
    """Runs the pull or the exhibits from the command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    pull = sub.add_parser("pull", help="pull the sampled days from WRDS (resumable)")
    pull.add_argument("--start", default=START_DATE.isoformat())
    pull.add_argument("--end", default=END_DATE.isoformat())
    pull.add_argument("--workers", type=int, default=N_WORKERS)
    pull.add_argument("--overwrite", action="store_true")
    sub.add_parser("exhibits", help="build the monthly series and the figure")
    args = p.parse_args()

    SIGNING_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(DATA_DIR / "pull_signing.log")])
    if args.command == "exhibits":
        m = build_exhibits()
        with pl.Config(tbl_rows=12, tbl_cols=-1):
            print(m.select("month", "disagree_rate", "disagree_rate_ex_bw", "n_trades_signed", "n_stocks"))
        raise SystemExit(0)
    failed = pull_signing(args.start, args.end, SIGNING_DIR, args.workers, args.overwrite)
    if not failed:
        mark_complete(SIGNING_DIR, args.start, args.end)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
