"""Shared helpers for WRDS pulls: a robust connection and date parsing.

Authentication uses ``WRDS_USERNAME`` from ``.env`` and the password in
``~/.pgpass`` (see README). With a .pgpass entry, no password prompt appears.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import wrds

from settings import config

# The wrds package's defaults set no timeouts. A session that WRDS drops then
# leaves the client blocked on a dead socket indefinitely (seen 2026-12-07).
# TCP keepalives detect a dead peer in ~90 s, and statement_timeout bounds any
# single query. Both raise exceptions, which the pull scripts retry.
CONNECT_ARGS = {
    "sslmode": "require",
    "application_name": "bjzz_pipeline",
    "connect_timeout": 30,
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 6,
    "options": "-c statement_timeout=600000",  # 10 minutes, in ms
}


def connect() -> wrds.Connection:
    """Open a WRDS PostgreSQL connection with keepalives and timeouts.

    The username is read here, not at import, so modules import (and tests run)
    without a .env file; only an actual WRDS pull needs it.
    """
    # settings.config raises a clear "not defined ... set it in .env" error if missing
    return wrds.Connection(wrds_username=config("WRDS_USERNAME"), verbose=False, wrds_connect_args=CONNECT_ARGS)


def as_date(d) -> date:
    """Coerce a date, datetime, or 'YYYY-MM-DD' string to a date."""
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return datetime.strptime(str(d), "%Y-%m-%d").date()


def mark_complete(out_dir, start, end) -> bool:
    """Write ``out_dir/_complete`` (the doit target) only if [start, end] covers the
    project's full START_DATE..END_DATE, so a partial or test pull never marks a
    dataset as finished. Returns True if the marker was written."""
    full = as_date(start) <= as_date(config("START_DATE")) and as_date(end) >= as_date(config("END_DATE"))
    if full:
        Path(out_dir, "_complete").write_text(f"{as_date(start)}..{as_date(end)}\n")
    return full


def is_complete(out_dir, start, end) -> bool:
    """True if ``out_dir/_complete`` (written by :func:`mark_complete`) covers [start, end].

    This is the pull's own record of what is on disk. doit reads it to decide
    whether a pull is up to date, so data copied in from another machine counts
    as pulled. A missing or unreadable marker is not complete.
    """
    marker = Path(out_dir, "_complete")
    try:
        lo, hi = marker.read_text().strip().split("..")
        return as_date(lo) <= as_date(start) and as_date(hi) >= as_date(end)
    except (OSError, ValueError):
        return False


def write_parquet_atomic(df, path) -> None:
    """Write a polars DataFrame to ``path`` via a temp file, so an interrupted
    write never leaves a truncated parquet behind. Creates parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def parquet_covers(path, lo, hi, date_col="date", slack_days: int = 7) -> bool:
    """True if the saved file's dates span [lo, hi], allowing weekend/holiday slack."""
    import polars as pl

    d = pl.scan_parquet(path).select(a=pl.col(date_col).min(), b=pl.col(date_col).max()).collect()
    a, b = d["a"][0], d["b"][0]
    if a is None:
        return False
    return (a - as_date(lo)).days <= slack_days and (as_date(hi) - b).days <= slack_days
