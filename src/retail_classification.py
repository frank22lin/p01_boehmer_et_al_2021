"""The Boehmer, Jones, Zhang, and Zhang (2021) retail trade classification rule.

For every trade reported to a FINRA trade reporting facility (TAQ exchange
code "D"), let

    Z = 100 * mod(P, 0.01)

be the fraction of a penny in the trade price P, so Z is in [0, 1).

* 0   < Z < 0.4  -> marketable retail **sell** (price just above a round penny)
* 0.6 < Z < 1    -> marketable retail **buy**  (price just below a round penny)
* Z = 0 (round penny) or 0.4 <= Z <= 0.6 (near the half-penny) -> unclassified

(BJZZ, Section I.B.) Both intervals are open, so prices that land exactly on
0.4 or 0.6 of a cent are *not* retail.

Floating point trap
-------------------
The naive float computation gets the boundaries wrong::

    >>> (10.006 * 100) % 1
    0.6000000000000227      # would be classified as a buy; it should be excluded

This module therefore does the arithmetic in integers: prices are scaled to
micro-dollars (1e-6), which is exact for every TAQ price (TAQ reports at most
six decimals), and Z is measured in units of 1/10,000 of a cent:

    z_units = round(P * 1e6) mod 10_000      # 0 .. 9_999
    sell:  0     < z_units < 4_000
    buy:   6_000 < z_units

The server-side SQL in :func:`daily_aggregation_sql` applies the same rule on
the exact ``numeric`` price column in WRDS PostgreSQL, and
``test_retail_classification.py`` checks that the two implementations agree.
"""

from __future__ import annotations

from decimal import Decimal

import polars as pl

OFF_EXCHANGE_CODE = "D"

# Rule thresholds, in units of 1/10,000 of a cent (i.e., 1e-6 dollars mod 1 cent).
PENNY_UNITS = 10_000
SELL_UPPER = 4_000  # Z < 0.4
BUY_LOWER = 6_000  # Z > 0.6

# Odd lots (< 100 shares) appear on the consolidated tape from December 2013.
ROUND_LOT = 100

# Regular trading hours used for all aggregates.
MARKET_OPEN = "09:30:00"
MARKET_CLOSE = "16:00:00"


# ---------------------------------------------------------------------------
# Scalar reference implementation (used by unit tests and for documentation)
# ---------------------------------------------------------------------------
def subpenny_fraction(price) -> Decimal:
    """Return Z = 100 * mod(P, 0.01) exactly, as a Decimal in [0, 1).

    Floats are converted through their shortest repr, so ``10.006`` is treated
    as the decimal 10.006 rather than its binary approximation.
    """
    p = Decimal(str(price))
    if p <= 0:
        raise ValueError(f"price must be positive, got {price!r}")
    return (p * 100) % 1


def classify_trade(price, ex: str) -> str | None:
    """Classify one trade as 'buy', 'sell', or None (not marketable retail)."""
    if ex != OFF_EXCHANGE_CODE:
        return None
    z = subpenny_fraction(price)
    if Decimal(0) < z < Decimal("0.4"):
        return "sell"
    if Decimal("0.6") < z < Decimal(1):
        return "buy"
    return None


# ---------------------------------------------------------------------------
# Vectorized implementation (polars)
# ---------------------------------------------------------------------------
def z_units_expr(price_col: str = "price") -> pl.Expr:
    """Z in integer units of 1/10,000 of a cent: round(P * 1e6) mod 10,000."""
    micro = (pl.col(price_col).cast(pl.Float64) * 1_000_000).round(0).cast(pl.Int64)
    return micro % PENNY_UNITS


def classify_trades(trades: pl.DataFrame | pl.LazyFrame, price_col="price", ex_col="ex"):
    """Add ``z_units`` and ``side`` ('buy' / 'sell' / null) columns to a trade table."""
    z = z_units_expr(price_col)
    off_ex = pl.col(ex_col) == OFF_EXCHANGE_CODE
    side = (
        pl.when(off_ex & (z > 0) & (z < SELL_UPPER))
        .then(pl.lit("sell"))
        .when(off_ex & (z > BUY_LOWER))
        .then(pl.lit("buy"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
    )
    return trades.with_columns(z_units=z).with_columns(side=side)


AGG_COLUMNS = [
    "trd",  # all trades, all venues
    "vol",  # all shares, all venues
    "offex_trd",  # TRF (ex = 'D') trades
    "offex_vol",
    "subpenny_vol",  # TRF shares at any non-round-penny price
    "halfpenny_vol",  # TRF shares with 0.4 <= Z <= 0.6
    "mrbtrd",  # marketable retail buys / sells, all sizes
    "mrstrd",
    "mrbvol",
    "mrsvol",
    "odd_mrbtrd",  # the same, odd lots only (< 100 shares)
    "odd_mrstrd",
    "odd_mrbvol",
    "odd_mrsvol",
]


def aggregate_stock_day(trades: pl.DataFrame, keys=("date", "sym_root", "sym_suffix")):
    """Aggregate classified trades to one row per stock-day.

    Expects columns ``price``, ``ex``, ``size`` plus ``keys``. Mirrors the
    server-side SQL in :func:`daily_aggregation_sql` exactly.
    """
    t = classify_trades(trades)
    off_ex = pl.col("ex") == OFF_EXCHANGE_CODE
    z = pl.col("z_units")
    buy = pl.col("side") == "buy"
    sell = pl.col("side") == "sell"
    odd = pl.col("size") < ROUND_LOT
    size = pl.col("size").cast(pl.Int64)

    def n(cond):
        return cond.fill_null(False).cast(pl.Int64).sum()

    def v(cond):
        return pl.when(cond.fill_null(False)).then(size).otherwise(0).sum()

    return (
        t.group_by(list(keys))
        .agg(
            trd=pl.len().cast(pl.Int64),
            vol=size.sum(),
            offex_trd=n(off_ex),
            offex_vol=v(off_ex),
            subpenny_vol=v(off_ex & (z > 0)),
            halfpenny_vol=v(off_ex & (z >= SELL_UPPER) & (z <= BUY_LOWER)),
            mrbtrd=n(buy),
            mrstrd=n(sell),
            mrbvol=v(buy),
            mrsvol=v(sell),
            odd_mrbtrd=n(buy & odd),
            odd_mrstrd=n(sell & odd),
            odd_mrbvol=v(buy & odd),
            odd_mrsvol=v(sell & odd),
        )
        .sort(list(keys))
    )


# ---------------------------------------------------------------------------
# Server-side SQL (WRDS PostgreSQL, taqm_YYYY.ctm_YYYYMMDD)
# ---------------------------------------------------------------------------
def trade_filter_sql() -> str:
    """WHERE clause shared by the aggregation and raw-trade queries."""
    return (
        "tr_corr = '00' AND price > 0 AND size > 0 "
        f"AND time_m >= '{MARKET_OPEN}' AND time_m <= '{MARKET_CLOSE}'"
    )


def _symbol_filter(symbols) -> str:
    if not symbols:
        return ""
    quoted = ", ".join("'" + s.replace("'", "''") + "'" for s in symbols)
    return f" AND sym_root IN ({quoted})"


def daily_aggregation_sql(date: str, symbols=None) -> str:
    """SQL that classifies and aggregates one TAQ day to stock-day on the server.

    ``date`` is 'YYYYMMDD'. ``price`` is an exact ``numeric`` column on WRDS, so
    ``mod(price * 100, 1)`` has no rounding error; it is converted to the same
    integer units used by the polars implementation.

    The CRSP PERMNO is attached server-side from the WRDS TAQ-CRSP daily link
    (``wrdsapps_link_crsp_taqm.taqmclink``, which ends in 2024); unmatched
    symbols are kept with a null PERMNO so they can be linked another way later.
    """
    y = date[:4]
    iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    return f"""
WITH t AS (
    SELECT sym_root,
           COALESCE(sym_suffix, '') AS sym_suffix,
           ex,
           size::bigint AS size,
           MOD(ROUND(price * 1000000), {PENNY_UNITS})::int AS z
    FROM taqm_{y}.ctm_{date}
    WHERE {trade_filter_sql()}{_symbol_filter(symbols)}
),
agg AS (
    SELECT sym_root, sym_suffix,
        COUNT(*)::bigint AS trd,
        SUM(size)::bigint AS vol,
        SUM(CASE WHEN ex = 'D' THEN 1 ELSE 0 END)::bigint AS offex_trd,
        SUM(CASE WHEN ex = 'D' THEN size ELSE 0 END)::bigint AS offex_vol,
        SUM(CASE WHEN ex = 'D' AND z > 0 THEN size ELSE 0 END)::bigint AS subpenny_vol,
        SUM(CASE WHEN ex = 'D' AND z >= {SELL_UPPER} AND z <= {BUY_LOWER}
                 THEN size ELSE 0 END)::bigint AS halfpenny_vol,
        SUM(CASE WHEN ex = 'D' AND z > {BUY_LOWER} THEN 1 ELSE 0 END)::bigint AS mrbtrd,
        SUM(CASE WHEN ex = 'D' AND z > 0 AND z < {SELL_UPPER} THEN 1 ELSE 0 END)::bigint AS mrstrd,
        SUM(CASE WHEN ex = 'D' AND z > {BUY_LOWER} THEN size ELSE 0 END)::bigint AS mrbvol,
        SUM(CASE WHEN ex = 'D' AND z > 0 AND z < {SELL_UPPER} THEN size ELSE 0 END)::bigint AS mrsvol,
        SUM(CASE WHEN ex = 'D' AND z > {BUY_LOWER} AND size < {ROUND_LOT}
                 THEN 1 ELSE 0 END)::bigint AS odd_mrbtrd,
        SUM(CASE WHEN ex = 'D' AND z > 0 AND z < {SELL_UPPER} AND size < {ROUND_LOT}
                 THEN 1 ELSE 0 END)::bigint AS odd_mrstrd,
        SUM(CASE WHEN ex = 'D' AND z > {BUY_LOWER} AND size < {ROUND_LOT}
                 THEN size ELSE 0 END)::bigint AS odd_mrbvol,
        SUM(CASE WHEN ex = 'D' AND z > 0 AND z < {SELL_UPPER} AND size < {ROUND_LOT}
                 THEN size ELSE 0 END)::bigint AS odd_mrsvol
    FROM t
    GROUP BY sym_root, sym_suffix
)
SELECT DATE '{iso}' AS date, agg.*, l.permno
FROM agg
LEFT JOIN wrdsapps_link_crsp_taqm.taqmclink AS l
    ON l.date = DATE '{iso}'
   AND l.sym_root = agg.sym_root
   AND COALESCE(l.sym_suffix, '') = agg.sym_suffix
"""


def raw_trades_sql(date: str, symbols) -> str:
    """Raw filtered trades for a few symbols (used to validate the SQL rule)."""
    y = date[:4]
    iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    return f"""
SELECT DATE '{iso}' AS date, sym_root, COALESCE(sym_suffix, '') AS sym_suffix,
       ex, size, price
FROM taqm_{y}.ctm_{date}
WHERE {trade_filter_sql()}{_symbol_filter(symbols)}
"""
