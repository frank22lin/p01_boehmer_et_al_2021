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

Z bins (what is pulled)
-----------------------
The pull does not store the BJZZ buy/sell totals directly. It stores TRF
trades and shares in 12 bins of Z, which partition [0, 1):

    z0          Z = 0                   round penny
    s1 .. s5    [0.0, 0.1) .. [0.4, 0.5)   price just above a penny (s1 excludes Z = 0)
    mid         Z = 0.5                 half-penny (midpoint crosses)
    b5 .. b1    (0.5, 0.6] .. (0.9, 1.0)   price just below a penny

``sk`` and ``bk`` sit the same distance from the nearest round penny. Sell bins
include their lower edge and buy bins their upper edge, so for a cutoff of
``c`` tenths of a cent, ``s1..sc`` is exactly 0 < Z < c/10 and ``b1..bc`` is
exactly Z > 1 - c/10 (both open, as in BJZZ). :func:`retail_measures` turns
the bins into the BJZZ columns for any cutoff; ``cutoff=4`` is the paper's
rule. Each bin also has an odd-lot (< 100 shares) count and volume.

These are the 12 bins of BJZZ Figure 1 Panel B (round penny, half penny, and
ten 0.1-cent bins). Their Table XI Panel G split maps to: "less price
improvement" = s1+s2 (sells) and b1+b2 (buys); "more price improvement" =
s3+s4 and b3+b4. The paper does not say where Z = 0.2 or 0.8 exactly go; here
both are "more improvement".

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

BJZZ_CUTOFF = 4  # tenths of a cent: sell 0 < Z < 0.4, buy Z > 0.6
_TENTH = PENNY_UNITS // 10  # 1,000 units = 0.1 of a cent


def _bin_spec():
    """(name, lo, lo_inclusive, hi, hi_inclusive) in z units; the bins partition [0, 10,000)."""
    spec = [("z0", 0, True, 0, True)]
    spec += [(f"s{k}", (k - 1) * _TENTH, k > 1, k * _TENTH, False) for k in range(1, 6)]
    spec += [("mid", 5 * _TENTH, True, 5 * _TENTH, True)]
    spec += [(f"b{k}", PENNY_UNITS - k * _TENTH, False, PENNY_UNITS - (k - 1) * _TENTH, True)
             for k in range(5, 0, -1)]
    return spec


Z_BINS = _bin_spec()
BIN_NAMES = [b[0] for b in Z_BINS]
BIN_MEASURES = ["trd", "vol", "odd_trd", "odd_vol"]  # TRF trades/shares, and odd lots only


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


def z_bin(price, ex: str) -> str | None:
    """Name of the Z bin of one trade (None if not on a TRF). Independent of ``Z_BINS``."""
    if ex != OFF_EXCHANGE_CODE:
        return None
    z = subpenny_fraction(price)
    if z == 0:
        return "z0"
    if z == Decimal("0.5"):
        return "mid"
    if z < Decimal("0.5"):
        return f"s{int(z * 10) + 1}"
    return f"b{int((1 - z) * 10) + 1}"  # distance below the next penny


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


TOTAL_COLUMNS = [
    "trd",  # all trades, all venues
    "vol",  # all shares, all venues
    "odd_trd",  # the same, odd lots only (< 100 shares)
    "odd_vol",
    "offex_trd",  # TRF (ex = 'D') trades; equals the sum of the bin trades
    "offex_vol",
]
BIN_COLUMNS = [f"{b}_{m}" for b in BIN_NAMES for m in BIN_MEASURES]
AGG_COLUMNS = TOTAL_COLUMNS + BIN_COLUMNS  # what the pull stores, all Int64


def _bin_condition(lo, lo_inc, hi, hi_inc, z):
    """Polars condition for lo (<= | <) z (<= | <) hi."""
    return (z >= lo if lo_inc else z > lo) & (z <= hi if hi_inc else z < hi)


def aggregate_stock_day(trades: pl.DataFrame, keys=("date", "sym_root", "sym_suffix")):
    """Aggregate trades to one row per stock-day: totals plus Z-bin counts and volume.

    Expects columns ``price``, ``ex``, ``size`` plus ``keys``. Mirrors the
    server-side SQL in :func:`daily_aggregation_sql` exactly.
    """
    z = z_units_expr("price")
    off_ex = pl.col("ex") == OFF_EXCHANGE_CODE
    odd = pl.col("size") < ROUND_LOT
    size = pl.col("size").cast(pl.Int64)

    def n(cond):
        return cond.fill_null(False).cast(pl.Int64).sum()

    def v(cond):
        return pl.when(cond.fill_null(False)).then(size).otherwise(0).sum()

    bins = []
    for name, lo, lo_inc, hi, hi_inc in Z_BINS:
        in_bin = off_ex & _bin_condition(lo, lo_inc, hi, hi_inc, z)
        bins += [n(in_bin).alias(f"{name}_trd"), v(in_bin).alias(f"{name}_vol"),
                 n(in_bin & odd).alias(f"{name}_odd_trd"), v(in_bin & odd).alias(f"{name}_odd_vol")]
    return (
        trades.group_by(list(keys))
        .agg(
            pl.len().cast(pl.Int64).alias("trd"),
            size.sum().alias("vol"),
            n(odd).alias("odd_trd"),
            v(odd).alias("odd_vol"),
            n(off_ex).alias("offex_trd"),
            v(off_ex).alias("offex_vol"),
            *bins,
        )
        .select(*keys, *AGG_COLUMNS)
        .sort(list(keys))
    )


RETAIL_COLUMNS = ["mrbtrd", "mrstrd", "mrbvol", "mrsvol",
                  "odd_mrbtrd", "odd_mrstrd", "odd_mrbvol", "odd_mrsvol",
                  "subpenny_vol", "halfpenny_vol"]


def retail_measures(cutoff: int = BJZZ_CUTOFF, suffix: str = "") -> list[pl.Expr]:
    """BJZZ buy/sell columns from the Z bins, for a cutoff in tenths of a cent (1-5).

    ``cutoff=4`` is the paper: sell 0 < Z < 0.4, buy Z > 0.6. ``cutoff=3`` is
    sell 0 < Z < 0.3, buy Z > 0.7, and so on. Returns expressions named
    ``mrbvol{suffix}`` etc. (see ``RETAIL_COLUMNS``):

    * mrb/mrs trd/vol: marketable retail buys and sells, all sizes
    * odd_mrb/mrs trd/vol: the same, odd lots only
    * subpenny_vol: TRF shares not on a round penny
    * halfpenny_vol: TRF sub-penny shares left unclassified (0.4 <= Z <= 0.6 for cutoff 4)
    """
    if not 1 <= cutoff <= 5:
        raise ValueError(f"cutoff must be 1..5 tenths of a cent, got {cutoff}")
    buy = [f"b{k}" for k in range(1, cutoff + 1)]
    sell = [f"s{k}" for k in range(1, cutoff + 1)]
    unclassified = [b for b in BIN_NAMES if b not in buy + sell + ["z0"]]

    def total(bins, measure):
        return pl.sum_horizontal([pl.col(f"{b}_{measure}") for b in bins])

    out = {
        "mrbtrd": total(buy, "trd"), "mrstrd": total(sell, "trd"),
        "mrbvol": total(buy, "vol"), "mrsvol": total(sell, "vol"),
        "odd_mrbtrd": total(buy, "odd_trd"), "odd_mrstrd": total(sell, "odd_trd"),
        "odd_mrbvol": total(buy, "odd_vol"), "odd_mrsvol": total(sell, "odd_vol"),
        "subpenny_vol": pl.col("offex_vol") - pl.col("z0_vol"),
        "halfpenny_vol": total(unclassified, "vol"),
    }
    return [e.alias(f"{k}{suffix}") for k, e in out.items()]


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


def zbin_index_sql(z: str = "z") -> str:
    """SQL for the index into ``Z_BINS`` of a TRF trade, by integer arithmetic.

    z0 -> 0, s1..s5 -> 1..5, mid -> 6, b5..b1 -> 7..11. Cheaper than testing
    each bin's range. ``test_retail_classification.py`` checks it against
    ``Z_BINS`` for every z, and the WRDS test checks it on real trades.
    """
    half = PENNY_UNITS // 2
    return (f"CASE WHEN {z} = 0 THEN 0 WHEN {z} = {half} THEN 6 "
            f"WHEN {z} < {half} THEN {z} / {_TENTH} + 1 "
            f"ELSE 11 - ({PENNY_UNITS} - {z}) / {_TENTH} END")


def daily_aggregation_sql(date: str, symbols=None) -> str:
    """SQL that aggregates one TAQ day on the server, in long form.

    Returns one row per (symbol, zbin, odd) with ``n`` trades and ``shares``.
    ``zbin`` indexes ``Z_BINS`` for TRF trades and is NULL for exchange trades;
    ``odd`` flags odd lots. :func:`widen_bins` turns this into one row per
    stock-day with ``AGG_COLUMNS``. Grouping is much cheaper on the server than
    one conditional SUM per output column (5x+ faster on a 2020 day).

    ``date`` is 'YYYYMMDD'. ``price`` is an exact ``numeric`` column on WRDS, so
    ``MOD(ROUND(price * 1e6), 10000)`` is exact; it gives the same integer z
    units as the polars implementation.

    The CRSP PERMNO is attached server-side from the WRDS TAQ-CRSP daily link
    (``wrdsapps_link_crsp_taqm.taqmclink``, which ends in 2024); unmatched
    symbols are kept with a null PERMNO so they can be linked another way later.
    """
    y = date[:4]
    iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    return f"""
WITH raw AS (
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
           CASE WHEN ex = '{OFF_EXCHANGE_CODE}' THEN {zbin_index_sql()} END AS zbin,
           size < {ROUND_LOT} AS odd,
           COUNT(*)::bigint AS n,
           SUM(size)::bigint AS shares
    FROM raw
    GROUP BY 1, 2, 3, 4
)
SELECT DATE '{iso}' AS date, agg.*, l.permno
FROM agg
LEFT JOIN wrdsapps_link_crsp_taqm.taqmclink AS l
    ON l.date = DATE '{iso}'
   AND l.sym_root = agg.sym_root
   AND COALESCE(l.sym_suffix, '') = agg.sym_suffix
"""


def widen_bins(long: pl.DataFrame, keys=("date", "sym_root", "sym_suffix", "permno")) -> pl.DataFrame:
    """Long server output (one row per symbol, zbin, odd) -> one row per stock-day.

    A symbol the WRDS link maps to two PERMNOs keeps one row per PERMNO, each with
    the symbol's full totals; ``build_retail_panel`` drops such symbols.
    """
    n, sh = pl.col("n"), pl.col("shares")
    odd, zbin = pl.col("odd"), pl.col("zbin")

    def tot(col, cond=None):
        return (col if cond is None else col.filter(cond)).sum()

    exprs = [tot(n).alias("trd"), tot(sh).alias("vol"),
             tot(n, odd).alias("odd_trd"), tot(sh, odd).alias("odd_vol"),
             tot(n, zbin.is_not_null()).alias("offex_trd"), tot(sh, zbin.is_not_null()).alias("offex_vol")]
    for i, name in enumerate(BIN_NAMES):
        b = zbin == i
        exprs += [tot(n, b).alias(f"{name}_trd"), tot(sh, b).alias(f"{name}_vol"),
                  tot(n, b & odd).alias(f"{name}_odd_trd"), tot(sh, b & odd).alias(f"{name}_odd_vol")]
    return (
        long.group_by(list(keys))
        .agg(exprs)
        .with_columns(pl.col(AGG_COLUMNS).cast(pl.Int64))
        .select(*keys, *AGG_COLUMNS)
        .sort([k for k in keys if k != "permno"])
    )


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
