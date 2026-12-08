"""Unit tests for the BJZZ retail classification rule.

Hand-constructed prints cover each region of the sub-penny interval, the open
boundaries at 0.4 and 0.6 of a cent, round pennies, non-TRF venues, odd lots,
and the floating-point trap at 10.006.

The last test (marked ``wrds``) pulls raw trades for a few symbols and checks
that the server-side SQL gives exactly the same stock-day aggregates as the
polars implementation. It is skipped unless RUN_WRDS_TESTS=1.
"""

import os
from decimal import Decimal

import polars as pl
import pytest

from retail_classification import (
    AGG_COLUMNS,
    BIN_COLUMNS,
    BIN_NAMES,
    RETAIL_COLUMNS,
    aggregate_stock_day,
    classify_trade,
    classify_trades,
    daily_aggregation_sql,
    raw_trades_sql,
    retail_measures,
    subpenny_fraction,
    widen_bins,
    z_bin,
    zbin_index_sql,
)

# (price, ex, expected side, why)
PRINTS = [
    (10.0001, "D", "sell", "Z = 0.01, just above a round penny"),
    (10.0039, "D", "sell", "Z = 0.39"),
    (10.00399, "D", "sell", "Z = 0.399, just inside the sell interval"),
    (10.004, "D", None, "Z = 0.4 exactly: open interval, not a sell"),
    (10.0045, "D", None, "Z = 0.45: near the half-penny"),
    (10.005, "D", None, "Z = 0.5: half-penny (midpoint crosses)"),
    (10.0055, "D", None, "Z = 0.55: near the half-penny"),
    (10.006, "D", None, "Z = 0.6 exactly: naive floats call this a buy"),
    (10.00601, "D", "buy", "Z = 0.601, just inside the buy interval"),
    (10.0061, "D", "buy", "Z = 0.61"),
    (10.0099, "D", "buy", "Z = 0.99, just below a round penny"),
    (10.01, "D", None, "round penny"),
    (10.00, "D", None, "round dollar"),
    (10.0039, "Q", None, "sub-penny price but on an exchange (Nasdaq)"),
    (10.0061, "N", None, "sub-penny price but on an exchange (NYSE)"),
    (0.5061, "D", "buy", "price below $1"),
    (1234.5639, "D", "sell", "high price, Z = 0.39"),
    (1234.5661, "D", "buy", "high price, Z = 0.61"),
    (25.123456, "D", "sell", "six decimals, Z = 0.3456"),
    (25.126789, "D", "buy", "six decimals, Z = 0.6789"),
]


@pytest.mark.parametrize("price, ex, expected, why", PRINTS)
def test_classify_trade_scalar(price, ex, expected, why):
    assert classify_trade(price, ex) == expected, why


@pytest.mark.parametrize("price, ex, expected, why", PRINTS)
def test_classify_trades_vectorized_matches_scalar(price, ex, expected, why):
    out = classify_trades(pl.DataFrame({"price": [price], "ex": [ex]}))
    assert out["side"][0] == expected, why


def test_naive_float_would_misclassify_10_006():
    """Documents why the implementation avoids float modulo."""
    assert (10.006 * 100) % 1 > 0.6  # the naive rule would say "buy"
    assert subpenny_fraction(10.006) == Decimal("0.6")
    assert classify_trade(10.006, "D") is None


def test_subpenny_fraction_values():
    assert subpenny_fraction(10.0039) == Decimal("0.39")
    assert subpenny_fraction(10.01) == Decimal(0)
    assert subpenny_fraction("7.9999") == Decimal("0.99")
    with pytest.raises(ValueError):
        subpenny_fraction(0)


# (price, expected bin): every bin, both edges of each bin
BIN_CASES = [
    (10.00, "z0"), (10.0001, "s1"), (10.00099, "s1"), (10.001, "s2"), (10.0039, "s4"),
    (10.004, "s5"), (10.00499, "s5"), (10.005, "mid"), (10.00501, "b5"), (10.006, "b5"),
    (10.00601, "b4"), (10.007, "b4"), (10.00701, "b3"), (10.009, "b2"), (10.00901, "b1"),
    (10.0099, "b1"), (25.123456, "s4"), (25.126789, "b4"),
]


@pytest.mark.parametrize("price, expected", BIN_CASES)
def test_z_bin_scalar_and_vectorized(price, expected):
    assert z_bin(price, "D") == expected
    out = aggregate_stock_day(pl.DataFrame(
        {"date": ["d"], "sym_root": ["A"], "sym_suffix": [""], "ex": ["D"], "price": [price], "size": [7]}))
    nonzero = [c[:-4] for c in BIN_COLUMNS if c.endswith("_vol") and not c.endswith("_odd_vol")
               and out[c][0] > 0]
    assert nonzero == [expected]


def test_z_bin_not_trf():
    assert z_bin(10.0039, "Q") is None


def _agg(prices, exs=None, sizes=None):
    n = len(prices)
    return aggregate_stock_day(pl.DataFrame({
        "date": ["d"] * n, "sym_root": ["A"] * n, "sym_suffix": [""] * n,
        "ex": exs or ["D"] * n, "price": prices, "size": sizes or [100] * n}))


@pytest.mark.parametrize("cutoff", [1, 2, 3, 4, 5])
def test_retail_measures_match_open_intervals_at_any_cutoff(cutoff):
    """Bins reproduce 0 < Z < c/10 and Z > 1 - c/10 exactly, edges included."""
    zs = [Decimal(i) / 1000 for i in range(1000)]  # every 0.001 of a cent
    prices = [float(Decimal(10) + z / 100) for z in zs]
    out = _agg(prices).select(retail_measures(cutoff)).row(0, named=True)
    c = Decimal(cutoff) / 10
    assert out["mrstrd"] == sum(Decimal(0) < z < c for z in zs)
    assert out["mrbtrd"] == sum(z > 1 - c for z in zs)


def test_retail_measures_cutoff_4_is_bjzz():
    prices = [p for p, ex, *_ in PRINTS]
    exs = [ex for p, ex, *_ in PRINTS]
    out = _agg(prices, exs).select(retail_measures()).row(0, named=True)
    assert out["mrbtrd"] == sum(e == "buy" for *_, e, _ in PRINTS)
    assert out["mrstrd"] == sum(e == "sell" for *_, e, _ in PRINTS)
    with pytest.raises(ValueError):
        retail_measures(6)


def test_bins_partition_offex():
    trades = [10.0061, 10.0099, 10.0039, 10.005, 10.01, 10.0061, 10.0002, 10.004, 10.006]
    out = _agg(trades, ["D"] * 5 + ["Q"] + ["D"] * 3, [100, 50, 300, 200, 1000, 400, 10, 5, 7])
    r = out.row(0, named=True)
    assert sum(r[f"{b}_trd"] for b in BIN_NAMES) == r["offex_trd"] == 8
    assert sum(r[f"{b}_vol"] for b in BIN_NAMES) == r["offex_vol"] == 1672


def test_aggregate_stock_day():
    trades = pl.DataFrame(
        {
            "date": ["2013-06-12"] * 7 + ["2013-06-12"],
            "sym_root": ["AAA"] * 7 + ["BBB"],
            "sym_suffix": [""] * 8,
            "ex": ["D", "D", "D", "D", "D", "Q", "D", "D"],
            "price": [10.0061, 10.0099, 10.0039, 10.005, 10.01, 10.0061, 10.0002, 5.0070],
            "size": [100, 50, 300, 200, 1000, 400, 10, 100],
        }
    )
    out = aggregate_stock_day(trades)
    assert out.columns == ["date", "sym_root", "sym_suffix", *AGG_COLUMNS]
    out = out.with_columns(retail_measures())
    a = out.filter(pl.col("sym_root") == "AAA").row(0, named=True)
    assert a["trd"] == 7 and a["vol"] == 2060
    assert a["odd_trd"] == 2 and a["odd_vol"] == 60  # all venues
    assert a["offex_trd"] == 6 and a["offex_vol"] == 1660
    assert a["mrbtrd"] == 2 and a["mrbvol"] == 150  # 10.0061, 10.0099
    assert a["mrstrd"] == 2 and a["mrsvol"] == 310  # 10.0039, 10.0002
    assert a["odd_mrbtrd"] == 1 and a["odd_mrbvol"] == 50
    assert a["odd_mrstrd"] == 1 and a["odd_mrsvol"] == 10
    assert a["halfpenny_vol"] == 200
    assert a["subpenny_vol"] == 660  # every TRF print not on a round penny
    assert a["mid_vol"] == 200 and a["z0_vol"] == 1000
    b = out.filter(pl.col("sym_root") == "BBB").row(0, named=True)
    assert b["mrbvol"] == 100 and b["mrsvol"] == 0
    assert set(RETAIL_COLUMNS) <= set(out.columns)


def test_zbin_index_sql_matches_bin_spec_for_every_z():
    """Evaluate the SQL arithmetic in Python (int division) for all 10,000 z values."""
    from retail_classification import Z_BINS

    expr = zbin_index_sql("z")
    # translate the CASE into Python: same constants, // for integer division
    def sql_index(z):
        if z == 0:
            return 0
        if z == 5000:
            return 6
        if z < 5000:
            return z // 1000 + 1
        return 11 - (10000 - z) // 1000

    assert "z / 1000 + 1" in expr and "11 - (10000 - z) / 1000" in expr
    for z in range(10000):
        spec = [i for i, (_, lo, li, hi, hiinc) in enumerate(Z_BINS)
                if (z >= lo if li else z > lo) and (z <= hi if hiinc else z < hi)]
        assert spec == [sql_index(z)], z


def test_widen_bins_matches_aggregate_stock_day():
    """Long (symbol, zbin, odd) rows widened == the direct polars aggregation."""
    trades = pl.DataFrame({
        "date": ["d"] * 6, "sym_root": ["A"] * 5 + ["B"], "sym_suffix": [""] * 6,
        "ex": ["D", "D", "Q", "D", "D", "Q"],
        "price": [10.0061, 10.0061, 10.0061, 10.005, 10.01, 3.0],
        "size": [100, 30, 400, 200, 50, 10],
    })
    z = (pl.col("price") * 1_000_000).round(0).cast(pl.Int64) % 10_000
    idx = (pl.when(z == 0).then(0).when(z == 5000).then(6).when(z < 5000).then(z // 1000 + 1)
           .otherwise(11 - (10_000 - z) // 1000))
    long = (trades.with_columns(zbin=pl.when(pl.col("ex") == "D").then(idx), odd=pl.col("size") < 100)
            .group_by("date", "sym_root", "sym_suffix", "zbin", "odd")
            .agg(n=pl.len().cast(pl.Int64), shares=pl.col("size").sum().cast(pl.Int64))
            .with_columns(permno=pl.lit(None, dtype=pl.Int64)))
    wide = widen_bins(long).drop("permno")
    direct = aggregate_stock_day(trades)
    assert wide.equals(direct)


def test_sql_groups_by_bin_trf_only():
    sql = daily_aggregation_sql("20130612")
    assert "taqm_2013.ctm_20130612" in sql
    assert "CASE WHEN ex = 'D' THEN" in sql  # exchange trades get a NULL bin
    assert "GROUP BY 1, 2, 3, 4" in sql
    assert "tr_corr = '00'" in sql


def test_symbol_filter_is_quoted():
    sql = daily_aggregation_sql("20130612", symbols=["AAPL", "O'X"])
    assert "sym_root IN ('AAPL', 'O''X')" in sql


@pytest.mark.skipif(os.environ.get("RUN_WRDS_TESTS") != "1", reason="needs WRDS")
@pytest.mark.parametrize("date", ["20130612", "20240612"])
def test_sql_matches_python_on_real_trades(date):
    from wrds_utils import connect

    symbols = ["AAPL", "F", "GME", "BRK", "SIRI"]
    db = connect()
    try:
        raw = pl.from_pandas(db.raw_sql(raw_trades_sql(date, symbols)))
        long = pl.from_pandas(db.raw_sql(daily_aggregation_sql(date, symbols)))
    finally:
        db.close()
    raw = raw.with_columns(pl.col("price").cast(pl.Float64), pl.col("size").cast(pl.Int64))
    py_agg = aggregate_stock_day(raw)
    sql_agg = widen_bins(long.with_columns(
        pl.col("zbin").cast(pl.Int64), pl.col("odd").cast(pl.Boolean),
        pl.col("n", "shares").cast(pl.Int64), pl.col("permno").cast(pl.Int64)))
    keys = ["sym_root", "sym_suffix"]
    left = py_agg.select(keys + AGG_COLUMNS).sort(keys)
    right = (
        sql_agg.select(keys + AGG_COLUMNS)
        .with_columns(pl.col(AGG_COLUMNS).cast(pl.Int64))
        .sort(keys)
    )
    assert left.height > 0
    assert left.equals(right)
