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
    aggregate_stock_day,
    classify_trade,
    classify_trades,
    daily_aggregation_sql,
    raw_trades_sql,
    subpenny_fraction,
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
    a = out.filter(pl.col("sym_root") == "AAA").row(0, named=True)
    assert a["trd"] == 7 and a["vol"] == 2060
    assert a["offex_trd"] == 6 and a["offex_vol"] == 1660
    assert a["mrbtrd"] == 2 and a["mrbvol"] == 150  # 10.0061, 10.0099
    assert a["mrstrd"] == 2 and a["mrsvol"] == 310  # 10.0039, 10.0002
    assert a["odd_mrbtrd"] == 1 and a["odd_mrbvol"] == 50
    assert a["odd_mrstrd"] == 1 and a["odd_mrsvol"] == 10
    assert a["halfpenny_vol"] == 200
    assert a["subpenny_vol"] == 660  # every TRF print not on a round penny
    b = out.filter(pl.col("sym_root") == "BBB").row(0, named=True)
    assert b["mrbvol"] == 100 and b["mrsvol"] == 0


def test_sql_uses_open_intervals_and_trf_only():
    sql = daily_aggregation_sql("20130612")
    assert "taqm_2013.ctm_20130612" in sql
    assert "z > 0 AND z < 4000" in sql
    assert "z > 6000" in sql
    assert "ex = 'D'" in sql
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
        sql_agg = pl.from_pandas(db.raw_sql(daily_aggregation_sql(date, symbols)))
    finally:
        db.close()
    raw = raw.with_columns(pl.col("price").cast(pl.Float64), pl.col("size").cast(pl.Int64))
    py_agg = aggregate_stock_day(raw)
    keys = ["sym_root", "sym_suffix"]
    left = py_agg.select(keys + AGG_COLUMNS).sort(keys)
    right = (
        sql_agg.select(keys + AGG_COLUMNS)
        .with_columns(pl.col(AGG_COLUMNS).cast(pl.Int64))
        .sort(keys)
    )
    assert left.height > 0
    assert left.equals(right)
