"""Tests for the official-open diagnostic, on hand-built symbol-days (no WRDS)."""

from datetime import date

import polars as pl
import pytest

from check_official_open import official_open_sql, stock_days, summarize

D = date(2024, 3, 12)


def _frames():
    # Stock 1 trades under two symbols; stock 2 under one, written with padding and a missing suffix;
    # stock 3's symbol is not in the official-open query result; symbol ZZ has no PERMNO.
    taq = pl.DataFrame({"date": [D] * 5, "sym_root": ["AA", "AA", "BB ", "CC", "ZZ"],
                        "sym_suffix": [None, "A", None, None, None], "permno": [1, 1, 2, 3, None]})
    opens = pl.DataFrame({"date": [D] * 4, "sym_root": ["AA", "AA", "BB", "ZZ"], "sym_suffix": ["", "A", "", ""],
                          "open_shares": [100, 50, 0, 999]})
    panel = pl.DataFrame({"permno": [1, 2, 3], "date": [D] * 3, "size_decile": [1, 5, 5],
                          "vol": [1100, 900, 500], "vol_crsp": [1000.0, 1000.0, 400.0], "retail_vol": [95, 90, 50]})
    return panel, taq, opens


def test_official_open_shares_are_summed_over_a_stocks_symbols():
    x = stock_days(*_frames())
    assert x["permno"].to_list() == [1, 2]  # stock 3 has a symbol the query did not return
    row = x.filter(pl.col("permno") == 1).row(0, named=True)
    assert row["open_shares"] == 150 and row["vol_ex_open"] == 950


def test_summary_compares_with_and_without_the_official_open_records():
    t = summarize(stock_days(*_frames())).set_index("group")
    small = t.loc["Size decile 1 (smallest)"]
    assert small["above_as_pulled"] == 1.0 and small["above_without_open"] == 0.0  # 1.10 -> 0.95 of CRSP
    assert small["open_share_of_volume"] == pytest.approx(150 / 1100)
    assert small["retail_share_without_open"] == pytest.approx(95 / 950)
    assert t.loc["All", "stock_days"] == 2 and t.loc["All", "above_as_pulled"] == 0.5


def test_query_uses_the_pulls_trade_filter_and_names_the_day():
    sql = official_open_sql(D)
    assert "taqm_2024.ctm_20240312" in sql and "tr_corr = '00'" in sql and "09:30:00" in sql
    assert "%" not in sql  # no LIKE wildcard for the database driver to misread
