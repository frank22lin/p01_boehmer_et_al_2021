"""Unit tests for oib_predictability.py (Task 3) on hand-built data.

They check the HAC (Newey-West) standard errors against closed
forms, that Fama-MacBeth recovers a known slope, the midquote return's split and
dividend adjustment, return windows across gaps and delistings, the lag of the
monthly controls, and the quintile sorts and value-weighted long-short returns.
"""
from datetime import date

import numpy as np
import polars as pl
import pytest

from oib_predictability import (
    asof_values,
    book_equity,
    daily_returns,
    fm_daily,
    hac_ols,
    long_short_daily,
    market_days,
    mean_tstat,
    monthly_controls,
    quintile,
    window_returns,
)


def _crsp(rows):
    """rows: (permno, date, ret, prc, bid, ask)"""
    df = pl.DataFrame(rows, schema=["permno", "date", "ret", "prc", "bid", "ask"], orient="row")
    df = df.sort("permno", "date").with_columns(prevdt=pl.col("date").shift(1).over("permno"))
    return df.lazy()


def test_hac_mean_matches_closed_form():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    b, se = hac_ols(x, np.ones((500, 1)), lags=0)
    assert b[0] == pytest.approx(x.mean())
    assert se[0] == pytest.approx(x.std() / np.sqrt(500))  # lags=0: no small-sample correction
    # Bartlett with 1 lag: (g0 + 2 * 0.5 * g1) / T
    d = x - x.mean()
    g0, g1 = d @ d / 500, d[1:] @ d[:-1] / 500
    _, se1 = hac_ols(x, np.ones((500, 1)), lags=1)
    assert se1[0] == pytest.approx(np.sqrt((g0 + g1) / 500))
    _, seu = hac_ols(x, np.ones((500, 1)), lags=1, kernel="uniform")
    assert seu[0] == pytest.approx(np.sqrt((g0 + 2 * g1) / 500))


def test_overlapping_sums_need_hac():
    # Overlapping 5-day sums of white noise: NW with 5 lags gives a larger se than iid.
    rng = np.random.default_rng(2)
    e = rng.standard_normal(5000)
    y = np.convolve(e, np.ones(5), "valid")
    _, se_iid = hac_ols(y, np.ones((len(y), 1)), lags=0)
    m, t = mean_tstat(y, lags=5)
    assert abs(m / t) > 1.5 * se_iid[0]


def test_fm_recovers_slope_and_skips_thin_days():
    rng = np.random.default_rng(3)
    rows = []
    for d in range(30):
        n = 200 if d < 29 else 10  # last day is too thin
        x = rng.standard_normal(n)
        rows.append(pl.DataFrame({"date": [d] * n, "x": x, "y": 0.5 + 2.0 * x + 0.01 * rng.standard_normal(n)}))
    c = fm_daily(pl.concat(rows), "y", ["x"], min_obs=50)
    assert len(c) == 29
    assert c["x"].mean() == pytest.approx(2.0, abs=1e-3)
    assert c["const"].mean() == pytest.approx(0.5, abs=1e-3)


def test_midquote_return_keeps_split_and_dividend_adjustment():
    d = [date(2020, 1, i) for i in (2, 3, 6)]
    # Day 2: 2-for-1 split, CRSP ret = 0 although price halves. Midquote ratio to price stays 1.01.
    crsp = _crsp([
        (1, d[0], None, 100.0, 100.5, 101.5),  # q/p = 1.01
        (1, d[1], 0.0, 50.0, 50.25, 50.75),  # q/p = 1.01 -> r_mid = 0
        (1, d[2], 0.02, 51.0, 50.9, 51.1),  # q/p = 1.0 -> r_mid = 1.02 * 1 / 1.01 - 1
    ])
    days = market_days(crsp)
    out = daily_returns(crsp, days)
    L = out["L_mid"].to_list()
    assert L[1] == pytest.approx(0.0)
    assert np.exp(L[2] - L[1]) - 1 == pytest.approx(1.02 / 1.01 - 1)
    assert out["n"].to_list() == [0, 1, 2]


def test_bad_quote_falls_back_to_crsp_return():
    d = [date(2020, 1, i) for i in (2, 3)]
    crsp = _crsp([(1, d[0], None, 10.0, 10.0, 10.0), (1, d[1], 0.05, 10.5, 1.0, 40.0)])  # q/p = 1.95
    out = daily_returns(crsp, market_days(crsp))
    assert np.exp(out["L_mid"][1]) - 1 == pytest.approx(0.05)


def test_window_returns_gaps_delisting_and_sample_end():
    # Market days 0..11 (stock 9 trades every day). Stock 1 trades days 0-3 then delists.
    rows = [(9, i, 0.0) for i in range(12)] + [(1, 0, None), (1, 1, 0.1), (1, 2, 0.1), (1, 3, -0.5)]
    daily = pl.DataFrame(rows, schema=["permno", "day", "ret"], orient="row").sort("permno", "day").with_columns(
        L_crsp=pl.col("ret").log1p().fill_null(0).cum_sum().over("permno"),
        n=pl.col("ret").is_not_null().cast(pl.Int32).cum_sum().over("permno"),
    ).with_columns(L_mid=pl.col("L_crsp"))
    left = pl.DataFrame({"permno": [1, 1], "day": [0, 2]}).sort("permno", "day")
    w = window_returns(left, daily, [(0, 5), (5, 10), (-5, 0)], last_day=11)
    # From day 0: days 1-3 return then delisted: 1.1 * 1.1 * 0.5 - 1
    assert w["crsp_0_5"][0] == pytest.approx(1.1 * 1.1 * 0.5 - 1)
    # No return in days 6-10 for stock 1 -> null (not 0)
    assert w["crsp_5_10"][0] is None
    # Trailing week from day 2: days 1-2 (before the first row counts as 0)
    assert w["crsp_-5_0"][1] == pytest.approx(1.21 - 1)
    # Window ending after the last market day -> null
    w2 = window_returns(pl.DataFrame({"permno": [9], "day": [8]}), daily, [(0, 5)], last_day=11)
    assert w2["mid_0_5"][0] is None


def test_asof_values_uses_last_row_on_or_before():
    right = pl.DataFrame({"permno": [1, 1, 2], "day": [0, 3, 1], "x": [1.0, 4.0, 7.0]})
    left = pl.DataFrame({"permno": [1, 1, 1, 2], "day": [0, 2, 5, 0]})
    out = asof_values(left, right, 0, ["x"])["x"].to_list()
    assert out == [1.0, 1.0, 4.0, 0.0]
    assert asof_values(left, right, -1, ["x"])["x"].to_list() == [0.0, 1.0, 4.0, 0.0]


def test_monthly_controls_lag_and_momentum_window():
    rows = []
    for m in range(1, 10):  # Jan-Sep, one 1% return per month (two days so std is defined)
        rows += [(1, date(2020, m, 1), 0.0, 1000.0, 100.0, 50.0), (1, date(2020, m, 2), 0.01, 3000.0, 100.0, 50.0)]
    crsp = pl.DataFrame(rows, schema=["permno", "date", "ret", "vol_crsp", "shrout", "cap"], orient="row").lazy()
    m = monthly_controls(crsp).sort("month")
    aug = m.filter(pl.col("month") == date(2020, 8, 1)).row(0, named=True)
    assert aug["ret_m1"] == pytest.approx(0.01)  # July
    assert aug["ret_m7_m2"] == pytest.approx(1.01**6 - 1)  # Jan-Jun
    assert aug["lmto"] == pytest.approx(4000 / 100_000)
    assert aug["lvol"] is None  # fewer than MIN_MONTH_DAYS daily returns
    jul = m.filter(pl.col("month") == date(2020, 7, 1)).row(0, named=True)
    assert jul["ret_m7_m2"] is None  # needs Dec 2019


def test_book_equity_availability_window():
    funda = pl.DataFrame({
        "gvkey": ["A", "A"], "datadate": [date(2018, 12, 31), date(2019, 12, 31)],
        "seq": [100.0, 200.0], "ceq": [None, None], "at": [None, None], "lt": [None, None],
        "pstk": [None, None], "pstkrv": [10.0, None], "pstkl": [None, None], "txditc": [5.0, None],
    })
    link = pl.DataFrame({"gvkey": ["A"], "permno": [7], "linkprim": ["P"],
                         "linkdt": [date(2000, 1, 1)], "linkenddt": [date(2099, 12, 31)]})
    be = book_equity(funda, link).sort("month")
    get = dict(zip(be["month"].to_list(), be["be"].to_list(), strict=True))
    assert date(2019, 6, 1) not in get  # FY2018 usable from July 2019
    assert get[date(2019, 7, 1)] == pytest.approx(95.0)
    assert get[date(2020, 6, 1)] == pytest.approx(95.0)
    assert get[date(2020, 7, 1)] == pytest.approx(200.0)  # FY2019 replaces it
    assert date(2021, 7, 1) not in get  # more than 18 months old


def test_quintile_equal_counts():
    df = pl.DataFrame({"d": [0] * 10, "x": list(range(10))}).with_columns(q=quintile("x", ["d"]))
    assert df["q"].to_list() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_long_short_value_weights_and_null_returns():
    n = 10
    form = pl.DataFrame({
        "date": [date(2020, 1, 2)] * n, "permno": list(range(n)), "month": [date(2020, 1, 1)] * n,
        "mroibvol_w": [float(i) for i in range(n)],
        "lag_me_sec": [1.0, 3.0] + [1.0] * 6 + [1.0, 1.0], "lag_me_cap": [float(i) for i in range(n)],
        "fret_mid_1": [0.10, 0.02] + [0.0] * 6 + [0.05, None],
        **{f"hold_{k}": [0.0] * n for k in range(2, 13)},
    })
    ls = long_short_daily(form, "mroibvol").filter(pl.col("size_t") == 0)
    # Q5 = {8, 9}: 9 has no return, so Q5 = 0.05; Q1 = {0, 1} VW: (0.10 + 3 * 0.02) / 4 = 0.04
    assert ls["ls1"][0] == pytest.approx(0.05 - 0.04)
