"""Unit tests for oib_descriptives.py (Task 2) on hand-built panels.

They check that imbalance is null on days with no retail trades, that the
off-exchange odd-lot total sums the TRF bins only, that size and price terciles
split each month evenly, and that the persistence regressions lag by trading
days without bridging gaps in a stock's trading.
"""
import math

import numpy as np
import polars as pl

from oib_descriptives import LAGS, MIN_PAIRS, _imbalance, _offex_odd, _tercile, persistence
from retail_classification import BIN_NAMES


def test_imbalance_null_without_trades():
    df = pl.DataFrame({"b": [3, 0, 0], "s": [1, 2, 0]})
    out = df.select(_imbalance("b", "s").alias("x"))["x"].to_list()
    assert out == [0.5, -1.0, None]


def test_offex_odd_sums_the_trf_bins_and_ignores_the_all_venue_total():
    # BJZZ's oddvol/oddtrd are off-exchange only, so the Z bins are summed and the
    # panel's all-venue odd_vol/odd_trd are left out. Those were 8x and 7x the paper's.
    bins = {f"{b}_odd_vol": [float(i + 1)] for i, b in enumerate(BIN_NAMES)}
    df = pl.DataFrame({**bins, "odd_vol": [10_000.0]})
    out = df.select(_offex_odd("vol").alias("x"))["x"].item()
    assert out == sum(range(1, len(BIN_NAMES) + 1))


def test_tercile_equal_counts_per_month_and_null_passthrough():
    df = pl.DataFrame({
        "month": ["a"] * 7 + ["b"] * 3,
        "x": [5.0, 1.0, 3.0, 2.0, 6.0, 4.0, None, 30.0, 10.0, 20.0],
    })
    out = df.with_columns(t=_tercile("x"))
    a = out.filter(pl.col("month") == "a").sort("x", nulls_last=True)["t"].to_list()
    assert a == [1, 1, 2, 2, 3, 3, None]
    b = out.filter(pl.col("month") == "b").sort("x")["t"].to_list()
    assert b == [1, 2, 3]


def _firm(permno, days, oib, ret, tercile):
    n = len(days)
    return pl.DataFrame({
        "period": ["P"] * n, "permno": [permno] * n, "day": days,
        "mroibvol": oib, "mroibtrd": oib, "ret": ret, "size_tercile": [tercile] * n,
    }, schema_overrides={"day": pl.Int64, "size_tercile": pl.Int8})


def test_persistence_lags_are_market_days_and_groups():
    rng = np.random.default_rng(0)
    n = 400
    # Firm 1: an AR(1)-free series whose return leads its imbalance by one day,
    # so corr(mroibtrd(t), ret(t-1)) = 1 and its autocorrelation is ~0.
    r1 = rng.standard_normal(n + 1)
    f1 = _firm(1, list(range(n)), list(r1[:-1]), list(r1[1:]), 1)
    # ret(t) = r1[t+1], so ret(t-1) = r1[t] = oib(t).
    # Firm 2: oib constant within blocks of 200 days -> lag-1 autocorrelation near 1.
    # It skips market day 100: the pair (101, 100) must not exist, so day 101's
    # lag-1 partner is missing rather than day 99.
    days2 = [d for d in range(n) if d != 100]
    oib2 = [1.0 if d < 200 else -1.0 for d in days2]
    f2 = _firm(2, days2, oib2, list(rng.standard_normal(len(days2))), 3)
    out = persistence(pl.concat([f1, f2]))

    a = out[out["panel"].str.startswith("A")].set_index("lag")
    b = out[out["panel"].str.startswith("B")].set_index("lag")
    assert list(a.index) == LAGS
    assert math.isclose(b.loc[1, "Small"], 1.0, abs_tol=1e-9)  # firm 1 only
    assert abs(a.loc[1, "Small"]) < 0.15
    assert a.loc[1, "Large"] > 0.98  # firm 2 only
    assert a.loc[1, "firms (All)"] == 2
    assert np.isnan(a.loc[1, "Mid"])  # no mid-size firm


def test_persistence_requires_min_pairs():
    n = MIN_PAIRS  # n days give n - 1 lag-1 pairs: below the minimum
    f = _firm(1, list(range(n)), [float(i % 3) for i in range(n)], [0.1 * i for i in range(n)], 2)
    out = persistence(f)
    assert out.empty or out["All"].isna().all()


def test_persistence_does_not_bridge_trading_gaps():
    # oib alternates sign each market day, so the lag-1 correlation is exactly -1
    # if lags count market days. Pairing across the gap (day 101 with day 99,
    # same sign) would pull it above -1.
    days = [d for d in range(200) if d != 100]
    oib = [(-1.0) ** d for d in days]
    out = persistence(_firm(1, days, oib, [0.0] * len(days), 1))
    rho = out[out["panel"].str.startswith("A")].set_index("lag").loc[1, "All"]
    assert math.isclose(rho, -1.0, abs_tol=1e-12)
