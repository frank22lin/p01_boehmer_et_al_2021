"""Unit tests for the two-way signing extension.

Hand-constructed prints cover the BJZZ interval boundaries, trades above, below
and exactly on the NBBO midpoint, and quotes that are missing, zero or crossed.
The monthly metric is checked on a small frame where the answer is countable by
hand, and the day sampler on months with a holiday Tuesday.

The last test (marked ``wrds``) runs the server-side SQL and the polars
reference over the same real trades and checks they agree. It is skipped unless
RUN_WRDS_TESTS=1.
"""

from __future__ import annotations

import datetime as dt
import os

import polars as pl
import pytest

from signing_divergence import (
    BUY,
    HOLIDAY_SLACK_DAYS,
    NO_QUOTE,
    SELL,
    UNSIGNED,
    _nearest_available,
    _nth_weekdays,
    implied_disagreement,
    midpoint_side,
    monthly_divergence,
    sign_trades,
    signing_sql,
)

# (price, nbb, nbo, expected midpoint side, why)
QUOTED_PRINTS = [
    (10.0061, 10.00, 10.01, BUY, "above the 10.005 midpoint"),
    (10.0039, 10.00, 10.01, SELL, "below the midpoint"),
    (10.005, 10.00, 10.01, UNSIGNED, "exactly on the midpoint"),
    (10.0050, 10.0000, 10.0100, UNSIGNED, "same, with trailing zeros"),
    (10.00, 10.00, 10.01, SELL, "at the bid"),
    (10.01, 10.00, 10.01, BUY, "at the offer"),
    (10.0061, None, 10.01, NO_QUOTE, "no bid"),
    (10.0061, 10.00, None, NO_QUOTE, "no offer"),
    (10.0061, 0.0, 10.01, NO_QUOTE, "zero bid"),
    (10.0061, 10.02, 10.01, NO_QUOTE, "crossed quote"),
    (10.0061, 10.01, 10.01, SELL, "locked quote, trade below it"),
    (0.5061, 0.50, 0.51, BUY, "price below $1"),
    (1234.5639, 1234.56, 1234.57, SELL, "high price"),
]


@pytest.mark.parametrize("price, nbb, nbo, expected, why", QUOTED_PRINTS)
def test_midpoint_side_scalar(price, nbb, nbo, expected, why):
    assert midpoint_side(price, nbb, nbo) == expected, why


@pytest.mark.parametrize("price, nbb, nbo, expected, why", QUOTED_PRINTS)
def test_sign_trades_matches_scalar(price, nbb, nbo, expected, why):
    out = sign_trades(pl.DataFrame({"price": [price], "ex": ["D"], "nbb": [nbb], "nbo": [nbo]}))
    assert out["midsd"][0] == expected, why


# (price, expected BJZZ side, why) -- the rule itself is tested in
# test_retail_classification; these pin the mapping onto the stored integers.
BJZZ_PRINTS = [
    (10.0001, SELL, "Z = 0.01"),
    (10.00399, SELL, "Z = 0.399, just inside"),
    (10.004, UNSIGNED, "Z = 0.4 exactly: open interval"),
    (10.005, UNSIGNED, "Z = 0.5: half-penny"),
    (10.006, UNSIGNED, "Z = 0.6 exactly: the float trap"),
    (10.00601, BUY, "Z = 0.601, just inside"),
    (10.0099, BUY, "Z = 0.99"),
    (10.01, UNSIGNED, "round penny"),
]


@pytest.mark.parametrize("price, expected, why", BJZZ_PRINTS)
def test_sign_trades_bjzz_side(price, expected, why):
    out = sign_trades(pl.DataFrame({"price": [price], "ex": ["D"], "nbb": [10.00], "nbo": [10.01]}))
    assert out["bjzz"][0] == expected, why


def test_exchange_trades_are_unsigned_by_bjzz():
    """The sub-penny rule only applies to TRF prints, whatever the price is."""
    out = sign_trades(pl.DataFrame({"price": [10.0061], "ex": ["N"], "nbb": [10.00], "nbo": [10.01]}))
    assert out["bjzz"][0] == UNSIGNED
    assert out["midsd"][0] == BUY  # the midpoint rule still has an opinion


def _cell(permno, date, bjzz, midsd, n, avgprice=False):
    return {"permno": permno, "date": date, "bjzz": bjzz, "midsd": midsd,
            "avgprice": avgprice, "n": n, "shares": n * 100}


JAN = dt.date(2015, 1, 13)


def test_monthly_divergence_counts_only_both_signed():
    """Trades either rule leaves unsigned stay out of the numerator and the denominator."""
    rows = [
        _cell(1, JAN, SELL, SELL, 70),      # agree
        _cell(1, JAN, SELL, BUY, 30),       # disagree
        _cell(1, JAN, UNSIGNED, BUY, 500),  # BJZZ unsigned: excluded
        _cell(1, JAN, BUY, UNSIGNED, 400),  # at the midpoint: excluded
        _cell(1, JAN, BUY, NO_QUOTE, 10),   # no quote: excluded
    ]
    m = monthly_divergence(pl.LazyFrame(rows))
    assert m.height == 1
    assert m["n_trades_signed"][0] == 100
    assert m["disagree_rate"][0] == pytest.approx(0.30)
    assert m["unsigned_bjzz_share"][0] == pytest.approx(500 / 1010)
    assert m["at_midpoint_share"][0] == pytest.approx(400 / 1010)
    assert m["no_quote_share"][0] == pytest.approx(10 / 1010)


def test_monthly_divergence_excludes_average_price_prints():
    rows = [
        _cell(1, JAN, SELL, SELL, 50),
        _cell(1, JAN, SELL, BUY, 50, avgprice=True),
    ]
    m = monthly_divergence(pl.LazyFrame(rows))
    assert m["disagree_rate"][0] == pytest.approx(0.50)
    assert m["disagree_rate_ex_bw"][0] == pytest.approx(0.0)


def test_monthly_divergence_equal_weighted_differs_from_aggregate():
    """A thin stock that disagrees often counts as much as a heavy one that never does."""
    rows = [
        _cell(1, JAN, SELL, SELL, 9_000),
        _cell(1, JAN, SELL, BUY, 1_000),  # heavy stock: 10% disagreement
        _cell(2, JAN, SELL, BUY, 10),     # thin stock: 100% disagreement
    ]
    m = monthly_divergence(pl.LazyFrame(rows))
    assert m["disagree_rate"][0] == pytest.approx(1_010 / 10_010)
    assert m["disagree_rate_ew"][0] == pytest.approx((0.10 + 1.0) / 2)
    assert m["n_stocks"][0] == 2
    assert m["n_days"][0] == 1


def test_monthly_divergence_restricts_to_the_series_window():
    rows = [_cell(1, dt.date(2010, 5, 11), SELL, BUY, 10), _cell(1, JAN, SELL, BUY, 10)]
    m = monthly_divergence(pl.LazyFrame(rows))
    assert m["month"].to_list() == [dt.date(2015, 1, 1)]


def test_monthly_divergence_is_empty_when_nothing_is_both_signed():
    rows = [_cell(1, JAN, UNSIGNED, BUY, 10)]
    m = monthly_divergence(pl.LazyFrame(rows))
    assert m.height == 1
    assert m["n_trades_signed"][0] == 0
    assert m["disagree_rate"][0] is None


def test_implied_disagreement_is_symmetric_in_the_two_accuracies():
    assert implied_disagreement(0.98, 0.95) == pytest.approx(implied_disagreement(0.95, 0.98))


def test_implied_disagreement_matches_the_papers():
    assert implied_disagreement(0.98, 0.95) == pytest.approx(0.068)
    assert implied_disagreement(0.72, 0.95) == pytest.approx(0.302)
    assert implied_disagreement(1.0, 1.0) == pytest.approx(0.0)
    # Two rules that are each wrong half the time agree no more often than chance.
    assert implied_disagreement(0.5, 0.5) == pytest.approx(0.5)


def test_nth_weekdays_finds_every_tuesday():
    tuesdays = _nth_weekdays(2015, 1, 1)
    assert tuesdays == [dt.date(2015, 1, d) for d in (6, 13, 20, 27)]


def test_nearest_available_slides_off_a_holiday_tuesday():
    """July 4, 2017 was a Tuesday; the sampler takes the nearest trading day."""
    available = {dt.date(2017, 7, d) for d in (3, 5, 6, 7, 10, 11)}
    assert _nearest_available(dt.date(2017, 7, 4), available) == dt.date(2017, 7, 3)


def test_nearest_available_prefers_the_target_itself():
    available = {dt.date(2017, 7, d) for d in (3, 4, 5)}
    assert _nearest_available(dt.date(2017, 7, 4), available) == dt.date(2017, 7, 4)


def test_nearest_available_gives_up_outside_the_slack():
    far = dt.date(2017, 7, 4) + dt.timedelta(days=HOLIDAY_SLACK_DAYS + 1)
    assert _nearest_available(dt.date(2017, 7, 4), {far}) is None


def test_signing_sql_targets_the_right_table_and_rule():
    sql = signing_sql("20150102")
    assert "taqm_2015.wct_20150102" in sql
    assert "DATE '2015-01-02'" in sql
    assert "ex = 'D'" in sql
    assert "z > 0 AND z < 4000" in sql  # BJZZ sell interval, open at both ends
    assert "z > 6000" in sql  # BJZZ buy interval
    assert "nbb > 0 AND nbo >= nbb" in sql  # crossed and empty quotes excluded


@pytest.mark.skipif(os.environ.get("RUN_WRDS_TESTS") != "1", reason="needs WRDS")
def test_sql_matches_python_on_real_trades():
    """The server-side CASE logic and the polars reference agree on real wct rows."""
    from retail_classification import trade_filter_sql  # noqa: F401 - documents the shared filter
    from wrds_utils import connect

    day, symbols = "20150102", ("AAPL", "F", "GE")
    quoted = ", ".join(f"'{s}'" for s in symbols)
    db = connect()
    try:
        raw = db.raw_sql(f"""
            SELECT price, ex, nbb, nbo, size
            FROM taqm_2015.wct_{day}
            WHERE price > 0 AND size > 0 AND ex = 'D'
              AND time_m >= '09:30:00' AND time_m <= '16:00:00'
              AND sym_root IN ({quoted})
        """)
        server = db.raw_sql(f"""
            WITH t AS (
                SELECT price,
                       MOD(ROUND(price * 1000000), 10000)::int AS z,
                       CASE WHEN nbb > 0 AND nbo >= nbb THEN (nbb + nbo) / 2 END AS mid
                FROM taqm_2015.wct_{day}
                WHERE price > 0 AND size > 0 AND ex = 'D'
                  AND time_m >= '09:30:00' AND time_m <= '16:00:00'
                  AND sym_root IN ({quoted})
            )
            SELECT CASE WHEN z > 0 AND z < 4000 THEN -1 WHEN z > 6000 THEN 1 ELSE 0 END AS bjzz,
                   CASE WHEN mid IS NULL THEN 9 WHEN price > mid THEN 1
                        WHEN price < mid THEN -1 ELSE 0 END AS midsd,
                   COUNT(*)::bigint AS n
            FROM t GROUP BY 1, 2
        """)
    finally:
        db.close()

    local = sign_trades(pl.from_pandas(raw))
    mine = local.group_by("bjzz", "midsd").agg(n=pl.len()).sort("bjzz", "midsd")
    theirs = (
        pl.from_pandas(server)
        .with_columns(pl.col("bjzz", "midsd").cast(pl.Int8), pl.col("n").cast(pl.UInt32))
        .sort("bjzz", "midsd")
    )
    assert mine.to_dicts() == theirs.to_dicts()
