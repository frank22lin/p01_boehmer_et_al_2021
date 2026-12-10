"""Unit tests for oib_earnings.py (Task 4) on hand-built announcements.

They check the event-day convention (after-close and weekend announcements move
to the next trading day), the I/B/E/S-CRSP link filter, the choice of the latest
consensus forecast for the surprise, that a CAR needs every day in its window,
and that the quarterly Fama-MacBeth OLS and logit recover known slopes.
"""
from datetime import date

import numpy as np
import polars as pl
import pytest

from oib_earnings import (
    attach_surprise,
    event_day,
    link_ibes,
    quarterly_fm,
    window_stats,
)

DAYS = pl.DataFrame({"date": [date(2020, 1, d) for d in (2, 3, 6, 7)], "day": [0, 1, 2, 3]})


def test_event_day_after_close_and_weekend():
    ann = pl.DataFrame({
        "anndats": [date(2020, 1, 2), date(2020, 1, 2), date(2020, 1, 4), date(2020, 1, 3)],
        "anntims": ["08:00:00", "16:05:00", "17:00:00", "16:00:00"],
    })
    out = event_day(ann, DAYS).sort("anndats", "anntims")
    got = dict(zip(zip(out["anndats"], out["anntims"], strict=True), out["day0"], strict=True))
    assert got[(date(2020, 1, 2), "08:00:00")] == 0  # before the open: same day
    assert got[(date(2020, 1, 2), "16:05:00")] == 1  # after the close: next trading day
    assert got[(date(2020, 1, 3), "16:00:00")] == 2  # Friday at the close -> Monday
    assert got[(date(2020, 1, 4), "17:00:00")] == 2  # Saturday -> Monday, not Tuesday


def test_link_ibes_score_and_dates():
    act = pl.DataFrame({"ticker": ["A", "A", "B"], "pends": [date(2019, 12, 31)] * 3,
                        "anndats": [date(2020, 2, 1), date(2021, 2, 1), date(2020, 2, 1)]})
    link = pl.DataFrame({"ticker": ["A", "A", "B"], "permno": [1, 2, 3],
                         "sdate": [date(2010, 1, 1), date(2020, 6, 1), date(2010, 1, 1)],
                         "edate": [date(2020, 5, 31), date(2030, 1, 1), date(2030, 1, 1)],
                         "score": [1.0, 2.0, 6.0]})
    out = link_ibes(act, link).sort("anndats")
    assert out["permno"].to_list() == [1, 2]  # B's score-6 link is dropped


def test_surprise_uses_latest_fresh_consensus_for_same_period():
    ann = pl.DataFrame({"ticker": ["A", "A"], "pends": [date(2019, 12, 31), date(2020, 3, 31)],
                        "anndats": [date(2020, 2, 10), date(2020, 4, 20)], "actual": [1.0, 0.5]})
    cons = pl.DataFrame({
        "ticker": ["A"] * 4,
        "fpedats": [date(2019, 12, 31), date(2019, 12, 31), date(2019, 12, 31), date(2020, 3, 31)],
        "statpers": [date(2020, 1, 16), date(2020, 2, 10), date(2019, 12, 1), date(2019, 12, 19)],
        "medest": [0.9, 2.0, 0.1, 0.4], "numest": [3.0, 3.0, 3.0, 3.0],
    })
    out = attach_surprise(ann, cons).sort("anndats")
    # Q4: the 2020-02-10 summary is on the announcement day, so the 2020-01-16 one is used.
    assert out["fe"][0] == pytest.approx(0.1)
    assert out["surprise"][0] == 1
    # Q1: the only summary is 123 days old -> no surprise
    assert out["fe"][1] is None and out["surprise"][1] is None


def test_window_stats_car_needs_every_day():
    g = pl.DataFrame({
        "eid": [0] * 4 + [1] * 4, "tau": [-1, 0, 1, 2] * 2,
        "ar": [0.01, 0.02, 0.03, 0.04, 0.01, 0.02, None, 0.04],
        "mroibvol": [0.5, None, 1.0, 0.0] * 2, "mroibtrd": [0.0] * 8,
        "retail_share": [0.1] * 8, "in_panel": [True] * 8,
    })
    s = window_stats(g).sort("eid")
    assert s["car_0_1"].to_list()[0] == pytest.approx(0.05)
    assert s["car_0_1"].to_list()[1] is None  # missing day-1 return
    assert s["mroibvol_0_1"][0] == pytest.approx(1.0)  # mean over days with retail trades
    assert s["mroibvol_m1"][0] == pytest.approx(0.5)


def test_quarterly_fm_ols_and_logit():
    rng = np.random.default_rng(0)
    rows = []
    for q in range(12):
        x = rng.standard_normal(2000)
        y = 0.2 + 0.5 * x + 0.1 * rng.standard_normal(2000)
        p = 1 / (1 + np.exp(-(0.3 + 1.0 * x)))
        rows.append(pl.DataFrame({"quarter": [q] * 2000, "x": x, "y": y,
                                  "b": (rng.random(2000) < p).astype(float)}))
    d = pl.concat(rows)
    ols = quarterly_fm(d, "y", ["x"])
    assert ols["x_coef"] == pytest.approx(0.5, abs=0.01) and ols["quarters"] == 12
    lg = quarterly_fm(d, "b", ["x"], logit=True)
    assert lg["x_coef"] == pytest.approx(1.0, abs=0.1)
