"""Unit tests for tick_size_pilot.py (extension: Tick Size Pilot).

They check the FINRA roster to PERMNO link, the pilot phase boundaries and the
balanced sample, the observed rollout dates, and that the predictability
sensitivity drops only the observations exposed to the pilot.
"""
from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest

from tick_size_pilot import GROUPS, active_signals, permno_cohort, sensitivity, volume_tables


def test_link_requires_one_dated_permno_and_preserves_class_suffix():
    dt = date(2016, 9, 6)
    names = ["A", "B A", "C", "D", "MISS", "AMB", "DUP", "ALIAS"]
    groups = ["C", "G1", "G2", "G3", "G3", "G1", "G2", "G3"]
    roster = pl.DataFrame({"symbol": names, "group": groups, "effective": [dt] * len(names)})
    tape = pl.DataFrame({"sym_root": ["A", "B", "C", "D", "AMB", "AMB", "DUP", "ALIAS"],
                         "sym_suffix": [None, "A", "", "", "", "", "", ""],
                         "permno": [1, 2, 3, 4, 5, 6, 7, 7]})
    cohort, audit = permno_cohort(roster, lambda day, cols: tape.select(cols))
    assert cohort.sort("permno")["group"].to_list() == GROUPS
    status = dict(audit.select("symbol", "status").iter_rows())
    assert (status["MISS"], status["AMB"], status["ALIAS"]) == ("unmatched", "ambiguous_symbol", "conflicting_group")


def test_phase_boundaries_pooled_denominator_and_balanced_names():
    rows = []
    for month in pd.date_range("2016-01-01", "2019-09-01", freq="MS"):
        for j, group in enumerate(GROUPS):
            during = date(2016, 11, 1) <= month.date() < date(2018, 10, 1)
            for k, vol in enumerate([100, 300]):
                retail = 10 if k == 0 else 90
                rows.append((month.date(), group, 2*j+k, 10, retail + (30 if during and group == "G2" else 0), vol))
    stocks = pl.DataFrame(rows, schema=["month", "group", "permno", "stock_days", "retail_vol", "offex_vol"], orient="row")
    monthly, periods, balanced = volume_tables(stocks)
    assert monthly.height == 45 * 4
    phase = dict(monthly.filter(pl.col("group") == "C").select("month", "period").iter_rows())
    assert phase[date(2016, 10, 1)] == "rollout" and phase[date(2018, 10, 1)] == "post"
    g2 = periods.filter((pl.col("group") == "G2") & (pl.col("period") == "during"))
    assert g2["classified_pct"].item() == pytest.approx(40)
    assert g2["change_minus_control_pp"].item() == pytest.approx(15)
    assert balanced.filter(pl.col("group") == "G2")["change_minus_control_pp"].item() == pytest.approx(20)


def test_observed_rollout_and_five_day_signal_overlap(tmp_path):
    dates = [date(2016, 10, 3), date(2016, 10, 4), date(2016, 10, 5)]
    days = pl.DataFrame({"date": dates, "day": [10, 11, 12]})
    master = pl.DataFrame({"date": [d for d in dates for _ in range(2)], "symkey": ["A", "B"] * 3,
                           "tick_pilot_indicator": ["2", "C", "2", "3", "C", "3"]})
    (tmp_path / "taq_master").mkdir()
    for year in (2016, 2017, 2018):
        frame = master if year == 2016 else master.clear()
        frame.write_parquet(tmp_path / "taq_master" / f"{year}.parquet")
    master.with_columns(permno=pl.Series([1, 2] * 3)).select("date", "symkey", "permno").write_parquet(
        tmp_path / "taq_cusip_link.parquet")
    exposed, counts = active_signals(tmp_path, days, 5)
    assert sorted(exposed.filter(pl.col("permno") == 2)["day"]) == list(range(11, 17))
    assert sorted(exposed.filter(pl.col("permno") == 1)["day"]) == list(range(10, 16))
    assert counts["linked_symbols"].to_list() == [1, 2, 1]


def test_predictability_excludes_only_exposed_observations():
    from oib_predictability import CONTROLS, OIBS
    rng = np.random.default_rng(17)
    days = pl.DataFrame({"date": pd.bdate_range("2017-02-01", periods=12).date.tolist(), "day": range(12)})
    reg = days.join(pl.DataFrame({"permno": range(100)}), how="cross")
    active = reg.filter((pl.col("day") >= 6) & (pl.col("permno") < 20)).select("permno", "day")
    reg = reg.with_columns([pl.Series(s, rng.normal(size=reg.height))
          for s in [*CONTROLS, "ret_w1_mid", "ret_w1_crsp", *[f"{v}_w" for v in OIBS]]])
    reg = reg.with_columns(fret_mid_1=pl.col("mroibvol_w") * (1 + (pl.col("permno") < 20).cast(pl.Float64)),
                           fret_crsp_1=pl.col("mroibtrd_w") + pl.col("ret_w1_crsp"))
    out = sensitivity(reg.drop("day"), days, active)
    assert (out["days"] == 12).all() and (out["stock_days_excluded"] == 120).all()
    assert out.query("oib == 'mroibvol' and ret == 'mid'").delta.iloc[0] < 0
