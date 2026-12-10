"""Tests for the regime split in ``oib_regimes.py`` (Task 5), on hand-built daily series."""

import itertools
from datetime import date

import numpy as np
import pandas as pd
import pytest

from oib_predictability import mean_tstat
from oib_regimes import (
    BOOM_END,
    ZERO_COMMISSIONS,
    Regime,
    assign_regime,
    fm_table_tex,
    regime_stats,
    regimes,
    rolling_coef,
    select_series,
    statement,
)

START, PAPER_END, END = date(2010, 1, 1), date(2015, 12, 31), date(2025, 12, 31)


def test_regimes_tile_the_sample_without_gaps_or_overlaps():
    regs = regimes(START, PAPER_END, END)
    assert len(regs) == 4
    assert regs[0].start == START and regs[-1].end == END
    for a, b in itertools.pairwise(regs):
        assert (b.start - a.end).days == 1
    assert regs[2].start == ZERO_COMMISSIONS and regs[2].end == BOOM_END


def test_regimes_are_clipped_to_a_shorter_window():
    regs = regimes(START, PAPER_END, date(2020, 6, 30))
    assert len(regs) == 3 and regs[-1].end == date(2020, 6, 30)  # the boom regime is cut short, the last dropped
    assert [r.label for r in regimes(START, PAPER_END, PAPER_END)] == ["Paper sample (2010-2015)"]


def test_dates_on_each_side_of_a_cut_fall_in_different_regimes():
    regs = regimes(START, PAPER_END, END)
    d = pd.Series(pd.to_datetime(["2015-12-31", "2016-01-04", "2019-09-30", "2019-10-01", "2021-12-31",
                                  "2022-01-03", "2009-12-31"]))
    got = assign_regime(d, regs).tolist()
    assert got[:6] == [regs[0].label, regs[1].label, regs[1].label, regs[2].label, regs[2].label, regs[3].label]
    assert pd.isna(got[6])  # before the sample


def _series(means: dict[Regime, float], n: int = 300, seed: int = 0) -> pd.DataFrame:
    """``n`` business days from each regime's start, with noise around the regime's mean."""
    rng = np.random.default_rng(seed)
    parts = []
    for r, m in means.items():
        days = pd.bdate_range(r.start, periods=n)
        parts.append(pd.DataFrame({"date": days, "coef": m + 0.001 * rng.standard_normal(n)}))
    return pd.concat(parts, ignore_index=True)


def test_regime_stats_match_the_subsample_and_the_difference_is_the_gap_in_means():
    regs = regimes(START, PAPER_END, END)
    s = _series({regs[0]: 0.004, regs[1]: 0.004, regs[2]: 0.001, regs[3]: 0.0})
    out = regime_stats(s, regs).set_index("regime")
    for r in regs:
        sub = s[(s["date"] >= pd.Timestamp(r.start)) & (s["date"] <= pd.Timestamp(r.end))]["coef"]
        mean, t = mean_tstat(sub)
        assert out.loc[r.label, "coef"] == pytest.approx(mean)
        assert out.loc[r.label, "t"] == pytest.approx(t)
        assert out.loc[r.label, "days"] == len(sub)
    base = out.loc[regs[0].label, "coef"]
    assert np.isnan(out.loc[regs[0].label, "diff"])
    assert out.loc[regs[2].label, "diff"] == pytest.approx(out.loc[regs[2].label, "coef"] - base)
    assert out.loc[regs[2].label, "ratio"] == pytest.approx(out.loc[regs[2].label, "coef"] / base)
    # same mean as the paper sample: not different; a quarter of it, or zero: different
    assert abs(out.loc[regs[1].label, "diff_t"]) < 1.96
    assert out.loc[regs[2].label, "diff_t"] < -10 and out.loc[regs[3].label, "diff_t"] < -10
    # a regime can be significant on its own and still significantly smaller than the paper sample
    assert out.loc[regs[2].label, "t"] > 1.96
    assert abs(out.loc[regs[3].label, "t"]) < 1.96


def test_regime_stats_skips_a_regime_with_no_days():
    regs = regimes(START, PAPER_END, END)
    out = regime_stats(_series({regs[0]: 0.004, regs[3]: 0.002}), regs)
    assert out["regime"].tolist() == [regs[0].label, regs[3].label]


def test_select_series_picks_one_specification():
    fm = pd.DataFrame({
        "date": pd.to_datetime(["2015-01-06", "2015-01-05", "2015-01-05", "2015-01-05", "2015-01-05"]),
        "coef": [2.0, 1.0, 9.0, 9.0, 9.0], "oib": ["mroibvol", "mroibvol", "mroibtrd", "mroibvol", "mroibvol"],
        "ret": ["mid", "mid", "mid", "crsp", "mid"], "k": [1, 1, 1, 1, 2], "group": ["all"] * 5, "tercile": [0] * 5,
    })
    assert select_series(fm, "mroibvol")["coef"].tolist() == [1.0, 2.0]  # sorted by date, the others left out


def test_rolling_mean_needs_half_a_window():
    s = pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=6), "coef": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    roll = rolling_coef(s, window=4)["roll"].tolist()
    assert np.isnan(roll[0]) and roll[1] == 1.5 and roll[3] == 2.5 and roll[5] == 4.5


def test_fm_table_has_one_row_per_measure_and_regime_and_blank_difference_for_the_paper_sample():
    regs = regimes(START, PAPER_END, END)
    rows = [{"regime": r.label, "oib": o, "group": g, "coef": 0.004, "t": 9.0,
             "diff_t": np.nan if i == 0 else -2.0}
            for o in ("mroibvol", "mroibtrd") for g in ("All stocks", "Small", "Large") for i, r in enumerate(regs)]
    t = fm_table_tex(pd.DataFrame(rows))
    assert t.shape == (8, 9)
    assert list(t.columns.get_level_values(0).unique()) == ["All stocks", "Small", "Large"]
    assert t.loc[("mroibvol", regs[0].label), ("All stocks", "Coef. (%)")] == pytest.approx(0.4)
    assert np.isnan(t.loc[("mroibvol", regs[0].label), ("Small", "t (diff.)")])
    assert t.loc[("mroibtrd", regs[3].label), ("Large", "t (diff.)")] == -2.0


def test_statement_reports_survival_only_when_significant():
    lab = ["Paper sample (2010-2015)", "After the boom (2022-2025)"]
    fm_t = pd.DataFrame({
        "regime": lab * 3, "oib": ["mroibvol"] * 6,
        "group": ["All stocks"] * 2 + ["Small"] * 2 + ["Large"] * 2,
        "coef": [0.004, 0.001, 0.006, 0.003, 0.002, 0.0], "t": [18.0, 1.2, 16.0, 5.0, 4.0, 0.1],
        "diff": [np.nan, -0.003] * 3, "diff_t": [np.nan, -6.0] * 3, "ratio": [1.0, 0.25, 1.0, 0.5, 1.0, 0.0],
    })
    ls_t = pd.DataFrame({"regime": lab, "oib": ["mroibvol"] * 2, "k": [1, 1],
                         "all_alpha_pct": [0.13, 0.0], "all_alpha_t": [4.0, 0.0],
                         "small_alpha_pct": [0.44, 0.2], "small_alpha_t": [9.0, 5.0]})
    text = statement(fm_t, ls_t)
    assert "no longer distinguishable from zero" in text and "significantly smaller" in text
    assert "25\\% of its paper-sample size" in text
    fm_t.loc[fm_t["regime"] == lab[1], "t"] = 9.0
    fm_t.loc[fm_t["regime"] == lab[1], "diff_t"] = -0.5
    text = statement(fm_t, ls_t)
    assert "still positive and significant" in text and "not significantly different" in text
