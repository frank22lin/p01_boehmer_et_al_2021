"""Tests that hold the replication to the numbers printed in the paper.

Each test reads a table the pipeline wrote to ``_output`` for the paper's
sample (2010-2015) and compares it with the value Boehmer, Jones, Zhang and
Zhang (2021) print, which the exhibit scripts carry beside ours in the
``BJZZ ...`` columns. They need the built exhibits, so they are skipped where
the outputs are absent (CI); ``doit`` runs them last, after every exhibit.

The tolerances are the constants below: one per kind of statistic, not one per
number. They were written down after the replication was built, as round
numbers with the reason beside each, and they are fixed here so that a later
change to the pipeline cannot move a result away from the paper unnoticed.

One comparison is known to miss and is marked as an expected failure instead
of being given a wider tolerance of its own: with CRSP returns the effect of a
one-interquartile-range move in order imbalance is about a third smaller than
the paper's (Table III), against 8 to 14% smaller with bid-ask returns.
"""

from pathlib import Path

import pandas as pd
import pytest

from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
PAPER_PERIOD = "2010-2015"

TABLES = {
    "summary": OUTPUT_DIR / "oib_summary_stats.csv",  # Table I
    "next_week": OUTPUT_DIR / "oib_fm_next_week.csv",  # Table III
    "subgroups": OUTPUT_DIR / "oib_fm_subgroups.csv",  # Table IV
    "horizons": OUTPUT_DIR / "oib_fm_horizons.csv",  # Table V
    "long_short": OUTPUT_DIR / "oib_long_short.csv",  # Table VI
}
OUTPUTS_BUILT = all(path.exists() for path in TABLES.values())

pytestmark = pytest.mark.skipif(not OUTPUTS_BUILT, reason="needs the built exhibits (run `doit`)")

# --- Tolerances ---------------------------------------------------------------
# Table I, means and standard deviations of share volumes and trade counts.
# The same TAQ records and the same rule should give the same levels; 5% leaves
# room for the wider cross-section (README, "Why our numbers diverge").
MOMENT_REL = 0.05
# Table I, medians and quartiles of volumes and trade counts. They sit in the
# small stocks, where the wider cross-section matters most. The paper prints
# whole numbers, so a count such as 6 against 7 is also allowed one unit.
QUARTILE_REL = 0.10
# Table I, order imbalance (a ratio between -1 and 1), in absolute terms.
IMBALANCE_MOMENT_ABS = 0.01
IMBALANCE_QUARTILE_ABS = 0.02
# Table I, number of stock-days. Ours is larger by design (the CUSIP link keeps
# stocks the WRDS link misses), so this guards against the sample drifting.
N_REL = 0.15
# Table III, the weekly return difference for a one-interquartile-range move in
# order imbalance. The raw coefficients are not comparable (the paper does not
# state how the weekly measure is scaled), this product is.
IQR_RETURN_REL = 0.25
# Table V, the k-week coefficient as a fraction of the one-week coefficient,
# which does not depend on the scaling either, in absolute terms.
DECAY_ABS = 0.15
# Table VI, long-short returns and alphas: within this many of our own standard
# errors of the paper's number.
LONG_SHORT_SE = 3.0
# Two-sided critical values of the t-statistic.
T_FIVE_PERCENT = 1.96
T_ONE_PERCENT = 2.58

MOMENTS = {"Mean": "BJZZ mean", "Std": "BJZZ std"}
QUARTILES = {"Median": "BJZZ median", "Q1": "BJZZ Q1", "Q3": "BJZZ Q3"}
LONG_SHORT_STATS = ("all_mean", "all_alpha", "small_alpha", "medium_alpha", "big_alpha")
CRSP_GAP = pytest.mark.xfail(
    reason="known gap: with CRSP returns the effect is about a third below the paper's", strict=False
)


def _paper_sample(name: str) -> pd.DataFrame:
    """Read one output table and keep the rows for the paper's sample."""
    df = pd.read_csv(TABLES[name])
    period = "Period" if "Period" in df.columns else "period"
    return df[df[period] == PAPER_PERIOD].reset_index(drop=True)


@pytest.fixture(scope="module")
def summary() -> pd.DataFrame:
    return _paper_sample("summary")


@pytest.fixture(scope="module")
def next_week() -> pd.DataFrame:
    return _paper_sample("next_week")


@pytest.fixture(scope="module")
def subgroups() -> pd.DataFrame:
    return _paper_sample("subgroups")


@pytest.fixture(scope="module")
def horizons() -> pd.DataFrame:
    return _paper_sample("horizons")


@pytest.fixture(scope="module")
def long_short() -> pd.DataFrame:
    return _paper_sample("long_short")


def _summary_misses(summary: pd.DataFrame, columns: dict, rel: float, imbalance_abs: float, unit: float) -> list:
    """List the Table I cells further from the paper than the tolerance allows."""
    misses = []
    for _, row in summary.iterrows():
        for ours_col, paper_col in columns.items():
            ours, paper = row[ours_col], row[paper_col]
            if "oib" in row["Variable"]:
                ok = abs(ours - paper) <= imbalance_abs
            else:
                ok = abs(ours - paper) <= max(rel * abs(paper), unit)
            if not ok:
                misses.append(f"{row['Variable']} {ours_col}: {ours:.4g} against the paper's {paper:.4g}")
    return misses


def test_table1_has_every_variable_the_paper_reports(summary):
    assert len(summary) == 16
    assert summary[list(MOMENTS.values()) + list(QUARTILES.values()) + ["BJZZ N"]].notna().all().all()


def test_table1_means_and_standard_deviations(summary):
    assert _summary_misses(summary, MOMENTS, MOMENT_REL, IMBALANCE_MOMENT_ABS, unit=0.0) == []


def test_table1_medians_and_quartiles(summary):
    assert _summary_misses(summary, QUARTILES, QUARTILE_REL, IMBALANCE_QUARTILE_ABS, unit=1.0) == []


def test_table1_number_of_stock_days(summary):
    gap = summary["N"] / summary["BJZZ N"] - 1
    assert gap.abs().max() <= N_REL, gap.round(3).tolist()


@pytest.mark.parametrize("oib", ["mroibvol", "mroibtrd"])
@pytest.mark.parametrize("ret", ["mid", pytest.param("crsp", marks=CRSP_GAP)])
def test_table3_interquartile_return_difference(next_week, oib, ret):
    row = next_week[(next_week["oib"] == oib) & (next_week["ret"] == ret)].iloc[0]
    gap = row["iqr_ret_diff_pct"] / row["BJZZ iqr_ret_diff_pct"] - 1
    assert abs(gap) <= IQR_RETURN_REL, f"{row['iqr_ret_diff_pct']:.4f}% against {row['BJZZ iqr_ret_diff_pct']:.4f}%"


def test_table3_order_imbalance_predicts_next_week_returns(next_week):
    # The paper's finding, in all four specifications: a positive coefficient,
    # significant at the 1% level (its smallest t-statistic is 12.3).
    assert len(next_week) == 4
    assert (next_week["oib_coef"] > 0).all()
    assert (next_week["oib_t"] > T_ONE_PERCENT).all()
    assert (next_week["BJZZ t"] > T_ONE_PERCENT).all()


def test_table4_predictability_holds_in_every_tercile(subgroups):
    # 3 groupings x 3 terciles x 2 imbalance measures, all positive and
    # significant at the 5% level, as in the paper (its smallest t is 2.19).
    assert len(subgroups) == 18
    assert (subgroups["coef"] > 0).all()
    assert (subgroups["t"] > T_FIVE_PERCENT).all()
    assert (subgroups["BJZZ t"] > T_FIVE_PERCENT).all()


@pytest.mark.parametrize("group", ["size", "price"])
@pytest.mark.parametrize("oib", ["mroibvol", "mroibtrd"])
def test_table4_predictability_falls_with_size_and_price(subgroups, group, oib):
    cell = subgroups[(subgroups["group"] == group) & (subgroups["oib"] == oib)].set_index("tercile")
    for column in ("coef", "BJZZ coef"):
        assert cell.loc["Low", column] > cell.loc["Medium", column] > cell.loc["High", column], column


def test_table5_predictability_decays_at_the_papers_rate(horizons):
    misses = []
    for (oib, ret), spec in horizons.dropna(subset=["BJZZ coef"]).groupby(["oib", "ret"]):
        spec = spec.set_index("k")
        ours = spec["coef"] / spec.loc[1, "coef"]
        paper = spec["BJZZ coef"] / spec.loc[1, "BJZZ coef"]
        for k in spec.index.drop(1):
            if abs(ours[k] - paper[k]) > DECAY_ABS:
                misses.append(f"{oib}, {ret} returns, {k} weeks: {ours[k]:.3f} against the paper's {paper[k]:.3f}")
    assert misses == []


def test_table6_long_short_returns_are_within_their_standard_errors(long_short):
    reported = long_short.dropna(subset=["BJZZ all_mean_pct"])
    assert len(reported) == 14  # two imbalance measures at the paper's seven horizons
    misses = []
    for _, row in reported.iterrows():
        for stat in LONG_SHORT_STATS:
            ours, paper = row[f"{stat}_pct"], row[f"BJZZ {stat}_pct"]
            standard_error = abs(ours / row[f"{stat}_t"])
            if abs(ours - paper) > LONG_SHORT_SE * standard_error:
                misses.append(f"{row['oib']}, {row['k']} weeks, {stat}: {ours:.3f}% against the paper's {paper:.3f}%")
    assert misses == []


def test_table6_one_week_long_short_return_is_positive_and_largest_in_small_stocks(long_short):
    for column in ("{}_pct", "BJZZ {}_pct"):
        week = long_short[long_short["k"] == 1].set_index("oib")
        assert (week[column.format("all_mean")] > 0).all()
        assert (week[column.format("small_alpha")] > week[column.format("medium_alpha")]).all()
        assert (week[column.format("medium_alpha")] > week[column.format("big_alpha")]).all()
