"""Tests for the data validation in ``validate_panel.py``.

The first group builds small panels by hand, plants one fault at a time, and
checks that the matching check counts it. These run everywhere, including CI.

The last test is the validation itself: it runs every stop check on the real
panel and holds each value to its tolerance in ``TOLERANCES``. It needs the
built panel, so it is skipped where the data are absent (CI).
"""

from datetime import date

import polars as pl
import pytest

from retail_classification import BIN_NAMES
from validate_panel import (
    ATTRITION_PATH,
    DATA_DIR,
    EXCESS,
    TOLERANCES,
    Tolerance,
    attrition_table,
    checks_table,
    coverage_by_day,
    coverage_values,
    early_close_days,
    excess_concentration,
    failed_stops,
    filter_shares,
    identity_violations,
    panel_values,
    volume_by_size,
    volume_by_year,
    volume_finding,
)

D1, D2, D3 = date(2015, 1, 5), date(2015, 1, 6), date(2016, 1, 4)


def _panel(rows: list[dict]) -> pl.DataFrame:
    """Stock-days that satisfy every identity unless a row overrides a column.

    Each has 1,000 shares in total, 400 off exchange (100 on the round penny,
    120 retail sells in bin s1, 180 retail buys in bin b1).
    """
    base = {"size_decile": 5, "vol": 1000, "vol_crsp": 1100.0, "odd_vol": 50, "offex_vol": 400, "offex_trd": 4,
            "subpenny_vol": 300, "mrbvol": 180, "mrsvol": 120, "mroibvol": 0.2, "mroibtrd": 0.0,
            "retail_share": 0.3}
    bins = {f"{b}_{m}": 0 for b in BIN_NAMES for m in ("vol", "trd")}
    bins.update({"z0_vol": 100, "z0_trd": 2, "s1_vol": 120, "s1_trd": 1, "b1_vol": 180, "b1_trd": 1})
    return pl.DataFrame([{**base, **bins, **r} for r in rows])


def _clean() -> pl.DataFrame:
    return _panel([{"permno": 1, "date": D1}, {"permno": 2, "date": D1}, {"permno": 1, "date": D2}])


def test_clean_panel_breaks_no_identity():
    assert identity_violations(_clean().lazy()) == {
        "bins_ne_offex": 0, "volume_order": 0, "imbalance_range": 0, "share_range": 0}


@pytest.mark.parametrize("fault, check", [
    ({"s1_vol": 121}, "bins_ne_offex"),  # one share that is in a bin but not in the off-exchange total
    ({"b1_trd": 2}, "bins_ne_offex"),  # the same for trade counts
    ({"subpenny_vol": 299}, "volume_order"),  # retail volume above sub-penny volume
    ({"vol": 399}, "volume_order"),  # off-exchange volume above all volume
    ({"odd_vol": 1001}, "volume_order"),  # odd lots above all volume
    ({"mroibvol": 1.5}, "imbalance_range"),
    ({"mroibvol": None}, "imbalance_range"),  # null although retail trades exist
    ({"retail_share": 1.2}, "share_range"),
])
def test_each_planted_fault_is_counted_once(fault, check):
    p = pl.concat([_clean(), _panel([{"permno": 3, "date": D2, **fault}])], how="vertical_relaxed")
    found = identity_violations(p.lazy())
    assert found[check] == 1
    assert sum(found.values()) == 1  # and no other check fires


def test_volume_reconciliation_by_year():
    p = _panel([
        {"permno": 1, "date": D1, "vol": 900, "vol_crsp": 1000.0},  # ratio 0.90
        {"permno": 2, "date": D1, "vol": 800, "vol_crsp": 1000.0},  # 0.80
        {"permno": 3, "date": D1, "vol": 1100, "vol_crsp": 1000.0},  # 1.10: TAQ above CRSP
        {"permno": 4, "date": D1, "vol": 500, "vol_crsp": 0.0},  # no CRSP volume: not compared
        {"permno": 5, "date": D1, "vol": 500, "vol_crsp": None},
        {"permno": 1, "date": D3, "vol": 1000, "vol_crsp": 1000.0 * (1 + EXCESS)},  # inside the slack
    ])
    t = volume_by_year(p.lazy())
    assert t["year"].to_list() == ["2015", "2016", "All"]
    y15 = t.row(0, named=True)
    assert y15["stock_days"] == 3
    assert y15["median"] == pytest.approx(0.90)
    assert y15["share_above"] == pytest.approx(1 / 3)
    assert t.row(1, named=True)["share_above"] == 0.0
    assert t.row(2, named=True)["stock_days"] == 4


def test_early_close_days_are_the_half_sessions():
    early = early_close_days(date(2019, 1, 1), date(2019, 12, 31))
    assert early == [date(2019, 7, 3), date(2019, 11, 29), date(2019, 12, 24)]


def _by_size() -> pl.DataFrame:
    """Decile 1: two of four stock-days above. Decile 5: none of four. One early-close stock-day, above."""
    half_day = date(2015, 11, 27)
    rows = [{"permno": i, "date": D1, "size_decile": 1, "vol": v, "vol_crsp": 1000.0}
            for i, v in enumerate([1100, 1200, 900, 950])]
    rows += [{"permno": 10 + i, "date": D1, "size_decile": 5, "vol": 900, "vol_crsp": 1000.0} for i in range(4)]
    rows += [{"permno": 20, "date": half_day, "size_decile": 5, "vol": 1500, "vol_crsp": 1000.0}]
    return volume_by_size(_panel(rows).lazy(), early=[half_day])


def test_volume_by_size_separates_early_close_days_from_the_deciles():
    t = _by_size()
    rows = {r["group"]: r for r in t.iter_rows(named=True)}
    assert list(rows) == ["Size decile 1 (smallest)", "Size decile 5", "Early-close days, all sizes", "All"]
    assert rows["Size decile 1 (smallest)"]["share_above"] == 0.5
    assert rows["Size decile 5"]["stock_days"] == 4 and rows["Size decile 5"]["n_above"] == 0  # half day left out
    assert rows["Early-close days, all sizes"]["n_above"] == 1
    assert rows["All"]["stock_days"] == 9 and rows["All"]["n_above"] == 3
    c = excess_concentration(t)
    assert c["smallest_or_early"] == 1.0 and c["elsewhere"] == 0.0


def test_volume_finding_names_the_cause_only_when_the_flag_is_outside_tolerance():
    values = {name: (tol.lo if tol.lo is not None else tol.hi) for name, tol in TOLERANCES.items()}
    inside = volume_finding(_by_size(), checks_table(values))
    assert "within the tolerance" in inside and "official-open" not in inside
    values["taq_above_crsp_share"] = 3 / 9
    outside = volume_finding(_by_size(), checks_table(values))
    assert "33.33" in outside and "above the 2" in outside and "official-open" in outside


def _crsp(rows: list[tuple[int, date]]) -> pl.LazyFrame:
    return pl.DataFrame({"permno": [r[0] for r in rows], "date": [r[1] for r in rows]}).lazy()


def test_coverage_counts_a_trading_day_missing_from_the_panel():
    crsp = _crsp([(1, D1), (2, D1), (1, D2), (2, D2), (1, D3), (2, D3)])
    panel = _panel([{"permno": 1, "date": D1}, {"permno": 2, "date": D1}, {"permno": 1, "date": D3}])
    cov = coverage_by_day(panel.lazy(), crsp, start=D1, end=D3)
    assert cov["coverage"].to_list() == [1.0, 0.0, 0.5]
    v = coverage_values(cov)
    assert v["missing_trading_days"] == 1  # D2
    assert v["min_daily_coverage"] == 0.0
    assert v["coverage_jump_days"] == 2  # 1.0 -> 0.0 -> 0.5


def test_coverage_ignores_crsp_days_outside_the_window():
    crsp = _crsp([(1, D1), (1, D2), (1, D3)])
    panel = _panel([{"permno": 1, "date": D1}, {"permno": 1, "date": D2}])
    cov = coverage_by_day(panel.lazy(), crsp, start=D1, end=D2)
    assert cov.height == 2 and coverage_values(cov)["missing_trading_days"] == 0


ATTRITION = pl.DataFrame({
    "step": ["CRSP common stocks, NYSE/Amex/Nasdaq", "TAQ symbol-days linked to a PERMNO",
             "TAQ PERMNO-days (CRSP sample, ambiguous symbol links dropped)", "Matched TAQ x CRSP",
             "Price >= $1 at previous month-end (final panel)"],
    "stock_days": [1000, 2500, 950, 940, 893],
    "permnos": [10, 30, 10, 10, 9],
})


def test_filter_shares_and_attrition_table():
    s = filter_shares(ATTRITION)
    assert s["matched_share_of_crsp"] == pytest.approx(0.94)
    assert s["price_filter_removed"] == pytest.approx(0.05)
    t = attrition_table(ATTRITION)
    assert t["share_of_crsp"].iloc[-1] == pytest.approx(0.893)
    assert t["share_of_crsp"].isna().tolist() == [False, True, False, False, False]  # symbol-days: another unit


def test_filter_shares_rejects_an_unexpected_attrition_file():
    with pytest.raises(ValueError, match="Matched"):
        filter_shares(ATTRITION.filter(~pl.col("step").str.starts_with("Matched")))


def test_tolerance_bounds_and_missing_values():
    t = Tolerance(0.75, 1.0, "stop", "", "")
    assert t.passes(0.75) and t.passes(1.0) and not t.passes(0.7499) and not t.passes(1.0001)
    assert not t.passes(None) and not t.passes(float("nan"))
    assert Tolerance(None, 0, "stop", "", "").passes(0) and not Tolerance(None, 0, "stop", "", "").passes(1)


def test_a_failed_flag_does_not_stop_but_a_failed_stop_does():
    values = {name: (tol.lo if tol.lo is not None else tol.hi) for name, tol in TOLERANCES.items()}
    assert failed_stops(checks_table(values)) == []
    values["coverage_jump_days"] = 3  # a flag
    table = checks_table(values)
    assert failed_stops(table) == []
    assert table.set_index("check").loc["coverage_jump_days", "result"] == "flag"
    values["missing_trading_days"] = 1  # a stop
    assert failed_stops(checks_table(values)) == ["missing_trading_days"]
    del values["log_volume_corr"]  # a check that was not computed fails
    assert "log_volume_corr" in failed_stops(checks_table(values))


# --- the validation itself: the real panel against the tolerances ------------
PANEL_BUILT = (DATA_DIR / "retail_panel" / "_complete").exists()
STOP_CHECKS = [name for name, tol in TOLERANCES.items() if tol.action == "stop"]


@pytest.fixture(scope="module")
def real_values():
    from build_retail_panel import scan_retail_panel
    from pull_crsp_daily import load_crsp_daily
    from validate_panel import PANEL_COLUMNS

    values = panel_values(scan_retail_panel().select(PANEL_COLUMNS), load_crsp_daily())
    if ATTRITION_PATH.exists():
        values.update(filter_shares(pl.read_csv(ATTRITION_PATH)))
    return values


@pytest.mark.skipif(not PANEL_BUILT, reason="needs the built retail panel (run `doit retail_panel`)")
@pytest.mark.parametrize("check", STOP_CHECKS)
def test_real_panel_is_within_tolerance(check, real_values):
    if check not in real_values:
        pytest.skip(f"{ATTRITION_PATH.name} not found")
    tol = TOLERANCES[check]
    assert tol.passes(real_values[check]), f"{tol.what}: {real_values[check]:.4g}, tolerance {tol.text()}"
