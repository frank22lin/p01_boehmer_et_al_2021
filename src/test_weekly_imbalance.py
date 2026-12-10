"""Unit tests for weekly_imbalance.py (extension: weekly aggregation).

They check the five-session weekly window across year ends and market holidays,
that pooling volume over the week can reverse the sign of the imbalance and
change portfolio membership, deterministic tie-breaking in the quartile sorts,
and that a missing trading session is rejected.
"""
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from weekly_imbalance import SIGNALS, daily_comparisons, summarize, weekly


def make_calendar(n=8):
    return pl.DataFrame({"date": [date(2015, 12, 28) + timedelta(days=i) for i in range(n)],
                         "session": range(n)})


def test_session_window_crosses_year_handles_gaps_and_zero_classification():
    cal = make_calendar()
    # Only days 2, 3 and 5 occur in the last five sessions ending on day 6 for this stock.
    flow = pl.DataFrame({"date": [cal["date"][i] for i in (0, 2, 3, 5, 6)], "permno": [7] * 5,
                         "mrbvol": [999, 9, 0, 2, 0], "mrsvol": [1, 1, 0, 18, 0]})
    out = weekly(flow, cal)
    row = out.filter(pl.col("date") == cal["date"][6]).row(0, named=True)
    assert row["n_signed"] == 2
    assert row["daily_mean"] == pytest.approx(0)
    assert row["daily_sum"] == pytest.approx(0)
    assert row["pooled"] == pytest.approx(-8 / 30)
    assert cal["date"][4] not in out["date"].to_list()  # cannot form on an absent stock-day


def test_market_holiday_gaps_and_all_zero_window():
    cal = pl.DataFrame({"date": [date(2016, 1, d) for d in (4, 5, 6, 7, 8, 11)], "session": range(6)})
    flow = cal.select("date").with_columns(permno=pl.lit(1), mrbvol=pl.Series([3, 0, 0, 0, 0, 0]),
                                          mrsvol=pl.lit(0))
    out = weekly(flow, cal)
    assert out["date"].to_list() == [date(2016, 1, 8)]
    assert out.select(SIGNALS).row(0) == (1, 1, 1)


def test_pooled_shares_can_reverse_direction_and_change_portfolio():
    cal = make_calendar(5)
    frame = []
    for i in range(10):
        for j, dt in enumerate(cal["date"]):
            b, s = (i+1, 11-i) if i != 9 else ((9, 1) if j < 4 else (0, 1000))
            frame.append((dt, i, b, s))
    flow = pl.DataFrame(frame, schema=["date", "permno", "mrbvol", "mrsvol"], orient="row")
    x = weekly(flow, cal)
    last = x.filter(pl.col("permno") == 9).row(0, named=True)
    assert last["pooled"] < 0 < last["daily_mean"]
    np.testing.assert_allclose(x["daily_sum"].to_numpy(), 5*x["daily_mean"].to_numpy())
    d = daily_comparisons(x, "all")
    row = d.filter(pl.col("alternative") == "pooled").row(0, named=True)
    assert row["long_kept"] == 1 and row["long_base"] == 2
    assert row["short_kept"] == 1 and row["short_base"] == 2
    assert row["flips"] == 1


def test_exact_pooled_quartile_and_deterministic_ties(tmp_path):
    a, b = date(2015, 12, 31), date(2016, 1, 4)
    x = pl.DataFrame({"date": [a]*10+[b]*20, "permno": [*range(10), *range(20)], "n_signed": [5]*30,
                      "daily_mean": [0.]*10+[.2]*16+[1.]*4}).with_columns(
                          daily_sum=pl.col("daily_mean")*5, pooled=pl.col("daily_mean"))
    dates = {2015: a, 2016: b}
    files = {}
    for y, dt in dates.items():
        files[y] = tmp_path / f"{y}.parquet"
        x.filter(pl.col("date") == dt).write_parquet(files[y])
    counts = pl.concat([daily_comparisons(x.reverse(), s) for s in ["all", "five_signed_days"]])
    i, ranks = summarize(files, counts, [("combined", list(dates))])
    observed = i.filter((pl.col("sample") == "all") & (pl.col("signal") == "daily_mean"))["iqr"].item()
    assert observed == pytest.approx(np.percentile(x["daily_mean"], 75) - np.percentile(x["daily_mean"], 25))
    assert ranks["long_kept_pct"].to_list() == [100]*4



def test_archive_calendar_rejects_a_missing_session():
    from pandas_market_calendars import get_calendar
    from weekly_imbalance import verify_archive_dates
    dates = get_calendar("NYSE").valid_days("2012-01-01", "2012-12-31").date.tolist()
    verify_archive_dates(dates, 2012, 2012)
    with pytest.raises(ValueError, match="missing"):
        verify_archive_dates(dates[:12] + dates[13:], 2012, 2012)


def test_panel_cli_preserves_four_sessions_of_prior_year(tmp_path):
    from weekly_imbalance import run
    dates = [date(2015, 12, d) for d in (28, 29, 30, 31)] + [date(2016, 1, d) for d in (4, 5)]
    for folder in ["retail_panel", "crsp_daily"]:
        (tmp_path / folder).mkdir()
    for year in (2015, 2016):
        part = [d for d in dates if d.year == year]
        cal = pl.DataFrame({"date": part})
        cal.write_parquet(tmp_path / "crsp_daily" / f"{year}.parquet")
        (cal.join(pl.DataFrame({"permno": list(range(10))}), how="cross")
         .with_columns(mrbvol=pl.col("permno") + 1, mrsvol=10 - pl.col("permno"))
         .write_parquet(tmp_path / "retail_panel" / f"{year}.parquet"))
    run(tmp_path, tmp_path / "output", 2016, 2016)
    summary = pl.read_csv(tmp_path / "output" / "weekly_panel_ranks.csv")
    assert summary.height == 4
    assert summary["sessions"].to_list() == [2] * 4
    assert summary["stock_windows"].to_list() == [20] * 4
