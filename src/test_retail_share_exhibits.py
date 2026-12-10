"""Unit tests for retail_share_exhibits.py (Task 1 summary table).

They check that the summary table reports one N for every row, as BJZZ Table I
does, and that stock-days without an identified retail trade are left out.
"""
import datetime as dt

import polars as pl

from retail_share_exhibits import SUMMARY_VARS, summary_stats


def _panel() -> pl.DataFrame:
    # Three stock-days with an identified retail trade, one without (mroibvol null,
    # but vol and trd present), and one outside the paper sample.
    mroibvol = [-0.1, 0.0, 0.2, None, 0.3]
    rows = {col: [float(i + 1) for i in range(5)] for col in SUMMARY_VARS}
    rows["mroibvol"] = mroibvol
    rows["mroibtrd"] = [None if x is None else x for x in mroibvol]
    rows["paper_sample"] = [True, True, True, True, False]
    rows["date"] = [dt.date(2012, 1, d) for d in (3, 4, 5, 6, 9)]
    return pl.DataFrame(rows)


def test_summary_stats_reports_one_n_for_every_row():
    # BJZZ Table I reports a single N for the whole table, so every row must be
    # computed on the same sample. Using each row's own non-null rows instead would
    # put vol over all four paper-sample days and the imbalances over three.
    stats = summary_stats(_panel())
    assert set(stats["N"]) == {3}
    assert stats.attrs["n_obs"] == 3
    assert stats.attrs["n_days"] == 3


def test_summary_stats_excludes_days_without_a_retail_trade():
    panel = _panel()
    kept = panel.filter(pl.col("paper_sample") & pl.col("mroibvol").is_not_null())
    stats = summary_stats(panel)
    assert stats.loc[SUMMARY_VARS["vol"], "Mean"] == kept["vol"].mean()
