"""Tests for the panel-building steps that are easy to get subtly wrong."""

from datetime import date

import polars as pl
import pytest

from build_retail_panel import (
    add_firm_cap,
    apply_cusip_link,
    assert_unique,
    monthly_screens,
    taq_by_permno,
)
from build_taq_cusip_link import build_cusip_link
from retail_classification import AGG_COLUMNS

D = date(2011, 6, 1)


def _taq(rows):
    """rows: (permno, sym_root, sym_suffix, value of every aggregate column)"""
    return pl.DataFrame({
        "permno": [r[0] for r in rows],
        "date": [D] * len(rows),
        "sym_root": [r[1] for r in rows],
        "sym_suffix": [r[2] for r in rows],
        **{c: [r[3] for r in rows] for c in AGG_COLUMNS},
    }).lazy()


def _crsp(rows):
    """rows: (permno, date, prc, cap, primaryexch[, permco]); permco defaults to permno."""
    rows = [r if len(r) == 6 else (*r, r[0]) for r in rows]
    return pl.DataFrame(rows, schema=["permno", "date", "prc", "cap", "primaryexch", "permco"], orient="row").lazy()


def test_screens_use_previous_month_end():
    crsp = _crsp([
        (1, date(2013, 1, 15), 5.0, 100.0, "N"),
        (1, date(2013, 1, 31), -0.8, 90.0, "N"),  # negative = bid/ask average in CRSP
        (1, date(2013, 2, 28), 2.0, 95.0, "N"),
    ])
    s = monthly_screens(crsp).collect().sort("month")
    feb = s.filter(pl.col("month") == date(2013, 2, 1)).row(0, named=True)
    mar = s.filter(pl.col("month") == date(2013, 3, 1)).row(0, named=True)
    # February is screened on the January 31 price, not the mid-January one
    assert feb["lag_me_prc"] == 0.8
    assert mar["lag_me_prc"] == 2.0
    # no row for January itself: there is no December observation
    assert s.filter(pl.col("month") == date(2013, 1, 1)).height == 0


def test_size_deciles_use_nyse_breakpoints():
    # 10 NYSE stocks with caps 10..100 and one large Nasdaq stock
    rows = [(i, date(2013, 1, 31), 10.0, float(10 * i), "N") for i in range(1, 11)]
    rows.append((99, date(2013, 1, 31), 10.0, 1e6, "Q"))
    rows.append((98, date(2013, 1, 31), 10.0, 1.0, "Q"))
    s = monthly_screens(_crsp(rows)).collect()
    d = dict(zip(s["permno"], s["size_decile"]))
    assert d[1] == 1 and d[10] == 10
    assert sorted(d[i] for i in range(1, 11)) == list(range(1, 11))
    # Nasdaq stocks are placed using NYSE breakpoints, not their own
    assert d[99] == 10 and d[98] == 1


def test_taq_by_permno_sums_and_drops_unlinked():
    base = {c: [1, 2, 4] for c in AGG_COLUMNS}
    taq = pl.DataFrame({
        "permno": [7, 7, None],
        "date": [date(2013, 6, 12)] * 3,
        "sym_root": ["X", "X", "ETF"],
        "sym_suffix": ["A", "B", ""],
        **base,
    }).lazy()
    out = taq_by_permno(taq).collect()
    assert out.height == 1
    assert out["vol"][0] == 3


def test_add_firm_cap_keeps_every_class():
    # Two share classes in one permco (TDS-like) plus a single-class firm
    crsp = pl.DataFrame({
        "permno": [63773, 90655, 1, 2],
        "permco": [5230, 5230, 9, 8],
        "date": [D] * 4,
        "cap": [2_200.0, 1_300.0, 50.0, None],
    }).lazy()
    out = add_firm_cap(crsp).collect().sort("permno")
    assert out["permno"].to_list() == [1, 2, 63773, 90655]  # nothing dropped
    d = {r["permno"]: r for r in out.iter_rows(named=True)}
    assert d[63773]["cap"] == d[90655]["cap"] == 3_500.0  # firm-level ME, for size deciles
    assert (d[63773]["cap_sec"], d[90655]["cap_sec"]) == (2_200.0, 1_300.0)
    assert d[1]["cap"] == 50.0
    assert d[2]["cap"] is None  # no market cap -> no firm cap, not 0


def test_symbol_linked_to_two_share_classes_is_dropped():
    # The WRDS link maps the TDS symbol to both share classes (2010-2011):
    # drop the symbol-day rather than count its trades for both classes.
    taq = _taq([(63773, "TDS", "", 10), (90655, "TDS", "", 10), (63773, "TDS", "A", 4)])
    keep = pl.DataFrame({"permno": [63773, 90655], "date": [D, D]}).lazy()
    out = taq_by_permno(taq, keep=keep).collect()
    assert out["permno"].to_list() == [63773]
    assert out["vol"][0] == 4  # only the unambiguous symbol remains


def test_cusip_link_fills_gaps_and_wrds_link_wins():
    d1, d2 = date(2014, 6, 2), date(2014, 6, 3)
    taq = pl.DataFrame({
        "date": [d1, d1, d2],
        "sym_root": ["CMCS", "BBB", "CMCS"],
        "sym_suffix": ["A", "", "A"],
        "permno": [None, 55, None],
    }, schema_overrides={"permno": pl.Int64}).lazy()
    # master only on d1; symkey has no spaces; BBB's CUSIP points elsewhere
    link = pl.DataFrame({"date": [d1, d1], "symkey": ["CMCSA", "BBB"], "permno": [89525, 99]}).lazy()
    out = apply_cusip_link(taq, link).collect().sort("date", "sym_root")
    assert out["permno"].to_list() == [55, 89525, 89525]  # WRDS wins; d2 uses the d1 master
    assert out["from_cusip"].to_list() == [False, True, True]


def test_cusip_link_does_not_use_stale_masters():
    taq = pl.DataFrame({"date": [date(2014, 10, 1)], "sym_root": ["CMCS"], "sym_suffix": ["A"],
                        "permno": [None]}, schema_overrides={"permno": pl.Int64}).lazy()
    link = pl.DataFrame({"date": [date(2014, 6, 2)], "symkey": ["CMCSA"], "permno": [89525]}).lazy()
    assert apply_cusip_link(taq, link).collect()["permno"].to_list() == [None]  # > 92 days old


def test_build_cusip_link_formats_and_ambiguity():
    d = date(2014, 6, 2)
    master = pl.DataFrame({
        "date": [d, d, d],
        "symkey": ["CMCSA", "BRKB", "DUP"],  # "CMCSA" (old format) and "BRK B" -> "BRKB" (new)
        "cusip8": ["20030N10", "08467070", "11111111"],
    }).lazy()
    secinfo = pl.DataFrame({
        "permno": [89525, 83443, 1, 2, 89525],
        "cusip": ["20030N10", "08467070", "11111111", "11111111", "20030N10"],
        "secinfostartdt": [date(2010, 1, 1), date(2010, 1, 1), date(2010, 1, 1), date(2010, 1, 1), date(1990, 1, 1)],
        "secinfoenddt": [date(2020, 1, 1), date(2020, 1, 1), date(2020, 1, 1), date(2020, 1, 1), date(2000, 1, 1)],
    }).lazy()
    out = build_cusip_link(master, secinfo).collect().sort("symkey")
    assert out.select("symkey", "permno").rows() == [("BRKB", 83443), ("CMCSA", 89525)]  # DUP dropped


def test_symbol_linked_to_two_firms_is_dropped():
    taq = _taq([(20, "ZZZ", "", 5), (21, "ZZZ", "", 5), (30, "OK", "", 7)])
    keep = pl.DataFrame({"permno": [20, 21, 30], "date": [D] * 3}).lazy()
    out = taq_by_permno(taq, keep=keep).collect()
    assert out["permno"].to_list() == [30]


def test_assert_unique_raises_on_duplicates():
    df = pl.DataFrame({"permno": [1, 1, 2], "date": [D, D, D]})
    with pytest.raises(ValueError, match="duplicated"):
        assert_unique(df, ["permno", "date"], "test")
    assert_unique(df.unique(), ["permno", "date"], "test")  # no error


def test_breakpoints_count_each_firm_once():
    # Firm 1 has two NYSE share classes, both carrying the firm-level cap 100.
    # Counting it twice would put the 50th percentile at 100 instead of 55.
    me = date(2013, 1, 31)
    rows = [(10, me, 10.0, 100.0, "N", 1), (11, me, 10.0, 100.0, "N", 1), (20, me, 10.0, 10.0, "N", 2)]
    s = monthly_screens(_crsp(rows)).collect()
    d = dict(zip(s["permno"], s["size_decile"]))
    assert d[20] == 1 and d[10] == d[11] == 10


def test_screen_uses_last_nonmissing_price():
    rows = [(1, date(2013, 1, 30), 5.0, 100.0, "N"), (1, date(2013, 1, 31), None, None, "N")]
    s = monthly_screens(_crsp(rows)).collect().row(0, named=True)
    assert s["lag_me_prc"] == 5.0 and s["lag_me_cap"] == 100.0


def test_ambiguity_is_judged_before_the_sample_filter():
    # Symbol linked to a CRSP common stock (1) and a non-sample security (2):
    # drop it rather than credit all its volume to the common stock.
    taq = _taq([(1, "GCI", "", 9), (2, "GCI", "", 9)])
    keep = pl.DataFrame({"permno": [1], "date": [D]}).lazy()
    assert taq_by_permno(taq, keep=keep).collect().height == 0


def test_exact_duplicate_link_rows_are_not_double_counted():
    taq = _taq([(1, "AAA", "", 9), (1, "AAA", "", 9)])
    out = taq_by_permno(taq).collect()
    assert out["vol"].to_list() == [9]


def test_latest_master_without_the_symbol_gives_no_link():
    # The symbol is on the 2014-06-02 master but not on the newer 2014-06-03 one.
    taq = pl.DataFrame({"date": [date(2014, 6, 4)], "sym_root": ["OLD"], "sym_suffix": [""],
                        "permno": [None]}, schema_overrides={"permno": pl.Int64}).lazy()
    link = pl.DataFrame({"date": [date(2014, 6, 2), date(2014, 6, 3)], "symkey": ["OLD", "OTHER"],
                         "permno": [5, 6]}).lazy()
    assert apply_cusip_link(taq, link).collect()["permno"].to_list() == [None]


def test_load_taq_retail_reads_only_range_and_rejects_old_format(tmp_path):
    from datetime import date

    from pull_taq_retail import load_taq_retail

    def write(day, cols):
        d = tmp_path / "taq_retail" / day[:4]
        d.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"date": [date(int(day[:4]), int(day[4:6]), int(day[6:]))],
                      **{c: [1] for c in cols}}).write_parquet(d / f"{day}.parquet")

    write("20150105", AGG_COLUMNS)
    write("20160104", ["vol", "mrbvol"])  # old format, outside the range
    out = load_taq_retail(tmp_path, "2015-01-01", "2015-12-31").collect()
    assert out.height == 1
    with pytest.raises(ValueError, match="old format"):
        load_taq_retail(tmp_path, "2015-01-01", "2016-12-31")
