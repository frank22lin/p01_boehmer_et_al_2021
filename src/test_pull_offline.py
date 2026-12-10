"""A pull whose data are already on disk must not contact WRDS.

Every test replaces the WRDS call with one that fails, so no connection is opened.
"""

from datetime import date

import polars as pl
import pytest

import pull_crsp_daily
import pull_taq_retail
from retail_classification import AGG_COLUMNS

JANUARY = ("2015-01-01", "2015-01-31")


def _no_wrds(*args, **kwargs):
    raise AssertionError("WRDS was contacted")


def _write_day(folder, day: str, columns=AGG_COLUMNS):
    year = folder / day[:4]
    year.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": [date(int(day[:4]), int(day[4:6]), int(day[6:]))],
                  **{c: [1] for c in columns}}).write_parquet(year / f"{day}.parquet")


def test_taq_pull_does_not_contact_wrds_when_the_folder_is_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(pull_taq_retail, "list_taq_days", _no_wrds)
    _write_day(tmp_path, "20150102")
    _write_day(tmp_path, "20150105")
    (tmp_path / "_complete").write_text("2015-01-01..2015-01-31\n")
    assert pull_taq_retail.pull_taq_retail(*JANUARY, out_dir=tmp_path) == []


def test_taq_pull_asks_wrds_whenever_the_folder_might_be_incomplete(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(pull_taq_retail, "list_taq_days", lambda start, end: asked.append(end) or [])
    _write_day(tmp_path, "20150102")

    pull_taq_retail.pull_taq_retail(*JANUARY, out_dir=tmp_path)  # no marker: a day may be missing
    assert len(asked) == 1
    (tmp_path / "_complete").write_text("2015-01-01..2015-01-31\n")
    pull_taq_retail.pull_taq_retail("2015-01-01", "2015-02-28", out_dir=tmp_path)  # a longer window
    assert len(asked) == 2
    pull_taq_retail.pull_taq_retail(*JANUARY, out_dir=tmp_path, overwrite=True)  # asked to refetch
    assert len(asked) == 3
    _write_day(tmp_path, "20150105", columns=["vol"])  # a day saved by an older version of the pull
    pull_taq_retail.pull_taq_retail(*JANUARY, out_dir=tmp_path)
    assert len(asked) == 4


def _write_crsp_year(folder, first: date, last: date):
    pl.DataFrame({"date": [first, last], "permno": [1, 1]}).write_parquet(folder / f"{first.year}.parquet")


def test_crsp_pull_does_not_connect_when_every_year_is_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(pull_crsp_daily, "connect", _no_wrds)
    # A 2015 window needs the seven lead-in months too: June-December 2014.
    _write_crsp_year(tmp_path, date(2014, 6, 2), date(2014, 12, 31))
    _write_crsp_year(tmp_path, date(2015, 1, 2), date(2015, 12, 31))
    pull_crsp_daily.pull_crsp_daily("2015-01-01", "2015-12-31", out_dir=tmp_path)


def test_crsp_pull_connects_when_a_year_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(pull_crsp_daily, "connect", _no_wrds)
    _write_crsp_year(tmp_path, date(2015, 1, 2), date(2015, 12, 31))  # the lead-in year is not there
    with pytest.raises(AssertionError, match="WRDS was contacted"):
        pull_crsp_daily.pull_crsp_daily("2015-01-01", "2015-12-31", out_dir=tmp_path)
