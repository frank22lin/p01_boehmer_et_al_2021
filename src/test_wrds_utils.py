"""Tests for the pull-completion marker in ``wrds_utils.py`` (no WRDS connection)."""

from wrds_utils import is_complete


def test_marker_must_cover_the_whole_window(tmp_path):
    assert not is_complete(tmp_path, "2010-01-01", "2025-12-31")  # no marker: nothing was pulled
    (tmp_path / "_complete").write_text("2010-01-01..2025-12-31\n")
    assert is_complete(tmp_path, "2010-01-01", "2025-12-31")
    assert is_complete(tmp_path, "2010-01-01", "2015-12-31")  # a shorter window is covered too
    assert not is_complete(tmp_path, "2010-01-01", "2026-12-31")  # one more year: pull again
    assert not is_complete(tmp_path, "2009-01-01", "2025-12-31")


def test_an_unreadable_marker_is_not_complete(tmp_path):
    (tmp_path / "_complete").write_text("")  # e.g. a marker made by hand with `touch`
    assert not is_complete(tmp_path, "2010-01-01", "2025-12-31")
