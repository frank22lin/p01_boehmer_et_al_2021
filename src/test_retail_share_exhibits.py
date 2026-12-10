"""Unit tests for retail_share_exhibits.py (Task 1 summary table).

They check that the summary table reports one N for every row, as BJZZ Table I
does, and that stock-days without an identified retail trade are left out.
They also check that the LaTeX tables the exhibit scripts write compile: every
character LaTeX treats as special is escaped in the cells, the headers, the
index name and the caption.
"""
import datetime as dt
import re
import shutil
import subprocess

import pandas as pd
import polars as pl
import pytest

from retail_share_exhibits import (
    SUMMARY_VARS,
    latex_text,
    summary_stats,
    write_latex_table,
)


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


def _awkward_table() -> pd.DataFrame:
    # Every place a table can carry a special character: a column header, the
    # index name, a row label and a cell.
    df = pd.DataFrame(
        {"stocks_per_day 2010-2015": [1.5, 2.5], "share & count": ["5%", "a_b"]},
        index=pd.Index(["decile_1", "R&D #2"], name="size_decile"),
    )
    return df


def test_latex_text_escapes_every_special_character():
    assert latex_text("50% of size_decile & R&D #1 {x} $5") == (
        r"50\% of size\_decile \& R\&D \#1 \{x\} \$5"
    )
    assert latex_text("plain text, 2010-2015") == "plain text, 2010-2015"


def test_write_latex_table_leaves_no_bare_special_character(tmp_path):
    path = tmp_path / "table.tex"
    write_latex_table(_awkward_table(), path, "Share of volume, 5% cut (size_decile)", "tab:awkward")
    tex = path.read_text()
    # An underscore, percent sign or hash is only legal after a backslash. The
    # label is the one place LaTeX accepts them as they are.
    body = "\n".join(line for line in tex.splitlines() if not line.startswith(r"\label"))
    assert re.findall(r"(?<!\\)[_%#]", body) == []
    # The only bare ampersands left are the column separators: two per row,
    # over the two header rows and the two data rows.
    assert len(re.findall(r"(?<!\\)&", body)) == 2 * 4
    assert r"size\_decile" in tex and r"5\% cut" in tex


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is not installed")
def test_write_latex_table_compiles(tmp_path):
    write_latex_table(_awkward_table(), tmp_path / "table.tex", "Share of volume, 5% cut (size_decile)", "tab:awkward")
    (tmp_path / "doc.tex").write_text(
        "\\documentclass{article}\\usepackage{booktabs}\\begin{document}\\input{table.tex}\\end{document}\n"
    )
    run = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
    )
    assert run.returncode == 0, run.stdout[-800:]
