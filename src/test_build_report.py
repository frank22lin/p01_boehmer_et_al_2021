r"""Tests for ``build_report.py``, which writes the numbers the report quotes.

The first group checks the formatting and the three in-text tables on small
tables built by hand. These run everywhere, including CI.

The last group reads the built outputs and the report itself. It checks that
the report uses every number the script defines and no macro the script does
not define, and that every table and figure the pipeline writes appears in the
report. It is skipped where the outputs are absent.
"""

import re
from pathlib import Path

import pandas as pd
import pytest

from build_report import (
    NUMBERS_FILE,
    OUTPUT_DIR,
    TABLE_FILES,
    decile_table,
    earnings_table,
    fmt,
    macro,
    one,
    regime_label,
    regime_table,
    signing_numbers,
)

REPORT = Path(__file__).resolve().parent.parent / "reports" / "retail_flow.tex"
REPORT_BUILT = (OUTPUT_DIR / NUMBERS_FILE).exists()
needs_outputs = pytest.mark.skipif(not REPORT_BUILT, reason="needs the built report numbers (run `doit`)")

# Commands in the report that start with a capital letter and are not numbers.
LATEX_COMMANDS = {"LARGE", "PathToOutput", "IfFileExists"}
# Outputs that are tables or figures but are written by a task outside the default run.
OPTIONAL_EXHIBITS = {"validation_official_open.tex"}


def test_fmt_rounds_and_writes_a_real_minus_sign():
    assert fmt(-0.03658, 3) == r"\ensuremath{-}0.037"
    assert fmt(0.21812, 3, plus=True) == "+0.218"
    assert fmt(80791, 0) == "80,791"
    assert fmt(9.357) == "9.4"


def test_fmt_does_not_print_a_negative_zero():
    assert fmt(-0.0004, 1) == "0.0"
    assert fmt(-0.0004, 1, plus=True) == "0.0"


def test_macro_defines_a_command_and_rejects_names_latex_cannot_read():
    assert macro("IqrBpPaper", "9.4") == r"\newcommand{\IqrBpPaper}{9.4}"
    for bad in ("Table1Gap", "iqr_bp", ""):
        with pytest.raises(ValueError):
            macro(bad, "1")


def test_one_returns_the_row_or_stops():
    df = pd.DataFrame({"period": ["a", "a", "b"], "k": [1, 2, 1], "x": [10.0, 20.0, 30.0]})
    assert one(df, period="a", k=2)["x"] == 20.0
    with pytest.raises(ValueError):
        one(df, period="a")  # two rows
    with pytest.raises(ValueError):
        one(df, period="c")  # no row


def test_regime_label_keeps_the_dates():
    assert regime_label("After the paper (Jan 2016-Sep 2019)") == "Jan 2016--Sep 2019"
    assert regime_label("Paper sample (2010-2015)") == "2010--2015"


def test_decile_table_has_one_row_per_period_in_percent():
    deciles = pd.DataFrame({"size_decile": [2, 1], "share_agg 2010-2015": [0.106, 0.161],
                            "share_agg 2016-2025": [0.155, 0.230]})
    tex = decile_table(deciles, "2010-2015", "2016-2025")
    assert r"\textbf{Period} & \textbf{1} & \textbf{2} \\\midrule" in tex
    assert r"2010--2015 & 16.1 & 10.6 \\" in tex
    assert r"2016--2025 & 23.0 & 15.5 \\" in tex


def test_regime_table_reports_basis_points_with_t_statistics():
    fm = pd.DataFrame({
        "regime": ["Paper sample (2010-2015)", "After the boom (2022-2025)", "Paper sample (2010-2015)"],
        "oib": ["mroibvol", "mroibvol", "mroibtrd"], "group": ["All stocks", "All stocks", "All stocks"],
        "coef": [0.00354, 0.00329, 0.9], "t": [18.36, 4.87, 9.0],
    })
    ls = pd.DataFrame({
        "regime": ["Paper sample (2010-2015)", "After the boom (2022-2025)"], "oib": ["mroibvol"] * 2, "k": [1, 1],
        "all_alpha_pct": [0.119, -0.018], "all_alpha_t": [3.52, -0.23],
        "small_alpha_pct": [0.438, 0.177], "small_alpha_t": [13.37, 2.83],
    })
    tex = regime_table(fm, ls)
    assert r"2010--2015 & 35.4 (18.4) & 11.9 (3.5) & 43.8 (13.4) \\" in tex
    assert r"2022--2025 & 32.9 (4.9) & \ensuremath{-}1.8 (\ensuremath{-}0.2) & 17.7 (2.8) \\" in tex
    assert "0.9" not in tex  # the trade-count imbalance row is left out


def test_earnings_table_puts_the_two_periods_side_by_side():
    sorts = pd.DataFrame({
        "period": ["2010-2015", "2010-2015", "2016-2025", "2016-2025"], "oib": ["mroibvol"] * 4,
        "car": ["car_0_1", "car_2_20", "car_0_1", "car_2_20"],
        "Q5-Q1": [0.264, 0.595, 0.096, 0.507], "t": [2.5434, 4.3352, 1.2472, 3.3002],
    })
    tex = earnings_table(sorts, "2010-2015", "2016-2025")
    assert r"Announcement and next session (days 0--1) & 26.4 (2.54) & 9.6 (1.25) \\" in tex
    assert r"Subsequent drift (days 2--20) & 59.5 (4.34) & 50.7 (3.30) \\" in tex



def _signing_months(rates_2010, rates_2011, ew_gap=0.05):
    months = [f"2010-{m:02d}-01" for m in (10, 11)] + [f"2011-{m:02d}-01" for m in (1, 2)]
    rates = [*rates_2010, *rates_2011]
    return pd.DataFrame({
        "month": months, "disagree_rate": rates, "disagree_rate_ew": [r + ew_gap for r in rates],
        "n_trades_signed": [250_000_000] * 4, "n_days": [3] * 4, "at_midpoint_share": [0.18, 0.18, 0.30, 0.34],
    })


def test_signing_numbers_use_annual_means_and_the_year_the_barber_level_is_passed():
    n = signing_numbers(_signing_months([0.07, 0.09], [0.29, 0.33]))
    assert (n["SignFirstYear"], n["SignLastYear"]) == ("2010", "2011")
    assert (n["SignRateFirst"], n["SignRateLast"]) == ("8.0", "31.0")  # annual means, not single months
    assert (n["SignMidpointFirst"], n["SignMidpointLast"]) == ("18", "32")
    assert (n["SignSessions"], n["SignTradesBillions"]) == ("12", "1.0")
    assert n["SignEwGapPp"] == "5.0"
    assert (n["SignImpliedBjzz"], n["SignImpliedBarber"]) == ("7", "30")
    assert n["SignCrossYear"] == "2011"  # 2011 averages 31%, above the 30.2% Barber et al. imply


def test_signing_numbers_stop_if_the_series_never_passes_the_barber_level():
    with pytest.raises(ValueError, match="never passes"):
        signing_numbers(_signing_months([0.07, 0.09], [0.20, 0.25]))

@needs_outputs
def test_report_uses_every_number_and_defines_every_number_it_uses():
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (OUTPUT_DIR / NUMBERS_FILE).read_text()))
    used = set(re.findall(r"\\([A-Z][A-Za-z]*)", REPORT.read_text())) - LATEX_COMMANDS
    assert used - defined == set(), "the report uses a macro build_report.py does not define"
    assert defined - used == set(), "build_report.py defines a number the report never uses"


@needs_outputs
def test_report_includes_every_table_and_figure_the_pipeline_writes():
    report = REPORT.read_text()
    own = {NUMBERS_FILE, *TABLE_FILES.values()}
    exhibits = [p.name for p in sorted(OUTPUT_DIR.glob("*.tex")) + sorted(OUTPUT_DIR.glob("*.png"))]
    missing = [name for name in exhibits if name not in own | OPTIONAL_EXHIBITS
               and name not in report and name.removesuffix(".tex") not in report]
    assert missing == []
    for name in own:
        assert name in report
