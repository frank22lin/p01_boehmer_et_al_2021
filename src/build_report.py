r"""Write the numbers and the in-text tables that the report quotes.

The report (``reports/retail_flow.tex``) contains no typed statistic. Every
number in its text is a LaTeX macro defined in ``_output/report_numbers.tex``
and its three in-text tables are read from ``_output``. This script computes
both from the tables the exhibit scripts wrote, so the report changes when the
results change, and stops if a row it needs is missing.

Outputs (in ``_output``)
------------------------
* report_numbers.tex          one ``\newcommand`` per number in the text
* report_table_deciles.tex    retail share of volume by size decile
* report_table_regimes.tex    next-week predictability in the four regimes
* report_table_earnings.tex   return spread around earnings announcements

Run from the repository root: ``python ./src/build_report.py``
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from settings import config
from signing_divergence import (
    BARBER_BJZZ_ACCURACY,
    BJZZ_ACCURACY_2010,
    MIDPOINT_ACCURACY,
    implied_disagreement,
)
from validate_panel import EXCESS, TOLERANCES

OUTPUT_DIR = Path(config("OUTPUT_DIR"))

# Name used in this script -> the table an exhibit script wrote to ``_output``.
SOURCES = {
    "summary": "oib_summary_stats.csv",
    "retail_summary": "retail_summary_stats.csv",
    "deciles": "retail_share_by_decile.csv",
    "size_price": "oib_by_size_price.csv",
    "persistence": "oib_persistence.csv",
    "next_week": "oib_fm_next_week.csv",
    "horizons": "oib_fm_horizons.csv",
    "long_short": "oib_long_short.csv",
    "regimes_fm": "oib_regimes_fm.csv",
    "regimes_ls": "oib_regimes_long_short.csv",
    "ea_regressions": "ea_regressions.csv",
    "ea_sorts": "ea_car_sorts.csv",
    "validation": "validation_checks.csv",
    "weekly": "weekly_panel_ranks.csv",
    "pilot_periods": "tick_pilot_panel_periods.csv",
    "pilot_links": "tick_pilot_panel_links.csv",
    "signing": "signing_divergence_monthly.csv",
}
NUMBERS_FILE = "report_numbers.tex"
TABLE_FILES = {
    "deciles": "report_table_deciles.tex",
    "regimes": "report_table_regimes.tex",
    "earnings": "report_table_earnings.tex",
}

OIB = "mroibvol"  # the report's text uses the share-volume imbalance
MINUS = r"\ensuremath{-}"
EARNINGS_WINDOWS = {
    "car_0_1": "Announcement and next session (days 0--1)",
    "car_2_20": "Subsequent drift (days 2--20)",
}


def fmt(x: float, decimals: int = 1, plus: bool = False) -> str:
    """Format a number for LaTeX text: fixed decimals, thousands separators and a real minus sign."""
    rounded = round(float(x), decimals)
    text = f"{abs(rounded):,.{decimals}f}"
    if rounded < 0:
        return MINUS + text
    return ("+" if plus and rounded > 0 else "") + text


def dashes(text: str) -> str:
    """Write a range such as ``2010-2015`` with LaTeX's en dash."""
    return text.replace("-", "--")


def one(df: pd.DataFrame, **where) -> pd.Series:
    """Return the single row of ``df`` whose columns equal the given values."""
    mask = pd.Series(True, index=df.index)
    for column, value in where.items():
        mask &= df[column] == value
    rows = df[mask]
    if len(rows) != 1:
        raise ValueError(f"expected one row for {where}, found {len(rows)}")
    return rows.iloc[0]


def macro(name: str, value: str) -> str:
    r"""Define ``\name`` as ``value``. LaTeX macro names hold letters only."""
    if not (name.isascii() and name.isalpha()):
        raise ValueError(f"a LaTeX macro name holds letters only: {name!r}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def periods(tables: dict) -> tuple[str, str]:
    """The paper's sample and the update sample, as the exhibit scripts label them."""
    labels = sorted(tables["next_week"]["period"].unique())
    if len(labels) != 2:
        raise ValueError(f"expected the paper sample and the update sample, found {labels}")
    return labels[0], labels[1]


def regime_label(regime: str) -> str:
    """``Paper sample (2010-2015)`` -> ``2010--2015``: the dates inside the parentheses."""
    return dashes(regime[regime.index("(") + 1 : regime.rindex(")")])


def report_numbers(tables: dict) -> dict[str, str]:
    """Compute every number the report's text quotes, keyed by its macro name."""
    paper, after = periods(tables)
    n: dict[str, str] = {"PaperPeriod": dashes(paper), "AfterPeriod": dashes(after)}

    # Next-week regressions (paper Table III).
    week = tables["next_week"]
    mid = one(week, period=paper, oib=OIB, ret="mid")
    crsp = one(week, period=paper, oib=OIB, ret="crsp")
    n["IqrBpPaper"] = fmt(100 * mid["iqr_ret_diff_pct"])
    n["IqrBpPaperBJZZ"] = fmt(100 * mid["BJZZ iqr_ret_diff_pct"])
    n["IqrBpAfter"] = fmt(100 * one(week, period=after, oib=OIB, ret="mid")["iqr_ret_diff_pct"])
    n["IqrBpCrsp"] = fmt(100 * crsp["iqr_ret_diff_pct"])
    n["IqrBpCrspBJZZ"] = fmt(100 * crsp["BJZZ iqr_ret_diff_pct"])
    n["IqrCrspGapPct"] = fmt(100 * (1 - crsp["iqr_ret_diff_pct"] / crsp["BJZZ iqr_ret_diff_pct"]), 0)
    n["NextWeekT"] = fmt(mid["oib_t"])
    n["NextWeekTBJZZ"] = fmt(mid["BJZZ t"])
    n["CoefRatio"] = fmt(mid["oib_coef"] / mid["BJZZ coef"])
    n["SignalIqr"] = fmt(mid["iqr"], 2)
    n["SignalIqrBJZZ"] = fmt(mid["BJZZ iqr"], 2)

    # Stock-day summary statistics (paper Table I).
    summary = tables["summary"]
    summary = summary[summary["Period"] == paper]
    vol, buy, sell, oib = (one(summary, Variable=v) for v in ("vol", "mrbvol", "mrsvol", OIB))
    n["StockDaysMillions"] = fmt(vol["N"] / 1e6, 2)
    n["StockDaysGapPct"] = fmt(100 * (vol["N"] / vol["BJZZ N"] - 1))
    n["RetailShareAgg"] = fmt(100 * (buy["Mean"] + sell["Mean"]) / vol["Mean"])
    n["OibMean"] = fmt(oib["Mean"], 3)
    n["OibMeanBJZZ"] = fmt(oib["BJZZ mean"], 3)
    n["OibQone"] = fmt(oib["Q1"], 3)
    n["OibQthree"] = fmt(oib["Q3"], 3, plus=True)
    levels = summary[~summary["Variable"].str.contains("oib")]
    gaps = pd.concat([levels["Mean"] / levels["BJZZ mean"] - 1, levels["Std"] / levels["BJZZ std"] - 1])
    n["TableOneMaxGapPct"] = fmt(100 * gaps.abs().max())
    retail = tables["retail_summary"]
    n["RetailShareEw"] = fmt(100 * one(retail, Variable="Retail volume share")["Mean"])

    # Retail share of volume by size decile.
    deciles = tables["deciles"].set_index("size_decile")
    smallest, largest = deciles.index.min(), deciles.index.max()
    n["ShareSmallPaper"] = fmt(100 * deciles.loc[smallest, f"share_agg {paper}"])
    n["ShareSmallAfter"] = fmt(100 * deciles.loc[smallest, f"share_agg {after}"])
    n["ShareLargePaper"] = fmt(100 * deciles.loc[largest, f"share_agg {paper}"])
    n["ShareLargeAfter"] = fmt(100 * deciles.loc[largest, f"share_agg {after}"])

    # Order imbalance across stocks and over time (paper Table II).
    groups = tables["size_price"]
    n["OibStdSmall"] = fmt(one(groups, sort="Size", period=paper, group="Small")["std"], 3)
    n["OibStdLarge"] = fmt(one(groups, sort="Size", period=paper, group="Large")["std"], 3)
    n["OibStdLowPrice"] = fmt(one(groups, sort="Price", period=paper, group="Low price")["std"], 3)
    n["OibStdHighPrice"] = fmt(one(groups, sort="Price", period=paper, group="High price")["std"], 3)
    persistence = tables["persistence"]
    autocorrelation = persistence[persistence["panel"].str.startswith("A.") & (persistence["period"] == paper)]
    n["AutocorrOne"] = fmt(one(autocorrelation, lag=1)["All"], 3)
    n["AutocorrTwenty"] = fmt(one(autocorrelation, lag=20)["All"], 3)

    # Long-short portfolios and horizons (paper Tables V and VI).
    first_week = one(tables["long_short"], period=paper, oib=OIB, k=1)
    n["LongShortBp"] = fmt(100 * first_week["all_mean_pct"])
    n["LongShortBpBJZZ"] = fmt(100 * first_week["BJZZ all_mean_pct"])
    horizons = tables["horizons"]
    n["HorizonEightT"] = fmt(one(horizons, period=paper, oib=OIB, ret="mid", k=8)["t"], 2)
    n["HorizonTenT"] = fmt(one(horizons, period=paper, oib=OIB, ret="mid", k=10)["t"], 2)

    # Regimes after the paper's sample.
    fm = tables["regimes_fm"]
    fm = fm[(fm["oib"] == OIB) & (fm["group"] == "All stocks")].reset_index(drop=True)
    ls = tables["regimes_ls"]
    n["RegimeDiffT"] = fmt(fm.loc[1, "diff_t"])
    n["SmallAlphaLateBp"] = fmt(100 * one(ls, regime=fm.loc[len(fm) - 1, "regime"], oib=OIB, k=1)["small_alpha_pct"])

    # How the weekly signal is built.
    pooled = one(tables["weekly"], period=paper, sample="all", alternative="pooled")
    n["WeeklyLongReplaced"] = fmt(100 - pooled["long_kept_pct"])
    n["WeeklyShortReplaced"] = fmt(100 - pooled["short_kept_pct"])
    n["WeeklySignFlip"] = fmt(pooled["opposite_sign_pct"])

    # Earnings announcements.
    earnings = tables["ea_regressions"]
    for name, period in (("PosSurpriseTPaper", paper), ("PosSurpriseTAfter", after)):
        n[name] = fmt(one(earnings, period=period, oib=OIB, spec="PosFE (logit)", var="mroib_m5_m1")["t"], 2)
    sorts = tables["ea_sorts"]
    for name, period in (("Paper", paper), ("After", after)):
        day01 = one(sorts, period=period, oib=OIB, car="car_0_1")
        n[f"EaEvents{name}"] = fmt(day01["events"], 0)
        n[f"EaSpread{name}"] = fmt(100 * day01["Q5-Q1"])
        n[f"EaDrift{name}"] = fmt(100 * one(sorts, period=period, oib=OIB, car="car_2_20")["Q5-Q1"], 0)

    # Tick Size Pilot.
    links = tables["pilot_links"]
    n["PilotRoster"] = fmt(len(links), 0)
    n["PilotLinked"] = fmt((links["status"] == "matched").sum(), 0)
    pilot = tables["pilot_periods"]
    n["PilotControlPre"] = fmt(one(pilot, period="pre", group="C")["classified_pct"], 2)
    n["PilotControlDuring"] = fmt(one(pilot, period="during", group="C")["classified_pct"], 2)
    for name, group in (("PilotGOneFall", "G1"), ("PilotGTwoFall", "G2"), ("PilotGThreeFall", "G3")):
        n[name] = fmt(-one(pilot, period="during", group=group)["change_minus_control_pp"], 2)

    # Extension: when the sub-penny rule and the NBBO midpoint began to disagree.
    n.update(signing_numbers(tables["signing"]))

    # Data validation.
    checks = tables["validation"].set_index("check")["value"]
    n["TaqAboveCrspPct"] = fmt(100 * checks["taq_above_crsp_share"])
    # The check's definition and tolerance come from validate_panel, not from the table.
    n["TaqExcessPct"] = fmt(100 * EXCESS, 0)
    n["TaqAboveTolPct"] = fmt(100 * TOLERANCES["taq_above_crsp_share"].hi, 0)
    n["TaqCrspMedianMinPct"] = fmt(100 * checks["taq_crsp_median_min"], 0)
    n["TaqCrspMedianMaxPct"] = fmt(100 * checks["taq_crsp_median_max"], 0)
    return n


def signing_numbers(monthly: pd.DataFrame) -> dict[str, str]:
    """Numbers the extension section quotes, from the monthly signing-divergence series."""
    monthly = monthly.assign(month=pd.to_datetime(monthly["month"])).sort_values("month")
    # Annual means: three sampled days a month make single months noisy.
    annual = monthly.groupby(monthly["month"].dt.year)[["disagree_rate", "at_midpoint_share"]].mean()
    first, last = annual.iloc[0], annual.iloc[-1]
    implied_barber = implied_disagreement(BARBER_BJZZ_ACCURACY)
    crossed = annual[annual["disagree_rate"] > implied_barber]
    if crossed.empty:
        raise ValueError("the disagreement rate never passes the level Barber et al.'s accuracy implies; "
                         "the extension section's text no longer holds")
    return {
        "SignFirstYear": str(annual.index[0]),
        "SignLastYear": str(annual.index[-1]),
        "SignRateFirst": fmt(100 * first["disagree_rate"]),
        "SignRateLast": fmt(100 * last["disagree_rate"]),
        "SignSessions": fmt(monthly["n_days"].sum(), 0),
        "SignTradesBillions": fmt(monthly["n_trades_signed"].sum() / 1e9, 1),
        "SignMidpointFirst": fmt(100 * first["at_midpoint_share"], 0),
        "SignMidpointLast": fmt(100 * last["at_midpoint_share"], 0),
        "SignEwGapPp": fmt(100 * (monthly["disagree_rate_ew"] - monthly["disagree_rate"]).mean()),
        "SignAccBjzz": fmt(100 * BJZZ_ACCURACY_2010, 0),
        "SignAccBarber": fmt(100 * BARBER_BJZZ_ACCURACY, 0),
        "SignAccMidpoint": fmt(100 * MIDPOINT_ACCURACY, 0),
        "SignImpliedBjzz": fmt(100 * implied_disagreement(BJZZ_ACCURACY_2010), 0),
        "SignImpliedBarber": fmt(100 * implied_barber, 0),
        "SignCrossYear": str(crossed.index.min()),
    }


def tabular(header: list[str], rows: list[list[str]]) -> str:
    """Lay out a full-width table: a text column, then right-aligned numbers."""
    spec = "l" + "r" * (len(header) - 1)
    lines = [
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{spec}@{{}}}}\toprule",
        " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule\end{tabular*}",
    ]
    return "\n".join(lines) + "\n"


def decile_table(deciles: pd.DataFrame, paper: str, after: str) -> str:
    """Identified retail share of total volume (%) by NYSE size decile, one row per period."""
    deciles = deciles.sort_values("size_decile")
    header = ["Period", *[str(int(d)) for d in deciles["size_decile"]]]
    rows = [[dashes(p), *[fmt(100 * x) for x in deciles[f"share_agg {p}"]]] for p in (paper, after)]
    return tabular(header, rows)


def regime_table(fm: pd.DataFrame, ls: pd.DataFrame) -> str:
    """Next-week slope and one-week long-short alphas in each regime, in basis points with t-statistics."""
    fm = fm[(fm["oib"] == OIB) & (fm["group"] == "All stocks")]
    rows = []
    for _, r in fm.iterrows():
        port = one(ls, regime=r["regime"], oib=OIB, k=1)
        rows.append([
            regime_label(r["regime"]),
            f"{fmt(1e4 * r['coef'])} ({fmt(r['t'])})",
            f"{fmt(100 * port['all_alpha_pct'])} ({fmt(port['all_alpha_t'])})",
            f"{fmt(100 * port['small_alpha_pct'])} ({fmt(port['small_alpha_t'])})",
        ])
    return tabular(["Formation period", "All-stock slope", "All-stock alpha", "Small-stock alpha"], rows)


def earnings_table(sorts: pd.DataFrame, paper: str, after: str) -> str:
    """Top-minus-bottom quintile market-adjusted return by window and period, in basis points."""
    rows = []
    for car, label in EARNINGS_WINDOWS.items():
        cells = [one(sorts, period=p, oib=OIB, car=car) for p in (paper, after)]
        rows.append([label, *[f"{fmt(100 * c['Q5-Q1'])} ({fmt(c['t'], 2)})" for c in cells]])
    return tabular(["Return window", dashes(paper), dashes(after)], rows)


def load_tables(output_dir: Path = OUTPUT_DIR) -> dict:
    """Read every source table, failing with the task to run if one is missing."""
    missing = [name for name in SOURCES.values() if not (output_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"run `doit` to build the exhibits first; missing from {output_dir}: {missing}")
    return {key: pd.read_csv(output_dir / name) for key, name in SOURCES.items()}


def main(output_dir: Path = OUTPUT_DIR) -> None:
    tables = load_tables(output_dir)
    paper, after = periods(tables)
    numbers = report_numbers(tables)
    header = "% Written by src/build_report.py from the tables in _output. Do not edit.\n"
    (output_dir / NUMBERS_FILE).write_text(header + "\n".join(macro(k, v) for k, v in numbers.items()) + "\n")
    (output_dir / TABLE_FILES["deciles"]).write_text(decile_table(tables["deciles"], paper, after))
    (output_dir / TABLE_FILES["regimes"]).write_text(regime_table(tables["regimes_fm"], tables["regimes_ls"]))
    (output_dir / TABLE_FILES["earnings"]).write_text(earnings_table(tables["ea_sorts"], paper, after))
    print(f"{len(numbers)} numbers and {len(TABLE_FILES)} tables written to {output_dir}")


if __name__ == "__main__":
    main()
