"""Task 5: did the predictability survive zero commissions and the retail boom?

BJZZ's sample ends in 2015. Two things changed afterwards that bear directly on
their measure. In October 2019 the large brokers cut commissions to zero, and
in 2020-2021 retail trading surged. This module splits the update period at
those dates and asks, regime by regime, whether last week's retail order
imbalance still predicts next week's return.

It reads the daily series that ``oib_predictability.py`` saves, so it reruns no
regression and takes a few seconds:

* ``oib_fm_daily_coefs.parquet``: each formation day's cross-sectional
  coefficient on mroib(w-1) (the Fama-MacBeth first stage).
* ``oib_long_short_daily.parquet``: each formation day's value-weighted
  Q5 - Q1 return.

Regimes
-------
The cut dates are fixed here, from the events and not from the results:

* paper sample: START_DATE to PAPER_END_DATE (2010-2015)
* after the paper: to 2019-09-30
* zero commissions and the retail boom: 2019-10-01 (Schwab announced zero
  commissions that day, and the other large brokers followed within two
  weeks) to 2021-12-31
* after the boom: 2022-01-01 to END_DATE

A formation day belongs to the regime of its own date. Its return window runs
up to 5k trading days past it, so the last few days of a regime reach a little
into the next.

What is reported
----------------
* Fama-MacBeth: the mean daily coefficient and its Newey-West t-statistic
  within each regime, for all stocks and for the small and large size
  terciles, and for horizons k = 1..12 weeks. The difference from the paper
  sample is the coefficient on a regime dummy in a regression of the daily
  coefficients on a constant and the dummies, with Newey-West standard errors.
  That is a test of "the same as 2010-2015", which a significant t-statistic
  in a later regime alone does not give.
* The interquartile weekly return difference multiplies the coefficient by the
  interquartile range of mroib(w-1) that ``oib_predictability.py`` reports for
  the period containing the regime (2010-2015 or the update).
* Long-short: the mean one-week Q5 - Q1 return and its FF3 alpha by regime,
  from ``oib_predictability.long_short_table`` applied to each regime's days.

Outputs (OUTPUT_DIR)
--------------------
* oib_regimes_fm.{csv,tex}          the coefficient by regime and size group
* oib_regimes_horizons.csv          the coefficient by regime and horizon
* oib_regimes_long_short.{csv,tex}  long-short returns and alphas by regime
* oib_regimes.png                   (A) rolling one-year coefficient with regime
                                    means, (B) decay by regime
* oib_regimes_statement.tex         one paragraph: did the result hold up
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from oib_descriptives import _style
from oib_predictability import (
    HORIZONS,
    NW_LAGS,
    ff_windows,
    hac_ols,
    long_short_table,
    market_days,
    mean_tstat,
)
from pull_crsp_daily import load_crsp_daily
from pull_fama_french import load_ff_daily
from retail_share_exhibits import AQUA, BLUE, INK, INK2, ORANGE, _events
from settings import config
from wrds_utils import as_date

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
START_DATE = as_date(config("START_DATE"))
END_DATE = as_date(config("END_DATE"))
PAPER_END = as_date(config("PAPER_END_DATE"))

ZERO_COMMISSIONS = date(2019, 10, 1)  # Schwab's announcement; the same date retail_share_exhibits marks
BOOM_END = date(2021, 12, 31)  # "the retail boom of 2020-2021" (PROBLEM_STATEMENT.md)

ROLL = 252  # trading days in the rolling mean
SIGNIFICANT = 1.96
GROUPS = {("all", 0): "All stocks", ("size", 1): "Small", ("size", 3): "Large"}
OIB = "mroibvol"  # the measure in the figure and the statement
RET = "mid"  # bid-ask midpoint returns, BJZZ's main specification


@dataclass(frozen=True)
class Regime:
    label: str
    start: date
    end: date


def regimes(start=START_DATE, paper_end=PAPER_END, end=END_DATE) -> list[Regime]:
    """The four regimes, clipped to the sample window. A regime the window does not reach is left out."""
    start, paper_end, end = as_date(start), as_date(paper_end), as_date(end)
    day = timedelta(days=1)
    cuts = [
        ("Paper sample", start, paper_end),
        ("After the paper", paper_end + day, ZERO_COMMISSIONS - day),
        ("Zero commissions and retail boom", ZERO_COMMISSIONS, BOOM_END),
        ("After the boom", BOOM_END + day, end),
    ]
    out = []
    for name, lo, hi in cuts:
        lo, hi = max(lo, start), min(hi, end)
        if lo <= hi:
            out.append(Regime(f"{name} ({_span(lo, hi)})", lo, hi))
    return out


def _span(lo: date, hi: date) -> str:
    """'2010-2015' for whole years, otherwise 'Jan 2016-Sep 2019'."""
    whole = (lo.month, lo.day) == (1, 1) and (hi.month, hi.day) == (12, 31)
    if whole:
        return f"{lo.year}-{hi.year}" if lo.year != hi.year else f"{lo.year}"
    return f"{lo:%b %Y}-{hi:%b %Y}"


def assign_regime(dates: pd.Series, regs: list[Regime]) -> pd.Series:
    """The regime label of each date (missing outside every regime)."""
    d = pd.to_datetime(dates)
    out = pd.Series(pd.NA, index=d.index, dtype="object")
    for r in regs:
        out[(d >= pd.Timestamp(r.start)) & (d <= pd.Timestamp(r.end))] = r.label
    return out


# --- Fama-MacBeth by regime -------------------------------------------------
def select_series(fm: pd.DataFrame, oib: str, ret: str = RET, k: int = 1, group: str = "all",
                  tercile: int = 0) -> pd.DataFrame:
    """One daily coefficient series from the saved file, sorted by date."""
    m = ((fm["oib"] == oib) & (fm["ret"] == ret) & (fm["k"] == k) & (fm["group"] == group)
         & (fm["tercile"] == tercile))
    d = fm.loc[m, ["date", "coef"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    return d.dropna(subset=["coef"]).sort_values("date").reset_index(drop=True)


def regime_stats(series: pd.DataFrame, regs: list[Regime], lags: int = NW_LAGS) -> pd.DataFrame:
    """Mean coefficient and Newey-West t by regime, and the difference from the first regime.

    The difference and its t-statistic come from one regression of the daily
    coefficients on a constant and a dummy for each later regime.
    """
    d = series.assign(regime=assign_regime(series["date"], regs)).dropna(subset=["regime"])
    labels = [r.label for r in regs if (d["regime"] == r.label).any()]
    if not labels:
        return pd.DataFrame(columns=["regime", "days", "coef", "t", "diff", "diff_t", "ratio"])
    base = labels[0]
    y = d["coef"].to_numpy(float)
    X = np.column_stack([np.ones(len(d))] + [(d["regime"] == lab).to_numpy(float) for lab in labels[1:]])
    beta, se = hac_ols(y, X, lags)
    rows = []
    for i, lab in enumerate(labels):
        x = d.loc[d["regime"] == lab, "coef"]
        mean, t = mean_tstat(x, lags)
        rows.append({"regime": lab, "days": len(x), "coef": mean, "t": t,
                     "diff": np.nan if lab == base else beta[i],
                     "diff_t": np.nan if lab == base else beta[i] / se[i],
                     "ratio": mean / beta[0]})
    return pd.DataFrame(rows)


def fm_by_regime(fm: pd.DataFrame, regs: list[Regime], iqr: dict | None = None) -> pd.DataFrame:
    """Next-week coefficient by regime, for both imbalance measures and each size group."""
    out = []
    for oib in sorted(fm["oib"].unique()):
        for (group, tercile), name in GROUPS.items():
            s = regime_stats(select_series(fm, oib, k=1, group=group, tercile=tercile), regs)
            out.append(s.assign(oib=oib, group=name))
    t = pd.concat(out, ignore_index=True)
    if iqr:
        scale = [iqr.get((_parent_period(r, regs), o)) if g == "All stocks" else None
                 for r, o, g in zip(t["regime"], t["oib"], t["group"], strict=True)]
        t["iqr_ret_diff_bp"] = 1e4 * t["coef"] * pd.to_numeric(pd.Series(scale), errors="coerce").to_numpy()
    return t


def _parent_period(regime_label: str, regs: list[Regime]) -> str:
    """'paper' or 'update': which of oib_predictability's two periods a regime lies in."""
    r = next(x for x in regs if x.label == regime_label)
    return "paper" if r.end <= PAPER_END else "update"


def load_iqr(path: Path) -> dict:
    """{(paper|update, oib): interquartile range of mroib(w-1)} from Table III's csv, bid-ask returns."""
    if not path.exists():
        return {}
    t3 = pd.read_csv(path)
    t3 = t3[t3["ret"] == RET]
    first = f"{START_DATE.year}-{PAPER_END.year}"
    return {("paper" if p == first else "update", o): v
            for p, o, v in zip(t3["period"], t3["oib"], t3["iqr"], strict=True)}


def horizons_by_regime(fm: pd.DataFrame, regs: list[Regime], oib: str = OIB) -> pd.DataFrame:
    """The coefficient k weeks ahead, k = 1..12, by regime (the decay)."""
    out = []
    for k in HORIZONS:
        s = regime_stats(select_series(fm, oib, k=k), regs)
        out.append(s[["regime", "days", "coef", "t"]].assign(k=k, oib=oib))
    return pd.concat(out, ignore_index=True)


def rolling_coef(series: pd.DataFrame, window: int = ROLL) -> pd.DataFrame:
    """Rolling mean of the daily coefficient over ``window`` formation days (at least half must be present)."""
    return series.assign(roll=series["coef"].rolling(window, min_periods=window // 2).mean())


# --- long-short by regime ---------------------------------------------------
def long_short_by_regime(ls: pl.DataFrame, ffw: pl.DataFrame, regs: list[Regime]) -> pd.DataFrame:
    """Value-weighted Q5 - Q1 returns and FF3 alphas (Hansen-Hodrick), estimated within each regime."""
    out = []
    for r in regs:
        sub = ls.filter(pl.col("date").is_between(pl.lit(r.start), pl.lit(r.end)))
        if sub.height:
            out.append(long_short_table(sub, ffw, r.label))
    t = pd.concat(out, ignore_index=True)
    return t[[c for c in t.columns if not c.startswith("BJZZ")]].rename(columns={"period": "regime"})


# --- the statement ----------------------------------------------------------
def statement(fm_t: pd.DataFrame, ls_t: pd.DataFrame) -> str:
    """One paragraph on whether the result held up, written from the tables."""
    f = fm_t[(fm_t["oib"] == OIB) & (fm_t["group"] == "All stocks")].reset_index(drop=True)
    small = fm_t[(fm_t["oib"] == OIB) & (fm_t["group"] == "Small")].set_index("regime")
    large = fm_t[(fm_t["oib"] == OIB) & (fm_t["group"] == "Large")].set_index("regime")
    ls1 = ls_t[(ls_t["oib"] == OIB) & (ls_t["k"] == 1)].set_index("regime")
    base = f.iloc[0]
    parts = [(f"In the paper sample the next-week coefficient on retail order imbalance is "
              f"{100 * base['coef']:.3f}\\% (t = {base['t']:.1f}).")]
    for _, r in f.iloc[1:].iterrows():
        lab = r["regime"]
        held = r["t"] >= SIGNIFICANT
        same = abs(r["diff_t"]) < SIGNIFICANT
        s = (f"In the regime ``{lab}'' it is {100 * r['coef']:.3f}\\% (t = {r['t']:.1f}), "
             f"{100 * r['ratio']:.0f}\\% of its paper-sample size: "
             + ("still positive and significant" if held else "no longer distinguishable from zero")
             + (", and not significantly different from the paper sample" if same
                else f", and significantly {'smaller' if r['diff'] < 0 else 'larger'} than in the paper sample")
             + f" (t = {r['diff_t']:.1f}).")
        if lab in small.index and lab in large.index:
            s += (f" By size it is {100 * small.loc[lab, 'coef']:.3f}\\% (t = {small.loc[lab, 't']:.1f}) among "
                  f"small stocks and {100 * large.loc[lab, 'coef']:.3f}\\% (t = {large.loc[lab, 't']:.1f}) among "
                  "large stocks.")
        if lab in ls1.index:
            a = ls1.loc[lab]
            s += (f" The value-weighted long-short portfolio earns a one-week FF3 alpha of "
                  f"{a['all_alpha_pct']:.3f}\\% (t = {a['all_alpha_t']:.1f}); among small stocks, "
                  f"{a['small_alpha_pct']:.3f}\\% (t = {a['small_alpha_t']:.1f}).")
        parts.append(s)
    return " ".join(parts)


# --- exhibits ---------------------------------------------------------------
REGIME_COLORS = [INK, BLUE, ORANGE, AQUA]  # the paper sample is the reference, in ink


def plot_regimes(roll: pd.DataFrame, stats: pd.DataFrame, hz: pd.DataFrame, regs: list[Regime], path: Path):
    lo, hi = roll["date"].min(), roll["date"].max()
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5))

    ax = axes[0]
    _events(ax, lo, hi, label=False)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.plot(roll["date"], 100 * roll["roll"], color=INK2, lw=1.2)
    by_label = stats.set_index("regime")
    for r, color in zip(regs, REGIME_COLORS, strict=False):
        if r.label not in by_label.index:
            continue
        s = by_label.loc[r.label]
        half = SIGNIFICANT * abs(s["coef"] / s["t"])  # 95% band from the Newey-West standard error
        x = [pd.Timestamp(r.start), pd.Timestamp(r.end)]
        ax.fill_between(x, 100 * (s["coef"] - half), 100 * (s["coef"] + half), color=color, alpha=0.15, lw=0)
        ax.plot(x, [100 * s["coef"]] * 2, color=color, lw=2.2)
    ax.set_title("A. Next-week coefficient on mroibvol(w-1), %: rolling one-year mean (grey) and regime means "
                 "with 95% bands", loc="left", fontsize=10, color=INK)
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _style(ax)

    ax = axes[1]
    ax.axhline(0, color=INK2, lw=0.6)
    for r, color in zip(regs, REGIME_COLORS, strict=False):
        h = hz[hz["regime"] == r.label].sort_values("k")
        if h.empty:
            continue
        ax.plot(h["k"], 100 * h["coef"], color=color, lw=2, marker="o", ms=4, label=r.label)
    ax.set_title("B. Coefficient on mroibvol(w-1) for the return k weeks ahead, %, by regime", loc="left",
                 fontsize=10, color=INK)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Weeks ahead (k)", fontsize=8, color=INK2)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    _style(ax)

    fig.text(0.01, 0.01, "Daily Fama-MacBeth coefficients, bid-ask midpoint returns, BJZZ Table III controls.\n"
             "Panel A, dashed lines: odd lots on tape (2013), zero commissions (2019), GME squeeze (2021). "
             "Shaded: tick size pilot.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _tex(df: pd.DataFrame, path: Path, caption: str, label: str, fmt: str = "%.3f", **kw):
    df.to_latex(path, float_format=fmt, na_rep="", caption=caption, label=label, escape=True, multirow=False, **kw)


FM_STATS = {"coef_pct": "Coef. (%)", "t": "t", "diff_t": "t (diff.)"}
LS_COLUMNS = {
    "all_mean_pct": ("All stocks", "Mean (%)"), "all_mean_t": ("All stocks", "t (mean)"),
    "all_alpha_pct": ("All stocks", "Alpha (%)"), "all_alpha_t": ("All stocks", "t (alpha)"),
    "small_alpha_pct": ("Small", "Alpha (%)"), "small_alpha_t": ("Small", "t (alpha)"),
    "big_alpha_pct": ("Large", "Alpha (%)"), "big_alpha_t": ("Large", "t (alpha)"),
}


def fm_table_tex(fm_t: pd.DataFrame) -> pd.DataFrame:
    """Rows: measure and regime. Columns: for each size group, the coefficient (%), its t, and the t of its
    difference from the paper sample."""
    t = fm_t.assign(coef_pct=100 * fm_t["coef"])
    wide = t.pivot_table(index=["oib", "regime"], columns="group", values=list(FM_STATS), sort=False, dropna=False)
    order = [(stat, g) for g in GROUPS.values() for stat in FM_STATS]
    wide = wide[order].swaplevel(axis=1).rename(columns=FM_STATS, level=1)
    return wide.rename_axis(index=["Measure", "Regime"], columns=[None, None])


def long_short_table_tex(ls_t: pd.DataFrame) -> pd.DataFrame:
    """One-week long-short returns and alphas: rows are measure and regime."""
    t = ls_t[ls_t["k"] == 1].set_index(["oib", "regime"])[list(LS_COLUMNS)]
    t.columns = pd.MultiIndex.from_tuples(list(LS_COLUMNS.values()))
    return t.rename_axis(index=["Measure", "Regime"])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fm = pd.read_parquet(OUTPUT_DIR / "oib_fm_daily_coefs.parquet")
    ls = pl.read_parquet(OUTPUT_DIR / "oib_long_short_daily.parquet")
    ffw = ff_windows(load_ff_daily(), market_days(load_crsp_daily()))
    regs = regimes()

    fm_t = fm_by_regime(fm, regs, load_iqr(OUTPUT_DIR / "oib_fm_next_week.csv"))
    hz = horizons_by_regime(fm, regs)
    ls_t = long_short_by_regime(ls, ffw, regs)

    fm_t.to_csv(OUTPUT_DIR / "oib_regimes_fm.csv", index=False)
    hz.to_csv(OUTPUT_DIR / "oib_regimes_horizons.csv", index=False)
    ls_t.to_csv(OUTPUT_DIR / "oib_regimes_long_short.csv", index=False)
    _tex(fm_table_tex(fm_t), OUTPUT_DIR / "oib_regimes_fm.tex",
         "Next-week return predictability of retail order imbalance by regime. Coefficient on mroib(w-1) from "
         "daily Fama-MacBeth regressions with the BJZZ Table III controls and bid-ask returns, in percent, with "
         "its Newey-West t-statistic. ``t (diff.)'' tests equality with the paper sample. Small and large are "
         "the bottom and top size terciles.",
         "tab:oib_regimes_fm", column_format="lp{4.6cm}" + "r" * 9)
    _tex(long_short_table_tex(ls_t), OUTPUT_DIR / "oib_regimes_long_short.tex",
         "One-week value-weighted long-short returns on retail order imbalance quintiles by regime, in percent, "
         "with FF3 alphas for all stocks and for the small and large size terciles (Hansen-Hodrick t-statistics).",
         "tab:oib_regimes_long_short", column_format="lp{4.6cm}" + "r" * 8)

    series = select_series(fm, OIB)
    stats = regime_stats(series, regs)
    plot_regimes(rolling_coef(series), stats, hz, regs, OUTPUT_DIR / "oib_regimes.png")
    text = statement(fm_t, ls_t)
    (OUTPUT_DIR / "oib_regimes_statement.tex").write_text(text + "\n")

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:,.5f}".format):
        print(fm_t)
        print(ls_t[ls_t["k"] == 1][["regime", "oib", "all_mean_pct", "all_mean_t", "all_alpha_pct", "all_alpha_t",
                                    "small_alpha_pct", "small_alpha_t", "big_alpha_pct", "big_alpha_t"]])
    print(text)


if __name__ == "__main__":
    main()
