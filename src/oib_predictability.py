"""Task 3: does retail order imbalance predict returns?

Replicates BJZZ Section II.B (Tables III-VI and Figure 3) for the paper sample
(2010-2015) and repeats every exhibit for the update (2016-2025).

Outputs (OUTPUT_DIR)
--------------------
* oib_fm_next_week.{csv,tex}   Table III: Fama-MacBeth regressions of next-week
                               returns on mroib(w-1) and controls.
* oib_fm_subgroups.{csv,tex}   Table IV: the mroib coefficient within size,
                               price and turnover terciles.
* oib_fm_horizons.{csv,tex}, oib_fm_horizons.png
                               Table V: the mroib coefficient for the return k
                               weeks ahead, k = 1..12 (the decay).
* oib_long_short.{csv,tex}     Table VI: value-weighted quintile long-short
                               returns and FF3 alphas, held 1-12 weeks.
* oib_long_short_timeseries.png
                               Figure 3: one-week Q5 - Q1 return through time.
* oib_fm_daily_coefs.parquet, oib_long_short_daily.parquet
                               The daily coefficient and portfolio series behind
                               the tables, so subperiods (Task 5) need no rerun.

Definitions
-----------
* Week: five market trading days (the CRSP calendar). Every trading day t is a
  formation day, so weeks overlap, as in BJZZ ("overlapping daily frequency").
* mroib(w-1) at t: mean of the stock's daily mroibvol (or mroibtrd) over days
  t-4..t, using the days with identified retail trades.
* Returns: the CRSP return ``ret`` (closing prices) and a bid-ask midpoint
  return, r_mid(t) = (1 + ret(t)) * (q(t)/p(t)) / (q(t-1)/p(t-1)) - 1, with q
  the closing midquote and p the CRSP price. This keeps CRSP's adjustment for
  splits, dividends and delisting and swaps the close for the midquote at both
  ends. Where a midquote is missing, more than MAX_QUOTE_GAP from the close,
  or the previous CRSP row is not the stock's previous trading day, r_mid = ret.
* ret(w+k): the return over days t+5(k-1)+1 .. t+5k, compounded. It needs at
  least one CRSP return in the window (a delisting return counts; afterwards
  the stock earns nothing) and the window must end inside the CRSP sample.
* Controls (BJZZ Table III), all known at t: ret(w-1) over t-4..t (same return
  type as the dependent variable); ret(m-1) and ret(m-7,m-2), compounded CRSP
  returns over calendar months before t's month; lmto, previous-month share
  volume / shares outstanding; lvol, standard deviation of daily returns in
  the previous month (at least MIN_MONTH_DAYS days); size, log firm market cap
  at the previous month-end ($000); lbm, log of book equity over that market
  cap. Book equity (Fama-French, see ``pull_compustat.py``) is from the latest
  fiscal year ending 7-18 months before t's month. Stock-days with a missing
  control are dropped from the regressions.
* Fama-MacBeth: a cross-sectional OLS each formation day (at least MIN_OBS
  stocks); time-series mean of the coefficients with Newey-West (NW_LAGS
  lags) t-statistics, and the mean adjusted R2. Interquartile: the pooled
  25th-75th percentile range of mroib(w-1) in the regression sample, times
  the coefficient, is the "interquartile weekly return difference". Our IQR
  of mroibvol(w-1) is ~0.26 against BJZZ's 1.19, which is far wider than the
  daily IQR in their own Table I (0.52); the paper does not state how the
  weekly measure is scaled. Our raw coefficients are therefore ~4x theirs, and
  the interquartile differences are the comparable numbers.
* Subgroups (Table IV): terciles each month of the stocks in the regression
  sample on previous month-end market cap, previous month-end price, and
  previous-month turnover. Equation (6) is estimated within each tercile.
* Long-short (Table VI): each day, quintiles of all stocks with mroib(w-1);
  value-weighted by the security's market cap at the previous month-end;
  buy-and-hold midquote returns over the next k weeks, Q5 - Q1. Alpha is the
  intercept of the k-week return on the k-week compounded FF3 factors.
  Standard errors are Hansen-Hodrick with 5k lags (Newey-West in the rare case
  the Hansen-Hodrick variance is not positive). Size groups use the
  month's terciles of previous month-end market cap among those stocks.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from build_retail_panel import scan_retail_panel
from oib_descriptives import _style
from pull_crsp_daily import load_crsp_daily
from pull_fama_french import load_ff_daily
from retail_share_exhibits import (
    BLUE,
    GRID,
    INK,
    INK2,
    ORANGE,
    _events,
    write_latex_table,
)
from settings import config
from wrds_utils import as_date

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
START_DATE = as_date(config("START_DATE"))
END_DATE = as_date(config("END_DATE"))
PAPER_END = as_date(config("PAPER_END_DATE"))

WEEK = 5  # trading days
HORIZONS = list(range(1, 13))  # weeks ahead (Table V) / holding weeks (Table VI)
TABLE_HORIZONS = [1, 2, 4, 6, 8, 10, 12]
NW_LAGS = 5
MIN_OBS = 50  # stocks in a daily cross-section
MIN_MONTH_DAYS = 10  # daily returns needed for lvol
MAX_QUOTE_GAP = 0.5  # midquote/price outside [1/1.5, 1.5] is treated as a bad quote
RET_TYPES = {"mid": "Bid-ask return", "crsp": "CRSP return"}
OIBS = ["mroibvol", "mroibtrd"]
CONTROLS = ["ret_m1", "ret_m7_m2", "lmto", "lvol", "size", "lbm"]
ROW_NAMES = {"const": "Intercept", "oib": "Mroib(w-1)", "ret_w1": "Ret(w-1)", "ret_m1": "Ret(m-1)",
             "ret_m7_m2": "Ret(m-7,m-2)", "lmto": "Lmto", "lvol": "Lvol", "size": "Size", "lbm": "Lbm"}
GROUPS = {"size": "lag_me_cap", "price": "lag_me_prc", "turnover": "lmto"}
GROUP_NAMES = {1: "Low", 2: "Medium", 3: "High"}

# --- BJZZ values for comparison -------------------------------------------
BJZZ_T3 = {  # (spec) -> coefficient on mroib(w-1), t-stat, IQR, IQR return diff (%)
    ("mroibvol", "mid"): (0.0009, 15.60, 1.1888, 0.1089),
    ("mroibvol", "crsp"): (0.0010, 16.29, 1.1888, 0.1144),
    ("mroibtrd", "mid"): (0.0008, 12.30, 1.2292, 0.0931),
    ("mroibtrd", "crsp"): (0.0008, 13.20, 1.2292, 0.0997),
}
BJZZ_T4 = {  # (group, tercile, oib) -> coef, t
    ("size", 1, "mroibvol"): (0.0013, 13.90), ("size", 2, "mroibvol"): (0.0007, 9.18),
    ("size", 3, "mroibvol"): (0.0003, 3.68), ("size", 1, "mroibtrd"): (0.0012, 11.58),
    ("size", 2, "mroibtrd"): (0.0004, 5.63), ("size", 3, "mroibtrd"): (0.0002, 2.52),
    ("price", 1, "mroibvol"): (0.0014, 13.34), ("price", 2, "mroibvol"): (0.0007, 10.00),
    ("price", 3, "mroibvol"): (0.0002, 3.23), ("price", 1, "mroibtrd"): (0.0012, 10.34),
    ("price", 2, "mroibtrd"): (0.0005, 7.56), ("price", 3, "mroibtrd"): (0.0002, 2.19),
    ("turnover", 1, "mroibvol"): (0.0011, 15.60), ("turnover", 2, "mroibvol"): (0.0008, 10.21),
    ("turnover", 3, "mroibvol"): (0.0007, 4.98), ("turnover", 1, "mroibtrd"): (0.0011, 14.71),
    ("turnover", 2, "mroibtrd"): (0.0006, 7.05), ("turnover", 3, "mroibtrd"): (0.0004, 2.55),
}
BJZZ_T5 = {  # (oib, ret type, k) -> coef, t
    **{("mroibvol", "mid", k): v for k, v in zip(TABLE_HORIZONS, [
        (0.00092, 15.60), (0.00055, 9.35), (0.00031, 5.56), (0.00022, 3.90), (0.00021, 3.47),
        (0.00010, 1.82), (0.00007, 1.29)], strict=True)},
    **{("mroibtrd", "mid", k): v for k, v in zip(TABLE_HORIZONS, [
        (0.00076, 12.30), (0.00048, 7.89), (0.00026, 4.66), (0.00015, 2.60), (0.00011, 1.75),
        (0.00002, 0.35), (0.00009, 1.52)], strict=True)},
    **{("mroibvol", "crsp", k): v for k, v in zip(TABLE_HORIZONS, [
        (0.00096, 16.29), (0.00058, 9.99), (0.00032, 5.92), (0.00024, 4.18), (0.00021, 3.50),
        (0.00011, 2.04), (0.00008, 1.39)], strict=True)},
    **{("mroibtrd", "crsp", k): v for k, v in zip(TABLE_HORIZONS, [
        (0.00081, 13.20), (0.00052, 8.57), (0.00028, 5.05), (0.00017, 2.93), (0.00011, 1.80),
        (0.00005, 0.81), (0.00010, 1.76)], strict=True)},
}
BJZZ_T6 = {  # (oib, k) -> whole-sample mean %, t, alpha %, t; then small/medium/big alpha %, t
    ("mroibvol", 1): (0.092, 2.66, 0.084, 2.43, 0.403, 9.16, 0.170, 6.24, 0.067, 1.78),
    ("mroibvol", 2): (0.147, 2.45, 0.135, 2.46, 0.669, 9.01, 0.292, 6.81, 0.105, 1.70),
    ("mroibvol", 4): (0.223, 1.89, 0.208, 2.00, 1.124, 10.43, 0.423, 6.36, 0.143, 1.22),
    ("mroibvol", 6): (0.310, 1.72, 0.277, 1.73, 1.399, 13.02, 0.558, 6.07, 0.171, 1.05),
    ("mroibvol", 8): (0.448, 1.92, 0.460, 2.26, 1.709, 17.13, 0.623, 4.18, 0.342, 1.69),
    ("mroibvol", 10): (0.515, 1.99, 0.484, 1.81, 1.704, 11.17, 0.578, 3.87, 0.381, 1.53),
    ("mroibvol", 12): (0.588, 2.09, 0.629, 1.89, 1.857, 7.65, 0.556, 3.20, 0.477, 1.48),
    ("mroibtrd", 1): (0.056, 1.34, 0.061, 1.44, 0.343, 7.04, 0.104, 3.52, 0.055, 1.42),
    ("mroibtrd", 2): (0.137, 1.72, 0.143, 1.89, 0.557, 6.72, 0.194, 4.02, 0.119, 1.61),
    ("mroibtrd", 4): (0.238, 1.61, 0.251, 1.88, 0.880, 6.98, 0.277, 3.75, 0.214, 1.61),
    ("mroibtrd", 6): (0.311, 1.50, 0.350, 1.93, 1.145, 6.25, 0.313, 2.62, 0.304, 1.84),
    ("mroibtrd", 8): (0.427, 1.58, 0.523, 2.26, 1.468, 6.40, 0.353, 1.91, 0.449, 2.19),
    ("mroibtrd", 10): (0.454, 1.41, 0.539, 1.74, 1.442, 5.37, 0.292, 1.56, 0.483, 1.64),
    ("mroibtrd", 12): (0.529, 1.47, 0.667, 1.70, 1.672, 5.30, 0.228, 1.05, 0.567, 1.51),
}


# --- statistics ------------------------------------------------------------
def hac_ols(y: np.ndarray, X: np.ndarray, lags: int, kernel: str = "bartlett") -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and HAC standard errors.

    ``kernel="bartlett"`` is Newey-West (weights 1 - j/(lags+1)); ``"uniform"``
    is Hansen-Hodrick (weight 1 up to ``lags``), which need not be positive
    definite: a non-positive variance comes back as NaN.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float).reshape(len(y), -1)
    T = len(y)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    g = X * (y - X @ beta)[:, None]  # moment contributions
    S = g.T @ g / T
    for j in range(1, min(lags, T - 1) + 1):
        w = 1 - j / (lags + 1) if kernel == "bartlett" else 1.0
        G = g[j:].T @ g[:-j] / T
        S += w * (G + G.T)
    Q = np.linalg.inv(X.T @ X / T)
    var = np.diag(Q @ S @ Q) / T
    se = np.sqrt(np.where(var > 0, var, np.nan))
    return beta, se


def mean_tstat(x, lags: int = NW_LAGS) -> tuple[float, float]:
    """Time-series mean and its Newey-West t-statistic."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b, se = hac_ols(x, np.ones((len(x), 1)), lags)
    return float(b[0]), float(b[0] / se[0])


def fm_daily(df: pl.DataFrame, y: str, xs: list[str], min_obs: int = MIN_OBS) -> pd.DataFrame:
    """Daily cross-sectional OLS of ``y`` on a constant and ``xs``: one row of coefficients per date."""
    d = df.select("date", y, *xs).drop_nulls().filter(pl.all_horizontal(pl.col(y, *xs).is_finite())).sort("date")
    Y = d[y].to_numpy()
    X = np.column_stack([np.ones(d.height), d.select(xs).to_numpy()])
    dates, starts = np.unique(d["date"].to_numpy(), return_index=True)
    ends = np.append(starts[1:], d.height)
    k = X.shape[1]
    rows = []
    for dt, a, b in zip(dates, starts, ends, strict=True):
        n = b - a
        if n < max(min_obs, k + 2):
            continue
        Xd, Yd = X[a:b], Y[a:b]
        beta, *_ = np.linalg.lstsq(Xd, Yd, rcond=None)
        resid = Yd - Xd @ beta
        tss = ((Yd - Yd.mean()) ** 2).sum()
        r2 = 1 - (resid @ resid) / tss if tss > 0 else np.nan
        rows.append((dt, n, 1 - (1 - r2) * (n - 1) / (n - k), *beta))
    return pd.DataFrame(rows, columns=["date", "n", "adj_r2", "const", *xs])


def fm_summary(coefs: pd.DataFrame, xs: list[str], lags: int = NW_LAGS) -> dict:
    out = {"days": len(coefs), "avg_n": coefs["n"].mean(), "adj_r2": coefs["adj_r2"].mean()}
    for x in ["const", *xs]:
        out[f"{x}_coef"], out[f"{x}_t"] = mean_tstat(coefs[x], lags)
    return out


# --- data ------------------------------------------------------------------
def market_days(crsp: pl.LazyFrame) -> pl.DataFrame:
    """CRSP trading calendar: ``date`` -> ``day`` (0, 1, 2, ...)."""
    return (crsp.select("date").unique().sort("date").with_row_index("day").collect()
            .with_columns(pl.col("day").cast(pl.Int64)))


def daily_returns(crsp: pl.LazyFrame, days: pl.DataFrame) -> pl.DataFrame:
    """Per stock-day: CRSP and midquote returns and their running log sums.

    ``L_crsp``/``L_mid`` are cumulative log(1 + r) and ``n`` the cumulative count
    of returns, so a window's compounded return is exp(L(hi) - L(lo)) - 1.
    """
    p = pl.col("prc").abs()
    q = pl.when((pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid"))).then((pl.col("bid") + pl.col("ask")) / 2)
    ratio = q / p
    ok = ratio.is_between(1 / (1 + MAX_QUOTE_GAP), 1 + MAX_QUOTE_GAP)
    ret = pl.col("ret").clip(lower_bound=-0.9999)
    return (
        crsp.select("permno", "date", "ret", "prc", "bid", "ask", "prevdt")
        .join(days.lazy(), on="date")
        .sort("permno", "date")
        .with_columns(ratio=pl.when(ok).then(ratio), prev_date=pl.col("date").shift(1).over("permno"))
        .with_columns(
            ret_mid=pl.when(pl.col("ratio").is_not_null() & pl.col("ratio").shift(1).over("permno").is_not_null()
                            & (pl.col("prevdt") == pl.col("prev_date")))
            .then((1 + ret) * pl.col("ratio") / pl.col("ratio").shift(1).over("permno") - 1)
            .otherwise(ret)
        )
        .with_columns(
            L_crsp=ret.log1p().fill_null(0).cum_sum().over("permno"),
            L_mid=pl.col("ret_mid").clip(lower_bound=-0.9999).log1p().fill_null(0).cum_sum().over("permno"),
            n=pl.col("ret").is_not_null().cast(pl.Int32).cum_sum().over("permno"),
        )
        .select("permno", "day", "L_crsp", "L_mid", "n")
        .collect()
    )


def asof_values(left: pl.DataFrame, right: pl.DataFrame, offset: int, cols: list[str]) -> pl.DataFrame:
    """``cols`` from the stock's last ``right`` row on or before market day ``day + offset``.

    ``left`` must be sorted by (permno, day); the result is row-aligned with it.
    Running sums are zero before the stock's first row.
    """
    lk = left.select("permno", (pl.col("day") + offset).alias("_d"))
    rk = right.select("permno", pl.col("day").alias("_d"), *cols).sort("permno", "_d")
    j = lk.join_asof(rk, on="_d", by="permno", strategy="backward", check_sortedness=False)
    return j.select(pl.col(c).fill_null(0) for c in cols)


def window_returns(left: pl.DataFrame, daily: pl.DataFrame, bounds: list[tuple[int, int]],
                   last_day: int) -> pl.DataFrame:
    """Compounded CRSP and midquote returns over (day + lo, day + hi] for each (lo, hi).

    Columns ``crsp_{lo}_{hi}`` and ``mid_{lo}_{hi}``; null without a return in the
    window or when the window ends after ``last_day``.
    """
    offsets = sorted({o for b in bounds for o in b})
    cols = ["L_crsp", "L_mid", "n"]
    at = pl.concat([asof_values(left, daily, o, cols).rename({c: f"{c}@{o}" for c in cols}) for o in offsets],
                   how="horizontal").with_columns(day=left["day"])
    exprs = []
    for lo, hi in bounds:
        ok = ((pl.col(f"n@{hi}") - pl.col(f"n@{lo}")) > 0) & ((pl.col("day") + hi) <= last_day)
        for r in RET_TYPES:
            v = (pl.col(f"L_{r}@{hi}") - pl.col(f"L_{r}@{lo}")).exp() - 1
            exprs.append(pl.when(ok).then(v).alias(f"{r}_{lo}_{hi}"))
    return at.select(exprs)


def monthly_controls(crsp: pl.LazyFrame) -> pl.DataFrame:
    """Controls keyed to the month they are used in (the month after they are measured)."""
    m = (
        crsp.with_columns(month=pl.col("date").dt.truncate("1mo"))
        .sort("permno", "date")
        .group_by("permno", "month")
        .agg(
            ret_m=(pl.col("ret").clip(lower_bound=-0.9999).log1p().sum()).exp() - 1,
            nret=pl.col("ret").is_not_null().sum(),
            sd=pl.col("ret").std(),
            vol=pl.col("vol_crsp").sum(),
            shrout=pl.col("shrout").drop_nulls().last(),
            me_sec=pl.col("cap").drop_nulls().last(),
        )
        .with_columns(
            lmto=pl.when(pl.col("shrout") > 0).then(pl.col("vol") / (pl.col("shrout") * 1000)),
            lvol=pl.when(pl.col("nret") >= MIN_MONTH_DAYS).then(pl.col("sd")),
            logr=pl.when(pl.col("nret") > 0).then(pl.col("ret_m").log1p()),
        )
        .collect()
    )
    # The row for usage month u carries month u-1 values and the log returns of months u-7..u-2.
    rows = m.select("permno", use=pl.col("month").dt.offset_by("1mo"), ret_m1=pl.col("ret_m"),
                    lmto="lmto", lvol="lvol", lag_me_sec="me_sec")
    for k in range(2, 8):
        lag = m.select("permno", use=pl.col("month").dt.offset_by(f"{k}mo"), **{f"lr{k}": pl.col("logr")})
        rows = rows.join(lag, on=["permno", "use"], how="left")
    mom = pl.sum_horizontal([pl.col(f"lr{k}") for k in range(2, 8)])
    complete = pl.all_horizontal([pl.col(f"lr{k}").is_not_null() for k in range(2, 8)])
    return rows.select(
        "permno", month=pl.col("use"), ret_m1="ret_m1",
        ret_m7_m2=pl.when(complete).then(mom.exp() - 1), lmto="lmto", lvol="lvol", lag_me_sec="lag_me_sec",
    )


def book_equity(funda: pl.DataFrame, link: pl.DataFrame) -> pl.DataFrame:
    """Book equity ($ millions) by (permno, month) for the months it is used in.

    A fiscal year ending in month M is used in months M+7 .. M+18, the latest
    fiscal year winning; the CCM link must be active at the start of the month.
    """
    be = (
        funda.with_columns(
            be=pl.coalesce("seq", pl.col("ceq") + pl.col("pstk"), pl.col("at") - pl.col("lt"))
            + pl.col("txditc").fill_null(0) - pl.coalesce("pstkrv", "pstkl", "pstk", pl.lit(0.0)),
            first=pl.col("datadate").dt.truncate("1mo").dt.offset_by("7mo"),
        )
        .filter(pl.col("be") > 0)
        .with_columns(month=pl.date_ranges("first", pl.col("first").dt.offset_by("11mo"), interval="1mo"))
        .explode("month")
        .sort("datadate")
        .group_by("gvkey", "month")
        .agg(pl.col("be").last(), pl.col("datadate").last())
    )
    return (
        be.join(link, on="gvkey")
        .filter(pl.col("month").is_between(pl.col("linkdt"), pl.col("linkenddt")))
        .sort("permno", "month", pl.col("linkprim") != "P", pl.col("datadate"), descending=[False, False, False, True])
        .unique(subset=["permno", "month"], keep="first", maintain_order=True)
        .select("permno", "month", "be")
    )


def _terciles(df: pl.DataFrame, col: str, by: list[str]) -> pl.DataFrame:
    """Terciles (1-3) of ``col`` over unique (permno, month) within ``by``; keyed (permno, month)."""
    u = df.select("permno", "month", *[b for b in by if b != "month"], col).unique(["permno", "month"])
    u = u.filter(pl.col(col).is_not_null())
    r = pl.col(col).rank("ordinal").over(by)
    n = pl.len().over(by)
    return u.select("permno", "month", ((r - 1) * 3 // n + 1).cast(pl.Int8).alias(f"{col}_t"))


def build_sample(lo, hi, crsp: pl.LazyFrame, days: pl.DataFrame, daily: pl.DataFrame,
                 monthly: pl.DataFrame, be: pl.DataFrame) -> pl.DataFrame:
    """Formation stock-days in [lo, hi] with the signals, controls and forward returns."""
    lo, hi = as_date(lo), as_date(hi)
    last_day = days["day"].max()
    panel = (
        scan_retail_panel()
        .select("permno", "date", "mroibvol", "mroibtrd", "lag_me_cap", "lag_me_prc")
        .join(days.lazy(), on="date")
        .filter(pl.col("date").is_between(lo - timedelta(days=21), hi))  # trailing week needs 5 days before lo
        .sort("permno", "day")
        .with_columns(
            [pl.col(v).fill_null(0).cum_sum().over("permno").alias(f"S_{v}") for v in OIBS]
            + [pl.col(v).is_not_null().cast(pl.Int32).cum_sum().over("permno").alias(f"C_{v}") for v in OIBS]
        )
        .collect()
    )
    form = panel.filter(pl.col("date").is_between(lo, hi))
    prev = asof_values(form, panel, -WEEK, [f"{p}_{v}" for p in ("S", "C") for v in OIBS])
    sig = [
        pl.when((pl.col(f"C_{v}") - prev[f"C_{v}"]) > 0)
        .then((pl.col(f"S_{v}") - prev[f"S_{v}"]) / (pl.col(f"C_{v}") - prev[f"C_{v}"])).alias(f"{v}_w")
        for v in OIBS
    ]
    form = form.with_columns(sig).drop(pl.selectors.starts_with("S_", "C_"), "mroibvol", "mroibtrd")
    form = form.filter(pl.any_horizontal(pl.col(f"{v}_w").is_not_null() for v in OIBS))

    bounds = [(-WEEK, 0)] + [(WEEK * (k - 1), WEEK * k) for k in HORIZONS] + [(0, WEEK * k) for k in HORIZONS[1:]]
    rets = window_returns(form, daily, bounds, last_day)
    ren = {f"{r}_{-WEEK}_0": f"ret_w1_{r}" for r in RET_TYPES}
    ren |= {f"{r}_{WEEK * (k - 1)}_{WEEK * k}": f"fret_{r}_{k}" for r in RET_TYPES for k in HORIZONS}
    ren |= {f"mid_0_{WEEK * k}": f"hold_{k}" for k in HORIZONS[1:]}  # hold_1 is fret_mid_1
    rets = rets.rename(ren).select(*ren.values())
    form = pl.concat([form, rets], how="horizontal")

    form = (
        form.with_columns(month=pl.col("date").dt.truncate("1mo"))
        .join(monthly, on=["permno", "month"], how="left")
        .join(be, on=["permno", "month"], how="left")
        .with_columns(
            size=pl.when(pl.col("lag_me_cap") > 0).then(pl.col("lag_me_cap").log()),
            lbm=pl.when(pl.col("lag_me_cap") > 0).then((pl.col("be") * 1000 / pl.col("lag_me_cap")).log()),
        )
    )
    return form


def regression_sample(form: pl.DataFrame) -> pl.DataFrame:
    """Stock-days with every control, plus monthly size/price/turnover terciles among them."""
    reg = form.drop_nulls(CONTROLS)
    for name, col in GROUPS.items():
        reg = reg.join(_terciles(reg, col, ["month"]), on=["permno", "month"], how="left").rename(
            {f"{col}_t": f"{name}_t"})
    return reg


def _xs(oib: str, r: str) -> list[str]:
    return [f"{oib}_w", f"ret_w1_{r}", *CONTROLS]


def _row_name(x: str) -> str:
    if x.endswith("_w") and x[:-2] in OIBS:
        return "oib"
    return "ret_w1" if x.startswith("ret_w1") else x


def run_fm(reg: pl.DataFrame, period: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tables III, IV, V for one period, plus the daily coefficient series."""
    t3, t4, t5, daily = [], [], [], []
    for oib in OIBS:
        sig = f"{oib}_w"
        for r in RET_TYPES:
            xs = _xs(oib, r)
            for k in HORIZONS:
                c = fm_daily(reg, f"fret_{r}_{k}", xs)
                s = fm_summary(c, xs)
                daily.append(c[["date", "n", sig]].rename(columns={sig: "coef"}).assign(
                    period=period, oib=oib, ret=r, k=k, group="all", tercile=0))
                bj = BJZZ_T5.get((oib, r, k), (np.nan, np.nan))
                t5.append({"period": period, "oib": oib, "ret": r, "k": k, "coef": s[f"{sig}_coef"],
                           "t": s[f"{sig}_t"], "days": s["days"], "BJZZ coef": bj[0], "BJZZ t": bj[1]})
                if k == 1:
                    iqr = reg.select(pl.col(sig).quantile(0.75, "linear") - pl.col(sig).quantile(0.25, "linear")
                                     ).item()
                    bj = BJZZ_T3[(oib, r)]
                    row = {"period": period, "oib": oib, "ret": r, "days": s["days"], "avg_n": s["avg_n"],
                           "adj_r2": s["adj_r2"], "iqr": iqr, "iqr_ret_diff_pct": 100 * iqr * s[f"{sig}_coef"],
                           "BJZZ coef": bj[0], "BJZZ t": bj[1], "BJZZ iqr": bj[2], "BJZZ iqr_ret_diff_pct": bj[3]}
                    for x in ["const", *xs]:
                        row[f"{_row_name(x)}_coef"] = s[f"{x}_coef"]
                        row[f"{_row_name(x)}_t"] = s[f"{x}_t"]
                    t3.append(row)
        xs = _xs(oib, "mid")
        for g in GROUPS:
            for t in (1, 2, 3):
                sub = reg.filter(pl.col(f"{g}_t") == t)
                c = fm_daily(sub, "fret_mid_1", xs)
                s = fm_summary(c, xs)
                daily.append(c[["date", "n", sig]].rename(columns={sig: "coef"}).assign(
                    period=period, oib=oib, ret="mid", k=1, group=g, tercile=t))
                iqr = sub.select(pl.col(sig).quantile(0.75, "linear") - pl.col(sig).quantile(0.25, "linear")).item()
                bj = BJZZ_T4[(g, t, oib)]
                t4.append({"period": period, "group": g, "tercile": GROUP_NAMES[t], "oib": oib,
                           "coef": s[f"{sig}_coef"], "t": s[f"{sig}_t"], "iqr": iqr,
                           "iqr_ret_diff_pct": 100 * iqr * s[f"{sig}_coef"], "avg_n": s["avg_n"],
                           "BJZZ coef": bj[0], "BJZZ t": bj[1]})
    return pd.DataFrame(t3), pd.DataFrame(t4), pd.DataFrame(t5), pd.concat(daily, ignore_index=True)


# --- portfolios ------------------------------------------------------------
def quintile(col: str, by: list[str]) -> pl.Expr:
    r = pl.col(col).rank("ordinal").over(by)
    n = pl.col(col).count().over(by)
    return pl.when(pl.col(col).is_not_null()).then(((r - 1) * 5 // n + 1).cast(pl.Int8))


def long_short_daily(form: pl.DataFrame, oib: str) -> pl.DataFrame:
    """Daily Q5 - Q1 value-weighted buy-and-hold returns for each holding period, overall and by size tercile.

    ``size_t`` is 0 for all stocks and 1-3 for the size terciles.
    """
    sig = f"{oib}_w"
    hold = [f"hold_{k}" if k > 1 else "fret_mid_1" for k in HORIZONS]
    d = form.select("date", "permno", "month", sig, "lag_me_sec", "lag_me_cap", *hold).filter(
        pl.col(sig).is_not_null() & (pl.col("lag_me_sec") > 0))
    size_t = _terciles(d, "lag_me_cap", ["month"]).rename({"lag_me_cap_t": "size_t"})
    d = d.join(size_t, on=["permno", "month"], how="left")
    out = []
    for group, by in [("all", ["date"]), ("size", ["date", "size_t"])]:
        g = d if group == "all" else d.filter(pl.col("size_t").is_not_null())
        g = g.with_columns(q=quintile(sig, by)).filter(pl.col("q").is_in([1, 5]))
        aggs = [((pl.col(h) * pl.col("lag_me_sec")).sum() / pl.col("lag_me_sec").filter(pl.col(h).is_not_null()).sum()
                 ).alias(f"r{k}") for k, h in zip(HORIZONS, hold, strict=True)]
        p = g.group_by(*by, "q").agg(aggs)
        wide = p.filter(pl.col("q") == 5).join(p.filter(pl.col("q") == 1), on=by, suffix="_q1")
        wide = wide.select(*by, *[(pl.col(f"r{k}") - pl.col(f"r{k}_q1")).alias(f"ls{k}") for k in HORIZONS])
        if group == "all":
            wide = wide.with_columns(size_t=pl.lit(0, dtype=pl.Int8))
        out.append(wide.with_columns(oib=pl.lit(oib)).select("date", "oib", "size_t", *[f"ls{k}" for k in HORIZONS]))
    return pl.concat(out).sort("oib", "size_t", "date")


def ff_windows(ff: pl.DataFrame, days: pl.DataFrame) -> pl.DataFrame:
    """Compounded FF3 factors over (t, t + 5k] for each market day t."""
    f = days.join(ff, on="date", how="left").sort("day")
    cum = f.select("date", "day", *[pl.col(c).fill_null(0).log1p().cum_sum().alias(c) for c in ("mktrf", "smb", "hml")])
    arr = {c: cum[c].to_numpy() for c in ("mktrf", "smb", "hml")}
    n = cum.height
    out = {"date": cum["date"]}
    for k in HORIZONS:
        h = WEEK * k
        for c, a in arr.items():
            v = np.full(n, np.nan)
            v[: n - h] = np.exp(a[h:] - a[: n - h]) - 1
            out[f"{c}_{k}"] = v
    return pl.DataFrame(out).fill_nan(None)  # windows past the last day


def long_short_table(ls: pl.DataFrame, ffw: pl.DataFrame, period: str) -> pd.DataFrame:
    d = ls.join(ffw, on="date", how="left")
    rows = []
    for oib in OIBS:
        for k in HORIZONS:
            lags = WEEK * k
            row = {"period": period, "oib": oib, "k": k}
            for t, name in [(0, "all"), (1, "small"), (2, "medium"), (3, "big")]:
                s = d.filter((pl.col("oib") == oib) & (pl.col("size_t") == t)).drop_nulls(
                    [f"ls{k}", f"mktrf_{k}", f"smb_{k}", f"hml_{k}"])
                y = s[f"ls{k}"].to_numpy()
                X1 = np.ones((len(y), 1))
                X3 = np.column_stack([X1, s.select(f"mktrf_{k}", f"smb_{k}", f"hml_{k}").to_numpy()])
                for X, label in [(X1, "mean"), (X3, "alpha")]:
                    if label == "mean" and name != "all":
                        continue
                    b, se = hac_ols(y, X, lags, kernel="uniform")
                    if not np.isfinite(se[0]):
                        b, se = hac_ols(y, X, lags, kernel="bartlett")
                    row[f"{name}_{label}_pct"] = 100 * b[0]
                    row[f"{name}_{label}_t"] = b[0] / se[0]
            row["days"] = int(d.filter((pl.col("oib") == oib) & (pl.col("size_t") == 0))[f"ls{k}"].is_not_null().sum())
            bj = BJZZ_T6.get((oib, k))
            if bj:
                row.update(dict(zip(["BJZZ all_mean_pct", "BJZZ all_mean_t", "BJZZ all_alpha_pct", "BJZZ all_alpha_t",
                                     "BJZZ small_alpha_pct", "BJZZ small_alpha_t", "BJZZ medium_alpha_pct",
                                     "BJZZ medium_alpha_t", "BJZZ big_alpha_pct", "BJZZ big_alpha_t"], bj, strict=True)))
            rows.append(row)
    return pd.DataFrame(rows)


# --- exhibits --------------------------------------------------------------
def _tex(df: pd.DataFrame, path: Path, caption: str, label: str, fmt: str = "%.4f", **kw):
    write_latex_table(df, path, caption, label, float_format=fmt, **kw)


def table3_tex(t3: pd.DataFrame) -> pd.DataFrame:
    rows = list(ROW_NAMES)
    cols = {}
    for _, r in t3.iterrows():
        key = (r["period"], f"{r['oib'].capitalize()}, {RET_TYPES[r['ret']]}")
        vals = {}
        for x in rows:
            vals[(ROW_NAMES[x], "Coef.")] = r[f"{x}_coef"]
            vals[(ROW_NAMES[x], "t")] = r[f"{x}_t"]
        vals[("Adj. R2 (%)", "Coef.")] = 100 * r["adj_r2"]
        vals[("Interquartile", "Coef.")] = r["iqr"]
        vals[("IQ weekly return diff (%)", "Coef.")] = r["iqr_ret_diff_pct"]
        vals[("BJZZ Mroib(w-1)", "Coef.")] = r["BJZZ coef"]
        vals[("BJZZ Mroib(w-1)", "t")] = r["BJZZ t"]
        vals[("BJZZ IQ weekly return diff (%)", "Coef.")] = r["BJZZ iqr_ret_diff_pct"]
        cols[key] = vals
    out = pd.DataFrame(cols)
    out.index = pd.MultiIndex.from_tuples(out.index)
    return out


def plot_horizons(t5: pd.DataFrame, t3: pd.DataFrame, path: Path):
    """Interquartile return difference coef x IQR by horizon: comparable to BJZZ despite the scale of mroib(w-1)."""
    iqr = t3[t3["ret"] == "mid"].set_index(["period", "oib"])["iqr"]
    bj_iqr = {oib: BJZZ_T3[(oib, "mid")][2] for oib in OIBS}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    colors = dict(zip(sorted(t5["period"].unique()), [BLUE, ORANGE], strict=False))
    for ax, oib in zip(axes, OIBS, strict=True):
        g5 = t5[(t5["oib"] == oib) & (t5["ret"] == "mid")]
        for i, (period, g) in enumerate(g5.groupby("period")):
            scale = 1e4 * iqr[(period, oib)]
            x = g["k"] + (i - 0.5) * 0.18
            ax.errorbar(x, scale * g["coef"], yerr=1.96 * scale * g["coef"] / g["t"], fmt="o-", ms=4, lw=1.2,
                        capsize=2, color=colors[period], label=period)
        bj = g5.drop_duplicates("k").dropna(subset=["BJZZ coef"])
        ax.plot(bj["k"], 1e4 * bj_iqr[oib] * bj["BJZZ coef"], "x", color=INK, ms=6, label="BJZZ Table V")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"{oib}: interquartile difference in ret(w+k)", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Weeks ahead k", fontsize=8, color=INK2)
        ax.set_xticks(HORIZONS)
        _style(ax)
    axes[0].set_ylabel("Basis points per week (bid-ask return)", fontsize=8, color=INK2)
    axes[0].legend(fontsize=8, frameon=False)
    fig.text(0.01, 0.01, "Fama-MacBeth coefficient on mroib(w) times its interquartile range, with 95% Newey-West "
             "(5 lags) intervals. BJZZ: their coefficient times their interquartile range (Table III).",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_long_short(ls: pl.DataFrame, path: Path):
    d = ls.filter((pl.col("oib") == "mroibvol") & (pl.col("size_t") == 0)).select("date", "ls1").drop_nulls()
    d = d.to_pandas().set_index("date")
    d.index = pd.to_datetime(d.index)
    lo, hi = d.index.min(), d.index.max()
    fig, ax = plt.subplots(figsize=(11, 4))
    _events(ax, lo, hi, label=False)
    ax.axvline(pd.Timestamp(PAPER_END), color=INK, lw=0.8)
    ax.bar(d.index, 100 * d["ls1"], width=1.0, color=BLUE, alpha=0.45, lw=0, label="Daily formation")
    ax.plot(d.index, 100 * d["ls1"].rolling(63).mean(), color=ORANGE, lw=1.4, label="63-day moving average")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Q5 - Q1 one-week return (%)", fontsize=8, color=INK2)
    ax.set_title("Long-short return on previous-week mroibvol (value-weighted, bid-ask returns)", loc="left",
                 fontsize=10, color=INK)
    lim = np.nanpercentile(np.abs(100 * d["ls1"]), 99.5)
    ax.set_ylim(-lim, lim)
    _style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.text(0.01, 0.01, "Solid line: end of the BJZZ sample (2015). Dashed: odd lots on tape, zero commissions, "
             "GME squeeze. Shaded: tick size pilot. Y axis clipped at the 99.5th percentile.", fontsize=7.5,
             color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def periods(end) -> list[tuple[str, object, object]]:
    start = START_DATE
    return [(f"{start.year}-{PAPER_END.year}", start, PAPER_END),
            (f"{PAPER_END.year + 1}-{as_date(end).year}", PAPER_END + timedelta(days=1), as_date(end))]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    crsp = load_crsp_daily()
    days = market_days(crsp)
    daily = daily_returns(crsp, days)
    monthly = monthly_controls(crsp)
    be = book_equity(pl.read_parquet(DATA_DIR / "comp_funda.parquet"), pl.read_parquet(DATA_DIR / "ccm_link.parquet"))
    ffw = ff_windows(load_ff_daily(), days)
    end = scan_retail_panel().select(pl.col("date").max()).collect().item()

    t3s, t4s, t5s, fm_days, t6s, ls_days = [], [], [], [], [], []
    for period, lo, hi in periods(end):
        form = build_sample(lo, hi, crsp, days, daily, monthly, be)
        reg = regression_sample(form)
        print(f"{period}: {form.height:,} formation stock-days, {reg.height:,} with all controls", flush=True)
        t3, t4, t5, c = run_fm(reg, period)
        t3s.append(t3), t4s.append(t4), t5s.append(t5), fm_days.append(c)
        ls = pl.concat([long_short_daily(form, oib) for oib in OIBS]).with_columns(period=pl.lit(period))
        t6s.append(long_short_table(ls, ffw, period))
        ls_days.append(ls)
        del form, reg

    t3, t4, t5, t6 = (pd.concat(x, ignore_index=True) for x in (t3s, t4s, t5s, t6s))
    fm = pd.concat(fm_days, ignore_index=True)
    ls = pl.concat(ls_days)
    fm.to_parquet(OUTPUT_DIR / "oib_fm_daily_coefs.parquet", index=False)
    ls.write_parquet(OUTPUT_DIR / "oib_long_short_daily.parquet")

    t3.to_csv(OUTPUT_DIR / "oib_fm_next_week.csv", index=False)
    _tex(table3_tex(t3), OUTPUT_DIR / "oib_fm_next_week.tex",
         "Predicting next-week returns with retail order imbalance (BJZZ Table III)", "tab:oib_fm_next_week")
    t4.to_csv(OUTPUT_DIR / "oib_fm_subgroups.csv", index=False)
    _tex(t4.pivot_table(index=["group", "tercile"], columns=["period", "oib"],
                        values=["coef", "t", "iqr_ret_diff_pct"], sort=False),
         OUTPUT_DIR / "oib_fm_subgroups.tex",
         "Return predictability within size, price and turnover terciles (BJZZ Table IV)", "tab:oib_fm_subgroups")
    t5.to_csv(OUTPUT_DIR / "oib_fm_horizons.csv", index=False)
    _tex(t5[t5["k"].isin(TABLE_HORIZONS)].pivot_table(index="k", columns=["ret", "period", "oib"],
                                                      values=["coef", "t"], sort=False),
         OUTPUT_DIR / "oib_fm_horizons.tex", "Predicting returns k weeks ahead (BJZZ Table V)", "tab:oib_fm_horizons",
         fmt="%.5f")
    plot_horizons(t5, t3, OUTPUT_DIR / "oib_fm_horizons.png")
    t6.to_csv(OUTPUT_DIR / "oib_long_short.csv", index=False)
    keep = [c for c in t6.columns if c.startswith(("all_", "small_", "medium_", "big_"))]
    _tex(t6[t6["k"].isin(TABLE_HORIZONS)].set_index(["oib", "period", "k"])[keep],
         OUTPUT_DIR / "oib_long_short.tex",
         "Long-short returns on retail order imbalance quintiles, % (BJZZ Table VI)", "tab:oib_long_short",
         fmt="%.3f")
    plot_long_short(ls, OUTPUT_DIR / "oib_long_short_timeseries.png")

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:,.5f}".format):
        print(t3[["period", "oib", "ret", "oib_coef", "oib_t", "BJZZ coef", "BJZZ t", "adj_r2", "iqr",
                  "iqr_ret_diff_pct", "avg_n"]])
        print(t4[["period", "group", "tercile", "oib", "coef", "t", "BJZZ coef", "BJZZ t"]])
        print(t5[t5["k"].isin(TABLE_HORIZONS)][["period", "oib", "ret", "k", "coef", "t", "BJZZ coef", "BJZZ t"]])
        print(t6[t6["k"].isin(TABLE_HORIZONS)][["period", "oib", "k", "all_mean_pct", "all_mean_t", "all_alpha_pct",
                                                "all_alpha_t", "small_alpha_pct", "small_alpha_t", "big_alpha_pct",
                                                "big_alpha_t"]])


if __name__ == "__main__":
    main()
