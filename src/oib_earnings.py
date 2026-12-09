"""Task 4: retail order imbalance around earnings announcements.

BJZZ's own evidence is Table XI Panel H (the next-week Fama-MacBeth regression
with an announcement-day interaction) and Appendix Table AVIII (whether
imbalance predicts the sign of the earnings surprise, after Kelley and Tetlock
2013). This module replicates both and adds an event study: imbalance in event
time, and its relation to the announcement return and the drift after it.
Every exhibit is produced for 2010-2015 and 2016-2025.

Outputs (OUTPUT_DIR)
--------------------
* ea_sample.csv                 Announcements per period, linked and with a
                                surprise; agreement with Compustat rdq.
* ea_event_time.{csv,png}       Mean mroibvol and abnormal retail volume share
                                on days -10..+10, by sign of the surprise.
* ea_car_sorts.{csv,tex}        CAR[0,1] and CAR[2,20] by quintile of
                                pre-announcement imbalance mroib[-5,-1].
* ea_regressions.{csv,tex}      Quarterly Fama-MacBeth regressions: CAR[0,1]
                                and the surprise sign (logit) on mroib[-5,-1];
                                CAR[2,20] on mroib[0,1].
* ea_fm_eventday.{csv,tex}      BJZZ Table XI Panel H.

Definitions
-----------
* Announcements: I/B/E/S quarterly EPS (US firms), linked to PERMNO with the
  WRDS I/B/E/S-CRSP link (score <= 2, valid on the announcement date). Day 0 is
  the announcement date, or the next trading day for announcements at or after
  16:00 ET. One announcement per stock-day; the stock must be in the retail
  panel (price >= $1 screen) on day -1.
* Surprise: actual EPS minus the median forecast in the latest I/B/E/S summary
  (fpi = 6, same fiscal period) dated before the announcement and at most
  MAX_CONSENSUS_AGE days old. PosFE = 1 if positive, 0 if negative (ties
  dropped). SUE = surprise / price at the previous month-end, winsorized at
  1% and 99% within each period.
* Abnormal return: CRSP return minus the market return (FF mktrf + rf).
  CAR[a,b] sums it over trading days a..b, and needs every day's return.
* mroib[a,b]: mean daily mroibvol (or mroibtrd) over event days a..b, using
  days with identified retail trades.
* Abnormal retail share on day tau: the stock's retail volume share on tau
  minus its mean over days -40..-11, in percentage points (a difference, as
  a ratio explodes for stocks with almost no retail volume in the baseline).
* Regressions are estimated per calendar quarter of day 0 (OLS, or logit for
  PosFE), and the coefficients averaged across quarters with Newey-West (1 lag)
  t-statistics. Controls: CAR[-5,-1], ret(m-1), ret(m-7,m-2), size, lbm (as in
  Task 3, from the month of day 0).
* Sorts: quintiles of mroib[-5,-1] within each quarter; equal-weighted mean
  CAR per quintile and quarter; Q5 - Q1 averaged across quarters.
* Panel H: the Task 3 next-week regression (bid-ask return) adding eventday (1
  if formation day t is an announcement day 0) and mroib(w-1) x eventday. The
  interaction is only identified on days with announcements, so the daily
  cross-sections are restricted to days with at least MIN_EVENTS_PER_DAY
  announcing stocks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import statsmodels.api as sm

from build_retail_panel import scan_retail_panel
from oib_descriptives import _style
from oib_predictability import (
    OIBS,
    _tex,
    _xs,
    book_equity,
    build_sample,
    daily_returns,
    fm_daily,
    fm_summary,
    market_days,
    mean_tstat,
    monthly_controls,
    periods,
    quintile,
    regression_sample,
)
from pull_crsp_daily import load_crsp_daily
from pull_fama_french import load_ff_daily
from retail_share_exhibits import BLUE, INK, INK2, ORANGE
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))

MAX_LINK_SCORE = 2
AFTER_CLOSE = "16:00:00"
MAX_CONSENSUS_AGE = 90  # days
EVENT_DAYS = range(-10, 11)
BASE = (-40, -11)  # baseline window for abnormal retail share
WINDOW = (-40, 20)  # event days loaded per announcement
MIN_EVENTS_PER_DAY = 20
QUARTER_NW_LAGS = 1
SURPRISE_NAMES = {-1: "Negative surprise", 0: "Zero surprise", 1: "Positive surprise"}
EA_CONTROLS = ["car_m5_m1", "ret_m1", "ret_m7_m2", "size", "lbm"]

# BJZZ Table XI Panel H: (oib) -> mroib coef, t, mroib x eventday coef, t
BJZZ_PANEL_H = {"mroibvol": (0.0003, 8.16, 0.0003, 1.47), "mroibtrd": (0.0004, 11.98, 0.0002, 1.31)}
# BJZZ Appendix Table AVIII (logit of PosFE on mroibvol[0]): (window) -> coef, t
BJZZ_AVIII = {"PosFE[1]": (0.121, 2.81), "PosFE[1,3]": (0.043, 1.39), "PosFE[1,5]": (0.035, 1.30),
              "PosFE[6,20]": (0.007, 0.38)}


# --- events ----------------------------------------------------------------
def link_ibes(actuals: pl.DataFrame, link: pl.DataFrame) -> pl.DataFrame:
    """Attach a PERMNO to each I/B/E/S announcement (best-scored link valid on the date)."""
    good = link.filter(pl.col("permno").is_not_null() & (pl.col("score") <= MAX_LINK_SCORE))
    return (
        actuals.join(good, on="ticker")
        .filter(pl.col("anndats").is_between(pl.col("sdate"), pl.col("edate")))
        .sort("ticker", "anndats", "pends", "score")
        .unique(subset=["ticker", "pends", "anndats"], keep="first", maintain_order=True)
        .drop("sdate", "edate", "score")
    )


def event_day(ann: pl.DataFrame, days: pl.DataFrame) -> pl.DataFrame:
    """Day 0: the first trading day on or after the announcement date (after the day, if after the close)."""
    after = pl.col("anntims").fill_null("00:00:00") >= AFTER_CLOSE
    d = ann.with_columns(_d=pl.when(after).then(pl.col("anndats").dt.offset_by("1d")).otherwise("anndats")).sort("_d")
    d = d.join_asof(days.select(date0="date", day0="day").sort("date0"), left_on="_d", right_on="date0",
                    strategy="forward")
    return d.drop("_d")


def attach_surprise(ann: pl.DataFrame, consensus: pl.DataFrame) -> pl.DataFrame:
    """Median forecast from the latest summary before the announcement for the same fiscal period."""
    c = consensus.select("ticker", pends="fpedats", statpers="statpers", medest="medest", numest="numest")
    c = c.filter(pl.col("medest").is_not_null()).sort("statpers")
    a = ann.with_columns(_before=pl.col("anndats").dt.offset_by("-1d")).sort("_before")
    j = a.join_asof(c, left_on="_before", right_on="statpers", by=["ticker", "pends"], strategy="backward",
                    check_sortedness=False)
    fresh = (pl.col("anndats") - pl.col("statpers")).dt.total_days() <= MAX_CONSENSUS_AGE
    fe = pl.col("actual") - pl.col("medest")
    return j.with_columns(
        fe=pl.when(fresh).then(fe),
        surprise=pl.when(fresh & fe.is_not_null()).then(fe.sign().cast(pl.Int8)),
    ).drop("_before")


def build_events(days: pl.DataFrame) -> pl.DataFrame:
    actuals = pl.read_parquet(DATA_DIR / "ibes_actuals.parquet").filter(pl.col("usfirm") == 1)
    link = pl.read_parquet(DATA_DIR / "ibes_link.parquet")
    consensus = pl.read_parquet(DATA_DIR / "ibes_consensus.parquet")
    ev = attach_surprise(event_day(link_ibes(actuals, link), days), consensus)
    return (
        ev.filter(pl.col("day0").is_not_null())
        .sort("permno", "day0", "anndats")
        .unique(subset=["permno", "day0"], keep="first", maintain_order=True)
        .select("permno", "ticker", "pends", "anndats", "anntims", "day0", "date0", "actual", "medest", "numest",
                "fe", "surprise")
    )


def rdq_agreement(ev: pl.DataFrame) -> pl.DataFrame:
    """Share of announcements whose Compustat rdq is within one calendar day of the I/B/E/S date."""
    fq = pl.read_parquet(DATA_DIR / "comp_fundq.parquet").filter(pl.col("rdq").is_not_null())
    ccm = pl.read_parquet(DATA_DIR / "ccm_link.parquet")
    r = (fq.join(ccm, on="gvkey").filter(pl.col("rdq").is_between(pl.col("linkdt"), pl.col("linkenddt")))
         .select("permno", "rdq").unique())
    j = ev.select("permno", "anndats").join(r, on="permno").filter(
        (pl.col("rdq") - pl.col("anndats")).dt.total_days().abs() <= 1)
    return ev.select("permno", "anndats").join(j.unique(["permno", "anndats"]), on=["permno", "anndats"],
                                               how="left").select(rdq_match=pl.col("rdq").is_not_null())


# --- event windows ---------------------------------------------------------
def event_panel(ev: pl.DataFrame, days: pl.DataFrame, crsp: pl.LazyFrame, ff: pl.DataFrame) -> pl.DataFrame:
    """One row per (event, tau) for tau in WINDOW: abnormal return, mroib, retail share."""
    taus = pl.DataFrame({"tau": list(range(WINDOW[0], WINDOW[1] + 1))}, schema={"tau": pl.Int64})
    grid = ev.select("eid", "permno", "day0").join(taus, how="cross").with_columns(day=pl.col("day0") + pl.col("tau"))
    mkt = ff.select("date", mkt=pl.col("mktrf") + pl.col("rf")).join(days, on="date").select("day", "mkt")
    r = crsp.select("permno", "date", "ret").join(days.lazy(), on="date").select("permno", "day", "ret").collect()
    p = (scan_retail_panel().select("permno", "date", "mroibvol", "mroibtrd", "retail_share")
         .join(days.lazy(), on="date").select("permno", "day", "mroibvol", "mroibtrd", "retail_share").collect())
    g = (grid.join(r, on=["permno", "day"], how="left").join(p, on=["permno", "day"], how="left")
         .join(mkt, on="day", how="left").with_columns(ar=pl.col("ret") - pl.col("mkt"))
         .with_columns(in_panel=pl.col("retail_share").is_not_null() | pl.col("mroibvol").is_not_null()))
    return g.drop("mkt")


def window_stats(g: pl.DataFrame) -> pl.DataFrame:
    """Per event: CARs, mroib over windows, and abnormal retail share by tau."""
    def car(a, b):
        w = pl.col("tau").is_between(a, b)
        n_ok = (w & pl.col("ar").is_not_null()).sum()
        return pl.when(n_ok == b - a + 1).then(pl.col("ar").filter(w).sum())

    def mean_in(col, a, b):
        return pl.col(col).filter(pl.col("tau").is_between(a, b)).mean()

    aggs = [car(0, 1).alias("car_0_1"), car(2, 20).alias("car_2_20"), car(-5, -1).alias("car_m5_m1"),
            pl.col("in_panel").filter(pl.col("tau") == -1).first().alias("in_panel_m1")]
    for v in OIBS:
        aggs += [mean_in(v, -5, -1).alias(f"{v}_m5_m1"), mean_in(v, 0, 1).alias(f"{v}_0_1"),
                 mean_in(v, -1, -1).alias(f"{v}_m1")]
    aggs.append(mean_in("retail_share", *BASE).alias("share_base"))
    return g.group_by("eid").agg(aggs)


# --- regressions -----------------------------------------------------------
def quarterly_fm(df: pl.DataFrame, y: str, xs: list[str], logit: bool = False, min_obs: int = 100) -> dict:
    """Per-quarter OLS (or logit) of y on xs; mean coefficients and Newey-West t-stats across quarters."""
    d = df.select("quarter", y, *xs).drop_nulls().filter(pl.all_horizontal(pl.col(y, *xs).is_finite()))
    rows = []
    for (q,), g in d.partition_by("quarter", as_dict=True).items():
        if g.height < min_obs:
            continue
        Y = g[y].to_numpy().astype(float)
        X = sm.add_constant(g.select(xs).to_numpy(), has_constant="add")
        if logit:
            if Y.min() == Y.max():
                continue
            res = sm.Logit(Y, X).fit(disp=0, maxiter=200)
            r2 = res.prsquared
        else:
            res = sm.OLS(Y, X).fit()
            r2 = res.rsquared_adj
        rows.append((q, g.height, r2, *res.params))
    c = pd.DataFrame(rows, columns=["quarter", "n", "r2", "const", *xs])
    out = {"quarters": len(c), "avg_n": c["n"].mean(), "r2": c["r2"].mean()}
    for x in ["const", *xs]:
        out[f"{x}_coef"], out[f"{x}_t"] = mean_tstat(c[x], QUARTER_NW_LAGS)
    return out


def regressions(ev: pl.DataFrame, period: str) -> pd.DataFrame:
    rows = []
    for oib in OIBS:
        pre, post = f"{oib}_m5_m1", f"{oib}_0_1"
        specs = [
            ("CAR[0,1]", "car_0_1", [pre, *EA_CONTROLS], False),
            ("CAR[0,1] with SUE", "car_0_1", [pre, "sue", *EA_CONTROLS], False),
            ("PosFE (logit)", "posfe", [pre, *EA_CONTROLS], True),
            ("PosFE (logit), day -1", "posfe", [f"{oib}_m1", *EA_CONTROLS], True),
            ("CAR[2,20]", "car_2_20", [post, pre, "car_0_1", "sue", *EA_CONTROLS], False),
        ]
        for name, y, xs, logit in specs:
            s = quarterly_fm(ev, y, xs, logit=logit)
            for x in ["const", *xs]:
                rows.append({"period": period, "oib": oib, "spec": name, "var": x.replace(oib, "mroib"),
                             "coef": s[f"{x}_coef"], "t": s[f"{x}_t"], "quarters": s["quarters"],
                             "avg_n": s["avg_n"], "r2": s["r2"]})
    return pd.DataFrame(rows)


def car_sorts(ev: pl.DataFrame, period: str) -> pd.DataFrame:
    rows = []
    for oib in OIBS:
        sig = f"{oib}_m5_m1"
        d = ev.filter(pl.col(sig).is_not_null()).with_columns(q=quintile(sig, ["quarter"]))
        by_q = d.group_by("quarter", "q").agg(pl.col("car_0_1", "car_2_20", sig).mean(), n=pl.len()).sort("quarter")
        for y in ["car_0_1", "car_2_20"]:
            w = by_q.pivot(on="q", index="quarter", values=y).sort("quarter")
            row = {"period": period, "oib": oib, "car": y}
            for q in range(1, 6):
                row[f"Q{q}"] = 100 * w[str(q)].mean()
            m, t = mean_tstat((w["5"] - w["1"]).to_numpy(), QUARTER_NW_LAGS)
            row["Q5-Q1"], row["t"] = 100 * m, t
            row["events"] = d[y].is_not_null().sum()
            rows.append(row)
    return pd.DataFrame(rows)


def event_time(g: pl.DataFrame, ev: pl.DataFrame, period: str) -> pd.DataFrame:
    d = (g.filter(pl.col("tau").is_between(EVENT_DAYS.start, EVENT_DAYS.stop - 1))
         .join(ev.select("eid", "surprise", "share_base"), on="eid")
         .with_columns(ab_share=pl.when(pl.col("share_base") > 0)
                       .then(100 * (pl.col("retail_share") - pl.col("share_base")))))
    out = []
    for label, sub in [("All", d), *[(SURPRISE_NAMES[s], d.filter(pl.col("surprise") == s)) for s in (-1, 1)]]:
        t = (sub.group_by("tau").agg(
            mroibvol=pl.col("mroibvol").mean(), mroibvol_se=pl.col("mroibvol").std() / pl.col("mroibvol").count().sqrt(),
            ab_share=pl.col("ab_share").mean(), ab_share_se=pl.col("ab_share").std() / pl.col("ab_share").count().sqrt(),
            car=pl.col("ar").mean(), n=pl.col("mroibvol").count()).sort("tau"))
        out.append(t.with_columns(period=pl.lit(period), group=pl.lit(label)).to_pandas())
    return pd.concat(out, ignore_index=True)


def panel_h(reg: pl.DataFrame, ev: pl.DataFrame, period: str) -> pd.DataFrame:
    """Next-week FM regression with an announcement-day interaction (BJZZ Table XI Panel H)."""
    flag = ev.select("permno", day="day0").unique().with_columns(eventday=pl.lit(1.0))
    d = reg.join(flag, on=["permno", "day"], how="left").with_columns(pl.col("eventday").fill_null(0.0))
    busy = d.group_by("date").agg(pl.col("eventday").sum().alias("ne")).filter(pl.col("ne") >= MIN_EVENTS_PER_DAY)
    d = d.join(busy.select("date"), on="date", how="semi")
    rows = []
    for oib in OIBS:
        d2 = d.with_columns((pl.col(f"{oib}_w") * pl.col("eventday")).alias("oib_x_event"))
        xs = [*_xs(oib, "mid"), "eventday", "oib_x_event"]
        s = fm_summary(fm_daily(d2, "fret_mid_1", xs), xs)
        bj = BJZZ_PANEL_H[oib]
        rows.append({"period": period, "oib": oib, "mroib_coef": s[f"{oib}_w_coef"], "mroib_t": s[f"{oib}_w_t"],
                     "eventday_coef": s["eventday_coef"], "eventday_t": s["eventday_t"],
                     "mroib_x_eventday_coef": s["oib_x_event_coef"], "mroib_x_eventday_t": s["oib_x_event_t"],
                     "days": s["days"], "BJZZ mroib coef": bj[0], "BJZZ mroib t": bj[1],
                     "BJZZ interaction coef": bj[2], "BJZZ interaction t": bj[3]})
    return pd.DataFrame(rows)


# --- exhibits --------------------------------------------------------------
def plot_event_time(et: pd.DataFrame, path: Path):
    ps = sorted(et["period"].unique())
    fig, axes = plt.subplots(2, len(ps), figsize=(11, 6.5), sharex=True, sharey="row")
    colors = {"Negative surprise": ORANGE, "Positive surprise": BLUE, "All": INK}
    for j, period in enumerate(ps):
        for i, (col, title) in enumerate([("mroibvol", "Mean mroibvol"),
                                          ("ab_share", "Abnormal retail volume share (pp)")]):
            ax = axes[i, j]
            for g, c in colors.items():
                t = et[(et["period"] == period) & (et["group"] == g)]
                ax.plot(t["tau"], t[col], color=c, lw=1.8 if g != "All" else 1.0, marker="o", ms=3, label=g)
                ax.fill_between(t["tau"], t[col] - 1.96 * t[f"{col}_se"], t[col] + 1.96 * t[f"{col}_se"],
                                color=c, alpha=0.15, lw=0)
            ax.axvline(0, color=INK2, lw=0.6, ls="--")
            ax.set_xticks(range(-10, 11, 2))
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_title(f"{title}, {period}", loc="left", fontsize=10, color=INK)
            _style(ax)
        axes[-1, j].set_xlabel("Trading days relative to the announcement", fontsize=8, color=INK2)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.text(0.01, 0.005, "Means across announcements with 95% intervals. Abnormal share: retail volume share "
             "minus the stock's own mean over days -40..-11, in percentage points.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    crsp = load_crsp_daily()
    days = market_days(crsp)
    ff = load_ff_daily()
    monthly = monthly_controls(crsp)
    be = book_equity(pl.read_parquet(DATA_DIR / "comp_funda.parquet"), pl.read_parquet(DATA_DIR / "ccm_link.parquet"))
    end = scan_retail_panel().select(pl.col("date").max()).collect().item()

    ev_all = build_events(days).with_row_index("eid")
    ev_all = ev_all.with_columns(rdq_agreement(ev_all))
    g = event_panel(ev_all, days, crsp, ff)
    stats = window_stats(g)
    ev_all = (
        ev_all.join(stats, on="eid", how="left")
        .with_columns(month=pl.col("date0").dt.truncate("1mo"), quarter=pl.col("date0").dt.truncate("1q"))
        .join(monthly, on=["permno", "month"], how="left")
        .join(be, on=["permno", "month"], how="left")
    )
    lag_me = (scan_retail_panel().select("permno", month=pl.col("date").dt.truncate("1mo"), lag_me_cap="lag_me_cap",
                                         lag_me_prc="lag_me_prc").unique(["permno", "month"]).collect())
    ev_all = ev_all.join(lag_me, on=["permno", "month"], how="left").with_columns(
        size=pl.col("lag_me_cap").log(),
        lbm=(pl.col("be") * 1000 / pl.col("lag_me_cap")).log(),
        sue_raw=pl.col("fe") / pl.col("lag_me_prc"),
        posfe=pl.when(pl.col("surprise") != 0).then((pl.col("surprise") == 1).cast(pl.Float64)),
    )
    daily = daily_returns(crsp, days)

    samples, ets, sorts, regs, hs = [], [], [], [], []
    for period, lo, hi in periods(end):
        ev = ev_all.filter(pl.col("date0").is_between(lo, hi) & pl.col("in_panel_m1").fill_null(False))
        lo_w, hi_w = ev["sue_raw"].quantile(0.01), ev["sue_raw"].quantile(0.99)
        ev = ev.with_columns(sue=pl.col("sue_raw").clip(lo_w, hi_w))
        samples.append({"period": period, "announcements": ev.height, "stocks": ev["permno"].n_unique(),
                        "with_surprise": int(ev["surprise"].is_not_null().sum()),
                        "positive": float((ev["surprise"] == 1).mean()), "negative": float((ev["surprise"] == -1).mean()),
                        "after_close": float((ev["anntims"] >= AFTER_CLOSE).mean()),
                        "with_mroib_m5_m1": int(ev["mroibvol_m5_m1"].is_not_null().sum()),
                        "with_car_0_1": int(ev["car_0_1"].is_not_null().sum()),
                        "rdq_within_1_day": float(ev["rdq_match"].mean())})
        ets.append(event_time(g.join(ev.select("eid"), on="eid", how="semi"), ev, period))
        sorts.append(car_sorts(ev, period))
        regs.append(regressions(ev, period))
        form = build_sample(lo, hi, crsp, days, daily, monthly, be)
        reg = regression_sample(form)
        del form
        hs.append(panel_h(reg, ev, period))
        del reg
        print(f"{period}: {ev.height:,} announcements", flush=True)

    sample = pd.DataFrame(samples)
    et, srt, rg, h = (pd.concat(x, ignore_index=True) for x in (ets, sorts, regs, hs))
    sample.to_csv(OUTPUT_DIR / "ea_sample.csv", index=False)
    et.to_csv(OUTPUT_DIR / "ea_event_time.csv", index=False)
    plot_event_time(et, OUTPUT_DIR / "ea_event_time.png")
    srt.to_csv(OUTPUT_DIR / "ea_car_sorts.csv", index=False)
    _tex(srt.set_index(["oib", "car", "period"]), OUTPUT_DIR / "ea_car_sorts.tex",
         "Announcement and post-announcement returns (%) by pre-announcement retail imbalance quintile",
         "tab:ea_car_sorts", fmt="%.3f")
    rg.to_csv(OUTPUT_DIR / "ea_regressions.csv", index=False)
    _tex(rg[rg["oib"] == "mroibvol"].pivot_table(index=["spec", "var"], columns="period", values=["coef", "t"],
                                                 sort=False),
         OUTPUT_DIR / "ea_regressions.tex",
         "Retail imbalance and earnings announcements: quarterly Fama-MacBeth regressions (mroibvol)",
         "tab:ea_regressions")
    h.to_csv(OUTPUT_DIR / "ea_fm_eventday.csv", index=False)
    _tex(h.set_index(["period", "oib"]), OUTPUT_DIR / "ea_fm_eventday.tex",
         "Predictability on announcement days (BJZZ Table XI Panel H)", "tab:ea_fm_eventday")

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:,.4f}".format):
        print(sample)
        print(srt)
        print(rg[rg["var"].str.contains("mroib|sue")])
        print(h)
        print(et[(et["group"] != "All") & et["tau"].isin([-5, -1, 0, 1, 2, 5])][
            ["period", "group", "tau", "mroibvol", "ab_share", "car", "n"]])


if __name__ == "__main__":
    main()
