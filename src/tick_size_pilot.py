"""Tick Size Pilot: BJZZ classification coverage and one-week predictability.

See reports/tick_size_pilot.md for the sample, estimands and run commands.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import date, datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl

from retail_classification import BJZZ_CUTOFF
from settings import config

START, END = date(2016, 1, 1), date(2019, 9, 30)
ROLLOUT, FULL, AFTER = date(2016, 10, 1), date(2016, 11, 1), date(2018, 10, 1)
FINRA = "https://www.finra.org/sites/default/files/Tick_Pilot_Test_Group_Assignments.txt"
GROUPS = ["C", "G1", "G2", "G3"]
KEYS = ["sym_root", "sym_suffix", "permno"]
BINS = [f"{side}{k}_vol" for side in ("s", "b") for k in range(1, BJZZ_CUTOFF + 1)]
VOLS = ["retail_vol", "offex_vol"]


def assignments(path):
    with (path.open("rb") if path else urlopen(FINRA, timeout=30)) as stream:
        raw = pl.read_csv(stream.read(), separator="|", infer_schema=False)
    return (raw.filter(pl.col("Tick_Size_Pilot_Program_Group").is_in(GROUPS))
            .select(symbol=pl.col("Ticker_Symbol").str.strip_chars(),
                    effective=pl.col("Effective_Date").str.to_date("%Y%m%d"),
                    group="Tick_Size_Pilot_Program_Group").unique())


def permno_cohort(roster, read_day):
    """Match symbols on the roster's effective dates, then follow permanent IDs."""
    links = []
    for dt in sorted(roster["effective"].unique()):
        tape = read_day(dt, KEYS).drop_nulls("permno").with_columns(
            symbol=pl.concat_str(pl.col("sym_root"), pl.col("sym_suffix").fill_null(""),
                                 separator=" ").str.strip_chars())
        links.append(tape.select("symbol", "permno").unique().with_columns(effective=pl.lit(dt)))
    hits = roster.join(pl.concat(links), on=["symbol", "effective"], how="left").with_columns(
        matches=pl.col("permno").drop_nulls().n_unique().over("symbol", "effective"))
    unique = hits.filter(pl.col("matches") == 1)
    conflicts = (unique.group_by("permno").agg(pl.col("group").n_unique().alias("n"))
                 .filter(pl.col("n") > 1).select("permno"))
    cohort = unique.join(conflicts, on="permno", how="anti").select("permno", "group").unique()
    audit = hits.join(conflicts.with_columns(conflict=pl.lit(True)), on="permno", how="left").with_columns(
        status=pl.when(pl.col("matches") == 0).then(pl.lit("unmatched"))
        .when(pl.col("matches") > 1).then(pl.lit("ambiguous_symbol"))
        .when(pl.col("conflict").fill_null(False)).then(pl.lit("conflicting_group"))
        .otherwise(pl.lit("matched")))
    if set(cohort["group"]) != set(GROUPS):
        raise ValueError("Missing an entire pilot group after the dated TAQ match")
    return cohort, audit.sort("group", "symbol")


def period():
    dt = pl.col("month")
    return (pl.when(dt < ROLLOUT).then(pl.lit("pre"))
            .when(dt < FULL).then(pl.lit("rollout"))
            .when(dt < AFTER).then(pl.lit("during")).otherwise(pl.lit("post")))


def archive_months(archive, read_day, cohort):
    """Aggregate linked raw TAQ without CRSP sample screens; never join by ticker over time."""
    by_month = {}
    for name in sorted(archive.namelist()):
        stem = Path(name).stem
        if not (name.endswith(".parquet") and len(stem) == 8 and stem.isdigit()):
            continue
        day = datetime.strptime(stem, "%Y%m%d").date()
        if not START <= day <= END:
            continue
        frame = read_day(day, [*KEYS, "offex_vol", *BINS]).drop_nulls("permno").unique(subset=KEYS)
        frame = (frame.filter(pl.col("permno").n_unique().over("sym_root", "sym_suffix") == 1)
                 .join(cohort, on="permno")
                 .with_columns(retail_vol=pl.sum_horizontal(BINS))
                 .group_by("group", "permno").agg(pl.col(VOLS).sum()))
        by_month.setdefault(day.replace(day=1), []).append(frame)
    rows = [pl.concat(frames).group_by("group", "permno").agg(
            stock_days=pl.len(), *[pl.col(v).sum() for v in VOLS]).with_columns(month=pl.lit(month))
            for month, frames in by_month.items()]
    return pl.concat(rows)


def volume_tables(stock_months):
    share = 100 * pl.col("retail_vol") / pl.when(pl.col("offex_vol") > 0).then(pl.col("offex_vol"))
    monthly = (stock_months.group_by("month", "group").agg(pl.col("stock_days").sum(), stocks=pl.len(),
               *[pl.col(v).sum() for v in VOLS]).with_columns(period=period(), classified_pct=share)
               .sort("month", "group"))
    expected = pd.period_range(START, END, freq="M")
    if monthly.height != len(expected) * len(GROUPS) or monthly.select("month", "group").unique().height != monthly.height:
        raise ValueError("Expected every group in every analysis month")
    periods = (monthly.group_by("period", "group").agg(pl.col(VOLS).sum(),
                pl.col("stock_days").sum(), months=pl.len()).with_columns(classified_pct=share))
    pre = periods.filter(pl.col("period") == "pre").select("group", pre_pct="classified_pct")
    ctrl = (periods.join(pre, on="group").with_columns(change_pp=pl.col("classified_pct") - pl.col("pre_pct")))
    control = ctrl.filter(pl.col("group") == "C").select("period", control_change="change_pp")
    periods = (ctrl.join(control, on="period").with_columns(
        change_minus_control_pp=pl.col("change_pp") - pl.col("control_change")).drop("pre_pct", "control_change"))
    # Give each stock equal weight and hold the names fixed across the three periods.
    stocks = (stock_months.with_columns(period=period()).filter(pl.col("period") != "rollout")
              .group_by("permno", "group", "period").agg(pl.col(VOLS).sum()).with_columns(pct=share)
              .pivot(on="period", index=["group", "permno"], values="pct").drop_nulls(["pre", "during", "post"]))
    balanced = (stocks.group_by("group").agg(pl.col("pre", "during", "post").mean(), stocks=pl.len())
                .with_columns(change_pp=pl.col("during") - pl.col("pre")).sort("group"))
    control_change = balanced.filter(pl.col("group") == "C")["change_pp"].item()
    balanced = balanced.with_columns(change_minus_control_pp=pl.col("change_pp") - control_change)
    return monthly, periods.sort("group", "period"), balanced


def plot_volume(monthly, path):
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.axvspan(ROLLOUT, FULL, color="#dfd9c8", alpha=.55, label="Rollout")
    ax.axvspan(FULL, AFTER, color="#dfe8ef", alpha=.6, label="Full pilot")
    for group, color in zip(GROUPS, ["#444444", "#387a64", "#b76123", "#435b9a"], strict=True):
        g = monthly.filter(pl.col("group") == group)
        ax.plot(g["month"].to_list(), g["classified_pct"], label=group, color=color, linewidth=1.8)
    ax.set(ylabel="Classified shares / off-exchange shares (%)", xlabel="", ylim=(0, None))
    ax.legend(ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def active_signals(data, days, week):
    """Mark formation windows containing a day actually flagged G2/G3 in the daily master."""
    from build_taq_cusip_link import build_cusip_link
    masters = pl.scan_parquet([data / "taq_master" / f"{y}.parquet" for y in (2016, 2017, 2018)])
    calendar = days.filter(pl.col("date").is_between(date(2016, 10, 3), date(2018, 9, 28)))
    masters = masters.join(calendar.lazy().select("date"), on="date")
    active = masters.filter(pl.col("tick_pilot_indicator").str.strip_chars().is_in(["2", "3", "G2", "G3"]))
    link_path = data / "taq_cusip_link.parquet"
    if link_path.exists():
        link = pl.scan_parquet(link_path)
    else:
        link = build_cusip_link(masters, pl.scan_parquet(data / "crsp_secinfo.parquet"))
    joined = (active.select("date", "symkey").unique()
              .join(link.select("date", "symkey", "permno"), on=["date", "symkey"], how="left").collect())
    coverage = calendar.join(joined.group_by("date").agg(active_symbols=pl.len(),
                             linked_symbols=pl.col("permno").count()), on="date", how="left")
    if coverage["linked_symbols"].fill_null(0).min() == 0 or coverage.is_empty():
        raise ValueError("At least one pilot trading day has no linked active group 2/3 stocks; check daily TAQ masters")
    active_days = (joined.drop_nulls("permno").join(calendar, on="date")
                   .select("permno", day=pl.int_ranges(pl.col("day"), pl.col("day") + week)).explode("day").unique())
    return active_days, coverage.sort("date")


def sensitivity(reg, days, active):
    from oib_predictability import CONTROLS, OIBS, RET_TYPES, fm_daily, mean_tstat
    reg = reg.join(days, on="date")
    restricted = reg.join(active, on=["permno", "day"], how="anti")
    if restricted.height == reg.height:
        raise ValueError("No group 2 or 3 formation observations were excluded")
    rows = []
    for oib in OIBS:
        sig = f"{oib}_w"
        for ret in RET_TYPES:
            xs = [sig, f"ret_w1_{ret}", *CONTROLS]
            def fit(frame):
                return fm_daily(frame, f"fret_{ret}_1", xs).set_index("date")[[sig, "n"]]
            baseline, filtered = fit(reg), fit(restricted)
            paired = baseline.join(filtered, how="inner", lsuffix="_all", rsuffix="_ex").sort_index()
            if len(paired) < 2:
                raise ValueError(f"Insufficient paired regression dates for {oib}, {ret}")
            removed = int((paired.n_all - paired.n_ex).sum())
            if removed == 0:
                raise ValueError(f"No excluded observations on common estimable dates for {oib}, {ret}")
            base, ex = paired[f"{sig}_all"], paired[f"{sig}_ex"]
            coef, t = mean_tstat(base)
            coef_ex, t_ex = mean_tstat(ex)
            delta, t_delta = mean_tstat(ex - base)
            rows.append(dict(oib=oib, ret=ret, baseline_days=len(baseline), days=len(paired),
                days_with_exclusions=int((paired.n_all > paired.n_ex).sum()), stock_days_all=int(paired.n_all.sum()),
                stock_days_excluded=removed, coef_all=coef, t_all=t,
                coef_excluding=coef_ex, t_excluding=t_ex, delta=delta, t_delta=t_delta))
    return pd.DataFrame(rows)


def predictability():
    from oib_predictability import (CONTROLS, OIBS, RET_TYPES, WEEK, book_equity, build_sample,
                                    daily_returns, market_days, monthly_controls)
    from pull_crsp_daily import load_crsp_daily
    data = Path(config("DATA_DIR"))
    crsp = load_crsp_daily().filter(pl.col("date").is_between(date(2015, 1, 1), date(2019, 12, 31)))
    days = market_days(crsp)
    daily, controls = daily_returns(crsp, days), monthly_controls(crsp)
    book = book_equity(pl.read_parquet(data / "comp_funda.parquet"), pl.read_parquet(data / "ccm_link.parquet"))
    # Build by year to bound the project's multi-horizon return-window workspace.
    cols = ["date", "permno", *CONTROLS, *[f"{v}_w" for v in OIBS],
            *[f"ret_w1_{r}" for r in RET_TYPES], *[f"fret_{r}_1" for r in RET_TYPES]]
    reg = pl.concat([build_sample(date(y, 1, 1), min(END, date(y, 12, 31)), crsp, days, daily, controls, book)
                     .select(cols) for y in range(START.year, END.year + 1)])
    active, coverage = active_signals(data, days, WEEK)
    return sensitivity(reg, days, active), coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, help="FINRA pipe-delimited roster (default downloads it)")
    parser.add_argument("--taq-zip", type=Path, help="use raw TAQ archive for the volume comparison only")
    parser.add_argument("--volume-only", action="store_true")
    args = parser.parse_args()
    if args.taq_zip and not args.volume_only:
        parser.error("--taq-zip requires --volume-only; use the built project panel for regressions")
    data, out = Path(config("DATA_DIR")), Path(config("OUTPUT_DIR"))
    out.mkdir(parents=True, exist_ok=True)
    prefix = "tick_pilot_raw" if args.taq_zip else "tick_pilot_panel"
    with ExitStack() as stack:
        zipfile = stack.enter_context(ZipFile(args.taq_zip)) if args.taq_zip else None
        link_path = data / "taq_cusip_link.parquet"
        fallback = None
        if zipfile is None and link_path.exists():
            fallback = pl.scan_parquet(link_path)
        def read_day(dt, cols):
            name = f"{dt:%Y}/{dt:%Y%m%d}.parquet"
            source = zipfile.read(name) if zipfile else data / "taq_retail" / name
            frame = pl.read_parquet(source, columns=cols)
            if fallback is not None:
                from build_taq_cusip_link import symkey_expr
                links = fallback.filter(pl.col("date") == dt).select("symkey", cusip_permno="permno").collect()
                frame = (frame.with_columns(symkey=symkey_expr()).join(links, on="symkey", how="left", validate="m:1")
                         .with_columns(permno=pl.coalesce("permno", "cusip_permno")).select(cols))
            return frame
        cohort, audit = permno_cohort(assignments(args.assignments), read_day)
        if zipfile:
            monthly = archive_months(zipfile, read_day, cohort)
        else:
            from build_retail_panel import scan_retail_panel
            monthly = (scan_retail_panel().filter(pl.col("date").is_between(START, END))
                       .join(cohort.lazy(), on="permno").with_columns(month=pl.col("date").dt.truncate("1mo"))
                       .group_by("month", "group", "permno").agg(stock_days=pl.len(),
                              *[pl.col(v).sum() for v in VOLS]).collect())
    monthly, periods, balanced = volume_tables(monthly)
    balanced.write_csv(out / f"{prefix}_balanced.csv")
    audit.write_csv(out / f"{prefix}_links.csv")
    monthly.write_csv(out / f"{prefix}_monthly.csv")
    periods.write_csv(out / f"{prefix}_periods.csv")
    plot_volume(monthly, out / f"{prefix}_monthly.png")
    if not args.volume_only:
        results, coverage = predictability()
        results.to_csv(out / "tick_pilot_predictability.csv", index=False)
        coverage.write_csv(out / "tick_pilot_daily_links.csv")


if __name__ == "__main__":
    main()
