"""Sensitivity of weekly BJZZ volume imbalance and long/short membership to aggregation."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from build_retail_panel import taq_by_permno
from oib_predictability import BJZZ_T3, WEEK, quintile
from retail_classification import retail_measures
from settings import config

SIGNALS = ["daily_mean", "daily_sum", "pooled"]
FLOW = ["date", "permno", "mrbvol", "mrsvol"]


def read_archive_day(archive, name):
    # Using the panel builder preserves its handling of reused symbols and duplicate links.
    df = taq_by_permno(pl.scan_parquet(archive.read(name))).with_columns(retail_measures()).select(FLOW).collect()
    if df.is_empty():
        raise ValueError(f"{name} has no linked PERMNOs. Use the built panel with fallback links for this period.")
    if df["date"].n_unique() != 1 or df["date"][0] != datetime.strptime(Path(name).stem, "%Y%m%d").date():
        raise ValueError(f"Inconsistent session date in {name}")
    return df


def weekly(flow, calendar):
    """Form on observed stock-days. Five sessions may contain fewer than five valid daily ratios."""
    joined = flow.join(calendar, on="date", validate="m:1")
    if joined.height != flow.height:
        raise ValueError("A formation date is missing from the market calendar")
    daily = (joined.sort("permno", "session")
             .with_columns(net=pl.col("mrbvol") - pl.col("mrsvol"), total=pl.col("mrbvol") + pl.col("mrsvol"))
             .with_columns(ratio=pl.when(pl.col("total") > 0).then(pl.col("net") / pl.col("total"))))
    return (daily.rolling("session", period=f"{WEEK}i", group_by="permno")
            .agg(n_signed=pl.col("ratio").count(), daily_sum=pl.col("ratio").sum(),
                 net=pl.col("net").sum(), total=pl.col("total").sum())
            .filter((pl.col("session") >= WEEK - 1) & (pl.col("n_signed") > 0))
            .with_columns(daily_mean=pl.col("daily_sum") / pl.col("n_signed"), pooled=pl.col("net") / pl.col("total"))
            .join(calendar, on="session").select("date", "permno", "n_signed", *SIGNALS))


def daily_comparisons(signals, sample):
    # PERMNO is the deterministic tie-breaker for the project's ordinal quintile rule.
    ranked = signals.sort("date", "permno").with_columns(
        [quintile(x, ["date"]).alias(f"q_{x}") for x in SIGNALS])
    out = []
    for other in SIGNALS[1:]:
        base, alt = pl.col("q_daily_mean"), pl.col(f"q_{other}")
        g = (ranked.group_by("date").agg(
            n=pl.len(), full=(pl.col("n_signed") == WEEK).sum(),
            long_base=(base == 5).sum(), long_kept=((base == 5) & (alt == 5)).sum(),
            short_base=(base == 1).sum(), short_kept=((base == 1) & (alt == 1)).sum(),
            flips=((pl.col("daily_mean") * pl.col(other)) < 0).sum(),
            rho=pl.corr("daily_mean", other, method="spearman"))
            .with_columns(sample=pl.lit(sample), alternative=pl.lit(other)))
        out.append(g)
    return pl.concat(out)


def summarize(paths, counts, periods):
    """Exact pooled quantiles. Load one signal column at a time to bound memory."""
    iqrs, comparisons = [], []
    for label, years in periods:
        selected = [paths[y] for y in years]
        scans = pl.scan_parquet(selected)
        daily = counts.filter(pl.col("date").dt.year().is_in(years))
        for name, pred in [("all", pl.lit(True)), ("five_signed_days", pl.col("n_signed") == WEEK)]:
            for signal in SIGNALS:
                x = pl.col(signal)
                row = scans.filter(pred).select(n=pl.len(), p25=x.quantile(.25, "linear"),
                                                p75=x.quantile(.75, "linear")).collect().row(0, named=True)
                if row["n"]:
                    iqrs.append(dict(period=label, sample=name, signal=signal, **row, iqr=row["p75"] - row["p25"]))
        for (sample, other), group in daily.group_by("sample", "alternative"):
            n = int(group["n"].cast(pl.UInt64).sum())
            if not n:
                continue
            def rate(num, den):
                denom = group[den].cast(pl.UInt64).sum()
                return 100 * group[num].cast(pl.UInt64).sum() / denom if denom else None
            comparisons.append(dict(period=label, sample=sample, alternative=other, sessions=group.height,
                stock_windows=n, five_days_pct=rate("full", "n"), long_kept_pct=rate("long_kept", "long_base"),
                short_kept_pct=rate("short_kept", "short_base"), opposite_sign_pct=rate("flips", "n"),
                mean_daily_spearman=group["rho"].filter(group["rho"].is_finite()).mean()))
    return (pl.DataFrame(iqrs).sort("period", "sample", "signal"),
            pl.DataFrame(comparisons).sort("period", "sample", "alternative"))


def plot(iqrs, comparisons, path):
    import matplotlib.ticker as ticker
    annual = iqrs.filter(pl.col("period").str.contains(r"^\d{4}$") & (pl.col("sample") == "all"))
    comp = comparisons.filter(pl.col("period").str.contains(r"^\d{4}$") & (pl.col("sample") == "all")
                              & (pl.col("alternative") == "pooled"))
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True, layout="constrained")
    colors = ["#3a7182", "#a35228", "#56507f"]
    for x, label, color in zip(SIGNALS, ["Mean of daily ratios", "Sum of daily ratios", "Pooled share ratio"], colors):
        d = annual.filter(pl.col("signal") == x).sort("period")
        axes[0].plot(d["period"].cast(pl.Int32), d["iqr"], label=label, color=color)
    axes[0].axhline(BJZZ_T3[("mroibvol", "mid")][2], linestyle=":", color="#646464", label="BJZZ Table III, 2010–2015")
    axes[0].set(ylabel="Interquartile range", title="How wide is the weekly imbalance signal?")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    comp = comp.sort("period")
    for col, label, color in zip(["long_kept_pct", "short_kept_pct"], ["Long quintile", "Short quintile"], colors):
        axes[1].plot(comp["period"].cast(pl.Int32), comp[col], color=color, label=label)
    axes[1].set(ylabel="Names retained (%)", xlabel="Formation year",
                title="Which stocks stay in the portfolio when shares are pooled?")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def verify_archive_dates(dates, start, end):
    from pandas_market_calendars import get_calendar
    lo, hi = date(start, 1, 1), date(end, 12, 31)
    expected = get_calendar("NYSE").valid_days(lo - timedelta(days=20), hi).date.tolist()
    # The four preceding sessions are required only when the archive has history before January.
    warm = [d for d in expected if d < lo][-WEEK+1:] if any(d < lo for d in dates) else []
    missing = set(warm + [d for d in expected if d >= lo]) - set(dates)
    extra = {d for d in dates if lo <= d <= hi} - set(expected)
    if missing or extra:
        raise ValueError(f"TAQ archive differs from the NYSE calendar: missing {sorted(missing)}, extra {sorted(extra)}")


def run(data_dir, output_dir, start, end, archive_path=None):
    if end < start:
        raise ValueError("End year must be at least the start year")
    counts, paths = [], {}
    carry = None
    with (ZipFile(archive_path) if archive_path else nullcontext()) as archive, TemporaryDirectory() as tmp:
        files = defaultdict(list)
        if archive:
            for name in sorted(archive.namelist()):
                p = Path(name)
                if p.suffix == ".parquet" and len(p.stem) == 8 and p.stem.isdigit():
                    files[int(p.stem[:4])].append(name)
            dates = [datetime.strptime(Path(n).stem, "%Y%m%d").date()
                     for y in sorted(files) for n in files[y]]
            verify_archive_dates(dates, start, end)
        else:
            dates = (pl.scan_parquet(data_dir / "crsp_daily" / "*.parquet")
                     .select("date").unique().sort("date").collect()["date"].to_list())
        if len(dates) != len(set(dates)):
            raise ValueError("Duplicate sessions in input calendar")
        # Use up to four prior sessions for the first requested year when the flow data exist.
        warm = [d for d in dates if d.year < start][-WEEK+1:]
        if archive and warm:
            lookup = {Path(n).stem: n for n in files[warm[-1].year]}
            carry = pl.concat([read_archive_day(archive, lookup[d.strftime("%Y%m%d")]) for d in warm])
        elif not archive and warm:
            folder = data_dir / "retail_panel"
            relevant = [folder / f"{y}.parquet" for y in sorted({d.year for d in warm})]
            if all(p.is_file() for p in relevant):
                carry = pl.scan_parquet(relevant).select(FLOW).filter(pl.col("date").is_in(warm)).collect()
        sessions = ([*warm] if carry is not None else []) + [d for d in dates if start <= d.year <= end]
        if not sessions:
            raise ValueError("No market sessions in the requested years")
        calendar = pl.DataFrame({"date": sessions}).with_row_index("session").with_columns(pl.col("session").cast(pl.Int64))
        for y in range(start, end + 1):
            if archive:
                if not files[y]:
                    raise ValueError(f"No daily TAQ files for {y}")
                flow = pl.concat([read_archive_day(archive, n) for n in files[y]])
            else:
                flow = pl.read_parquet(data_dir / "retail_panel" / f"{y}.parquet", columns=FLOW)
            fy = calendar.filter(pl.col("date").dt.year() == y)
            if flow.is_empty() or fy.is_empty() or flow.select("date", "permno").is_duplicated().any():
                raise ValueError(f"Empty year or duplicate PERMNO-days in {y}")
            if flow["date"].n_unique() != fy.height:
                raise ValueError(f"Flow and calendar cover different sessions in {y}")
            combined = pl.concat([carry, flow]) if carry is not None else flow
            signals = weekly(combined, calendar).filter(pl.col("date").dt.year() == y)
            carry = combined.filter(pl.col("date").is_in(fy["date"].tail(WEEK - 1).to_list()))
            paths[y] = Path(tmp) / f"{y}.parquet"
            signals.write_parquet(paths[y])
            counts.extend([daily_comparisons(signals, "all"),
                           daily_comparisons(signals.filter(pl.col("n_signed") == WEEK), "five_signed_days")])
            print(f"{y}: {signals.height:,} stock-windows", flush=True)
        periods = [(str(y), [y]) for y in paths]
        for years in [[y for y in paths if y <= 2015], [y for y in paths if y > 2015]]:
            if len(years) > 1:
                periods.append((f"{years[0]}-{years[-1]}", years))
        iqrs, comparisons = summarize(paths, pl.concat(counts), periods)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "weekly_archive" if archive_path else "weekly_panel"
    iqrs.write_csv(output_dir / f"{prefix}_iqr.csv")
    comparisons.write_csv(output_dir / f"{prefix}_ranks.csv")
    plot(iqrs, comparisons, output_dir / f"{prefix}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taq-zip", type=Path, help="use the daily TAQ archive instead of the screened retail panel")
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--end-year", type=int, help="defaults to 2024 for the archive or END_DATE for the panel")
    parser.add_argument("--output-dir", type=Path, default=Path(config("OUTPUT_DIR")))
    args = parser.parse_args()
    end = args.end_year if args.end_year is not None else (2024 if args.taq_zip else int(str(config("END_DATE"))[:4]))
    run(Path(config("DATA_DIR")), args.output_dir, args.start_year, end, args.taq_zip)
