p01_boehmer_et_al_2021
======================

## About this project

Replication and extension of Boehmer, Jones, Zhang, and Zhang (2021), Tracking Retail Investor Activity

## Project site

[Browse the ChartBook](https://frank22lin.github.io/p01_boehmer_et_al_2021/) or [read the report](retail_flow.pdf). The site includes a Jupyter walkthrough, the chart catalog, and source records for the research tables.

From the repository root, install the project requirements and run `python scripts/build_project_site.py --snapshot` to build from the submitted aggregate exhibits without a WRDS account. Open `docs/index.html`. A full `doit` rebuild also renders the site from your current analysis outputs.

GitHub Actions builds the snapshot on pull requests and deploys it after merge to `main`. A maintainer enables the first deployment under **Settings → Pages → Source → GitHub Actions**. If the first deployment predates that setting, run the **Project ChartBook** workflow from the Actions tab.

## Data pipeline

The pipeline implements the Boehmer, Jones, Zhang, and Zhang (2021) retail
trade classification on daily TAQ and builds a stock-day panel of retail
order flow for 2010-2025. The paper's sample is 2010-2015; 2016-2025 is the update.
See `PROBLEM_STATEMENT.md` for the tasks.

### 1. Setup

```bash
python -m venv .venv            # or: uv venv .venv --python 3.12
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt # or: uv pip install -r requirements.txt
```

**WRDS credentials.** You need your own WRDS account with access to TAQ
(millisecond), CRSP, Compustat, I/B/E/S, and Fama-French.

1. Copy `.env.example` to `.env` and set `WRDS_USERNAME=<your WRDS username>`.
   Optionally set `DATA_DIR` / `OUTPUT_DIR` to keep the data elsewhere (the
   defaults are `_data/` and `_output/` in the project folder).
2. Create `~/.pgpass` so pulls never prompt for a password. It holds one line,
   and the file must be readable only by you:
   ```
   wrds-pgdata.wharton.upenn.edu:9737:wrds:<username>:<password>
   ```
   ```bash
   chmod 600 ~/.pgpass
   ```
   On Windows the file is `%APPDATA%\postgresql\pgpass.conf` (same line format).
   Alternatively, run `python -c "import wrds; wrds.Connection().create_pgpass_file()"`
   once and answer the prompts.

Check the connection:

```bash
python -c "import sys; sys.path.insert(0,'src'); from wrds_utils import connect; connect().close(); print('ok')"
```

### 2. Run

```bash
doit            # all pulls, then link, panel, exhibits, the report, and tests (in order)
doit list       # see the tasks
```

Each pull is **resumable**: rerunning skips anything already on disk.
`doit` runs the TAQ pull in the foreground, which takes most of a day. For an
unattended run that rides out network drops, run it separately first:

```bash
scripts/pull_taq_resumable.sh                                   # 2010-2025
scripts/pull_taq_resumable.sh --start 2010-01-01 --end 2015-12-31  # paper sample only
tail -f _data/pull_taq_retail.log                               # progress
```

On macOS this keeps the machine awake with `caffeinate`. Keep the machine
plugged in with the lid open: closing the lid still sleeps it.

| Step (`doit` task) | Script | Time | Output (`_data/` unless noted) |
|---|---|---|---|
| `pull:crsp_daily` | `pull_crsp_daily.py` | ~10 min | `crsp_daily/YYYY.parquet` (~470 MB; starts 7 months before `START_DATE` for lagged controls) |
| `pull:taq_retail` | `pull_taq_retail.py` | **~3 h for 2010-2015; ~10-12 h for 2010-2025** (4 workers) | `taq_retail/YYYY/YYYYMMDD.parquet` (~1 MB per day, ~4 GB) |
| `pull:signing` (extension) | `signing_divergence.py pull` | **~1.5 h for 2010-2025** (6 workers) | `taq_signing/YYYY/YYYYMMDD.parquet` (~400 KB per day, ~230 MB; 3 days a month) |
| `pull:taq_master` | `pull_taq_master.py` | ~40 min | `taq_master/`, `crsp_secinfo`, `taqmclink_2014/2024`, `taq_tick_pilot` |
| `pull:fama_french`, `pull:compustat`, `pull:ibes` | `pull_*.py` | ~5 min total | factor, announcement, book-equity, link files |
| `cusip_link` | `build_taq_cusip_link.py` | ~1 min | `taq_cusip_link.parquet`, `_output/cusip_link_validation.csv` |
| `retail_panel` | `build_retail_panel.py` | ~3 min | `retail_panel/YYYY.parquet` (one file per year, ~2.6 GB for 2010-2025; read with `load_retail_panel(columns=[...])`), `_output/panel_attrition.csv` |
| `validate_panel` | `validate_panel.py` | a few seconds | `_output/validation_checks.{csv,tex}`, `validation_volume_by_year.tex`, `validation_volume_by_size.tex`, `validation_attrition.tex`, `validation_volume_coverage.png`. Stops `doit` if a stop check fails |
| `check_official_open` (not in the default run) | `check_official_open.py` | ~2 min, needs WRDS | `_output/validation_official_open.{csv,tex}` |
| `retail_share_exhibits` | `retail_share_exhibits.py` | <1 min | `_output/retail_summary_stats.tex`, `retail_share_by_decile.tex`, `retail_share_timeseries.png` |
| `oib_predictability` | `oib_predictability.py` | ~2 min, ~11 GB peak memory | `_output/oib_fm_next_week.tex`, `oib_fm_subgroups.tex`, `oib_fm_horizons.{tex,png}`, `oib_long_short.tex`, `oib_long_short_timeseries.png`, daily series `oib_fm_daily_coefs.parquet`, `oib_long_short_daily.parquet` |
| `oib_regimes` | `oib_regimes.py` | a few seconds | `_output/oib_regimes_fm.{csv,tex}`, `oib_regimes_horizons.csv`, `oib_regimes_long_short.{csv,tex}`, `oib_regimes.png`, `oib_regimes_statement.tex` |
| `oib_earnings` | `oib_earnings.py` | ~1 min, ~11 GB peak memory | `_output/ea_sample.csv`, `ea_event_time.{csv,png}`, `ea_car_sorts.tex`, `ea_regressions.tex`, `ea_fm_eventday.tex` |
| `signing_divergence` (extension) | `signing_divergence.py exhibits` | <1 min | `_output/signing_divergence_monthly.{csv,parquet}`, `signing_divergence.png` |
| `weekly_imbalance` | `weekly_imbalance.py` | a few seconds | `_output/weekly_panel_iqr.csv`, `weekly_panel_ranks.csv`, `weekly_panel.png` |
| `tick_size_pilot` | `tick_size_pilot.py --volume-only` | a few seconds; downloads FINRA's public roster | `_output/tick_pilot_panel_{periods,monthly,balanced,links}.csv`, `tick_pilot_panel_monthly.png` |
| `report_numbers` | `build_report.py` | a second | `_output/report_numbers.tex`, `report_table_{deciles,regimes,earnings}.tex` |
| `compile_latex_docs:retail_flow` | `latexmk` on `reports/retail_flow.tex` | ~20 s; needs `latexmk` and `pdflatex` (TeX Live or MacTeX) | `reports/retail_flow.pdf` |

You do not need the full TAQ pull to work on the paper sample. Pull 2010-2015
of TAQ (`scripts/pull_taq_resumable.sh --start 2010-01-01 --end 2015-12-31`).
Run the other pulls and the CUSIP link as usual (`doit pull:crsp_daily
pull:taq_master cusip_link`). Then run
`python src/build_retail_panel.py --start 2010-01-01 --end 2015-12-31`.
Without `taq_cusip_link.parquet`, the panel falls back to the WRDS link alone
and misses ~4% of stocks; it prints a warning when that happens.

The CUSIP link matches TAQ symbols to master files with spaces removed
(`CMCS A` = `CMCSA`). If two master symbols collapse to the same key on one
day, the key maps to more than one PERMNO and is dropped as ambiguous rather
than guessed.

**Data copied from a teammate.** The three long pulls (`crsp_daily`,
`taq_retail`, `taq_master`) look at what is on disk before they log in to WRDS.
If you copy one of those folders into `_data/`, with its `_complete` file, the
first `doit` still starts that pull script, because `doit` has no record of it
on your machine. The script finds nothing missing and returns in a second or
two without a WRDS login. For TAQ, the `_complete` file is what says no trading
day is missing, since the list of days otherwise comes from WRDS.

**Changing the window or the code.** The sample window is `START_DATE` /
`END_DATE` in `src/settings.py`. These are committed constants, never read
from `.env`, so everyone who builds a commit gets the same results. To change
the window, edit them there and commit. `doit` then reruns the pulls, which
fetch only what is missing. Pulls never refetch what is on disk.
After changing *how* data are pulled (e.g. the SQL in
`retail_classification.py`), refetch with `--overwrite`, e.g.
`python src/pull_taq_retail.py --overwrite`. Ctrl-C stops a TAQ pull after the
days in flight finish, and saved days are kept.

**Windows.** `scripts/pull_taq_resumable.sh` needs bash (Git Bash or WSL). Or
just rerun `python src/pull_taq_retail.py` until it reports no failed days.

**WRDS limits.** WRDS dropped all of a user's sessions when one account held
about 7 at once. The TAQ pull uses 4 connections (`TAQ_N_WORKERS` in
`settings.py`, or `--workers`). Don't run two TAQ pulls on one account at the
same time.

### 3. Why our numbers diverge from Boehmer et al.

The pipeline implements the method the paper states, and the scale-free
statistics land close: order imbalance means and standard deviations match to
the third decimal, and every t-statistic, R2 and portfolio return is the right
size. The levels do not all match. Four divergences are known, and this section
is the full list, with the size of each and whether it is settled. They are
divergences from the *paper*; the checks against CRSP and against the panel's
own identities are separate, in Section 5.

| Divergence | Size | Status |
|---|---|---|
| Wider cross-section than the paper's | +9.7% stock-days | by design, understood |
| Average-price prints counted as retail | +4% retail volume | measured, kept by design |
| The paper never defines its regressor scaling | raw coefficients ~4x | not reconcilable |
| The paper also states the rule on a 0.01-cent grid | unknown | open, unmeasured |

**The sample is wider than the paper's.** Both summary tables use the one
sample Table I reports a single N for, stock-days with an identified retail
trade: 5.08M of the panel's 5.41M, against the paper's 4.63M ("over 4.6
million"; ~3,590 vs. ~3,000 stocks per day), partly because the CUSIP link
recovers stocks the WRDS link misses.

Trimming to the paper's breadth does not close the level gaps, it widens them,
because the stocks dropped are the small ones. Keeping the largest 3,000 stocks
a day takes mean retail volume from 88.4k shares to 96.7k against the paper's
84.9k, and mean total volume from 1.22M to 1.36M against 1.23M. What is stable
either way is the ratio: retail is 7.24% of volume across the whole panel and
7.12% among the largest 3,000, against the paper's 6.909%. So the levels are
not comparable across a different cross-section and the retail share is.

The odd-lot panel compares against TRF odd lots (`offex_odd_vol`,
`offex_odd_trd`, summed over the Z bins), which is what BJZZ's `oddvol` and
`oddtrd` count; the panel's own all-venue `odd_vol` is 8x larger and is used
only for the round-lot denominators.

**Average-price prints are counted as retail, which is the 4% gap.** Identified
retail volume runs about 4% above the paper's while total volume matches to
within 1%. BJZZ's logic is that Regulation NMS bars sub-penny limit prices, so a
sub-penny price on a TRF print means price improvement, and price improvement
means a retail order. That has two systematic exceptions. The paper handles
one, the midpoint of an odd-cent spread, by leaving 0.4 <= Z <= 0.6
unclassified. The other it does not mention: a print whose price is derived
from several executions rather than one, which lands on an arbitrary fraction
of a cent for arithmetic reasons that have nothing to do with retail price
improvement.

`trade_filter_sql()` keeps every trade with `tr_corr = '00'` between 9:30 and
16:00 and applies no sale-condition filter, so those prints are classified.
Measured on WRDS over 72 days (the second Tuesday of each month, 2010-2015),
TAQ sale conditions containing `B` or `W` are **4.91% of classified retail
volume but only 2.35% of its trades**, so they average 948 shares against
about 390 for the rest. Excluding them moves every Table I retail row from
+1.1% to +4.3% off the paper to within 1.4%, and lands the two scale-free
statistics almost exactly:

| | pipeline | excluding B/W | BJZZ |
|---|---|---|---|
| mean mrbvol | 44,285 (+4.3%) | 42,097 (-0.9%) | 42,481 |
| mean mrsvol | 44,106 (+4.0%) | 41,952 (-1.1%) | 42,430 |
| mean mrbtrd | 112.0 (+1.8%) | 109.4 (-0.5%) | 110 |
| mean mrstrd | 109.2 (+1.1%) | 106.6 (-1.3%) | 108 |
| avg retail trade size | 399.6 | 389.1 | 389.5 |
| retail share of volume | 7.239% | 6.883% | 6.909% |

Because these prints fall just above and just below a round penny with equal
probability, they inflate buys and sells together. That is why the order
imbalance matches the paper (`mroibvol` -0.037 vs. -0.038) while the levels do
not, and why the gap survived dropping `from_cusip` stock-days, dropping size
decile 1 and excluding odd lots.

Two caveats. The daily share is variable: mean 4.99%, median 4.51%, standard
deviation 2.19 points, range 1.32% to 11.72% across the 72 days, so the mean
is pinned to about 4.5-5.5% rather than to a point. And it trends up over the
sample, which matters for any comparison through time, including the
retail-share figure and the Task 5 regimes:

| | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 |
|---|---|---|---|---|---|---|
| B/W, % of retail volume | 2.63 | 4.64 | 3.96 | 4.91 | 6.48 | 7.38 |
| B/W, % of retail trades | 0.93 | 1.61 | 1.51 | 2.31 | 3.42 | 4.14 |
| avg shares per B/W print | 1,460 | 1,243 | 1,195 | 1,037 | 819 | 710 |

**The pipeline keeps these prints.** BJZZ never state which TRF prints they
keep, so excluding them would be an undocumented deviation from the paper
rather than a fix to it, and the Z-bin aggregates are built server-side
without the sale condition, so changing it would need a full TAQ re-pull. The
measurement above is recorded here instead, so the residual is attributed
rather than open. In the TAQ consolidated-trade spec `W` is an average-price
trade and `B` a bunched trade; both are priced off several executions, and the
`B`-only prints in the sample average 26,167 shares, so neither is retail
under any reading.

**The paper never defines its regressor's scaling.** Every BJZZ table
caption calls the regressor a "scaled marketable retail order imbalance"
measure, but no equation, caption or footnote in the paper says what the
scaling is, and the paper contains no sentence defining it. Equations (1)-(4)
define `mroibvol` and `mroibtrd` as `(buy - sell) / (buy + sell)`, which is
bounded in [-1, 1]; this pipeline regresses that measure on its original
scale, averaged over the five formation days.

The paper's own numbers show its Table III regressor is not on that scale.
BJZZ Table I puts the *daily* `mroibvol` quartiles at -0.301 and 0.217, an
interquartile range of 0.518, and averaging over a week shrinks the range
further. Table III nonetheless reports an interquartile range of 1.1888 for
`mroib(w-1)`, which the [-1, 1] measure cannot produce. So some rescaling
happens between Table I and Table III that the paper does not describe.

The consequence is that raw coefficients are not comparable: ours are about
4x the paper's, matching the 4.5x ratio of the two interquartile ranges
(1.1888 vs. our 0.2647). Coefficient x IQR is the comparable quantity, and it
is what `iqr_ret_diff_pct` reports in `_output/oib_fm_next_week.csv` and
`oib_fm_subgroups.csv`. t-statistics, R2, the horizon decay and the portfolio
returns are all scale-free and compare directly.

**The paper states the classification rule on a 0.01-cent grid (open).**
Section I.B states the rule as intervals: a retail sell if Z is in (0, 0.4), a
retail buy if Z is in (0.6, 1). That is what the pipeline implements, in
integer units of 1/10,000 of a cent, and `test_retail_classification.py` holds
the SQL and the polars code to it.

Section I.D, validating the rule against NASDAQ TRF data, states it
differently: the algorithm "identifies all subpenny trades with subpenny prices
between 0.61 and 0.99 cents inclusive as buy trades", and those "between 0.01
and 0.39" as sells. That enumerates Z on a grid of hundredths of a cent,
inclusive at both ends, rather than as an open interval.

On a four-decimal price the two statements are the same: {0.01 ... 0.39} is
exactly 0 < Z < 0.4, and {0.61 ... 0.99} is exactly 0.6 < Z < 1. They stop
agreeing when a price carries more than four decimals, which TAQ allows and
which `z_units_expr` is built to handle. A trade at Z = 0.605 or Z = 0.395 sits
inside the interval the pipeline uses but off the grid Section I.D enumerates,
so the pipeline classifies it where a literal reading of that sentence would
not.

This one is **unmeasured**. It biases the same way as the average-price prints,
in that the pipeline classifies more than the paper, so it is a candidate
contributor to the residual that is independent of them. Measuring it takes one
query: TRF volume split by whether `ROUND(price * 1e6) MOD 10000` is a multiple
of 100. That query is not in the repo.

**What matches.** Against BJZZ Table I, `mroibvol` mean/sd -0.037/0.465 (paper
-0.038/0.464) and `mroibtrd` -0.031/0.434 (-0.032/0.437), so the imbalance
measures agree to the third decimal even where the volume levels do not.

Against Tables III-VI (2010-2015, bid-ask returns), next-week `mroibvol`
t-statistic 18.4 (paper 15.6), interquartile return difference 9.4 bp/week
(10.9 bp), adjusted R2 3.75% (3.85%). The effect is significant through about 8
weeks and gone by 10-12, with no reversal, as in Table V. The one-week
value-weighted long-short return is 0.135% (t 4.0) vs. 0.092% (t 2.7), and
small-cap alpha 0.44% (0.40%). Our raw coefficients are ~4x the paper's because
our interquartile range of `mroib(w-1)` is 0.26 vs. their 1.19, and the paper
never defines the scaling behind that number, as above. Coefficient x IQR is
the comparable number.

### 4. How the data are built

**Classification** (`retail_classification.py`, BJZZ Section I.B). For a TRF trade
(TAQ `ex = 'D'`) at price P, let Z = 100 * mod(P, 0.01). It is a retail **sell**
if 0 < Z < 0.4 and a retail **buy** if 0.6 < Z < 1. Round pennies and
0.4 <= Z <= 0.6 are not classified. Both intervals are open, and Z is computed in
exact integer units, because ordinary float arithmetic gets the boundaries wrong:
`(10.006*100) % 1` is 0.6000000000000227, a false "buy". Trades with `tr_corr = '00'` from 9:30-16:00 are kept.

**Z bins, so other cutoffs need no re-pull.** The WRDS server groups each day's
trades by symbol, Z bin, and odd lot (exact `numeric` prices), and only these
small totals are downloaded. Off-exchange trades fall into 12 bins: `z0`
(round penny), `s1`..`s5` (Z in [0, 0.1) .. [0.4, 0.5)), `mid` (Z = 0.5), and
`b5`..`b1` (Z in (0.5, 0.6] .. (0.9, 1)). Each bin has `_trd`, `_vol`,
`_odd_trd` and `_odd_vol` columns. Sell bins include their lower edge and buy
bins their upper edge, so a cutoff of c tenths of a cent is exact:
`retail_measures(c)` in `retail_classification.py` sums `s1..sc` (sells,
0 < Z < c/10) and `b1..bc` (buys, Z > 1 - c/10). The panel uses `c = 4` (BJZZ)
and keeps the bin columns, so for example
`panel.with_columns(retail_measures(3, suffix="_c3"))` gives the 0.3/0.7 rule.

**Sample** (`build_retail_panel.py`, BJZZ Section I.A):
- CRSP common stocks (CIZ equivalent of share codes 10/11) on NYSE/Amex/Nasdaq
- |price| >= $1 at the previous month-end
- NYSE size deciles from firm-level market cap at the previous month-end
- `mroibvol = (mrbvol - mrsvol) / (mrbvol + mrsvol)` and the same for trades;
  null on days with no identified retail trades
- `*_rl` columns drop odd lots (< 100 shares), which appear on the tape only
  from Dec 2013, from both the retail trades and total volume (`vol - odd_vol`).
  They are consistent through time; the figure's "Round lots only" line uses them.

**Share classes.** Each share class (PERMNO) is its own stock, because order flow
is per traded security (e.g. BRK.A vs BRK.B, GOOG vs GOOGL). Firm-level market
cap (summed over the PERMCO) is used only for size deciles (`cap`; the
security's own is `cap_sec`). A TAQ symbol-day linked to two PERMNOs is
dropped, judged before any sample filter: the WRDS link maps the TDS symbol to
both of its share classes on 519 days in 2010-2011. Key uniqueness is asserted
for CRSP (permno, date), the monthly screens, the CUSIP link, and the final
panel, so a join that duplicates rows fails loudly.

**TAQ-CRSP link.** The WRDS daily link (`wrdsapps_link_crsp_taqm.taqmclink`)
ends 2024-12-31 and misses ~4% of CRSP common stocks (2-3% of market cap) in
every year, including Comcast (`CMCS A`). The panel uses the WRDS link where it
exists. Elsewhere it uses a CUSIP link from the TAQ daily master files, matched
on the symbol without spaces, using the latest master within 92 days (WRDS
has no master files for up to 74 days at a time in 2010). `from_cusip` flags
those stock-days (about 2.4% in every year). The CUSIP
link agrees with the WRDS link on 99.9% of WRDS-linked symbol-days (see
`_output/cusip_link_validation.csv`).

**Return predictability** (`oib_predictability.py`, BJZZ Section II.B). Every
trading day is a formation day, and a "week" is five trading days, so weeks
overlap as in the paper. The signal `mroib(w-1)` is the stock's mean daily
`mroibvol` (or `mroibtrd`) over the last five days. Returns are the CRSP return
and a bid-ask midpoint return: CRSP's total return with the close replaced by
the closing midquote at both ends, which keeps CRSP's split, dividend and
delisting adjustments. Fama-MacBeth regressions run one cross-section per day
with the Table III controls (past week, month and 6-month returns, turnover,
volatility, log size, log book-to-market), and the coefficient series gets
Newey-West (5 lags) t-statistics. Long-short portfolios are value-weighted
quintiles held for 1-12 weeks, with FF3 alphas and Hansen-Hodrick standard
errors (5k lags). The module docstring lists every definition. The daily
coefficient and portfolio series are saved, so subperiods need no rerun. The
regressor is `mroib(w-1)` on its original [-1, 1] scale; the paper's own
scaling is undefined, so see Section 3 before comparing raw coefficients.

**The update by regime** (`oib_regimes.py`, Task 5). The update period is split
at two events that bear on the measure: 2019-10-01, when the large brokers went
to zero commissions, and the end of the 2020-2021 retail boom. That gives four
regimes: the paper sample (2010-2015), after the paper (2016 to September
2019), zero commissions and the retail boom (October 2019 to 2021), and after
the boom (2022-2025). The cut dates are constants in the module, set from the
events and not from the results. The module reads the daily Fama-MacBeth
coefficients and long-short returns that `oib_predictability.py` saves, so it
reruns no regression. For each regime it reports the mean next-week coefficient
with its Newey-West t-statistic (all stocks, and the small and large size
terciles), the coefficient 1 to 12 weeks ahead, and the long-short return with
its FF3 alpha. A later regime is compared with the paper sample by regressing
the daily coefficients on regime dummies, so "smaller than 2010-2015" is tested
directly. `oib_regimes_statement.tex` states the result in a paragraph written
from the numbers.

Result (`mroibvol`, bid-ask returns, next week):

| Regime | Coefficient (t) | Different from 2010-2015? | Large stocks (t) | Long-short FF3 alpha (t) | Small-stock alpha (t) |
|---|---|---|---|---|---|
| Paper sample, 2010-2015 | 0.354% (18.4) | | 0.172% (4.5) | 0.119% (3.5) | 0.438% (13.4) |
| After the paper, Jan 2016-Sep 2019 | 0.210% (7.0) | smaller (t -4.0) | 0.142% (2.4) | 0.026% (0.6) | 0.209% (5.0) |
| Zero commissions and retail boom, Oct 2019-2021 | 0.413% (6.8) | no (t 0.9) | 0.275% (1.8) | 0.055% (0.7) | 0.303% (4.0) |
| After the boom, 2022-2025 | 0.329% (4.9) | no (t -0.4) | -0.035% (-0.3) | -0.018% (-0.2) | 0.177% (2.8) |

The paper's regression result held up. The coefficient fell by 40% in
2016-September 2019, the regime that contains the tick size pilot, and returned
to its 2010-2015 size after zero commissions and through the retail boom and
after it. It is carried by small stocks: among the largest third of stocks it
is not distinguishable from zero from October 2019 on. The value-weighted
long-short return did not hold up for all stocks. Its alpha is insignificant in
every regime after 2015, and stays significant among small stocks in all four.

**Earnings announcements** (`oib_earnings.py`). I/B/E/S quarterly EPS
announcements are linked to PERMNOs with the WRDS I/B/E/S-CRSP link (score <= 2).
Day 0 is the announcement date, or the next trading day for announcements at or
after 16:00. 98% of the dates are within a day of Compustat `rdq`. The surprise
is actual EPS minus the latest median forecast. The module reports imbalance
and abnormal retail volume share on days -10..+10, and market-adjusted CAR[0,1]
and CAR[2,20] by quintile of pre-announcement imbalance `mroib[-5,-1]`.
Quarterly Fama-MacBeth regressions cover the announcement return, the sign of
the surprise (logit, as in BJZZ Appendix Table AVIII) and the drift. It also
replicates BJZZ Table XI Panel H, an announcement-day interaction in the
next-week regression.

### 5. Checks

```bash
pytest src                         # unit tests (hand-constructed prints, panel joins)
RUN_WRDS_TESTS=1 pytest src        # + server-side SQL vs. Python on real TAQ trades
```

**Replication against the paper** (`test_replication.py`). With the exhibits on
disk, `pytest src` also compares the 2010-2015 results with the numbers the
paper prints. The tolerances are constants at the top of that file, one per
kind of statistic. They were written down after the replication was built.

| Paper table | What is compared | Tolerance | Largest gap |
|---|---|---|---|
| I | Means and standard deviations of volumes and trade counts | 5% | 4.2% |
| I | Medians and quartiles of volumes and trade counts | 10%, or one unit | 6.9% |
| I | Order imbalance: means and standard deviations; quartiles | 0.01; 0.02 | 0.006; 0.011 |
| I | Number of stock-days | 15% | 10.9% |
| III | Weekly return difference for an interquartile move, bid-ask returns | 25% | 14% |
| V | k-week coefficient as a fraction of the one-week coefficient | 0.15 | 0.10 |
| VI | Long-short returns and alphas, 7 horizons | 3 of our standard errors | 2.3 |

Tables III, IV and VI are also held to the paper's signs, significance and
ordering across size and price terciles. One comparison misses and is marked as
an expected failure, not given a wider tolerance: with CRSP returns the
Table III return difference is about a third below the paper's (0.074% against
0.114% a week for `mroibvol`).

**Data validation** (`validate_panel.py`, `doit validate_panel`). The unit tests
check the code on inputs we built. Validation checks the panel against things
the pipeline did not produce. It runs right after the panel is built and exits
non-zero if a check fails, so `doit` builds no exhibit from a panel that failed.
With the panel on disk, `pytest src` also holds each check to its tolerance.

| Check | Tolerance |
|---|---|
| TAQ regular-hours volume / CRSP daily volume, yearly median | 0.75 to 1.00 |
| Stock-days with TAQ volume more than 2% above CRSP | at most 2% (a flag, see below) |
| Correlation of log TAQ and log CRSP volume | at least 0.95 |
| The 12 sub-penny bins sum to off-exchange volume and trades | every stock-day |
| Retail <= sub-penny <= off-exchange <= all volume | every stock-day |
| Order imbalance in [-1, 1]; retail share in [0, 1] | every stock-day |
| CRSP common-stock days matched to TAQ | at least 85% |
| Matched stock-days removed by the $1 price screen | at most 10% |
| CRSP trading days missing from the panel | none |
| Daily share of CRSP common stocks in the panel | at least 80% on every day |

TAQ volume is summed over 9:30-16:00 trades, so it should sit a little below
CRSP's full-day volume (no closing auction, no extended hours) and almost never
above it. The tolerances are constants in `TOLERANCES`, each with its reason,
and were fixed before the checks were run on the data. Two more checks only
flag: stock-days with no CRSP volume, and days when coverage moves more than 3
points. The exhibits are a table of every check, the volume reconciliation by
year and by size decile, the filter-by-filter counts, and a figure of volume
and coverage through time.

**What the checks found** (2010-2025). Every stop check passes. The yearly
median of TAQ over CRSP volume runs from 0.87 to 0.96, the identities hold on
all 14.4 million stock-days, 98.9% of CRSP common-stock days match to TAQ, the
$1 screen removes 4.9%, and no trading day is missing.

One check failed as first written: TAQ volume is more than 2% above CRSP on
9.1% of stock-days. 92% of those stock-days are in the smallest size decile or
on one of the 34 early-close days, and elsewhere the share is 1.1%. The cause
is in the TAQ pull, in two parts:

- It counts the exchanges' official-open records (sale condition `Q`) as
  trades. They repeat the opening auction's shares. `doit check_official_open`
  measures this on eight sample days: without those records, the share of
  stock-days above CRSP falls from 8.2% to 1.8%.
- It keeps a 9:30-16:00 window on days that close at 13:00, so it takes in
  three hours of after-hours trades.

The official-open records affect total volume and trade counts only. They are
1.9% of the average stock-day's volume (3.7% in the smallest decile), and the
average retail share would be 9.7% instead of 9.5% without them. Order
imbalance uses off-exchange prints, which have no official-open records. On
the early-close days, the retail trades do include the after-hours prints.
Removing either needs a new TAQ pull, so this check now flags instead of
stopping the pipeline. Its tolerance is unchanged.

Two more flags have known causes. Coverage moves more than 3 points on
2011-11-25 and back on 2011-11-28 (an early close, when fewer small stocks
trade), and falls on 2020-04-01, when the $1 screen removes the stocks that
ended March 2020 below $1. The last flag, 0.19% of panel stock-days with no
CRSP volume to compare against, has not been examined.

These checks compare the panel with CRSP and with its own identities. For how
the panel's numbers compare with the paper's, and the four known divergences,
see Section 3.

### 6. Extension: when did the BJZZ signing rule break?

BJZZ validate the sub-penny rule against proprietary NASDAQ TRF data for
October 2010 and report that it signs 98% of trades correctly (Section I.D).
Barber, Huang, Jorion, Odean and Schwarz later put the same rule at about 72%,
against about 95% for signing on the NBBO midpoint. Both are single points in
time, a decade apart, and neither says when the rule decayed.

`signing_divergence.py` fills in the middle from public TAQ. Every TRF trade on
a sampled day is signed twice, by the sub-penny rule and by the NBBO midpoint,
and the series is the monthly share of trades the two sign **oppositely**,
among the trades both of them sign. Round-penny prints (about 82% of the tape),
prints exactly on the midpoint (about 21%) and prints with no usable quote
(under 0.05%) are outside that denominator.

**Source.** `taqm_YYYY.wct_YYYYMMDD` is WRDS Consolidated Trades with the
prevailing NBBO already matched (`nbb`, `nbo`, `qtime`), so there is no as-of
join to write and no quote data to move. Both rules are applied and counted on
the server; only a per-stock-day contingency table is downloaded. `wct` is a
near-complete copy of `ctm`, 26,708,215 rows against 26,708,781 on 2015-01-02.

**Sample.** The 2nd, 3rd and 4th Tuesday of each month, sliding to the nearest
trading day when a Tuesday is a holiday: 576 days over 2010-2025, three per
month with no gaps. Tuesdays extend the "second Tuesday of each month"
convention Section 3 already uses, and avoid holiday-adjacent Mondays and
Fridays and triple-witching Fridays. The cross-section is complete on each
sampled day, so no stocks are sampled; the panel's screens then apply, as for
every other exhibit.

**Reading the number.** This is a *disagreement* rate, not an accuracy rate.
Neither rule is ground truth in TAQ, and when they differ the series cannot say
which is wrong. The two papers do bracket it, though. Signs are binary, so two
rules differ exactly when one of them is wrong, and treating the errors as
independent gives `P(differ) = a(1-b) + (1-a)b` for error rates `a` and `b`.
BJZZ's 98% against midpoint signing's 95% therefore implies about **7%**
disagreement, not 2%: the midpoint rule's own 5% error rate contributes. Barber
et al.'s 72% implies about **30%**. Both levels are drawn on the figure.
Correlated errors -- both rules misreading the same hard trades -- would put
the true implied levels below the drawn ones.

**What it shows.** The disagreement rate runs from **8.1%** in late 2010 to
**33.4%** in 2025, over 1.14 billion signed trades. It sits near the level BJZZ
imply at the start and passes the level Barber et al. imply around 2019, so the
two papers' point estimates are consistent with one continuous drift rather
than a sudden break. Annual means:

| | 2010 | 2012 | 2014 | 2016 | 2018 | 2020 | 2022 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|
| All prints | 8.1% | 11.6% | 14.0% | 16.0% | 25.1% | 24.7% | 22.9% | 28.7% | 33.4% |
| Excluding `W`/`B` | 7.3% | 10.9% | 11.5% | 12.8% | 23.8% | 24.2% | 21.9% | 28.3% | 32.9% |
| Equal-weighted | 13.7% | 15.0% | 17.2% | 21.2% | 31.1% | 30.5% | 28.2% | 32.6% | 37.0% |

Three things stand out. The **equal-weighted rate is always the higher one**, by
5 points or more, so the rule fails worst in the stocks that trade least. The
rise is **not monotonic**: it peaks in 2019, falls through the retail boom of
2020-2021, and resumes afterwards. And the share of TRF prints landing exactly
on the midpoint doubles over the sample, from 18% to 36%, which is the
mechanism -- a trade at the midpoint carries no sub-penny signal for BJZZ to
read, and the rule's remaining signal comes from a shrinking slice of the tape.

**The average-price line.** The figure repeats the series with `W` and `B`
prints removed. Those prints are priced off several executions, so their
sub-penny fraction is an arithmetic artefact rather than price improvement, and
Section 3 leaves open how much of this replication's residual they explain. The
gap between the two lines is a direct read on their contribution to the
disagreement.

**Caveats.** Three days a month is a sample: month-to-month movement is partly
noise and the trend is the result, with `n_trades_signed` recording the
precision. `wct` carries no `tr_corr` column, so the corrected-trade screen
`trade_filter_sql()` applies cannot be repeated here, though the row count
above indicates `wct` is already filtered that way. BJZZ validated on NASDAQ TRF
data alone while this covers every TRF print, which is one reason the observed
series starts above the implied level.

The write-up is the chartbook page `02_signing_divergence`, built by
`doit run_notebooks` and `doit build_chartbook_site`.

### 7. The report

`reports/retail_flow.tex` is the project's LaTeX document, and `doit` compiles
it to `reports/retail_flow.pdf`. Nothing in it is typed by hand:

- Every number in the text is a LaTeX macro. `build_report.py` computes each
  one from the tables in `_output/` and writes them to
  `_output/report_numbers.tex`. The three tables in the text come from the same
  script.
- The appendix reads every table and figure the pipeline writes straight from
  `_output/`, each with a line on what it shows. That includes the extension
  (Section 6), which has its own section in the text and its figure in the
  appendix, so the report is the project's single LaTeX document.
- `test_build_report.py` fails if the report uses a number the script does not
  define, or if a table or figure in `_output/` is missing from the report.

The report's two side analyses, `weekly_imbalance.py` and `tick_size_pilot.py`,
run on the built panel as part of `doit`. `reports/weekly_imbalance.md` and
`reports/tick_size_pilot.md` describe earlier runs of the same scripts on the
unscreened TAQ files, so their numbers differ from the report's. The pilot
script's regression step is not part of the pipeline: it stops on the real data
(see `task_tick_size_pilot` in `dodo.py`).

## Project template

The rest of this README describes the cookiecutter-chartbook template. The
template's example notebook is not part of the default `doit` run; run it by name.

### Other commands

#### Unit Tests and Doc Tests

You can run the unit test, including doctests, with the following command:
```
pytest --doctest-modules
```

You can build the documentation with:
```
rm ./src/.pytest_cache/README.md
jupyter-book build -W ./
```
Use `del` instead of rm on Windows


#### Setting Environment Variables

You can [export your environment variables](https://stackoverflow.com/questions/43267413/how-to-set-environment-variables-from-env-file)
from your `.env` files like so, if you wish. This can be done easily in a Linux or Mac terminal with the following command:
```bash
set -a  # automatically export all variables
source .env
set +a
```
On Windows (PowerShell):
```powershell
Get-Content .env | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') } }
```

### Formatting

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting Python code.

```bash
# Auto-fix linting issues (e.g., unused imports, undefined names)
ruff check . --fix

# Format code (consistent style, spacing, line length)
ruff format .

# Sort imports, then fix linting issues, then format
ruff format . && ruff check --select I --fix . && ruff check --fix .
```

- `ruff check --fix` applies safe auto-fixes for linting violations
- `ruff format` formats code similar to Black
- `--select I` targets only import sorting rules (isort-compatible)

### General Directory Structure

 - The `assets` folder is used for things like hand-drawn figures or other
   pictures that were not generated from code. These things cannot be easily
   recreated if they are deleted.

 - The `_output` folder, on the other hand, contains dataframes and figures that are
   generated from code. The entire folder should be able to be deleted, because
   the code can be run again, which would again generate all of the contents.

 - The `data_manual` is for data that cannot be easily recreated. This data
   should be version controlled. Anything in the `_data` folder or in
   the `_output` folder should be able to be recreated by running the code
   and can safely be deleted.

 - I'm using the `doit` Python module as a task runner. It works like `make` and
   the associated `Makefile`s. To rerun the code, install `doit`
   (https://pydoit.org/) and execute the command `doit` from the `src`
   directory. Note that doit is very flexible and can be used to run code
   commands from the command prompt, thus making it suitable for projects that
   use scripts written in multiple different programming languages.

 - I'm using the `.env` file as a container for absolute paths that are private
   to each collaborator in the project. You can also use it for private
   credentials, if needed. It should not be tracked in Git.

### Data and Output Storage

I'll often use a separate folder for storing data. Any data in the data folder
can be deleted and recreated by rerunning the PyDoit command (the pulls are in
the dodo.py file). Any data that cannot be automatically recreated should be
stored in the "data_manual" folder. Because of the risk of manually-created data
getting changed or lost, I prefer to keep it under version control if I can.
Thus, data in the "_data" folder is excluded from Git (see the .gitignore file),
while the "data_manual" folder is tracked by Git.

Output is stored in the "_output" directory. This includes dataframes, charts, and
rendered notebooks. When the output is small enough, I'll keep this under
version control. I like this because I can keep track of how dataframes change as my
analysis progresses, for example.

Of course, the _data directory and _output directory can be kept elsewhere on the
machine. To make this easy, I always include the ability to customize these
locations by defining the path to these directories in environment variables,
which I intend to be defined in the `.env` file, though they can also simply be
defined on the command line or elsewhere. The `settings.py` is responsible for
loading these environment variables and doing some preprocessing on them.
The `settings.py` file is the entry point for all other scripts to these
definitions. That is, all code that references these variables and others are
loaded by importing `config`.

### Naming Conventions

 - **`pull_` vs `load_`**: Files or functions that pull data from an external
 data source are prepended with "pull_", as in "pull_fred.py". Functions that
 load data that has been cached in the "_data" folder are prepended with "load_".
 For example, inside of the `pull_CRSP_Compustat.py` file there is both a
 `pull_compustat` function and a `load_compustat` function. The first pulls from
 the web, whereas the other loads cached data from the "_data" directory.


### Dependencies and Virtual Environments

#### Working with `pip` requirements

This project uses `pip` with a virtual environment. Install requirements with:
```bash
pip install -r requirements.txt
```

To update the requirements file after adding new packages:
```bash
pip freeze > requirements.txt
```

