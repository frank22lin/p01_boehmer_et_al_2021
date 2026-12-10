# How the Tick Size Pilot affected retail trade classification

> **Note.** The tables and figure in this note come from an earlier run of the script on a raw TAQ archive outside the pipeline, so they differ from the report's. `doit` runs the same script on the screened panel; its results are in `reports/retail_flow.tex` and its figure is `_output/tick_pilot_panel_monthly.png`.

From January 2016 through September 2019, 942 daily TAQ files cover the pre-pilot, rollout, pilot and post-pilot periods. The outcome is the fraction of off-exchange share volume that the Boehmer, Jones, Zhang and Zhang (BJZZ) price rule identifies as a retail buy or sell. This is a measure of classification coverage. The data do not identify the total number of shares actually traded by retail investors.

## Results from the TAQ archive

| FINRA assignment | Linked securities | Before | During | After | Change during pilot relative to control |
|---|---:|---:|---:|---:|---:|
| Control | 985 | 21.76% | 27.55% | 30.20% | 0.00 pp |
| G1, nickel quotes | 332 | 20.64% | 18.55% | 22.04% | −7.89 pp |
| G2, nickel quotes and trades | 329 | 20.95% | 15.88% | 32.57% | −10.87 pp |
| G3, G2 plus trade-at rule | 320 | 21.40% | 16.60% | 29.51% | −10.60 pp |

The control share rose 5.80 percentage points during the pilot. G2 fell 5.08 points and G3 fell 4.80. G1 also declined relative to control, which leaves smaller incremental gaps of 2.99 and 2.71 points for G2 and G3 relative to G1. All three treatment groups allowed specified exceptions. One relevant G2/G3 exception permitted retail orders receiving at least half a cent of improvement. A price exactly at the half-penny goes unsigned under BJZZ. Changes in execution prices, trading venues and the mix of trading can all affect the measured share. [SEC group definitions](https://www.sec.gov/data-research/tick-size-pilot-program)

![Monthly share of off-exchange volume classified by BJZZ for each FINRA group, TAQ archive run](tick_pilot/tick_pilot_raw_monthly.png)

To check whether large stocks or changes in the sample drove the result, we also gave every stock equal weight and required positive off-exchange volume in all three comparison periods. Among these 1,716 stocks, the pre-to-during changes relative to control were −3.71 points in G1, −14.87 in G2 and −12.00 in G3. Requiring post-pilot observations selects surviving names. Both specifications give descriptive differences, without a formal test of the pilot's causal effect. [Equal-weight results](tick_pilot/tick_pilot_raw_balanced.csv)

## Sample and weighting

- **Periods.** Pre covers January–September 2016. October 2016 is reported separately because assignment took effect in stages. During covers November 2016–September 2018. Post covers October 2018–September 2019, ending before the project's zero-commission regime. [NYSE rollout schedule](https://www.nyse.com/publicdocs/nyse/markets/nyse/Tick_Pilot_Rollout_and_Industry_Test.pdf) · [Federal Register termination dates](https://www.govinfo.gov/content/pkg/FR-2018-10-05/pdf/2018-21678.pdf)
- **Cohort.** Match the ticker and share-class suffix in FINRA's October 28 roster to its permanent CRSP identifier (PERMNO) on the entry's effective date, then follow that identifier in both directions. The archive supplied an unambiguous link for 1,966 of 2,395 roster entries (82.1%). Another 428 lacked a match and one symbol had two candidate identifiers. The roster includes exchange test symbols. The raw sample uses available WRDS links. The built-panel run additionally uses same-day CUSIP fallback links when present and applies the project's CRSP eligibility and price screens. Group membership for the volume comparison stays fixed even if a security subsequently exits the pilot. [FINRA assignment roster](https://www.finra.org/sites/default/files/Tick_Pilot_Test_Group_Assignments.txt)
- **Volume.** On each stock-day the numerator sums the BJZZ buy and sell price bins. The denominator includes every off-exchange share, including round- and half-penny prints. Each monthly or period estimate divides the pooled numerator by the pooled denominator. The control-adjusted change subtracts the control group's pre-to-during change from each group's change. [Monthly numerators, denominators and stock counts](tick_pilot/tick_pilot_raw_monthly.csv) · [Period totals](tick_pilot/tick_pilot_raw_periods.csv)

## Predictability rerun

The built-panel run re-estimates the project's four one-week Fama–MacBeth specifications over January 2016–September 2019. It uses both volume- and trade-count imbalance, both CRSP close and midpoint returns, and the project's lagged controls. Each restricted fit drops a stock's formation observation whenever its five-trading-day signal window contains a day the daily TAQ master flagged it as active in G2 or G3. This handles staggered entry, exits and the first four trading days after the pilot. Other stocks stay in the regressions. Daily TAQ-to-PERMNO link counts are saved for auditing.

The comparison pairs the daily slopes on dates when both cross sections meet the project's 50-stock minimum. Output reports the two average slopes, their difference, Newey–West t-statistics with five lags, days retained and observations excluded. The TAQ-only archive contains no stock returns or accounting controls. The empirical predictability estimate therefore remains pending. The executable regression path was checked on synthetic stock-day data.

## Reproduce

From the repository root in the project's Python environment, run the following with the built data available through `DATA_DIR`. The normal command reads `taq_retail`, `retail_panel`, `crsp_daily`, `comp_funda.parquet`, `ccm_link.parquet`, daily TAQ masters for 2016–2018 and either the project's CUSIP link or CRSP security history. It fetches FINRA's public roster. Supply `--assignments PATH` for an offline copy of the pipe-delimited file.

```powershell
python src/tick_size_pilot.py
python -m pytest -q src/test_tick_size_pilot.py
```

To reproduce the descriptive results here directly from the downloaded archive, run the following. The script writes aggregate CSVs, a monthly chart and link diagnostics under `OUTPUT_DIR` (`_output` by default). Raw-archive outputs and screened-panel outputs have distinct filenames.

```powershell
python src/tick_size_pilot.py --taq-zip "$HOME\Downloads\taq_retail-selected.zip" --volume-only
```
