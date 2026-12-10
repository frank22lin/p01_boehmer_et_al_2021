# How weekly aggregation changes the retail order-imbalance signal

> **Note.** The tables and figure in this note come from an earlier run of the script on a raw TAQ archive outside the pipeline, so they differ from the report's. `doit` runs the same script on the screened panel; its results are in `reports/retail_flow.tex` and its figure is `_output/weekly_panel.png`.

Pooling identified buy and sell shares across five sessions replaced **23.6% of the long-quintile names and 23.9% of the short-quintile names** selected by the project's current signal in 2010–2015. The signal even reversed direction in 13.0% of stock-windows. Simply summing the five daily ratios had a much smaller effect on portfolio membership, despite a much larger effect on the signal's numerical scale.

## Why the replication needs this comparison

Boehmer, Jones, Zhang and Zhang report an interquartile range (IQR) of **1.1888** for weekly share-volume imbalance in Table III. The project averages the available daily imbalance ratios over five market sessions. A difference in units changes the regression coefficient, so the width of the signal alone tells us little about changes in predictive power. A difference in which stocks are selected has a separate economic interpretation. [Published paper, Table III](https://doi.org/10.1111/jofi.13033)

| Weekly signal | Formula | 2010–2015 IQR | 2016–2024 IQR |
|---|---|---:|---:|
| Mean daily imbalance (project baseline) | Sum of daily ratios divided by days with identified flow | 0.2894 | 0.2294 |
| Sum of daily imbalances | Sum of those same daily ratios | 1.3996 | 1.1309 |
| Pooled share imbalance | Total net identified buying divided by total identified volume | 0.3210 | 0.2582 |

A daily ratio is identified buys minus sells divided by identified buys plus sells, measured in shares. The pooled ratio therefore weights a day by its identified volume. For example, four days with 9 buys and 1 sell each, followed by a day with 0 buys and 100 sells, give a daily mean of **+0.44** and a pooled ratio of **−0.486**. That week has four buying days and more shares sold than bought overall.

## Which names move?

Each formation day, the highest fifth of stocks forms the long portfolio and the lowest fifth forms the short portfolio. Retention below is the fraction of baseline assignments that stay in the same tail after the signal changes. Each stock–date assignment receives equal weight.

| Formation period | Alternative to daily mean | Long names retained | Short names retained | Opposite sign |
|---|---|---:|---:|---:|
| 2010–2015 | Daily sum | 96.8% | 93.6% | 0.0% |
| 2010–2015 | Pooled shares | 76.4% | 76.1% | 13.0% |
| 2016–2024 | Daily sum | 98.4% | 98.5% | 0.0% |
| 2016–2024 | Pooled shares | 75.4% | 73.9% | 13.8% |

**Holding the number of signed days fixed separates scaling from weighting.** In 2010–2015, 84.9% of stock-windows had identified flow on all five days. On that subset the daily sum is exactly five times the mean, both tails retain 100% of their assignments, and the IQR moves from 0.2545 to 1.2724. On a fixed regression sample, scaling a regressor by five divides its slope by five and preserves its slope-times-IQR effect. Pooling shares on the same five-day subset still reverses 12.5% of signs and retains only 77.4% of long assignments and 76.9% of short assignments.

The sum is the closest of the three constructions to the paper's reported IQR in its sample period. The archive uses a broader universe, and the authors' exact implementation was not verified. These results establish sensitivity of the signal and portfolio membership. Realized returns and portfolio turnover over time are separate outcomes.

![Annual interquartile ranges and agreement between portfolio assignments, TAQ archive run](weekly_imbalance/weekly_archive.png)

## Data and reproducibility

- **Universe.** The completed archive run uses 19,693,726 overlapping PERMNO-level formation windows, including 7,082,916 in 2010–2015. It includes stocks and other linked securities available in the raw TAQ aggregates. It precedes the project panel's common-stock and prior-month price screens and the regressions' accounting controls. Unlinked securities and ambiguous daily symbol links are excluded. The archive's embedded WRDS linkage ends in 2024. The panel workflow can extend through 2025 using the project's CUSIP fallback.
- **Timing.** Formation uses the latest five market sessions, ending on the observed stock-day. A stock with zero identified flow on the formation date can still have a valid trailing signal. Missing stock-days do not extend the lookback. The first four sessions are omitted when earlier history is unavailable. The archive session list is checked against the NYSE calendar. Formation is daily, so counts refer to overlapping windows.
- **Estimation.** The IQR is the pooled 75th percentile minus the pooled 25th percentile across valid stock-windows, with linear interpolation. Quintiles use the project's ordinal-rank rule with PERMNO as the tie-breaker. The five-signed-day comparison reranks both signals inside that same subset each day. An opposite sign means strictly positive under one construction and strictly negative under the other. A name leaving a tail need only move to another quintile. [IQR and observation counts](weekly_imbalance/weekly_archive_iqr.csv) · [Tail retention, rank correlation and sign reversals](weekly_imbalance/weekly_archive_ranks.csv)

Run from the repository root with the project requirements installed. To reproduce the reported exhibits from the raw archive on Windows:

```powershell
python src/weekly_imbalance.py --taq-zip "$HOME\Downloads\taq_retail-selected.zip"
```

To run on the project's screened equity panel, point `DATA_DIR` at the built data and use:

```powershell
python src/weekly_imbalance.py --start-year 2010 --end-year 2025
python -m pytest -q src/test_weekly_imbalance.py
```

Outputs go to `OUTPUT_DIR` by default. Use `--output-dir` to override it. The code emits separate archive and panel filenames and runs independently of the Tick Size Pilot branch.
