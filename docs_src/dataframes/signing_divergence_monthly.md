## Description

Monthly disagreement between the two ways of signing an off-exchange trade in
TAQ, from October 2010 to October 2025.

Every trade reported to a FINRA trade reporting facility (TAQ `ex = 'D'`) on a
sampled day is signed twice:

- **BJZZ sub-penny rule.** With `Z = 100 * mod(P, 0.01)`, a sell if `0 < Z < 0.4`
  and a buy if `0.6 < Z < 1`; round pennies and the half-penny are unsigned.
- **NBBO midpoint.** A buy if the trade prints above the prevailing national
  best bid-offer midpoint, a sell if below, unsigned if exactly on it.

`disagree_rate` is the share of trades the two rules sign *oppositely*, among
the trades both of them sign. It is a disagreement rate, not an accuracy rate:
neither rule is ground truth in TAQ.

Source is `taqm_YYYY.wct_YYYYMMDD`, WRDS Consolidated Trades with the prevailing
NBBO already matched, so no quote data is transferred and no as-of join is
needed. Trades are signed and counted on the WRDS server; only the per-stock-day
contingency table comes back.

**Sample.** The 2nd, 3rd and 4th Tuesday of each month, sliding to the nearest
trading day when a Tuesday is a market holiday (576 days). CRSP common stocks
passing the retail panel's screens, so prior month-end price at least $1 and a
PERMNO from either the WRDS TAQ-CRSP link or the CUSIP link.

**Caveats.** Three days a month is a sample, so month-to-month movement is
partly noise and the trend is the result; `n_trades_signed` records the
precision. `wct` carries no `tr_corr` column, so the corrected-trade screen the
main TAQ pull applies cannot be repeated here, though `wct` appears already
filtered that way.

## Data Dictionary

- **month**: `date` First day of the calendar month.
- **disagree_rate**: `float64` Trades signed oppositely by the two rules, over trades both rules sign. Pooled across the month.
- **disagree_rate_ex_bw**: `float64` The same, excluding average-price and bunched prints (TAQ sale conditions `W` and `B`).
- **disagree_rate_ew**: `float64` Mean of the per-stock-day disagreement rate, so each stock-day counts equally rather than by trade count.
- **n_trades_signed**: `int64` Trades both rules signed, the denominator of `disagree_rate`.
- **n_stocks**: `uint32` Distinct PERMNOs in the month.
- **n_days**: `uint32` Sampled trading days in the month, normally three.
- **unsigned_bjzz_share**: `float64` Share of all TRF trades the sub-penny rule leaves unsigned, mostly round-penny prints.
- **at_midpoint_share**: `float64` Share of all TRF trades printing exactly on the NBBO midpoint.
- **no_quote_share**: `float64` Share of all TRF trades with a missing, zero or crossed quote.
