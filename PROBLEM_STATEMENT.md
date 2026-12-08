# Problem Statement

## Order Flow and Market Microstructure

### 1. Tracking Retail Investor Activity

Most U.S. retail equity orders never reach an exchange. They are sold to wholesalers—Citadel Securities, Virtu, and a few others—who internalize them and report the prints to a FINRA trade reporting facility with a small amount of sub-penny price improvement. This paper turns that piece of plumbing into a measurement device: an off-exchange print whose price sits just below a round penny is a retail buy, just above it is a retail sell. Out of public data comes a signed retail order-flow series for every U.S. stock, and it is now the standard retail-flow proxy in academic work and on trading desks alike.

The pipeline is a TAQ exercise end to end: read daily TAQ trades, keep the off-exchange prints, classify each one by the sub-penny remainder of its price, aggregate signed volume to the stock-day, and then ask whether the resulting order imbalance predicts returns over the following weeks.

## Tasks

1. **Build the retail trade panel.** Classify retail buys and sells in daily TAQ over the paper's sample, and report retail volume share by size decile and through time, with a summary table and a time-series figure. *(This is the data-cleaning deliverable.)*
2. **Replicate the descriptive results on retail order imbalance:** its persistence, its cross-sectional distribution, and how it varies with firm size and share price.
3. **Replicate the main predictability result:** weekly portfolio sorts on retail order imbalance and the matching Fama-MacBeth regressions, including the horizon over which the effect decays.
4. **Replicate the earnings-announcement evidence:** retail order imbalance in the days around announcements and its relation to the announcement return.
5. **Update:** extend the panel through the most recent TAQ year and ask whether the predictability survived the move to zero commissions in 2019 and the retail boom of 2020–2021.

## Data Sources (all on WRDS)

- Daily TAQ (`taqmsec`)
- CRSP daily and monthly stock files
- IBES or Compustat for announcement dates
- Fama-French factors

## Notes

- Daily TAQ is big. Build one year on a subset of stocks first and only then scale up; this is a natural WRDS Cloud or Midway job (week 6).
- The classification rule is simple enough to state in a sentence and easy to get subtly wrong. Write unit tests against hand-constructed prints before running anything at scale.
- Later work disputes how much retail flow the rule actually captures. Comparing your volume shares against the paper's, and against the later critiques, is a good use of the "own exhibit" requirement.

## Citation

Boehmer, Ekkehart, Charles M. Jones, Xiaoyan Zhang, and Xinran Zhang. "Tracking Retail Investor Activity." *The Journal of Finance* 76, no. 5 (2021): 2249–2305. <https://doi.org/10.1111/jofi.13033>

Working paper: <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2822105>
