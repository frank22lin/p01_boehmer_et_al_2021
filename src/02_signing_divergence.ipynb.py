# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02. When did the BJZZ signing rule break?
#
# Boehmer, Jones, Zhang and Zhang identify retail trades by the fraction of a
# penny in the price of an off-exchange print. For a trade reported to a FINRA
# trade reporting facility at price $P$, let
#
# $$Z = 100 \cdot \left(P \bmod 0.01\right)$$
#
# The trade is a marketable retail **sell** if $0 < Z < 0.4$ and a **buy** if
# $0.6 < Z < 1$. The logic is that Regulation NMS bars sub-penny limit prices,
# so a sub-penny execution means price improvement, and price improvement means
# a retail order that a wholesaler filled just inside the quote.
#
# Validating against proprietary NASDAQ TRF data for October 2010, BJZZ report
# the rule signs **98%** of trades correctly. Barber, Huang, Jorion, Odean and
# Schwarz later put the same rule at about **72%**, against about **95%** for
# simply comparing the price to the NBBO midpoint.
#
# Both numbers are single points in time, and they are a decade apart. This page
# fills in what happened in between, using only public TAQ.

# %% [markdown]
# ## What is measured
#
# Every TRF trade on a sampled day is signed twice: once by the BJZZ sub-penny
# rule, once by the NBBO midpoint (buy above the midpoint, sell below). The
# series is the share of trades the two rules sign **oppositely**, among the
# trades both of them sign.
#
# Three things that are deliberately excluded from the denominator:
#
# * Round-penny prints, which BJZZ leaves unsigned. These are the bulk of the
#   tape, about 82% of TRF trades.
# * Prints exactly on the midpoint, which the midpoint rule cannot sign. About
#   21% of TRF trades.
# * Prints with no usable quote, which is negligible (under 0.05%).
#
# **This is a disagreement rate, not an accuracy rate.** Neither rule is ground
# truth in TAQ, and the series cannot say which one is wrong when they differ.
# What makes it readable is that the two papers bracket it: two rules disagree
# exactly when one of them is wrong, so published accuracies imply a
# disagreement level the series can be compared against.

# %%
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path.cwd() / "src") if Path("src").exists() else str(Path.cwd()))

from settings import config
from signing_divergence import (
    BARBER_BJZZ_ACCURACY,
    BJZZ_ACCURACY_2010,
    implied_disagreement,
)

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
m = pl.read_parquet(OUTPUT_DIR / "signing_divergence_monthly.parquet")
m.head()

# %% [markdown]
# ## The two reference levels
#
# Signs are binary, so two rules differ exactly when one of them is wrong: if
# both err on the same trade, both flip and they agree again. Treating the
# errors as independent,
#
# $$P(\text{differ}) = a(1-b) + (1-a)b$$
#
# for error rates $a$ and $b$. That is what turns each paper's reported accuracy
# into a level on the chart. Note this is *not* $1 - \text{accuracy}$: midpoint
# signing's own 5% error rate contributes, so BJZZ's 98% implies about 7%
# disagreement rather than 2%.

# %%
for label, accuracy in [("BJZZ 2010", BJZZ_ACCURACY_2010), ("Barber et al.", BARBER_BJZZ_ACCURACY)]:
    print(f"{label}: {accuracy:.0%} accurate -> {implied_disagreement(accuracy):.1%} disagreement implied")

# %% [markdown]
# ## The series

# %%
from IPython.display import Image

Image(filename=str(OUTPUT_DIR / "signing_divergence.png"))

# %% [markdown]
# ## Reading the chart
#
# The orange line repeats the measurement with average-price and bunched prints
# (TAQ sale conditions `W` and `B`) removed. Those are prints whose price is
# derived from several executions, so their sub-penny fraction is an arithmetic
# artefact rather than evidence of price improvement, and BJZZ's logic does not
# apply to them. README section 3 attributes about 4% of this replication's
# identified retail volume to them and leaves open how much of the residual they
# explain. The gap between the two lines here is a direct read on that: it is
# the part of the disagreement those prints alone account for.

# %%
ends = pl.concat([m.sort("month").head(1), m.sort("month").tail(1)])
ends.select("month", "disagree_rate", "disagree_rate_ex_bw", "n_trades_signed", "n_stocks")

# %% [markdown]
# ## What the series shows
#
# Three findings, none of which a single-point validation could have produced.
#
# **The drift is continuous, not a break.** The rate starts near the level BJZZ
# imply and crosses the level Barber et al. imply around 2019. Two point
# estimates a decade apart are consistent with one long slide.
#
# **The rule fails worst where stocks trade least.** The equal-weighted rate
# sits five or more points above the trade-weighted one in every year, so a
# study weighting stocks equally inherits more signing error than these
# headline numbers suggest.
#
# **The rise is not monotonic.** It peaks in 2019, falls through the retail
# boom of 2020-2021, and resumes afterwards -- the opposite of what a story
# about retail volume driving the decay would predict.

# %%
annual = (
    m.with_columns(year=pl.col("month").dt.year())
    .group_by("year")
    .agg(
        all_prints=pl.col("disagree_rate").mean(),
        ex_avg_price=pl.col("disagree_rate_ex_bw").mean(),
        equal_weighted=pl.col("disagree_rate_ew").mean(),
        at_midpoint=pl.col("at_midpoint_share").mean(),
    )
    .sort("year")
)
annual.with_columns(pl.col(pl.Float64).round(3))

# %% [markdown]
# The last column is the mechanism: the share of TRF prints landing exactly on
# the midpoint doubles over the sample. A trade at the midpoint carries no
# sub-penny signal at all, so the rule is reading a shrinking slice of the tape.

# %% [markdown]
# ## Caveats
#
# * **Three days a month.** The 2nd, 3rd and 4th Tuesday, sliding off market
#   holidays. Month-to-month wiggle is partly sampling noise; the trend is the
#   result. `n_trades_signed` is published so the precision is checkable.
# * **The reference levels assume independent errors.** Both rules misread the
#   same hard trades, so correlated errors would put the true implied levels
#   below the drawn ones.
# * **BJZZ validated on NASDAQ TRF data only**, while this covers every TRF
#   print, which is one reason the observed start sits above the implied level.
# * **`wct` carries no `tr_corr` column**, so this cannot apply the corrected-trade
#   screen the main pull uses. It appears already filtered that way: `wct` has
#   26,708,215 rows against `ctm`'s 26,708,781 on 2015-01-02.
