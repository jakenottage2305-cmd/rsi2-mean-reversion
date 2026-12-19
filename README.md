# Mean reversion on equity index data: what survived testing

A backtesting research project in Python. I started with an hourly Bollinger/RSI/ADX
mean reversion strategy, found no edge after costs, moved to a published daily
RSI(2) pullback strategy, froze its parameters before testing, and then tried to
break it with cost stress, random-entry baselines, other markets and 20+ years of
older data. This README records what I tried, what the numbers say, and where the
evidence is weak.

Backtests only. Nothing here was traded live and none of it is investment advice.

## Findings in brief

1. **Hourly Bollinger/RSI/ADX mean reversion on the S&P 500 CFD has no edge after
   costs** (2012-2024). 0 of 25 parameter cells are positive.
2. **A daily "buy the RSI(2) dip in an uptrend" strategy is positive on US indices.**
   On the S&P 500 it beats random uptrend entries with the same holding period
   (3.3% of random runs beat it on the 2012-2024 data, 0.0% on 1990-2011).
3. **It does not replicate on the DAX** (t = -0.26 on 2013-2024, t = 1.22 on 1990-2011).
   The S&P 500 and Nasdaq 100 are highly correlated, so they are closer to one
   confirmation than two.
4. **The edge looks like it has decayed.** S&P average net return per trade by
   5-year block of entry: 1995-99 about 120 bps, 2000s about 37-39 bps, 2010-11
   negative, and about 2 bps on 22 trades in 2025-26.
5. **It earns less than buy-and-hold.** About 5% a year on capital over 1990-2011
   with roughly 10% time in the market, against 5.9% for holding the S&P.

## Data

| Source | Instrument | Period | Used for |
|---|---|---|---|
| Dukascopy (via `dukascopy-node`), 1h bid | S&P 500 index CFD | 2012-01-16 to 2024-12-31 | hourly + daily tests |
| Dukascopy, 1h bid | Nasdaq 100 CFD | 2012-01-19 to 2024-12-31 | replication |
| Dukascopy, 1h bid | DAX CFD | 2013-09-30 to 2024-12-31 | replication |
| Yahoo Finance daily close | ^GSPC, ^NDX, ^GDAXI | 1985 to Dec 2026 | long-history test |

Data problems found and handled:
- February 2013 fails to download for every instrument tried (the tool cannot parse
  the feed). It is skipped, which leaves a one-month gap with a 1.2% price move
  across it on the S&P.
- Dukascopy has no DAX data before September 2013.
- Flat no-trade bars (open = high = low = close) are dropped.
- Daily bars are built from UTC calendar days of a near-24-hour CFD and days with
  fewer than 6 hourly bars are dropped, so the daily "close" is about 21:00 UTC,
  not the cash-market close.
- Yahoo daily series contain a few days with moves over 10% (S&P 4, Nasdaq 15,
  DAX 6 over the full history). I have not checked these individually against a
  second source.

## Testing rules I held myself to

- Signals are read on a bar's close and filled at the next bar's open (Dukascopy
  tests) or the next close (Yahoo tests, because old Yahoo opens are unreliable).
- Higher-timeframe indicators are shifted by one bar, so no lookahead.
- Stops are checked intrabar, and if stop and target are both inside one bar the
  stop is assumed to hit first.
- Costs are charged on both sides (1.0-1.5 bps per side by default).
- In-sample / out-of-sample splits are by date and fixed before running.
- Parameters for the daily strategy were taken from the published form of the
  strategy and **frozen before the first run**. They were not tuned on this data.
- Anything with fewer than about 100 trades or |t| < 2 is treated as noise.
- Variants were declared in advance, each run once, with a written decision rule
  (see below), and the number of configs tested is counted.

## Part 1: hourly Bollinger / RSI / ADX (no edge)

Features: Bollinger(20, 2.0), RSI(14), ADX(14) on 1h and 4h. Three variants:
A (trade only when 4h ADX is high), B (only when low), C (no ADX filter). Exit at a
fixed reward:risk target or a 48-bar time stop, with a 2.0 ATR stop. Out-of-sample
starts 2021-09-17.

Default settings (stop 2.0 ATR, reward:risk 2.5), full sample, S&P 500 CFD:

| Variant | Trades | Avg net bps/trade | t-stat |
|---|---|---|---|
| A: ADX high | 685 | -2.8 | -0.77 |
| B: ADX low | 390 | -6.7 | -1.65 |
| C: no ADX filter | 1,592 | -3.1 | -1.29 |

A 5 x 5 sweep (stop 1.0-3.0 ATR, reward:risk 1.5-3.5) found 0/25 cells positive on the
full sample, 0/25 positive both in- and out-of-sample, and 0/25 with t >= 2. The
median cell was -3.8 bps per trade. The one cell with |t| > 2 was negative
(t = -2.77), which I did not flip into a signal, since one such cell in 25 is
expected by chance. Short-only trades were consistently worse than long-only,
consistent with an index that drifts upward.

**Conclusion:** costs of about 2-3 bps round trip are the size of the average loss,
and the gross edge is about zero.

## Part 2: daily RSI(2) pullback

Frozen rules: buy at the next open when RSI(2) < 10 and the close is above the
200-day average. Exit at the next open after a close above the 5-day average, or
after 10 days. Long only, one position at a time, 1.5 bps per side. In-sample before
2021, out-of-sample from 2021.

Results on the Dukascopy CFD data (next-open fills):

| Market | Trades | Avg net bps | t | Out-of-sample avg (t) | Random entries that beat it |
|---|---|---|---|---|---|
| S&P 500 | 104 | 33.9 | 2.61 | 41.3 (1.94) | 3.3% |
| Nasdaq 100 | 98 | 47.2 | 2.73 | 52.8 (1.73) | 17.7% |
| DAX (from Oct 2013) | 78 | -7.1 | -0.26 | 46.0 (2.15) | 73.9% |

S&P 500 detail:
- 75% win rate, profit factor 1.96, about 8 trades a year, 10% time in market.
- Compounded return on capital about 2.7% a year, max drawdown -11.1%, against
  12.4% a year for buy-and-hold over the same years.
- Cost stress: 26.9 bps (t = 2.07) at 5 bps per side, 20.9 bps (t = 1.61) at 8.
- Positive in 10 of 13 years. Without the 5 best trades the average falls from
  33.9 to 23.1 bps.
- Worst trades are entries at the start of selloffs (Feb 2020, Feb 2018, Jan 2022):
  the trend filter avoids bear markets but not the first leg down.

The DAX out-of-sample period is positive, but the in-sample period is -50.4 bps
(t = -1.12), so I do not treat it as confirmation.

### Pre-declared variants

Each was one change from the baseline, taken from published practice, tested once:
V1 adds IBS < 0.3 (close in the bottom 30% of the day's range), V2 exits when RSI(2)
> 70 instead of at the 5-day average, V3 adds a 3 x ATR(10) stop.

| Full-sample avg bps (t) | Baseline | V1 | V2 | V3 |
|---|---|---|---|---|
| S&P 500 | 33.9 (2.61) | 50.3 (3.38) | 51.9 (3.42) | 26.6 (1.82) |
| Nasdaq 100 | 47.2 (2.73) | 66.7 (3.85) | 54.2 (2.47) | 44.4 (2.00) |
| DAX | -7.1 (-0.26) | -25.7 (-0.84) | -4.2 (-0.12) | -1.9 (-0.08) |

Rule fixed in advance: a variant counts only if its out-of-sample average beats the
baseline's, its full-sample |t| >= 2.5, and it moves the same way on a second market.
None passed. V1's gain was almost entirely in-sample, and V2 and V3 did not help
consistently across markets.

## Part 3: long history on untouched data

To test V2 and the baseline on data none of the tuning had seen, I ran both on Yahoo
daily index closes, with the entry window fixed at 1990-2011 before running and a
rule for the verdict printed in advance (`daily_rsi2_longhistory.py`). Fills are at
the next close.

Average net bps per trade (t-stat), baseline / V2:

| Market | 1990-2011 (untouched) | 2012-2024 (already seen) | 2025-26 (forward) |
|---|---|---|---|
| S&P 500 | 61.6 (4.85) / 79.6 (5.80) | 44.2 (3.13) / 45.2 (2.95) | 1.7 (0.05) / 17.9 (0.40) |
| Nasdaq 100 | 66.1 (3.68) / 77.8 (3.91) | 52.5 (3.28) / 47.8 (2.56) | 35.4 (0.82) / 64.8 (1.12) |
| DAX | 29.0 (1.22) / 30.5 (1.12) | 7.0 (0.28) / 9.2 (0.28) | 44.8 (1.42) / -7.9 (-0.17) |

Pre-declared verdict: the baseline replicates (positive with t >= 2 on 2 of 3
indices, and 0.0% of random S&P entries beat it), and V2 met the criteria to replace
it (higher average on 3 of 3 markets, drawdown within 3 points on 3 of 3).

## How far to trust this

- **1990-2011 is not independent of where the strategy came from.** The pattern was
  popularised in the late 2000s using data from roughly that era, so a good result
  there is partly expected. The least contaminated evidence is 2012 onward and
  especially 2025-26, and that is the weaker part (22 S&P trades, t = 0.05).
- **V2 holds trades longer** (about 4.3 days against 3.3), so part of its gain is
  extra market exposure. Its advantage is concentrated in 1990-2011 and it is no
  better on 2012-2024 on the Nasdaq and DAX. I did not test whether V2 minus
  baseline is itself statistically significant. The verdict rule was a low bar.
- **Execution assumptions matter.** The S&P 2012-2024 average is 33.9 bps with
  next-open fills on Dukascopy CFD data and 44.2 bps with next-close fills on Yahoo
  index data. I expected the second to be lower and cannot explain the difference,
  so I would not quote a single live-trading number.
- **Multiple testing.** Roughly 100 configurations were examined in total
  (25 hourly sweep cells x variants, 4 daily configs x 3 markets x 3 periods, plus
  threshold checks). The pre-declared rules limit this but do not remove it.
- **Correlated markets.** S&P and Nasdaq results move together, including their
  worst trades.
- **Not modelled:** financing costs on CFDs, position sizing, taxes, slippage beyond
  the flat per-side cost, and anything about live execution.
- **Small absolute return.** The strategy is capital-efficient per day in the market
  but does not beat holding the index. It would only be useful as a signal or as one
  component of a portfolio.

## Reproducing

Python 3 with `pandas`, `numpy`, `matplotlib` and `yfinance`. Dukascopy data is
downloaded with `npx dukascopy-node` (Node.js required):

```
# example: one year of S&P 500 hourly bars; loop over years, skipping 2013-02
npx dukascopy-node -i usa500idxusd -from 2024-01-01 -to 2025-01-01 -t h1 -f csv -fn usa500_2024
```

Instrument ids used: `usa500idxusd`, `usatechidxusd`, `deuidxeur`.

```
python merge_instrument.py usa500 sp500_1h.csv      # merge yearly files
python daily_rsi2_v2.py sp500_1h.csv SP500          # baseline, stress tests, variants
python daily_rsi2_longhistory.py                    # Yahoo long-history test
python compare.py sp500_1h.csv rr                   # hourly strategy comparison
python sweep.py sp500_1h.csv cost=1.5               # hourly parameter sweep
```

## Files

| File | Purpose |
|---|---|
| `common.py`, `compare.py`, `sweep.py` | hourly strategy: features, backtest engine, variant comparison, parameter sweep |
| `convert_dukascopy.py` | converts Dukascopy exports to the project's OHLC format |
| `merge_instrument.py` | merges yearly `dukascopy-node` CSVs, drops flat bars, flags gaps |
| `daily_rsi2.py` | first daily RSI(2) script with robustness checks |
| `daily_rsi2_v2.py` | baseline, cost stress, worst trades, by-year, random-entry test, 3 variants |
| `daily_rsi2_longhistory.py` | Yahoo 1990-2026 test with pre-declared verdict rules |

Suggested `.gitignore`: `download/`, `yahoo_*.csv`, `*_1h.csv`, `*.png`.

## What I would do next

- Test V2 against the baseline with a paired bootstrap, so the claim that it is better
  can be stated with an error bar.
- Check the Yahoo series for bad prints against a second source.
- Run the same frozen rules on a non-US equity index with a long history
  (for example the FTSE 100 or Nikkei 225) as an independent market.
- Model CFD financing and position sizing before drawing any conclusion about returns.
