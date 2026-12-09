# Dijkstra Portfolio Selection

This repo uses Dijkstra's algorithm to pick the subset of trading strategies whose equal-weight combination has the highest Sharpe ratio, without brute-forcing all 2ⁿ − 1 portfolios.

- **[WHITEPAPER.md](WHITEPAPER.md):** the full write-up, covering the method, every version, results, and limitations.
- **[STUDY_SHEET.md](STUDY_SHEET.md):** short answers and interview Q&A.

## Result in one line

The best version is **Dijkstra with negated-Sharpe weights and pair nodes, reading the answer as the highest real Sharpe built**. It matched brute force in **99.8% of 25,000 seeded test worlds** (99% on hedged pairs) while scoring a small fraction of the portfolios. On one year of real commodity futures it matched brute force in all three test windows.

## Data

| Source | What it is |
|---|---|
| Synthetic (most tests) | Daily returns generated from a fixed random **seed** in each script. The same seed always gives the same data, so every number is reproducible. These are not real markets. |
| `data/futures_1y_close.csv` | Real daily closes for 10 front-month futures from Yahoo Finance, 2025-12-08 to 2026-12-07: WTI crude, natural gas, corn, soybeans, soybean oil, soybean meal, Chicago wheat, KC wheat, oats, rough rice. Fetched by `data/fetch_futures.py` (needs `yfinance`). Used only by `src/real_prices.py`. |

## How the method evolved

Run every script from `src/`. Standard-library Python 3 only, no installs needed. Saved outputs are in `results/`.

| # | Script | What it tests | Key result |
|---|---|---|---|
| 01 | `dijkstra_strategy_selection.py` | Portfolio-node graph (every subset is a node), best 3 of 10, Sharpe vs growth tilt | Agrees with brute force, but has 2ⁿ nodes |
| 02 | `five_node_test.py` | Strategy-node graph, negated and C − Sharpe weights, lowest-cost answer | Negated: 909/1000 worse picks; C − Sharpe: 577/1000 |
| 03 | `trace_negated.py` | Step-by-step cost table per iteration | Shows nodes being locked at the wrong cost |
| 04 | `normalized_test.py` | Normalized 0–1 weights, lowest-cost answer | 380/1000 worse picks |
| 05 | `close_gap.py` | Portfolio-node search, and change-in-Sharpe weights | Exact, but brute-force-level work |
| 06 | `keep_highest.py` | Pick by highest real Sharpe | 0/1000 misses on 4 strategies; fails the hedged-pair example |
| 07 | `stress_test.py` | 5 scenarios × 5,000 worlds | 99.99% in normal markets, 30% on hedged pairs |
| 08 | `dijkstra_stress.py` | Textbook Dijkstra: negated or normalized weights × lowest cost or highest Sharpe | Negated + highest Sharpe = 86% overall |
| 09 | `plain_norm_stress.py` | No negation, normalized 0–1 | 0.3%: searches from the worst first |
| 10 | `hedge_fix.py` | 8 versions aimed at hedged pairs | **Pair moves 99.8%**, bundled hedges 99.6% |
| 11 | `hedge_why.py` | What the missed portfolios look like | Mostly "two hedged pairs together" |
| 12 | `real_prices.py` | Real futures, long or short legs, 59,048 portfolios | Pair versions match brute force in all 3 windows |
| 13 | `scale_test.py` | Portfolios scored as the pool grows | Dijkstra n(n+1)/2 vs brute force 2ⁿ − 1 |

## Quick start

```
cd src
python hedge_fix.py 5000     # the main comparison (about 40 s)
python real_prices.py        # real futures check (about 1 s)
```

## Caveats

- Synthetic results describe how the algorithm behaves, not real performance.
- The real-price check is in-sample, one year, with no transaction costs, and includes futures roll jumps.
- This is a heuristic with no optimality guarantee: Dijkstra's proof needs fixed, non-negative weights.
- Picking the best of many strategies inflates Sharpe (selection bias), so validate out of sample.
