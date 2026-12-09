# Study Sheet: Dijkstra Portfolio Selection

Short answers to review before an interview. Every number comes from the scripts in `src/`. The synthetic numbers come from made-up seeded data; the real-price numbers come from one year of futures closes.

---

## 1. Core definitions

| Term | One-line meaning |
|---|---|
| **Sharpe ratio** | Average daily return ÷ stdev of daily return × √252. Higher is better, and it can be negative. |
| **Portfolio Sharpe** | Combine the members' daily returns (equal weights), *then* compute one Sharpe. Never add Sharpe ratios. |
| **Covariance shortcut** | Precompute each strategy's mean and the covariance matrix once. Portfolio variance = Σ cov(i, j) / k². Same answer, much faster. |
| **Brute force** | Score every possible portfolio: 2ⁿ − 1. Always correct, impossible past ~25 strategies. |
| **Seed** | The starting number for the random generator. Same seed, same fake data, so the result is reproducible. |
| **"5,000 runs"** | 5,000 different random worlds (seeds 0–4,999), each checked against brute force. |
| **Hedged pair** | Two strategies whose daily swings cancel (correlation near −1). Each looks weak alone; together the drifts add and the swings cancel. |
| **Portfolio selection vs optimization** | Selection = *which* strategies (this project). Optimization = *how much* of each (Markowitz). |

---

## 2. Why textbook Dijkstra doesn't work here

1. **Negative weights** (−Sharpe): Dijkstra locks nodes too early, so the path costs are wrong.
2. **Path-dependent weights**: the cost of adding X depends on what's already in the portfolio.
3. **Sums mean nothing**: a path total of −1.5 + −2.0 = −3.5 isn't anyone's Sharpe.
4. **Non-negative fixes** (C − Sharpe, normalizing to 0–1): every extra strategy *adds* cost, so the "shortest path" is always a single strategy.

**Result:** reading the answer as the lowest cost matched brute force only **6%** of the time with negated weights.

---

## 3. What works: use Dijkstra as a best-first search

- **During the search:** weight = −Sharpe of the new portfolio, and Dijkstra visits the smallest weight (the best Sharpe) first.
- **At the end:** ignore path totals and pick the built portfolio with the **highest real Sharpe**.

"Negate, pick the lowest during the search, then pick the highest real Sharpe at the end." Both steps aim at the best Sharpe.

---

## 4. The evolution in one table

| Step | Change | Match vs brute force |
|---|---|---|
| Textbook, negated, lowest cost | Nothing changed | 6% (of 25,000) |
| Normalized 0–1, lowest cost | Weights ≥ 0 | 47% |
| Normalized 0–1, highest Sharpe | Real-Sharpe pick | 80% |
| Un-negated normalized, highest Sharpe | No negation | 0.3% |
| **Negated, highest Sharpe** | Negate + real-Sharpe pick | **86%** (99.9% in normal markets, 28% on hedged pairs) |
| Re-check visited nodes | Remove the lock | 86% (no change) |
| Correlation bonus on the weight | Reward opposite swings | 84% (worse) |
| Keep 3 portfolios per node | More slots | 88% |
| Score all pairs first | Seed the search | 91% |
| **Pair moves** | One edge can add 2 strategies | **99.8%** (hedged 99%) |
| **Bundle hedges** (corr < −0.5) | Pair nodes only for opposite pairs | **99.6%**, cheapest |

---

## 5. Hedged pairs: the key insight

- **Why they're missed:** the best portfolio is often *two* hedged pairs. Adding one leg of the second pair alone makes the swings *bigger*, so no one-step move looks good.
- **Fix:** let one move add **both legs at once**: a pair node, or a bundled spread.
- **Real example found by the search:** long KC wheat + short Chicago wheat (a real inter-market spread), in the full-year real-price run.

---

## 6. Cost (portfolios scored)

| Pool | Brute force | Dijkstra |
|---|---|---|
| 10 | 1,023 | 55 |
| 30 | ~1 billion | 465 |
| 100 | ~10³⁰ | 5,050 |

Plain Dijkstra scores n(n+1)/2 portfolios. Pair moves add n(n−1)/2 nodes. Bundling adds only the opposite pairs, so it stays cheap at 1,000–5,000 strategies.

---

## 7. Real prices (10 futures, long or short, 59,048 portfolios)

| Window | Brute force | Negated, highest Sharpe | Pair moves / Bundled |
|---|---|---|---|
| Full year | 2.95 | 2.81 ✗ | 2.95 ✓ |
| First half | 4.04 | 4.01 ✗ | 4.04 ✓ |
| Second half | 5.42 | 5.15 ✗ | 5.42 ✓ |

Real commodities are full of spreads, so the plain version misses and the pair versions don't. This is in-sample, one year, no costs.

---

## 8. Likely interview questions

**Q: Doesn't Dijkstra break with negative weights?**
Yes, the shortest-path guarantee breaks. I use it only as a search order and pick by real Sharpe, so the guarantee isn't needed. It's a heuristic, validated against brute force.

**Q: Why not brute force?**
2ⁿ. At 30 strategies that's a billion portfolios; at 1,000 it's ~10³⁰¹. Dijkstra scores about n²/2.

**Q: How did you validate it?**
Against brute force on pools small enough to enumerate (≤ ~20 strategies, or a capped portfolio size), across thousands of seeded scenarios, then scaled up.

**Q: Where does it fail?**
Hedged pairs, because each leg looks bad alone. Fix: pair moves, or bundling spreads as one node.

**Q: Why equal weights?**
It keeps it a selection problem. Weight optimization (Markowitz, w ∝ Σ⁻¹μ) is a separate next step.

**Q: Isn't the best of 1,000 auto-generated strategies just luck?**
It can be. That's selection bias. Check out of sample (next month) or use a deflated Sharpe ratio before trusting a pick.

**Q: What's a seed?**
The random generator's starting number, so every test world can be rerun exactly.

---

## 9. 30-second pitch

"I picked strategies by running Dijkstra on a graph of strategies and strategy pairs. Edge weights were the negative Sharpe of the combined portfolio. Dijkstra gave me a best-first search order, and I took the highest-Sharpe portfolio it built. Plain one-at-a-time search misses hedged spreads, because each leg looks bad alone, so pair nodes let it add both legs at once. In stress tests that matched brute force 99.8% of the time while scoring a tiny fraction of the portfolios. On real futures it found the KC–Chicago wheat spread by itself."
