# Dijkstra Search for Sharpe-Maximizing Portfolio Selection

*A study of what breaks, what works, and why hedged pairs need special handling*

---

## Abstract

We study how to use Dijkstra's shortest-path algorithm to choose a subset of trading strategies whose equal-weight combination has the highest Sharpe ratio. The goal is to replace brute-force search, which has to score 2ⁿ − 1 portfolios and can't run beyond about 25 strategies.

We test eight variants against brute force on 25,000 synthetic "worlds" across five market scenarios, and on one year of real commodity futures prices:

- **Textbook Dijkstra fails badly** (6% match) when the answer is read as the lowest-cost path, because Sharpe ratios don't add along a path.
- **Dijkstra as a best-first search with negated Sharpe weights**, with the answer taken as the highest real Sharpe it built, matches brute force 99.9% of the time in ordinary markets. It misses hedged pairs most of the time (28% match).
- **Adding pair moves**, so one edge can add two strategies at once, raises the overall match rate to **99.8%** and the hedged-pair rate to **99%**.
- **Bundling only strongly opposite pairs** gets 99.6% overall at roughly the cost of plain Dijkstra.
- **On real futures prices**, both pair variants matched brute force in all three test windows and found a real inter-market wheat spread (long KC wheat, short Chicago wheat). The plain version missed all three.

**All synthetic results come from generated data. The real-price check is three windows of one year, so it's an illustration, not proof.**

---

## 1. Problem

Given *n* strategies with daily returns *r₁ … rₙ* over a window (one year, 252 trading days), choose a non-empty subset *P* that maximizes

```
Sharpe(P) = mean(r_P) / stdev(r_P) × √252,      r_P(day) = (1/|P|) Σ_{i∈P} r_i(day)
```

The portfolio is equal-weighted and the risk-free rate is 0.

**Brute force** scores every subset: 2ⁿ − 1 portfolios. That's 1,023 at n = 10, about 1 billion at n = 30, and about 10³⁰ at n = 100. In practice strategy pools are hundreds to thousands (many auto-generated), so exhaustive search is impossible and a guided search is needed.

### 1.1 Sharpe ratios do not add

The Sharpe of a combination isn't the sum or average of the members' Sharpes. It depends on how the members co-move:

```
var(r_P) = (1/k²) Σ_{i,j∈P} cov(i, j)
```

- For two strategies with equal Sharpe *S* and correlation ρ, the pair's Sharpe is S·√(2/(1+ρ)).
- N uncorrelated strategies give S·√N.
- **Perfectly opposite** strategies (ρ → −1) give a huge Sharpe if the averages are positive, because the swings cancel and the drifts add.

This is the root of every difficulty below.

### 1.2 Covariance shortcut

Computing each strategy's mean and the n×n covariance matrix once makes every later Sharpe calculation O(k²) lookups instead of O(252·k) arithmetic, and the result is identical. All large experiments use this.

---

## 2. Graph formulation

| Element | Meaning |
|---|---|
| Start node | The empty portfolio |
| Strategy node *v* | "The portfolio built so far ends by adding *v*" |
| Path Start → a → b → c | The portfolio {a, b, c} |
| Edge weight | Computed **when the edge is used**, from the Sharpe of the *whole* new portfolio (never by adding Sharpe ratios) |

Weights depend on the path taken, so this isn't a fixed-weight graph. That alone voids Dijkstra's optimality proof. Negative weights void it a second time.

### 2.1 Weight transforms tested

| Name | Edge weight | Notes |
|---|---|---|
| Negated | −Sharpe(new) | Can be negative, and better portfolios are cheaper |
| C − Sharpe | C − Sharpe(new), C > max Sharpe | Non-negative, but every extra edge adds ≈C, so short paths win |
| Normalized | (max − S)/(max − min) ∈ [0, 1] | Needs every portfolio's Sharpe first (the cost of brute force). Identical to negate-then-normalize |
| Un-negated normalized | (S − min)/(max − min) | Makes the *worst* portfolio cheapest, so the search starts in the wrong direction |

### 2.2 Ways to read the answer

- **Lowest cost:** the node with the smallest path total (the textbook shortest-path answer).
- **Highest Sharpe:** among the portfolios the search built, the one with the highest *real* Sharpe. In this mode the weights only set the **visit order**.

---

## 3. How the method evolved

Each stage has a script in `src/` and a saved output in `results/`.

### Stage 0: portfolio-node graph (`dijkstra_strategy_selection.py`)

Each node is a portfolio (a set) and edges add one strategy, with weight C − score. For a fixed size *k*, every path has *k* edges, so the constant cancels. The shortest path then maximizes the *sum* of the scores along the build order, which isn't quite the final score. In the demo's three variants (Sharpe only, low and high growth tilt) it agreed with brute force. Using the change in Sharpe as the weight (`close_gap.py`) makes the sum telescope to exactly the final Sharpe. Either way the graph has 2ⁿ nodes, so this is brute force in disguise.

### Stage 1: strategy-node graph (`five_node_test.py`, `trace_negated.py`)

Here nodes are single strategies, which is the compact graph you'd actually want. Over 1,000 random 4-strategy worlds, picking the lowest-cost node:

| Weight | Worse pick than brute force | Locked a wrong shortest-path cost |
|---|---|---|
| Negated | 909 / 1000 | 874 / 1000 |
| C − Sharpe | 577 / 1000 | 14 / 1000 |
| Normalized (`normalized_test.py`) | 380 / 1000 | 61 / 1000 |

**Why it fails:**
1. With negative weights, Dijkstra locks nodes before their true shortest cost is known.
2. With non-negative weights, every extra strategy adds cost, so "lowest cost" always ends on a one-strategy path. In 423 of the 1,000 worlds the true best *is* a single strategy, which caps the normalized version's success.

### Stage 2: read the answer by real Sharpe (`keep_highest.py`, `close_gap.py`)

We kept Dijkstra's visit order but chose the final portfolio by its real Sharpe. The result was 0 misses in 1,000 four-strategy worlds. A hand-built **hedged-pair counter-example** (illustrative numbers from the study session) shows the blind spot:

| Portfolio | Sharpe |
|---|---|
| A | 2.43 (best single) |
| B | 1.39 |
| C | −0.74 |
| **B + C** | **8.93** (true best) |
| A + B + C | 3.31 (what the search returns) |

`close_gap.py` shows that a portfolio-node graph closes this gap exactly, but only at brute-force cost.

### Stage 3: stress test (`stress_test.py`, `dijkstra_stress.py`, `plain_norm_stress.py`)

There are five scenarios with 5,000 seeded worlds each (25,000 total). Matches with brute force:

| Scenario | Negated, lowest cost | **Negated, highest Sharpe** | Normalized, lowest cost | Normalized, highest Sharpe | Un-negated normalized, highest Sharpe |
|---|---|---|---|---|---|
| 1. Baseline, 4 strategies | 383 | **5,000** | 3,047 | 4,690 | 3 |
| 2. Bigger pool, 8 | 9 | **4,995** | 1,210 | 3,277 | 0 |
| 3. Highly correlated, 6 | 553 | **5,000** | 3,792 | 4,881 | 0 |
| 4. Mostly losers, 6 | 597 | **5,000** | 3,484 | 4,786 | 65 |
| 5. Hedged pairs, 6 | 31 | 1,398 | 320 | 2,260 | 1 |
| **All 25,000** | 6% | **86%** | 47% | 80% | 0.3% |

**Why negated + highest Sharpe works:** the cheapest node is always the one whose portfolio has the best (most negative) running total, so the search starts at the best single strategy and keeps extending the most promising portfolios. That's effectively greedy forward selection with backtracking supplied by the heap.

**Why normalized does worse:** all weights are ≥ 0, so every added strategy raises the path cost. Short paths lock first, and larger portfolios often never get built.

**Why un-negated fails:** Dijkstra always takes the smallest weight first. Without negation the smallest weight is the *worst* Sharpe.

### Stage 4: fixing hedged pairs (`hedge_fix.py`, `hedge_why.py`)

`hedge_why.py` shows that most misses come from a best portfolio made of **two hedged pairs** (4 strategies). Adding one leg of the second pair by itself makes the portfolio *more* volatile, so no single-step move ever looks good.

| Version | Hedged pairs (of 5,000) | All 25,000 | Avg portfolios scored, hedged scenario (brute force 63) |
|---|---|---|---|
| 1 Baseline (negated, highest Sharpe) | 1,398 | 85.6% | 21 |
| 2 No lock (re-check visited nodes) | 1,398 | 85.6% | 21 |
| 3 Correlation bonus on the weight | 1,280 | 84.4% | 21 |
| 4 Keep 2 portfolios per node | 1,399 | 85.6% | 21 |
| 5 Keep 3 portfolios per node | 2,105 | 88.4% | 23 |
| 6 Score every pair first, then search | 2,860 | 91.4% | 31 |
| **7 Pair moves (a node for every pair)** | **4,949** | **99.8%** | 34 |
| **8 Bundle hedges (pair node only if corr < −0.5)** | **4,912** | **99.6%** | **17** |

**Interpretation:**
- Re-checking visited nodes finds nothing new, because the same portfolios come back.
- A correlation coefficient on the weight distorts the search in ordinary markets.
- What fixes it is a **move that adds both legs at once**, so the cancellation is visible in a single step.

### Stage 5: real prices (`real_prices.py`)

**Data:** daily closes of 10 front-month commodity futures from Yahoo Finance, 2025-12-08 to 2026-12-07: WTI crude, natural gas, corn, soybeans, soybean oil, soybean meal, Chicago wheat, KC wheat, oats, and rough rice. Each contract can be held long or short, giving 20 legs (never both legs of one contract). Brute force covers all 3¹⁰ − 1 = 59,048 portfolios.

| Window | Brute-force best | Negated, highest Sharpe | Pair moves | Bundled hedges |
|---|---|---|---|---|
| Full year | 2.95 | 2.81 (miss) | 2.95 ✓ (5,149 scored) | 2.95 ✓ (552 scored) |
| First half | 4.04 | 4.01 (miss) | 4.04 ✓ | 4.04 ✓ |
| Second half | 5.42 | 5.15 (miss) | 5.42 ✓ | 5.42 ✓ |

The best full-year portfolio is long KC wheat + long rough rice + long soybeans + **short Chicago wheat**. The KC–Chicago wheat spread is a well-known real inter-market spread, and the bundled search found it without being told.

**Caveats:**
- These are in-sample Sharpes on one year, with no transaction costs.
- Continuous front-month series contain roll jumps.
- Three windows is an illustration, not a statistical test.

---

## 4. Complexity

| Pool size *n* | Brute force (2ⁿ − 1) | Plain Dijkstra, scored (n(n+1)/2) |
|---|---|---|
| 10 | 1,023 | 55 |
| 30 | ~1.07 billion | 465 |
| 60 | ~10¹⁸ | 1,830 |
| 100 | ~10³⁰ | 5,050 |

(From `scale_test.py`. At n ≤ 16 Dijkstra's answer was confirmed against brute force.)

- **Pair moves** add n(n−1)/2 nodes, which is still polynomial but heavy at n = 1,000 (~500,000 nodes).
- **Bundling** adds only the strongly opposite pairs, so its cost stays close to plain Dijkstra. This is the practical choice for pools of 1,000–5,000.

---

## 5. Recommended method

1. Compute each strategy's mean daily return and the covariance matrix over the window.
2. Build the graph: Start, one node per strategy, and one node per **strongly opposite pair** (corr < −0.5) or known spread.
3. Edge weight = −Sharpe of the combined portfolio after the move.
4. Run Dijkstra: pop the cheapest node, lock it, and relax edges to unlocked nodes whose strategies aren't already in the portfolio.
5. Answer = the highest **real** Sharpe among the portfolios built.
6. Validate against brute force on pools small enough to enumerate (≤ ~20 strategies), or with a capped portfolio size.

---

## 6. Limitations and threats to validity

- **No optimality guarantee.** Path-dependent, negative weights void Dijkstra's proof, so this is a heuristic.
- **Selection bias.** Picking the best Sharpe out of hundreds of auto-generated strategies inflates the in-sample Sharpe. Out-of-sample testing (e.g. next month) or a deflated Sharpe ratio is needed before trusting any pick.
- **Equal weights only.** Optimizing the weights themselves (Markowitz, w ∝ Σ⁻¹μ) is a different problem and can beat any equal-weight subset.
- **Synthetic scenarios are stylized.** In particular, the hedged pairs are cleaner than most real spreads, so a corr < −0.5 cutoff may need tuning.

---

## 7. Reproducing

Standard-library Python 3 only. From `src/`:

```
python stress_test.py 5000
python dijkstra_stress.py 5000
python hedge_fix.py 5000
python real_prices.py
```

Every synthetic world is generated from a fixed seed, so every number in this paper is reproducible exactly.
