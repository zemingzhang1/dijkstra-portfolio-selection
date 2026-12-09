"""
Dijkstra strategy selection: a study demo with SYNTHETIC data.

Pick the best 3-strategy portfolio out of 10 commodity trading strategies,
using Dijkstra's shortest path on a graph of portfolios.

  Node  = a portfolio (a set of strategies, equal weights). The start node is the empty portfolio.
  Edge  = add one strategy: S -> S + {x}
  Score = annualized Sharpe ratio of the portfolio over a 1-year window
          (optionally + lambda * annual return, to tilt toward growth)

Dijkstra needs edge weights >= 0. A raw "-Sharpe" weight can be negative,
so the edge weight is (C - score(new portfolio)), where C is larger than every score.
Every path to a 3-strategy portfolio has exactly 3 edges, so the 3*C part is the same
for all of them. The shortest path is the build order whose portfolios have the highest
total score at every step: the best 1, then the best 2 built on it, then the best 3.

Pure Python standard library. Run:  python dijkstra_strategy_selection.py
"""

import heapq
import math
import random
from itertools import combinations

DAYS = 252          # 1-year window of daily returns
TARGET_SIZE = 3     # strategies per portfolio
SEED = 7

# 10 made-up commodity strategies: (name, mean daily return, daily volatility, exposure to a shared commodity factor)
STRATEGIES = [
    ("Corn calendar spread",        0.0004, 0.006, 0.2),
    ("Soybean crush spread",        0.0005, 0.008, 0.3),
    ("Wheat-corn spread",           0.0003, 0.005, 0.1),
    ("Crude 3-2-1 crack spread",    0.0007, 0.012, 0.6),
    ("Nat gas momentum",            0.0009, 0.020, 0.5),
    ("Gold trend following",        0.0004, 0.009, -0.2),
    ("Live cattle carry",           0.0002, 0.004, 0.1),
    ("Coffee mean reversion",       0.0006, 0.014, 0.0),
    ("Copper-aluminum spread",      0.0005, 0.010, 0.4),
    ("Sugar seasonal",              0.0003, 0.011, 0.2),
]


def make_returns(seed=SEED):
    """Daily returns for each strategy: shared factor + its own noise."""
    rng = random.Random(seed)
    factor = [rng.gauss(0, 0.006) for _ in range(DAYS)]
    returns = {}
    for name, mu, vol, beta in STRATEGIES:
        returns[name] = [mu + beta * factor[d] + rng.gauss(0, vol) for d in range(DAYS)]
    return returns


def portfolio_returns(members, returns):
    """Equal-weight daily returns of a set of strategies."""
    return [sum(returns[m][d] for m in members) / len(members) for d in range(DAYS)]


def sharpe(daily):
    """Annualized Sharpe ratio, risk-free rate = 0: mean / stdev * sqrt(252)."""
    mean = sum(daily) / len(daily)
    var = sum((r - mean) ** 2 for r in daily) / (len(daily) - 1)
    return mean / math.sqrt(var) * math.sqrt(DAYS) if var > 0 else 0.0


def annual_return(daily):
    """Compounded return over the window (one year here)."""
    growth = 1.0
    for r in daily:
        growth *= 1 + r
    return growth - 1


def score(members, returns, growth_lambda):
    daily = portfolio_returns(members, returns)
    return sharpe(daily) + growth_lambda * annual_return(daily)


def dijkstra_select(returns, growth_lambda=0.0, target=TARGET_SIZE):
    names = [s[0] for s in STRATEGIES]

    # Score every portfolio up to the target size (1 + 10 + 45 + 120 = 176 nodes) to find C.
    scores = {}
    for k in range(1, target + 1):
        for combo in combinations(names, k):
            scores[frozenset(combo)] = score(combo, returns, growth_lambda)
    C = max(scores.values()) + 1.0          # makes every edge weight > 0

    start = frozenset()
    dist = {start: 0.0}
    prev = {}
    heap = [(0.0, 0, start)]                 # (distance, tie-breaker, node)
    counter = 1
    done = set()

    while heap:
        d, _, node = heapq.heappop(heap)
        if node in done:
            continue
        done.add(node)
        if len(node) == target:
            continue                         # don't grow past the target size
        for x in names:
            if x in node:
                continue
            nxt = node | {x}
            w = C - scores[nxt]              # edge weight, always >= 0
            nd = d + w
            if nd < dist.get(nxt, math.inf):
                dist[nxt] = nd
                prev[nxt] = node
                heapq.heappush(heap, (nd, counter, nxt))
                counter += 1

    # Best portfolio of the target size = the one with the shortest path.
    best = min((n for n in dist if len(n) == target), key=lambda n: dist[n])

    # Walk back to show the build order: {} -> {a} -> {a,b} -> {a,b,c}
    path = [best]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    path.reverse()

    # Brute-force check: the single best final score of the target size.
    brute = max((n for n in scores if len(n) == target), key=lambda n: scores[n])
    return best, path, scores, brute


def main():
    returns = make_returns()

    print("10 strategies, 1-year window (252 trading days), SYNTHETIC data\n")
    print(f"{'Strategy':30} {'Sharpe':>7} {'Return':>8}")
    for name, *_ in STRATEGIES:
        r = returns[name]
        print(f"{name:30} {sharpe(r):7.2f} {annual_return(r):8.1%}")

    for label, lam in [("Sharpe only", 0.0), ("Sharpe + low growth tilt", 5.0), ("Sharpe + high growth tilt", 15.0)]:
        best, path, scores, brute = dijkstra_select(returns, lam)
        daily = portfolio_returns(best, returns)
        print(f"\n=== {label} (score = Sharpe + {lam} x annual return) ===")
        for step, node in enumerate(path[1:], 1):
            added = next(iter(node - path[step - 1]))
            print(f"  step {step}: add {added:28} -> portfolio score {scores[node]:.2f}")
        print(f"  Dijkstra pick: Sharpe {sharpe(daily):.2f}, return {annual_return(daily):.1%}")
        if brute == best:
            print("  Brute force agrees: this is also the best 3-strategy portfolio by final score.")
        else:
            bd = portfolio_returns(brute, returns)
            print(f"  Brute-force best final score: {sorted(brute)} "
                  f"(Sharpe {sharpe(bd):.2f}, return {annual_return(bd):.1%})")


if __name__ == "__main__":
    main()
