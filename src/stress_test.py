"""
Stress test: "keep the highest Sharpe" search vs brute force, 5 scenarios x 5,000 random worlds.

A "seed" = the starting number for the random generator. Same seed -> same made-up year of
daily returns, so any world can be rerun exactly. Each scenario uses seeds 0..4,999.

Portfolio Sharpe: equal-weight daily returns, annualized (mean / stdev * sqrt(252)).
For speed it's computed from each strategy's mean and the covariance matrix, which gives
exactly the same number as averaging the daily returns first.

Run:  python stress_test.py [runs_per_scenario]
"""

import heapq
import math
import random
import sys
import time
from itertools import combinations

DAYS = 252


def gen(scn, seed):
    """Daily returns for one random world of a scenario."""
    rng = random.Random(seed * 7919 + scn["id"])
    n = scn["n"]
    market = [rng.gauss(0, 0.006) for _ in range(DAYS)]
    R = []
    if scn["kind"] == "hedged":
        # pairs of strategies that swing opposite to each other (weak alone, strong together)
        while len(R) < n:
            f = [rng.gauss(0, rng.uniform(0.01, 0.025)) for _ in range(DAYS)]
            for sign in (1, -1):
                if len(R) < n:
                    mu = rng.uniform(-0.0002, 0.0008)
                    R.append([mu + sign * f[d] + rng.gauss(0, 0.002) for d in range(DAYS)])
        # plus one strong stand-alone strategy so greedy is tempted to start there
        R[-1] = [rng.uniform(0.0008, 0.0015) + rng.gauss(0, 0.012) for _ in range(DAYS)]
        return R
    for _ in range(n):
        lo, hi = scn["mu"]
        mu = rng.uniform(lo, hi)
        vol = rng.uniform(0.005, 0.02)
        beta = rng.uniform(*scn["beta"])
        R.append([mu + beta * market[d] + rng.gauss(0, vol) for d in range(DAYS)])
    return R


def stats(R):
    n = len(R)
    mean = [sum(r) / DAYS for r in R]
    dev = [[x - mean[i] for x in R[i]] for i in range(n)]
    cov = [[sum(a * b for a, b in zip(dev[i], dev[j])) / (DAYS - 1) for j in range(n)] for i in range(n)]
    return mean, cov


def make_sharpe(mean, cov):
    cache = {}

    def sharpe(S):
        key = frozenset(S)
        if key not in cache:
            k = len(key)
            m = sum(mean[i] for i in key) / k
            v = sum(cov[i][j] for i in key for j in key) / (k * k)
            cache[key] = m / math.sqrt(v) * math.sqrt(DAYS) if v > 0 else 0.0
        return cache[key]
    return sharpe, cache


def keep_highest(n, sharpe):
    """Each strategy node keeps the highest-Sharpe portfolio that ends there; best-first; re-visit on improvement."""
    slot = {v: [v] for v in range(n)}
    best = {v: sharpe([v]) for v in range(n)}
    heap = [(-best[v], v) for v in range(n)]
    heapq.heapify(heap)
    while heap:
        neg, u = heapq.heappop(heap)
        if -neg < best[u] - 1e-12:
            continue
        for v in range(n):
            if v in slot[u]:
                continue
            p = slot[u] + [v]
            s = sharpe(p)
            if s > best[v] + 1e-12:
                slot[v], best[v] = p, s
                heapq.heappush(heap, (-s, v))
    top = max(range(n), key=lambda v: best[v])
    return frozenset(slot[top]), best[top]


def brute(n, sharpe):
    return max((frozenset(c) for k in range(1, n + 1) for c in combinations(range(n), k)), key=sharpe)


SCENARIOS = [
    dict(id=1, name="Baseline: 4 strategies, mixed winners and losers", n=4, kind="factor", mu=(-0.0002, 0.0008), beta=(-0.8, 0.8)),
    dict(id=2, name="Bigger pool: 8 strategies", n=8, kind="factor", mu=(-0.0002, 0.0008), beta=(-0.8, 0.8)),
    dict(id=3, name="Highly correlated: 6 strategies that move together", n=6, kind="factor", mu=(-0.0002, 0.0008), beta=(1.5, 2.5)),
    dict(id=4, name="Mostly losers: 6 strategies, most lose money", n=6, kind="factor", mu=(-0.0008, 0.0003), beta=(-0.8, 0.8)),
    dict(id=5, name="Hedged pairs: 6 strategies, opposite-swing pairs + 1 strong single", n=6, kind="hedged"),
]


def main(runs):
    print(f"{runs} random worlds (seeds 0..{runs - 1}) per scenario\n")
    for scn in SCENARIOS:
        t0 = time.time()
        miss, gaps, calcs_k, calcs_b = 0, [], 0, 0
        for seed in range(runs):
            mean, cov = stats(gen(scn, seed))
            sharpe, cache = make_sharpe(mean, cov)
            p, s = keep_highest(scn["n"], sharpe)
            calcs_k += len(cache)
            bp = brute(scn["n"], sharpe)
            bs = sharpe(bp)
            calcs_b += 2 ** scn["n"] - 1
            if s < bs - 1e-9:
                miss += 1
                gaps.append(bs - s)
        avg_gap = sum(gaps) / len(gaps) if gaps else 0
        worst = max(gaps) if gaps else 0
        print(f"{scn['id']}. {scn['name']}")
        print(f"   matched brute force {runs - miss}/{runs} ({100 * (runs - miss) / runs:.1f}%), missed {miss}")
        if miss:
            print(f"   when it missed: avg Sharpe shortfall {avg_gap:.2f}, worst {worst:.2f}")
        print(f"   portfolios scored: keep-highest {calcs_k / runs:.0f} avg vs brute force {calcs_b / runs:.0f}   ({time.time() - t0:.0f}s)\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5000)
