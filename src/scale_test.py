"""
How much work as the pool grows? Portfolios scored by Dijkstra (negated weights) vs the number
brute force would have to score (2^n - 1). Synthetic "Baseline" worlds, seed 0.
Brute force is only run where it is feasible (n <= 16) to confirm the match.

Run:  python scale_test.py
"""

import time
from itertools import combinations

from stress_test import gen, stats, make_sharpe
from hedge_fix import search

BASE = dict(id=1, kind="factor", mu=(-0.0002, 0.0008), beta=(-0.8, 0.8))


def main():
    print(f"{'n':>5} {'brute force':>22} {'Dijkstra scored':>16} {'bundled scored':>15} {'match?':>8} {'time':>6}")
    for n in (10, 16, 30, 60, 100):
        t0 = time.time()
        mean, cov = stats(gen(dict(BASE, n=n), 0))
        sharpe, _ = make_sharpe(mean, cov)
        s1, c1 = search(n, sharpe, cov)
        s2, c2 = search(n, sharpe, cov, pair_moves=-0.5)
        if n <= 16:
            truth = max(sharpe(c) for r in range(1, n + 1) for c in combinations(range(n), r))
            match = "yes" if max(s1, s2) >= truth - 1e-9 else "no"
        else:
            match = "n/a"
        bf = 2 ** n - 1
        bf_txt = f"{bf:,}" if bf < 10 ** 15 else f"~1e{len(str(bf)) - 1}"
        print(f"{n:>5} {bf_txt:>22} {c1:>16,} {c2:>15,} {match:>8} {time.time() - t0:>5.0f}s")


if __name__ == "__main__":
    main()
