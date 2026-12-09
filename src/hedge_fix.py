"""
Can we change Dijkstra so it stops missing hedged pairs?
Same 5 scenarios x N random worlds as stress_test.py. Every version: edge weight built from
-Sharpe of the new portfolio, final answer = best real Sharpe among everything it scored.

Versions
  1 baseline         textbook: each node locked after its first visit, holds 1 portfolio
  2 no lock          your idea: still check (and update) nodes that were already visited
  3 corr bonus       edge = -Sharpe(new) + L * corr(new strategy, portfolio so far)
                     -> a strategy that swings OPPOSITE to the portfolio gets a cheaper edge
  4 keep 2 per node  each node may hold its 2 best portfolios instead of 1
  5 keep 3 per node
  6 seed pairs       score every 2-strategy pair first, then run the baseline from all of them
  7 pair moves       every pair is also a node, so one edge can add 2 strategies at once
  8 bundle hedges    only pairs with correlation below -0.5 become extra nodes (spreads as one unit)

Run:  python hedge_fix.py [runs_per_scenario]
"""

import heapq
import math
import sys
import time
from itertools import combinations

from stress_test import SCENARIOS, gen, stats, make_sharpe


def search(n, sharpe, cov, k=1, lock=True, corr_bonus=0.0, seed_pairs=False, pair_moves=None):
    """Dijkstra over (node, portfolio) states. Each node may be settled up to k times.
    pair_moves: None = nodes are single strategies only.
                "all" = also a node for every pair (an edge can add 2 strategies at once).
                float = also a node for each pair whose correlation is below that value (bundled hedges)."""
    scored = set()
    units = [(i,) for i in range(n)]
    if pair_moves is not None:
        for a, b in combinations(range(n), 2):
            corr = cov[a][b] / math.sqrt(cov[a][a] * cov[b][b])
            if pair_moves == "all" or corr < pair_moves:
                units.append((a, b))

    def score(p):
        scored.add(frozenset(p))
        return sharpe(p)

    def weight(prev, v):
        w = -score(prev + list(units[v]))
        if corr_bonus and prev:
            v = units[v][0]
            c_pv = sum(cov[i][v] for i in prev) / len(prev)
            var_p = sum(cov[i][j] for i in prev for j in prev) / len(prev) ** 2
            corr = c_pv / math.sqrt(var_p * cov[v][v]) if var_p > 0 else 0.0
            w += corr_bonus * corr
        return w

    heap = [(0.0, -1, ())]
    if seed_pairs:
        for a, b in combinations(range(n), 2):
            for first, second in ((a, b), (b, a)):
                d = weight([], first) + weight([first], second)
                heap.append((d, second, (first, second)))
        heapq.heapify(heap)
    settled = {}            # node -> set of portfolios settled there
    best_dist = {}          # for the no-lock version
    while heap:
        d, u, path = heapq.heappop(heap)
        path = list(path)
        if u != -1:
            if lock:
                s = settled.setdefault(u, set())
                key = frozenset(path)
                if len(s) >= k or key in s:
                    continue
                s.add(key)
            else:
                if d > best_dist.get(u, math.inf) + 1e-12:
                    continue
        for v in range(len(units)):
            if any(s in path for s in units[v]):
                continue                      # already in the portfolio: going back is a loop
            if lock and len(settled.get(v, ())) >= k:
                continue                      # textbook: never touch a locked node again
            nd = d + weight(path, v)
            if not lock:
                if nd >= best_dist.get(v, math.inf) - 1e-12:
                    continue
                best_dist[v] = nd
            heapq.heappush(heap, (nd, v, tuple(path + list(units[v]))))
    best = max(sharpe(p) for p in scored)
    return best, len(scored)


VERSIONS = [
    ("1 baseline (textbook)", dict()),
    ("2 no lock (re-check visited)", dict(lock=False)),
    ("3 corr bonus L=2", dict(corr_bonus=2.0)),
    ("4 keep 2 per node", dict(k=2)),
    ("5 keep 3 per node", dict(k=3)),
    ("6 seed pairs", dict(seed_pairs=True)),
    ("7 pair moves (all pairs)", dict(pair_moves="all")),
    ("8 bundle hedges (corr<-0.5)", dict(pair_moves=-0.5)),
]


def main(runs):
    print(f"{runs} random worlds per scenario. Matched = found the same best Sharpe as brute force.\n")
    totals = {name: 0 for name, _ in VERSIONS}
    for scn in SCENARIOS:
        t0 = time.time()
        n = scn["n"]
        hits = {name: 0 for name, _ in VERSIONS}
        calcs = {name: 0 for name, _ in VERSIONS}
        for seed in range(runs):
            mean, cov = stats(gen(scn, seed))
            sharpe, _ = make_sharpe(mean, cov)
            truth = max(sharpe(frozenset(c)) for r in range(1, n + 1) for c in combinations(range(n), r))
            for name, opts in VERSIONS:
                best, c = search(n, sharpe, cov, **opts)
                hits[name] += best >= truth - 1e-9
                calcs[name] += c
        print(f"{scn['id']}. {scn['name']}   (brute force scores {2 ** n - 1})")
        for name, _ in VERSIONS:
            totals[name] += hits[name]
            print(f"   {name:30} matched {hits[name]:5}/{runs}   scored {calcs[name] / runs:5.0f} avg")
        print(f"   ({time.time() - t0:.0f}s)\n")
    T = runs * len(SCENARIOS)
    print("ALL " + str(T))
    for name, v in totals.items():
        print(f"   {name:30} {v:6}/{T}  ({100 * v / T:.1f}%)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5000)
