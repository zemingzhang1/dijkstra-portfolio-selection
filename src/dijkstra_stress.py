"""
Textbook Dijkstra vs brute force on the same 5 scenarios x N random worlds as stress_test.py.

Graph: node S = empty portfolio (start), nodes 0..n-1 = strategies. Walking a path builds a
portfolio. Edge weight is computed from the Sharpe of the NEW portfolio (combined daily returns).
Textbook rules: pop the cheapest node, lock it (never revisit), relax its edges.

Two weightings:
  negated     edge = -Sharpe(new portfolio)
  normalized  edge = (maxS - Sharpe(new)) / (maxS - minS), in [0, 1]
              (maxS / minS over ALL portfolios, so this one needs the brute-force scores first)

Two ways to read the answer at the end:
  lowest cost    the node with the smallest path cost (textbook shortest-path answer)
  highest Sharpe among the portfolios Dijkstra left in its node slots

Run:  python dijkstra_stress.py [runs_per_scenario]
"""

import heapq
import math
import sys
import time
from itertools import combinations

from stress_test import SCENARIOS, gen, stats, make_sharpe


def dijkstra(n, sharpe, weight):
    START = -1
    dist, path, locked = {START: 0.0}, {START: []}, set()
    touched = set()
    heap = [(0.0, START)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in locked:
            continue
        locked.add(u)
        for v in range(n):
            if v in locked or v in path[u]:
                continue
            p = path[u] + [v]
            touched.add(frozenset(p))
            nd = d + weight(p)
            if nd < dist.get(v, math.inf):
                dist[v], path[v] = nd, p
                heapq.heappush(heap, (nd, v))
    nodes = [v for v in dist if v != START]
    low = min(nodes, key=lambda v: dist[v])
    high = max(nodes, key=lambda v: sharpe(path[v]))
    return sharpe(path[low]), sharpe(path[high]), len(touched)


def main(runs):
    print(f"{runs} random worlds (seeds 0..{runs - 1}) per scenario. Numbers = times Dijkstra matched brute force.\n")
    totals = {}
    for scn in SCENARIOS:
        t0 = time.time()
        n = scn["n"]
        hits = {k: 0 for k in ("neg_low", "neg_high", "norm_low", "norm_high")}
        touched = 0
        for seed in range(runs):
            mean, cov = stats(gen(scn, seed))
            sharpe, _ = make_sharpe(mean, cov)
            allp = [frozenset(c) for k in range(1, n + 1) for c in combinations(range(n), k)]
            scores = [sharpe(p) for p in allp]
            best, hi, lo = max(scores), max(scores), min(scores)

            nl, nh, t = dijkstra(n, sharpe, lambda p: -sharpe(p))
            touched += t
            ml, mh, _ = dijkstra(n, sharpe, lambda p: (hi - sharpe(p)) / (hi - lo))
            for k, s in (("neg_low", nl), ("neg_high", nh), ("norm_low", ml), ("norm_high", mh)):
                hits[k] += s >= best - 1e-9
        for k in hits:
            totals[k] = totals.get(k, 0) + hits[k]
        print(f"{scn['id']}. {scn['name']}")
        print(f"   negated    : lowest cost {hits['neg_low']}/{runs}   highest Sharpe {hits['neg_high']}/{runs}")
        print(f"   normalized : lowest cost {hits['norm_low']}/{runs}   highest Sharpe {hits['norm_high']}/{runs}")
        print(f"   portfolios scored: Dijkstra {touched / runs:.0f} avg vs brute force {2 ** n - 1}   ({time.time() - t0:.0f}s)\n")
    total = runs * len(SCENARIOS)
    print(f"ALL {total}: " + ", ".join(f"{k} {v}/{total}" for k, v in totals.items()))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5000)
