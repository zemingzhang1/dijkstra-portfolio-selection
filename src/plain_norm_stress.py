"""
Dijkstra with NO negation: edge weight = (Sharpe(new) - minS) / (maxS - minS), in [0, 1].
Best portfolio = weight 1, worst = weight 0. Same 5 scenarios x N worlds as stress_test.py.
Compared side by side with the earlier winner (negated weight, pick highest Sharpe).

Run:  python plain_norm_stress.py [runs_per_scenario]
"""

import sys
import time
from itertools import combinations

from stress_test import SCENARIOS, gen, stats, make_sharpe
from dijkstra_stress import dijkstra


def main(runs):
    print(f"{runs} random worlds per scenario. Numbers = times it matched brute force.\n")
    tot = {"plain_low": 0, "plain_high": 0, "neg_high": 0}
    for scn in SCENARIOS:
        t0 = time.time()
        n = scn["n"]
        hits = {k: 0 for k in tot}
        for seed in range(runs):
            mean, cov = stats(gen(scn, seed))
            sharpe, _ = make_sharpe(mean, cov)
            scores = [sharpe(frozenset(c)) for k in range(1, n + 1) for c in combinations(range(n), k)]
            hi, lo = max(scores), min(scores)
            pl, ph, _ = dijkstra(n, sharpe, lambda p: (sharpe(p) - lo) / (hi - lo))
            _, nh, _ = dijkstra(n, sharpe, lambda p: -sharpe(p))
            for k, s in (("plain_low", pl), ("plain_high", ph), ("neg_high", nh)):
                hits[k] += s >= hi - 1e-9
        for k in tot:
            tot[k] += hits[k]
        print(f"{scn['id']}. {scn['name']}")
        print(f"   NOT negated, normalized 0-1: lowest cost {hits['plain_low']}/{runs}   highest Sharpe {hits['plain_high']}/{runs}")
        print(f"   negated (earlier winner)   : highest Sharpe {hits['neg_high']}/{runs}   ({time.time() - t0:.0f}s)\n")
    T = runs * len(SCENARIOS)
    print(f"ALL {T}: " + ", ".join(f"{k} {v}/{T} ({100 * v / T:.0f}%)" for k, v in tot.items()))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5000)
