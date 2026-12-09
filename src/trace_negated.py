"""
Step-by-step trace of Dijkstra with NEGATED Sharpe on the 5-node graph (seed 3).
Edge weight = -(Sharpe of the combined portfolio after taking the edge).
After every iteration, prints the table: each node's current best cost and path from Start.

Run:  python trace_negated.py [seed]
"""

import heapq
import math
import sys

from five_node_test import NAMES, make_returns, sharpe_of

SHORT = {0: "Start", 1: "Corn", 2: "Soybean", 3: "Nat gas", 4: "Coffee"}


def path_str(p):
    return " -> ".join(["Start"] + [SHORT[s] for s in p]) if p is not None else "-"


def table(dist, path, visited):
    print(f"    {'Node':10} {'Cost':>8}  {'Visited':8} Path from Start")
    for n in [0, 1, 2, 3, 4]:
        c = dist.get(n, math.inf)
        cs = "inf" if c == math.inf else f"{c:+.2f}"
        print(f"    {SHORT[n]:10} {cs:>8}  {'yes' if n in visited else 'no':8} {path_str(path.get(n)) if n in dist else '-'}")


def main(seed):
    returns = make_returns(seed)
    print(f"Seed {seed}. Edge weight = -Sharpe of the combined portfolio (equal-weight daily returns).\n")

    dist, path, visited = {0: 0.0}, {0: []}, set()
    heap = [(0.0, 0)]
    print("INITIAL")
    table(dist, path, visited)

    it = 0
    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        it += 1
        visited.add(u)
        print(f"\nITERATION {it}: visit {SHORT[u]} (cost {d:+.2f}, path {path_str(path[u])}) -> locked")
        for v in NAMES:
            if v == u:
                continue
            name = f"{SHORT[u]} -> {SHORT[v]}"
            if v in path[u]:
                print(f"  {name:20} skip: {SHORT[v]} is already in this portfolio (loop)")
                continue
            port = path[u] + [v]
            sh = sharpe_of(port, returns)
            w = -sh
            nd = d + w
            members = " + ".join(SHORT[s] for s in sorted(port))
            calc = f"portfolio {members}: Sharpe {sh:+.2f}, weight {w:+.2f}, path cost {d:+.2f} + ({w:+.2f}) = {nd:+.2f}"
            if v in visited:
                note = "  <-- cheaper, but ignored" if nd < dist[v] - 1e-12 else ""
                print(f"  {name:20} {calc} | {SHORT[v]} already locked at {dist[v]:+.2f}{note}")
                continue
            old = dist.get(v, math.inf)
            olds = "inf" if old == math.inf else f"{old:+.2f}"
            if nd < old:
                dist[v], path[v] = nd, port
                heapq.heappush(heap, (nd, v))
                print(f"  {name:20} {calc} | < {olds} -> UPDATE")
            else:
                print(f"  {name:20} {calc} | not < {olds} -> keep")
        print("  Table after this iteration:")
        table(dist, path, visited)

    best = min((n for n in dist if n), key=lambda n: dist[n])
    p = path[best]
    print(f"\nDIJKSTRA ANSWER: cheapest node {SHORT[best]}, path {path_str(p)}")
    print(f"  portfolio {' + '.join(SHORT[s] for s in sorted(p))}: Sharpe {sharpe_of(p, returns):+.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
