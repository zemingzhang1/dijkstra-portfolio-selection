"""
5-node graph test: brute force vs Dijkstra, with a proper Sharpe aggregation at every step.

  Node 0      = empty portfolio (start). Edges 0 -> 1, 2, 3, 4. Nothing goes back to 0.
  Nodes 1..4  = strategies. Each links to the other three, in both directions.
  Walking a path builds a portfolio: 0 -> 2 -> 4 means the portfolio {2, 4}.
  Edge weight is computed when the edge is used, from the COMBINED daily returns of
  every strategy on the path so far (equal weights), never by adding Sharpe ratios.

Run:  python five_node_test.py            (shows the example run, then the failure rate)
      python five_node_test.py <seed>     (shows one seed)
"""

import heapq
import math
import random
import sys
from itertools import combinations

DAYS = 252
NAMES = {1: "Corn spread", 2: "Soybean crush", 3: "Nat gas momentum", 4: "Coffee mean-rev"}


def make_returns(seed):
    rng = random.Random(seed)
    factor = [rng.gauss(0, 0.006) for _ in range(DAYS)]
    returns = {}
    for s in NAMES:
        mu, vol, beta = rng.uniform(-0.0002, 0.0008), rng.uniform(0.005, 0.02), rng.uniform(-0.8, 0.8)
        returns[s] = [mu + beta * factor[d] + rng.gauss(0, vol) for d in range(DAYS)]
    return returns


def sharpe_of(portfolio, returns):
    """Proper aggregation: average the daily returns of the members, then mean / stdev * sqrt(252)."""
    if not portfolio:
        return 0.0
    daily = [sum(returns[s][d] for s in portfolio) / len(portfolio) for d in range(DAYS)]
    mean = sum(daily) / DAYS
    var = sum((x - mean) ** 2 for x in daily) / (DAYS - 1)
    return mean / math.sqrt(var) * math.sqrt(DAYS)


def label(portfolio):
    return "{" + ", ".join(str(s) for s in sorted(portfolio)) + "}"


def brute_force(returns):
    """Every non-empty portfolio of strategies 1..4 (15 of them)."""
    allp = [c for k in range(1, 5) for c in combinations(NAMES, k)]
    scored = sorted(((sharpe_of(p, returns), p) for p in allp), reverse=True)
    return scored


def dijkstra(returns, weight_fn, log=None):
    """Textbook Dijkstra: pop the cheapest node, mark it visited (final), relax its edges.
    The edge weight depends on the path so far, so we keep the path (portfolio) for each node."""
    dist = {0: 0.0}
    path = {0: []}
    visited = set()
    heap = [(0.0, 0)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        if log is not None:
            log.append(f"  visit node {u}  (cost {d:+.2f}, portfolio {label(path[u]) if path[u] else '{}'})  -> locked")
        for v in NAMES:                          # every edge goes to 1..4, never back to 0
            if v == u:
                continue
            new_port = path[u] + [v]
            if v in path[u]:
                if log is not None:
                    log.append(f"      {u}->{v}: skip, strategy {v} is already in this portfolio (going back is a loop)")
                continue
            if v in visited:
                if log is not None:
                    w = weight_fn(new_port, path[u], returns)
                    better = " <-- would be cheaper, but node is locked" if d + w < dist[v] - 1e-12 else ""
                    log.append(f"      {u}->{v}: skip, node {v} already visited (path cost would be {d + w:+.2f}){better}")
                continue
            w = weight_fn(new_port, path[u], returns)
            nd = d + w
            if nd < dist.get(v, math.inf):
                if log is not None:
                    old = dist.get(v, math.inf)
                    log.append(f"      {u}->{v}: portfolio {label(new_port)} Sharpe {sharpe_of(new_port, returns):.2f}, "
                               f"edge {w:+.2f}, path cost {nd:+.2f}  (was {old:+.2f}) -> update")
                dist[v] = nd
                path[v] = new_port
                heapq.heappush(heap, (nd, v))
            elif log is not None:
                log.append(f"      {u}->{v}: path cost {nd:+.2f} not better than {dist[v]:+.2f}")
    # Dijkstra's answer = the cheapest node; its path is the chosen portfolio
    best_node = min((n for n in dist if n != 0), key=lambda n: dist[n])
    return dist, path, best_node


def all_simple_paths_best(returns, weight_fn):
    """True shortest path to each node over ALL simple paths (what Dijkstra should have found)."""
    best = {}
    for k in range(1, 5):
        for perm in __import__("itertools").permutations(NAMES, k):
            cost, prev = 0.0, []
            for s in perm:
                cost += weight_fn(prev + [s], prev, returns)
                prev = prev + [s]
            end = perm[-1]
            if cost < best.get(end, (math.inf,))[0]:
                best[end] = (cost, list(perm))
    return best


# ---- the weights ----
def w_negated(new_port, prev_port, returns):
    return -sharpe_of(new_port, returns)


def make_w_c_minus(C):
    def w(new_port, prev_port, returns):
        return C - sharpe_of(new_port, returns)
    return w


def run_one(seed, verbose=True):
    returns = make_returns(seed)
    ranked = brute_force(returns)
    bf_sharpe, bf_port = ranked[0]
    C = ranked[0][0] + 1.0

    out = {}
    for name, wfn in [("NEGATED Sharpe  (edge = -Sharpe of new portfolio)", w_negated),
                      (f"C - Sharpe      (edge = {C:.2f} - Sharpe of new portfolio)", make_w_c_minus(C))]:
        log = []
        dist, path, best_node = dijkstra(returns, wfn, log)
        port = path[best_node]
        truth = all_simple_paths_best(returns, wfn)
        out[name] = (port, sharpe_of(port, returns), dist, truth, log)

    if verbose:
        print(f"Seed {seed}. Strategies: " + ", ".join(f"{k}={v}" for k, v in NAMES.items()))
        print("\nSingle-strategy Sharpe (edge 0 -> n):")
        for s in NAMES:
            print(f"  {s} {NAMES[s]:18} {sharpe_of([s], returns):+.2f}")
        print("\nBRUTE FORCE: all 15 portfolios, best first")
        for sh, p in ranked:
            print(f"  {label(p):14} Sharpe {sh:+.2f}")
        print(f"  => best: {label(bf_port)}  Sharpe {bf_sharpe:+.2f}")
        for name, (port, sh, dist, truth, log) in out.items():
            print(f"\nDIJKSTRA, {name}")
            print("\n".join(log))
            print("  Final distances vs the true shortest path (all simple paths checked):")
            for n in NAMES:
                tc, tp = truth[n]
                flag = "" if abs(dist[n] - tc) < 1e-9 else "   <-- WRONG"
                print(f"    node {n}: Dijkstra {dist[n]:+.2f} via 0->{'->'.join(map(str, out[name][0] if False else []))}"
                      if False else
                      f"    node {n}: Dijkstra {dist[n]:+.2f}   true shortest {tc:+.2f} via 0->{'->'.join(map(str, tp))}{flag}")
            verdict = "MATCHES brute force" if abs(sh - bf_sharpe) < 1e-9 else f"WORSE than brute force ({bf_sharpe:+.2f})"
            print(f"  => Dijkstra picks {label(port)}  Sharpe {sh:+.2f}  -> {verdict}")
    return bf_sharpe, {k: v[1] for k, v in out.items()}, {k: any(abs(v[2][n] - v[3][n][0]) > 1e-9 for n in NAMES) for k, v in out.items()}


def failure_rate(n=1000):
    keys = None
    picks_wrong, dist_wrong = {}, {}
    for seed in range(n):
        bf, picks, wrongdist = run_one(seed, verbose=False)
        # C's value is in the label and changes every seed, so key by the label's first word
        picks = {k.split()[0]: v for k, v in picks.items()}
        wrongdist = {k.split()[0]: v for k, v in wrongdist.items()}
        keys = list(picks)
        for k in keys:
            picks_wrong[k] = picks_wrong.get(k, 0) + (abs(picks[k] - bf) > 1e-9)
            dist_wrong[k] = dist_wrong.get(k, 0) + wrongdist[k]
    print(f"\n=== Over {n} random seeds ===")
    for k in keys:
        print(f"  {k.split('(')[0].strip():16}: picked a worse portfolio than brute force in {picks_wrong[k]} runs; "
              f"locked in a wrong shortest-path cost in {dist_wrong[k]} runs")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_one(int(sys.argv[1]))
    else:
        run_one(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
        failure_rate()
