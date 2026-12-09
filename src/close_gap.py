"""Closing the gap: make each node a PORTFOLIO (a set of strategies), not a single strategy.
A) 4-strategy graph, normalized weights, explore everything, pick the highest Sharpe reached.
B) 10-strategy demo, best 3, change-in-Sharpe weights: exact, with early stop."""
import heapq, math
from itertools import combinations
import five_node_test as t
import dijkstra_strategy_selection as d

def subset_dijkstra_highest(r):
    shs = {frozenset(c): t.sharpe_of(c, r) for k in range(1, 5) for c in combinations(t.NAMES, k)}
    hi, lo = max(shs.values()), min(shs.values())
    w = lambda S: (hi - shs[S]) / (hi - lo)
    dist, done, heap, cnt = {frozenset(): 0.0}, set(), [(0.0, 0, frozenset())], 1
    while heap:
        c, _, S = heapq.heappop(heap)
        if S in done: continue
        done.add(S)
        for x in t.NAMES:
            if x in S: continue
            T = S | {x}; nc = c + w(T)
            if nc < dist.get(T, math.inf):
                dist[T] = nc; heapq.heappush(heap, (nc, cnt, T)); cnt += 1
    reached = [S for S in done if S]
    return max(reached, key=lambda S: shs[S]), len(reached), max(shs.values())

wrong = 0
for s in range(1000):
    r = t.make_returns(s)
    best, n_reached, bf = subset_dijkstra_highest(r)
    wrong += abs(t.sharpe_of(best, r) - bf) > 1e-9
print(f"A) portfolio nodes, normalized, highest Sharpe: worse than brute force in {wrong}/1000 (reached {n_reached} of 15 portfolios)")

def delta_dijkstra(r, k):
    names = [s[0] for s in d.STRATEGIES]
    cache = {frozenset(): 0.0}
    def sh(S):
        if S not in cache: cache[S] = d.sharpe(d.portfolio_returns(S, r))
        return cache[S]
    C = 20.0                                   # bigger than any one-step Sharpe change
    dist, done, heap, cnt = {frozenset(): 0.0}, set(), [(0.0, 0, frozenset())], 1
    while heap:
        c, _, S = heapq.heappop(heap)
        if S in done: continue
        done.add(S)
        if len(S) == k: return S, len(cache) - 1
        for x in names:
            if x in S: continue
            T = S | {x}; w = C - (sh(T) - sh(S)); nc = c + w
            if nc < dist.get(T, math.inf):
                dist[T] = nc; heapq.heappush(heap, (nc, cnt, T)); cnt += 1

wrong, work = 0, []
for s in range(300):
    r = d.make_returns(s)
    S, calcs = delta_dijkstra(r, 3)
    bf = max(d.sharpe(d.portfolio_returns(c, r)) for c in combinations([x[0] for x in d.STRATEGIES], 3))
    wrong += abs(d.sharpe(d.portfolio_returns(S, r)) - bf) > 1e-9
    work.append(calcs)
print(f"B) portfolio nodes, best 3 of 10, change-in-Sharpe weights: worse than brute force in {wrong}/300; "
      f"Sharpe calcs avg {sum(work)/len(work):.0f} vs brute force 120 (best 3) / 175 (all sizes up to 3)")
