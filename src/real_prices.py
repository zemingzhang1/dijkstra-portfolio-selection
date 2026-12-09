"""
Real-price check: run every Dijkstra version on actual commodity futures prices and compare
with brute force.

Data: data/futures_1y_close.csv, daily closes of 10 front-month futures from Yahoo Finance
(2025-12-08 .. 2026-12-07), fetched by data/fetch_futures.py.

Strategies: each contract can be held LONG or SHORT, so there are 20 "legs". A portfolio may
not hold both legs of the same contract. Equal weights, daily rebalanced. This lets the search
build real spreads, e.g. long soybeans + short soybean meal.

Brute force: every valid portfolio = 3^10 - 1 = 59,048 (each contract is long, short, or out).

Caveats: one year, one market, no costs; continuous front-month series include roll jumps.
This is three data points (full year, first half, second half), not a statistical test.

Run:  python real_prices.py
"""

import csv
import math
import os
from itertools import product

from dijkstra_stress import dijkstra
from hedge_fix import search

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "data", "futures_1y_close.csv")
BAD = -1e9


def load():
    with open(CSV, newline="") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:]
    prices = [[float(x) for x in r[1:]] for r in rows[1:]]
    rets = [[prices[d][j] / prices[d - 1][j] - 1 for d in range(1, len(prices))] for j in range(len(names))]
    return names, [r[0] for r in rows[2:]], rets


def build(names, rets, lo, hi):
    """20 legs (long and short of each contract) over days lo..hi; mean, cov and a Sharpe function."""
    legs, label, contract = [], [], []
    for j, nm in enumerate(names):
        for sign, tag in ((1, "LONG"), (-1, "SHORT")):
            legs.append([sign * x for x in rets[j][lo:hi]])
            label.append(f"{tag} {nm}")
            contract.append(j)
    n, days = len(legs), hi - lo
    mean = [sum(r) / days for r in legs]
    dev = [[x - mean[i] for x in legs[i]] for i in range(n)]
    cov = [[sum(a * b for a, b in zip(dev[i], dev[j])) / (days - 1) for j in range(n)] for i in range(n)]
    cache = {}

    def sharpe(S):
        key = frozenset(S)
        if key not in cache:
            cs = [contract[i] for i in key]
            if len(set(cs)) < len(cs):
                cache[key] = BAD                      # long and short of the same contract
            else:
                k = len(key)
                m = sum(mean[i] for i in key) / k
                v = sum(cov[i][j] for i in key for j in key) / (k * k)
                cache[key] = m / math.sqrt(v) * math.sqrt(252) if v > 0 else 0.0
        return cache[key]
    return n, label, cov, sharpe


def brute(names, sharpe):
    best, best_p, count = BAD, None, 0
    for choice in product((None, 0, 1), repeat=len(names)):   # out / long / short per contract
        p = [2 * j + c for j, c in enumerate(choice) if c is not None]
        if p:
            count += 1
            s = sharpe(p)
            if s > best:
                best, best_p = s, p
    return best, best_p, count


def main():
    names, dates, rets = load()
    total = len(rets[0])
    windows = [("Full year", 0, total), ("First half", 0, total // 2), ("Second half", total // 2, total)]
    versions = [
        ("Negated, lowest cost", None),
        ("Negated, highest Sharpe", None),
        ("+ pair moves (all pairs)", dict(pair_moves="all")),
        ("+ bundle hedges (corr<-0.5)", dict(pair_moves=-0.5)),
    ]
    for wname, lo, hi in windows:
        n, label, cov, sharpe = build(names, rets, lo, hi)
        bs, bp, bcount = brute(names, sharpe)
        print(f"=== {wname}: {dates[lo]} .. {dates[hi - 1]} ({hi - lo} trading days)")
        print(f"Brute force ({bcount:,} portfolios): Sharpe {bs:.2f}  =  " + " + ".join(label[i] for i in sorted(bp)))
        low, high, touched = dijkstra(n, sharpe, lambda p: -sharpe(p))
        results = {"Negated, lowest cost": (low, touched), "Negated, highest Sharpe": (high, touched)}
        for name, opts in versions[2:]:
            results[name] = search(n, sharpe, cov, **opts)
        for name, _ in versions:
            s, c = results[name]
            mark = "MATCH" if s >= bs - 1e-9 else f"miss (short by {bs - s:.2f})"
            print(f"   {name:30} Sharpe {s:6.2f}   scored {c:5,}   {mark}")
        print()


if __name__ == "__main__":
    main()
