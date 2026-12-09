"""Dijkstra with min-max normalized weights: w = (maxS - S) / (maxS - minS), in [0, 1].
Compares against brute force and against plain negation, on the same 5-node graph."""
import math, sys
import five_node_test as t

def make_w_norm(returns):
    shs = [sh for sh, _ in t.brute_force(returns)]
    hi, lo = max(shs), min(shs)
    return (lambda new, prev, r: (hi - t.sharpe_of(new, r)) / (hi - lo)), hi, lo

def show(seed):
    r = t.make_returns(seed)
    ranked = t.brute_force(r)
    w, hi, lo = make_w_norm(r)
    print(f"Seed {seed}: max Sharpe {hi:+.2f}, min Sharpe {lo:+.2f}  ->  weight = ({hi:.2f} - Sharpe) / {hi - lo:.2f}")
    print("  Normalized weight of every portfolio (best first):")
    for sh, p in ranked:
        print(f"    {t.label(p):14} Sharpe {sh:+.2f}  weight {(hi - sh) / (hi - lo):.3f}")
    log = []
    dist, path, bn = t.dijkstra(r, w, log)
    print("\n".join(log))
    truth = t.all_simple_paths_best(r, w)
    for n in t.NAMES:
        flag = "" if abs(dist[n] - truth[n][0]) < 1e-9 else "  <-- WRONG"
        print(f"    node {n}: cost {dist[n]:.3f}  true shortest {truth[n][0]:.3f}{flag}")
    pick = t.sharpe_of(path[bn], r)
    print(f"  => Dijkstra picks {t.label(path[bn])} Sharpe {pick:+.2f} | brute force {t.label(ranked[0][1])} {ranked[0][0]:+.2f}\n")

def rate(n=1000, only_positive=False):
    tot = wrong = wrongcost = 0
    for s in range(n * (3 if only_positive else 1)):
        r = t.make_returns(s); ranked = t.brute_force(r)
        if only_positive and min(sh for sh, _ in ranked) <= 0: continue
        tot += 1
        w, _, _ = make_w_norm(r)
        dist, path, bn = t.dijkstra(r, w)
        truth = t.all_simple_paths_best(r, w)
        wrong += abs(t.sharpe_of(path[bn], r) - ranked[0][0]) > 1e-9
        wrongcost += any(abs(dist[k] - truth[k][0]) > 1e-9 for k in t.NAMES)
    print(f"  {'all-positive runs' if only_positive else 'all runs':17}: {tot} runs, worse pick than brute force {wrong}, wrong locked cost {wrongcost}")

if __name__ == "__main__":
    for s in (sys.argv[1:] or ["3", "7"]):
        show(int(s))
    print("Normalized weights over many seeds:")
    rate(1000)
    rate(1000, only_positive=True)
