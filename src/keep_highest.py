"""Variant: each node's slot keeps the portfolio with the HIGHEST SHARPE (not the lowest path cost).
Visit order: the node whose stored portfolio has the highest Sharpe goes first.
If a slot gets a better portfolio later, that node is visited again (no permanent lock)."""
import heapq, sys
import five_node_test as t
S = {1: "Corn", 2: "Soybean", 3: "Nat gas", 4: "Coffee"}
nm = lambda p: " + ".join(S[x] for x in sorted(p))

def run(r, show=False):
    slot, best_sh = {}, {}
    heap = []
    for v in t.NAMES:                                   # Start -> every strategy
        slot[v] = [v]; best_sh[v] = t.sharpe_of([v], r); heapq.heappush(heap, (-best_sh[v], v))
    it = 0
    if show: print_table(0, "Start", slot, best_sh)
    while heap:
        negsh, u = heapq.heappop(heap)
        if -negsh < best_sh[u] - 1e-12: continue        # stale entry
        it += 1
        for v in t.NAMES:
            if v in slot[u]: continue
            p = slot[u] + [v]; sh = t.sharpe_of(p, r)
            if sh > best_sh[v] + 1e-12:                  # keep the higher Sharpe
                slot[v] = p; best_sh[v] = sh; heapq.heappush(heap, (-sh, v))
        if show: print_table(it, S[u], slot, best_sh)
    best = max(t.NAMES, key=lambda n: best_sh[n])
    return slot[best], best_sh[best]

def print_table(it, visited, slot, sh):
    print(f"Iteration {it} (visit {visited}): " + " | ".join(f"{S[n]}: {nm(slot[n])} {sh[n]:.2f}" for n in t.NAMES))

if __name__ == "__main__":
    r = t.make_returns(20)
    p, sh = run(r, show=True)
    bs, bp = t.brute_force(r)[0]
    print(f"\nSeed 20 pick: {nm(p)} {sh:.2f} | brute force: {nm(bp)} {bs:.2f}\n")
    wrong = 0
    for s in range(1000):
        r = t.make_returns(s); p, sh = run(r)
        wrong += abs(sh - t.brute_force(r)[0][0]) > 1e-9
    print(f"1000 runs: worse than brute force in {wrong}")
