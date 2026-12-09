"""Why does the baseline miss hedged pairs? Shape of the true best portfolio in the hedged scenario
(1,000 worlds), and how often the seed-pairs version misses each shape.

Run:  python hedge_why.py
"""
from collections import Counter
from itertools import combinations
from stress_test import SCENARIOS, gen, stats, make_sharpe
from hedge_fix import search
scn = SCENARIOS[4]; n = scn["n"]
shape = Counter(); miss_shape = Counter()
for seed in range(1000):
    mean, cov = stats(gen(scn, seed)); sh, _ = make_sharpe(mean, cov)
    allp = [frozenset(c) for r in range(1, n+1) for c in combinations(range(n), r)]
    bp = max(allp, key=sh)
    # pairs are (0,1),(2,3),(4,5->replaced by strong single 5); 4 = orphan leg
    pairs = sum(1 for a, b in ((0,1),(2,3)) if a in bp and b in bp)
    desc = f"{pairs} full pair(s), {len(bp)} strategies" + (", +strong single" if 5 in bp else "")
    shape[desc] += 1
    best, _ = search(n, sh, cov, seed_pairs=True)
    if best < sh(bp) - 1e-9: miss_shape[desc] += 1
for d, c in shape.most_common(): print(f"{c:4}  {d}   seed-pairs missed {miss_shape[d]}")
