"""Phase 3/5: pathway recovery of every score variant on all benchmarks (K=100).
Saves every reference rank: results/phase3_ranks.csv  (variant, transform, benchmark, idx, rank, status)."""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, pandas as pd
import common as c

t = c.load_pair_table().drop(columns=['reactions'])
S = pd.read_csv(f'{c.RESULTS}/pair_scores_variants.csv')
t = t.merge(S.drop(columns=['known']), on=['a', 'b'])
bench = c.load_benchmarks()
bench = {k: v for k, v in bench.items() if k in ('nicepath50', 'pyminer18', 'metacyc')}

jobs = [(v, 'exp') for v in ['known_only', 'ml', 'clf', 'map', 'hybrid', 'hybrid_a0.5', 'hybrid_a0.75', 'ml_a0.5', 'ml_a0.75']]
jobs += [(v, 'default') for v in ['known_only', 'ml', 'hybrid']]
out = []
for var, tr in jobs:
    G = c.build_graph(t, var, tr)
    for bn, paths in bench.items():
        t0 = time.time()
        r = c.reference_ranks(G, paths, k=100)
        r['variant'], r['transform'], r['benchmark'], r['idx'] = var, tr, bn, range(len(r))
        out.append(r)
        s = c.summarize(r)
        print(f'{var:13s} {tr:7s} {bn:11s} ceil {c.embeddable(G, paths):5.1f}  top1 {s["top1"]:5.1f} top3 {s["top3"]:5.1f} '
              f'top10 {s["top10"]:5.1f} top100 {s["top100"]:5.1f}  ({time.time()-t0:.0f}s)', flush=True)
    pd.concat(out).to_csv(f'{c.RESULTS}/phase3_ranks.csv', index=False)
