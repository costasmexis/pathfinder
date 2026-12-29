"""Phase 5: precision/coverage frontier. Unknown-pair scores of the hybrid variant are multiplied by
alpha (1 = trust them fully, small = prefer atom-mapped/curated pairs), for both distance transforms.
Output: results/phase3_pareto.csv"""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, pandas as pd
import common as c

t = c.load_pair_table().drop(columns=['reactions'])
S = pd.read_csv(f'{c.RESULTS}/pair_scores_variants.csv')[['a', 'b', 'hybrid']]
t = t.merge(S, on=['a', 'b'])
bench = {k: v for k, v in c.load_benchmarks().items() if k in ('nicepath50', 'pyminer18', 'metacyc')}
rows = []
for tr in ('default', 'exp'):
    for alpha in (0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0):
        t['s'] = np.where(t.known, t.CAR, alpha * t.hybrid)
        G = c.build_graph(t, 's', tr)
        for bn, paths in bench.items():
            r = c.reference_ranks(G, paths, k=100)
            r['alpha'], r['transform'], r['benchmark'], r['idx'] = alpha, tr, bn, range(len(r))
            rows.append(r)
            s = c.summarize(r); print(f'{tr:7s} alpha {alpha:4.2f} {bn:11s} top1 {s["top1"]:5.1f} top10 {s["top10"]:5.1f} top100 {s["top100"]:5.1f}', flush=True)
        pd.concat(rows).to_csv(f'{c.RESULTS}/phase3_pareto.csv', index=False)
