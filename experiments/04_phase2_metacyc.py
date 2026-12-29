"""Phase 2: the Phase-1 graphs on the independent MetaCyc benchmark (K=100)."""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, pandas as pd
import common as c

t = c.load_pair_table()
sc = pd.read_csv(f'{c.RESULTS}/phase1_pair_scores.csv')[['a', 'b', 'pred_car', 'score_all', 'score_thr']]
t = t.merge(sc, on=['a', 'b'])
t['score_known'] = t.CAR
bench = {k: v for k, v in c.load_benchmarks().items() if k.startswith('metacyc')}
rows = []
for tr in ('default', 'exp'):
    for name, col in [('known only', 'score_known'), ('known + predicted (all)', 'score_all'),
                      ('known + predicted (>=0.34)', 'score_thr')]:
        G = c.build_graph(t, col, tr)
        for bn, paths in bench.items():
            t0 = time.time(); r = c.reference_ranks(G, paths, k=100)
            s = c.summarize(r); s.update(transform=tr, graph=name, benchmark=bn, n=len(paths),
                                         ceiling=round(c.embeddable(G, paths), 1), secs=round(time.time() - t0))
            rows.append(s); print(s, flush=True)
G = c.build_hard_graph(t, t.a.notna())          # every pair, hop count only
for bn, paths in bench.items():
    r = c.reference_ranks(G, paths, k=100); s = c.summarize(r)
    s.update(transform='-', graph='all pairs, hop count', benchmark=bn, n=len(paths),
             ceiling=round(c.embeddable(G, paths), 1)); rows.append(s); print(s, flush=True)
pd.DataFrame(rows).to_csv(f'{c.RESULTS}/phase2_metacyc.csv', index=False)
