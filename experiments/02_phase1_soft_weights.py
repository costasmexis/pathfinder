"""Phase 1 (go/no-go): hard main-pair filter vs soft CAR-style edge weights,
with and without ML-predicted edges, on two benchmarks (K=100)."""
import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import common as c

t = c.load_pair_table(); bench = c.load_benchmarks()
fps = c.compound_fps()
X, valid = c.pair_matrix(t, fps)
known = t.known.values
print(f'pairs {len(t)}  known {known.sum()}  unknown {(~known).sum()}  '
      f'unknown with features {(~known & valid).sum()}')

# baseline CAR regressor trained on ALL known pairs (used only for unknown pairs)
rf = RandomForestRegressor(n_estimators=300, n_jobs=48, random_state=42, min_samples_leaf=2)
m = known & valid
rf.fit(X[m], t.CAR.values[m])
t['pred_car'] = np.nan
mu = ~known & valid
t.loc[mu, 'pred_car'] = rf.predict(X[mu])
t['score_known'] = t.CAR                                   # known pairs only (= NICEpath graph)
t['score_all'] = np.where(known, t.CAR, t.pred_car)         # known + predicted
t['score_thr'] = np.where(known, t.CAR, np.where(t.pred_car >= 0.34, t.pred_car, np.nan))
print('predicted CAR of unknown pairs: mean %.3f, share >=0.34: %.1f%%' %
      (t.pred_car.mean(), 100 * (t.pred_car >= 0.34).mean()))
t.drop(columns=['reactions']).to_csv(f'{c.RESULTS}/phase1_pair_scores.csv', index=False)

rows = []
configs = [('known only (NICEpath graph)', 'score_known'),
           ('known + predicted (all)', 'score_all'),
           ('known + predicted (>=0.34)', 'score_thr')]
for tr in ('default', 'sqrt', 'exp'):
    for name, col in configs:
        G = c.build_graph(t, col, tr)
        for bn, paths in bench.items():
            t0 = time.time()
            r = c.reference_ranks(G, paths, k=100)
            s = c.summarize(r); s.update(transform=tr, graph=name, benchmark=bn,
                                         ceiling=round(c.embeddable(G, paths), 1),
                                         nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                                         secs=round(time.time() - t0))
            rows.append(s); print(s, flush=True)
pd.DataFrame(rows).to_csv(f'{c.RESULTS}/phase1_soft_weights.csv', index=False)
