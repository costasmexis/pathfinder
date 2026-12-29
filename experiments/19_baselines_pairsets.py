"""Pair-set baselines on the three benchmarks, one harness for all methods (K=100, NICEpath protocol).

Methods (each with and without cofactor nodes as path intermediates):
  hop_all          every KEGG pair, unit weights                          (unweighted shortest path)
  kegg_main        pairs KEGG labels "main" (NICEpath S2 RPAIR_main)       (KEGG RPAIR baseline of NICEpath)
  fpp_hop          pairs predicted by FindPrimaryPairs (18_), unit weights (FindPrimaryPairs + shortest path)
  fpp_car_*        FindPrimaryPairs formula-based CAR as soft weights
  known+fpp_*      NICEpath S2 CAR where known, FindPrimaryPairs CAR for the other pairs
  pyminer_t*       PyMiner's substrate-product pairs at difference threshold t (PyMiner Suppl., atom mapping by RDT
                   + Dice similarity), unit weights = the graph PyMiner enumerates paths on
  known_*, map_*, hybrid_*   NICEpath scores, + RXNMapper CAR, + learned CAR (this work)
Also reports the ceiling (share of reference pathways whose every edge exists) and, for unit-weight graphs, the number
of simple paths up to the reference length (list size an exhaustive search returns; capped at 5,000).
Output: results/baselines_ranks.csv, results/baselines_summary.csv, results/pyminer_pairs.csv
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(__file__))
from itertools import islice
import numpy as np, pandas as pd, networkx as nx
from multiprocessing import Pool
import common as c

R = c.RESULTS
t = c.load_pair_table().drop(columns=['reactions'])
V = pd.read_csv(f'{R}/pair_scores_variants.csv')[['a', 'b', 'known_only', 'map', 'hybrid']]
t = t.merge(V, on=['a', 'b'], how='left')
cof = set(pd.read_csv(f'{c.ROOT}/data/original/cofactors_KEGG.csv')['Entry'])

# ---- FindPrimaryPairs pairs
f = pd.read_csv(f'{R}/fpp_pairs.csv')
f['key'] = [tuple(sorted(x)) for x in zip(f.a, f.b)]
fg = f.groupby('key').car.max().reset_index()
fg['a'] = [k[0] for k in fg.key]; fg['b'] = [k[1] for k in fg.key]
t = t.merge(fg[['a', 'b', 'car']].rename(columns={'car': 'fpp'}), on=['a', 'b'], how='left')
t['fpp_known'] = np.where(t.known, t.CAR, t.fpp)
print('pairs', len(t), '| known', int(t.known.sum()), '| FPP', int(t.fpp.notna().sum()), flush=True)

# ---- PyMiner pairs per threshold
pm_path = f'{R}/pyminer_pairs.csv'
if not os.path.exists(pm_path):
    x = pd.read_excel(f'{c.ROOT}/data/original/KEGG_Pathway_Search_Ori.xlsx', sheet_name='Reaction')
    best = {}
    for ti, col in enumerate([f'Compound Pair ({v/10:.1f})' for v in range(1, 11)], 1):
        for s in x[col]:
            for d in json.loads(s)[:1]:              # forward dict: substrate -> [products]
                for a, bs in d.items():
                    for b in bs:
                        k = (a, b) if a <= b else (b, a)
                        best.setdefault(k, ti / 10)
    pd.DataFrame([(a, b, tt) for (a, b), tt in best.items()], columns=['a', 'b', 't_min']).to_csv(pm_path, index=False)
pm = pd.read_csv(pm_path)
print('PyMiner pairs by threshold:', {tt: int((pm.t_min <= tt).sum()) for tt in (0.1, 0.3, 0.5, 1.0)}, flush=True)

BENCH = c.load_benchmarks(); BENCH = {k: BENCH[k] for k in ('nicepath50', 'pyminer18', 'metacyc')}
ends = {p[0] for v in BENCH.values() for p in v} | {p[-1] for v in BENCH.values() for p in v}


def unit_graph(pairs):
    G = nx.Graph(); G.add_edges_from(zip(pairs.a, pairs.b), w=1.0); return G


def weighted(col, tr):
    return c.build_graph(t, col, tr)


methods = {
    'hop_all': lambda: unit_graph(t),
    'kegg_main': lambda: unit_graph(t[t.main == True]),
    'fpp_hop': lambda: unit_graph(t[t.fpp.notna()]),
    'fpp_car_default': lambda: weighted('fpp', 'default'), 'fpp_car_exp': lambda: weighted('fpp', 'exp'),
    'known+fpp_default': lambda: weighted('fpp_known', 'default'), 'known+fpp_exp': lambda: weighted('fpp_known', 'exp'),
    'pyminer_t0.1': lambda: unit_graph(pm[pm.t_min <= 0.1]),
    'pyminer_t0.5': lambda: unit_graph(pm[pm.t_min <= 0.5]),
    'pyminer_t1.0': lambda: unit_graph(pm[pm.t_min <= 1.0]),
    'known_default': lambda: weighted('known_only', 'default'), 'known_exp': lambda: weighted('known_only', 'exp'),
    'map_default': lambda: weighted('map', 'default'), 'map_exp': lambda: weighted('map', 'exp'),
    'hybrid_default': lambda: weighted('hybrid', 'default'), 'hybrid_exp': lambda: weighted('hybrid', 'exp'),
}

_G = None
def _list_size(args):
    ref, cap = args
    s, tt = ref[0], ref[-1]; L = len(ref) - 1
    if s not in _G or tt not in _G:
        return np.nan
    n = 0
    try:
        for p in nx.shortest_simple_paths(_G, s, tt):
            if len(p) - 1 > L: break
            n += 1
            if n >= cap: break
    except nx.NetworkXNoPath:
        return 0
    return n

rows, ranks = [], []
for cofmode in ('cofactors_in', 'cofactors_out'):
    for name, build in methods.items():
        G = build()
        if cofmode == 'cofactors_out':
            G = G.copy(); G.remove_nodes_from([n for n in cof if n in G and n not in ends])
        unit = name.startswith(('hop', 'kegg', 'fpp_hop', 'pyminer'))
        for bn, paths in BENCH.items():
            t0 = time.time()
            r = c.reference_ranks(G, paths, k=100)
            r['method'], r['cof'], r['benchmark'], r['idx'] = name, cofmode, bn, range(len(r))
            ranks.append(r)
            s = c.summarize(r); s.update(method=name, cof=cofmode, benchmark=bn, n=len(paths), ceiling=round(c.embeddable(G, paths), 1))
            if unit and bn == 'metacyc':
                _G = G
                with Pool(48) as pool:
                    sz = np.array(pool.map(_list_size, [(p, 5000) for p in paths], chunksize=4), dtype=float)
                ok = ~np.isnan(sz) & (sz > 0)
                s.update(list_size_median=float(np.median(sz[ok])) if ok.any() else np.nan, list_size_capped=float(np.mean(sz[ok] >= 5000)) if ok.any() else np.nan)
            rows.append(s)
            print(f"{cofmode:13s} {name:18s} {bn:11s} top1 {s['top1']:5.1f} top10 {s['top10']:5.1f} top100 {s['top100']:5.1f} ceiling {s['ceiling']:5.1f}  [{time.time()-t0:.0f}s]", flush=True)
        pd.DataFrame(rows).to_csv(f'{R}/baselines_summary.csv', index=False)
        pd.concat(ranks).to_csv(f'{R}/baselines_ranks.csv', index=False)
print('done')
