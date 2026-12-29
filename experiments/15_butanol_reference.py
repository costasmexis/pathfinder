"""Phase 4d: where does the experimentally validated butanol route (Shen et al. 2011: thiolase, hbd, crt, ter, adhE)
rank among the K shortest paths from acetyl-CoA / pyruvate / glucose-derived sources? Also reports every
benchmark with cofactors excluded as path nodes (the application-level constraint used in 08).
Output: results/butanol_reference.csv, results/phase5_nocofactor_nodes.csv"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, networkx as nx
import common as c

t = c.load_pair_table().drop(columns=['reactions'])
S = pd.read_csv(f'{c.RESULTS}/pair_scores_final.csv')
t = t.merge(S[['a', 'b', 'score']], on=['a', 'b'], how='inner')
G = c.build_graph(t, 'score', 'default')
cof = pd.read_csv(f'{c.ROOT}/data/original/cofactors_KEGG.csv')['Entry'].tolist()

# Shen 2011 route as KEGG compounds (acetyl-CoA -> acetoacetyl-CoA -> (S)-3-hydroxybutanoyl-CoA -> crotonoyl-CoA -> butanoyl-CoA -> butanal -> 1-butanol)
shen = ['C00024', 'C00332', 'C01144', 'C00877', 'C00136', 'C01412', 'C06142']
sources = {'acetyl-CoA': shen, 'pyruvate': ['C00022', 'C00024'] + shen[1:]}
Gn = G.copy(); Gn.remove_nodes_from([n for n in cof if n in Gn and n not in ('C00022', 'C00024', 'C06142')])
rows = []
for gname, g in (('with cofactor nodes', G), ('cofactor nodes removed', Gn)):
    r = c.reference_ranks(g, list(sources.values()), k=100)
    for (name, p), (_, x) in zip(sources.items(), r.iterrows()):
        edges = [(a, b) for a, b in zip(p[:-1], p[1:])]
        missing = [e for e in edges if not g.has_edge(*e)]
        rows.append(dict(graph=gname, source=name, rank=x['rank'], status=x['status'], missing_edges=len(missing)))
        print(gname, name, dict(x), 'missing edges:', missing, flush=True)
# same check with unknown-pair scores damped by alpha = 0.5 (the precision-leaning point of the Pareto sweep, 14_pareto.py)
t['score_a'] = np.where(S.set_index(['a', 'b']).loc[list(zip(t.a, t.b)), 'known'].values, t.score, 0.5 * t.score)
Ga = c.build_graph(t, 'score_a', 'default'); Ga.remove_nodes_from([n for n in cof if n in Ga and n not in ('C00022', 'C00024', 'C06142')])
r = c.reference_ranks(Ga, list(sources.values()), k=100)
for (name, p), (_, x) in zip(sources.items(), r.iterrows()):
    rows.append(dict(graph='cofactor nodes removed, alpha 0.5', source=name, rank=x['rank'], status=x['status'], missing_edges=0))
    print('alpha 0.5', name, dict(x), flush=True)
pd.DataFrame(rows).to_csv(f'{c.RESULTS}/butanol_reference.csv', index=False)

# effect of removing cofactor nodes on the benchmarks (reference pathways never contain a cofactor intermediate)
out = []
for bn, paths in c.load_benchmarks().items():
    if bn not in ('nicepath50', 'pyminer18', 'metacyc'):
        continue
    for gname, g in (('with cofactor nodes', G), ('cofactor nodes removed', None)):
        if g is None:
            keep = [p for p in paths]
            g = G.copy(); g.remove_nodes_from([n for n in cof if n in g and not any(n in (p[0], p[-1]) for p in paths)])
        r = c.reference_ranks(g, paths, k=100)
        s = c.summarize(r); s.update(graph=gname, benchmark=bn); out.append(s)
        print(bn, gname, {k: round(v, 1) for k, v in s.items() if k.startswith('top') or k == 'mrr'}, flush=True)
pd.DataFrame(out).to_csv(f'{c.RESULTS}/phase5_nocofactor_nodes.csv', index=False)
