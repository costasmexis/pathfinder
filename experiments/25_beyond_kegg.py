"""Beyond KEGG: atom-mapped pair weights on the merged KndPad reaction database (KEGG + Rhea + MetaCyc + MetaNetX).

The supplement of PyMiner (Song et al. 2022) gives a merged database, KndPad: 20,237 compounds, 25,514 reactions (9,928
linked to KEGG, 10,574 to Rhea, 3,661 only to MetaCyc) and the 2,812 MetaCyc pathways written in its identifiers
(data/external/pyminer_S1_table.xlsx). 05_atom_map_car.py --kndpad [--second-pass] atom-maps its reactions with RXNMapper.
Here each pair gets CAR = the largest mapped CAR over the allowed reactions, edges get distance 1/CAR, and the reference
pathways are ranked among the K = 100 shortest paths (same protocol as the KEGG benchmark).

Reaction sets (what the graph may use):
  KEGG        reactions linked to KEGG (the information the KEGG graph already has, in KndPad identifiers)
  KEGG+Rhea   adds reactions linked to Rhea only: the realistic extension of KEGG
  all         adds reactions found only in MetaCyc. Circular for the MetaCyc benchmark (those reactions exist because
              MetaCyc pathways use them), so it is reported as an upper bound only.
Run in the `pathfinder` environment:  python experiments/25_beyond_kegg.py
Output: results/beyond_kegg_ranks.csv, results/beyond_kegg_summary.csv
"""
import os, json, sys
import numpy as np, pandas as pd
import networkx as nx
sys.path.insert(0, os.path.dirname(__file__))
import common as c

XLSX = os.path.join(c.ROOT, 'data', 'external', 'pyminer_S1_table.xlsx')
rx = pd.read_excel(XLSX, 'Reaction (KndPad)', dtype=str, usecols=['Entry', 'KEGG', 'Rhea'])
pw = pd.read_excel(XLSX, 'Pathway (KndPad)', dtype=str)


def nonempty(s):
    """Cross-reference cells hold a JSON list, '[]' or '""' when there is no link."""
    return s.apply(lambda x: bool(json.loads(x)) if isinstance(x, str) and x else False)


rx['kegg'], rx['rhea'] = nonempty(rx.KEGG), nonempty(rx.Rhea)
SETS = {'KEGG': set(rx.Entry[rx.kegg]), 'KEGG+Rhea': set(rx.Entry[rx.kegg | rx.rhea]), 'all': set(rx.Entry)}
print({k: len(v) for k, v in SETS.items()}, flush=True)

P = pd.concat([pd.read_csv(f) for f in (f'{c.RESULTS}/kndpad_atom_mapped_pairs.csv',
                                         f'{c.RESULTS}/kndpad_atom_mapped_pairs_second_pass.csv') if os.path.exists(f)])
print('mapped reactions', P.reaction.nunique(), 'of', len(rx), flush=True)

refs = [[x for x in p.split('-->') if x.startswith('Met')] for p in pw['KndPad Pathway']]
kegg_cpd = pd.read_excel(XLSX, 'Compound (KndPad)', dtype=str, usecols=['Entry', 'KEGG'])
has_kegg_cpd = set(kegg_cpd.Entry[nonempty(kegg_cpd.KEGG)])
kegg_refs = np.array([all(m in has_kegg_cpd for m in r) for r in refs])      # every compound of the pathway has a KEGG id
print('pathways', len(refs), '| all compounds have a KEGG id:', int(kegg_refs.sum()), flush=True)

rows, summ = [], []
for name, rset in SETS.items():
    d = P[P.reaction.isin(rset) & P.car.notna() & (P.car > 0)]
    d = d[d.a != d.b].groupby(['a', 'b'], as_index=False).car.max()
    G = c.build_graph(d, 'car', 'default')
    emb = [all(G.has_edge(a, b) for a, b in zip(r[:-1], r[1:])) for r in refs]
    r = c.reference_ranks(G, refs, k=100, n_jobs=48)
    r['set'] = name; r['idx'] = range(len(r)); r['embeddable'] = emb; r['kegg_compounds'] = kegg_refs
    rows.append(r)
    for sub, mask in (('all pathways', np.ones(len(r), bool)), ('KEGG-mappable', kegg_refs), ('not KEGG-mappable', ~kegg_refs)):
        s = c.summarize(r[mask]); s.update(set=name, subset=sub, n=int(mask.sum()), nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                                            embeddable=round(100 * np.mean(np.array(emb)[mask]), 1))
        summ.append(s)
        print(name, sub, s, flush=True)
pd.concat(rows).to_csv(f'{c.RESULTS}/beyond_kegg_ranks.csv', index=False)
pd.DataFrame(summ).to_csv(f'{c.RESULTS}/beyond_kegg_summary.csv', index=False)
