"""Score the RetroPath2.0 runs of 24_run_retropath2.py against the reference pathways.

For every query the scope file lists the retro-synthetic reactions the tool found (substrate -> product rows, each product
flagged "In Sink" if it is one of the sink compounds). A compound is identified by the connectivity block of its InChIKey
(first 14 characters: formula, skeleton, hydrogens; no stereo or charge), so differences in protonation or stereo do not
count as misses. For each query:
  solved        the pathway's first compound (S) is in the scope as a sink compound reached from the target
  reference     the scope contains a chain target -> ... -> S whose intermediates are exactly the reference intermediates
  n_chains      number of distinct simple chains target -> S in the scope (its "list size")
  n_compounds   number of distinct compounds in the scope that are neither the target, a sink compound nor S
Run in the `pathfinder` environment:  python experiments/27_analyze_retropath2.py
Output: results/rp2_summary.csv (one row per query), printed totals
"""
import os, json
import numpy as np, pandas as pd
import networkx as nx
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
RDLogger.DisableLog('rdApp.*')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
cp = pd.read_csv(f'{ROOT}/data/compounds_final.csv', index_col=0).set_index('Entry')


def key(inchi_str):
    try:
        return inchi.InchiToInchiKey(inchi_str)[:14]
    except Exception:
        return None


def kegg_key(k):
    m = Chem.MolFromSmiles(cp.loc[k, 'SMILES']) if k in cp.index and isinstance(cp.loc[k, 'SMILES'], str) else None
    return key(inchi.MolToInchi(m)) if m is not None else None


rows = []
for line in open(f'{ROOT}/results/rp2_runs.jsonl'):
    r = json.loads(line)
    if r['status'] == 'no_inchi':          # a compound without a parsable structure: not run
        continue
    path = r['path']; S, T = path[0], path[-1]
    kS, kT = kegg_key(S), kegg_key(T)
    inter = [kegg_key(x) for x in path[1:-1]]
    d = dict(idx=r['idx'], entry=r['entry'], steps=len(path) - 1, status=r['status'], secs=r['secs'], solved=False, reference=False,
             n_chains=0, n_compounds=0, n_scope_rows=r['scope_rows'])
    sc = os.path.join(ROOT, 'third_party', 'rp2_runs', f"q{r['idx']}", 'scope.csv')
    if r['scope_rows'] > 0 and os.path.exists(sc):
        s = pd.read_csv(sc)
        G = nx.DiGraph(); sink_keys = set()
        for sub, prod, ins in zip(s['Substrate InChI'], s['Product InChI'], s['In Sink']):
            a, b = key(sub), key(prod)
            if a and b:
                G.add_edge(a, b)
                if int(ins) == 1:
                    sink_keys.add(b)
        d['solved'] = bool(kS in sink_keys and kT in G and kS in G and nx.has_path(G, kT, kS))
        if d['solved']:
            chains = list(nx.all_simple_paths(G, kT, kS, cutoff=len(path) - 1))
            d['n_chains'] = len(chains)
            d['reference'] = any(c == [kT] + inter[::-1] + [kS] for c in chains)
            d['n_compounds'] = len({n for c in chains for n in c[1:-1]})
    rows.append(d)
out = pd.DataFrame(rows).sort_values('idx')
out.to_csv(f'{ROOT}/results/rp2_summary.csv', index=False)
print(out.to_string(index=False))
print(f"\nqueries {len(out)} | finished {int((out.status == 'ok').sum())} | solved (S reached) {int(out.solved.sum())} | "
      f"reference chain in scope {int(out.reference.sum())} | median seconds {out.secs.median():.0f}")
sv = out[out.solved]
if len(sv):
    print(f"among solved: chains per query median {sv.n_chains.median():.0f} (max {sv.n_chains.max()}), compounds median {sv.n_compounds.median():.0f}")

# the same pathways, ranked by the other methods (3-step MetaCyc-KEGG pathways are easier than the benchmark average)
p3 = pd.read_csv(f'{ROOT}/results/phase3_ranks.csv')
sel = lambda v: p3[(p3['variant'] == v) & (p3['transform'] == 'default') & (p3['benchmark'] == 'metacyc')].set_index('idx')['rank']
pm = pd.read_json(f'{ROOT}/results/pyminer_runs_metacyc_1.0.jsonl', lines=True).set_index('idx')
i = out.idx.values
cmp_rows = []
for name, r in (('pathfinder hybrid score', sel('hybrid').loc[i]), ('NICEpath curated pairs (own harness)', sel('known_only').loc[i]),
                ('PyMiner, real tool (t = 1.0)', pd.Series(np.where(pm.loc[i, 'found'], pm.loc[i, 'exp_rank'], np.nan), index=i))):
    cmp_rows.append(dict(method=name, n=len(i), **{f'top{k}': round(100 * np.mean(r.values <= k), 1) for k in (1, 10, 100)}))
cmp_rows.append(dict(method='RetroPath2.0: reference chain in scope', n=len(i), top100=round(100 * out.reference.mean(), 1)))
cmp_rows.append(dict(method='RetroPath2.0: first compound reached by any chain', n=len(i), top100=round(100 * out.solved.mean(), 1)))
cmp = pd.DataFrame(cmp_rows); cmp.to_csv(f'{ROOT}/results/rp2_comparison.csv', index=False)
print(cmp.to_string(index=False))
