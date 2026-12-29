"""NICEpath's OWN code on extended pair tables (direct competitor).

NICEpath (Hafner & Hatzimanikatis 2021, github.com/EPFL-LCSB/NICEpath, commit 5913bae) builds its search graph from a
table of reactant pairs with CAR (Main_RPAIRS_KEGG.tsv = Suppl. Table S2) in `compare_algorithms.load_Graphs`,
turns CAR into a distance with `util.calculateDistance` and ranks reference pathways with Yen's K shortest paths
(`util.k_shortest_paths`). This script imports those functions UNCHANGED and only changes the input table:

  orig     S2 as published (NICEpath as published)
  map      S2 + RXNMapper CAR for pairs S2 does not contain            (NICEpath + atom mapping)
  hybrid   S2 + RXNMapper CAR, else the learned CAR                    (NICEpath + atom mapping + ML)
  ml       S2 + learned CAR for every pair S2 does not contain         (NICEpath + ML only)

Requires third_party/NICEpath (git clone https://github.com/EPFL-LCSB/NICEpath; its data files are git-lfs pointers,
so the S2 table is taken from data/original/Main_RPAIRS_KEGG.tsv).
Output: results/nicepath_code_ranks.csv, results/nicepath_code_summary.csv (paired bootstrap: 17b_nicepath_paired.py)
"""
import os, sys, types
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
NP = os.path.join(ROOT, 'third_party', 'NICEpath', 'nicepath')
sys.path.insert(0, NP)
for m in ('seaborn',):                                  # only used by NICEpath's plotting functions
    sys.modules[m] = types.ModuleType(m)
import numpy as np, pandas as pd
from multiprocessing import Pool
import common as c
from util import k_shortest_paths


def _load_nicepath_module():
    """Execute NICEpath's compare_algorithms.py unchanged, except for its unconditional trailing `__main__()` call."""
    src = open(os.path.join(NP, 'compare_algorithms.py')).read().rstrip()
    assert src.endswith('__main__()')
    mod = types.ModuleType('nicepath_compare'); mod.__file__ = os.path.join(NP, 'compare_algorithms.py')
    exec(compile(src[:-len('__main__()')], mod.__file__, 'exec'), mod.__dict__)
    return mod


nice = _load_nicepath_module()

TAB = os.path.join(c.RESULTS, 'nicepath_tables'); os.makedirs(TAB, exist_ok=True)
S2 = os.path.join(ROOT, 'data', 'original', 'Main_RPAIRS_KEGG.tsv')
V = pd.read_csv(f'{c.RESULTS}/pair_scores_variants.csv')
s2 = pd.read_csv(S2, sep='\t')
have = {tuple(sorted(r.split('_'))) for r in s2.Reactant_pair}

def write_table(name, col):
    path = f'{TAB}/{name}.tsv'
    if name == 'orig':
        s2.to_csv(path, sep='\t', index=False); return path
    x = V[~V.known & V[col].notna() & (V[col] > 0)]
    x = x[[(a, b) not in have for a, b in zip(x.a, x.b)]]
    add = pd.DataFrame({'Reactant_pair': x.a + '_' + x.b, 'CAR': x[col].round(5), 'KEGG_reactions': 'NA', 'RPAIR_main': 'FALSE'})
    pd.concat([s2, add]).to_csv(path, sep='\t', index=False)
    return path

TABLES = {'orig': None, 'map': 'map', 'hybrid': 'hybrid', 'ml': 'ml'}
BENCH = c.load_benchmarks()
BENCH = {k: BENCH[k] for k in ('nicepath50', 'pyminer18', 'metacyc')}
_G = {}

def rank_one(args):
    p, case = args
    G = _G['G']
    try:
        paths = k_shortest_paths(G, p[0], p[-1], 100, case)
    except Exception:
        return np.nan, 'not_possible'
    if p in paths:
        return paths.index(p) + 1, 'ok'
    return np.nan, ('not_found' if paths else 'not_possible')

rows = []
for name, col in TABLES.items():
    path = write_table(name, col)
    G_CAR, G_RPAIR, G_NOCOFAC = nice.load_Graphs(path)            # NICEpath's own graph construction
    print(name, 'graph', G_CAR.number_of_nodes(), G_CAR.number_of_edges(), flush=True)
    _G['G'] = G_CAR
    for case in ('dflt', 'exp', 'sqrt'):
        for bn, paths in BENCH.items():
            with Pool(min(60, len(paths))) as pool:
                res = pool.map(rank_one, [(p, case) for p in paths], chunksize=1)
            r = pd.DataFrame(res, columns=['rank', 'status'])
            r['variant'], r['transform'], r['benchmark'], r['idx'] = name, case, bn, range(len(r))
            rows.append(r)
            ok = r['rank'].values
            print(f"{name:7s} {case:5s} {bn:11s} " + ' '.join(f"top{k} {100*np.mean(ok<=k):5.1f}" for k in (1, 3, 10, 100)), flush=True)
    pd.concat(rows).to_csv(f'{c.RESULTS}/nicepath_code_ranks.csv', index=False)

R = pd.concat(rows)
rng = np.random.default_rng(0)
n = int((R.benchmark == 'metacyc').sum() // R.groupby(['variant', 'transform']).ngroups)
perm = rng.permutation(1044); dev = set(perm[:522].tolist())
R['split'] = np.where(R.benchmark == 'metacyc', np.where(R.idx.isin(dev), 'metacyc_dev', 'metacyc_test'), R.benchmark)
def stats(r):
    d = {f'top{k}': 100 * np.nanmean(r <= k) if len(r) else np.nan for k in (1, 3, 5, 10, 100)}
    d['mrr'] = 100 * np.mean(np.where(np.isnan(r), 0, 1 / np.where(np.isnan(r), 1, r)))
    return d
out = []
for (v, t, sp), x in R.groupby(['variant', 'transform', 'split']):
    d = stats(x['rank'].values); d.update(variant=v, transform=t, split=sp, n=len(x)); out.append(d)
pd.DataFrame(out).to_csv(f'{c.RESULTS}/nicepath_code_summary.csv', index=False)

# paired bootstrap between variants: 17b_nicepath_paired.py
print('done')
