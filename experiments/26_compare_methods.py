"""One table: pathfinder against the other published pathway searchers on the same reference pathways.

Reads the per-pathway ranks written by the other experiments:
  pathfinder hybrid (1/CAR)              results/phase3_ranks.csv                (13_..., own harness)
  NICEpath (own code, S2 table)          results/nicepath_code_ranks.csv         (17_...)
  NICEpath + RXNMapper (own code)        results/nicepath_code_ranks.csv         (17_...)
  KEGG main pairs / FindPrimaryPairs / PyMiner pair sets (graph level, own harness)   results/baselines_ranks.csv (19_...)
  PyMiner (the real tool, tie-aware)     results/pyminer_runs_<benchmark>_<threshold>.jsonl   (20_...)
For the real PyMiner the rank of the reference is the expected position under random order within equal-length pathways
(n shorter + (n equal + 1) / 2); a reference that is not returned counts as a miss.
Paired bootstrap (2,000 resamples of the pathways) of the difference to pathfinder on the MetaCyc test half.
Run in the `pathfinder` environment:  python experiments/26_compare_methods.py
Output: results/method_comparison.csv, results/method_comparison_paired.csv
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
R = f'{ROOT}/results'
rng = np.random.default_rng(0)
perm = rng.permutation(1044); DEV = set(perm[:522].tolist())
BENCH = ['metacyc_test', 'nicepath50', 'pyminer18']
SIZES = {'metacyc': 1044, 'nicepath50': 50, 'pyminer18': 18}


def split(bench, idx):
    return np.where(bench == 'metacyc', np.where(np.isin(idx, list(DEV)), 'metacyc_dev', 'metacyc_test'), bench)


series = {}          # (method, split) -> rank vector ordered by idx (NaN = miss)


def add(method, ranks, bench, idx):
    sp = split(np.asarray(bench), np.asarray(idx))
    for s in set(sp):
        m = sp == s
        order = np.argsort(np.asarray(idx)[m])
        series[(method, s)] = np.asarray(ranks, float)[m][order]


p3 = pd.read_csv(f'{R}/phase3_ranks.csv')
x = p3[(p3['variant'] == 'hybrid') & (p3['transform'] == 'default')]
add('pathfinder (hybrid score, 1/CAR)', x['rank'], x['benchmark'], x['idx'])

n = pd.read_csv(f'{R}/nicepath_code_ranks.csv')
for v, name in (('orig', 'NICEpath (published code and table)'), ('map', 'NICEpath + RXNMapper CAR (published code)')):
    x = n[(n['variant'] == v) & (n['transform'] == 'dflt')]
    add(name, x['rank'], x['benchmark'], x['idx'])

b = pd.read_csv(f'{R}/baselines_ranks.csv')
b = b[b['cof'] == 'cofactors_in']
for m, name in (('kegg_main', 'KEGG main pairs, hop count'), ('fpp_hop', 'FindPrimaryPairs pairs, hop count'),
                ('fpp_car_default', 'FindPrimaryPairs pairs, 1/CAR'), ('pyminer_t1.0', 'PyMiner pair set (t = 1.0), hop count (graph emulation)'),
                ('pyminer_t0.1', 'PyMiner pair set (t = 0.1), hop count (graph emulation)')):
    x = b[b['method'] == m]
    add(name, x['rank'], x['benchmark'], x['idx'])

for thr in ('1.0', '0.1'):
    for bn in ('metacyc', 'nicepath50', 'pyminer18'):
        f = f'{R}/pyminer_runs_{bn}_{thr}.jsonl'
        if not os.path.exists(f):
            continue
        x = pd.read_json(f, lines=True)
        add(f'PyMiner, real tool (t = {thr})', np.where(x['found'], x['exp_rank'], np.nan), [bn] * len(x), x['idx'])

rows = []
for (m, s), r in series.items():
    if s == 'metacyc_dev':
        continue
    ok = lambda k: 100 * np.mean(np.nan_to_num(r, nan=1e9) <= k)
    N = len(r); bs = rng.integers(0, N, (2000, N))
    d = dict(method=m, benchmark=s, n=N, top1=ok(1), top3=ok(3), top10=ok(10), top100=ok(100), found_any=100 * np.mean(~np.isnan(r)))
    for k in (1, 10, 100):
        hit = (np.nan_to_num(r, nan=1e9) <= k).astype(float)
        lo, hi = np.percentile(100 * hit[bs].mean(1), [2.5, 97.5]); d[f'top{k}_lo'], d[f'top{k}_hi'] = lo, hi
    rows.append(d)
out = pd.DataFrame(rows).sort_values(['benchmark', 'top100'], ascending=[True, False])
out.to_csv(f'{R}/method_comparison.csv', index=False)

ref = 'pathfinder (hybrid score, 1/CAR)'
pr = []
for (m, s), r in series.items():
    if m == ref or s == 'metacyc_dev' or (ref, s) not in series:
        continue
    q = series[(ref, s)]
    N = len(q); bs = rng.integers(0, N, (2000, N))
    for k in (1, 10, 100):
        a = (np.nan_to_num(q, nan=1e9) <= k).astype(float); c = (np.nan_to_num(r, nan=1e9) <= k).astype(float)
        diff = 100 * (a[bs].mean(1) - c[bs].mean(1))
        pr.append(dict(benchmark=s, other=m, k=k, pathfinder_minus_other=100 * (a.mean() - c.mean()),
                       lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5), n=N))
pd.DataFrame(pr).to_csv(f'{R}/method_comparison_paired.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print(out[out.benchmark == 'metacyc_test'].round(1).to_string(index=False))
print(out[out.benchmark != 'metacyc_test'].round(1)[['method', 'benchmark', 'n', 'top1', 'top10', 'top100', 'found_any']].to_string(index=False))
