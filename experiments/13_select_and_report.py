"""Phase 3/5: choose the score variant on a DEV half of the MetaCyc benchmark, report on the held-out TEST
half (plus NICEpath-50 and PyMiner-18, never used for selection), with bootstrap 95% CIs.
Writes results/phase3_summary.csv and results/pair_scores_final.csv (a, b, score) for the chosen variant."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import common as c

R = pd.read_csv(f'{c.RESULTS}/phase3_ranks.csv')
rng = np.random.default_rng(0)
n_mc = int(((R.benchmark == 'metacyc') & (R.variant == 'known_only') & (R['transform'] == 'exp')).sum())
perm = rng.permutation(n_mc); dev = set(perm[: n_mc // 2].tolist())
R['split'] = np.where(R.benchmark == 'metacyc', np.where(R.idx.isin(dev), 'metacyc_dev', 'metacyc_test'), R.benchmark)
KS = (1, 3, 10, 100)


def stats(x):
    r = x['rank'].values
    d = {f'top{k}': 100 * np.mean(r <= k) for k in KS}
    d['mrr'] = 100 * np.mean(np.where(np.isnan(r) | (r > 100), 0, 1 / np.where(np.isnan(r), 1, r)))
    return d


def boot(x, key, n=1000):
    r = x['rank'].values; N = len(r); v = []
    for _ in range(n):
        s = r[rng.integers(0, N, N)]
        v.append(100 * np.mean(s <= key))
    return np.percentile(v, [2.5, 97.5])


rows = []
for (var, tr, sp), x in R.groupby(['variant', 'transform', 'split']):
    d = stats(x); d.update(variant=var, transform=tr, split=sp, n=len(x))
    for k in (1, 10, 100):
        lo, hi = boot(x, k); d[f'top{k}_lo'], d[f'top{k}_hi'] = lo, hi
    rows.append(d)
S = pd.DataFrame(rows)
S.to_csv(f'{c.RESULTS}/phase3_summary.csv', index=False)

pd.set_option('display.width', 220)
dv = S[S.split == 'metacyc_dev'].set_index(['variant', 'transform'])
print('=== DEV half of MetaCyc (selection) ===')
print(dv[['n', 'top1', 'top3', 'top10', 'top100', 'mrr']].round(1).sort_values('mrr', ascending=False).to_string())
best = dv['mrr'].idxmax()
print('\nselected on dev (MRR):', best)

for sp in ['metacyc_test', 'nicepath50', 'pyminer18']:
    print(f'\n=== {sp} ===')
    x = S[S.split == sp].set_index(['variant', 'transform'])
    cols = ['n', 'top1', 'top1_lo', 'top1_hi', 'top10', 'top10_lo', 'top10_hi', 'top100', 'top100_lo', 'top100_hi', 'mrr']
    print(x[cols].round(1).sort_values('mrr', ascending=False).to_string())

# final scores for the selected variant
sc = pd.read_csv(f'{c.RESULTS}/pair_scores_variants.csv')
out = sc[['a', 'b']].copy(); out['score'] = sc[best[0]]
out['known'] = sc['known']; out['transform'] = best[1]
out.to_csv(f'{c.RESULTS}/pair_scores_final.csv', index=False)
print('\nwrote pair_scores_final.csv with variant', best)
