"""Paired bootstrap (2,000 resamples of the pathways) of the top-k differences between the score variants that
17_nicepath_code_extended.py ran through NICEpath's own code. Same pathways in both arms of every pair.
Run in the `pathfinder` environment:  python experiments/17b_nicepath_paired.py
Output: results/nicepath_code_paired.csv
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
R = pd.read_csv(f'{ROOT}/results/nicepath_code_ranks.csv')
rng = np.random.default_rng(0)
perm = rng.permutation(1044); dev = set(perm[:522].tolist())          # the same dev/test halves as everywhere else
R['split'] = np.where(R['benchmark'] == 'metacyc', np.where(R['idx'].isin(dev), 'metacyc_dev', 'metacyc_test'), R['benchmark'])
pairs = [('map', 'orig'), ('hybrid', 'orig'), ('hybrid', 'map'), ('ml', 'map')]
pr = []
for t in ('dflt', 'exp'):
    for sp in ('metacyc_test', 'metacyc_dev', 'nicepath50', 'pyminer18'):
        for a, b in pairs:
            xa = R[(R['variant'] == a) & (R['transform'] == t) & (R['split'] == sp)].sort_values('idx')['rank'].values
            xb = R[(R['variant'] == b) & (R['transform'] == t) & (R['split'] == sp)].sort_values('idx')['rank'].values
            for k in (1, 10, 100):
                ia, ib = (xa <= k).astype(float), (xb <= k).astype(float)
                N = len(ia); idx = rng.integers(0, N, (2000, N))
                diff = 100 * (ia[idx].mean(1) - ib[idx].mean(1))
                pr.append(dict(split=sp, transform=t, a=a, b=b, k=k, diff=100 * (ia.mean() - ib.mean()),
                               lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5), n=N))
out = pd.DataFrame(pr)
out.to_csv(f'{ROOT}/results/nicepath_code_paired.csv', index=False)
print(out[out['transform'] == 'dflt'].round(1).to_string())
