"""Numbers quoted in the manuscript that are not in ../REPORT.md (run from paper/ with env `pathfinder`):
  - how the 20,700 pairs without a curated CAR split by what atom mapping says about them
  - the values that the learned regression gives to the pairs it fills in
  - the caffeine example (edge scores, reaction R07918)
"""
import sys
sys.path.insert(0, '../experiments')
import numpy as np, pandas as pd
import common as c

t = c.load_pair_table()
m = pd.concat([pd.read_csv(f'{c.RESULTS}/atom_mapped_pairs.csv'), pd.read_csv(f'{c.RESULTS}/atom_mapped_pairs_second_pass.csv')])
mapped_rx = set(m.reaction)
g = m.groupby(['a', 'b']).agg(mapped=('car_raw', 'max')).reset_index()
t = t.merge(g, on=['a', 'b'], how='left')
S = pd.read_csv(f'{c.RESULTS}/pair_scores_variants.csv')
t = t.merge(S[['a', 'b', 'ml']], on=['a', 'b'])
u = t[~t.known].copy()
u['any_reaction_mapped'] = u.reactions.apply(lambda s: len(set(s) & mapped_rx) > 0)
print('uncurated pairs:', len(u))
print('  nonzero mapped CAR:', int(u.mapped.notna().sum()))
fill = u[u.mapped.isna()]
a, b = fill[fill.any_reaction_mapped], fill[~fill.any_reaction_mapped]
print('  no conserved atom in any mapped reaction:', len(a), ' median learned CAR %.3f (IQR %.3f-%.3f)' % (a.ml.median(), *a.ml.quantile([.25, .75])))
print('  only in unmapped reactions:', len(b), ' median learned CAR %.3f (IQR %.3f-%.3f)' % (b.ml.median(), *b.ml.quantile([.25, .75])))

# caffeine example, edge 7-methylxanthosine -> 7-methylxanthine
ids = ['C01762', 'C16352', 'C16353', 'C07480', 'C07481']
for x, y in zip(ids[:-1], ids[1:]):
    r = t[((t.a == x) & (t.b == y)) | ((t.a == y) & (t.b == x))].iloc[0]
    print(x, y, 'curated' if r.known else 'mapped', round(r.CAR if r.known else r.mapped, 3))
print(m[(m.reaction == 'R07918')][['a', 'b', 'n_r', 'n_p', 'n_c', 'car_raw']].to_string())
