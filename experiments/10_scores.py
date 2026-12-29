"""Phase 3: pair-score variants for the search graph + domain-shift check.

For every unordered pair:
  known pairs   -> NICEpath CAR (Suppl. Table S2)
  unknown pairs -> one of:
      ml        CAR regressor (dense + reaction-context features) trained on known pairs
      clf       P(main) from the binary LightGBM classifier
      map       RXNMapper-derived CAR where the mapper conserves >=1 atom, else the pair is dropped
      hybrid    mapped CAR where available, otherwise the ML prediction
      hybrid_a  hybrid with unknown-pair scores multiplied by a (< 1 lowers confidence in them)
Also reports how well the known-pair model agrees with the mapper on the unknown domain
(pseudo ground truth), i.e. a direct domain-shift check.
Output: results/pair_scores_variants.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import common as c

t = c.load_pair_table().drop(columns=['reactions'])
F = pd.read_pickle(f'{c.RESULTS}/pair_features.pkl')
m = pd.concat([pd.read_csv(f'{c.RESULTS}/atom_mapped_pairs.csv'),
               pd.read_csv(f'{c.RESULTS}/atom_mapped_pairs_second_pass.csv')])
g = m.groupby(['a', 'b']).agg(mapped=('car_raw', 'max'), conf=('confidence', 'max')).reset_index()
t = t.merge(g, on=['a', 'b'], how='left')
known = t.known.values
cols = list(F.columns)
X = F[cols].values.astype(np.float32)
P = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=12, verbose=-1)

reg = lgb.LGBMRegressor(**P).fit(X[known], t.CAR.values[known])
clf = lgb.LGBMClassifier(**P).fit(X[known], t.main.values[known].astype(int))
t['ml_car'] = np.clip(reg.predict(X), c.CAR_FLOOR, 1.0)
t['ml_pmain'] = clf.predict_proba(X)[:, 1]

# ---- domain-shift check: known-pair model vs mapper on unknown pairs the mapper could map ----
u = t[~t.known & t.mapped.notna()]
print(f'unknown pairs with mapped CAR: {len(u)}')
print('  ML regressor vs mapped CAR:  Spearman %.3f  MAE %.3f' %
      (spearmanr(u.ml_car, u.mapped)[0], np.abs(u.ml_car - u.mapped).mean()))
lab = (u.mapped >= 0.34).astype(int)
print('  AUC(mapped CAR>=0.34) ML regressor %.3f | ML P(main) %.3f | MCS proxy %.3f' %
      (roc_auc_score(lab, u.ml_car), roc_auc_score(lab, u.ml_pmain),
       roc_auc_score(lab, F.loc[u.index, 'mcs_car'].fillna(0))))
kn = t[t.known & t.mapped.notna()]
print(f'  (same model on KNOWN pairs vs mapper: Spearman {spearmanr(kn.ml_car, kn.mapped)[0]:.3f})')
seen = set(t[t.known].a) | set(t[t.known].b)
nov = u[~u.a.isin(seen) & ~u.b.isin(seen)]
if len(nov) > 30:
    print(f'  compound-disjoint subset (neither compound in any known pair): n={len(nov)}  Spearman '
          f'{spearmanr(nov.ml_car, nov.mapped)[0]:.3f}  MAE {np.abs(nov.ml_car - nov.mapped).mean():.3f}')

# ---- variants ----
S = pd.DataFrame({'a': t.a, 'b': t.b, 'known': t.known})
k = t.CAR.values
S['known_only'] = k
S['ml'] = np.where(known, k, t.ml_car)
S['clf'] = np.where(known, k, np.clip(t.ml_pmain, c.CAR_FLOOR, 1.0))
S['map'] = np.where(known, k, t.mapped)                                  # NaN -> edge dropped
S['hybrid'] = np.where(known, k, np.where(t.mapped.notna(), t.mapped, t.ml_car))
for a in (0.5, 0.75):
    S[f'hybrid_a{a}'] = np.where(known, k, a * np.where(t.mapped.notna(), t.mapped, t.ml_car))
    S[f'ml_a{a}'] = np.where(known, k, a * t.ml_car)
S.to_csv(f'{c.RESULTS}/pair_scores_variants.csv', index=False)
print(S.drop(columns=['a', 'b']).describe().loc[['count', 'mean']].round(3).to_string())
