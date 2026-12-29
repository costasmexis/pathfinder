"""Phase 3: compare main-pair / CAR models under compound-disjoint grouped CV.

A pair is a TEST pair of fold k only if BOTH compounds belong to fold k, and a TRAIN pair only if
NEITHER does, so no compound of a test pair is ever seen in training (the leakage that inflated the
legacy 96.9%).  5 folds x 3 seeds.  Targets: NICEpath CAR (regression) and KEGG "main" (binary).
Output: results/ml_cv.csv
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, matthews_corrcoef
import lightgbm as lgb
import common as c

t = c.load_pair_table()
F = pd.read_pickle(f'{c.RESULTS}/pair_features.pkl')
known = t.known.values
tk = t[known].reset_index(drop=True); Fk = F[known].reset_index(drop=True)
y_car = tk.CAR.values; y_main = tk.main.astype(int).values
print(f'{len(tk)} known pairs; main {y_main.mean():.3f}')

fps = c.compound_fps()
Xfp, valid = c.pair_matrix(tk, fps)
n = len(next(iter(fps.values())))
X_sum = Xfp[:, :n]

DENSE = [x for x in Fk.columns if not x.startswith('ctx_')]
CTX = [x for x in Fk.columns if x.startswith('ctx_')]
LGB = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=12, verbose=-1)


def folds(seed, k=5):
    rng = np.random.default_rng(seed)
    comp = np.unique(np.concatenate([tk.a, tk.b])); fold_of = dict(zip(comp, rng.integers(0, k, len(comp))))
    fa = tk.a.map(fold_of).values; fb = tk.b.map(fold_of).values
    for i in range(k):
        yield np.where((fa == i) & (fb == i))[0], np.where((fa != i) & (fb != i))[0]


def metrics(te, score, name, seed, fold, rows):
    ok = ~np.isnan(score)
    ym, yc = y_main[te][ok], y_car[te][ok]
    if len(np.unique(ym)) < 2 or ok.sum() < 20:
        return
    rows.append(dict(model=name, seed=seed, fold=fold, n=int(ok.sum()), coverage=ok.mean(),
                     auc_main=roc_auc_score(ym, score[ok]), spearman_car=spearmanr(score[ok], yc)[0],
                     mae_car=float(np.mean(np.abs(np.clip(score[ok], 0, 1) - yc))),
                     mcc_thr034=matthews_corrcoef(ym, (score[ok] >= 0.34).astype(int))))


rows = []
for seed in (0, 1, 2):
    for f, (te, tr) in enumerate(folds(seed)):
        # ---- training-free baselines ----
        for name, col in [('baseline: formula CAR proxy', 'f_car'), ('baseline: carbon CAR proxy', 'c_car'),
                          ('baseline: MCS CAR proxy', 'mcs_car'), ('baseline: Tanimoto', 'tani_rdk'),
                          ('baseline: formula Jaccard (FindPrimaryPairs-like)', 'f_jaccard')]:
            metrics(te, Fk[col].values[te], name, seed, f, rows)
        # ---- legacy model: RF classifier on averaged fingerprints ----
        rf = RandomForestClassifier(n_estimators=300, n_jobs=12, random_state=seed).fit(X_sum[tr], y_main[tr])
        metrics(te, rf.predict_proba(X_sum[te])[:, 1], 'legacy RF (fp-sum, binary main)', seed, f, rows)
        # ---- gradient boosting on dense features ----
        sets = {'LGBM dense (CAR regression)': (DENSE, None),
                'LGBM dense + reaction context': (DENSE + CTX, None),
                'LGBM dense + ctx + fp-sum': (DENSE + CTX, X_sum)}
        for name, (cols, extra) in sets.items():
            X = Fk[cols].values.astype(np.float32)
            if extra is not None:
                X = np.hstack([X, extra])
            m = lgb.LGBMRegressor(objective='regression', **LGB).fit(X[tr], y_car[tr])
            metrics(te, m.predict(X[te]), name, seed, f, rows)
        # ---- classifier variant (binary main) ----
        X = Fk[DENSE + CTX].values.astype(np.float32)
        m = lgb.LGBMClassifier(**LGB).fit(X[tr], y_main[tr])
        metrics(te, m.predict_proba(X[te])[:, 1], 'LGBM dense + ctx (binary main)', seed, f, rows)
    print('seed', seed, 'done', flush=True)

R = pd.DataFrame(rows); R.to_csv(f'{c.RESULTS}/ml_cv.csv', index=False)
S = R.groupby('model').agg(n=('n', 'sum'), auc=('auc_main', 'mean'), auc_sd=('auc_main', 'std'),
                           rho=('spearman_car', 'mean'), mae=('mae_car', 'mean'),
                           mcc=('mcc_thr034', 'mean'), cov=('coverage', 'mean')).sort_values('auc', ascending=False)
pd.set_option('display.width', 200)
print(S.round(3).to_string())
