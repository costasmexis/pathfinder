"""Phase 3: pair features for the CAR / main-pair model.

Dense, interpretable features per unordered pair (a, b):
  size           heavy-atom counts, ratio, difference
  formula        FindPrimaryPairs-style weighted Jaccard of element counts, per-side overlap, CAR proxy
  mcs            maximum common substructure (RDKit rdFMCS): size, per-side ratio, CAR proxy
  similarity     Tanimoto (RDKit and Morgan)
  flags          cofactor / generic ('R') / polymer / missing structure
  context        within each reaction: rank of the pair among the partners of a and of b (mutual best),
                 using the MCS-CAR proxy; aggregated (max) over the reactions the pair occurs in
Output: results/pair_features.pkl  (index-aligned with common.load_pair_table())
"""
import os, sys, re, time
sys.path.insert(0, os.path.dirname(__file__))
from multiprocessing import Pool
import numpy as np, pandas as pd, json
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFMCS, AllChem
RDLogger.DisableLog('rdApp.*')
import common as c

ELEMS = ['C', 'N', 'O', 'P', 'S', 'X', 'Mn', 'W', 'B', 'Mo', 'Fe', 'Co', 'Ni', 'As', 'Mg', 'Na', 'Se',
         'Br', 'Hg', 'Cl', 'I', 'F']
HEAVY = [e for e in ELEMS if e != 'H']
_cp = None


def _init():
    global _cp
    cpds = pd.read_csv(os.path.join(c.DATA, 'compounds_final.csv'), index_col=0)
    cof = set(pd.read_csv(os.path.join(c.DATA, 'original', 'cofactors_KEGG.csv')).Entry)
    d = {}
    for _, r in cpds.iterrows():
        smi = r['SMILES'] if isinstance(r['SMILES'], str) else None
        mol = Chem.MolFromSmiles(smi) if smi else None
        d[r['Entry']] = dict(mol=mol, smi=smi, el=np.array([r.get(e, 0) for e in HEAVY], dtype=float),
                             R=float(r.get('R', 0)), poly=int(re.search(r'\)n|\dn(?![a-z])|\bn\b', str(r['Formula'])) is not None),
                             cof=int(r['Entry'] in cof), generic=int(smi is None or '*' in (smi or '')))
        if mol is not None:
            d[r['Entry']]['n'] = mol.GetNumHeavyAtoms()
            d[r['Entry']]['rdk'] = Chem.RDKFingerprint(mol)
            d[r['Entry']]['morgan'] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 1024)
        else:
            d[r['Entry']]['n'] = float(d[r['Entry']]['el'].sum())
    _cp = d


def pair_features(ab):
    a, b = ab
    A, B = _cp.get(a), _cp.get(b)
    f = {}
    if A is None or B is None:
        return f
    na, nb = A['n'], B['n']
    f.update(n_a=min(na, nb), n_b=max(na, nb), n_ratio=min(na, nb) / max(na, nb, 1), n_diff=abs(na - nb))
    # formula-based overlap (carbon weight 1, hydrogens ignored)
    mn, mx = np.minimum(A['el'], B['el']), np.maximum(A['el'], B['el'])
    f['f_jaccard'] = mn.sum() / mx.sum() if mx.sum() else 0.0
    f['c_jaccard'] = mn[0] / mx[0] if mx[0] else 0.0
    sa, sb = A['el'].sum(), B['el'].sum()
    ra, rb = (mn.sum() / sa if sa else 0), (mn.sum() / sb if sb else 0)
    f['f_car'] = 0.5 * (ra + rb) * (1 - abs(ra - rb))
    f['c_car'] = 0.5 * ((mn[0] / A['el'][0] if A['el'][0] else 0) + (mn[0] / B['el'][0] if B['el'][0] else 0)) \
        * (1 - abs((mn[0] / A['el'][0] if A['el'][0] else 0) - (mn[0] / B['el'][0] if B['el'][0] else 0)))
    f['n_elem_shared'] = int(((A['el'] > 0) & (B['el'] > 0)).sum())
    f['n_elem_diff'] = int(((A['el'] > 0) != (B['el'] > 0)).sum())
    for k in ('cof', 'generic', 'poly'):
        f[k + '_any'] = max(A[k], B[k]); f[k + '_both'] = min(A[k], B[k])
    f['R_any'] = max(A['R'], B['R'])
    if A['mol'] is not None and B['mol'] is not None:
        f['tani_rdk'] = DataStructs.TanimotoSimilarity(A['rdk'], B['rdk'])
        f['tani_morgan'] = DataStructs.TanimotoSimilarity(A['morgan'], B['morgan'])
        try:
            res = rdFMCS.FindMCS([A['mol'], B['mol']], timeout=2, ringMatchesRingOnly=True,
                                 atomCompare=rdFMCS.AtomCompare.CompareElements,
                                 bondCompare=rdFMCS.BondCompare.CompareOrder)
            m = res.numAtoms
            f['mcs_atoms'] = m
            r1, r2 = m / max(A['mol'].GetNumHeavyAtoms(), 1), m / max(B['mol'].GetNumHeavyAtoms(), 1)
            f['mcs_car'] = 0.5 * (r1 + r2) * (1 - abs(r1 - r2))
            f['mcs_ratio_min'], f['mcs_ratio_max'] = min(r1, r2), max(r1, r2)
            f['mcs_timeout'] = int(res.canceled)
        except Exception:
            pass
    return f


def main():
    t = c.load_pair_table()
    t0 = time.time()
    with Pool(48, initializer=_init) as pool:
        feats = pool.map(pair_features, list(zip(t.a, t.b)), chunksize=64)
    F = pd.DataFrame(feats)
    print(f'features {F.shape} in {time.time() - t0:.0f}s; coverage mcs_car {F.mcs_car.notna().mean():.3f}')

    # reaction context: rank of the pair among the partners of each side, within each reaction
    rx = pd.read_csv(os.path.join(c.DATA, 'reactions_final.csv'), index_col=0)
    idx = {(a, b): i for i, (a, b) in enumerate(zip(t.a, t.b))}
    mcs = F['mcs_car'].fillna(F['f_car']).values
    best_r = np.zeros(len(t)); best_p = np.zeros(len(t)); n_rx = np.zeros(len(t))
    for comp in rx['Compound']:
        try:
            L, R = json.loads(comp)
        except Exception:
            continue
        sc = {}
        for x in L:
            for y in R:
                k = (x, y) if x <= y else (y, x)
                if x != y and k in idx:
                    sc[(x, y)] = (k, mcs[idx[k]])
        for (x, y), (k, v) in sc.items():
            i = idx[k]
            top_x = max(s for (xx, _), (_, s) in sc.items() if xx == x)
            top_y = max(s for (_, yy), (_, s) in sc.items() if yy == y)
            best_r[i] = max(best_r[i], float(v >= top_x - 1e-9))
            best_p[i] = max(best_p[i], float(v >= top_y - 1e-9))
            n_rx[i] += 1
    F['ctx_best_reactant'] = best_r; F['ctx_best_product'] = best_p
    F['ctx_mutual_best'] = best_r * best_p; F['ctx_n_reactions'] = n_rx
    F.to_pickle(os.path.join(c.RESULTS, 'pair_features.pkl'))
    print('saved', F.shape)


if __name__ == '__main__':
    main()
