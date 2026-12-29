"""Phase 2: atom-map every KEGG reaction with RXNMapper and compute the Conserved Atom Ratio
(CAR, Hafner & Hatzimanikatis 2021, Eqs. 1-3) for every reactant-product pair.

Run in the `pf-map` environment (needs rxnmapper):
    ~/miniconda3/envs/pf-map/bin/python experiments/05_atom_map_car.py [max_reactions] [--second-pass] [--kndpad]
Output: results/atom_mapped_pairs.csv  (one row per reaction x reactant x product)
"""
import os, sys, json, time
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
KNDPAD = '--kndpad' in sys.argv       # map the KndPad reactions of PyMiner's S1 table (KEGG + Rhea + MetaCyc) instead of KEGG's
OUT = os.path.join(ROOT, 'results', ('kndpad_' if KNDPAD else '') + ('atom_mapped_pairs_second_pass.csv' if '--second-pass' in sys.argv else 'atom_mapped_pairs.csv'))
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
MAX_RX = int(ARGS[0]) if ARGS else None
SECOND_PASS = '--second-pass' in sys.argv      # reactions skipped by the strict filter: allow '*' and up to 8 copies
MAX_COPIES = 8 if SECOND_PASS else 4

# CoA is treated as ONE atom when present on both sides (NICEpath, Sec. 2.2).
COA = Chem.MolFromSmarts('SCCNC(=O)CCNC(=O)C(O)C(C)(C)COP(=O)(O)OP(=O)(O)OCC1OC(n2cnc3c(N)ncnc23)C(O)C1O*')


def reaction_smiles(row):
    """-> (reaction smiles, [reactant ids with copies], [product ids with copies]) or None"""
    try:
        comps, coefs, smis = (json.loads(row[k]) for k in ('Compound', 'Coefficient', 'SMILES'))
    except Exception:
        return None
    sides, ids = [], []
    for side in range(2):
        parts, idl = [], []
        for cid, co, smi in zip(comps[side], coefs[side], smis[side]):
            if not isinstance(smi, str) or not smi or ('*' in smi and not SECOND_PASS) or '.' in smi:
                return None
            if Chem.MolFromSmiles(smi) is None:
                return None
            n = int(co) if isinstance(co, (int, float)) and float(co).is_integer() and 0 < co <= MAX_COPIES else None
            if n is None:
                return None
            parts += [smi] * n; idl += [cid] * n
        sides.append('.'.join(parts)); ids.append(idl)
    return f'{sides[0]}>>{sides[1]}', ids[0], ids[1]


def car_values(n_c, n_r, n_p):
    car_r, car_p = n_c / n_r, n_c / n_p
    return car_r, car_p, 0.5 * (car_r + car_p) * (1 - abs(car_r - car_p))      # Eq. 3


def coa_atoms(mol):
    m = mol.GetSubstructMatch(COA)
    return set(m[1:-1]) if m else set()      # drop the S and the wildcard


def pairs_from_mapped(mapped, rid, rids, pids):
    left, right = mapped.split('>>')
    rm = [Chem.MolFromSmiles(s) for s in left.split('.')]
    pm = [Chem.MolFromSmiles(s) for s in right.split('.')]
    if len(rm) != len(rids) or len(pm) != len(pids) or any(m is None for m in rm + pm):
        return []
    out = []
    pmaps = [{a.GetAtomMapNum() for a in m.GetAtoms() if a.GetAtomMapNum()} for m in pm]
    for i, (rmol, rid_) in enumerate(zip(rm, rids)):
        for j, (pmol, pid_) in enumerate(zip(pm, pids)):
            if rid_ == pid_:
                continue
            r_atoms = {a.GetIdx(): a.GetAtomMapNum() for a in rmol.GetAtoms()}
            n_r, n_p = rmol.GetNumAtoms(), pmol.GetNumAtoms()
            cons = {k for k, v in r_atoms.items() if v and v in pmaps[j]}
            n_c = len(cons)
            if n_c == 0:
                continue
            car_raw = car_values(n_c, n_r, n_p)[2]
            # CoA collapsed to one atom if the same CoA moiety is on both sides
            f_r, f_p = coa_atoms(rmol), coa_atoms(pmol)
            car = car_raw
            if f_r and f_p:
                p_idx_of = {a.GetAtomMapNum(): a.GetIdx() for a in pmol.GetAtoms() if a.GetAtomMapNum()}
                cons_coa = {k for k in cons if k in f_r and p_idx_of.get(r_atoms[k]) in f_p}
                if cons_coa:
                    n_r2, n_p2 = n_r - len(f_r) + 1, n_p - len(f_p) + 1
                    n_c2 = n_c - len(cons_coa) + 1
                    car = car_values(n_c2, n_r2, n_p2)[2]
            out.append((rid, *sorted([rid_, pid_]), rid_, pid_, n_r, n_p, n_c, car_raw, car))
    return out


def main():
    from rxnmapper import RXNMapper
    if KNDPAD:
        rx = pd.read_excel(os.path.join(ROOT, 'data', 'external', 'pyminer_S1_table.xlsx'), 'Reaction (KndPad)', dtype=str)
        first_pass = os.path.join(ROOT, 'results', 'kndpad_atom_mapped_pairs.csv')
    else:
        rx = pd.read_csv(os.path.join(ROOT, 'data', 'reactions_final.csv'), index_col=0)
        first_pass = os.path.join(ROOT, 'results', 'atom_mapped_pairs.csv')
    done = set(pd.read_csv(first_pass, usecols=['reaction']).reaction) if SECOND_PASS else set()
    jobs = []
    for _, row in rx.iterrows():
        if row['Entry'] in done:
            continue
        r = reaction_smiles(row)
        if r:
            jobs.append((row['Entry'], *r))
    print(f'{len(jobs)} of {len(rx)} reactions are mappable (no generic/polymer/odd stoichiometry)', flush=True)
    if MAX_RX:
        jobs = jobs[:MAX_RX]

    mapper = RXNMapper()
    rows, failed, t0 = [], 0, time.time()
    B = 32
    for b in range(0, len(jobs), B):
        batch = jobs[b:b + B]
        try:
            res = mapper.get_attention_guided_atom_maps([j[1] for j in batch], canonicalize_rxns=False)
        except Exception:
            res = []
            for j in batch:        # fall back to one-by-one so a single bad reaction does not kill the batch
                try:
                    res.append(mapper.get_attention_guided_atom_maps([j[1]], canonicalize_rxns=False)[0])
                except Exception:
                    res.append(None)
        for (rid, _, rids, pids), r in zip(batch, res):
            if not r or not r.get('mapped_rxn'):
                failed += 1; continue
            for rec in pairs_from_mapped(r['mapped_rxn'], rid, rids, pids):
                rows.append((*rec, r['confidence']))
        if (b // B) % 20 == 0:
            print(f'{b + len(batch)}/{len(jobs)}  {time.time() - t0:.0f}s  pairs {len(rows)}  failed {failed}', flush=True)
    cols = ['reaction', 'a', 'b', 'reactant', 'product', 'n_r', 'n_p', 'n_c', 'car_raw', 'car', 'confidence']
    pd.DataFrame(rows, columns=cols).to_csv(OUT, index=False)
    print('done', len(rows), 'pair rows ->', OUT)


if __name__ == '__main__':
    main()
