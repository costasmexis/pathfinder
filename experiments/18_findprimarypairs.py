"""FindPrimaryPairs (Steffensen et al. 2018) on every KEGG reaction, using PSAMM's reference implementation.

Run in the `pf-psamm` environment (pip install psamm pandas numpy "setuptools<81"):
    ~/miniconda3/envs/pf-psamm/bin/python experiments/18_findprimarypairs.py
FindPrimaryPairs predicts, from the compound formulas alone, which substrate transfers which atoms to which product
(greedy generalised-Jaccard matching, iterated with MAP inference; PSAMM defaults: prior (1, 43), H weight 0,
C weight 1, other elements 0.82). Reactions with an unparseable compound formula (polymers, unspecified groups)
are skipped. For each predicted (substrate, product) pair the script also computes a formula-based CAR:
CAR_r = transferred heavy atoms / substrate heavy atoms, CAR_p likewise for the product, and
CAR = [(CAR_r + CAR_p)/2] * (1 - |CAR_r - CAR_p|)  (NICEpath's definition).
Output: results/fpp_pairs.csv (reaction, a, b, transferred, n_transfer, n_a, n_b, car_r, car_p, car)
"""
import os, sys, re, time
import pandas as pd
from psamm.formula import Formula, Atom
from psamm.reaction import Reaction, Compound, Direction
from psamm.findprimarypairs import predict_compound_pairs_iterated

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
rx = pd.read_csv(f'{ROOT}/data/reactions_final.csv', index_col=0)
cp = pd.read_csv(f'{ROOT}/data/compounds_final.csv', index_col=0)

formulas = {}
for k, v in zip(cp.Entry, cp.Formula):
    try:
        f = Formula.parse(str(v))
        if f.is_variable():
            continue
        formulas[k] = f
    except Exception:
        pass
print('compounds with usable formula:', len(formulas), 'of', len(cp), flush=True)

def parse_side(s):
    out = []
    for t in s.split(' + '):
        t = t.strip().split(' ')
        coef, cid = (int(t[0]), t[1]) if len(t) == 2 else (1, t[0])
        out.append((Compound(cid), coef))
    return out

reactions, skipped = {}, 0
for rid, eq in zip(rx.Entry, rx.Equation):
    try:
        l, r = eq.split(' <=> ')
        L, R = parse_side(l), parse_side(r)
        if any(c.name not in formulas for c, _ in L + R):
            skipped += 1; continue
        reactions[rid] = Reaction(Direction.Both, L, R)
    except Exception:
        skipped += 1
print('reactions predicted:', len(reactions), 'skipped:', skipped, flush=True)

t0 = time.time()
preds, iters = predict_compound_pairs_iterated(reactions, formulas)
print('iterations', iters, 'time', round(time.time() - t0), 's', flush=True)

def heavy(f):
    return sum(n for el, n in f.items() if el != Atom.H)

rows = []
for rid, (transfer, unbalanced) in preds.items():
    for (c1, c2), form in transfer.items():
        a, b = c1.name, c2.name
        forms = form if isinstance(form, (list, tuple)) else [form]       # one entry per matched instance
        nt = sum(heavy(f) for f in forms)
        na, nb = heavy(formulas[a]), heavy(formulas[b])
        if nt <= 0 or na <= 0 or nb <= 0:
            continue
        cr, cpr = min(1.0, nt / na), min(1.0, nt / nb)
        rows.append(dict(reaction=rid, a=a, b=b, transferred=' + '.join(str(f) for f in forms), n_transfer=nt, n_a=na, n_b=nb,
                         car_r=cr, car_p=cpr, car=((cr + cpr) / 2) * (1 - abs(cr - cpr)),
                         balanced=len(unbalanced) == 0))
out = pd.DataFrame(rows)
out.to_csv(f'{ROOT}/results/fpp_pairs.csv', index=False)
u = out.assign(k=[tuple(sorted(x)) for x in zip(out.a, out.b)]).drop_duplicates('k')
print('predicted (reaction, pair) rows:', len(out), '| unique unordered pairs:', len(u), '| balanced share:', round(out.balanced.mean(), 3))
