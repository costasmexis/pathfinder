"""Phase 4b: thermodynamic feasibility of the butanol pathways.

Run in the `pf-thermo` environment (equilibrator-api):
    ~/miniconda3/envs/pf-thermo/bin/python experiments/09_thermo_mdf.py

For every candidate pathway (results/butanol_pathways.json, each step oriented along the pathway flow):
  * standard reaction energy dG'0 (eQuilibrator 3 component contribution; pH 7.4, I 0.25 M, pMg 3, 298 K)
  * Max-min Driving Force (Noor et al. 2014): the largest B such that every step keeps
    -dG'_j >= B for metabolite concentrations within [1 uM, 10 mM]; the pathway is feasible iff MDF > 0.
Outputs: results/butanol_thermo_steps.csv, results/butanol_thermo.csv
"""
import os, json, math
import numpy as np, pandas as pd
from scipy.optimize import linprog
from equilibrator_api import ComponentContribution, Q_
from equilibrator_cache.api import create_compound_cache_from_sqlite_file
from component_contribution.parameters import CCModelParameters
from component_contribution.predict import GibbsEnergyPredictor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RT = 8.314e-3 * 298.15            # kJ/mol
SKIP = {'C00001', 'C00080'}       # H2O and H+ are handled by the pH / water conventions
LO, HI = math.log(1e-6), math.log(1e-2)

def local_cc():
    """ComponentContribution built from the files in ~/.cache/equilibrator (no network access).
    compounds.sqlite: doi:10.5281/zenodo.4128543   cc_params.npz: doi:10.5281/zenodo.4013789"""
    cache = os.path.expanduser('~/.cache/equilibrator')
    ccache = create_compound_cache_from_sqlite_file(f'{cache}/compounds.sqlite')
    params = CCModelParameters.from_npz(f'{cache}/cc_params.npz')
    return ComponentContribution(ccache=ccache, predictor=GibbsEnergyPredictor(parameters=params))


cc = local_cc()
cc.p_h = Q_(7.4); cc.p_mg = Q_(3.0); cc.ionic_strength = Q_('0.25 M'); cc.temperature = Q_('298.15 K')
_cache = {}


def step_energy(eq):
    """-> (dG'0 in kJ/mol, error, {kegg id: coefficient}) for one equation string."""
    if eq in _cache:
        return _cache[eq]
    rxn = cc.parse_reaction_formula(eq)
    dg = cc.standard_dg_prime(rxn)
    coef = {}
    for comp, s in rxn.sparse.items():
        kegg_ids = [i.accession for i in comp.identifiers if i.registry.namespace == 'kegg']
        kid = kegg_ids[0] if kegg_ids else None
        if kid and kid not in SKIP:
            coef[kid] = coef.get(kid, 0) + float(s)
    out = (float(dg.value.m_as('kJ/mol')), float(dg.error.m_as('kJ/mol')), coef)
    _cache[eq] = out
    return out


# Physiological ratio limits [lo, hi] (reduced / oxidised); without them the LP lets NADH/NAD+ float over
# 1e-6..1e-2 / 1e-6..1e-2, i.e. 8 orders of magnitude, which overstates the driving force.
RATIOS = {('C00004', 'C00003'): (0.02, 1.0),     # NADH / NAD+
          ('C00005', 'C00006'): (1.0, 60.0),     # NADPH / NADP+
          ('C00002', 'C00008'): (1.0, 10.0),     # ATP / ADP
          ('C00024', 'C00010'): (0.1, 10.0)}     # acetyl-CoA / CoA (E. coli: ~0.4, Bennett 2009)


def mdf(steps, ratios=None):
    """Max-min driving force (kJ/mol) and the index of the bottleneck steps. ratios: {(red, ox): (lo, hi)}."""
    mets = sorted({k for _, _, c in steps for k in c})
    ix = {m: i for i, m in enumerate(mets)}
    n = len(mets)
    A = np.zeros((len(steps), n + 1)); b = np.zeros(len(steps))
    for j, (dg0, _, c) in enumerate(steps):
        for k, s in c.items():
            A[j, ix[k]] = RT * s
        A[j, n] = 1.0                 # + B
        b[j] = -dg0                   # RT*s.x + B <= -dg0   <=>   -(dg0 + RT*s.x) >= B
    extra_A, extra_b = [], []
    for (red, ox), (lo, hi) in (ratios or {}).items():
        if red in ix and ox in ix:
            r = np.zeros(n + 1); r[ix[red]], r[ix[ox]] = 1.0, -1.0
            extra_A += [r, -r]; extra_b += [math.log(hi), -math.log(lo)]
    A_all = np.vstack([A] + [np.array(extra_A)]) if extra_A else A
    b_all = np.r_[b, extra_b] if extra_b else b
    res = linprog(c=np.r_[np.zeros(n), -1.0], A_ub=A_all, b_ub=b_all, bounds=[(LO, HI)] * n + [(None, None)], method='highs')
    if res.status != 0:
        return float('nan'), []
    slack = b - A @ res.x
    return float(res.x[n]), [j for j in range(len(steps)) if slack[j] < 1e-6]


if __name__ == '__main__':
    rows, step_rows = [], []
    for rec in json.load(open(f'{ROOT}/results/butanol_pathways.json')):
        for p in rec['feasible']:
            try:
                steps = [step_energy(e) for e in p['equations']]
            except Exception as e:
                print('skip', rec['host'], rec['source'], p['rank'], type(e).__name__, str(e)[:80]); continue
            B_free, _ = mdf(steps)
            B, bott = mdf(steps, RATIOS)
            for j, ((dg0, err, _), rid, eq) in enumerate(zip(steps, p['reactions'], p['equations'])):
                step_rows.append(dict(host=rec['host'], source=rec['source'], rank=p['rank'], step=j + 1,
                                      reaction=rid, equation=eq, dg0=dg0, dg0_err=err, bottleneck=j in bott))
            rows.append(dict(host=rec['host'], source=rec['source'], rank=p['rank'], steps=len(steps),
                             mdf=B, mdf_free=B_free, feasible=B > 0, bottleneck=','.join(p['reactions'][j] for j in bott),
                             sum_dg0=sum(s[0] for s in steps), car_distance=p['score']))
            print(f"{rec['host']:12s} {rec['source']} rank {p['rank']:2d}: {len(steps)} steps, MDF {B:7.2f} kJ/mol (free ratios {B_free:6.2f})", flush=True)
    pd.DataFrame(step_rows).to_csv(f'{ROOT}/results/butanol_thermo_steps.csv', index=False)
    pd.DataFrame(rows).to_csv(f'{ROOT}/results/butanol_thermo.csv', index=False)
