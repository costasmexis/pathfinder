"""Phase 4c: FBA yield of every candidate butanol pathway in e_coli_core and iML1515.

Each oriented pathway (results/butanol_pathways.json) is added to the host as irreversible
reactions (direction = pathway flow) plus a butanol demand.  Yields are reported per glucose:
molar (mol/mol), carbon (C-mol/C-mol) and mass (g/g); anaerobic and aerobic; and with growth
forced to >=10% of the wild-type optimum (growth-coupled).
Anchor: Shen et al. 2011 (AEM 77:2905): max theoretical 0.41 g/g glucose (= 1 mol/mol), 88% achieved.
Output: results/butanol_yield.csv
"""
import os, re, json
import pandas as pd, cobra

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
M_BUOH, M_GLC = 74.12, 180.16
HOSTS = {'e_coli_core': f'{ROOT}/data/original/e_coli_core.json', 'iML1515': f'{ROOT}/data/external/iML1515.json'}
TERM = re.compile(r'(?:(\d+(?:\.\d+)?)\s+)?kegg:(C\d{5})')


def parse(eq):
    left, right = eq.split(' = ')
    return ({k: float(n or 1) for n, k in TERM.findall(left)}, {k: float(n or 1) for n, k in TERM.findall(right)})


def kegg_map(model):
    out = {}
    for m in model.metabolites:
        if m.compartment != 'c':
            continue
        k = m.annotation.get('kegg.compound')
        for kid in ([k] if isinstance(k, str) else (k or [])):
            out.setdefault(kid, m)
    return out


def add_pathway(model, equations, tag):
    km = kegg_map(model)
    def met(kid):
        if kid not in km:
            km[kid] = cobra.Metabolite(f'pf_{kid}_c', compartment='c')
        return km[kid]
    for i, eq in enumerate(equations, 1):
        left, right = parse(eq)
        r = cobra.Reaction(f'PF_{tag}_{i}'); r.bounds = (0, 1000)
        r.add_metabolites({**{met(k): -v for k, v in left.items()},
                           **{met(k): v for k, v in right.items()}})
        model.add_reactions([r])
    bu = km['C06142']
    d = cobra.Reaction('DM_butanol'); d.add_metabolites({bu: -1.0}); d.bounds = (0, 1000)
    model.add_reactions([d])


def growth_reaction(model):
    return next(r.id for r in model.reactions if r.objective_coefficient != 0)


def yields(model, anaerobic, coupled):
    """Max butanol flux (and glucose uptake) under the chosen condition."""
    with model:
        obj = growth_reaction(model)
        if anaerobic:
            model.reactions.EX_o2_e.lower_bound = 0
        glc = -model.reactions.EX_glc__D_e.lower_bound
        if coupled:                                    # growth >= 10% of its optimum
            g = model.slim_optimize()
            model.reactions.get_by_id(obj).lower_bound = 0.1 * g
        model.objective = 'DM_butanol'
        f = model.slim_optimize(error_value=float('nan'))
    return f, glc


if __name__ == '__main__':
    rows = []
    for rec in json.load(open(f'{ROOT}/results/butanol_pathways.json')):
        base = cobra.io.load_json_model(HOSTS[rec['host']])
        for p in rec['feasible']:
            m = base.copy()
            add_pathway(m, p['equations'], f"{rec['source']}_{p['rank']}")
            for anaerobic in (True, False):
                for coupled in (False, True):
                    f, glc = yields(m, anaerobic, coupled)
                    rows.append(dict(host=rec['host'], source=rec['source'], rank=p['rank'],
                                     condition='anaerobic' if anaerobic else 'aerobic', coupled=coupled,
                                     butanol_flux=f, mol_per_mol=f / glc, c_mol_yield=4 * f / (6 * glc),
                                     g_per_g=f * M_BUOH / (glc * M_GLC)))
        print(rec['host'], rec['source'], 'done', flush=True)
    pd.DataFrame(rows).to_csv(f'{ROOT}/results/butanol_yield.csv', index=False)
