"""FBA yield of the thiolase route and the ATP-driven malonyl-CoA bypass (iML1515), glucose 10 mmol/gDW/h.
Run in the `pathfinder` environment:  python experiments/23_design_yield.py
Reads the oriented equations from results/design_malonyl_thermo_steps.csv (22_design_thermo.py) and reuses the helpers of
12_yield_fba.py. Output: results/design_malonyl_yield.csv
"""
import os, importlib.util
import pandas as pd, cobra

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
spec = importlib.util.spec_from_file_location('yield12', os.path.join(ROOT, 'experiments', '12_yield_fba.py'))
y = importlib.util.module_from_spec(spec); spec.loader.exec_module(y)

st = pd.read_csv(f'{ROOT}/results/design_malonyl_thermo_steps.csv')
st = st[st.host == 'iML1515']
ROUTES = {'thiolase (rank 8)': (8, 'default'), 'malonyl-CoA, ATP-driven R00742 (rank 29)': (29, 'atp'),
          'malonyl-CoA, R00233 (rank 29, no ATP)': (29, 'default')}
base = cobra.io.load_json_model(f'{ROOT}/data/external/iML1515.json')
rows = []
for name, (rank, var) in ROUTES.items():
    s = st[(st['rank'] == rank) & (st.variant == var)].sort_values('step')
    m = base.copy()
    y.add_pathway(m, s.equation.tolist(), f'd{rank}{var}')
    for anaerobic in (True, False):
        for coupled in (False, True):
            f, glc = y.yields(m, anaerobic, coupled)
            rows.append(dict(route=name, reactions=','.join(s.reaction), condition='anaerobic' if anaerobic else 'aerobic',
                             coupled=coupled, butanol_flux=f, mol_per_mol=f / glc, g_per_g=f * y.M_BUOH / (glc * y.M_GLC)))
    print(name, 'done', flush=True)
df = pd.DataFrame(rows)
df.to_csv(f'{ROOT}/results/design_malonyl_yield.csv', index=False)
print(df.to_string())
