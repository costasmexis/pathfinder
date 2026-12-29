"""Phase 4e: one table per host/source from the pathway, thermodynamic and FBA results.
Output: results/butanol_summary.csv"""
import os, json
import pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
R = f'{ROOT}/results'
t = pd.read_csv(f'{R}/butanol_thermo.csv')
y = pd.read_csv(f'{R}/butanol_yield.csv')
yy = y[(y.condition == 'anaerobic') & (~y.coupled)][['host', 'source', 'rank', 'mol_per_mol', 'c_mol_yield', 'g_per_g']]
yc = y[(y.condition == 'anaerobic') & y.coupled][['host', 'source', 'rank', 'mol_per_mol']].rename(columns={'mol_per_mol': 'mol_coupled'})
m = t.merge(yy, on=['host', 'source', 'rank']).merge(yc, on=['host', 'source', 'rank'])
m['ok'] = (m.mdf > 0) & (m.mol_per_mol > 1e-6)
shen = ['R00238', 'R01975', 'R03026', 'R01171', 'R01172', 'R03544']
paths = {(r['host'], r['source'], p['rank']): p for r in json.load(open(f'{R}/butanol_pathways.json')) for p in r['feasible']}
m['is_shen_route'] = [paths[(h, s, k)]['reactions'][-6:] == shen and paths[(h, s, k)]['compounds'][-7] == 'C00024'
                      for h, s, k in zip(m.host, m.source, m['rank'])]
rows = []
for (h, s), d in m.groupby(['host', 'source']):
    ok = d[d.ok]
    best = ok.sort_values('mdf', ascending=False).iloc[0] if len(ok) else None
    rows.append(dict(host=h, source=s, n_feasible_in_host=len(d), n_thermo_ok=int((d.mdf > 0).sum()),
                     top_rank=int(d['rank'].min()), top_rank_mdf=float(d.sort_values('rank').iloc[0].mdf),
                     best_mdf_rank=None if best is None else int(best['rank']), best_mdf=None if best is None else float(best.mdf),
                     best_steps=None if best is None else int(best.steps),
                     yield_mol_mol=None if best is None else float(best.mol_per_mol),
                     yield_g_g=None if best is None else float(best.g_per_g),
                     yield_growth_coupled=None if best is None else float(best.mol_coupled),
                     shen_route_in_list=bool(d.is_shen_route.any())))
out = pd.DataFrame(rows)
out.to_csv(f'{R}/butanol_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(out.round(2).to_string(index=False))
print('\nsources with a feasible, thermodynamically OK, flux-carrying pathway:',
      out.groupby('host').apply(lambda d: int(d.best_mdf.notna().sum()), include_groups=False).to_dict())
print('pathways total:', m.groupby('host').size().to_dict(), '| MDF>0:', m.groupby('host').apply(lambda d: int((d.mdf > 0).sum()), include_groups=False).to_dict())
print('all yields (anaerobic, non-coupled) in [min, max] mol/mol:', m.mol_per_mol.min().round(3), m.mol_per_mol.max().round(3))
