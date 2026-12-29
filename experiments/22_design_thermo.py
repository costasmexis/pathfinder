"""Thermodynamics (MDF) of the thiolase-route and malonyl-CoA-route candidates found by 21_design_malonyl_bypass.py.
Run in the `pf-thermo` environment:  python experiments/22_design_thermo.py
Reuses step_energy() / mdf() / RATIOS from 09_thermo_mdf.py.

A graph edge can be realised by several KEGG reactions. acetyl-CoA -> malonyl-CoA, for example, is R00233 (malonyl-CoA
decarboxylase run backwards: a carboxylation without ATP, dG'0 +13 kJ/mol) or R00742 (acetyl-CoA carboxylase, ATP-driven).
For each candidate route the script reports
  mdf_default - the reactions chosen by the default rule (first candidate with available reactants, as in 08),
  mdf_atp     - for routes through malonyl-CoA, the same but with the ATP-driven carboxylase R00742 for the first edge.
Output: results/design_malonyl_thermo.csv, results/design_malonyl_thermo_steps.csv
"""
import os, json, importlib.util
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
spec = importlib.util.spec_from_file_location('thermo09', os.path.join(ROOT, 'experiments', '09_thermo_mdf.py'))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
ACC = 'R00742'                                           # ATP + acetyl-CoA + HCO3- = ADP + Pi + malonyl-CoA


def evaluate(combo):
    steps = [t.step_energy(a['equation']) for a in combo]
    B, bott = t.mdf(steps, t.RATIOS)
    return B, bott, steps


d = json.load(open(f'{ROOT}/results/design_malonyl_paths.json'))
rows, steps_rows = [], []
for p in d['paths']:
    for host, alts in p['alternatives'].items():
        if not alts:
            continue
        chosen = p['feasible'][host]['reactions']
        dflt = [next(a for a in st if a['reaction'] == r) for st, r in zip(alts, chosen)]
        variants = {'default': dflt}
        if p['via_malonyl_coa'] and p['compounds'][:2] == ['C00024', 'C00083']:
            acc = next((a for a in alts[0] if a['reaction'] == ACC), None)
            if acc is not None:
                variants['atp'] = [acc] + dflt[1:]
        rec = dict(host=host, rank=p['rank'], via_malonyl_coa=p['via_malonyl_coa'], n_steps=len(alts), route=' > '.join(p['names']))
        for name in ('default', 'atp'):
            combo = variants.get(name)
            if combo is None:
                rec[f'mdf_{name}'] = float('nan'); rec[f'reactions_{name}'] = ''; rec[f'bottleneck_{name}'] = ''
                continue
            B, bott, steps = evaluate(combo)
            rec[f'mdf_{name}'] = B
            rec[f'reactions_{name}'] = ','.join(a['reaction'] for a in combo)
            rec[f'bottleneck_{name}'] = ','.join(combo[j]['reaction'] for j in bott)
            for j, (a, (dg0, err, _)) in enumerate(zip(combo, steps)):
                steps_rows.append(dict(host=host, rank=p['rank'], variant=name, step=j + 1, reaction=a['reaction'],
                                       equation=a['equation'], in_host=a['in_host'], dg0=dg0, dg0_err=err, bottleneck=j in bott))
        rows.append(rec)
        print(f"{host:12s} rank {p['rank']:4d} {'MAL' if p['via_malonyl_coa'] else 'thl'}: default {rec['mdf_default']:7.2f} ({rec['bottleneck_default']}) | ATP-driven {rec['mdf_atp']:7.2f} ({rec['bottleneck_atp']})", flush=True)
pd.DataFrame(rows).to_csv(f'{ROOT}/results/design_malonyl_thermo.csv', index=False)
pd.DataFrame(steps_rows).to_csv(f'{ROOT}/results/design_malonyl_thermo_steps.csv', index=False)
