"""Design check: does the search surface a thiolase-bypass route to 1-butanol, and what does the thermodynamic
module say about it?

The CoA-dependent n-butanol pathway starts with the thiolase step 2 acetyl-CoA -> acetoacetyl-CoA + CoA, which is
thermodynamically unfavourable. Lan & Liao (PNAS 109:6018, 2012) replaced it by an ATP-driven route through
malonyl-CoA (acetyl-CoA carboxylase, then a KAS-III-type condensation of malonyl-CoA with acetyl-CoA).
In KEGG this is  C00024 -> C00083 (R00742) -> C00332 (R09527).

This script lists, among the K = 2000 shortest candidate paths from acetyl-CoA (C00024) to 1-butanol (C06142),
the ones that pass through malonyl-CoA, and writes the host-feasible ones: the reaction chosen by the default rule
(first candidate whose reactants are available) AND every alternative KEGG reaction per step (oriented equations,
flagged if the host model carries it), so that 22_design_thermo.py (pf-thermo environment) can compute their MDF.
Run in the `pathfinder` environment:  python experiments/21_design_malonyl_bypass.py
Output: results/design_malonyl_paths.json
"""
import os, sys, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
import pandas as pd, cobra
from graph import Graph
from data import Data
from pathway import Pathway
from microorganism import Microorganism
from utils import create_compound, create_reaction
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

SRC, TRG, MAL = 'C00024', 'C06142', 'C00083'
K = 2000
SCORES = os.path.join(ROOT, 'results', 'pair_scores_final.csv')

import re
def kegg_equation(data, rid, arrow):
    eq = data.reactions[rid].equation
    left, right = [s.strip() for s in eq.split('<=>')]
    if arrow == '<--':
        left, right = right, left
    f = lambda side: re.sub(r'(C\d{5})', r'kegg:\1', side)
    return f'{f(left)} = {f(right)}'

cpds = pd.read_csv(f'{ROOT}/data/compounds_final.csv', index_col=0)
rxns = pd.read_csv(f'{ROOT}/data/reactions_final.csv', index_col=0)
pairs = pd.read_csv(f'{ROOT}/data/pairs_final_RPAIRS_pred.csv', index_col=0)
cof = pd.read_csv(f'{ROOT}/data/original/cofactors_KEGG.csv')
names = {r.Entry: json.loads(r.Names)[0] for r in cpds.itertuples()}
data = create_reaction(create_compound(Data(), cpds, cof), rxns)

sc = pd.read_csv(SCORES)
scores = {(a, b): s for a, b, s in zip(sc.a, sc.b, sc.score)}
graph = Graph(pairs, length=K, rpairs_column=None)
graph.create_graph(data)
transform = sc['transform'].iloc[0]
graph.set_edge_scores(scores, transform=transform)
graph.weight_name = 'car_distance'
cof_nodes = [n for n, d in graph.G.nodes(data=True) if d.get('is_cofactor') and n not in (SRC, TRG)]
graph.G.remove_nodes_from(cof_nodes)
print('transform', transform, '| graph', graph.G.number_of_nodes(), graph.G.number_of_edges(), flush=True)
print('edges C00024->C00083:', graph.G.has_edge(SRC, MAL), '| C00083->C00332:', graph.G.has_edge(MAL, 'C00332'), flush=True)

pw = Pathway(); pw.initialize(SRC, TRG, graph); pw.weight = 'car_distance'
pw.get_pathway(rerank=None)
paths = [pw.pred_paths[i] for i in pw.idx_smi]
print('candidates', len(paths), flush=True)

def dist(p):
    return sum(graph.G.edges[a, b]['car_distance'] for a, b in zip(p[:-1], p[1:]))

hosts = {'e_coli_core': cobra.io.load_json_model(f'{ROOT}/data/original/e_coli_core.json'),
         'iML1515': cobra.io.load_json_model(f'{ROOT}/data/external/iML1515.json')}


def host_reactions(model):
    """KEGG reaction ids annotated on the host model's reactions."""
    out = set()
    for r in model.reactions:
        k = r.annotation.get('kegg.reaction')
        out.update([k] if isinstance(k, str) else (k or []))
    return out


def alternatives(pw, host, in_host):
    """For every step of the current path: all KEGG reactions whose reactants are available (host metabolites or
    products of earlier steps), oriented along the pathway flow. Returns None if some step has none."""
    pw._update_cobra_kegg_mets(host)
    available = set(pw.cobra_kegg_mets)
    alts = []
    for j, cands in enumerate(pw.path_reactions):
        step, prods = [], set()
        for r in cands:
            reactants, products, arrow = pw._orient(data.reactions[r], pw.path_compound[j])
            if reactants is not None and all(c in available for c in reactants):
                step.append(dict(reaction=r, arrow=arrow, equation=kegg_equation(data, r, arrow), in_host=r in in_host))
                prods |= set(products)
        if not step:
            return None
        alts.append(step); available |= prods
    return alts


out = dict(source=SRC, target=TRG, K=K, transform=transform, n_candidates=len(paths), paths=[])
host_rx = {h: host_reactions(m) for h, m in hosts.items()}
for rank, p in enumerate(paths, 1):
    via_mal = MAL in p
    thiolase = len(p) > 2 and p[1] == 'C00332'
    if not (via_mal or (thiolase and rank <= 60)):
        continue
    rec = dict(rank=rank, compounds=list(p), names=[names.get(c, c) for c in p], distance=dist(p),
               via_malonyl_coa=via_mal, feasible={}, alternatives={})
    for hname, model in hosts.items():
        host = Microorganism(model)
        pw.single_pathway(p)
        try:
            pw.select_reactions(data, host)
        except ValueError:
            rec['feasible'][hname] = None
            continue
        if len(set(pw.selected_pathway_reactions)) < len(pw.selected_pathway_reactions):
            rec['feasible'][hname] = None
            continue
        rec['feasible'][hname] = dict(reactions=pw.selected_pathway_reactions, arrows=pw.direction,
                                      equations=[kegg_equation(data, r, a) for r, a in zip(pw.selected_pathway_reactions, pw.direction)])
        rec['alternatives'][hname] = alternatives(pw, host, host_rx[hname])
    out['paths'].append(rec)

mal = [r for r in out['paths'] if r['via_malonyl_coa']]
print('paths through malonyl-CoA among the', len(paths), 'candidates:', len(mal))
for r in mal[:15]:
    print(f"  rank {r['rank']:4d}  d={r['distance']:.2f}  feasible: " + ', '.join(f"{h}={'yes' if v else 'no'}" for h, v in r['feasible'].items()))
    print('       ' + ' > '.join(n[:20] for n in r['names']))
json.dump(out, open(f'{ROOT}/results/design_malonyl_paths.json', 'w'), indent=1)
