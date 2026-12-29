"""Phase 4a: butanol case study. For 12 source metabolites, find ranked candidate pathways to
1-butanol on the soft-weight graph, keep those whose every step is feasible in the host
(e_coli_core / iML1515), and write them (oriented, KEGG ids) for the thermodynamic and FBA steps.
Output: results/butanol_pathways.json
"""
import os, sys, json, re
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
import pandas as pd, cobra
from graph import Graph
from data import Data
from pathway import Pathway
from microorganism import Microorganism
from utils import create_compound, create_reaction
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

SCORES = os.environ.get('PF_SCORES', os.path.join(ROOT, 'results', 'pair_scores_final.csv'))
SOURCES = ['C00084', 'C00024', 'C00074', 'C00022', 'C00497', 'C00149', 'C00122', 'C00042',
           'C00036', 'C00091', 'C00111', 'C00158']
TARGET = 'C06142'
K = 100         # candidate paths per source
KEEP = 5        # feasible pathways kept per source and host

cpds = pd.read_csv(f'{ROOT}/data/compounds_final.csv', index_col=0)
rxns = pd.read_csv(f'{ROOT}/data/reactions_final.csv', index_col=0)
pairs = pd.read_csv(f'{ROOT}/data/pairs_final_RPAIRS_pred.csv', index_col=0)
cof = pd.read_csv(f'{ROOT}/data/original/cofactors_KEGG.csv')
data = create_reaction(create_compound(Data(), cpds, cof), rxns)

sc = pd.read_csv(SCORES)
scores = {(a, b): s for a, b, s in zip(sc.a, sc.b, sc.score)}
graph = Graph(pairs, length=K, rpairs_column=None)
graph.create_graph(data)
TRANSFORM = sc['transform'].iloc[0]       # the distance transform chosen on the MetaCyc dev half (13_select_and_report.py)
graph.set_edge_scores(scores, transform=TRANSFORM)
graph.weight_name = 'car_distance'
# A cofactor (CoA, ATP, NAD...) is never a pathway intermediate: without this the search 'teleports' through CoA
# (e.g. 2-oxoglutarate -> CoA -> butanal) and returns paths that use one reaction forward and then backward.
cof_nodes = [n for n, d in graph.G.nodes(data=True) if d.get('is_cofactor') and n not in SOURCES + [TARGET]]
graph.G.remove_nodes_from(cof_nodes)
print('transform', TRANSFORM, '| cofactor nodes removed:', len(cof_nodes), flush=True)
print('graph', graph.G.number_of_nodes(), graph.G.number_of_edges(), flush=True)


def kegg_equation(data, rid, arrow):
    """KEGG reaction -> 'a + 2 b = c' in eQuilibrator syntax, written along the pathway flow."""
    eq = data.reactions[rid].equation
    left, right = [s.strip() for s in eq.split('<=>')]
    if arrow == '<--':
        left, right = right, left
    f = lambda side: re.sub(r'(C\d{5})', r'kegg:\1', side)
    return f'{f(left)} = {f(right)}'


hosts = {'e_coli_core': cobra.io.load_json_model(f'{ROOT}/data/original/e_coli_core.json'),
         'iML1515': cobra.io.load_json_model(f'{ROOT}/data/external/iML1515.json')}
out = []
for hname, model in hosts.items():
    host = Microorganism(model)
    for s in SOURCES:
        pw = Pathway(); pw.initialize(s, TARGET, graph); pw.weight = 'car_distance'
        pw.get_pathway(rerank=None)
        rec = dict(host=hname, source=s, n_candidates=len(pw.pred_paths), feasible=[])
        for rank, idx in enumerate(pw.idx_smi, 1):
            pw.single_pathway(pw.pred_paths[idx])
            try:
                pw.select_reactions(data, host)
            except ValueError as e:
                continue
            if len(set(pw.selected_pathway_reactions)) < len(pw.selected_pathway_reactions):
                continue                      # the same reaction twice in one pathway is not a pathway
            rec['feasible'].append(dict(
                rank=rank, compounds=pw.path_compound, reactions=pw.selected_pathway_reactions,
                arrows=pw.direction,
                equations=[kegg_equation(data, r, a) for r, a in zip(pw.selected_pathway_reactions, pw.direction)],
                score=sum(graph.G.edges[a, b]['car_distance'] for a, b in zip(pw.path_compound[:-1], pw.path_compound[1:]))))
            if len(rec['feasible']) >= KEEP:
                break
        first = rec['feasible'][0]['rank'] if rec['feasible'] else None
        print(f"{hname:12s} {s}: {len(pw.pred_paths)} candidates, {len(rec['feasible'])} feasible, first feasible rank {first}", flush=True)
        out.append(rec)
json.dump(out, open(f'{ROOT}/results/butanol_pathways.json', 'w'), indent=1)
