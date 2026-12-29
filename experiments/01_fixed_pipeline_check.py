"""Smoke test of the fixed pipeline: NICEpath-50 ranks (K=100) and butanol integration."""
import os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT); os.chdir(os.path.join(ROOT, 'notebooks'))
import pandas as pd, cobra
from graph import Graph
from data import Data
from pathway import Pathway
from microorganism import Microorganism
from utils import create_compound, create_reaction, reference_ranks, summarize_ranks
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

cpds = pd.read_csv('../data/compounds_final.csv', index_col=0)
rxns = pd.read_csv('../data/reactions_final.csv', index_col=0)
pairs = pd.read_csv('../data/pairs_final_RPAIRS_pred.csv', index_col=0)
cof = pd.read_csv('../data/original/cofactors_KEGG.csv')
data = create_reaction(create_compound(Data(), cpds, cof), rxns)

graph = Graph(pairs=pairs)
graph.create_graph(data); graph.calculate_edge_mol_weight(data); graph.calculate_smiles_similarity(data)

# ---- butanol integration (all 12 sources) -----------------------------------------
cobra_model = Microorganism(cobra.io.load_json_model('../data/original/e_coli_core.json'))
srcs = ['C00084','C00024','C00074','C00022','C00497','C00149','C00122','C00042','C00036','C00091','C00111','C00158']
ok = 0
for s in srcs:
    pw = Pathway(); pw.initialize(s, 'C06142', graph); pw.get_pathway()
    if not pw.pred_paths: print(s, 'no path'); continue
    try:
        pw.single_pathway(pw.pred_paths[pw.idx_smi[0]])
        pw.select_reactions(data, cobra_model)
        eq = pw.reactions_add_gem(data, cobra_model, 'metabolites', save=False)
        ok += 1; print(s, 'OK', len(eq), 'steps', pw.direction)
    except ValueError as e:
        print(s, 'FAIL', e)
print(f'BUTANOL integration: {ok}/{len(srcs)} sources')

# ---- NICEpath 50 @ K=100 -------------------------------------------------------------
tc = pd.read_csv('../data/original/test_cases.csv'); col = tc.columns[0]
tc['paths_list'] = tc[col].apply(lambda x: x.replace(' ', '').split(','))
tc['source'] = tc.paths_list.str[0]; tc['target'] = tc.paths_list.str[-1]
t = time.time(); res = reference_ranks(tc, graph, 'mol_weight', k=100)
print('time', round(time.time() - t))
print(res.status.value_counts().to_dict())
for c in ('rank_primary', 'rank_rerank'):
    print(c, {k: round(v, 1) for k, v in summarize_ranks(res[c]).items()})
res.to_csv(os.path.join(ROOT, 'results', 'fixed_ml_graph_ranks.csv'), index=False)
