"""Hard-filter baselines on NICEpath-50 (K=100), searched with the Graph class.

Edges are deleted by a main-pair label and weighted by the relative molecular-weight difference
(cofactor edges 10); the K shortest paths are then re-ranked by SMILES dissimilarity (`rank_rerank`) or
kept in weight order (`rank_primary`):
  curated      only pairs KEGG labels "main" (RPAIR_main == 1)
  curated+RF   curated pairs plus pairs a fingerprint-sum Random Forest predicts "main" (RPAIR_main_pred == 1)
  all pairs    no filter
Output: results/hard_filter_baselines.csv
"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
import pandas as pd
from graph import Graph
from data import Data
from utils import create_compound, create_reaction, reference_ranks, summarize_ranks
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

cpds = pd.read_csv(f'{ROOT}/data/compounds_final.csv', index_col=0)
rxns = pd.read_csv(f'{ROOT}/data/reactions_final.csv', index_col=0)
pairs = pd.read_csv(f'{ROOT}/data/pairs_final_RPAIRS_pred.csv', index_col=0)
cof = pd.read_csv(f'{ROOT}/data/original/cofactors_KEGG.csv')
data = create_reaction(create_compound(Data(), cpds, cof), rxns)

tc = pd.read_csv(f'{ROOT}/data/original/test_cases.csv')
tc['paths_list'] = tc[tc.columns[0]].apply(lambda x: x.replace(' ', '').split(','))
tc['source'] = tc.paths_list.str[0]; tc['target'] = tc.paths_list.str[-1]

configs = {'curated': (pairs[pairs.RPAIR_main == 1], None),
           'curated+RF': (pairs, 'RPAIR_main_pred'),
           'all pairs': (pairs, None)}
rows = []
for name, (p, col) in configs.items():
    g = Graph(pairs=p, rpairs_column=col)
    g.create_graph(data); g.calculate_edge_mol_weight(data); g.calculate_smiles_similarity(data)
    res = reference_ranks(tc, g, 'mol_weight', k=100)
    for rk in ('rank_primary', 'rank_rerank'):
        s = summarize_ranks(res[rk])
        rows.append(dict(config=name, ranking=rk, nodes=g.G.number_of_nodes(), edges=g.G.number_of_edges(),
                         not_found=int((res.status != 'ok').sum()), **s))
        print(name, rk, {k: round(v, 1) for k, v in s.items()}, flush=True)
pd.DataFrame(rows).to_csv(f'{ROOT}/results/hard_filter_baselines.csv', index=False)
