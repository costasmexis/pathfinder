"""Run the ORIGINAL (unfixed) pipeline exactly as main.ipynb does, top-1 only."""
import sys, os, time
os.chdir(os.path.join(os.path.dirname(__file__), '..', 'notebooks'))
sys.path.append('../')
import pandas as pd, networkx as nx
from graph import Graph
from data import Data
from utils import create_compound, create_reaction, validate
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

cpds = pd.read_csv('../data/compounds_final.csv', index_col=0)
rxns = pd.read_csv('../data/reactions_final.csv', index_col=0)
pairs = pd.read_csv('../data/pairs_final_RPAIRS_pred.csv', index_col=0)
cof = pd.read_csv('../data/original/cofactors_KEGG.csv')
data = Data(); graph = Graph(pairs=pairs)
data = create_compound(data, cpds, cof); data = create_reaction(data, rxns)
graph.create_graph(data=data, pairs=pairs)
graph.calculate_edge_mol_weight(data); graph.calculate_smiles_similarity(data)

tc = pd.read_csv('../data/original/test_cases.csv')
tc['source'] = tc['Pathway '].apply(lambda x: x.split(',')[0])
tc['target'] = tc['Pathway '].apply(lambda x: x.split(',')[-1])
tc['paths_list'] = tc['Pathway '].apply(lambda x: x.split(','))
t = time.time()
paths = validate(tc, graph, 'mol_weight')
print('ORIGINAL top-1 correct:', int(paths.Correct.sum()), '/', len(paths), 'time', round(time.time()-t))
paths.to_csv('/home/kostasme/pathfinder/results/original_top1_repro.csv')
