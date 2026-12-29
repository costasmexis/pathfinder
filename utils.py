import pandas as pd
import numpy as np
import networkx as nx
from tqdm import tqdm
from graph import Graph
from compound import Compound
from reaction import Reaction
from data import Data

def reference_ranks(test_cases: pd.DataFrame, G: Graph, weight: str, k: int = 100) -> pd.DataFrame:
    """NICEpath protocol: rank of the reference pathway among the K shortest paths.

    Returns one row per test case with
        rank_primary   1-based rank in the order of the primary weight (NaN = not found)
        rank_rerank    1-based rank after re-ranking the K paths by smiles_distance
        status         'ok' | 'node_missing' | 'no_path' | 'not_in_topk'
    """
    old_k, G.length = G.length, k
    rows = []
    try:
        for source, target, ref in tqdm(list(zip(test_cases['source'], test_cases['target'],
                                                 test_cases['paths_list']))):
            row = dict(source=source, target=target, rank_primary=np.nan, rank_rerank=np.nan)
            if not (G.node_exists(source) and G.node_exists(target)):
                row['status'] = 'node_missing'
            else:
                paths, ranking = G.constrained_shortest_path(source, target, weight=weight)
                if not paths:
                    row['status'] = 'no_path'
                else:
                    row['status'] = 'not_in_topk'
                    if ref in paths:
                        row['rank_primary'] = paths.index(ref) + 1
                        row['rank_rerank'] = [paths[i] for i in ranking].index(ref) + 1
                        row['status'] = 'ok'
            rows.append(row)
    finally:
        G.length = old_k
    return pd.DataFrame(rows)


def summarize_ranks(ranks: pd.Series, ks=(1, 3, 5, 10, 100)) -> dict:
    """Top-k recovery (%) over ALL test cases (not-found counts as a miss) and median rank."""
    r = pd.to_numeric(ranks, errors='coerce')
    out = {f'top{k}': 100 * (r <= k).sum() / len(r) for k in ks}
    out['median_rank'] = r.median()
    return out


def validate(test_cases: pd.DataFrame, G: Graph, method: str, k: int = 100):
    """Backwards-compatible wrapper: prints top-k recovery, returns the rank table."""
    res = reference_ranks(test_cases, G, method, k)
    for col in ('rank_primary', 'rank_rerank'):
        print(col, {a: round(b, 1) for a, b in summarize_ranks(res[col]).items()})
    return res

def create_compound(data: Data, cpds: pd.DataFrame, cofactors: pd.DataFrame):
    for index, row in cpds.iterrows():
        entry = row['Entry']
        name = row['Names']
        formula = row['Formula']
        mw = row['mol_weight']
        smiles = row['SMILES']
        is_cofactor = row['Entry'] in cofactors['Entry'].values

        compound = Compound(entry, name, formula, mw, smiles, is_cofactor)
        data.add_element('compound', compound)
    return data
    
def create_reaction(data: Data, rxns: pd.DataFrame):
    for index, row in rxns.iterrows():
        entry = row['Entry']
        name = row['Names']
        compounds = row['Compound']
        enzyme = row['EC Number']
        equation = row['Equation']

        reaction = Reaction(entry, name, compounds, enzyme, equation)
        data.add_element('reaction', reaction)
    return data

# Given 2 lists, check if the elements of the first list are in the second list
def check_list(l1: list, l2: list) -> bool:
    for i in l1:
        if i not in l2:
            return False
    return True

