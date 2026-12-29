import numpy as np
import pandas as pd
import networkx as nx
from itertools import islice, chain
from tqdm import tqdm
from rdkit import Chem, DataStructs

from data import Data

# Column of the pairs table that decides which pairs become graph edges
# (0 = not a main pair). Can be overridden per Graph instance.
RPAIRS_COLUMN = 'RPAIR_main_pred'


class Graph:
    """Compound graph built from KEGG substrate-product pairs.

    Edge attributes
        mol_weight      relative molecular-weight difference (cofactor edges get
                        `cofactor_penalty`)
        smiles_distance 1 - Tanimoto(RDKit fingerprints); used to re-rank paths
    """

    def __init__(self, pairs: pd.DataFrame, length=10, rpairs_column=RPAIRS_COLUMN,
                 cofactor_penalty=10.0):
        self.G = None
        self.length = length                  # number of candidate paths (K)
        self.rpairs_column = rpairs_column
        self.cofactor_penalty = cofactor_penalty
        # rpairs_column=None keeps every pair (use with set_edge_scores for soft weighting)
        self.pairs = pairs if rpairs_column is None else pairs[pairs[rpairs_column] != 0]
        self._rxn_index = self._build_reaction_index()

    # ------------------------------------------------------------------ build
    def _build_reaction_index(self) -> dict:
        """(a, b) -> list of reactions, stored for both orientations."""
        index = {}
        for s, t, r in zip(self.pairs['source'], self.pairs['target'], self.pairs['Reaction']):
            index.setdefault((s, t), []).append(r)
            index.setdefault((t, s), []).append(r)
        return index

    def create_graph(self, data: Data, pairs: pd.DataFrame = None):
        self.G = nx.from_pandas_edgelist(self.pairs, source='source', target='target',
                                         create_using=nx.Graph())
        self.G.remove_edges_from(list(nx.selfloop_edges(self.G)))
        print('# nodes:', self.G.number_of_nodes(), '\n# edges:', self.G.number_of_edges())
        for node in self.G.nodes():
            cpd = data.get_compound_by_id(node)
            self.G.nodes[node]['name'] = cpd.name
            self.G.nodes[node]['mw'] = cpd.mw
            self.G.nodes[node]['is_cofactor'] = cpd.is_cofactor

    def calculate_edge_mol_weight(self, data: Data):
        for a, b in tqdm(self.G.edges()):
            ca, cb = data.get_compound_by_id(a), data.get_compound_by_id(b)
            if ca.is_cofactor or cb.is_cofactor:
                self.G.edges[a, b]['mol_weight'] = self.cofactor_penalty
            else:
                self.G.edges[a, b]['mol_weight'] = abs(ca.mw - cb.mw) / (ca.mw + cb.mw + 1e-6)

    def set_edge_scores(self, scores: dict, transform: str = 'exp', floor: float = 0.004):
        """Soft atom-conservation weighting (NICEpath Eqs. 4-6).

        scores: {(a, b): CAR-like score in [0, 1]} for unordered pairs. Edges without a score are
        removed. Stores the distance as edge attribute 'car_distance'."""
        import math
        fn = {'default': lambda s: 1.0 / s, 'sqrt': lambda s: math.sqrt(1.0 / s),
              'exp': lambda s: math.exp(1.0 / s) / math.e}[transform]
        drop = []
        for a, b in self.G.edges():
            s = scores.get((a, b), scores.get((b, a)))
            if s is None or s != s:
                drop.append((a, b))
            else:
                self.G.edges[a, b]['car_score'] = float(s)
                self.G.edges[a, b]['car_distance'] = fn(min(max(float(s), floor), 1.0))
        self.G.remove_edges_from(drop)
        self.G.remove_nodes_from([n for n in list(self.G.nodes()) if self.G.degree(n) == 0])

    def calculate_smiles_similarity(self, data: Data):
        """Stores 1 - Tanimoto similarity as edge attribute 'smiles_distance'."""
        fps = {}
        def fp(c):
            if c not in fps:
                mol = Chem.MolFromSmiles(data.get_compound_by_id(c).smiles)
                fps[c] = Chem.RDKFingerprint(mol) if mol is not None else None
            return fps[c]
        for a, b in tqdm(self.G.edges()):
            fa, fb = fp(a), fp(b)
            d = 1.0 if (fa is None or fb is None) else 1 - DataStructs.FingerprintSimilarity(fa, fb)
            self.G.edges[a, b]['smiles_distance'] = d

    # ----------------------------------------------------------------- search
    def shortest_simple_paths(self, src, trg, weight=None):
        return list(islice(nx.shortest_simple_paths(self.G, source=src, target=trg, weight=weight),
                           self.length))

    def _reaction_doubling(self, path: list) -> bool:
        """True if the same reaction is used for two different steps of the path."""
        rxns = list(chain.from_iterable(self.get_reaction_by_compounds(a, b)
                                        for a, b in zip(path[:-1], path[1:])))
        return len(rxns) != len(set(rxns))

    def constrained_shortest_path(self, src, trg, weight=None, rxn_doubling=True, rerank='smiles'):
        """K shortest paths; re-ranked by summed smiles_distance (rerank='smiles') or kept in the
        order of the primary weight (rerank=None).

        Returns (paths, ranking): `ranking` are indices into `paths`, best first,
        so the best path is paths[ranking[0]]. ([], []) when no path exists.
        """
        try:
            paths = self.shortest_simple_paths(src, trg, weight=weight)
        except nx.NetworkXNoPath:
            return [], []
        if rxn_doubling:
            kept = [p for p in paths if not self._reaction_doubling(p)]
            paths = kept if kept else paths      # fall back if every path doubles
        if rerank is None:
            return paths, list(range(len(paths)))
        scores = [sum(self.G.edges[a, b]['smiles_distance'] for a, b in zip(p[:-1], p[1:]))
                  for p in paths]
        ranking = list(np.argsort(scores, kind='stable'))
        return paths, ranking

    # ---------------------------------------------------------------- helpers
    def node_exists(self, node):
        return node in self.G.nodes()

    def get_reaction_by_compounds(self, cpd_a, cpd_b):
        return self._rxn_index.get((cpd_a, cpd_b), [])
