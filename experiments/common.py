"""Shared helpers for the experiments (pair table, graph builders, benchmark ranks)."""
import os, math, itertools
from itertools import islice
from multiprocessing import Pool
import numpy as np
import pandas as pd
import networkx as nx

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')
CAR_FLOOR = 0.004          # smallest CAR in NICEpath Suppl. Table S2


# ----------------------------------------------------------------------------- pairs
def _key(a, b):
    return (a, b) if a <= b else (b, a)


def load_pair_table() -> pd.DataFrame:
    """One row per UNORDERED compound pair.

    columns: a, b, known (label+CAR from NICEpath S2), main (bool, NaN if unknown),
             CAR (NaN if unknown), reactions (set of KEGG reaction ids)
    Pairs listed in S2 but missing from the repo's own pair table are added (13% of S2).
    """
    p = pd.read_csv(os.path.join(DATA, 'pairs_final_RPAIRS_pred.csv'), index_col=0)
    p = p[p.source != p.target]
    keys = [_key(s, t) for s, t in zip(p.source, p.target)]
    p['a'] = [k[0] for k in keys]; p['b'] = [k[1] for k in keys]
    g = p.groupby(['a', 'b']).agg(reactions=('Reaction', lambda x: set(x)),
                                  label=('RPAIR_main', 'max')).reset_index()

    s2 = pd.read_csv(os.path.join(DATA, 'original', 'Main_RPAIRS_KEGG.tsv'), sep='\t')
    k2 = [_key(*r.split('_')) for r in s2.Reactant_pair]
    s2['a'] = [k[0] for k in k2]; s2['b'] = [k[1] for k in k2]
    s2 = s2[s2.a != s2.b].drop_duplicates(['a', 'b'])
    s2['main'] = s2.RPAIR_main.astype(bool)
    s2['rx2'] = s2.KEGG_reactions.fillna('').apply(lambda x: set(x.split(',')) - {''})

    t = g.merge(s2[['a', 'b', 'CAR', 'main', 'rx2']], on=['a', 'b'], how='outer')
    t['known'] = t['CAR'].notna()
    t['reactions'] = [(r if isinstance(r, set) else set()) | (r2 if isinstance(r2, set) else set())
                      for r, r2 in zip(t.reactions, t.rx2)]
    return t.drop(columns=['rx2', 'label']).reset_index(drop=True)


# -------------------------------------------------------------------------- benchmarks
def load_benchmarks() -> dict:
    out = {}
    tc = pd.read_csv(os.path.join(DATA, 'original', 'test_cases.csv'))
    out['nicepath50'] = [x.replace(' ', '').split(',') for x in tc.iloc[:, 0]]
    with open(os.path.join(DATA, 'original', 'pyminer_validation_set.csv')) as f:
        out['pyminer18'] = [l.strip().split(',') for l in f if l.strip()]
    mc = os.path.join(DATA, 'benchmarks', 'metacyc_kegg.csv')
    if os.path.exists(mc):
        d = pd.read_csv(mc)
        out['metacyc'] = [p.split(',') for p in d.path]
        out['metacyc_biosyn'] = [p.split(',') for p, k in zip(d.path, d['class']) if k == 'biosynthesis']
        out['metacyc_degr'] = [p.split(',') for p, k in zip(d.path, d['class']) if k == 'degradation']
    return out


# ---------------------------------------------------------------------------- weights
def distance(score, transform='default'):
    """NICEpath Eqs. 4-6: CAR (or a CAR-like score) -> edge distance."""
    s = np.clip(np.asarray(score, dtype=float), CAR_FLOOR, 1.0)
    if transform == 'default':
        return 1.0 / s
    if transform == 'sqrt':
        return np.sqrt(1.0 / s)
    if transform == 'exp':
        return np.exp(1.0 / s) / math.e
    raise ValueError(transform)


def build_graph(pairs: pd.DataFrame, score_col: str, transform='default') -> nx.Graph:
    """Undirected graph, edge weight w = distance(score). Rows with NaN score are dropped."""
    d = pairs[pairs[score_col].notna()]
    G = nx.Graph()
    G.add_weighted_edges_from(zip(d.a, d.b, distance(d[score_col].values, transform)), weight='w')
    return G


def build_hard_graph(pairs: pd.DataFrame, keep_mask) -> nx.Graph:
    """Unit-weight graph on the kept pairs (no atom-conservation weighting)."""
    d = pairs[keep_mask]
    G = nx.Graph()
    G.add_edges_from(zip(d.a, d.b), w=1.0)
    return G


# ------------------------------------------------------------------------------- ranks
_G = None


def _rank_one(args):
    ref, k = args
    s, t = ref[0], ref[-1]
    if s not in _G or t not in _G:
        return np.nan, 'node_missing'
    try:
        for i, p in enumerate(islice(nx.shortest_simple_paths(_G, s, t, weight='w'), k), 1):
            if p == ref:
                return i, 'ok'
    except nx.NetworkXNoPath:
        return np.nan, 'no_path'
    return np.nan, 'not_in_topk'


def reference_ranks(G: nx.Graph, pathways: list, k=100, n_jobs=48) -> pd.DataFrame:
    """Rank of each reference pathway among the K shortest paths (NICEpath protocol)."""
    global _G
    _G = G
    with Pool(min(n_jobs, len(pathways))) as pool:
        res = pool.map(_rank_one, [(p, k) for p in pathways], chunksize=1)
    return pd.DataFrame(res, columns=['rank', 'status'])


def embeddable(G: nx.Graph, pathways: list) -> float:
    """% of reference pathways whose every edge exists in G (ceiling for any ranking)."""
    ok = sum(all(G.has_edge(a, b) for a, b in zip(p[:-1], p[1:])) for p in pathways)
    return 100 * ok / len(pathways)


def summarize(ranks: pd.DataFrame, ks=(1, 3, 5, 10, 100)) -> dict:
    r = ranks['rank']
    out = {f'top{k}': round(100 * (r <= k).sum() / len(r), 1) for k in ks}
    out['median_rank'] = r.median()
    out['not_found'] = int(r.isna().sum())
    return out


# ------------------------------------------------------------------------------ features
def compound_fps(n_bits=2048) -> dict:
    """RDKit fingerprint (float32 array) per KEGG compound with a parsable SMILES."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    cpds = pd.read_csv(os.path.join(DATA, 'compounds_final.csv'), index_col=0)
    out = {}
    for e, s in zip(cpds.Entry, cpds.SMILES):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            out[e] = np.array(Chem.RDKFingerprint(m, fpSize=n_bits), dtype=np.float32)
    return out


def pair_matrix(pairs: pd.DataFrame, fps: dict):
    """Baseline pair features [ (fa+fb)/2 , |fa-fb| ]; returns (X, valid_mask)."""
    valid = np.array([(a in fps) and (b in fps) for a, b in zip(pairs.a, pairs.b)])
    X = np.zeros((len(pairs), 2 * len(next(iter(fps.values())))), dtype=np.float32)
    idx = np.where(valid)[0]
    n = len(next(iter(fps.values())))
    for i in idx:
        fa, fb = fps[pairs.a.iat[i]], fps[pairs.b.iat[i]]
        X[i, :n] = (fa + fb) / 2
        X[i, n:] = np.abs(fa - fb)
    return X, valid
