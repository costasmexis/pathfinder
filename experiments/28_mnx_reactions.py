"""Bigger reaction database: atom-mapped pair weights from MetaNetX reactions (KEGG, Rhea, BiGG, SABIO-RK, VMH).

Question: does a graph built from a larger, non-circular reaction database recover more of the 2,812 MetaCyc pathways
of PyMiner's KndPad than the KEGG- and Rhea-linked reactions of KndPad itself (experiment 25)?  MetaNetX (MNXref) merges
the reactions of the databases below into one namespace with structures for part of the compounds.  Reactions that only
ModelSEED or MetaCyc contribute are left out on purpose: ModelSEED imports MetaCyc, so any MetaCyc benchmark would be circular.

Modes (run from the repository root):
  download                                       fetch MNXref reac_prop/reac_xref/chem_xref/chem_prop (1.1 GB) to data/external/metanetx
  prepare                                        build the reaction jobs (env `pathfinder`)
  map <shard> <n_shards>                         RXNMapper on every n-th job (env `pf-map`); writes results/mnx_pairs_shard<i>.csv
  evaluate                                       rank the MetaCyc pathways on graphs from KEGG / +Rhea / +BiGG,SABIO-RK,VMH (env `pathfinder`)
  paired                                         paired bootstrap differences between the graphs (reads results/mnx_ranks.csv)
Outputs: results/mnx_jobs_summary.csv, results/mnx_pairs_shard*.csv, results/mnx_ranks.csv, results/mnx_summary.csv, results/mnx_paired.csv
"""
import os, sys, re, json, glob, collections, itertools, time, subprocess
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
D = os.path.join(ROOT, 'data', 'external', 'metanetx')
RES = os.path.join(ROOT, 'results')
URL = 'https://www.metanetx.org/cgi-bin/mnxget/mnxref/'
XLSX = os.path.join(ROOT, 'data', 'external', 'pyminer_S1_table.xlsx')
FLAGS = {'kegg': 'kegg.reaction', 'rhea': 'rhea', 'bigg': 'bigg.reaction', 'sabiork': 'sabiork.reaction', 'vmh': 'vmhreaction'}
JOBS = os.path.join(D, 'jobs.jsonl')


def download():
    os.makedirs(D, exist_ok=True)
    for f in ('reac_prop.tsv', 'reac_xref.tsv', 'chem_xref.tsv', 'chem_prop.tsv'):
        if not os.path.exists(os.path.join(D, f)):
            subprocess.run(['curl', '-s', '--max-time', '3000', '-o', os.path.join(D, f), URL + f], check=True)


def parse_equation(eq):
    """-> {mnxm: net coefficient (products positive)} ignoring compartments"""
    left, right = eq.split(' = ') if ' = ' in eq else (eq, '')
    net = collections.Counter()
    for side, sign in ((left, -1), (right, 1)):
        for co, m in re.findall(r'(\d+(?:\.\d+)?)\s+(MNXM\w+)@\w+', side):
            net[m] += sign * float(co)
    return net


def prepare():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    rp = pd.read_csv(f'{D}/reac_prop.tsv', sep='\t', comment='#', header=None, usecols=[0, 1], names=['id', 'eq'], dtype=str).dropna()
    xr = pd.read_csv(f'{D}/reac_xref.tsv', sep='\t', comment='#', header=None, usecols=[0, 1], names=['xref', 'mnx'], dtype=str).dropna()
    xr['src'] = xr.xref.str.split(':').str[0]
    src = xr.groupby('mnx').src.agg(set).to_dict()
    chosen = {i for i, s in src.items() if s & set(FLAGS.values())}
    rp = rp[rp['id'].isin(chosen)]
    rx = {}
    for i, eq in zip(rp['id'], rp['eq']):
        net = {m: v for m, v in parse_equation(eq).items() if abs(v) > 1e-9}
        if any(not float(v).is_integer() for v in net.values()): continue
        L = {m: int(-v) for m, v in net.items() if v < 0}; R = {m: int(v) for m, v in net.items() if v > 0}
        if L and R: rx[i] = (L, R)
    need = {m for L, R in rx.values() for m in list(L) + list(R)}
    cp = pd.read_csv(f'{D}/chem_prop.tsv', sep='\t', comment='#', header=None, usecols=[0, 8], names=['id', 'smiles'], dtype=str, on_bad_lines='skip').dropna()
    cp = cp[cp['id'].isin(need)]
    ok = {}
    for m, s in zip(cp['id'], cp['smiles']):
        if '.' in s: continue
        if Chem.MolFromSmiles(s) is not None: ok[m] = s
    pd.DataFrame({'mnx': list(ok), 'smiles': list(ok.values())}).to_csv(f'{D}/compounds_smiles.csv', index=False)
    jobs, stat = [], collections.Counter()
    for i, (L, R) in rx.items():
        stat['reactions'] += 1
        ms = list(L) + list(R)
        if any(m not in ok for m in ms): stat['missing structure'] += 1; continue
        star = any('*' in ok[m] for m in ms); mx = max(list(L.values()) + list(R.values()))
        if mx > 8: stat['coefficient > 8'] += 1; continue
        pas = 2 if (star or mx > 4) else 1
        left = [m for m, c in L.items() for _ in range(c)]; right = [m for m, c in R.items() for _ in range(c)]
        rs = '.'.join(ok[m] for m in left) + '>>' + '.'.join(ok[m] for m in right)
        jobs.append(dict(rid=i, pas=pas, rsmiles=rs, left=left, right=right, flags=sorted(k for k, v in FLAGS.items() if v in src.get(i, set()))))
        stat[f'pass {pas}'] += 1
    with open(JOBS, 'w') as f:
        for j in jobs: f.write(json.dumps(j) + '\n')
    pd.Series(stat).to_csv(f'{RES}/mnx_jobs_summary.csv', header=['n'])
    print(dict(stat), flush=True)


def map_shard(shard, n):
    import importlib.util, torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2)))
    spec = importlib.util.spec_from_file_location('m05', os.path.join(ROOT, 'experiments', '05_atom_map_car.py'))
    argv, sys.argv = sys.argv, ['05_atom_map_car.py']        # the module reads sys.argv when it is imported
    m05 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m05)
    sys.argv = argv
    from rxnmapper import RXNMapper
    jobs = [json.loads(l) for k, l in enumerate(open(JOBS)) if k % n == shard]
    mapper = RXNMapper(); rows, failed, t0, B = [], 0, time.time(), 16
    for b in range(0, len(jobs), B):
        batch = jobs[b:b + B]
        try:
            res = mapper.get_attention_guided_atom_maps([j['rsmiles'] for j in batch], canonicalize_rxns=False)
        except Exception:
            res = []
            for j in batch:
                try: res.append(mapper.get_attention_guided_atom_maps([j['rsmiles']], canonicalize_rxns=False)[0])
                except Exception: res.append(None)
        for j, r in zip(batch, res):
            if not r or not r.get('mapped_rxn'): failed += 1; continue
            for rec in m05.pairs_from_mapped(r['mapped_rxn'], j['rid'], j['left'], j['right']):
                rows.append((*rec, r['confidence']))
        if (b // B) % 25 == 0:
            print(f'shard {shard}: {b + len(batch)}/{len(jobs)} {time.time() - t0:.0f}s pairs {len(rows)} failed {failed}', flush=True)
    cols = ['reaction', 'a', 'b', 'reactant', 'product', 'n_r', 'n_p', 'n_c', 'car_raw', 'car', 'confidence']
    pd.DataFrame(rows, columns=cols).to_csv(f'{RES}/mnx_pairs_shard{shard}.csv', index=False)
    print(f'shard {shard} done: {len(rows)} pair rows, {failed} failed', flush=True)


def ikey(smiles, Chem, inchi, unch):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None: return None
    try:
        return inchi.MolToInchiKey(unch.uncharge(m))[:25]
    except Exception:
        return None


def evaluate():
    sys.path.insert(0, os.path.join(ROOT, 'experiments'))
    import common as c
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    unch = rdMolStandardize.Uncharger()
    jobs = {}
    for l in open(JOBS):
        j = json.loads(l); jobs[j['rid']] = j['flags']
    gz = f'{RES}/mnx_pairs.csv.gz'
    if not os.path.exists(gz):                                  # merge the shards of the `map` step once
        pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{RES}/mnx_pairs_shard*.csv'))]).to_csv(gz, index=False)
    P = pd.read_csv(gz)
    P = P[P.car.notna() & (P.car > 0) & (P.a != P.b)]
    P['rflags'] = P.reaction.map(jobs)
    print('pair rows', len(P), 'reactions mapped', P.reaction.nunique(), 'of', len(jobs), flush=True)

    # --- compound identity: KndPad entry <- (cross-references of the entry) or (neutralized InChIKey with stereo, no protonation)
    cp = pd.read_excel(XLSX, 'Compound (KndPad)', dtype=str, usecols=['Entry', 'SMILES', 'KEGG', 'MetaNetX', 'ChEBI', 'MetaCyc', 'BiGG'])
    ids = lambda s: (json.loads(s) if isinstance(s, str) and s else [])
    xc = pd.read_csv(f'{D}/chem_xref.tsv', sep='\t', comment='#', header=None, usecols=[0, 1], names=['xref', 'mnx'], dtype=str).dropna()
    X = collections.defaultdict(set)
    for k, m in zip(xc['xref'], xc['mnx']): X[k].add(m)
    cs = pd.read_csv(f'{D}/compounds_smiles.csv', dtype=str).set_index('mnx').smiles.to_dict()
    used = set(P.a) | set(P.b)
    K = collections.defaultdict(set)
    for m in used:
        k = ikey(cs.get(m), Chem, inchi, unch)
        if k: K[k].add(m)
    node = collections.defaultdict(set)                       # mnxm -> set of KndPad entries
    kegg_cpd = set(); n_by_id = n_by_key = 0
    for _, r in cp.iterrows():
        S = set()
        for x in ids(r.ChEBI): S |= X.get(f'chebi:{x}', set())
        for x in ids(r.KEGG): S |= X.get(f'kegg.compound:{x}', set())
        for x in ids(r.MetaCyc): S |= X.get(f'metacyc.compound:{x}', set())
        for x in ids(r.BiGG): S |= X.get(f'bigg.metabolite:{x}', set())
        S |= set(ids(r.MetaNetX))
        k = ikey(r.SMILES, Chem, inchi, unch)
        if k: S |= K.get(k, set())
        for m in S & used: node[m].add(r.Entry)
        if ids(r.KEGG): kegg_cpd.add(r.Entry)
    print('MNX compounds in mapped pairs', len(used), '| matched to a KndPad entry', len(node), flush=True)

    pw = pd.read_excel(XLSX, 'Pathway (KndPad)', dtype=str)
    refs = [[x for x in p.split('-->') if x.startswith('Met')] for p in pw['KndPad Pathway']]
    kegg_refs = np.array([all(m in kegg_cpd for m in r) for r in refs])
    # MetaNetX-only graphs (a check of the identifier matching: they should resemble experiment 25, but lose compounds that cannot be matched)
    # and unions with the native KndPad graph of experiment 25 (KEGG- and Rhea-linked reactions; compounds already in the benchmark's identifiers)
    SETS = {'MNX: KEGG': ({'kegg'}, False), 'MNX: KEGG + Rhea': ({'kegg', 'rhea'}, False),
            'native KndPad: KEGG + Rhea': (None, True),
            'native + MNX KEGG, Rhea': ({'kegg', 'rhea'}, True),
            'native + MNX KEGG, Rhea, BiGG, SABIO-RK, VMH': ({'kegg', 'rhea', 'bigg', 'sabiork', 'vmh'}, True)}
    rx = pd.read_excel(XLSX, 'Reaction (KndPad)', dtype=str, usecols=['Entry', 'KEGG', 'Rhea'])
    nonempty = lambda s: s.apply(lambda x: bool(json.loads(x)) if isinstance(x, str) and x else False)
    native_rx = set(rx.Entry[nonempty(rx.KEGG) | nonempty(rx.Rhea)])
    PN = pd.concat([pd.read_csv(f) for f in (f'{RES}/kndpad_atom_mapped_pairs.csv', f'{RES}/kndpad_atom_mapped_pairs_second_pass.csv') if os.path.exists(f)])
    PN = PN[PN.reaction.isin(native_rx) & PN.car.notna() & (PN.car > 0) & (PN.a != PN.b)]
    native = {tuple(sorted((a_, b_))): v for a_, b_, v in PN.groupby(['a', 'b'], as_index=False).car.max().itertuples(index=False)}
    rows, summ = [], []
    for name, (fl, add_native) in SETS.items():
        E = dict(native) if add_native else {}
        if fl:
            d = P[P.rflags.apply(lambda f: bool(set(f) & fl))].groupby(['a', 'b'], as_index=False).car.max()
            for a, b, v in zip(d.a, d.b, d.car):
                for x in node.get(a, {a}):
                    for y in node.get(b, {b}):
                        if x != y:
                            key = tuple(sorted((x, y))); E[key] = max(E.get(key, 0), v)
        dd = pd.DataFrame([(a, b, v) for (a, b), v in E.items()], columns=['a', 'b', 'car'])
        G = c.build_graph(dd, 'car', 'default')
        emb = np.array([all(G.has_edge(a, b) for a, b in zip(r[:-1], r[1:])) for r in refs])
        r = c.reference_ranks(G, refs, k=100, n_jobs=48); r['set'] = name; r['idx'] = range(len(r)); r['embeddable'] = emb
        rows.append(r)
        for sub, mask in (('all pathways', np.ones(len(r), bool)), ('KEGG-mappable', kegg_refs), ('not KEGG-mappable', ~kegg_refs)):
            s = c.summarize(r[mask]); s.update(set=name, subset=sub, n=int(mask.sum()), nodes=G.number_of_nodes(), edges=G.number_of_edges(),
                                                ceiling=round(100 * emb[mask].mean(), 1))
            summ.append(s); print(s, flush=True)
    pd.concat(rows).to_csv(f'{RES}/mnx_ranks.csv', index=False)
    pd.DataFrame(summ).to_csv(f'{RES}/mnx_summary.csv', index=False)


def paired():
    r = pd.read_csv(f'{RES}/mnx_ranks.csv')
    cp = pd.read_excel(XLSX, 'Compound (KndPad)', dtype=str, usecols=['Entry', 'KEGG'])
    kc = {e for e, k in zip(cp.Entry, cp.KEGG) if isinstance(k, str) and k and json.loads(k)}
    pw = pd.read_excel(XLSX, 'Pathway (KndPad)', dtype=str)
    refs = [[x for x in p.split('-->') if x.startswith('Met')] for p in pw['KndPad Pathway']]
    kegg = np.array([all(m in kc for m in q) for q in refs])
    hit = lambda name, k: ((r[r['set'] == name].sort_values('idx').status == 'ok') & (r[r['set'] == name].sort_values('idx')['rank'] <= k)).values
    rng = np.random.default_rng(0)
    N, M, F = 'native KndPad: KEGG + Rhea', 'native + MNX KEGG, Rhea', 'native + MNX KEGG, Rhea, BiGG, SABIO-RK, VMH'
    out = []
    for sub, mask in (('KEGG-mappable', kegg), ('not KEGG-mappable', ~kegg)):
        for a, b in ((M, N), (F, M), (F, N)):
            for k in (1, 100):
                d = (hit(a, k).astype(float) - hit(b, k).astype(float))[mask]; n = len(d)
                bs = [d[rng.integers(0, n, n)].mean() for _ in range(2000)]
                out.append(dict(subset=sub, a=a, b=b, k=k, diff=100 * d.mean(), lo=100 * np.percentile(bs, 2.5), hi=100 * np.percentile(bs, 97.5)))
    pd.DataFrame(out).round(1).to_csv(f'{RES}/mnx_paired.csv', index=False)
    print(pd.DataFrame(out).round(1).to_string(index=False))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'download': download()
    elif mode == 'prepare': prepare()
    elif mode == 'map': map_shard(int(sys.argv[2]), int(sys.argv[3]))
    elif mode == 'evaluate': evaluate()
    elif mode == 'paired': paired()
