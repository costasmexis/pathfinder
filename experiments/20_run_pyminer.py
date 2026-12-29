"""Run the real PyMiner (Song et al. 2022, github.com/CC-SXF/PyMiner, MIT licence) on the benchmark pathways.

Run in the `pf-pyminer` environment (python 3.10; pip install rdkit openpyxl psutil cobra PyQt5 "numpy<2"):
    ~/miniconda3/envs/pf-pyminer/bin/python experiments/20_run_pyminer.py BENCH THRESHOLD [WORKERS] [LIMIT]

For every reference pathway (s, ..., t) PyMiner searches s -> t with maxlength = number of steps of the reference
(KEGG network, no host organism, no flux / thermodynamic filters), i.e. the tool's exhaustive breadth-first
enumeration on its own substrate-product pairs (`data/original/KEGG_Pathway_Search_Ori.xlsx`, PyMiner Suppl.).
It returns ALL pathways up to that length, so the outcome is (found?, size of the returned list, position of the
reference in the returned order). Expected rank under random tie-breaking = n_shorter + (n_equal + 1) / 2.

Isolation: PyMiner's `preparation()` deletes `results/*` in its working directory and writes pickles to `temp/`, so every
worker runs in its own scratch copy (third_party/pyminer_runs/w<i>), built from the cloned repo WITHOUT its pickled
caches (they are regenerated from the xlsx). The only change to PyMiner's code is its hard-coded memory guard
(`mempercent = 85, memgb = 16` -> 92 / 110): on a machine that already uses more than 16 GB the tool returns
"pathway doesn't exist" for every query.
Output: results/pyminer_runs_<bench>_<threshold>.jsonl
"""
import os, sys, json, time, shutil, signal, resource, re
from multiprocessing import Pool
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

BENCH = sys.argv[1]; THR = float(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
MAXTIME, MAXNUMBER = 120, 200000
SRC = os.path.join(ROOT, 'third_party', 'PyMiner', 'sourcecode')
RUNS = os.path.join(ROOT, 'third_party', 'pyminer_runs')
OUT = os.path.join(ROOT, 'results', f'pyminer_runs_{BENCH}_{THR}.jsonl')


def prepare(i):
    w = os.path.join(RUNS, f'w{i}')
    if not os.path.exists(os.path.join(w, 'sourcecode', 'pathwaysearch')):
        os.makedirs(os.path.join(w, 'sourcecode', 'temp')); os.makedirs(os.path.join(w, 'sourcecode', 'results'))
        os.makedirs(os.path.join(w, 'sourcedata'))
        shutil.copytree(os.path.join(SRC, 'pathwaysearch'), os.path.join(w, 'sourcecode', 'pathwaysearch'))
        shutil.copytree(os.path.join(SRC, 'datas'), os.path.join(w, 'sourcecode', 'datas'))
        shutil.copy(os.path.join(ROOT, 'data', 'original', 'KEGG_Pathway_Search_Ori.xlsx'), os.path.join(w, 'sourcedata'))
        for f in ('pwbfs_naive.py', 'pwdfs_naive.py'):
            p = os.path.join(w, 'sourcecode', 'pathwaysearch', f)
            s = open(p).read().replace('mempercent = 85', 'mempercent = 92').replace('memgb = 16', 'memgb = 110')
            open(p, 'w').write(s)
    return os.path.join(w, 'sourcecode')


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def worker(args):
    wid, tasks = args
    wd = prepare(wid)
    os.chdir(wd); sys.path.insert(0, wd)
    resource.setrlimit(resource.RLIMIT_AS, (24 * 2**30, 24 * 2**30))
    import warnings; warnings.filterwarnings('ignore')
    from pathwaysearch.pathwaysearch import PathwaySearch
    ps = PathwaySearch()
    msgs = []
    ps.ps_prompts_signal.connect(lambda s: msgs.append(s))
    signal.signal(signal.SIGALRM, _alarm)
    out = []
    for idx, ref in tasks:
        msgs.clear(); t0 = time.time(); rec = dict(idx=idx, length=len(ref) - 1, thr=THR)
        try:
            signal.alarm(MAXTIME + 600)
            res = ps.searchPathway({ref[0]}, ref[-1], organism='', dataBase='KEGG', maxlength=len(ref) - 1, maxtime=MAXTIME,
                                   maxnumber=MAXNUMBER, diffThreshold=THR, methods='bfs_naive', isTotal=True, isShortest=False,
                                   isRetro=True, isSmart=True, isInfeasible=False, isTransfer=False, isAerobic=True, isFlux=False,
                                   isUpdate=False, resource_file='../sourcedata/KEGG_Ori_Cleaned_Half.xlsx',
                                   general_cofactors_file='./datas/KEGG_General_Cofactors.xlsx',
                                   metabolic_network_file='../sourcedata/KEGG_Pathway_Search_Ori.xlsx',
                                   atom_mapping_file_location='../KEGGAAMBCsRCsFiles_Ori_Half/',
                                   org_model_location='../sourcedata/models/', isDebug=False)
            signal.alarm(0)
            seqs = [tuple(re.findall(r'C\d{5}', str(p[8]))) for p in res[0]]   # 'C1-->R1-->C2-->R2-->C3' -> compounds
            uniq = list(dict.fromkeys(seqs))
            rt = tuple(ref)
            rec.update(returned=len(res[0]), unique_paths=len(uniq))
            if rt in uniq:
                shorter = sum(len(u) < len(rt) for u in uniq); equal = sum(len(u) == len(rt) for u in uniq)
                rec.update(found=True, pos=uniq.index(rt) + 1, n_shorter=shorter, n_equal=equal, exp_rank=shorter + (equal + 1) / 2)
            else:
                rec.update(found=False)
            rec['msgs'] = [m[:120] for m in msgs if 'Time' in m or 'limit' in m.lower() or 'total number' in m]
        except Timeout:
            rec.update(found=False, error='timeout')
        except MemoryError:
            rec.update(found=False, error='oom')
        except Exception as e:
            signal.alarm(0)
            rec.update(found=False, error=type(e).__name__ + ':' + str(e)[:80])
        rec['secs'] = round(time.time() - t0, 1)
        out.append(rec)
        with open(OUT + f'.w{wid}', 'a') as f:
            f.write(json.dumps(rec) + '\n')
    return out


if __name__ == '__main__':
    import pandas as pd
    D = os.path.join(ROOT, 'data')
    if BENCH == 'nicepath50':
        bench = [x.replace(' ', '').split(',') for x in pd.read_csv(os.path.join(D, 'original', 'test_cases.csv')).iloc[:, 0]]
    elif BENCH == 'pyminer18':
        bench = [l.strip().split(',') for l in open(os.path.join(D, 'original', 'pyminer_validation_set.csv')) if l.strip()]
    else:
        bench = [p.split(',') for p in pd.read_csv(os.path.join(D, 'benchmarks', 'metacyc_kegg.csv')).path]
    tasks = list(enumerate(bench))
    if LIMIT: tasks = tasks[:LIMIT]
    chunks = [(i, tasks[i::WORKERS]) for i in range(WORKERS)]
    for i in range(WORKERS):
        try: os.remove(OUT + f'.w{i}')
        except FileNotFoundError: pass
    t0 = time.time()
    with Pool(WORKERS) as pool:
        res = pool.map(worker, chunks, chunksize=1)
    rows = sorted([r for sub in res for r in sub], key=lambda r: r['idx'])
    with open(OUT, 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    for i in range(WORKERS):
        try: os.remove(OUT + f'.w{i}')
        except FileNotFoundError: pass
    n = len(rows); fnd = sum(r['found'] for r in rows)
    print(f'{BENCH} thr {THR}: found {fnd}/{n} = {100*fnd/n:.1f}%  time {time.time()-t0:.0f}s')
