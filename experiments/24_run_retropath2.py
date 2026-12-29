"""RetroPath2.0 (Delepine et al. 2018) on a sample of MetaCyc-KEGG pathways.

RetroPath2.0 is a retrosynthesis tool, not a path ranker: given a target ("source") it applies reaction rules backwards,
step by step, and returns the scope of reachable compounds that connect to the "sink" (the compounds the host already
has). This script asks the question that the other methods are asked: starting from the pathway's last compound, can the
tool reach the pathway's first compound within the pathway's number of steps, and does its scope contain the reference
intermediates?
  source = the pathway's last compound (InChI from the KEGG SMILES)
  sink   = the pathway's first compound + the 209 KEGG cofactors/co-substrates of data/original/cofactors_KEGG.csv
           (RetroPath2.0 needs the side products of a step in the sink or the step is discarded)
  rules  = RetroRules rr02 'rp2_hs' retro rules (Zenodo 5828017, md5 1a8e62796b4aec249c1293ea7c2c7770), diameter 12-16
  tool   = docker image brsynth/retropath2:standalone (KNIME workflow v9), run without network access
Only pathways of 3 steps are sampled: the tool's cost grows steeply with the number of steps (a single 3-step query takes
10-40 minutes on a 64-core machine).
Usage: python experiments/24_run_retropath2.py [N=24] [WORKERS=8] [TIMEOUT_MIN=45]    (pathfinder environment, docker)
       python experiments/24_run_retropath2.py control        (a one-step positive control)
Output: results/rp2_runs.jsonl and the raw scope files in third_party/rp2_runs/q<idx>/scope.csv
"""
import os, sys, json, time, subprocess, shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
RDLogger.DisableLog('rdApp.*')

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CONTROL = len(sys.argv) > 1 and sys.argv[1] == 'control'      # one-step positive control: L-lysine -> N6-hydroxy-L-lysine
N = 1 if CONTROL else (int(sys.argv[1]) if len(sys.argv) > 1 else 24)
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
TMIN = int(sys.argv[3]) if len(sys.argv) > 3 else 45
STEPS = 1 if CONTROL else 3
IMAGE = 'brsynth/retropath2:standalone'
RULES_DIR = os.path.join(ROOT, 'third_party', 'retrorules_d12')
RUNS = os.path.join(ROOT, 'third_party', 'rp2_runs')
OUT = os.path.join(ROOT, 'results', 'rp2_control.jsonl' if CONTROL else 'rp2_runs.jsonl')
os.makedirs(RUNS, exist_ok=True)

cp = pd.read_csv(f'{ROOT}/data/compounds_final.csv', index_col=0).set_index('Entry')
cof = pd.read_csv(f'{ROOT}/data/original/cofactors_KEGG.csv')
EXTRA = ['C00001', 'C00080', 'C00011', 'C00007', 'C00014', 'C00009', 'C00013', 'C00288', 'C00027', 'C00283']


def to_inchi(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return inchi.MolToInchi(m) if m is not None else None


def compound_inchi(k):
    return to_inchi(cp.loc[k, 'SMILES']) if k in cp.index else None


sink_cof = {}
for k, smi in zip(cof.Entry, cof['Canonical SMILES']):
    i = to_inchi(smi) or compound_inchi(k)
    if i: sink_cof[k] = i
for k in EXTRA:
    i = compound_inchi(k)
    if i: sink_cof[k] = i
print('cofactor sink', len(sink_cof), flush=True)

if CONTROL:
    b = pd.DataFrame({'entry': ['control'], 'path': ['C00047,C01028'], 'steps': [1]})
else:
    b = pd.read_csv(f'{ROOT}/data/benchmarks/metacyc_kegg.csv')
perm = np.random.default_rng(0).permutation(len(b))
queries = [i for i in perm if b.steps[i] == STEPS][:N]
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)['idx'] for l in open(OUT)}


def run(idx):
    path = b.path[idx].split(',')
    S, T = path[0], path[-1]
    d = os.path.join(RUNS, f'q{idx}'); os.makedirs(d, exist_ok=True)
    iS, iT = compound_inchi(S), compound_inchi(T)
    if iS is None or iT is None:
        return dict(idx=int(idx), entry=b.entry[idx], status='no_inchi')
    pd.DataFrame({'Name': [T], 'InChI': [iT]}).to_csv(f'{d}/source.csv', index=False, quoting=1)
    sink = dict(sink_cof); sink[S] = iS
    pd.DataFrame({'Name': list(sink), 'InChI': list(sink.values())}).to_csv(f'{d}/sink.csv', index=False, quoting=1)
    name = f'rp2_q{idx}'
    cmd = ['docker', 'run', '--rm', '--name', name, '--network', 'none', '-v', f'{d}:/work', '-v', f'{RULES_DIR}:/rules:ro', IMAGE,
           'python3', '/home/tool_RetroPath2.py', '-sinkfile', '/work/sink.csv', '-sourcefile', '/work/source.csv',
           '-max_steps', str(STEPS), '-rulesfile', '/rules/rules_d12.csv', '-rulesfile_format', 'csv', '-topx', '100',
           '-dmin', '12', '-dmax', '16', '-scope_csv', '/work/scope.csv', '-timeout', str(TMIN)]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=(TMIN + 10) * 60)
        log = (p.stdout + p.stderr)[-600:]
        status = 'ok'
    except subprocess.TimeoutExpired:
        subprocess.run(['docker', 'kill', name], capture_output=True)
        log, status = '', 'killed'
    secs = time.time() - t0
    # the container runs as root: give the files back to the current user
    subprocess.run(['docker', 'run', '--rm', '--network', 'none', '-v', f'{d}:/work', IMAGE, 'chown', '-R',
                    f'{os.getuid()}:{os.getgid()}', '/work'], capture_output=True)
    sc = os.path.join(d, 'scope.csv')
    n = sum(1 for _ in open(sc)) - 1 if os.path.exists(sc) and os.path.getsize(sc) else 0
    return dict(idx=int(idx), entry=b.entry[idx], path=path, status=status, secs=round(secs), scope_rows=max(n, 0),
                solved=n > 0, log=log)


with ThreadPoolExecutor(WORKERS) as ex, open(OUT, 'a') as f:
    for r in ex.map(run, [i for i in queries if int(i) not in done]):
        f.write(json.dumps(r) + '\n'); f.flush()
        print(r['idx'], r['status'], r.get('secs'), 'scope rows', r.get('scope_rows'), flush=True)
