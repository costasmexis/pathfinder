"""Phase 2: independent benchmark from PyMiner's 2,812 MetaCyc linear pathways (S1 Table of
Song et al., PLoS ONE 17(4):e0266783, CC BY). Maps KndPad compounds to KEGG compound ids and keeps
the pathways whose every compound has a KEGG id.  Output: data/benchmarks/metacyc_kegg.csv"""
import os, sys, json, re, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
import common as c

URL = 'https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0266783.s015'
SRC = os.path.join(c.DATA, 'external', 'pyminer_S1_table.xlsx')
OUT = os.path.join(c.DATA, 'benchmarks', 'metacyc_kegg.csv')
os.makedirs(os.path.dirname(SRC), exist_ok=True); os.makedirs(os.path.dirname(OUT), exist_ok=True)
if not os.path.exists(SRC):
    urllib.request.urlretrieve(URL, SRC)

x = pd.ExcelFile(SRC)
cp = pd.read_excel(x, 'Compound (KndPad)', dtype=str)
pw = pd.read_excel(x, 'Pathway (KndPad)', dtype=str)

def kegg(v):
    try: return [k for k in json.loads(v) if re.fullmatch(r'C\d{5}', k)]
    except Exception: return []
cmap = dict(zip(cp.Entry, cp.KEGG.apply(kegg)))

nodes = set(c.load_pair_table().pipe(lambda t: pd.concat([t.a, t.b])))   # compounds with any pair
rows = []
for e, s, sc in zip(pw.Entry, pw['KndPad Pathway'], pw['Super Classes']):
    comp = [t for t in s.split('-->') if t.startswith('Met')]
    ids = [cmap.get(m, []) for m in comp]
    if not all(ids):
        continue
    path = [next((k for k in i if k in nodes), i[0]) for i in ids]
    if len(set(path)) != len(path):        # loops / repeated compounds after ID collapsing
        continue
    cls = 'biosynthesis' if sc.startswith('["Biosynthesis') else 'degradation'
    rows.append((e, cls, ','.join(path), len(path) - 1))
d = pd.DataFrame(rows, columns=['entry', 'class', 'path', 'steps']).drop_duplicates('path')
d.to_csv(OUT, index=False)
print(f'{len(pw)} MetaCyc pathways -> {len(d)} fully KEGG-mapped, loop-free, unique')
print(d['class'].value_counts().to_dict(), '| steps:', d.steps.describe()[['min', '50%', 'max']].to_dict())
