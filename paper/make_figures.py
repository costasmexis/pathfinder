"""Figures of the manuscript, drawn from ../results. Run: python make_figures.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = '../results/'
BLUE, ORANGE, GREY, DARK = '#257de0', '#f47230', '#9c9c9c', '#333333'
plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#777', 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})

# ---- Fig 2: method comparison on MetaCyc test half --------------------------------
m = pd.read_csv(R + 'method_comparison.csv')
m = m[m.benchmark == 'metacyc_test'].copy()
names = {
 'pathfinder (hybrid score, 1/CAR)': 'pathfinder (hybrid score)',
 'NICEpath + RXNMapper CAR (published code)': 'NICEpath code + RXNMapper CAR',
 'PyMiner pair set (t = 1.0), hop count (graph emulation)': 'PyMiner pair set, hop count',
 'PyMiner, real tool (t = 1.0)': 'PyMiner, real tool (t = 1.0)',
 'PyMiner, real tool (t = 0.1)': 'PyMiner, real tool (t = 0.1)',
 'FindPrimaryPairs pairs, 1/CAR': 'FindPrimaryPairs pairs, 1/CAR',
 'NICEpath (published code and table)': 'NICEpath as published',
 'KEGG main pairs, hop count': 'KEGG main pairs, hop count'}
m = m[m.method.isin(names)].copy(); m['lab'] = m.method.map(names)
m = m.sort_values('top100')
atom = {'pathfinder (hybrid score)', 'NICEpath code + RXNMapper CAR', 'PyMiner pair set, hop count',
        'PyMiner, real tool (t = 1.0)', 'PyMiner, real tool (t = 0.1)'}
fig, ax = plt.subplots(figsize=(6.4, 3.0))
y = np.arange(len(m))
cols = [BLUE if l in atom else GREY for l in m.lab]
ax.barh(y, m.top100, color=cols, height=.62)
ax.errorbar(m.top100, y, xerr=[m.top100 - m.top100_lo, m.top100_hi - m.top100], fmt='none', ecolor=DARK, lw=.8, capsize=2)
ax.scatter(m.top1, y, marker='D', s=14, color=ORANGE, zorder=3, label='top-1')
for yi, v in zip(y, m.top100): ax.text(v + 5.2, yi, f'{v:.1f}', va='center', fontsize=7, color=DARK)
ax.set_yticks(y); ax.set_yticklabels(m.lab); ax.set_xlim(0, 85)
ax.set_xlabel('Reference pathways recovered (%), MetaCyc-KEGG test half, n = 522')
ax.barh([], [], color=BLUE, label='top-100, atom-mapped pair set'); ax.barh([], [], color=GREY, label='top-100, other pair set')
ax.legend(frameon=False, loc='lower right', fontsize=7)
fig.tight_layout(); fig.savefig('figs/fig_methods.pdf'); plt.close(fig)

# ---- Fig 3: precision / coverage dial ---------------------------------------------
p = pd.read_csv(R + 'phase3_pareto.csv')
def top(df, k): return 100 * ((df.status == 'ok') & (df['rank'] <= k)).mean()
rows = []
for (tr, a), g in p.groupby(['transform', 'alpha']):
    n50 = g[g.benchmark == 'nicepath50']; mc = g[g.benchmark == 'metacyc']
    rows.append((tr, a, top(n50, 1), top(n50, 100), top(mc, 100)))
d = pd.DataFrame(rows, columns=['tr', 'a', 'n50_1', 'n50_100', 'mc_100'])
cur = {'default': (64, 25.1), 'exp': (72, 22.0)}   # curated only (REPORT section 3/4)
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for tr, c, lab in [('default', BLUE, '1/CAR'), ('exp', ORANGE, 'exponential')]:
    s = d[d.tr == tr].sort_values('a')
    ax.plot(s.mc_100, s.n50_1, '-o', color=c, ms=3.5, lw=1.2, label=lab)
    for _, r in s.iterrows():
        if r.a in (0.25, 0.5, 1.0): ax.annotate(f'{r.a:g}', (r.mc_100, r.n50_1), textcoords='offset points', xytext=(4, 3), fontsize=6.5, color=DARK)
    ax.scatter(*cur[tr][::-1], marker='s', s=26, color=c, edgecolor=DARK, zorder=4)
ax.scatter([], [], marker='s', color='w', edgecolor=DARK, label='curated pairs only')
ax.set_xlabel('MetaCyc-KEGG top-100 (%)'); ax.set_ylabel('NICEpath-50 top-1 (%)')
ax.legend(frameon=False, fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig('figs/fig_dial.pdf'); plt.close(fig)

# ---- Fig 4: beyond KEGG + butanol MDF ---------------------------------------------
b = pd.read_csv(R + 'beyond_kegg_summary.csv')
mx = pd.read_csv(R + 'mnx_summary.csv')
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={'width_ratios': [1.55, 1]})
src = [(b, 'KEGG'), (mx, 'native KndPad: KEGG + Rhea'), (mx, 'native + MNX KEGG, Rhea'),
       (mx, 'native + MNX KEGG, Rhea, BiGG, SABIO-RK, VMH'), (b, 'all')]
lab = ['KEGG-linked', '+ Rhea\n(KndPad)', '+ MetaNetX\nKEGG, Rhea', '+ BiGG, SABIO-\nRK, VMH', '+ MetaCyc-only\n(circular)']
w = .38
for i, (sub, c, t) in enumerate([('KEGG-mappable', BLUE, 'KEGG-mappable (n = 1,166)'), ('not KEGG-mappable', ORANGE, 'non-KEGG compounds (n = 1,646)')]):
    v = [d[(d.set == s_) & (d.subset == sub)].top100.iloc[0] for d, s_ in src]
    xs = np.arange(5) + (i - .5) * w
    a1.bar(xs, v, w * .92, color=c, label=t)
    for x, vv in zip(xs, v): a1.text(x, vv + 1.5, f'{vv:.0f}', ha='center', fontsize=7)
a1.set_xticks(range(5)); a1.set_xticklabels(lab, fontsize=6.3); a1.set_ylim(0, 92); a1.set_ylabel('MetaCyc top-100 (%)')
a1.legend(frameon=False, fontsize=6.8, loc='upper left'); a1.set_title('Reaction database in the graph', fontsize=8)
rt = ['Thiolase\nroute', 'Malonyl-CoA,\ndefault choice', 'Malonyl-CoA,\nATP carboxylase']
vals = [3.6, -1.7, np.array([19.1, 22.1, 17.0])]
a2.bar(0, 3.6, .55, color=GREY)
a2.bar(1, -1.7, .55, color=GREY)
a2.bar(2, 19.1, .55, color=BLUE, alpha=.0)
a2.bar(2, 22.1 - 17.0, .55, bottom=17.0, color=BLUE)
a2.plot([1.72, 2.28], [19.1, 19.1], color='white', lw=0)
for x, v, t in [(0, 3.6, '3.6'), (1, -1.7, '−1.7'), (2, 22.1, '17.0–22.1')]:
    a2.text(x, v + (1 if v > 0 else -4), t, ha='center', fontsize=7)
a2.bar(0, 3.6, .55, color=GREY); a2.axhline(0, color=DARK, lw=.6)
a2.set_xticks(range(3)); a2.set_xticklabels(rt, fontsize=7); a2.set_ylim(-6, 27)
a2.set_ylabel('MDF (kJ/mol)'); a2.set_title('Butanol from acetyl-CoA, iML1515', fontsize=8)
fig.tight_layout(); fig.savefig('figs/fig_beyond_design.pdf'); plt.close(fig)

# ---- Fig 5: classifier under splits ----------------------------------------------
c = pd.read_csv(R + 'ml_cv.csv').groupby('model').auc_main.mean()
sel = [('baseline: Tanimoto', 'Tanimoto'), ('baseline: formula Jaccard (FindPrimaryPairs-like)', 'Formula Jaccard'),
       ('baseline: MCS CAR proxy', 'MCS ratio'), ('legacy RF (fp-sum, binary main)', 'RF, summed fingerprints'),
       ('LGBM dense + ctx (binary main)', 'LightGBM, dense + context')]
fig, ax = plt.subplots(figsize=(3.4, 2.3))
v = [c[k] for k, _ in sel]; yy = np.arange(len(v))
ax.barh(yy, v, color=[GREY] * 4 + [BLUE], height=.6)
ax.scatter([0.994], [3], marker='D', s=18, color=ORANGE, zorder=3, label='RF, random split')
for y_, vv in zip(yy, v): ax.text(vv + .01, y_ - .02, f'{vv:.3f}', va='center', fontsize=7)
ax.set_yticks(yy); ax.set_yticklabels([n for _, n in sel]); ax.set_xlim(.5, 1.08); ax.set_xlabel('AUC, compound-disjoint CV')
ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(.5, 1.0))
fig.tight_layout(); fig.savefig('figs/fig_classifier.pdf'); plt.close(fig)
print('ok')

# ---- Fig 1: worked example, caffeine biosynthesis (MetaCyc PWY-5037) -----------------
import json, io
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image
comp = pd.read_csv('../data/compounds_final.csv').set_index('Entry')
var = pd.read_csv(R + 'pair_scores_variants.csv')
ids = ['C01762', 'C16352', 'C16353', 'C07480', 'C07481']
nice = ['xanthosine', '7-methylxanthosine', '7-methylxanthine', 'theobromine', 'caffeine']
ribose = Chem.MolFromSmarts('[#6]1[#8][#6]([#6][#8])[#6]([#8])[#6]1[#8]')
def depict(cid, hl=None, size=(760, 600)):
    m = Chem.MolFromSmiles(comp.loc[cid, 'SMILES'])
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    o = d.drawOptions(); o.bondLineWidth = 3; o.padding = .06; o.baseFontSize = 0.7
    if hl:
        d.DrawMolecule(m, highlightAtoms=hl, highlightBonds=[], highlightAtomColors={i: (0.62, 0.78, 0.97) for i in hl})
    else:
        d.DrawMolecule(m)
    d.FinishDrawing()
    im = Image.open(io.BytesIO(d.GetDrawingText())).convert('RGB')
    w, h = im.size
    return im.crop((6, 6, w - 6, h - 6))
def edge(a, b):
    for x, y in [(a, b), (b, a)]:
        s = var[(var.a == x) & (var.b == y)]
        if len(s): return s.iloc[0]
fig = plt.figure(figsize=(7.2, 2.5))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off'); ax.set_xlim(0, 5); ax.set_ylim(0, 1)
for i, (cid, n) in enumerate(zip(ids, nice)):
    hl = None
    if cid == 'C16352':
        m = Chem.MolFromSmiles(comp.loc[cid, 'SMILES']); rib = set(m.GetSubstructMatch(ribose))
        hl = [a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in rib]
    img = depict(cid, hl)
    ax.imshow(img, extent=(i + .04, i + .86, .30, .93), aspect='auto', zorder=1, interpolation='nearest')
    ax.text(i + .5, .27, n, ha='center', va='top', fontsize=8, color=DARK)
for i in range(4):
    s = edge(ids[i], ids[i + 1]); known = bool(s['known']); v = s['known_only'] if known else s['map']
    ax.annotate('', xy=(i + 1.04, .62), xytext=(i + .88, .62), arrowprops=dict(arrowstyle='-|>', color=DARK, lw=1.3), zorder=3)
    col = BLUE if known else ORANGE
    ax.text(i + .96, .985, f'CAR {v:.2f}', ha='center', va='top', fontsize=7.5, color=col, fontweight='bold')
    ax.text(i + .96, .915, 'curated' if known else 'atom-mapped', ha='center', va='top', fontsize=6.5, color=col)
ax.text(1.5, .03, '21 heavy atoms $\\rightarrow$ 12 conserved:  CAR$_r$ = 12/21,  CAR$_p$ = 12/12,  CAR = 0.449', ha='center', fontsize=7.2, color=DARK)
ax.set_xlim(0, 5); ax.set_ylim(0, 1); fig.savefig('figs/fig_example.png', dpi=300); plt.close(fig)

# ---- Fig 3: fate of the reference pathways in the graph ------------------------------
bm = pd.read_csv('../data/benchmarks/metacyc_kegg.csv')
rk = pd.read_csv(R + 'phase3_ranks.csv')
def fate(variant):
    col = {'known_only': 'known_only', 'hybrid': 'hybrid'}[variant]
    ok = var[col].notna() & (var[col] > 0)
    E = set(); N = set()
    for a, b in zip(var.a[ok], var.b[ok]): E.add((a, b)); E.add((b, a)); N.add(a); N.add(b)
    r = rk[(rk.benchmark == 'metacyc') & (rk['transform'] == 'default') & (rk['variant'] == variant)].set_index('idx')
    out = dict(top1=0, top10=0, top100=0, beyondK=0, edge=0, node=0)
    for i, row in bm.iterrows():
        p = row.path.split(',')
        if r.loc[i, 'status'] == 'ok':
            k = r.loc[i, 'rank']; out['top1' if k <= 1 else 'top10' if k <= 10 else 'top100'] += 1
        elif any(x not in N for x in p): out['node'] += 1
        elif any((a, b) not in E for a, b in zip(p[:-1], p[1:])): out['edge'] += 1
        else: out['beyondK'] += 1
    return {k: 100 * v / len(bm) for k, v in out.items()}
F = {v: fate(v) for v in ['known_only', 'hybrid']}
print({k: {a: round(b, 1) for a, b in v.items()} for k, v in F.items()})
cats = [('top1', 'rank 1', BLUE), ('top10', 'rank 2-10', '#6aabf1'), ('top100', 'rank 11-100', '#cce3fd'),
        ('beyondK', 'in graph, beyond K = 100', '#d9d9d9'), ('edge', 'an edge is missing', ORANGE), ('node', 'a compound has no scored pair', '#a63a00')]
fig, ax = plt.subplots(figsize=(6.4, 1.9))
for yi, (v, lab) in enumerate([('hybrid', 'Hybrid score'), ('known_only', 'Curated pairs only')]):
    left = 0
    for key, name, c in cats:
        w = F[v][key]; ax.barh(yi, w, left=left, color=c, height=.6, edgecolor='white', linewidth=1.2, label=name if yi == 0 else None)
        if w > 4.5: ax.text(left + w / 2, yi, f'{w:.0f}', ha='center', va='center', fontsize=7.5, color='white' if c in (BLUE, ORANGE, '#a63a00') else DARK)
        left += w
ax.set_yticks([0, 1]); ax.set_yticklabels(['Hybrid score', 'Curated pairs only']); ax.set_xlim(0, 100)
ax.set_xlabel('Reference pathways, MetaCyc-KEGG ($n$ = 1,044) (%)')
ax.legend(frameon=False, ncol=3, fontsize=6.8, loc='lower center', bbox_to_anchor=(.45, 1.0), handlelength=1.1)
fig.tight_layout(); fig.savefig('figs/fig_fate.pdf'); plt.close(fig)
print('ok2')
