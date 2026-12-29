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
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={'width_ratios': [1.15, 1]})
sets = ['KEGG', 'KEGG+Rhea', 'all']
lab = ['KEGG-linked', '+ Rhea', '+ MetaCyc-only\n(circular)']
w = .36
for i, (sub, c, t) in enumerate([('KEGG-mappable', BLUE, 'KEGG-mappable (n = 1,166)'), ('not KEGG-mappable', ORANGE, 'non-KEGG compounds (n = 1,646)')]):
    v = [b[(b.set == s) & (b.subset == sub)].top100.iloc[0] for s in sets]
    xs = np.arange(3) + (i - .5) * w
    a1.bar(xs, v, w * .92, color=c, label=t)
    for x, vv in zip(xs, v): a1.text(x, vv + 1.5, f'{vv:.0f}', ha='center', fontsize=7)
a1.set_xticks(range(3)); a1.set_xticklabels(lab); a1.set_ylim(0, 92); a1.set_ylabel('MetaCyc top-100 (%)')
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
