# pathfinder

**Graph-based pathway search over KEGG, coupled to thermodynamics and genome-scale models.**

Given a source and a target metabolite (for example acetyl-CoA and 1-butanol), pathfinder

1. searches a graph of KEGG compounds for ranked candidate routes, using edge weights that measure how much of a molecule is carried through each reaction (an atom-conservation score);
2. extends that score from the ~34% of KEGG compound pairs for which it has been curated to every pair, using atom mapping and machine learning;
3. selects, for each step, a KEGG reaction that a chosen host organism can run, with a direction;
4. checks every route's thermodynamic feasibility (max-min driving force) and its yield in the host's genome-scale metabolic model (flux balance analysis).

This document is self-contained: it explains the problem, the method, the evaluation, all results, and how to run and reproduce everything.

## Contents

1. [Background](#1-background)
2. [Results at a glance](#2-results-at-a-glance)
3. [Method](#3-method)
4. [Evaluation design](#4-evaluation-design)
5. [Results in detail](#5-results-in-detail)
6. [Quick start](#6-quick-start)
7. [Reproducing the experiments](#7-reproducing-the-experiments)
8. [Limitations](#8-limitations)
9. [Repository layout](#9-repository-layout)
10. [Data provenance and references](#10-data-provenance-and-references)

**Glossary.** *KEGG*: a database of metabolic reactions and compounds. *Pair*: a (substrate, product) pair of one KEGG reaction. *CAR* (conserved atom ratio): the fraction of a pair's atoms that are carried from substrate to product, computed from an atom-to-atom mapping of the reaction (Hafner & Hatzimanikatis 2021). *Main pair*: a pair that carries most of the molecule's skeleton (as opposed to a pair such as a substrate and a released phosphate). *K shortest paths*: the K lowest-weight simple paths between two nodes. *top-k*: share of reference pathways found at rank ≤ k among the K shortest paths. *MDF* (max-min driving force): the largest thermodynamic driving force that every step of a pathway can simultaneously keep within allowed metabolite concentrations; a pathway is feasible if MDF > 0. *FBA*: flux balance analysis, a linear program that gives the best steady-state flux through a genome-scale model.

---

## 1. Background

Finding a biochemical route between two metabolites is a path-finding problem on a graph whose nodes are compounds and whose edges are reactions. A plain shortest path is useless: it runs through hub metabolites (water, ATP, NAD⁺, CoA) that are in hundreds of reactions but carry no part of the target molecule. Pathway tools therefore weight or delete edges so that only *main* substrate–product pairs, those that conserve the molecular skeleton, are used.

Two ways to identify main pairs exist, and each has a limit:

- **KEGG's curated "main" RPAIR labels.** Curation stopped in 2016, so they cover only part of KEGG, and real pathways sometimes use pairs KEGG labels "not main": 30 of the 285 edges (10.5%) in the 50 reference pathways used below.
- **A continuous score, CAR** (NICEpath, Hafner & Hatzimanikatis 2021): `CAR = [(CARr + CARp)/2] · (1 − |CARr − CARp|)`, turned into an edge distance (`1/CAR`, `√(1/CAR)` or `e^(1/CAR)/e`). It needs an atom-to-atom mapping of each reaction, which exists in NICEpath's table for only **10,740 of the 31,440** unordered KEGG pairs.

pathfinder keeps the soft CAR weighting, fills in the missing pair scores (atom mapping, then a learned model), and connects the resulting search to host feasibility, thermodynamics and yield. A case study designs routes to 1-butanol in *E. coli*.

---

## 2. Results at a glance

| Question | Finding |
|---|---|
| Does a hard main/not-main filter lose pathways? | Yes. On 50 reference pathways, deleting non-main pairs gives top-1 = 60%; soft CAR weights on the same pairs give 64–72%. A filter that adds pairs predicted "main" by a fingerprint Random Forest gives 42%. |
| Is the search itself sound? | Yes. With NICEpath's own pair scores and its exponential distance, top-1/3/5/10/100 = 72/84/88/88/92%, within 2 points of NICEpath's published 74/86/90/92/94. |
| Does the extended pair score help? | On an independent benchmark of 1,044 MetaCyc pathways, curated pairs recover **25%** of reference pathways within the 100 shortest paths; the extended score recovers **66%** (held-out half, 95% CI 62–70), and top-1 rises from 11% to 24%. |
| What does it cost? | On the 50 central-metabolism pathways (where all reference edges are already curated), top-1 falls from 64–72% to 40–54%, depending on how much the extended scores are trusted. This is a tunable dial (section 5.4). |
| Is a learned pair score honest? | Under compound-disjoint cross-validation a LightGBM main-pair classifier reaches AUC 0.939; a fingerprint Random Forest evaluated the same way reaches 0.882, and 0.994 under a random split, which shows that random-split numbers are inflated by duplicate pairs and shared compounds. |
| Does it work end to end? | For 12 butanol source metabolites, a host-feasible pathway exists in iML1515 for all 12 (11 also thermodynamically feasible) and for 8/12 in the small `e_coli_core` model. The experimentally validated route (thiolase, hbd, crt, ter, adhE2) ranks 7th–11th and its MDF is 3.6 kJ/mol, bottlenecked at thiolase. |
| Does FBA rank pathways? | No. Every feasible butanol pathway reaches the stoichiometric maximum, 1 mol/mol glucose = 0.41 g/g, so FBA only confirms host feasibility; MDF, step count and heterologous enzymes separate pathways. |
| What is *not* shown? | Superiority over NICEpath on NICEpath's own benchmark; a yield advantage of one pathway over another; anything about chemistry outside KEGG. |

---

## 3. Method

```
KEGG reactions ─► substrate–product pairs ─► pair score in [0,1] ─► edge distance
                                                                          │
source, target ───────────────────────────► K shortest paths (Yen) ◄──────┘
                                                      │
                          cofactors excluded as intermediate nodes; rank by distance
                                                      │
                     per step: a KEGG reaction the host can run, with a direction
                                                      │
              ΔG'° per step + max-min driving force   and   FBA yield in the host model
```

### 3.1 Graph

Nodes are KEGG compounds (8,591), edges are scored pairs (30,026 before cofactor removal). Every pair keeps an edge; its distance comes from its score (`Graph.set_edge_scores`), with the three NICEpath transforms available: `default` = 1/CAR, `sqrt` = √(1/CAR), `exp` = e^(1/CAR)/e. A floor of 0.004 on the score bounds the distance. The graph keeps an index from each pair to the KEGG reactions that contain it. Cofactors (CoA, ATP, NAD⁺ …; 209 compounds in `data/original/cofactors_KEGG.csv`) are removed as intermediate nodes when searching for application pathways; they may still appear in reactions. Without this rule the search "teleports" through CoA (for example 2-oxoglutarate → CoA → butanal) and returns paths that use one reaction forward and then backward.

### 3.2 Pair score

Each pair gets a CAR-like score from the first source that applies:

1. **Curated CAR** from NICEpath's Supplementary Table S2 (10,740 pairs).
2. **Atom-mapped CAR.** Every KEGG reaction is atom-mapped with RXNMapper and CAR is computed per reactant–product pair. 8,955 of 10,745 reactions can be mapped (the rest contain generic `*` groups or coefficients above 4). On the 7,996 pairs that also have curated CAR, the mapped value agrees at Spearman 0.949 (MAE 0.027). Mapping gives a CAR > 0 for 8,231 of the 20,700 pairs without a curated value.
3. **Learned CAR** (LightGBM regression) for the remaining pairs. Features per pair: heavy-atom counts and their ratio, formula-based Jaccard and CAR proxies, the maximum-common-substructure ratio (RDKit `rdFMCS`), Tanimoto similarity, flags for cofactors, generic groups and polymers, and *reaction-context* features (is this the mutual-best match among the reaction's substrates and products, as in PyMiner). Fingerprint-sum features were tested and add nothing once these are present.

This combination is the **hybrid** score. A parameter α multiplies the scores of pairs that are not curated: α = 1 trusts them fully, smaller α prefers curated pairs (section 5.4).

The learned model is always evaluated **compound-disjoint** (`experiments/07_ml_cv.py`): a pair is a test pair of a fold only if *both* compounds are in that fold, and a training pair only if *neither* is; 5 folds × 3 seeds. Two properties of the labelled data make other splits misleading: the 21,071 labelled rows are only 9,326 unique unordered pairs (55.7% duplicates), and compounds recur across pairs.

### 3.3 Search

K shortest simple paths (Yen's algorithm, K = 100 in the experiments) on the edge distances. When building pathways for a host (`Graph.constrained_shortest_path`), paths in which one reaction would serve two different steps are discarded, and an optional re-ranking by summed SMILES dissimilarity (1 − Tanimoto) is available. The benchmark scripts rank the plain K shortest paths by the primary distance, as NICEpath does.

### 3.4 Reaction selection and host integration

For each step of a path (consecutive compounds *a*, *b*) the candidate KEGG reactions are those whose reaction pairs include (*a*, *b*). `Pathway.select_reactions` tries **all** candidates per step. A candidate is accepted if its direction can be chosen so that every substrate is available, where *available* means a metabolite of the host model (matched through KEGG annotation, cytosol only) or a product of an earlier step. The chosen direction (along the pathway flow) is stored; an infeasible step raises an error. `Pathway.find_feasible_pathway` walks the ranked paths until one is feasible. Host models: BiGG `e_coli_core` (95 reactions; 42 with a KEGG annotation) and iML1515 (2,712 reactions).

### 3.5 Thermodynamics

`experiments/09_thermo_mdf.py` uses eQuilibrator 3 (component contribution, run offline) for each step's standard transformed Gibbs energy ΔG'° at pH 7.4, ionic strength 0.25 M, pMg 3, 298 K, then solves the max-min driving force LP of Noor et al. (2014): maximise B subject to −ΔG'ⱼ ≥ B for all steps, with metabolite concentrations between 1 µM and 10 mM. Because free concentrations let the optimiser pick extreme cofactor ratios, physiological ratio limits are applied (NADH/NAD⁺ 0.02–1, NADPH/NADP⁺ 1–60, ATP/ADP 1–10, acetyl-CoA/CoA 0.1–10); the MDF without them is stored alongside.

### 3.6 Yield

`experiments/12_yield_fba.py` adds an oriented pathway to the host model as irreversible reactions plus a product demand, and maximises the product flux at a fixed glucose uptake (10 mmol/gDW/h). Yields are reported as mol/mol, C-mol/C-mol and g/g, aerobic and anaerobic, with and without growth forced to ≥ 10% of the wild-type optimum.

---

## 4. Evaluation design

**Protocol (NICEpath's).** For each reference pathway, take the K = 100 shortest paths between its first and last compound; the pathway counts as found at the rank where its ordered compound list matches exactly. Report top-1/3/5/10/100, the median rank, and the number not found within K.

| Benchmark | n | Origin | Independent of NICEpath? |
|---|---|---|---|
| **NICEpath-50** | 50 | NICEpath Suppl. Table S3: 50 KEGG reference pathways, mostly central metabolism | **No**: its test set, and its curated CAR values |
| **MetaCyc-KEGG** | 1,044 | PyMiner's 2,812 MetaCyc linear pathways, kept when every compound maps to a KEGG ID, loop-free, unique (666 biosynthesis, 378 degradation, 3–12 steps) | Yes |
| **PyMiner-18** | 18 | PyMiner's experimentally verified pathways (2 of its 20 could not be mapped) | Yes |

A **ceiling** per graph is the share of reference pathways whose every edge exists in it. The curated-pairs-only graph has a ceiling of 27.8% on MetaCyc-KEGG and 11.1% on PyMiner-18; the graph with all scored pairs has 80.9% and 50%. Coverage, not scoring, therefore bounds what curated pairs alone can recover.

**Selection and splits.** The score variant was chosen on a *dev half* of MetaCyc-KEGG (522 pathways, seed 0) by mean reciprocal rank and reported on the other half (522, "test"). NICEpath-50 and PyMiner-18 were never used for selection. Intervals are bootstrap 95% over pathways.

---

## 5. Results in detail

### 5.1 Hard filter versus soft weights (NICEpath-50, top-1/3/5/10/100 in %)

| Configuration | top-1 | 3 | 5 | 10 | 100 | not found |
|---|---|---|---|---|---|---|
| *Hard filter, edge weight = relative molecular-weight difference* | | | | | | |
| KEGG "main" pairs only | 60 | 78 | 78 | 78 | 78 | 11 |
| + pairs predicted "main" by a fingerprint-sum Random Forest | 42 | 58 | 64 | 70 | 72 | 14 |
| No filter (all pairs) | 36 | 64 | 70 | 76 | 78 | 11 |
| *Soft weights, curated pairs only* | | | | | | |
| `1/CAR` | 64 | 80 | 86 | 86 | 90 | 5 |
| `√(1/CAR)` | 54 | 74 | 74 | 80 | 84 | 8 |
| `e^(1/CAR)/e` | 72 | 84 | 88 | 88 | 92 | 4 |
| *NICEpath, published (its own code, exponential)* | 74 | 86 | 90 | 92 | 94 | – |
| *Soft weights, hybrid score (curated + atom-mapped + learned)* | | | | | | |
| `1/CAR`, α = 1 | 40 | 70 | 78 | 82 | 88 | 6 |
| `1/CAR`, α = 1, cofactor nodes removed | 40 | 74 | 80 | 84 | 92 | 4 |
| `1/CAR`, α = 0.5 | 54 | 78 | 84 | 86 | 90 | – |

Curated pairs with the exponential distance reproduce NICEpath within 2 points, which validates the search implementation. A hard filter loses pathways because 30 of the 285 reference edges are non-main pairs; the learned classifier removed none of them but added distractor edges. On this benchmark every reference edge is already a curated pair, so extended scores can only add distractors, hence the drop in top-1 for the hybrid. Re-ranking the 100 paths by SMILES dissimilarity changes the hard-filter top-1 to 62 / 46 / 42 (curated / + RF / all pairs).

### 5.2 The learned pair score (compound-disjoint CV, 5 folds × 3 seeds)

| Model | AUC (main) | MCC | Spearman (CAR) |
|---|---|---|---|
| Tanimoto similarity | 0.753 | – | – |
| Formula Jaccard (FindPrimaryPairs-like) | 0.785 | – | – |
| MCS-ratio CAR proxy | 0.795 | – | 0.834 |
| Random Forest on summed fingerprints | 0.882 | 0.567 | – |
| **LightGBM, dense + reaction-context features, binary** | **0.939** (sd 0.031) | **0.784** | – |
| LightGBM, dense + reaction-context features, CAR regression | 0.844 | – | 0.942 (MAE 0.042) |

The same Random Forest scores AUC 0.994 under a random split and 0.900 when grouped by pair, which is the inflation mentioned above. The learned model and the atom mapper agree on pairs without a curated CAR (Spearman 0.953, against 0.949 on curated pairs), so no domain shift between curated and uncurated pairs is detectable.

### 5.3 Which pair scores to use (MetaCyc-KEGG test half, n = 522; NICEpath-50; PyMiner-18)

| Score (distance) | MetaCyc top-1 / 10 / 100 | NICEpath-50 top-1 / 10 / 100 | PyMiner-18 top-1 / 100 |
|---|---|---|---|
| Curated only (`1/CAR`) | 10.9 / 22.8 / 25.1 | 64 / 86 / 90 | 11.1 / 11.1 |
| Curated only (exp) | 10.9 / 20.7 / 22.0 | 72 / 88 / 92 | 11.1 / 11.1 |
| Learned classifier only (exp) | 19.3 / 46.7 / 55.2 | 34 / 72 / 80 | 38.9 / 44.4 |
| Atom-mapped only (exp) | 20.1 / 50.0 / 56.5 | 50 / 84 / 92 | 16.7 / 27.8 |
| Hybrid (exp) | 20.5 / 50.6 / 57.1 | 50 / 84 / 90 | 38.9 / 50.0 |
| **Hybrid (`1/CAR`), selected on the dev half** | **23.8 / 57.5 / 66.3** | 40 / 82 / 88 | 38.9 / 50.0 |

Selected hybrid, test half: top-1 23.8 (20.1–27.6), top-10 57.5 (53.1–61.7), top-100 66.3 (62.5–70.1). An unweighted shortest path on all pairs (hop count) gives 0.7 / 8.7 / 28.1 on the full MetaCyc set, so the weights, not the graph alone, do the work. The 50- and 18-pathway sets are too small to separate variants (confidence half-widths ±12–25 points); only MetaCyc-KEGG can.

### 5.4 The precision / coverage dial

Scores of uncurated pairs are multiplied by α. Whole benchmark sets, K = 100:

| Distance | α | NICEpath-50 top-1 / 10 / 100 | MetaCyc top-1 / 10 / 100 | PyMiner-18 top-1 / 100 |
|---|---|---|---|---|
| `1/CAR` | 0.25 | 64 / 86 / 90 | 21.1 / 44.5 / 52.5 | 27.8 / 44.4 |
| `1/CAR` | 0.40 | 60 / 86 / 90 | 22.8 / 50.2 / 58.7 | 44.4 / 50.0 |
| `1/CAR` | 0.50 | 54 / 86 / 90 | 23.2 / 52.7 / 61.6 | 44.4 / 50.0 |
| `1/CAR` | 0.75 | 48 / 82 / 88 | 22.0 / 56.5 / 65.0 | 38.9 / 50.0 |
| `1/CAR` | 1.00 | 40 / 82 / 88 | 22.8 / 56.7 / 65.7 | 38.9 / 50.0 |
| exp | 0.50 | 70 / 88 / 92 | 21.5 / 43.3 / 47.3 | 38.9 / 38.9 |
| exp | 1.00 | 50 / 84 / 90 | 20.6 / 51.0 / 57.5 | 38.9 / 50.0 |
| *Curated only (`1/CAR`)* | – | 64 / 86 / 90 | 11.5 / 22.8 / 25.1 | 11.1 / 11.1 |

With `1/CAR` and α = 0.4–0.5, NICEpath-50 top-10/top-100 stay at the curated-only 86/90, top-1 loses 4–10 points (inside the confidence interval), and MetaCyc top-100 is 2.3–2.5 times the curated-only value. α was not tuned on held-out data; the grid is reported in full (`results/phase3_pareto.csv`).

**Cofactor nodes.** Excluding cofactors as intermediates never hurt and helped on two sets (hybrid, `1/CAR`): NICEpath-50 top-100 88 → 92; MetaCyc-KEGG top-1/10/100 22.8/56.7/65.7 → 23.9/59.3/67.7; PyMiner-18 unchanged. The rule was motivated by the butanol study and applied to all benchmarks afterwards, not tuned on them.

### 5.5 Butanol case study (1-butanol in *E. coli*)

Setup: 12 source metabolites (acetaldehyde, acetyl-CoA, phosphoenolpyruvate, pyruvate, (R)- and (S)-malate, fumarate, succinate, oxaloacetate, succinyl-CoA, dihydroxyacetone phosphate, citrate; `SOURCES` in `experiments/08_butanol_pathways.py`), hybrid `1/CAR` scores, cofactor nodes removed, K = 100 candidates, the first 5 host-feasible pathways kept per source and host.

| | `e_coli_core` | iML1515 |
|---|---|---|
| Sources with ≥ 1 host-feasible pathway | 8/12 | **12/12** |
| … with MDF > 0 and flux through the pathway | 7/12 | **11/12** |
| Pathways kept / with MDF > 0 | 30 / 26 | 45 / 38 |

The first host-feasible pathway sits at a median rank of ~12 of the K candidates. The top-ranked candidate is often infeasible because a step needs a co-reactant the host lacks (propanoyl-CoA, 2-methylmalate…) or because the source is not a host metabolite, which is why the ranked, host-aware search matters.

**The validated route.** Shen et al. 2011 (thiolase *thl*, 3-hydroxybutyryl-CoA dehydrogenase *hbd*, crotonase *crt*, trans-enoyl-CoA reductase *ter*, aldehyde/alcohol dehydrogenase *adhE2*): acetyl-CoA → acetoacetyl-CoA → (S)-3-hydroxybutanoyl-CoA → crotonoyl-CoA → butanoyl-CoA → butanal → 1-butanol. All six edges are in the graph. Its rank among the K = 100 shortest paths from acetyl-CoA is 29 with cofactor nodes in the graph, **11** with them removed, and **7** with α = 0.5 (from pyruvate: 97, 48, 28). Its MDF is **3.6 kJ/mol**, limited by thiolase (ΔG'° +25.0 ± 0.9 kJ/mol) and crotonase (+3.3), consistent with the known thermodynamic barrier of this route; hbd (−14.4) and ter (−51.2) pull it forward. Shorter, higher-CAR routes outrank it, such as an acetyl-CoA / 4-hydroxybutyrate CoA-transferase route (MDF 31 kJ/mol), which needs a 4-hydroxybutyrate pool that the cell must supply; FBA shows iML1515 can.

**Yield.** Every kept pathway that carries flux reaches 1.00 mol/mol = 0.411 g/g = 66.7% carbon yield, aerobic and anaerobic, which equals the theoretical maximum of Shen et al. (0.41 g/g, of which they reached 88%). With growth forced to ≥ 10% of the wild-type optimum: 0.98–0.99 mol/mol anaerobic and 0.93–0.94 aerobic in iML1515. In `e_coli_core`, two sources (succinate, succinyl-CoA) reach only 0.81 mol/mol. A single yield for all pathways means FBA is a feasibility check here, not a ranking criterion.

---

## 6. Quick start

```bash
git clone https://github.com/costasmexis/pathfinder.git && cd pathfinder
conda create -n pathfinder python=3.10 && conda activate pathfinder
pip install -r requirements.txt
```

Find a host-feasible route from acetyl-CoA to 1-butanol in iML1515 (run from the repository root; `data/external/iML1515.json` is included):

```python
import sys; sys.path.insert(0, '.')
import pandas as pd, cobra
from data import Data
from graph import Graph
from pathway import Pathway
from microorganism import Microorganism
from utils import create_compound, create_reaction

# KEGG compounds, reactions and substrate-product pairs
cpds  = pd.read_csv('data/compounds_final.csv', index_col=0)
rxns  = pd.read_csv('data/reactions_final.csv', index_col=0)
pairs = pd.read_csv('data/pairs_final_RPAIRS_pred.csv', index_col=0)
cofactors = pd.read_csv('data/original/cofactors_KEGG.csv')
data = create_reaction(create_compound(Data(), cpds, cofactors), rxns)

# Soft-weighted graph: every pair stays, its distance comes from the pair score
sc = pd.read_csv('results/pair_scores_final.csv')      # a, b, score (hybrid), transform
source, target = 'C00024', 'C06142'                    # acetyl-CoA -> 1-butanol
graph = Graph(pairs, length=100, rpairs_column=None)   # length = K candidate paths
graph.create_graph(data)
graph.set_edge_scores({(a, b): s for a, b, s in zip(sc.a, sc.b, sc.score)}, transform='default')
graph.weight_name = 'car_distance'
graph.G.remove_nodes_from([n for n, d in graph.G.nodes(data=True)      # no cofactor intermediates
                           if d.get('is_cofactor') and n not in (source, target)])

# Walk the ranked paths until one can run in the host
host = Microorganism(cobra.io.load_json_model('data/external/iML1515.json'))
pw = Pathway(); pw.initialize(source, target, graph); pw.weight = 'car_distance'
pw.get_pathway(rerank=None)
for rank, idx in enumerate(pw.idx_smi, 1):
    pw.single_pathway(pw.pred_paths[idx])
    try:
        pw.select_reactions(data, host)
    except ValueError:
        continue                      # a step needs a metabolite the host lacks
    print(rank, pw.path_compound)                              # compounds
    print(pw.selected_pathway_reactions, pw.direction)         # KEGG reactions and arrow per step
    break
```

For this example the first feasible path is the fourth candidate: acetyl-CoA → 4-hydroxybutyryl-CoA → crotonoyl-CoA → butanoyl-CoA → butanal → 1-butanol (reactions R05336, R10782, R01171, R01172, R03544). `Pathway.reactions_add_gem` adds a selected pathway to a model for FBA; `experiments/08`–`12` run the whole butanol study.

---

## 7. Reproducing the experiments

Three conda environments (all Python 3.10, kept separate because of pinned dependencies):

```bash
# main environment: pins in requirements.txt
conda create -n pathfinder python=3.10 && conda activate pathfinder
pip install -r requirements.txt

# atom mapping (experiments/05): RDKit, CPU torch, rxnmapper 0.5.0
conda create -n pf-map python=3.10 && conda activate pf-map
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install rdkit rxnmapper==0.5.0

# thermodynamics (experiments/09): equilibrator-api 0.6.0, used offline
conda create -n pf-thermo python=3.10 && conda activate pf-thermo
pip install equilibrator-api==0.6.0
# place two files in ~/.cache/equilibrator/ (automatic download is unreliable):
#   compounds.sqlite  doi:10.5281/zenodo.4128543      cc_params.npz  doi:10.5281/zenodo.4013789
```

Each script is run from the repository root and writes to `results/`. (The `phase1`/`phase2`/`phase3`/`phase5` prefixes in some file names only record the stage of the study in which the file was produced: soft weights, MetaCyc benchmark, score selection, sweeps.) LightGBM / Random Forest fits should use `n_jobs ≤ 12` when other jobs are running; thread oversubscription slowed them more than tenfold.

| Step | Script | Env | Output |
|---|---|---|---|
| Hard-filter baselines (NICEpath-50) | `01_hard_filter_baselines.py` | pathfinder | `hard_filter_baselines.csv` |
| Soft weights, curated vs predicted pairs | `02_phase1_soft_weights.py` | pathfinder | `phase1_soft_weights.csv`, `phase1_pair_scores.csv` |
| Build MetaCyc-KEGG benchmark (downloads PyMiner S1 table, CC BY) | `03_build_metacyc_benchmark.py` | pathfinder | `data/benchmarks/metacyc_kegg.csv` |
| Soft weights on MetaCyc-KEGG | `04_phase2_metacyc.py` | pathfinder | `phase2_metacyc.csv` |
| Atom mapping + CAR (`--second-pass` for generic groups) | `05_atom_map_car.py` | pf-map | `atom_mapped_pairs*.csv` |
| Pair features | `06_features.py` | pathfinder | `pair_features.pkl` |
| Compound-disjoint cross-validation | `07_ml_cv.py` | pathfinder | `ml_cv.csv` |
| Score variants + domain-shift check | `10_scores.py` | pathfinder | `pair_scores_variants.csv` |
| All variants × benchmarks, K = 100 | `11_pathway_benchmark.py` | pathfinder | `phase3_ranks.csv` |
| Select on dev half, report on test half | `13_select_and_report.py` | pathfinder | `phase3_summary.csv`, `pair_scores_final.csv` |
| Precision/coverage sweep (α) | `14_pareto.py` | pathfinder | `phase3_pareto.csv` |
| Butanol candidate pathways | `08_butanol_pathways.py` | pathfinder | `butanol_pathways.json` |
| Thermodynamics (ΔG'°, MDF) | `09_thermo_mdf.py` | pf-thermo | `butanol_thermo.csv`, `butanol_thermo_steps.csv` |
| FBA yields | `12_yield_fba.py` | pathfinder | `butanol_yield.csv` |
| Validated-route rank, cofactor-node effect | `15_butanol_reference.py` | pathfinder | `butanol_reference.csv`, `phase5_nocofactor_nodes.csv` |
| Butanol summary table | `16_butanol_summary.py` | pathfinder | `butanol_summary.csv` |

Order: 02 → 03 → 04; 05 (both passes) and 06 → 10 → 11 → 13 and 14 (07 is independent); 13 → 08 → 09 and 12 → 16; 15 needs 13. `experiments/common.py` holds shared helpers (pair table, benchmarks, graph construction, parallel rank evaluation).

---

## 8. Limitations

- NICEpath-50 is NICEpath's own test set with NICEpath's CAR values; independent evidence comes from MetaCyc-KEGG and PyMiner-18.
- MetaCyc-KEGG is the 37% of PyMiner's pathways that map fully to KEGG compounds; pathways with non-KEGG compounds are out of reach for any KEGG-graph method.
- Scores for uncurated pairs come from RXNMapper and a learned model, not from curated ground truth. Agreement with curated CAR on curated pairs (Spearman 0.949) bounds but does not prove their quality elsewhere. FindPrimaryPairs and RDT were not run (formula Jaccard stands in for the former); PyMiner-style Dice pair scores and RetroPathRL's 20 pathways were not evaluated.
- The dev/test split is by pathway, not by compound or reaction, so the two halves share edges. This affects only the choice among score variants: no score is trained on a benchmark pathway.
- The α dial and the cofactor-node rule were set after seeing results; the full α grid is reported.
- MDF ignores enzyme kinetics and co-substrate supply, and its cofactor ratio limits are literature-based assumptions. FBA yields are identical across pathways.
- The butanol case study is a retrospective check on one known route; there is no wet-lab validation.
- KEGG annotation in the host models limits host integration to cytosolic metabolites with a `kegg.compound` annotation.

---

## 9. Repository layout

| Path | Content |
|---|---|
| `graph.py`, `pathway.py`, `microorganism.py`, `utils.py`, `compound.py`, `reaction.py`, `data.py` | graph and search, reaction selection, host integration, benchmark evaluation |
| `experiments/` | numbered, re-runnable experiment scripts; `common.py` = shared helpers |
| `notebooks/` | `main.ipynb` runs the benchmark evaluation; the others are exploratory |
| `src/` | KEGG data preprocessing |
| `data/original/` | third-party inputs (section 10) |
| `data/*.csv` | processed compound, reaction and pair tables |
| `data/benchmarks/` | the MetaCyc-KEGG benchmark (generated by `experiments/03`) |
| `data/external/` | PyMiner S1 table, iML1515 |
| `results/` | outputs of every experiment |
| `material/` | the NICEpath paper and its supplement (reference only) |
| `REPORT.md` | the results with additional detail |
| `ASSESSMENT.md`, `PLAN.md` | development notes |

---

## 10. Data provenance and references

- `data/original/Main_RPAIRS_KEGG.tsv` is **Supplementary Table S2** of Hafner & Hatzimanikatis, *NICEpath*, Bioinformatics 37(20):3560–3568 (2021): 10,747 reactant pairs with CAR and the KEGG "main" RPAIR label.
- `data/original/test_cases.csv` is **Supplementary Table S3** of the same paper: the 50 reference pathways.
- `data/original/pyminer_validation_set.csv`: 18 of the 20 experimentally verified pathways of Song et al., *PyMiner*, PLoS ONE 17(4):e0266783 (2022). `data/external/pyminer_S1_table.xlsx` is that paper's S1 Table (CC BY), the source of the 2,812 MetaCyc pathways.
- `data/original/e_coli_core.json` and `data/external/iML1515.json`: BiGG Models.
- Atom mapping: RXNMapper (Schwaller et al., Sci. Adv. 2021). Thermodynamics: eQuilibrator 3 (Beber et al., NAR 2022) and component contribution (Noor et al., PLoS Comput. Biol. 2013); max-min driving force: Noor et al., PLoS Comput. Biol. 2014. Butanol anchor: Shen et al., Appl. Environ. Microbiol. 77:2905 (2011).
- Related methods: FindPrimaryPairs (Steffensen et al. 2018), PyMiner (Song et al. 2022), NICEpath (Hafner & Hatzimanikatis 2021).
