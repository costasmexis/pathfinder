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

pathfinder keeps the soft CAR weighting, fills in the missing pair scores (atom mapping, then a learned model), and connects the resulting search to host feasibility, thermodynamics and yield. A case study designs routes to 1-butanol in *E. coli*. The repository also compares the result with the other published pathway searchers (NICEpath, PyMiner, FindPrimaryPairs, RetroPath2.0) on the same reference pathways, tests the scores on a database that goes beyond KEGG, and checks a known thiolase bypass for butanol (sections 5.6–5.8).

---

## 2. Results at a glance

| Question | Finding |
|---|---|
| Does a hard main/not-main filter lose pathways? | Yes. On 50 reference pathways, deleting non-main pairs gives top-1 = 60%; soft CAR weights on the same pairs give 64–72%. A filter that adds pairs predicted "main" by a fingerprint Random Forest gives 42%. |
| Is the search itself sound? | Yes. With NICEpath's own pair scores and its exponential distance, top-1/3/5/10/100 = 72/84/88/88/92%, within 2 points of NICEpath's published 74/86/90/92/94. |
| Does the extended pair score help? | On an independent benchmark of 1,044 MetaCyc pathways, curated pairs recover **25%** of reference pathways within the 100 shortest paths; the extended score recovers **66%** (held-out half, 95% CI 62–70), and top-1 rises from 11% to 24%. |
| Why does the curated search fail on independent pathways? | Coverage. With curated weights 72% of the 1,044 MetaCyc pathways cannot be returned at all (22.6% lack an edge, 49.6% contain a compound that no curated pair touches); the hybrid score leaves 19% unreachable (section 5.3). |
| What does it cost? | On the 50 central-metabolism pathways (where all reference edges are already curated), top-1 falls from 64–72% to 40–54%, depending on how much the extended scores are trusted. This is a tunable dial (section 5.4). |
| Is a learned pair score honest? | Under compound-disjoint cross-validation a LightGBM main-pair classifier reaches AUC 0.939; a fingerprint Random Forest evaluated the same way reaches 0.882, and 0.994 under a random split, which shows that random-split numbers are inflated by duplicate pairs and shared compounds. |
| Does it work end to end? | For 12 butanol source metabolites, a host-feasible pathway exists in iML1515 for all 12 (11 also thermodynamically feasible) and for 8/12 in the small `e_coli_core` model. The experimentally validated route (thiolase, hbd, crt, ter, adhE2) ranks 7th–11th and its MDF is 3.6 kJ/mol, bottlenecked at thiolase. |
| Does FBA rank pathways? | No. Every feasible butanol pathway reaches the stoichiometric maximum, 1 mol/mol glucose = 0.41 g/g, so FBA only confirms host feasibility; MDF, step count and heterologous enzymes separate pathways. |
| How does it compare with other pathway searchers? | On the MetaCyc-KEGG test half (n = 522), top-100 recovery is 66% for pathfinder, 65% for PyMiner (the real tool, run on the same pathways), 50% for FindPrimaryPairs pairs with CAR weights, 26% for NICEpath as published and 20% for a hard KEGG main-pair filter. pathfinder and PyMiner are indistinguishable at top-10 and top-100 (differences within ±3 points); on NICEpath's own 50 pathways NICEpath's published scores are better (top-1 66% against 40%). Section 5.6. |
| Which part of the extended score does the work? | Atom mapping. NICEpath's own code with RXNMapper CAR values added for the pairs it lacks gives the same MetaCyc numbers as the full hybrid score (top-1/10/100 = 23.6/58.8/66.3 against 23.8/57.5/66.3; paired differences within ±2 points). The learned fill helps only on the 18-pathway PyMiner set (+22 points top-1, 95% CI 6–44). |
| Does it reach beyond KEGG? | Partly. On the merged KEGG + Rhea + MetaCyc reaction database of PyMiner (KndPad), atom-mapped CAR recovers 60% of the 1,166 KEGG-mappable MetaCyc pathways with KEGG-linked reactions; for the 1,646 pathways with non-KEGG compounds, adding Rhea reactions lifts recovery only from 5.9% to 10.2%, because most of their reactions are in no database but MetaCyc. A larger non-circular collection from MetaNetX (KEGG, the full Rhea, BiGG, SABIO-RK, VMH) lifts them to 16.4% and costs 2–5 points of top-1 on the KEGG-mappable pathways; BiGG, SABIO-RK and VMH add nothing. Section 5.7. |
| Does thermodynamics expose better routes than the known one? | For 1-butanol from acetyl-CoA the search ranks a thiolase-bypass through malonyl-CoA 29th of 1,424 candidates (thiolase routes: 8th–10th). With the ATP-driven carboxylase its MDF is 17–22 kJ/mol against 3.6 kJ/mol for the thiolase route with the same downstream steps; the default reaction choice picks a wrong reaction for that step and rejects the route (MDF −1.7). This is a retrospective check against a published design (Lan & Liao 2012), not a new discovery. Section 5.8. |
| What is *not* shown? | Superiority over PyMiner or over NICEpath's published scores on NICEpath's own benchmark; a yield advantage of one pathway over another; a benefit of the learned score over atom mapping on MetaCyc; any experimental validation. |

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

For each step of a path (consecutive compounds *a*, *b*) the candidate KEGG reactions are those whose reaction pairs include (*a*, *b*). `Pathway.select_reactions` tries **all** candidates per step. A candidate is accepted if its direction can be chosen so that every substrate is available, where *available* means a metabolite of the host model (matched through its KEGG annotation, any compartment) or a product of an earlier step. The chosen direction (along the pathway flow) is stored; an infeasible step raises an error. `Pathway.find_feasible_pathway` walks the ranked paths until one is feasible. A model metabolite can carry several KEGG identifiers (bicarbonate in iML1515 is C01353 and C00288); all of them are used for the availability test.

An edge can be realised by several reactions with different energetics: acetyl-CoA → malonyl-CoA is either a carboxylation without ATP (R00233, the reverse of malonyl-CoA decarboxylase, ΔG'° +13 kJ/mol) or ATP-driven acetyl-CoA carboxylase (R00742). The default rule takes the first listed candidate whose substrates are available. `select_reactions(prefer_host=True)` tries reactions that the host model already carries first; it is off by default because for crotonoyl-CoA → butanoyl-CoA it would choose the host's FAD-dependent acyl-CoA dehydrogenase run in reverse instead of the NADH-dependent trans-enoyl-CoA reductase (*ter*) that the validated butanol route needs. `experiments/22_design_thermo.py` evaluates the alternatives of a step explicitly (section 5.8). Host models: BiGG `e_coli_core` (95 reactions; 42 with a KEGG annotation) and iML1515 (2,712 reactions).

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

**Comparison protocol.** Every method in section 5.6 is scored on the same reference pathways by the same measure, the rank of the reference among the returned paths. Methods that return an unordered list (PyMiner) get the expected rank under random order among equal-length pathways; a reference that is not returned is a miss. Differences between methods are paired bootstrap intervals over pathways (2,000 resamples).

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

**Where the reference pathways are lost** (whole MetaCyc-KEGG set, n = 1,044; `1/CAR`, K = 100, cofactors in the graph; `paper/make_figures.py` draws `paper/figs/fig_fate.pdf`). Every pathway falls in exactly one class, in percent:

| Pair score | rank 1 | rank 2–10 | rank 11–100 | in graph, beyond K | an edge is missing | a compound has no scored pair |
|---|---|---|---|---|---|---|
| Curated only | 11.5 | 11.3 | 2.3 | 2.7 | 22.6 | 49.6 |
| Hybrid | 22.8 | 33.9 | 9.0 | 15.2 | 13.3 | 5.7 |

With curated weights 72% of the pathways cannot be returned at all, and half contain a compound that no curated pair touches, so the limit is coverage, not ranking. The hybrid score raises the share found within K = 100 from 25.1% to 65.7% on the whole set; the share that is in the graph but beyond rank 100 grows from 2.7% to 15.2% as edges are added. The last class checks every compound of the pathway; the `node_missing` status of the search checks only the end points.

**What the learned fill covers** (`paper/quoted_numbers.py`). Of the 20,700 pairs without a curated CAR, 8,231 have a nonzero mapped CAR, 11,782 occur only in reactions that mapped but conserve no atom between the two compounds, and 687 occur only in reactions that could not be mapped. The LightGBM regression fills the last two groups (12,469 pairs). Its median predicted CAR is 0.095 (IQR 0.065–0.130) for the 11,782 and 0.134 (0.076–0.224) for the 687, so the fill adds long edges that enter a path only when no atom-conserving alternative exists, which is why it changes little on MetaCyc.

**Worked examples** (curated or mapped CAR per edge). Caffeine biosynthesis (MetaCyc PWY-5037; KEGG C01762 → C16352 → C16353 → C07480 → C07481): 0.93 curated, **0.449 mapped** (R07918, 7-methylxanthosine → 7-methylxanthine: 21 heavy atoms of which 12 are conserved, CAR_r = 12/21, CAR_p = 12/12), 0.888 and 0.895 curated; rank 2 with the hybrid score, not returned with curated weights. Pyruvate → (S)-acetolactate → (R)-acetoin → meso-2,3-butanediol has no curated pair; mapped CAR 0.556, 0.556 and 1.000; rank 1 with the hybrid score. In the degradation of L-histidine to N-formimino-L-glutamate (via urocanate and 4-imidazolone-5-propanoate) two of three edges are uncurated (mapped 0.868 and 0.878); squalene → (S)-2,3-epoxysqualene is uncurated (mapped 0.952).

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

### 5.6 Comparison with other pathway searchers

All methods were run on the same reference pathways with the same measure (rank of the reference among the returned paths). What was run:

| Method | How it was run |
|---|---|
| **NICEpath** (Hafner & Hatzimanikatis 2021) | The authors' code (commit 5913bae) executed unchanged on their Supplementary Table S2. It reproduces their published top-1…top-100 on NICEpath-50 (66/82/88/88/96 with their default distance, 74/86/90/92/94 with the exponential one). |
| **NICEpath + RXNMapper CAR** | The same code and table, with one row added for every pair that S2 lacks and RXNMapper can score (`experiments/17`). |
| **KEGG main-pair filter** | Hard filter: only pairs KEGG labels "main", unit edge weights (hop count). |
| **FindPrimaryPairs** (Steffensen et al. 2018) | PSAMM 1.2.1 `predict_compound_pairs_iterated` on the reaction formulas of 9,444 of the 10,745 KEGG reactions (1,301 have formulas it cannot parse): 15,356 pairs. Used as a hop-count graph and with a CAR computed from the heavy atoms it transfers (`experiments/18`). |
| **PyMiner** (Song et al. 2022) | The tool itself (github.com/CC-SXF/PyMiner), KEGG network, `searchPathway` with a maximum length equal to the reference's number of steps, at its pair thresholds 0.1 and 1.0, 120 s and 200,000 pathways per query (`experiments/20`). It returns all pathways up to that length with no score, so the reference's rank is its expected position under random order among pathways of equal length (n shorter + (n equal + 1)/2); a reference that is not returned is a miss. 74 of 1,044 queries (7%) hit the time limit, so its recall is a lower bound. |
| **PyMiner pair sets, graph emulation** | PyMiner's published pair sets (RDT atom mapping, Dice threshold) as unit-weight graphs searched with the same K-shortest-path code as every other row (`experiments/19`). It matches the real tool at top-10 and top-100 within 1 point, which validates the emulation. |
| **RetroPath2.0** (Delépine et al. 2018) | Docker image `brsynth/retropath2:standalone`, RetroRules rr02 retro rules of diameter 12–16, no network; run on a sample, see below. |

**MetaCyc-KEGG test half (n = 522; top-k in %, 95% bootstrap CI of top-100)**

| Method | top-1 | top-10 | top-100 | top-100, 95% CI | found at all |
|---|---|---|---|---|---|
| **pathfinder, hybrid score** | 23.8 | 57.5 | **66.3** | 62.3–70.5 | 66.3 |
| NICEpath code + RXNMapper CAR | 23.6 | 58.8 | 66.3 | 62.1–70.3 | 66.3 |
| PyMiner pair set (t = 1.0), hop count | 23.8 | 57.9 | 65.1 | 60.9–69.2 | 65.1 |
| PyMiner, real tool (t = 1.0) | 19.0 | 57.9 | 64.8 | 60.5–68.8 | 67.6 |
| PyMiner, real tool (t = 0.1) | 17.6 | 51.7 | 57.1 | 53.1–61.3 | 59.0 |
| FindPrimaryPairs pairs, 1/CAR | 19.9 | 44.1 | 50.0 | 46.0–54.4 | 50.0 |
| FindPrimaryPairs pairs, hop count | 4.4 | 22.8 | 37.9 | 33.9–42.1 | 37.9 |
| NICEpath as published | 10.9 | 23.2 | 25.7 | 22.0–29.3 | 25.7 |
| KEGG main pairs (S2 labels), hop count | 8.0 | 17.4 | 19.5 | 16.3–23.0 | 19.5 |

Paired bootstrap, pathfinder minus the other method (percentage points, 95% CI; `results/method_comparison_paired.csv`): top-100 against NICEpath as published +40.6 (36.2–45.0), against the KEGG main-pair filter +46.7 (42.3–51.0), against FindPrimaryPairs with CAR +16.3 (12.6–20.1), against the real PyMiner at t = 1.0 +1.5 (−1.1–4.4), against NICEpath + RXNMapper 0.0 (−1.7–1.9). At top-1 pathfinder is 4.8 points above the real PyMiner (1.9–7.7), which cannot order pathways of equal length.

**The two small benchmarks (n = 50 and n = 18; top-1 / top-10 / top-100 in %)**

| Method | NICEpath-50 | PyMiner-18 |
|---|---|---|
| NICEpath as published | **66 / 88 / 96** | 11 / 11 / 11 |
| NICEpath code + RXNMapper CAR | 46 / 84 / 96 | 17 / 28 / 28 |
| pathfinder, hybrid score | 40 / 82 / 88 | **39 / 50 / 50** |
| PyMiner, real tool (t = 0.1) | 32 / 74 / 82 | 39 / 44 / 50 |
| PyMiner, real tool (t = 1.0) | 24 / 66 / 80 | 39 / 44 / 50 |
| KEGG main pairs (S2 labels), hop count | 52 / 70 / 78 | 11 / 11 / 11 |
| FindPrimaryPairs pairs, 1/CAR | 20 / 54 / 60 | 33 / 33 / 39 |

**What this shows**

- **Atom mapping is what fixes NICEpath's coverage.** Any atom-mapped pair set (RXNMapper CAR inside NICEpath's code, PyMiner's RDT-based sets, the hybrid score) lifts MetaCyc top-100 from 26% to 65–66%; the three agree within 2 points. FindPrimaryPairs, which needs only formulas, reaches 50% (ceiling 59.6% against 80.9%).
- **Weights add little once the pair set is good.** PyMiner's pair sets with plain hop counts match the weighted hybrid at top-1, top-10 and top-100 (differences 0.0, −0.4, +1.1 points). Soft CAR weights help where curated CAR exists: NICEpath-50 top-1 is 52% with a hard main-pair filter and hop counts (60% with molecular-weight edge weights, section 5.1) and 64–72% with curated CAR weights.
- **The learned fill is not needed on MetaCyc.** NICEpath's code with RXNMapper CAR alone equals the hybrid within ±2 points (hybrid minus mapped: top-1 +0.4 (−0.6–1.3), top-10 0.0 (−1.5–1.5), top-100 +1.3 (−0.4–3.1)). On PyMiner-18 the fill adds 22 points at every k (6–44; n = 18) because it scores pairs that RXNMapper cannot map.
- **Extending the table costs precision on the reference set of NICEpath.** Adding RXNMapper rows to NICEpath's table lowers its top-1 on NICEpath-50 by 20 points (−32 to −10, n = 50): new edges compete with curated ones. NICEpath's published scores remain the best choice if the question stays inside the curated part of KEGG.
- **PyMiner returns short lists** (median 3 pathways per query at t = 1.0, mean 187, none for 91 queries) and recovers the same pathways as a K = 100 list from the graph search; pathfinder additionally orders them.

**RetroPath2.0 (sample of 23 three-step MetaCyc-KEGG pathways).** RetroPath2.0 is a retrosynthesis tool: it expands the target backwards with reaction rules and returns the reachable compounds, not a ranked list. Each query asks it to reach the pathway's first compound from its last within three steps, with 170 KEGG cofactor and co-substrate structures (and the first compound) as the sink (`experiments/24`, `27`). A control (L-lysine → N6-hydroxy-L-lysine, one step) was solved. Results: the first compound was reached in 12 of 23 queries (52%) and the reference chain (same intermediates) was in the scope in 5 of 23 (22%), with a median of 2 chains per solved query; a query took a median of 8.7 minutes (range 5–27) with 12 containers in parallel on a 64-core machine. On the same 23 pathways pathfinder ranks the reference within the top 100 in 20 (87%; top-1 48%), the real PyMiner in 20 (87%; top-1 35%) and NICEpath as published in 5 (22%). Only rules of diameter 12–16 (the most specific ones) were used, and lower diameters were not tried because of the cost: with a sink of the 962 *E. coli* metabolites a single three-step query did not finish in 40 minutes, which is why the sink is small. The rules were derived from databases that contain these reactions. The comparison is coarse: a different output and a different task.

**Is anything new?** A search for earlier work that adds machine atom mapping to NICEpath-type weighted graphs found none; the closest are PyMiner (RDT atom mapping with Dice pair sets) and Heath et al. 2010 (path search on KEGG RPAIR atom mappings). The results above show that this addition is equivalent to PyMiner's approach on MetaCyc-KEGG. What the repository adds is the compound-disjoint evaluation of learned pair scores, a controlled comparison of all of the above on one benchmark, and the link from the ranked paths to host feasibility, thermodynamics and yield (sections 5.5 and 5.8).

### 5.7 Beyond KEGG: Rhea, MetaCyc and MetaNetX (`experiments/05 --kndpad`, `25`, `28`)

PyMiner's supplement provides a merged database, **KndPad**: 20,237 compounds, 25,514 reactions (9,928 linked to KEGG, 10,574 to Rhea, 3,661 only in MetaCyc) and all 2,812 MetaCyc linear pathways written in its identifiers. RXNMapper mapped 24,586 of the 25,514 reactions (96%). Every pair gets its mapped CAR (largest over the allowed reactions), distance 1/CAR, and the 2,812 reference pathways are ranked among the K = 100 shortest paths. 1,166 pathways consist only of compounds with a KEGG identifier; 1,646 contain at least one compound without one.

| Reactions in the graph | KEGG-mappable pathways (n = 1,166): top-1 / 10 / 100 (ceiling) | Pathways with non-KEGG compounds (n = 1,646): top-1 / 10 / 100 (ceiling) |
|---|---|---|
| KEGG-linked (9,928) | 24.4 / 54.1 / 60.1 (77.4) | 2.6 / 5.4 / 5.9 (7.9) |
| + Rhea (15,569) | 24.3 / 56.2 / 61.9 (81.4) | 4.7 / 9.2 / 10.2 (13.4) |
| + MetaCyc-only reactions (25,514), upper bound | 26.2 / 64.3 / 72.3 (94.8) | 32.6 / 65.2 / 72.8 (85.0) |

- With KEGG-linked reactions only, the KEGG-mappable pathways reach 60% at top-100, close to the 64–66% obtained in KEGG coordinates, so the mapped score transfers to a second database.
- Rhea adds few of the reactions that the non-KEGG pathways use: recovery of those pathways rises from 5.9% to 10.2%.
- The last row is **circular** for this benchmark: the 3,661 MetaCyc-only reactions are in the database because MetaCyc pathways use them. It shows that once the reactions are in the graph the same scoring recovers 73% of non-KEGG pathways, so the limit is reaction coverage, not scoring.

**A larger, non-circular reaction database (`experiments/28`).** MetaNetX merges KEGG, Rhea, BiGG, SABIO-RK, VMH and others into one namespace with structures for part of the compounds. Of its 45,184 reactions that come from KEGG, Rhea, BiGG, SABIO-RK or VMH, 27,249 have a structure for every compound; RXNMapper mapped 26,394 of them (97%, 24 workers, about 7 minutes). ModelSEED and MetaCyc reactions were left out on purpose: ModelSEED imports MetaCyc, so any MetaCyc benchmark would be circular for them. MetaNetX compounds were matched to KndPad compounds through ChEBI, KEGG, MetaCyc and BiGG cross-references and through the neutralized InChIKey with stereochemistry (10,806 of the 18,796 compounds that occur in mapped pairs matched). The new pairs were added to the native KndPad graph of the table above (edge score = largest mapped CAR, distance 1/CAR, K = 100):

| Graph | KEGG-mappable (n = 1,166): top-1 / 10 / 100 (ceiling) | Non-KEGG (n = 1,646): top-1 / 10 / 100 (ceiling) |
|---|---|---|
| Native KndPad, KEGG + Rhea (24,989 edges) | 24.3 / 56.2 / 61.9 (81.4) | 4.7 / 9.2 / 10.2 (13.4) |
| + MetaNetX KEGG and full Rhea (40,941 edges) | 21.8 / 54.9 / 64.0 (86.1) | 7.1 / 14.3 / 16.3 (21.0) |
| + MetaNetX BiGG, SABIO-RK, VMH (52,059 edges) | 19.9 / 51.7 / 62.4 (87.6) | 6.6 / 13.9 / 16.4 (22.1) |

Paired bootstrap differences (percentage points, 95% CI, in `results/mnx_paired.csv`): the full Rhea and KEGG set against the native graph gives top-100 +2.1 (0.7 to 3.4) on KEGG-mappable and +6.1 (4.9 to 7.2) on non-KEGG pathways, with top-1 −2.5 (−3.9 to −1.1) on KEGG-mappable pathways; BiGG, SABIO-RK and VMH on top of that give −1.5 (−2.5 to −0.7) and +0.1 (−0.4 to 0.7).

- A bigger curated database helps the pathways with non-KEGG compounds (ceiling 13.4 to 22.1%, top-100 10.2 to 16.4%), almost all of it from the full Rhea. BiGG, SABIO-RK and VMH add nothing measurable.
- It costs precision: the added edges compete with the KEGG-mappable pathways' edges, and top-1 falls from 24.3 to 19.9%.
- The graph built from MetaNetX alone reaches only 40.8% top-100 on KEGG-mappable pathways (ceiling 55.7%), against 60.1% (77.4%) for the native KEGG-linked reactions. The difference is lost structures and compound matching (above), so MetaNetX's contribution is a lower bound.

- ATLASx (predicted reactions beyond all curated databases) was not run: its size (millions of reactions, no experimental support) makes atom mapping with RXNMapper impractical here (about 3.6 reactions/s) and an evaluation against MetaCyc circular.

### 5.8 Design check: a thiolase bypass for butanol (`experiments/21`–`23`)

**Question.** The first step of the CoA-dependent butanol route, 2 acetyl-CoA → acetoacetyl-CoA + CoA, is thermodynamically unfavourable (ΔG'° +25 kJ/mol) and limits the MDF of the validated route (section 5.5). Does the search surface routes that avoid it, and does the MDF module separate them? Lan & Liao (PNAS 109:6018, 2012) avoided the step by driving it with ATP: acetyl-CoA carboxylase makes malonyl-CoA, which condenses with acetyl-CoA (KEGG: C00024 → C00083 via R00742, then C00083 → C00332 via R09527).

**Search.** From acetyl-CoA to 1-butanol (cofactor nodes removed, 1/CAR) there are 1,424 candidate paths (K = 2,000 requested); 462 pass through malonyl-CoA. Both edges exist in the graph. The first host-feasible route through malonyl-CoA (iML1515) is ranked **29th**: acetyl-CoA → malonyl-CoA → acetoacetyl-CoA → (R)-3-hydroxybutanoyl-CoA → crotonoyl-CoA → butanoyl-CoA → butanal → 1-butanol, followed by the (S)- and the non-stereo variants at 30 and 31. The thiolase routes are at ranks 8–10, so the bypass is inside the K = 100 list. (Ranks are positions in the candidate list built by `experiments/21`; routes that differ only in the stereoisomer of 3-hydroxybutanoyl-CoA have equal distances and are ordered arbitrarily, so a rank can differ by one or two from section 5.5, where the validated route is 11th.)

**Thermodynamics (iML1515, same ratio limits as section 3.5).**

| Route (same downstream steps) | Rank | MDF (kJ/mol) | Bottleneck steps |
|---|---|---|---|
| Thiolase (R00238) | 8 / 9 / 10 | 3.6 / 3.6 / 3.6 | thiolase, crotonase |
| Malonyl-CoA, **default reaction choice** (R00233: carboxylation without ATP, ΔG'° +13.1) | 29 / 30 / 31 | −1.7 (infeasible) | the carboxylation |
| Malonyl-CoA, **ATP-driven acetyl-CoA carboxylase** (R00742; the host's ACCOAC) + R09527 | 29 / 30 / 31 | **19.1 / 22.1 / 17.0** | the condensation (R09527) and the reduction / crotonase steps |

The default rule takes the first listed reaction for the edge acetyl-CoA → malonyl-CoA, which is the wrong one, and the route would be discarded; evaluating the alternatives of each step (`22_design_thermo.py`) recovers it. FBA (`23_design_yield.py`) gives the same yield for both routes, 1.00 mol/mol glucose (0.988 with growth forced to ≥ 10% anaerobic, 0.937 aerobic): the ATP cost is invisible at maximum yield.

**How to read it.** This reproduces a published design principle (an ATP-driven condensation instead of the thiolase) and quantifies its thermodynamic gain; it is **not** a new route. It shows that the search ranks the bypass inside its candidate list and that the MDF module identifies the thiolase as the bottleneck. Caveats: the energetically right reaction for an edge is not chosen automatically; MDF treats CO₂ and bicarbonate as free metabolites between 1 µM and 10 mM and ignores kinetics; the ranks are for one source and one target.

Two fixes came out of this check and do not change any earlier result (all 75 butanol pathways of section 5.5 are identical before and after): host metabolites are matched through all their KEGG identifiers, and `select_reactions` has the `prefer_host` option (section 3.4).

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

Five conda environments (all Python 3.10, kept separate because of pinned dependencies):

```bash
# main environment: pins in requirements.txt
conda create -n pathfinder python=3.10 && conda activate pathfinder
pip install -r requirements.txt

# atom mapping (experiments/05): RDKit, CPU torch, rxnmapper 0.5.0
conda create -n pf-map python=3.10 && conda activate pf-map
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install rdkit rxnmapper==0.5.0 openpyxl      # openpyxl: only for --kndpad

# thermodynamics (experiments/09): equilibrator-api 0.6.0, used offline
conda create -n pf-thermo python=3.10 && conda activate pf-thermo
pip install equilibrator-api==0.6.0
# place two files in ~/.cache/equilibrator/ (automatic download is unreliable):
#   compounds.sqlite  doi:10.5281/zenodo.4128543      cc_params.npz  doi:10.5281/zenodo.4013789

# FindPrimaryPairs (experiments/18): PSAMM
conda create -n pf-psamm python=3.10 && conda activate pf-psamm
pip install psamm==1.2.1 pandas numpy networkx "setuptools<81"

# PyMiner (experiments/20): the tool itself, run in scratch copies
conda create -n pf-pyminer python=3.10 && conda activate pf-pyminer
pip install rdkit openpyxl psutil cobra PyQt5 "numpy<2" pandas
```

The comparison experiments use third-party code and data that are not part of the repository (`third_party/` is git-ignored):

```bash
mkdir -p third_party && cd third_party
git clone https://github.com/EPFL-LCSB/NICEpath.git              # experiments/17: commit 5913bae (its data files are git-lfs pointers;
                                                                  #   the S2 table is data/original/Main_RPAIRS_KEGG.tsv)
git clone https://github.com/CC-SXF/PyMiner.git                  # experiments/20 (MIT licence). Its pickled caches are not loaded:
                                                                  #   the script builds scratch copies and regenerates them from the xlsx
docker pull brsynth/retropath2:standalone                         # experiments/24 (KNIME workflow, run with --network none)
# RetroRules rr02 rp2 retro rules, Zenodo 5828017 (md5 1a8e62796b4aec249c1293ea7c2c7770): extract
#   retrorules_rr02_rp2_flat_retro.csv and keep diameters >= 12 as third_party/retrorules_d12/rules_d12.csv
```

PyMiner's hard-coded memory guard (`mempercent = 85`, `memgb = 16`) makes it answer "pathway doesn't exist" for every query on a machine that already uses more than 16 GB; `experiments/20` raises it in the scratch copies only. Downloaded rule files, clones and archives were treated as untrusted data (separate directories, no code executed from them except the tools named above).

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
| NICEpath's own code on extended pair tables | `17_nicepath_code_extended.py`, `17b_nicepath_paired.py` | pathfinder | `nicepath_code_ranks.csv`, `nicepath_code_summary.csv`, `nicepath_code_paired.csv`, `nicepath_tables/` |
| FindPrimaryPairs pairs | `18_findprimarypairs.py` | pf-psamm | `fpp_pairs.csv` |
| Pair-set baselines (hop count, FindPrimaryPairs, PyMiner sets) | `19_baselines_pairsets.py` | pathfinder | `baselines_ranks.csv`, `baselines_summary.csv`, `pyminer_pairs.csv` |
| PyMiner, the real tool | `20_run_pyminer.py BENCH THRESHOLD [WORKERS]` | pf-pyminer | `pyminer_runs_<bench>_<threshold>.jsonl` |
| Thiolase-bypass candidates, MDF, yield | `21_design_malonyl_bypass.py`, `22_design_thermo.py`, `23_design_yield.py` | pathfinder, pf-thermo, pathfinder | `design_malonyl_paths.json`, `design_malonyl_thermo*.csv`, `design_malonyl_yield.csv` |
| RetroPath2.0 sample, scoring | `24_run_retropath2.py [N] [WORKERS] [MINUTES]`, `27_analyze_retropath2.py` | pathfinder + docker | `rp2_runs.jsonl`, `rp2_summary.csv`, `rp2_comparison.csv` |
| Beyond KEGG: map KndPad reactions, rank the 2,812 pathways | `05_atom_map_car.py --kndpad` (and `--kndpad --second-pass`), `25_beyond_kegg.py` | pf-map, pathfinder | `kndpad_atom_mapped_pairs*.csv`, `beyond_kegg_ranks.csv`, `beyond_kegg_summary.csv` |
| Paper figures and the numbers quoted in the paper text that are not in this repository's reports | `paper/make_figures.py`, `paper/quoted_numbers.py` | pathfinder (RDKit) | `paper/figs/*` |
| Larger reaction database: MetaNetX reactions (KEGG, Rhea, BiGG, SABIO-RK, VMH) mapped and added to the KndPad graph | `28_mnx_reactions.py download`, `prepare`, `map SHARD N` (24 shards), `evaluate`, `paired` | pathfinder, pf-map (`map`), pathfinder | `mnx_pairs.csv.gz`, `mnx_ranks.csv`, `mnx_summary.csv`, `mnx_paired.csv`, `mnx_jobs_summary.csv` |
| Comparison table with paired bootstrap | `26_compare_methods.py` | pathfinder | `method_comparison.csv`, `method_comparison_paired.csv` |

Order: 02 → 03 → 04; 05 (both passes) and 06 → 10 → 11 → 13 and 14 (07 is independent); 13 → 08 → 09 and 12 → 16; 15 needs 13. The comparison block needs 10 and 13 first: 17 → 17b; 18 → 19; 20 (any time after 03); 26 after 11, 17, 19 and 20; 21 → 22 → 23 after 13; 24 → 27; 05 `--kndpad` → 25; 28 `download` → `prepare` → `map` (all shards) → `evaluate` (needs 25's inputs) → `paired`. Run times on a 64-core machine: 05 `--kndpad` about 40 minutes plus 8 minutes for the second pass; 20 about 30–36 minutes for MetaCyc at 24 workers; 24 about 50 minutes for 23 queries at 12 containers; 28 `map` about 7 minutes with 24 workers of 2 threads, `evaluate` about 12 minutes. `experiments/common.py` holds shared helpers (pair table, benchmarks, graph construction, parallel rank evaluation).

---

## 8. Limitations

- NICEpath-50 is NICEpath's own test set with NICEpath's CAR values; independent evidence comes from MetaCyc-KEGG and PyMiner-18.
- MetaCyc-KEGG is the 37% of PyMiner's pathways that map fully to KEGG compounds; pathways with non-KEGG compounds are out of reach for any KEGG-graph method.
- Scores for uncurated pairs come from RXNMapper and a learned model, not from curated ground truth. Agreement with curated CAR on curated pairs (Spearman 0.949) bounds but does not prove their quality elsewhere. RetroPathRL's 20 pathways were not evaluated.
- The dev/test split is by pathway, not by compound or reaction, so the two halves share edges. This affects only the choice among score variants: no score is trained on a benchmark pathway.
- The α dial and the cofactor-node rule were set after seeing results; the full α grid is reported.
- MDF ignores enzyme kinetics and co-substrate supply, and its cofactor ratio limits are literature-based assumptions. FBA yields are identical across pathways.
- The butanol case study and the thiolase-bypass check are retrospective checks against published routes; there is no wet-lab validation, and the bypass result reproduces a known design principle.
- An edge can be realised by several reactions with different energetics; the default choice is the first listed one and can be wrong (section 5.8). Alternatives are evaluated only in the design check.
- The real PyMiner was run with a 120 s limit per query (7% of the MetaCyc queries reached it), on KEGG only and without its host, flux and thermodynamic filters; its ties are broken at random (expected rank). Its pair-set emulation and FindPrimaryPairs pairs use hop counts or our CAR formula, not the tools' own ranking.
- RetroPath2.0 was run on 23 three-step pathways with rules of diameter ≥ 12 and a small sink; it is not a ranked-path method, so the comparison is coarse. Rhea, MetaCyc and MetaNetX (section 5.7) were tested through merged databases whose compound matching is imperfect, so the MetaNetX gain is a lower bound; ATLASx was not. The MetaCyc-only row of section 5.7 is circular.
- The literature search for earlier use of machine atom mapping in NICEpath-type graphs was short (web search), not a systematic review.
- KEGG annotation in the host models limits host integration to metabolites with a `kegg.compound` annotation (all compartments are accepted as available).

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
| `data/external/` | PyMiner S1 table, iML1515; `metanetx/` (MNXref downloads of `experiments/28`, 1.1 GB, git-ignored) |
| `results/` | outputs of every experiment |
| `paper/` | manuscript draft (LaTeX sources, bibliography, figure scripts, literature notes); see `paper/README.md` |
| `third_party/` | clones, rule sets and scratch copies for experiments 17–27 (git-ignored; section 7) |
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
- Compared methods: NICEpath (Hafner & Hatzimanikatis 2021); PyMiner (Song et al. 2022; code github.com/CC-SXF/PyMiner, MIT); FindPrimaryPairs (Steffensen et al. 2018) as implemented in PSAMM (Steffensen et al., PLoS Comput. Biol. 12:e1004732, 2016); RetroPath2.0 (Delépine et al., Metab. Eng. 45:158, 2018) with RetroRules rr02 (Duigou et al., Nucleic Acids Res. 47:D1229, 2019; Zenodo 5828017); atom-tracking path search on KEGG RPAIR (Heath et al., Bioinformatics 2010).
- Beyond KEGG: the KndPad database (KEGG + Rhea + MetaCyc + MetaNetX) is the one built for PyMiner; the MetaCyc pathways of the benchmark come from its S1 Table.
- Design check: Lan & Liao, *ATP drives direct photosynthetic production of 1-butanol in cyanobacteria*, Proc. Natl. Acad. Sci. USA 109:6018–6023 (2012).
