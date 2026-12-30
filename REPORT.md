# pathfinder — results report (2026-12-30)

pathfinder searches KEGG for routes between two metabolites on a graph whose edges are weighted by atom conservation (CAR, the conserved atom ratio), extends that weight from the ~34% of KEGG pairs with curated values to every pair (atom mapping + machine learning), then selects host-feasible reactions and checks thermodynamics (max-min driving force, MDF) and yield (flux balance analysis, FBA). See `README.md` for the method; this report holds the results.

Everything below is reproduced by the numbered scripts in `experiments/` (env: `requirements.txt`; atom mapping needs `pf-map`, thermodynamics `pf-thermo`, FindPrimaryPairs `pf-psamm`, PyMiner `pf-pyminer`, RetroPath2.0 docker; see the header of each script and README section 7). Raw outputs are in `results/`. The pathway-fate table and the worked examples of section 4 are drawn and printed by `paper/make_figures.py` and `paper/quoted_numbers.py`.
All pathway numbers use NICEpath's protocol: rank of the reference pathway among the K=100 shortest paths (not found = miss).

## 1. Headline

1. **Soft CAR weights beat a hard main/not-main filter.** Deleting non-main KEGG pairs gives top-1 = 60% on the 50 NICEpath reference pathways; soft CAR distances on the same pairs give 64–72%. With NICEpath's exponential distance, curated pairs reach 72/84/88/88/92 against NICEpath's published 74/86/90/92/94, which validates the search implementation.
2. **Coverage is what the extended score buys.** On an independent benchmark (1,044 MetaCyc pathways mapped to KEGG), curated pairs recover **25.1%** of the pathways at K=100; adding atom-mapped and learned pair scores recovers **66.3%** (held-out half, n=522; 95% CI 62.5–70.1), and top-1 rises from 10.9% to 23.8%. The curated search fails for lack of edges: 72% of the 1,044 pathways cannot be returned at all (an edge or a compound is missing), against 19% with the hybrid score (section 4).
3. **The price is precision on central metabolism**: top-1 on NICEpath-50 drops from 64–72% to 40–54% depending on how much the extended scores are trusted (α, section 5). It is a dial, not a free lunch.
4. **A learned pair classifier must be evaluated compound-disjoint.** LightGBM reaches AUC 0.939 that way; a fingerprint-sum Random Forest reaches 0.882 compound-disjoint but 0.994 under a random split, because the 21,071 labelled rows are only 9,326 unique pairs.
5. **Against other pathway searchers the result is a tie, not a win.** On the MetaCyc test half (n=522) pathfinder reaches 66.3% top-100; PyMiner (the real tool) 64.8%, NICEpath's own code with RXNMapper CAR added 66.3%, FindPrimaryPairs with CAR weights 50.0%, NICEpath as published 25.7%. The differences to PyMiner and to NICEpath + RXNMapper are within ±3 points; atom mapping, not the learned score or the weighting, produces the gain (section 7).
6. **Host integration works end to end.** With ranked, host-aware search, 12/12 butanol source metabolites yield a feasible pathway in iML1515 (11/12 also thermodynamically feasible; 8/12 in e_coli_core). FBA yield for every feasible pathway is the stoichiometric limit (1 mol/mol = 0.41 g/g), matching Shen et al. 2011's theoretical maximum, so FBA cannot rank pathways.
7. **Beyond KEGG, scoring transfers but reaction coverage limits.** With atom-mapped CAR on the merged KEGG + Rhea + MetaCyc database, KEGG-linked reactions recover 60% of the 1,166 KEGG-mappable MetaCyc pathways; adding Rhea lifts the 1,646 pathways with non-KEGG compounds only from 5.9% to 10.2%. A larger non-circular collection (MetaNetX: KEGG, the full Rhea, BiGG, SABIO-RK, VMH; 52,059 edges) lifts them to 16.4% (paired +6.2 points, 95% CI 4.9–7.5), almost all of it from the full Rhea, and costs 2–5 points of top-1 on the KEGG-mappable pathways (section 8).
8. **A thiolase bypass for butanol is ranked 29th of 1,424 candidates, and its MDF (17–22 kJ/mol with ATP-driven acetyl-CoA carboxylase) is five times that of the thiolase route (3.6 kJ/mol)**; the default reaction choice would discard it (section 9). This reproduces a published design (Lan & Liao 2012), it is not a new route.

## 2. Benchmarks

| Benchmark | n | Source | Independent of NICEpath? |
|---|---|---|---|
| NICEpath-50 | 50 | NICEpath Suppl. S3 (central metabolism) | **No** (their test set, their CAR table) |
| MetaCyc-KEGG | 1,044 | PyMiner's 2,812 MetaCyc linear pathways, fully KEGG-mapped, loop-free, unique (666 biosynthesis, 378 degradation, 3–12 steps) | Yes |
| PyMiner-18 | 18 | PyMiner's experimentally verified set (2 of the 20 could not be mapped) | Yes |

Selection of the final score variant used the MetaCyc **dev half** (522 pathways, seed 0); the numbers below marked "test" use the other half.

## 3. Hard filter versus soft weights (NICEpath-50, top-1/3/5/10/100)

| Configuration | top-1 | 3 | 5 | 10 | 100 | not found |
|---|---|---|---|---|---|---|
| *Hard filter, edge weight = relative molecular-weight difference* | | | | | | |
| KEGG "main" pairs only | 60 | 78 | 78 | 78 | 78 | 11 |
| + pairs predicted "main" by a fingerprint-sum Random Forest | 42 | 58 | 64 | 70 | 72 | 14 |
| No filter (all pairs) | 36 | 64 | 70 | 76 | 78 | 11 |
| *Soft weights, curated pairs only* | | | | | | |
| 1/CAR | 64 | 80 | 86 | 86 | 90 | 5 |
| √(1/CAR) | 54 | 74 | 74 | 80 | 84 | 8 |
| exponential | 72 | 84 | 88 | 88 | 92 | 4 |
| *NICEpath, exponential (published)* | 74 | 86 | 90 | 92 | 94 | – |
| *Soft weights, hybrid score* | | | | | | |
| 1/CAR, α = 1 | 40 | 70 | 78 | 82 | 88 | 6 |
| 1/CAR, α = 1, cofactor nodes removed | 40 | 74 | 80 | 84 | 92 | 4 |
| 1/CAR, α = 0.5 | 54 | 78 | 84 | 86 | 90 | – |

Why the hard filter loses: 30 of the 285 reference edges (10.5%) are pairs KEGG labels "not main"; the learned classifier removed none, but added distractor edges. On this benchmark every reference edge is already a curated pair, so extended scores can only add distractors. (`01_hard_filter_baselines.py`, `02_phase1_soft_weights.py`, `14_pareto.py`.)

## 4. Pair labels, the learned score and score variants

**Labels (atom mapping).** RXNMapper on KEGG reactions gives CAR for 8,955/10,745 reactions (rest have generic `*` groups or coefficients > 4). On the 7,996 known pairs it agrees with NICEpath's CAR at Spearman 0.949 (MAE 0.027). It yields a mapped CAR > 0 for 8,231 of the 20,700 previously unscored pairs (39.8%); 11,782 (56.9%) belong to reactions that mapped but contain no atom-conserving pair.

**Classifier (compound-disjoint CV, 5 folds × 3 seeds, a pair is test only if both compounds are held out):**

| Model | AUC (main) | MCC | Spearman (CAR) |
|---|---|---|---|
| Random Forest on summed fingerprints | 0.882 | 0.567 | – |
| Formula Jaccard (FindPrimaryPairs-like) | 0.785 | – | – |
| MCS-ratio CAR proxy | 0.795 | – | 0.834 |
| Tanimoto | 0.753 | – | – |
| **LightGBM, dense + reaction-context features, binary** | **0.939** | **0.784** | – |
| LightGBM, dense + reaction-context, CAR regression | 0.844 | – | 0.942 (MAE 0.042) |

A random split inflates the Random Forest to AUC 0.994 (the 21,071 labelled rows are only 9,326 unique pairs, and compounds recur across pairs); compound-disjoint it is 0.88. Fingerprint features add nothing once dense and reaction-context features are present. Model vs atom mapper on unknown pairs: Spearman 0.953, so there is no detectable domain shift between labelled and unlabelled pairs.

**Score variants (distance transform in the second column).** Final selection on the dev half by MRR: hybrid score = NICEpath CAR if known, else mapped CAR, else ML-regressed CAR, with distance 1/CAR (`results/pair_scores_final.csv`).

| Variant | MetaCyc test top-1 / 10 / 100 | NICEpath-50 top-1 / 10 / 100 | PyMiner-18 top-1 / 100 |
|---|---|---|---|
| Curated only, 1/CAR | 10.9 / 22.8 / 25.1 | 64 / 86 / 90 | 11.1 / 11.1 |
| Curated only, exponential | 10.9 / 20.7 / 22.0 | 72 / 88 / 92 | 11.1 / 11.1 |
| Classifier only (P(main)) | 19.3 / 46.7 / 55.2 | 34 / 72 / 80 | 38.9 / 44.4 |
| Atom-mapped only, exponential | 20.1 / 50.0 / 56.5 | 50 / 84 / 92 | 16.7 / 27.8 |
| **Hybrid, 1/CAR (selected)** | **23.8 / 57.5 / 66.3** | 40 / 82 / 88 | 38.9 / 50.0 |
| Hybrid, exponential | 20.5 / 50.6 / 57.1 | 50 / 84 / 90 | 38.9 / 50.0 |

95% bootstrap CIs for the selected variant on MetaCyc test: top-1 20.1–27.6, top-10 53.1–61.7, top-100 62.5–70.1. The NICEpath-50 and PyMiner-18 differences between variants are within sampling noise (CI half-widths ±12–25 points for n=50 and n=18); only the MetaCyc comparison has enough pathways to separate variants.

**Where the reference pathways are lost** (whole MetaCyc-KEGG set, n = 1,044; `1/CAR`, K = 100, cofactors in the graph; `paper/make_figures.py` draws `paper/figs/fig_fate.pdf`). Every pathway falls in exactly one class, in percent:

| Pair score | rank 1 | rank 2–10 | rank 11–100 | in graph, beyond K | an edge is missing | a compound has no scored pair |
|---|---|---|---|---|---|---|
| Curated only | 11.5 | 11.3 | 2.3 | 2.7 | 22.6 | 49.6 |
| Hybrid | 22.8 | 33.9 | 9.0 | 15.2 | 13.3 | 5.7 |

With curated weights 72% of the pathways cannot be returned at all, and half contain a compound that no curated pair touches, so the limit is coverage, not ranking. The hybrid score raises the share found within K = 100 from 25.1% to 65.7% on the whole set; the share that is in the graph but beyond rank 100 grows from 2.7% to 15.2% as edges are added. The last class checks every compound of the pathway; the `node_missing` status of the search checks only the end points.

**What the learned fill covers** (`paper/quoted_numbers.py`). Of the 20,700 pairs without a curated CAR, 8,231 have a nonzero mapped CAR, 11,782 occur only in reactions that mapped but conserve no atom between the two compounds, and 687 occur only in reactions that could not be mapped. The LightGBM regression fills the last two groups (12,469 pairs). Its median predicted CAR is 0.095 (IQR 0.065–0.130) for the 11,782 and 0.134 (0.076–0.224) for the 687, so the fill adds long edges that enter a path only when no atom-conserving alternative exists, which is why it changes little on MetaCyc.

**Worked examples** (curated or mapped CAR per edge). Caffeine biosynthesis (MetaCyc PWY-5037; KEGG C01762 → C16352 → C16353 → C07480 → C07481): 0.93 curated, **0.449 mapped** (R07918, 7-methylxanthosine → 7-methylxanthine: 21 heavy atoms of which 12 are conserved, CAR_r = 12/21, CAR_p = 12/12), 0.888 and 0.895 curated; rank 2 with the hybrid score, not returned with curated weights. Pyruvate → (S)-acetolactate → (R)-acetoin → meso-2,3-butanediol has no curated pair; mapped CAR 0.556, 0.556 and 1.000; rank 1 with the hybrid score. In the degradation of L-histidine to N-formimino-L-glutamate (via urocanate and 4-imidazolone-5-propanoate) two of three edges are uncurated (mapped 0.868 and 0.878); squalene → (S)-2,3-epoxysqualene is uncurated (mapped 0.952).

## 5. Precision / coverage dial (`14_pareto.py`)

Unknown-pair scores of the hybrid are multiplied by α (α = 1 trusts them fully; small α prefers curated pairs). All three benchmarks, whole sets, K=100:

| Transform | α | NICEpath-50 top-1 / 10 / 100 | MetaCyc top-1 / 10 / 100 | PyMiner-18 top-1 / 100 |
|---|---|---|---|---|
| 1/CAR | 0.25 | 64 / 86 / 90 | 21.1 / 44.5 / 52.5 | 27.8 / 44.4 |
| 1/CAR | 0.40 | 60 / 86 / 90 | 22.8 / 50.2 / 58.7 | 44.4 / 50.0 |
| 1/CAR | **0.50** | 54 / 86 / 90 | 23.2 / 52.7 / 61.6 | 44.4 / 50.0 |
| 1/CAR | 0.75 | 48 / 82 / 88 | 22.0 / 56.5 / 65.0 | 38.9 / 50.0 |
| 1/CAR | 1.00 | 40 / 82 / 88 | 22.8 / 56.7 / 65.7 | 38.9 / 50.0 |
| exp | 0.25 | 72 / 88 / 92 | 19.0 / 33.3 / 36.2 | 11.1 / 11.1 |
| exp | 0.50 | 70 / 88 / 92 | 21.5 / 43.3 / 47.3 | 38.9 / 38.9 |
| exp | 1.00 | 50 / 84 / 90 | 20.6 / 51.0 / 57.5 | 38.9 / 50.0 |
| *Curated only, 1/CAR* | – | 64 / 86 / 90 | 11.5 / 22.8 / 25.1 | 11.1 / 11.1 |

At 1/CAR with α between 0.4 and 0.5 the curated-only NICEpath-50 top-10/top-100 (86/90) is kept, top-1 loses 4–10 points (within CI), and MetaCyc top-100 grows 2.3–2.5×. α was not tuned on a held-out set; the grid is reported as is, and α = 0.5 is simply its middle value.

**Cofactor nodes (`15_butanol_reference.py`).** Excluding cofactors (CoA, ATP, NAD…) as intermediate nodes never hurts and helps on two of the three benchmarks (hybrid, 1/CAR): NICEpath-50 top-3/top-100 70→74 / 88→92, MetaCyc top-1/10/100 22.8/56.7/65.7 → 23.9/59.3/67.7, PyMiner-18 unchanged. Without it the search routes through CoA (e.g. 2-oxoglutarate → CoA → butanal). This was found through the butanol case study and applied to all benchmarks afterwards, not tuned on them.

## 6. Butanol case study (`08`, `09`, `12`, `15`, `16`)

Target 1-butanol (C06142), 12 source metabolites, K=100 candidates per source, cofactor nodes removed, first 5 host-feasible pathways kept per source and host.

| | e_coli_core | iML1515 |
|---|---|---|
| Sources with ≥ 1 host-feasible pathway | 8/12 | **12/12** |
| … with MDF > 0 and carrying flux | 7/12 | **11/12** |
| Pathways kept / with MDF > 0 | 30 / 26 | 45 / 38 |

The top-ranked candidate is often infeasible: it needs a co-reactant the host does not have (propanoyl-CoA, 2-methylmalate…) or the source is not a host metabolite. The ranked, host-aware search (`Pathway.find_feasible_pathway`, K=100) finds a feasible alternative at a median rank of ~12.

**Thermodynamics** (eQuilibrator 3 component contribution, offline, pH 7.4, I 0.25 M, pMg 3, 298 K; MDF with 1 µM–10 mM bounds and ratio limits NADH/NAD⁺ 0.02–1, NADPH/NADP⁺ 1–60, ATP/ADP 1–10, acetyl-CoA/CoA 0.1–10; the free-ratio MDF is stored alongside). Sanity checks agree with the literature: thiolase ΔG'° +25.0 ± 0.9 kJ/mol, hbd −14.4, crt +3.3, ter −51.2.

**The validated route (Shen 2011: thl/hbd/crt/ter/adhE2):** all six edges are in the graph; its rank for acetyl-CoA is **29** with cofactor nodes in the graph, **11** with them removed, **7** with α = 0.5 (pyruvate as source: 97, 48, 28). Its MDF is **3.6 kJ/mol** with the bottleneck at thiolase and crotonase, i.e. the known thermodynamic barrier of this route. The search finds the route but does not rank it first: shorter, higher-CAR shortcuts (e.g. an acetyl-CoA / 4-hydroxybutyrate CoA-transferase route, MDF 31 kJ/mol) outrank it.

**Yield** (FBA, glucose 10 mmol/gDW/h, pathway reactions irreversible along the flow): every kept pathway that carries flux reaches **1.00 mol/mol = 0.411 g/g = 66.7% carbon yield**, anaerobic and aerobic, equal to Shen et al.'s theoretical maximum; with growth forced to ≥ 10% of the wild-type optimum: 0.98–0.99 mol/mol anaerobic, 0.93–0.94 aerobic (iML1515). FBA therefore does **not discriminate** between pathways; it only confirms host feasibility. Pathways are best compared by MDF, step count and heterologous enzyme count. Two sources in e_coli_core (succinate, succinyl-CoA) cap at 0.81 mol/mol.

## 7. Comparison with other pathway searchers (`17`–`20`, `24`, `26`, `27`)

Same reference pathways, same measure (rank among the returned paths). NICEpath: the authors' code executed unchanged (reproduces their published numbers on NICEpath-50: 66/82/88/88/96 default, 74/86/90/92/94 exponential). PyMiner: the real tool (KEGG network, maximum length = steps of the reference, thresholds 0.1 and 1.0, 120 s per query, expected rank under random order among equal-length pathways, misses if not returned; 74/1,044 queries hit the time limit). FindPrimaryPairs: PSAMM `predict_compound_pairs_iterated` on 9,444 of 10,745 KEGG reactions (15,356 pairs). "Graph emulation": PyMiner's published pair sets as unit-weight graphs in our harness; it matches the real tool at top-10/100 within 1 point.

**MetaCyc-KEGG test half (n=522), %, with 95% bootstrap CI of top-100**

| Method | top-1 | top-10 | top-100 | top-100 CI | found at all |
|---|---|---|---|---|---|
| **pathfinder, hybrid score** | 23.8 | 57.5 | **66.3** | 62.3–70.5 | 66.3 |
| NICEpath code + RXNMapper CAR | 23.6 | 58.8 | 66.3 | 62.1–70.3 | 66.3 |
| PyMiner pair set (t=1.0), hop count | 23.8 | 57.9 | 65.1 | 60.9–69.2 | 65.1 |
| PyMiner, real tool (t=1.0) | 19.0 | 57.9 | 64.8 | 60.5–68.8 | 67.6 |
| PyMiner, real tool (t=0.1) | 17.6 | 51.7 | 57.1 | 53.1–61.3 | 59.0 |
| FindPrimaryPairs pairs, 1/CAR | 19.9 | 44.1 | 50.0 | 46.0–54.4 | 50.0 |
| FindPrimaryPairs pairs, hop count | 4.4 | 22.8 | 37.9 | 33.9–42.1 | 37.9 |
| NICEpath as published | 10.9 | 23.2 | 25.7 | 22.0–29.3 | 25.7 |
| KEGG main pairs (S2 labels), hop count | 8.0 | 17.4 | 19.5 | 16.3–23.0 | 19.5 |

Paired bootstrap, pathfinder minus other (points, 95% CI), top-100: NICEpath as published +40.6 (36.2–45.0); KEGG main pairs +46.7 (42.3–51.0); FindPrimaryPairs with CAR +16.3 (12.6–20.1); real PyMiner t=1.0 +1.5 (−1.1–4.4); NICEpath + RXNMapper 0.0 (−1.7–1.9). Top-1 against the real PyMiner: +4.8 (1.9–7.7), because it cannot order equal-length pathways.

**NICEpath-50 / PyMiner-18 (top-1 / 10 / 100, %)**

| Method | NICEpath-50 (n=50) | PyMiner-18 (n=18) |
|---|---|---|
| NICEpath as published | **66 / 88 / 96** | 11 / 11 / 11 |
| NICEpath code + RXNMapper CAR | 46 / 84 / 96 | 17 / 28 / 28 |
| pathfinder, hybrid score | 40 / 82 / 88 | **39 / 50 / 50** |
| PyMiner, real tool (t=0.1 / t=1.0) | 32 / 74 / 82 and 24 / 66 / 80 | 39 / 44 / 50 (both) |
| KEGG main pairs (S2 labels), hop count | 52 / 70 / 78 | 11 / 11 / 11 |
| FindPrimaryPairs pairs, 1/CAR | 20 / 54 / 60 | 33 / 33 / 39 |

**Findings.**
1. Any atom-mapped pair set (RXNMapper CAR inside NICEpath's code, PyMiner's RDT-based sets, the hybrid) lifts MetaCyc top-100 from 26% to 65–66%; the three agree within 2 points. Ceilings: hybrid 80.9%, PyMiner t=1.0 78.9%, FindPrimaryPairs 59.6%, NICEpath curated 27.8%.
2. Once the pair set is good, weights add little on MetaCyc: PyMiner's sets with hop counts equal the hybrid at top-1/10/100 (differences 0.0, −0.4, +1.1). Weights help where curated CAR exists (NICEpath-50 top-1: 52% hop count on main pairs, 60% with molecular-weight edge weights, 64–72% with curated CAR).
3. The learned fill is not needed on MetaCyc: NICEpath's code with RXNMapper CAR alone vs the hybrid, hybrid minus mapped: top-1 +0.4 (−0.6–1.3), top-10 0.0 (−1.5–1.5), top-100 +1.3 (−0.4–3.1). On PyMiner-18 the fill adds 22 points (6–44; n=18).
4. Extending NICEpath's table costs precision on its own benchmark: adding RXNMapper rows lowers NICEpath-50 top-1 by 20 points (−32 to −10).
5. PyMiner returns short lists (median 3 pathways at t=1.0, mean 187, none in 91 queries).

**NICEpath's own code with each pair table (`17`, `17b`; top-1 / top-10 / top-100, %).** The code and the distance transform are NICEpath's; only the table of pairs changes: `orig` = Supplementary Table S2 as published; `map` = S2 + RXNMapper CAR for pairs S2 lacks; `ml` = S2 + learned CAR for those pairs; `hybrid` = S2 + RXNMapper CAR, else learned CAR.

| Table | MetaCyc test, 1/CAR | NICEpath-50, 1/CAR | PyMiner-18, 1/CAR | MetaCyc test, exponential | NICEpath-50, exponential |
|---|---|---|---|---|---|
| `orig` | 10.9 / 23.2 / 25.7 | 66 / 88 / 96 | 11 / 11 / 11 | 11.1 / 20.9 / 22.0 | 74 / 92 / 94 |
| `map` | 23.6 / 58.8 / 66.3 | 46 / 84 / 96 | 17 / 28 / 28 | 20.9 / 51.3 / 57.3 | 56 / 86 / 94 |
| `ml` | 23.9 / 59.2 / 68.2 | 44 / 84 / 92 | 39 / 50 / 50 | 21.3 / 49.4 / 57.1 | 52 / 86 / 92 |
| `hybrid` | 23.9 / 58.8 / 67.6 | 44 / 84 / 92 | 39 / 50 / 50 | 21.3 / 51.7 / 58.2 | 56 / 86 / 92 |

The `hybrid` row differs by up to 1.3 points from section 4 because NICEpath's code deletes the CoA node and uses its own tie order. Paired bootstrap with 1/CAR on the MetaCyc test half (points, 95% CI): `map` − `orig` top-1 +12.6 (9.2–16.1), top-10 +35.6 (31.2–40.0), top-100 +40.6 (36.4–45.0); `hybrid` − `map` +0.4 (−0.6–1.3), 0.0 (−1.5–1.5), +1.3 (−0.4–3.1); `ml` − `map` top-100 +1.9 (0.2–3.8). On NICEpath-50, `map` − `orig` top-1 −20 (−32 to −10). On PyMiner-18, `hybrid` − `map` +22 at top-1, top-10 and top-100 (CI 6–44).

**RetroPath2.0 (23 three-step MetaCyc-KEGG pathways).** Target = last compound; sink = the first compound plus 170 KEGG cofactor/co-substrate structures; RetroRules rr02 retro rules of diameter 12–16; max 3 steps; no network. A one-step control (L-lysine → N6-hydroxy-L-lysine) was solved. The first compound was reached in 12/23 queries (52%) and the reference chain was in the scope in 5/23 (22%), median 2 chains per solved query; median 8.7 min per query (5–27) with 12 containers on 64 cores. On the same 23 pathways: pathfinder top-1/10/100 = 48/87/87%, real PyMiner 35/78/87%, NICEpath as published 13/17/22%. The sink was kept small because a sink of the 962 *E. coli* metabolites exceeded 40 minutes for one query; lower diameters were not tried. RetroPath2.0 returns a scope, not a ranking, so this is a coarse comparison of a different task.

**Novelty.** A short literature search found no earlier work that adds machine atom mapping to NICEpath-type weighted graphs; the closest are PyMiner (RDT atom mapping, Dice pair sets) and Heath et al. 2010. The comparison shows that on MetaCyc-KEGG this is equivalent to PyMiner's approach. What is added here is the compound-disjoint evaluation of learned pair scores, the controlled comparison above, and the link from ranked paths to host feasibility, thermodynamics and yield.

## 8. Beyond KEGG: Rhea, MetaCyc and MetaNetX (`05 --kndpad`, `25`, `28`)

PyMiner's KndPad database (S1 Table): 20,237 compounds, 25,514 reactions (9,928 KEGG-linked, 10,574 Rhea-linked, 3,661 MetaCyc-only) and 2,812 MetaCyc pathways in its own identifiers. RXNMapper mapped 24,586 reactions (96%); each pair gets the largest mapped CAR over the allowed reactions, distance 1/CAR, K=100.

| Reactions in the graph | KEGG-mappable pathways (n=1,166): top-1 / 10 / 100 (ceiling) | Pathways with non-KEGG compounds (n=1,646): top-1 / 10 / 100 (ceiling) |
|---|---|---|
| KEGG-linked (9,928) | 24.4 / 54.1 / 60.1 (77.4) | 2.6 / 5.4 / 5.9 (7.9) |
| + Rhea (15,569) | 24.3 / 56.2 / 61.9 (81.4) | 4.7 / 9.2 / 10.2 (13.4) |
| + MetaCyc-only (25,514), **circular upper bound** | 26.2 / 64.3 / 72.3 (94.8) | 32.6 / 65.2 / 72.8 (85.0) |

The mapped score transfers to a second database (60% at top-100 on KEGG-mappable pathways, against 64–66% in KEGG coordinates). Rhea contributes few of the reactions that the non-KEGG pathways use. The last row is circular (those reactions are in the database because MetaCyc pathways use them) but shows that the scoring is not the limit. ATLASx was not run: its size, the lack of experimental support and the circularity of any MetaCyc evaluation, plus about 3.6 reactions/s for RXNMapper.

**A larger, non-circular reaction database (`28`).** MetaNetX merges KEGG, Rhea, BiGG, SABIO-RK, VMH and others into one namespace with structures for part of the compounds. Of its 45,184 reactions that come from KEGG, Rhea, BiGG, SABIO-RK or VMH, 27,249 have a structure for every compound; RXNMapper mapped 26,394 of them (97%, 24 workers, about 7 minutes). ModelSEED and MetaCyc reactions were left out on purpose: ModelSEED imports MetaCyc, so any MetaCyc benchmark would be circular for them. MetaNetX compounds were matched to KndPad compounds through ChEBI, KEGG, MetaCyc and BiGG cross-references and through the neutralized InChIKey with stereochemistry (10,806 of the 18,796 compounds that occur in mapped pairs matched). The new pairs were added to the native KndPad graph of the table above (edge score = largest mapped CAR, distance 1/CAR, K = 100):

| Graph | KEGG-mappable (n = 1,166): top-1 / 10 / 100 (ceiling) | Non-KEGG (n = 1,646): top-1 / 10 / 100 (ceiling) |
|---|---|---|
| Native KndPad, KEGG + Rhea (24,989 edges) | 24.3 / 56.2 / 61.9 (81.4) | 4.7 / 9.2 / 10.2 (13.4) |
| + MetaNetX KEGG and full Rhea (40,941 edges) | 21.8 / 54.9 / 64.0 (86.1) | 7.1 / 14.3 / 16.3 (21.0) |
| + MetaNetX BiGG, SABIO-RK, VMH (52,059 edges) | 19.9 / 51.7 / 62.4 (87.6) | 6.6 / 13.9 / 16.4 (22.1) |

Paired bootstrap differences (percentage points, 95% CI, in `results/mnx_paired.csv`): the full Rhea and KEGG set against the native graph gives top-100 +2.1 (0.7 to 3.4) on KEGG-mappable and +6.1 (4.9 to 7.2) on non-KEGG pathways, with top-1 −2.5 (−3.9 to −1.1) on KEGG-mappable pathways; BiGG, SABIO-RK and VMH on top of that give −1.5 (−2.5 to −0.7) and +0.1 (−0.4 to 0.7).

- A bigger curated database helps the pathways with non-KEGG compounds (ceiling 13.4 to 22.1%, top-100 10.2 to 16.4%), almost all of it from the full Rhea. BiGG, SABIO-RK and VMH add nothing measurable.
- It costs precision: the added edges compete with the KEGG-mappable pathways' edges, and top-1 falls from 24.3 to 19.9%.
- The graph built from MetaNetX alone reaches only 40.8% top-100 on KEGG-mappable pathways (ceiling 55.7%), against 60.1% (77.4%) for the native KEGG-linked reactions. The difference is lost structures and compound matching (above), so MetaNetX's contribution is a lower bound.

## 9. Design check: a thiolase bypass for butanol (`21`–`23`)

The thiolase step (ΔG'° +25 kJ/mol) limits the MDF of the validated route. Lan & Liao (PNAS 109:6018, 2012) drove the condensation with ATP through malonyl-CoA (KEGG R00742 then R09527).

- **Search.** From acetyl-CoA to 1-butanol there are 1,424 candidate paths, 462 of them through malonyl-CoA. The first host-feasible one (iML1515) is ranked **29th** (acetyl-CoA → malonyl-CoA → acetoacetyl-CoA → (R)-3-hydroxybutanoyl-CoA → crotonoyl-CoA → butanoyl-CoA → butanal → 1-butanol), variants at 30 and 31; thiolase routes are at 8–10. Equal-distance stereoisomer variants are ordered arbitrarily, so ranks can differ by one or two from section 6.
- **MDF** (iML1515, same ratio limits): thiolase route 3.6 kJ/mol (bottleneck thiolase, crotonase). Malonyl-CoA route with the default reaction choice (R00233, a carboxylation without ATP, ΔG'° +13.1): **−1.7**, infeasible. With ATP-driven acetyl-CoA carboxylase (R00742, in the host as ACCOAC) and R09527: **19.1 / 22.1 / 17.0** for the three variants.
- **Yield (FBA).** 1.00 mol/mol glucose for both; 0.988 anaerobic and 0.937 aerobic with growth forced to ≥ 10% for both: the ATP cost is invisible at maximum yield.
- **Reading.** It reproduces a published design principle and quantifies its thermodynamic gain; it is not a new route. The default rule (first listed reaction per edge) would have discarded the route; the alternatives were evaluated explicitly (`22`). MDF treats CO₂/bicarbonate as free metabolites in 1 µM–10 mM and ignores kinetics.
- **Fixes made on the way, results of section 6 unchanged (all 75 pathways identical):** host metabolites are matched through all their KEGG identifiers (bicarbonate in iML1515 is C01353 and C00288), and `select_reactions(prefer_host=True)` is available but off by default (it would pick the host's FAD-dependent acyl-CoA dehydrogenase instead of *ter*).

## 10. Limitations

- **The NICEpath-50 test set is NICEpath's own**, and the curated CAR values are theirs. The independent evidence is the MetaCyc and PyMiner sets.
- **MetaCyc-KEGG is a biased subset**: only the 37% of pathways whose every step maps to KEGG and has a unique reaction. Pathways with non-KEGG compounds are excluded and would be unreachable for this method anyway.
- **Labels are from RXNMapper**, not ground truth; agreement with NICEpath's curated CAR (Spearman 0.949) bounds the label quality but does not prove it on the unknown pairs. 
- **Dev/test split is by pathway, not by compound or reaction**; pathways share edges, so the held-out half is not independent of the dev half at the edge level (the score tables are not trained on any pathway, so this affects only variant selection, not the scores).
- **The α dial and the cofactor-node rule were chosen after seeing results** (the whole α grid is reported).
- **MDF is optimistic**: it ignores enzyme kinetics and co-substrate supply (the 4-hydroxybutyrate route needs a pool that the cell must make; FBA confirms it can). Cofactor ratio bounds are literature-based assumptions.
- **No wet-lab validation.** The butanol case and the thiolase-bypass check are retrospective checks against published routes.
- **One reaction per edge.** An edge can be realised by several reactions with different energetics; the default rule takes the first listed one and can be wrong (section 9). Alternatives are evaluated only in the design check.
- **Larger reaction database.** The MetaNetX graphs (section 8) depend on structures, which only part of the compounds have (17,771 of 45,184 reactions had a compound without one), and on a matching of compounds between two resources (10,806 of 18,796 matched), so their gain is a lower bound. ModelSEED and MetaCyc reactions were left out as circular for a MetaCyc benchmark; ATLASx was not run.
- **Baseline caveats.** The real PyMiner ran with a 120 s limit (7% of MetaCyc queries reached it), KEGG only, no host/flux/thermodynamic filters, ties broken at random; its emulation and the FindPrimaryPairs pairs use hop counts or our CAR formula. RetroPath2.0 ran on 23 three-step pathways with diameter ≥ 12 rules and a small sink. ATLASx was not run; the MetaCyc-only row of section 8 is circular. The literature search for earlier use of machine atom mapping in NICEpath-type graphs was a short web search.
- Host integration relies on `kegg.compound` annotations of the host model (any compartment counts as available); metabolites without one are treated as absent.

## 11. What the data supports

- **Supported:** (a) soft CAR weights recover NICEpath-level accuracy on its own benchmark and beat a hard filter; (b) random-split evaluation of a pair classifier is inflated (AUC 0.994 vs 0.88); (c) atom-mapped plus learned scores more than double independent-benchmark recovery (25% → 66% top-100, 11% → 24% top-1) at a controllable cost in central-metabolism top-1; (d) the pipeline closes the loop to thermodynamics (MDF) and host FBA, with the known butanol route found at rank 7–11 and its thermodynamic bottleneck identified.
  (e) atom mapping — not the learned score and not the weighting — accounts for the MetaCyc gain, and pathfinder, PyMiner and NICEpath + RXNMapper are equivalent there (within ±3 points); (f) the same scoring works on a second database (60% on KEGG-mappable MetaCyc pathways in KndPad coordinates), and a larger non-circular reaction collection helps the non-KEGG pathways modestly (10.2% → 16.4% top-100) at a precision cost; (g) the thiolase bypass for butanol is surfaced at rank 29 of 1,424 and its MDF advantage is quantified, once the right reaction is chosen for the carboxylation edge.
- **Not supported:** "better than NICEpath" on its own benchmark (NICEpath's published scores reach 66–74% top-1, pathfinder 40–54%); "better than PyMiner" on MetaCyc-KEGG (tie); a benefit of the learned score over atom mapping on MetaCyc; a yield advantage of any pathway over another; recovery of non-KEGG pathways without the reactions in the database (10% with Rhea, 16% with the 52,059 edges of KEGG, the full Rhea, BiGG, SABIO-RK and VMH); a benefit of BiGG, SABIO-RK or VMH reactions; any experimental validation; a new route (the bypass is a published one).
