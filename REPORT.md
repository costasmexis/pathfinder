# pathfinder — results report (2026-12-29)

Everything below is reproduced by the numbered scripts in `experiments/` (env: `requirements.txt`; atom mapping needs `pf-map`, thermodynamics needs `pf-thermo`, see the header of each script). Raw outputs are in `results/`.
All pathway numbers use NICEpath's protocol: rank of the reference pathway among the K=100 shortest paths (not found = miss).

## 1. Headline

1. **The original "62%" is not a measured result.** It is a hand-typed `(50-19)/50` cell. The notebook's own computed output is 46%, and my re-run of the unmodified code gives top-1 = 23/50 = 46% (`00_repro_original.py`).
2. **The ML stage as published hurts pathway recovery** (curated-only 60 → ML-augmented 44 top-1 on NICEpath-50), and the reported 96.9% classifier accuracy is leakage (compound-disjoint AUC 0.88).
3. **Soft weights fix the hard-filter loss.** With soft CAR distances, curated pairs alone reproduce NICEpath within 2 points (72/84/88/88/92 vs their 74/86/90/92/94), which validates the search code.
4. **Where the repo can claim something NICEpath cannot: coverage.** On an independent benchmark (1,044 MetaCyc pathways mapped to KEGG), curated pairs recover **25.1%** of the pathways at K=100; adding atom-mapped and ML-predicted pair scores recovers **66.3%** (held-out half, n=522; 95% CI 62.5–70.1) and top-1 rises from 10.9% to 23.8%.
5. **The price is precision on central metabolism**: top-1 on NICEpath-50 drops from 64–72% to 40–54% depending on how much the predicted scores are trusted (α, section 5). It is a dial, not a free lunch.
6. **Host integration works end to end.** With ranked, host-aware search, 12/12 butanol source metabolites yield a feasible pathway in iML1515 (11/12 also thermodynamically feasible), versus 8/12 with the original single-path logic. FBA yield for every feasible pathway is the stoichiometric limit (1 mol/mol = 0.41 g/g), matching Shen et al. 2011's theoretical maximum.

## 2. Benchmarks

| Benchmark | n | Source | Independent of NICEpath? |
|---|---|---|---|
| NICEpath-50 | 50 | NICEpath Suppl. S3 (central metabolism) | **No** (their test set, their CAR table) |
| MetaCyc-KEGG | 1,044 | PyMiner's 2,812 MetaCyc linear pathways, fully KEGG-mapped, loop-free, unique (666 biosynthesis, 378 degradation, 3–12 steps) | Yes |
| PyMiner-18 | 18 | PyMiner's experimentally verified set (2 of the 20 could not be mapped) | Yes |

Selection of the final score variant used the MetaCyc **dev half** (522 pathways, seed 0); the numbers below marked "test" use the other half.

## 3. Phase 0–1: bug fixes and soft weights (NICEpath-50, top-1/3/5/10/100)

| Configuration | top-1 | 3 | 5 | 10 | 100 |
|---|---|---|---|---|---|
| Original code, as written (`00`) | 46 | – | – | – | – |
| Fixed pipeline, legacy ML hard filter (`01`) | 46 | 70 | 70 | 70 | 72 |
| Hard filter, curated pairs only | 60 | 76 | 76 | 76 | 78 |
| **Soft weights, curated pairs, 1/CAR** | 64 | 80 | 86 | 86 | 90 |
| **Soft weights, curated pairs, exponential** | 72 | 84 | 88 | 88 | 92 |
| NICEpath, exponential (published) | 74 | 86 | 90 | 92 | 94 |
| Soft weights, all curated + all ML-predicted pairs, exponential | 40 | 68 | 76 | 78 | 84 |

Why the hard filter lost: 30 of the 285 reference edges (10.5%) are pairs KEGG labels "not main"; the ML stage removed none. Reference pathways simply use pairs KEGG calls non-main.

## 4. Phase 2–3: data, labels and ML

**Labels (atom mapping).** RXNMapper on KEGG reactions gives CAR for 8,955/10,745 reactions (rest have generic `*` groups or coefficients > 4). On the 7,996 known pairs it agrees with NICEpath's CAR at Spearman 0.949 (MAE 0.027). It yields a mapped CAR > 0 for 8,231 of the 20,700 previously unscored pairs (39.8%); 11,782 (56.9%) belong to reactions that mapped but contain no atom-conserving pair.

**Classifier (compound-disjoint CV, 5 folds × 3 seeds, a pair is test only if both compounds are held out):**

| Model | AUC (main) | MCC | Spearman (CAR) |
|---|---|---|---|
| Legacy RF, fingerprint sum | 0.882 | 0.567 | – |
| Formula Jaccard (FindPrimaryPairs-like) | 0.785 | – | – |
| MCS-ratio CAR proxy | 0.795 | – | 0.834 |
| Tanimoto | 0.753 | – | – |
| **LightGBM, dense + reaction-context features, binary** | **0.939** | **0.784** | – |
| LightGBM, dense + reaction-context, CAR regression | 0.844 | – | 0.942 (MAE 0.042) |

The leak in the legacy numbers: 21,071 rows are only 9,326 unique pairs; random split AUC 0.994 → compound-disjoint 0.88. Fingerprint features add nothing once dense and reaction-context features are present. Model vs atom mapper on unknown pairs: Spearman 0.953, so there is no detectable domain shift between labelled and unlabelled pairs (an earlier hypothesis that there was one was refuted).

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

**Cofactor nodes (`15_butanol_reference.py`).** Excluding cofactors (CoA, ATP, NAD…) as intermediate nodes never hurts and helps on all three benchmarks (hybrid, 1/CAR): NICEpath-50 top-3/top-100 70→74 / 88→92, MetaCyc top-1/10/100 22.8/56.7/65.7 → 23.9/59.3/67.7, PyMiner-18 unchanged. Without it the search routes through CoA (e.g. 2-oxoglutarate → CoA → butanal). This was found through the butanol case study and applied to all benchmarks afterwards, not tuned on them.

## 6. Phase 4: butanol case study (`08`, `09`, `12`, `15`, `16`)

Target 1-butanol (C06142), 12 source metabolites, K=100 candidates per source, cofactor nodes removed, first 5 host-feasible pathways kept per source and host.

| | e_coli_core | iML1515 |
|---|---|---|
| Sources with ≥ 1 host-feasible pathway | 8/12 | **12/12** |
| … with MDF > 0 and carrying flux | 7/12 | **11/12** |
| Pathways kept / with MDF > 0 | 30 / 26 | 45 / 38 |

Failures of the old logic (4/12 sources) were host infeasibility, not the `else: break` bug: the top-ranked path needs a co-reactant the host does not have (propanoyl-CoA, 2-methylmalate…) or the source is not a host metabolite. The ranked, host-aware search (`Pathway.find_feasible_pathway`, K=100) finds a feasible alternative at a median rank of ~12.

**Thermodynamics** (eQuilibrator 3 component contribution, offline, pH 7.4, I 0.25 M, pMg 3, 298 K; MDF with 1 µM–10 mM bounds and ratio limits NADH/NAD⁺ 0.02–1, NADPH/NADP⁺ 1–60, ATP/ADP 1–10, acetyl-CoA/CoA 0.1–10; the free-ratio MDF is stored alongside). Sanity checks agree with the literature: thiolase ΔG'° +25.0 ± 0.9 kJ/mol, hbd −14.4, crt +3.3, ter −51.2.

**The validated route (Shen 2011: thl/hbd/crt/ter/adhE2):** all six edges are in the graph; its rank for acetyl-CoA is **29** with cofactor nodes in the graph, **11** with them removed, **7** with α = 0.5 (pyruvate as source: 97, 48, 28). Its MDF is **3.6 kJ/mol** with the bottleneck at thiolase and crotonase, i.e. the known thermodynamic barrier of this route. The search finds the route but does not rank it first: shorter, higher-CAR shortcuts (e.g. an acetyl-CoA / 4-hydroxybutyrate CoA-transferase route, MDF 31 kJ/mol) outrank it.

**Yield** (FBA, glucose 10 mmol/gDW/h, pathway reactions irreversible along the flow): every kept pathway that carries flux reaches **1.00 mol/mol = 0.411 g/g = 66.7% carbon yield**, anaerobic and aerobic, equal to Shen et al.'s theoretical maximum; with growth forced to ≥ 10% of the wild-type optimum: 0.98–0.99 mol/mol anaerobic, 0.93–0.94 aerobic (iML1515). FBA therefore does **not discriminate** between pathways; it only confirms host feasibility. Pathways are best compared by MDF, step count and heterologous enzyme count. Two sources in e_coli_core (succinate, succinyl-CoA) cap at 0.81 mol/mol.

## 7. Limitations

- **The NICEpath-50 test set is NICEpath's own**, and the curated CAR values are theirs. The independent evidence is the MetaCyc and PyMiner sets.
- **MetaCyc-KEGG is a biased subset**: only the 37% of pathways whose every step maps to KEGG and has a unique reaction. Pathways with non-KEGG compounds are excluded and would be unreachable for this method anyway.
- **Labels are from RXNMapper**, not ground truth; agreement with NICEpath's curated CAR (Spearman 0.949) bounds the label quality but does not prove it on the unknown pairs. FindPrimaryPairs and RDT were not run; the formula-Jaccard baseline stands in for FindPrimaryPairs.
- **Dev/test split is by pathway, not by compound or reaction**; pathways share edges, so the held-out half is not independent of the dev half at the edge level (the score tables are not trained on any pathway, so this affects only variant selection, not the scores).
- **The α dial and the cofactor-node rule were chosen after seeing results** (the whole α grid is reported).
- **MDF is optimistic**: it ignores enzyme kinetics and co-substrate supply (the 4-hydroxybutyrate route needs a pool that the cell must make; FBA confirms it can). Cofactor ratio bounds are literature-based assumptions.
- **No wet-lab validation.** The butanol case is a retrospective check of one known route.
- iML1515 KEGG annotation covers only cytosolic metabolites with a `kegg.compound` annotation; others are treated as absent.

## 8. What the data supports for a paper

- **Supported:** (a) the legacy ML evaluation was leaky and the "62%" was not a measurement; (b) soft CAR weights recover NICEpath-level accuracy on its own benchmark; (c) atom-mapped plus predicted scores more than double independent-benchmark recovery (25% → 66% top-100, 11% → 24% top-1) at a controllable cost in central-metabolism top-1; (d) the pipeline now closes the loop to thermodynamics (MDF) and host FBA, with the known butanol route found at rank 7–11 and its thermodynamic bottleneck identified.
- **Not supported:** "better than NICEpath" on its own benchmark (best 72–74% top-1 either way); a yield advantage of any pathway over another; any claim about unmapped (non-KEGG) chemistry.
