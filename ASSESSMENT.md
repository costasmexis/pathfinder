# pathfinder — assessment (2026-12-29)

> **Status update:** this file is the *starting* assessment. The plan has since been executed; the measured results are in `REPORT.md` and supersede the numbers below. Corrections to this file:
> - The 4/12 butanol failures were **not** caused by `else: break` (fixing it leaves 8/12). They are host infeasibility (a co-reactant or the source is missing from the host). Ranked, host-aware search gives 12/12 in iML1515.
> - Soft CAR weights fix the hard-filter loss (curated 60 → 64–72 top-1); predicted pairs help only on the independent MetaCyc benchmark (top-100 25% → 66%), at a precision cost on NICEpath-50.
> - The follow-up block (`experiments/17`–`28`) ran the competing methods on the same benchmarks: NICEpath's own code with each pair table, PyMiner (the tool and its pair sets), FindPrimaryPairs (PSAMM) and RetroPath2.0. On MetaCyc the result is a tie with PyMiner and with NICEpath + RXNMapper; atom mapping, not the learned fill or the weighting, closes the coverage gap, and NICEpath's published scores win on NICEpath-50. It also added a test beyond KEGG (Rhea, MetaCyc, MetaNetX) and a design check (thiolase bypass for butanol): `REPORT.md` §7–9. The recommendation to benchmark against FindPrimaryPairs below was carried out there.

## What it is

A retrobiosynthesis pathway search tool over KEGG:

1. **Graph** — KEGG reactions split into substrate–product pairs → undirected graph (7,997 nodes / 11,783 edges).
2. **ML main-pair filter** — NICEpath curates "main" pairs for 21,071 of 55,980 pairs; a Random Forest on averaged RDKit fingerprints predicts the other 34,909.
3. **Search** — K shortest paths weighted by relative MW difference, re-ranked by fingerprint dissimilarity.
4. **Host integration** — map KEGG→BiGG, pick one reaction per step, assign directions, add to `e_coli_core`, run FBA/FVA.

## Where it stands vs NICEpath

Both benchmark files in `data/original/` are NICEpath's own (verified against the supplement):
`Main_RPAIRS_KEGG.tsv` = Table S2 (10,747 rows), `test_cases.csv` = Table S3 (50 pathways, exact ordered match).

Identical protocol, **both at K=100** (rank of reference pathway within the 100 shortest paths):

| | top-1 | top-3 | top-5 | top-10 | top-100 |
|---|---|---|---|---|---|
| NICEpath, exponential | **74** | **86** | **90** | **92** | 94 |
| NICEpath, default (1/CAR) | 66 | 82 | 88 | 88 | **96** |
| NICEpath, CAR > 0.34 | 74 | 80 | 84 | 88 | 92 |
| NICEpath, KEGG main RPAIR | 52 | 70 | 74 | 78 | 78 |
| **pathfinder, curated only (no ML)** | 60 | 76 | 76 | 76 | 78 |
| **pathfinder, ML-augmented (current)** | 44 | 70 | 70 | 70 | 72 |
| pathfinder, all pairs (no filter) | 36 | 72 | 72 | 72 | 78 |

Two things the deeper search makes clear:

- **pathfinder saturates almost immediately.** Curated-only gains nothing between top-3 and top-10 (76 → 76) and only 2 points out to top-100. NICEpath's exponential keeps climbing (86 → 92 → 94). The reference pathway is not merely mis-ranked — in ~22% of cases it is **absent from the candidate set entirely**, so no re-ranking can recover it. This is an edge/connectivity failure, not a scoring failure.
- **11–14 of 50 cases return nothing at all** (`notfound`), vs 2–5 for NICEpath. Graph coverage is the binding constraint.

**Why edges are missing (measured on the 285 reference-pathway edges):**

| Status | Edges |
|---|---|
| Kept in graph | 253 (88.8%) |
| KEGG labels them "not main" → hard-dropped | **30 (10.5%)** |
| Dropped because the ML predicted 0 | **0 (0.0%)** |
| Absent from KEGG pair table | 2 (0.7%) |

The pruning is caused by the **hard main/not-main filter itself**, not by the ML model. Reference pathways legitimately use pairs KEGG calls "not main". The ML stage cannot rescue them (it only labels unknown pairs) and the 0.0% shows it never wrongly removed a reference edge either. NICEpath saw the same effect: CAR > 0.34 beat KEGG "main" "because not all reactions within the reference pathway had RPAIRs assigned". **Fix: weight edges softly (CAR-style distance) instead of deleting them.**

**No claim of outperforming NICEpath is supportable.** Best config matches their weakest variant; the ML config is below all of them.

## Strong points

- **Recovers the canonical clostridial butanol route exactly**: acetyl-CoA → acetoacetyl-CoA → (S)-3-hydroxybutanoyl-CoA → crotonoyl-CoA → butanoyl-CoA → butanal → 1-butanol (*thl/hbd/crt/ter/adhE2*). A real positive result.
- **The classifier does beat CAR on unseen compounds** (compound-disjoint split, n=722): AUC .851 vs .793; all features combined .855.
- **CAR is undefined for every unknown pair** — available for 21,071/55,980 (37.6%), and for **0%** of the 34,909 ML-predicted rows. Computing it needs atom mapping (BNICE.ch/RDT). KEGG froze RPAIR curation in 2016. This is a genuine coverage gap.
- **End-to-end**: search → GEM → FBA is more than NICEpath does.
- Clean, readable class structure.

## Disadvantages

**Scientific**

- The ML stage **hurts pathway accuracy** (60 → 44 top-1) while helping the classifier. That gap is unexplained in the current write-up.
- **Not an independent evaluation** — predecessor's labels, predecessor's test set, no attribution.
- Reported **96.9% classifier accuracy is leakage**: 21,071 rows collapse to 9,326 unique pairs (55.7% duplicate feature vectors). Honest numbers: .890 grouped, .869 compound-disjoint (majority baseline .739).
- Feature `(fp_a + fp_b)/2` is **symmetric** — cannot represent direction; 1,274 known pairs occur in both orderings.
- **No thermodynamics.** Directions come from arbitrary KEGG equation order; the correct orientation is computed in `select_reactions` then discarded. Gibbs work started 2023, abandoned.
- **`CAR` column sits unused** in the repo (`graph.py:17` ignores it) — it is both the baseline and a free feature.
- MW/community edge weights are ad hoc; `is_polymer`, `is_toxic`, `idx_com` computed but never used.
- "Theoretical yield 100%" is molar; carbon yield 66.7%, mass 41.1%. `e_coli_core` has only 42/95 reactions KEGG-annotated and 53 distinct metabolite IDs; compartments ignored.

**Code**

- `pathway.py:166` — `else: break` tests only the first candidate reaction per step → 4/12 butanol sources falsely report "No pathway found".
- `utils.py:23` — `except TypeError: pass` leaves `pred_path` from the previous iteration, corrupting reported accuracy.
- `graph.py:106` — `if len(p)==2: continue` misaligns `idx_smi` against `paths`.
- `graph.py:144` — cofactor penalty is finite (10), so hubs survive (NAD⁺ deg 227, CoA 190).
- Evaluation metric is exact equality of the top-1 path only — no rank, no partial credit.
- No README, no tests, no pinned environment; notebooks do not run as-is; `pandas.append` removed in 2.0.

## How to make it publishable

**Reframe.** Drop "better pathway search". Claim instead:

> CAR requires atom mapping and is undefined for most of KEGG. We predict a continuous main-pair score from structure alone, extending coverage 2.7×, and use it as a soft edge weight.

Supported by the data: the classifier beats CAR on unseen compounds, and CAR is undefined for 100% of the unknown pairs. **Caution:** the coverage gain is not yet shown to help pathway search (ML-augmented 44 < curated 60 top-1; the missing reference edges come from the hard filter, not from prediction). The paper only holds if the soft-weighted version demonstrates a gain, so test that first.

**Then, in priority order**

0. **Replace the hard filter with soft weights** (predicted main-probability or CAR → distance, keep all edges). Cheapest experiment, directly targets the 22% of reference pathways missing from the candidate set. Do this before anything else; if it does not close the gap, the coverage story needs rethinking.
1. **Attribute the NICEpath files** explicitly. Non-negotiable.
2. **Fix the metric** — adopt NICEpath's protocol (rank within top-K, median rank) so numbers are comparable.
3. **Implement CAR** as a running baseline (exponential: `d = e^(1/CAR)/e`) and as a classifier feature. Report the combined model (AUC .855).
4. **Benchmark against FindPrimaryPairs** (Steffensen 2018; >97%, MCC 0.929 from formulas alone, no atom mapping). It directly threatens the motivation — address it or lose the paper.
5. **Report both benchmarks**: NICEpath 50 (ML costs accuracy) and PyMiner/MetaCyc (ML buys coverage). Make the trade-off the thesis.
6. **Add MDF thermodynamics** (eQuilibrator 3.0; feasible ⇔ MDF > 0). Fixes direction assignment at its root and is NICEpath's own stated future work — the clearest independent contribution available.
7. **Fix the four code bugs**; re-run everything.
8. **Anchor the FBA on Shen 2011** (15 g/L; 30 g/L with in-situ stripping; 88% of theoretical; max 0.41 g/g glucose). Run `iML1515` alongside `e_coli_core`.
9. **Reproducibility**: README, pinned env, fixed seeds, released splits.

## Venue

| Target | Verdict |
|---|---|
| NAR Web Server issue | **Best risk-adjusted** — bar is utility/availability; needs a live server |
| Metab Eng Communications | **Realistic** — explicitly scopes bioinformatics methods |
| Metabolic Engineering | Needs items 6 + 8 minimum |
| Bioinformatics | **Harder now** — NICEpath's own venue, and our numbers are below theirs |
| Nature Comms / PNAS | Out of reach at this scope |

**Headwind:** the Ding 2025 review of the field omits NICEpath, PathPred, MRE and PyMiner entirely. The default reviewer prior is that KEGG graph search is legacy, superseded by learned retrosynthesis (BioNavi-NP: 90.2% of 368 compounds). Argue explicitly why graph search still matters — interpretability, atom conservation, direct GEM coupling.

## Caveats on these numbers

- pathfinder figures come from a **reimplementation**, not the repo's notebooks (no working environment: the `.symbiolabs` conda env has a broken numpy/pandas ABI; used `~/.kostas/bin/python`). The `utils.py:23` bug affected the original evaluation.
- Both sides are now at **K=100** — the comparison is like-for-like.
- Still worth fixing the environment and confirming with the original code before using any of this in a cover letter or rebuttal.
