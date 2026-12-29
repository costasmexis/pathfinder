# pathfinder — plan

**Status (2026-12-29): executed; results and deviations in `REPORT.md`.** Boxes below are ticked where done; the limitations are in `REPORT.md` §10. A follow-up block (`experiments/17`–`27`) then ran the competing methods, tried databases beyond KEGG and added a design check: `REPORT.md` §7–9.

**Target claim:** CAR needs atom mapping, so it is undefined for most of KEGG. We predict a continuous main-pair score from structure alone and use it as a soft edge weight, then couple the search to thermodynamics and GEM yield.

**Rule:** judge every change by pathway recovery (rank of the reference pathway), not by pair accuracy.

## Phase 0 — Foundations (do first, ~days)

- [x] Fix the environment (`.symbiolabs` has a broken numpy/pandas ABI); pin it. Re-run the original notebooks to reconcile 62% (notebook) vs 44% (my reimplementation).
- [x] Fix the bugs:
  - `pathway.py:166` — try all candidate reactions per step, not just the first.
  - `utils.py:23` — reset `pred_path` on error.
  - `graph.py:106` — keep `idx_smi` aligned with `paths`.
  - `graph.py:144` — cofactor penalty finite (10), so hubs survive.
- [x] Replace the metric: rank of the reference pathway within top-100 plus median rank (NICEpath protocol). Report top-1/3/5/10/100.
- [x] Attribute NICEpath's S2 (pairs) and S3 (50 pathways) in the README. Add a README, seeds, saved splits.
- [x] Remove dead code (`is_toxic`, `is_polymer`, `idx_com`, the XGBoost `multi:softmax` branch).

## Phase 1 — Soft weights (the go/no-go experiment)

- [x] Replace the hard main/not-main filter with soft edge distances. Use P(main) from the current classifier, and CAR (`d = e^(1/CAR)/e`) where it exists. Keep all edges.
- [x] Run NICEpath's 50 at K=100. Compare to curated-only (60/76/76/76/78) and NICEpath exponential (74/86/90/92/94).

**Gate:** if top-1 does not clearly beat 60, drop the coverage claim and go to the fallback (see Venue).

## Phase 2 — Data

- [x] Map PyMiner's 2,812 MetaCyc pathways (and the 20 experimental ones; the repo has 18) to KEGG IDs. Count how many are usable. This is the independent benchmark.
- [x] Only if Phase 1 passes: generate labels ourselves. Atom-map Rhea + MetaCyc + KEGG reactions (RXNMapper or RDT), compute CAR for every pair, and spot-check the mappings. The goal is many more pairs, independent of NICEpath's table.
- [x] Always split by compound or reaction, never by row. Deduplicate unordered pairs.

## Phase 3 — ML

- [x] Evaluation: grouped CV by compound with several seeds, confidence intervals, tuning inside the folds. Report AUC and MCC.
- [x] Target: regress CAR (or P(main)), calibrated (isotonic or Platt).
- [x] Features: MCS ratio (`rdFMCS`), element and heavy-atom counts, cofactor/R-group/polymer flags, direction-aware pair encoding.
- [x] Reaction-level scoring: rank candidates within each reaction, with a mutual-best-match rule (PyMiner).
- [x] Model: gradient boosting on dense features first. GNNs only after the data grows.
- [x] Baselines that must be beaten: CAR (AUC 0.79), MCS ratio alone, FindPrimaryPairs (>97% from formulas), RDT/RXNMapper. *(The classifier benchmark used formula Jaccard as a FindPrimaryPairs stand-in; the real FindPrimaryPairs (PSAMM) and PyMiner's RDT-based pair sets were run afterwards at pathway level, `REPORT.md` §7; RXNMapper is the label source.)*
- [x] Check domain shift: the 34,909 unknown pairs are predicted 25% main vs 53% in the labelled data. Build a validation slice that resembles them (R groups, large compounds).

## Phase 4 — Thermodynamics and host integration

- [x] Direction and feasibility: eQuilibrator 3.0 (component contribution) per step, then pathway-level MDF (feasible when MDF > 0). Replace the greedy availability-based direction logic. Keep the orientation that `select_reactions` currently computes and discards.
- [x] Host model: run `e_coli_core` and `iML1515` side by side. Handle compartments and KEGG annotation gaps (42/95 reactions annotated in the core model).
- [x] Anchor the FBA on Shen 2011 (max 0.41 g/g glucose; 88% of theoretical achieved). Report molar, carbon, and mass yield.

## Phase 5 — Benchmark and write-up

- [x] Baselines actually run, not cited: unweighted shortest path, NICEpath (all three transforms; its own code), PyMiner (the real tool and its pair sets), FindPrimaryPairs, RetroPath2.0 (23 pathways). *(Result: a tie with PyMiner and with NICEpath + RXNMapper on MetaCyc; `REPORT.md` §7.)*
- [x] Two benchmarks: NICEpath 50 (central metabolism) and MetaCyc 2,812 (independent). *(MetaCyc = 1,044 KEGG-mappable; PyMiner's 18 added; RetroPathRL's 20 not added.)*
- [x] Ablations: hard filter vs soft weights, ML vs CAR, with and without thermodynamics.
- [ ] Release code, splits, environment, and data with DOIs.
- [ ] Argue why graph search still matters in 2026 (interpretability, atom conservation, direct GEM coupling), since recent reviews omit it entirely.

## Venue

| If | Then |
|---|---|
| Phase 1 passes and MetaCyc results hold | Metabolic Engineering Communications, or Bioinformatics with the independent benchmark |
| Phase 1 fails but the end-to-end tool works | NAR Web Server (needs a live server) |
| Thermodynamics + wet-lab or strong retrospective validation | Metabolic Engineering |
| Any of the above | Nature Communications / PNAS are out of reach at this scope |

## Open items

- ~~NICEpath's code reproduces their figures~~ done (`experiments/17`): it reproduces their published NICEpath-50 numbers on our copy of Table S2.
- Licences: PyMiner's code is MIT and its S1 Table CC BY, RetroRules is CC BY 4.0; the licences of Rhea and MetaCyc content are unchecked (only MetaCyc pathway lists inside PyMiner's S1 Table are used).
- Not done: ATLASx, RetroPathRL's 20 pathways, wet-lab validation, the release with DOIs.
