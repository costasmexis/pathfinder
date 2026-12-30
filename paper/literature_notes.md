# Literature review notes (2026-12-30)

Sources read in full or in large part: NICEpath (local PDF, `../material/btab368.pdf`); PyMiner (PMC9000129, ~80k of 135k characters verbatim, rest summarized); Wang et al. 2017 review (PMC5851934, first ~40k characters verbatim); MetaRoute application note (PMC2530881). Abstract/index level only: Heath 2010, PathPred, FindPrimaryPairs (PMC page blocked by a bot check), RXNMapper, RetroPath2.0, ATLASx, EnzymeMap, eQuilibrator 3, iML1515, Park & Marcotte, Liu et al. 2025 review (full text not reachable; abstract and a press release only).

## How the field frames the problem (language to reuse)
- NICEpath: "biologically relevant" linear pathways = (i) core atoms conserved, (ii) no loops, (iii) other metabolites are cofactors/co-metabolites ("boundary compounds"); "shortcuts through hub metabolites"; "atom-conserving substrate–product pairs"; atom tracking gives quality "at an increased computational cost"; KEGG discontinued RPAIR in 2016 (replaced by RCLASS); CAR predicts KEGG "main" with AUC 0.88, optimal cutoff 0.34; CAR table from BNICE.ch for 6,546 KEGG reactions (10,747 pairs); admits CoA is not avoided and excludes it by default; names "network lacks the pair" as the first cause of failure; says pathway search is the first step before FBA/TFA/kinetics/enzyme availability.
- Wang et al. 2017: taxonomy graph-based / stoichiometry-based / retrosynthesis-based; five-step workflow (database, network representation, pruning, search, ranking); "hub metabolites"; substrate graphs connect "metabolites that do not exchange any carbon atoms"; graph methods need post-processing for co-metabolite balance; most common ranking = number of steps, atom-aware tools rank by atom conservation / connectivity.
- PyMiner: pair database via RDT + Dice similarity, main-pair tolerance ε (0.1 strictest, 1.0 keeps all carbon-transferring pairs); conditional search; evaluation on 20 verified pathways (19/20 equal or better) and 2,812 MetaCyc pathways; head-to-head tables use *each competing tool's own pathway set* (RouteSearch, MRE, EcoSynther, PATHcre8); NICEpath is listed in its Table 1 but not benchmarked. Stated gaps: single-database tools, no evaluation that covers metabolic burden, atom utilization, conservation and flux at once.
- MetaRoute: precomputed atom mapping rules, combined connectivity weights, Eppstein k-shortest; "textbook pathways"; application note reports no benchmark.
- Park & Marcotte 2012: pair-input predictions must be evaluated by class (both / one / neither component seen in training); our compound-disjoint split is the hardest class.

## Positioning consequences (applied in the manuscript)
- Gap statement is "no common-set comparison and no test of what the learned score adds", not "no tool exists".
- "Hub metabolites", "biologically relevant", "pair", "pruning", "ranking" used as in the field; Section 2 follows Wang's workflow.
- Table 1 lists tools with how each was evaluated (only facts confirmed above).

## Items to verify before submission
- Liu et al. 2025 (BioDesign Research): only abstract and press release read; the manuscript cites it only for the 55-pathway benchmark and the feasibility-gap message.
- FindPrimaryPairs volume/issue; ATLASx and EnzymeMap volume/pages/article numbers; Blum & Kohlbacher 2008 DOI (taken from a citing page).
- PyMiner reports KndPad as 144,175 compounds / 27,655 reactions (its Table 2); our counts (20,237 / 25,514) come from the reaction table in its S1 Table. Check that the two describe the same object before submission.
- References marked [U] in refs.bib were written from memory.

---
# Second review round (2026-12-30): what the rewrite is based on

Prompted by the criticism that the first draft read like an assignment. Sources studied for *how papers in this field build their case*, not only for facts: Faust et al. 2010 (PMC2859126), MRE (Kuwahara 2016, PMC4987905), Preciat Gonzalez et al. 2017 (PMC5471289), Kumar et al. 2018 / novoStoic (PMC5766603), Jin & Moseley 2021 (PMC8307411) via the Europe PMC full-text REST API (PMC web pages returned a bot check, which was not bypassed); BPFinder (Huang 2021) and NICEpath and PyMiner again for structure. Croes 2005 (PMC1160198), RDT and BioNavi-NP could be confirmed only at abstract/index level.

## What these papers do that the first draft did not
- They open with a concrete failure of the naive approach (Faust: a naive traversal connects D-glucose with pyruvate in one reaction step via ADP) and define the central object with a worked figure (Preciat Gonzalez: atom mapping of the enolase reaction). The rewrite opens with the hub problem and a caffeine example (Fig. 1) for the coverage problem.
- Each prior method is described by what it does, then one precise gap is stated. No roadmap paragraph, no question list; the last introduction paragraph states findings.
- Methods are specified to be reproducible (equations, hyperparameters, thresholds, tools and versions), results come with study cases tied to biology, failures are explained, the discussion links the findings to complementary methods (FBA/EM, retrosynthesis, thermodynamics) and turns limitations into next steps.
- Prose headings are descriptive statements of findings, not questions; limitations are discussed in prose.

## Facts confirmed in this round (used in Background)
- Croes 2005 (NAR 33:W326): weights compounds by degree to avoid hubs. Huss & Holme 2007 (IET Syst Biol 1:280): identifies currency metabolites from network structure. Arita 2004 (PNAS 101:1543): tracing atoms lengthens typical routes considerably. Faust 2010 (Bioinformatics 26:1211): subgraph extraction; hub example above.
- Preciat Gonzalez 2017 (J Cheminform 9:39): six atom-mapping algorithms on Recon 3D reactions; five above 91 % accuracy against curated mappings; best on oxidoreductases, worst on ligases; manually curated mappings are distributed only by BioPath and KEGG RPAIR.
- Latendresse 2012 (JCIM 52:2970): MWED, 7,501 MetaCyc reactions, error below 1 % against KEGG RPAIR. Lin 2022 (Mol Inform): benchmark of mapping algorithms; RXNMapper among the best on organic reactions (not enzymatic).
- Kumar 2018 (Nat Commun 9:184), novoStoic: stoichiometric design with de novo steps and thermodynamics. Kuwahara 2016 (NAR 44:W217), MRE: foreign enzymes with competing endogenous reactions in mind. Zheng 2022 (Nat Commun), BioNavi-NP. Huang 2021 (PLoS Comput Biol 17:e1008676), BPFinder: branched pathways by atom group tracking. Bond-Watts 2011 (Nat Chem Biol 7:222): enzyme mechanism as a kinetic control element in biofuel pathways (thiolase step). Bar-Even et al. 2012: thermodynamic constraints in carbon fixation pathways.

## Analysis done for the rewrite (numbers in `quoted_numbers.py` and `make_figures.py`)
- Fate of the 1,044 pathways (Fig. 3). Curated: 11.5 / 11.3 / 2.3 % at rank 1 / 2-10 / 11-100, 2.7 % beyond K, 22.6 % an edge missing, 49.6 % a compound without scored pair. Hybrid: 22.8 / 33.9 / 9.0, 15.2, 13.3, 5.7.
- Of the 20,700 uncurated pairs, 8,231 get a nonzero mapped CAR, 11,782 conserve no atom in any mapped reaction, 687 occur only in unmapped reactions. The learned regression fills the last two groups (12,469 pairs; median 0.10 and 0.13), so it adds long edges. This is the reason why the learned fill changes little on MetaCyc.
- Worked examples: caffeine (R07918, 21 -> 12 atoms, CAR 0.449, rank 2 with hybrid), pyruvate -> meso-2,3-butanediol (mapped 0.56, 0.56, 1.00; rank 1), L-histidine degradation (mapped 0.87, 0.88), squalene -> (S)-2,3-epoxysqualene (0.95).

## Still to verify before submission
- [U] entries in refs.bib (author lists marked "and others", Lin 2022 volume/article number, Kuwahara 2016 pages, Zheng 2022 volume/article number, Bar-Even 2012 journal details); Liu 2025 at abstract level only; Moretti 2021 (MetaNetX, written from memory); PyMiner KndPad counts (see above).
