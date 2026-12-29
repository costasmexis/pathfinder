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
