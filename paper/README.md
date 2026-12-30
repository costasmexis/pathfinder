# pathfinder manuscript

- `manuscript.tex` + `sections/` — draft (Elsevier CAS double-column template, as for NODE4BIO; target journal to be confirmed)
- `refs.bib` — bibliography; each entry is tagged [V] verified, [N] from NICEpath's reference list, [U] unverified (check before submission)
- `literature_notes.md` — what the literature review established (field language, what each tool did and how it was evaluated, open verification items)
- `make_figures.py` — draws `figs/*` (including the caffeine example and the pathway-fate bars) from `../results/` (env `pathfinder`)
- `quoted_numbers.py` — prints the numbers quoted in the text that are not in `../REPORT.md` (split of the uncurated pairs, values of the learned fill, caffeine example)
- Build: `PATH=~/miniconda3/envs/tex/bin:$PATH tectonic manuscript.tex`

All numbers are copied from `../REPORT.md` and `../results/` (which the experiment scripts produce; the reaction-database comparison of Section 4.6 is `../experiments/28_mnx_reactions.py`) or printed by `quoted_numbers.py`. Red `[...]` marks open items (authors, funding, repo URL/DOI).
