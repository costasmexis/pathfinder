# pathfinder manuscript

- `manuscript.tex` + `sections/` — draft (Elsevier CAS double-column template, as for NODE4BIO; target journal to be confirmed)
- `refs.bib` — bibliography; each entry is tagged [V] verified, [N] from NICEpath's reference list, [U] unverified (check before submission)
- `literature_notes.md` — what the literature review established (field language, what each tool did and how it was evaluated, open verification items)
- `make_figures.py` — draws `figs/*.pdf` from `../results/` (env `pathfinder`)
- Build: `PATH=~/miniconda3/envs/tex/bin:$PATH tectonic manuscript.tex`

All numbers are copied from `../REPORT.md` (which the experiment scripts produce). Red `[...]` marks open items (authors, funding, repo URL/DOI).
