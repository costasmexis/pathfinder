# pathfinder

Graph-based retrobiosynthesis search over KEGG: find metabolic routes between a source and a
target compound, pick one reaction per step that the host can run, and evaluate the pathway in a
genome-scale model (FBA).

See `ASSESSMENT.md` (status, strengths, weaknesses) and `PLAN.md` (work plan); results of every
experiment are in `results/` and `REPORT.md`.

## Setup

```bash
conda create -n pathfinder python=3.10 && conda activate pathfinder
pip install -r requirements.txt
```

## Layout

| Path | Content |
|---|---|
| `graph.py`, `pathway.py`, `microorganism.py`, `utils.py` | search, reaction selection, host integration, evaluation |
| `experiments/` | numbered, re-runnable experiment scripts (`common.py` = shared helpers) |
| `notebooks/` | exploratory notebooks (legacy) |
| `src/` | data preprocessing |
| `data/original/` | third-party inputs (see below) |
| `results/` | outputs of the experiments |

## Data provenance

- `data/original/KEGG_Pathway_Search_Ori.xlsx`, `Main_RPAIRS_KEGG.tsv`, `pyminer_validation_set.csv`:
  from the PyMiner and NICEpath papers' supplementary material.
- `Main_RPAIRS_KEGG.tsv` is **Supplementary Table S2** of Hafner & Hatzimanikatis,
  *NICEpath*, Bioinformatics 37(20):3560-3568 (2021): 10,747 reactant pairs with their
  Conserved Atom Ratio (CAR) and KEGG "main" RPAIR label.
- `test_cases.csv` is **Supplementary Table S3** of the same paper: the 50 KEGG reference pathways.
  Results on it are therefore **not independent** of NICEpath; an independent benchmark is used
  alongside (see `REPORT.md`).
- `pyminer_validation_set.csv` has 18 of the 20 experimentally verified pathways of
  Song et al., PLoS ONE 17(4):e0266783 (2022).
- `e_coli_core.json`: BiGG Models.

## Evaluation protocol

NICEpath's: rank of the reference pathway among the K=100 shortest paths; report top-1/3/5/10/100
and median rank over all test cases (not found = miss).
