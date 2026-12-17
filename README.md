# chromoloc

Code for the paper **Inferring homologous chromosome organization from conventional spatial transcriptomics**.

Enough exonic RNA stays near its gene to show where homologous chromosomes lie. `chromoloc` does two things with the RNA positions of a cell. It finds pairs of RNA foci of one gene that mark the two homologs, and it turns RNA of many genes into a probability map for each chromosome. Both are tested against DNA imaged in the same cells.

## Quick start

Python 3.11 or later and a C++17 compiler (`g++`, with OpenMP) are needed.

```bash
git clone https://github.com/katherinewxie/rna-localization.git && cd rna-localization
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python examples/locate_chromosome.py   # one chromosome in one cell, a few seconds
make figures                           # all figures and supplementary tables, from results/
make test                              # checks, including the numbers quoted in the paper
```

## What is here

| Folder | Contents |
|---|---|
| `chromoloc/` | The method. Start with `pairs.py` (pairs of foci) and `density.py` (chromosome maps), then `position.py` (average position, the reference without RNA) |
| `scripts/` | One script per step, numbered in order |
| `models/` | Fitted parameters and the regressors that score RNA maxima |
| `results/` | Source data for every figure and table |
| `data/` | Gene panel and its [description](data/README.md), and the addresses and checksums of all public inputs |
| `tests/` | Checks against direct calculation, and of the published numbers |

## Reproduce the paper

The source data in `results/` are enough to redraw every figure and table (`make figures`). To recompute them, start from the public files. `make download` fetches the inputs and verifies their checksums. They need about 60 GB. Then run any of these. Intermediate files are written to `work/`.

| Command | Produces |
|---|---|
| `make cortex` | Figures 1–3 and 4a–c, Figures S1–S4, Tables S1–S9 and S12 |
| `make cerebellum` | Figure 4d, Table S10 |
| `make colocalization` | Figure 5, Table S11. Needs `mpirun` with SCRIN 1.1.0 and InSTAnT 1.2.1 |
| `python scripts/cortex_0_train_score.py data/raw/cortex OUT --check` | Optional. Retrains the regressors from mouse 1 and compares them with `models/` |

With the package versions in `requirements.txt`, these commands reproduce the published estimates.

## Use it on your own data

The fitted weights belong to the assay and the score they were fitted with, so a new assay needs some cells with both RNA and DNA to fit them. The steps are:

1. Find RNA maxima per gene and cell, with a score for each. `chromoloc.cerebellum.find_maxima` needs only coordinates. `chromoloc.optics` reproduces the richer score used for the cortex, which is specific to that assay.
2. Collect maxima and matched DNA in a `chromoloc.density.Maps` object. The comments in its definition list the columns.
3. Fit with `density.fit(maps, 'chromosome')`, and compare with `position.AveragePosition` on cells or animals left out of the fit.

Three points matter when interpreting the maps:

- They give the likely region of a chromosome and improve on average position in about 60% of cortical maps. They are not reliable for single cells, add nothing when the RNA signal is weak, and are slightly too cautious.
- They do not order loci or trace a chromosome. Average position, without RNA, does better.
- They do not separate the two homologs. Pairs of foci do, but they are rare, and they have been validated only in the cortex. Neither tells which homolog is maternal.

## Data sources

Cortex: Liu et al., *Sci. Adv.* (2025), 4DN [4DNESMTNNB3N](https://data.4dnucleome.org/experiment-set-replicates/4DNESMTNNB3N/). Cerebellum: Takei et al., *Nature* (2025), [Zenodo 7693825](https://zenodo.org/records/7693825). Xenium sections: GEO GSM9730462 and GSM9939628. Please cite the original studies when using these data.

## License

MIT. The public inputs keep their own licenses.
