# Inputs

`cortex_sources.tsv`, `cerebellum_sources.tsv` and `colocalization_sources.tsv` list every public input with its address, size and SHA-256 checksum. `scripts/download.py` uses them.

`cortex_panel.tsv` has one row per gene of the cortex panel (mm10):

| Column | Meaning |
|---|---|
| `gene`, `chrom` | Symbol and chromosome (20 is X, 21 is Y) |
| `length`, `mid` | Length and midpoint of the longest transcript in the curated RefSeq annotation, in bp |
| `span` | Length of the matched GENCODE VM25 transcript, in bp |
| `minbit_lag` | Fraction of each readout's probe sites that has been transcribed, taken for the readout where it is smallest and summed over the positions of the polymerase, in bp. It measures how long a nascent transcript can be detected |

The last two columns come from the encoding probes of the panel, mapped to the spliced transcript. `panel_sources.tsv` lists the files they were computed from, which include the probe tables of Fang et al. (*eLife* 2023, 90029). The analysis reads the table as given.
