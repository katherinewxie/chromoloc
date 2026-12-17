"""Positions of RNA and DNA in the cells shown in Figures 1-3.

    python scripts/cortex_7_example_cells.py data/raw/cortex work/pairs results/pairs

The cells of Figure 1 were chosen for clarity. The others follow a rule: Figure 2 shows the pairs whose
error is closest to given percentiles, and Figure 3 the first pair with
the median accuracy of the dividing line, among pairs with at least ten scored loci.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from chromoloc import cortex, optics
from chromoloc.evaluate import write

raw, work, out = map(Path, sys.argv[1:4])
CHOSEN = [(1, 'Grm8', .4345), (1, 'Inpp4b', .3437), (2, 'Gpc6', .4766), (1, 'Egfem1', .5203)]     # section, gene, error
t = pd.read_csv(out/'per_pair.tsv', sep='\t')
pick = [('figure 1', name, (t[(t.section == s) & (t.gene == name)].error-e).abs().idxmin()) for s, name, e in CHOSEN]
error = t.error.dropna()
for p in (20, 40, 60, 80):
    pick.append(('figure 2', f'{p}th percentile', (error-np.percentile(error, p)).abs().idxmin()))
line = t[t.line_loci >= 10].line
d = (line-line.median()).abs()
pick.append(('figure 3', 'median', d[d == d.min()].index[0]))
e = t.loc[[i for *_, i in pick]].reset_index(drop=True)
e.insert(0, 'figure', [a for a, *_ in pick]); e.insert(1, 'example', [b for _, b, _ in pick])
genes = optics.panel()
rna, dna = [], []
for s, d in e.groupby('section'):
    cells = cortex.read_cells(raw, s)
    ids, offset, xyz, gene = cortex.assign(cells, cortex.read_rna(raw, s, genes))
    spots = pd.read_parquet(work/f'section{s}_spots.parquet')
    loci = pd.read_parquet(work/f'section{s}_loci.parquet')
    for i, r in d.iterrows():
        u = int(np.flatnonzero(ids == r.cell)[0]); k = slice(offset[u], offset[u+1])
        rna.append(pd.DataFrame(xyz[k], columns=list('xyz')).assign(row=i, gene=genes.gene.to_numpy()[gene[k]]))
        v = spots[(spots.cell == r.cell) & (spots.chrom == r.chrom)].sort_values(['trace', 'mb'])
        v = v.assign(row=i, homolog=pd.factorize(v.trace)[0]+1)
        used = loci[(loci.cell == r.cell) & (loci.chrom == r.chrom) & (loci.near > 1) & (abs(loci.mb-r.mb) > 20)].mb
        dna.append(v.assign(scored=v.mb.isin(used).astype(int))[['row', 'homolog', 'mb', 'x', 'y', 'z', 'scored']])
write(out/'example_cells.tsv', e)
write(out/'example_rna.tsv', pd.concat(rna).sort_values('row', kind='stable'))
write(out/'example_dna.tsv', pd.concat(dna).sort_values('row', kind='stable'))
print(e[['figure', 'example', 'section', 'cell', 'gene', 'chrom', 'error', 'line', 'line_loci', 'far']].to_string())
print(pd.concat(dna).groupby(['row', 'homolog']).size().unstack())
