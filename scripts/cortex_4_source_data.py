"""Small tables behind the figures: two example cells and the distribution of gains over maps.

    python scripts/cortex_4_source_data.py work/cortex results/cortex

The examples are fixed by a rule. Among cells of mouse 2 with at least 12 measured
chromosomes, take the cells whose mean gain over average position is closest to the
median and to the 90th percentile. In each, show the three chromosomes with most genes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from chromoloc import optics
from chromoloc.density import Maps
from chromoloc.evaluate import write

maps, out = map(Path, sys.argv[1:])
t = pd.read_parquet(out/'per_map.parquet')
t['gain'] = t.chromosome - t.position
edges = np.r_[-np.inf, np.linspace(-1.5, 2.5, 81), np.inf]
hist = [pd.DataFrame(dict(mouse=k, comparison=name, low=edges[:-1], high=edges[1:], maps=np.histogram(v, edges)[0]))
        for k, d in t.groupby('mouse') for name, v in (('chromosome - position', d.gain), ('regional - best gene', d.regional-d.best_gene))]
write(out/'histogram.tsv', pd.concat(hist))

m = Maps.load(maps/'section1.npz')
d = t[t.section == 1].reset_index(drop=True)
assert (d.cell == m.info.cell).all() and (d.chrom == m.info.chrom).all()
cells = d.groupby(['field', 'cell']).gain.agg(['size', 'mean'])
cells = cells[cells['size'] >= 12]
names = optics.panel().gene
rna, dna = [], []
for label, q in (('median cell', .5), ('90th percentile cell', .9)):
    field, cell = (cells['mean'] - cells['mean'].quantile(q)).abs().idxmin()
    pick = d[(d.field == field) & (d.cell == cell)].nlargest(3, ['genes', 'top_score'])
    for i in sorted(pick.index):
        s = m.sites[m.site_offset[i]:m.site_offset[i+1]]
        l = m.loci[m.locus_offset[i]:m.locus_offset[i+1]]
        key = dict(example=label, field=field, cell=cell, chrom=d.chrom[i])
        rna.append(pd.DataFrame(dict(**key, gene=names[s[:, 4].astype(int)].to_numpy(), mb=s[:, 3], x=s[:, 0], y=s[:, 1],
                                     score=s[:, 2], rms=m.rms[i], cell_gain=cells['mean'][field, cell], map_gain=d.gain[i])))
        dna.append(pd.DataFrame(dict(**key, mb=l[:, 4], x1=l[:, 0], y1=l[:, 1], x2=l[:, 2], y2=l[:, 3])))
write(out/'examples_rna.tsv', pd.concat(rna)); write(out/'examples_dna.tsv', pd.concat(dna))

loci = t.groupby('mouse')[[c for c in t if c.startswith('reach_loci:')]].sum()
loci = loci.div(loci.sum(1), axis=0).rename(columns=lambda c: c.split(':')[1]).stack().rename('share')
write(out/'loci_by_distance.tsv', loci.rename_axis(['mouse', 'distance']).reset_index())
