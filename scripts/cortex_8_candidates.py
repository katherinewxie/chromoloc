"""Tables for the additional checks, from the RNA and DNA of one motor cortex section.

    python scripts/cortex_8_candidates.py data/raw/cortex 1 work/pairs work/checks

Writes, for one section: the best pair of every eligible cell and gene that has DNA at the gene, the DNA
separation at each gene that supplied a pair, the same pairs after removal of repeated detections (four random
draws, and the strict rule), moments of the RNA of every cell by chromosome, and all maps with or without DNA.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from chromoloc import cortex, optics
from chromoloc import pairs as P

raw, section, work, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
genes, cells = optics.panel(), cortex.read_cells(raw, section)
chrom = genes.chrom.to_numpy()
kind = cortex._read(cortex._path(raw, section, 'cell'), {'cluster_class': cortex.pa.string()}).to_pandas().cluster_class
rna = cortex.read_rna(raw, section, genes)
loci = cortex.doublets(cortex.dna_spots(cells, cortex.read_dna(raw, section), set(cells.FOV_ID)))
selected = pd.read_csv(work/f'section{section}_pairs.tsv', sep='\t')
key = ['cell', 'gene']


def candidates(rna, single):
    ids, offset, xyz, gene = cortex.assign(cells, rna)
    maxima = optics.find_maxima(offset, xyz, gene, cells.FOV_ID.to_numpy()[ids], genes)
    score = (optics.score_single if single else optics.score)(maxima, genes, held_out_fields=cortex.MOUSE[section] == 1)
    q, n = P.find_pairs(maxima, score, genes, cutoff=1)
    q['cell'] = ids[q.cell]
    q.insert(0, 'section', section)
    return q, n, (ids, offset, xyz, gene, maxima, score)


def local(q):
    q = q.reset_index(drop=True)
    d = loci.assign(section=section)
    return q.join(P.local_match(q, d)[['error', 'reflected', 'dna_gap']])


q, n, (ids, offset, xyz, gene, maxima, score) = candidates(rna, False)
q = local(q)
q['field'], q['cls'] = cells.FOV_ID.to_numpy()[q.cell], kind.to_numpy()[q.cell]
count = pd.Series(1, index=pd.MultiIndex.from_arrays([np.repeat(ids, np.diff(offset)), genes.gene.to_numpy()[gene]], names=key)).groupby(level=key).size()
q['detections'] = count.reindex(pd.MultiIndex.from_frame(q[key])).to_numpy()
q = q.assign(eligible=n)
q[q.error.notna() | (q['rank'] <= P.CUTOFF)].to_parquet(out/f'section{section}_candidates.parquet', index=False)

# Separation of the two DNA copies at each gene that supplied pairs, whether or not its RNA formed two foci
rows = []
for g in selected.gene.unique():
    i = genes.index[genes.gene == g][0]
    d = loci[loci.chrom == chrom[i]].assign(lag=lambda t: abs(t.mb-genes.mid[i]*1e-6))
    d = d[d.lag <= 2].sort_values(['cell', 'lag'], kind='stable').drop_duplicates('cell')
    c = count.reindex(pd.MultiIndex.from_arrays([d.cell, [g]*len(d)])).fillna(0).to_numpy()
    rows.append(pd.DataFrame(dict(section=section, cell=d.cell.to_numpy(), gene=g, gap=np.hypot(d.x1-d.x2, d.y1-d.y2).to_numpy(), detections=c,
                                  selected=pd.MultiIndex.from_arrays([d.cell, [g]*len(d)]).isin(pd.MultiIndex.from_frame(selected[key])))))
t = pd.concat(rows, ignore_index=True)
t['field'], t['cls'] = cells.FOV_ID.to_numpy()[t.cell], kind.to_numpy()[t.cell]
t.to_parquet(out/f'section{section}_selection.parquet', index=False)

# The original cells and genes after removal of repeats
rows = []
for name, strict, draw in (('remove', False, 0), ('remove', False, 1), ('remove', False, 2), ('remove', False, 3), ('strict', True, 0)):
    r, n, _ = candidates(cortex.remove_repeats(rna, section, strict, draw), True)
    r['reselected'] = r['rank'] <= P.CUTOFF
    same = pd.MultiIndex.from_frame(r[key]).isin(pd.MultiIndex.from_frame(selected[key]))
    rows.append(local(r[same | r.reselected]).assign(view=name, draw=draw, original=same[same | r.reselected], eligible=n))
t = pd.concat(rows, ignore_index=True)
t['field'] = cells.FOV_ID.to_numpy()[t.cell]
t.to_parquet(out/f'section{section}_repeats.parquet', index=False)

# Sums of 1, x, y, xx, xy and yy over the RNA of each cell and chromosome
x, y = xyz[:, :2].T.astype(float)
i = np.repeat(np.arange(len(ids)), np.diff(offset))*21 + chrom[gene]
m = np.stack([np.bincount(i, w, len(ids)*21) for w in (np.ones(len(x)), x, y, x*x, x*y, y*y)], axis=1).reshape(len(ids), 21, 6)
np.savez_compressed(out/f'section{section}_moments.npz', cell=ids, moments=m.astype('f'))
maps, _ = cortex.rna_maps(ids, cells, offset, xyz, maxima, score, genes)
maps.assign(section=section, cls=kind.to_numpy()[maps.cell]).drop(columns='rms').to_parquet(out/f'section{section}_maps.parquet', index=False)
print(section, len(q), len(maps), 'done')
