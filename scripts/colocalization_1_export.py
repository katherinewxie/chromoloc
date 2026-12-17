"""Write the sampled cells of a Xenium section as input for SCRIN and InSTAnT.

    python scripts/colocalization_1_export.py data/raw/xenium/GSM9730462.parquet work/colocalization/GSM9730462
"""
import sys
from pathlib import Path

import numpy as np

from chromoloc.colocalization import sample_cells

source, out = sys.argv[1], Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
d = sample_cells(source)
d.round({k: 4 for k in 'xyz'}).to_csv(f'{out}.csv', index=False)
print(len(d), 'transcripts', d.cell.nunique(), 'cells', d.gene.nunique(), 'genes')
# InSTAnT needs time and memory in proportion to genes squared times cells.
t = d[d.gene.isin(d.gene.value_counts().index[:500])]
cells = np.random.default_rng(20261216).permutation(np.sort(t.cell.unique()))[:800]
t = t[t.cell.isin(cells)].rename(columns=dict(cell='uID', x='absX', y='absY', z='absZ'))
t[['gene', 'uID', 'absX', 'absY', 'absZ']].to_csv(f'{out}_instant.csv', index=False)
