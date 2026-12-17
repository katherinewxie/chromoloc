"""Share of colocalized gene pairs that come from one chromosome.

    python scripts/colocalization_3_evaluate.py work/colocalization ncbiRefSeqCurated.txt.gz results/colocalization/shares.tsv
"""
import sys
from pathlib import Path

import pandas as pd

from chromoloc import colocalization as co
from chromoloc.evaluate import write

folder, genes = Path(sys.argv[1]), co.gene_positions(sys.argv[2])
rows, bands = [], []
for s in ('GSM9730462', 'GSM9939628'):
    used = pd.read_csv(folder/f'{s}_instant_p.csv', usecols=[0]).iloc[:, 0].astype(str)
    rows.append(co.evaluate_scrin(folder/f'{s}_scrin.csv', genes, used).assign(section=s, tool='SCRIN'))
    rows.append(co.evaluate_instant(folder/f'{s}_instant_p.csv', genes).assign(section=s, tool='InSTAnT'))
    bands.append(co.by_distance(folder/f'{s}_scrin.csv', genes).assign(section=s))
t = pd.concat(rows)[['section', 'tool', 'genes', 'direction', 'order', 'top', 'pairs', 'same', 'tested', 'far_same', 'far_tested', 'far_ratio', 'far_p']]
write(sys.argv[3], t)
write(Path(sys.argv[3]).with_name('by_distance.tsv'), pd.concat(bands)[['section', 'distance', 'tested', 'called', 'fold']])
print(t.round(3).to_string(index=False)); print(pd.concat(bands).round(3).to_string(index=False))
