"""Fit on replicate 1 and score replicate 2.

    python scripts/cerebellum_2_evaluate.py work/cerebellum results/cerebellum --model models/cerebellum/model.json [--fit]

Without --fit the stored parameters are used. In the study, replicate 2 was scored
once, after the parameters and the criteria had been recorded.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chromoloc import cerebellum as cb
from chromoloc.density import Maps, Model
from chromoloc.evaluate import write
from chromoloc.position import AveragePosition

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('maps', type=Path); p.add_argument('results', type=Path); p.add_argument('--model', type=Path, required=True)
p.add_argument('--fit', action='store_true')
a = p.parse_args()
m = Maps.load(a.maps/'replicate1.npz')
field = m.info.field.to_numpy()
parts = []
for f in np.unique(field):                      # each field is scored by a model fitted on the others
    parts.append(cb.per_map(m, *cb.fit(m, field != f))[field == f])
write(a.results/'replicate1.tsv', cb.summarize(pd.concat(parts), 'replicate 1, held-out field'))
if a.fit:
    models, position = cb.fit(m, np.ones(len(m), bool))
    t = position.to_frame()
    a.model.parent.mkdir(parents=True, exist_ok=True)
    a.model.write_text(json.dumps(dict(models={k: v.to_dict() for k, v in models.items()}, default=models['regional'].scale**2,
                                       position={k: t[k].tolist() for k in t})) + '\n')
d = json.loads(a.model.read_text())
q = d['position']
position = AveragePosition(pd.Series(q['scale2'], index=pd.MultiIndex.from_arrays([q['chrom'], q['mb']])), np.full(23, d['default']))
m = Maps.load(a.maps/'replicate2.npz')
t = cb.per_map(m, {k: Model.from_dict(v) for k, v in d['models'].items()}, position)
t.astype({k: 'float32' for k in t.select_dtypes('float')}).to_parquet(a.results/'per_map.parquet', index=False, compression='zstd')
s = cb.summarize(t, 'replicate 2')
write(a.results/'replicate2.tsv', s)
print(s[['name', 'maps', 'estimate', 'lo', 'hi', 'by_field']].to_string(index=False))
