"""Compare pairs of RNA foci with DNA. Mouse 1 sets the parameters, mice 2 and 3 are evaluated.

    python scripts/cortex_6_evaluate_pairs.py work/pairs results/pairs --model models/cortex/pairs.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chromoloc import pairs as P
from chromoloc.evaluate import write

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('work', type=Path); p.add_argument('results', type=Path); p.add_argument('--model', type=Path, required=True)
p.add_argument('--repeats', choices=['keep', 'remove', 'strict'], default='keep')
a = p.parse_args()
tag = '' if a.repeats == 'keep' else '_' + a.repeats
BANDS = [*P.BANDS, 'other']


def load(sections):
    q = pd.concat([pd.read_csv(a.work/f'section{s}{tag}_pairs.tsv', sep='\t') for s in sections], ignore_index=True)
    return q, pd.concat([pd.read_parquet(a.work/f'section{s}{tag}_loci.parquet') for s in sections], ignore_index=True)


# Mouse 1: one axis model for each genomic range and predictor, and the radius of the rule with one focus
q, loci = load([0])
x, y, far = P.rna_axes(q), P.dna_axes(q, loci), P.far_apart(q)
models = {b: {k: P.AxisModel.fit(x[k], far, y[b]) for k in x} for b in BANDS}
one = P.partition(q, loci)[[f'one, {r}' for r in P.RADII]].mean().idxmax()
a.model.parent.mkdir(parents=True, exist_ok=True)
a.model.with_name(a.model.stem+tag+'.json').write_text(json.dumps(dict(radius=float(one[5:]), axis={
    b: {k: dict(mean=m.mean.tolist(), weights=m.weights) for k, m in v.items()} for b, v in models.items()}), indent=1) + '\n')

# Mice 2 and 3
q, loci = load([1, 2, 3])
x, y, far = P.rna_axes(q), P.dna_axes(q, loci), P.far_apart(q)
t = q.join(P.local_match(q, loci)).join(P.match_by_distance(q, loci).add_prefix('match:'))
t['far'] = far
t['match'] = (t.error <= P.TOLERANCE).where(t.error.notna()).astype(float)
t['match_reflected'] = (t.reflected <= P.TOLERANCE).where(t.error.notna()).astype(float)
t = t.join(P.partition(q, loci)[['loci', 'line', 'line_other', one]].rename(columns={one: 'one', 'loci': 'line_loci'}))
t = t.join(P.separation(q, loci))
for b in BANDS:
    for mouse in (2, 3):
        k = (q.mouse == mouse).to_numpy()
        center = np.nanmean(y[b][k], 0)
        t.loc[k, f'axis:{b}:variance'] = ((y[b][k]-center)**2).sum(1)
    for name, m in models[b].items():
        t[f'axis:{b}:{name}'] = ((y[b]-m.predict(x[name], far))**2).sum(1)
t['axis:projection'] = (x['foci']*y['5-20']).sum(1)                   # mean squared cosine between the RNA and DNA axes
t['axis:projection_radial'] = (x['radial']*y['5-20']).sum(1)
t['axis:projection_other'] = (x['foci']*y['other']).sum(1)
write(a.results/f'per_pair{tag}.tsv', t)

rows = []
for mouse in (2, 3):
    for subset, k in (('all', q.gene.notna()), ('without Grm8', q.gene != 'Grm8'), ('Grm8', q.gene == 'Grm8')):
        d = t[(q.mouse == mouse) & k]
        s, f = d.section, d.field

        def add(name, v):
            rows.append(dict(mouse=mouse, subset=subset, name=name, **v))
        for name in ('match', 'match_reflected', 'line', 'line_other', 'one', 'axis:projection', 'axis:projection_radial', 'axis:projection_other'):
            add(name, P.mean(d[name], s, f))
        add('match - reflected', P.mean(d.match-d.match_reflected, s, f))
        for c in d:
            if c.startswith('match:'):
                add(c, P.mean(d[c], s, f))
        add('line - one', P.mean(d.line-d.one, s, f)); add('line - other', P.mean(d.line-d.line_other, s, f))
        for b in BANDS:
            v = d[f'axis:{b}:variance']
            for n in ('foci', 'radial'):
                add(f'R2, {b}, {n}', P.ratio(v-d[f'axis:{b}:{n}'], v, s, f))
            add(f'R2, {b}, foci - radial', P.ratio(d[f'axis:{b}:radial']-d[f'axis:{b}:foci'], v, s, f))
        for n in ('gap', 'close', 'any'):
            for o in ('', '_other'):
                for g, l in ((0, 'near'), (1, 'far')):
                    add(f'{n}{o}, {l}', P.mean(d[n+o].where(d.far == g), s, f))
                add(f'{n}{o}, near - far', P.contrast(d[n+o], 1-d.far, s, f))
            add(f'{n}, near - far, over other', P.contrast(d[n]-d[n+'_other'], 1-d.far, s, f))
            for g, l in ((0, 'near'), (1, 'far')):
                add(f'{n}, own - other, {l}', P.mean((d[n]-d[n+'_other']).where(d.far == g), s, f))
write(a.results/f'estimates{tag}.tsv', pd.DataFrame(rows))
if not tag:
    pd.DataFrame([json.loads((a.work/f'section{s}.json').read_text()) for s in range(4)]).to_csv(a.results/'counts.tsv', sep='\t', index=False)
