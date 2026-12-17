"""Fit all densities in mouse 1, and write its held-out-field scores.

    python scripts/cortex_2_fit.py work/cortex results/cortex [--models models/cortex]

Mice 2 and 3 are never opened here.
"""
import argparse
import json
from pathlib import Path

from chromoloc import evaluate
from chromoloc.density import Maps

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('maps', type=Path); p.add_argument('results', type=Path); p.add_argument('--models', type=Path, required=True)
p.add_argument('--repeats', choices=['keep', 'remove', 'strict'], default='keep')
a = p.parse_args()
tag = '' if a.repeats == 'keep' else '_' + a.repeats
m = Maps.load(a.maps/f'section0{tag}.npz')
fold = m.info.field.to_numpy() % 5

final = evaluate.fit_all(m, fold >= 0)
final.save(a.models/f'models{tag}.json')
held = {j: evaluate.fit_all(m, fold != j) for j in range(5)}
table = evaluate.per_map(m, [held[j] for j in fold])
evaluate.write(a.results/f'mouse1_held_out{tag}.tsv', evaluate.summarize(table.assign(mouse=1)))
print(json.dumps({k: v.to_dict()['weights'] for k, v in final.models.items()}))
