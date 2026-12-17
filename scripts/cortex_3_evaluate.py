"""Score mice 2 and 3 with the models fitted in mouse 1.

    python scripts/cortex_3_evaluate.py work/cortex results/cortex --models models/cortex
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from chromoloc import cortex, evaluate, optics
from chromoloc.density import Maps

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('maps', type=Path); p.add_argument('results', type=Path); p.add_argument('--models', type=Path, required=True)
p.add_argument('--repeats', choices=['keep', 'remove', 'strict'], default='keep')
a = p.parse_args()
tag = '' if a.repeats == 'keep' else '_' + a.repeats
fitted = evaluate.Fitted.load(a.models/f'models{tag}.json')


def score(change=lambda m: m, suffix=tag):
    out = []
    for s in (1, 2, 3):
        m = change(Maps.load(a.maps/f'section{s}{suffix}.npz'))
        out.append(evaluate.per_map(m, fitted).assign(mouse=cortex.MOUSE[s]))
        print('section', s, len(m), flush=True)
    return pd.concat(out, ignore_index=True)


t = score()
tables = [evaluate.summarize(t), evaluate.summarize(t[t.top_score >= .15], 'top score at least 0.15')]
sections = pd.concat([evaluate.summarize(d.assign(mouse=f'{d.mouse.iloc[0]}, section {s}')) for s, d in t.groupby('section')])
evaluate.write(a.results/f'sections{tag}.tsv', sections)
if not tag:
    number = t.select_dtypes('float').columns
    t.astype({k: 'float32' for k in number}).to_parquet(a.results/'per_map.parquet', index=False, compression='zstd')
    genes = optics.panel()
    tables.append(evaluate.summarize(score(lambda m: cortex.without_gene(m, 'Grm8', genes)), 'without Grm8'))
    tables.append(evaluate.summarize(score(suffix='_untraced'), 'ignoring trace labels'))
    pd.DataFrame([json.loads((a.maps/f'section{s}.json').read_text()) for s in range(4)]).to_csv(
        a.results/'counts.tsv', sep='\t', index=False)
evaluate.write(a.results/f'estimates{tag}.tsv', pd.concat(tables, ignore_index=True))
