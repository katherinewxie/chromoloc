"""Build RNA maps of one motor cortex section and attach its DNA measurements.

    python scripts/cortex_1_prepare.py data/raw/cortex 1 work/cortex [--repeats keep|remove|strict]
"""
import argparse
import json
from pathlib import Path

from chromoloc import cortex

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('raw'); p.add_argument('section', type=int, choices=range(4)); p.add_argument('out', type=Path)
p.add_argument('--repeats', choices=['keep', 'remove', 'strict'], default='keep')
a = p.parse_args()
main, untraced, count = cortex.prepare(a.raw, a.section, a.repeats)
tag = '' if a.repeats == 'keep' else '_' + a.repeats
main.save(a.out/f'section{a.section}{tag}.npz')
if not tag:
    untraced.save(a.out/f'section{a.section}_untraced.npz')
(a.out/f'section{a.section}{tag}.json').write_text(json.dumps(count, indent=2, default=float) + '\n')
print(count)
