"""Find pairs of RNA foci in one motor cortex section, then collect the DNA of the same cells.

    python scripts/cortex_5_find_pairs.py data/raw/cortex 1 work/pairs [--repeats keep|remove|strict]
"""
import argparse
import json
from pathlib import Path

from chromoloc import pairs

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('raw'); p.add_argument('section', type=int, choices=range(4)); p.add_argument('out', type=Path)
p.add_argument('--repeats', choices=['keep', 'remove', 'strict'], default='keep')
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
name = f'section{a.section}' + ('' if a.repeats == 'keep' else '_' + a.repeats)
found, detections, cells, genes, count = pairs.locate(a.raw, a.section, a.repeats)
found.to_csv(a.out/f'{name}_pairs.tsv', sep='\t', index=False)          # complete before any DNA is read
spots, loci = pairs.reference(found, cells, genes, a.raw, a.section)
loci.to_parquet(a.out/f'{name}_loci.parquet', index=False, compression='zstd')
if a.repeats == 'keep':
    detections.to_parquet(a.out/f'{name}_rna.parquet', index=False, compression='zstd')
    spots.to_parquet(a.out/f'{name}_spots.parquet', index=False, compression='zstd')
(a.out/f'{name}.json').write_text(json.dumps(count, indent=2) + '\n')
print(count)
