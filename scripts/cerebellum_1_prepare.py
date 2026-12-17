"""Build maps of one cerebellum replicate.

    python scripts/cerebellum_1_prepare.py data/raw/cerebellum 1 work/cerebellum
"""
import argparse
from pathlib import Path

from chromoloc import cerebellum as cb

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('raw', type=Path); p.add_argument('replicate', type=int, choices=[1, 2]); p.add_argument('out', type=Path)
a = p.parse_args()
rna = cb.read_rna(a.raw, a.replicate, cb.gene_table(a.raw))
dna = cb.read_dna_replicate1(a.raw) if a.replicate == 1 else cb.read_dna_replicate2(a.raw)
m = cb.build(rna, dna)
m.save(a.out/f'replicate{a.replicate}.npz')
print('maps', len(m), 'nuclei', len(m.info[['field', 'cell']].drop_duplicates()), 'genes', rna.gene.nunique())
