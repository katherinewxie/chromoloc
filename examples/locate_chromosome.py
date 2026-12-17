"""Predict where a chromosome lies in one cell, from a small table of RNA maxima.

    python examples/locate_chromosome.py

The same three steps work for your own data once you have maxima with scores. See
"Use it on your own data" in the README.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chromoloc.density import evaluate_density
from chromoloc.evaluate import Fitted

root = Path(__file__).resolve().parents[1]
maxima = pd.read_csv(root/'results/cortex/examples_rna.tsv', sep='\t')
maxima = maxima[(maxima.example == '90th percentile cell') & (maxima.chrom == 3)]
dna = pd.read_csv(root/'results/cortex/examples_dna.tsv', sep='\t')
dna = dna[(dna.example == '90th percentile cell') & (dna.chrom == 3)]

model = Fitted.load(root/'models/cortex/models.json').models['chromosome']
mixture = model.components(maxima, rms=maxima.rms.iloc[0], mb=50.)      # any position: this map is constant

u = np.linspace(-6, 6, 121)
grid = np.stack(np.meshgrid(u, u), axis=-1)
density = evaluate_density(mixture, grid)
y, x = np.unravel_index(density.argmax(), density.shape)
print(f'{maxima.gene.nunique()} genes, {len(maxima)} maxima')
print(f'probability on the grid: {density.sum()*(u[1]-u[0])**2:.3f}')
print(f'most likely position:    x = {u[x]:.1f}, y = {u[y]:.1f} micrometers from the cell center')
points = np.r_[dna[['x1', 'y1']].to_numpy(), dna[['x2', 'y2']].to_numpy()]
print(f'measured DNA, median:    x = {np.median(points[:, 0]):.1f}, y = {np.median(points[:, 1]):.1f}')
print(f'mean log density at DNA: {np.log(evaluate_density(mixture, points)).mean():.3f}')
