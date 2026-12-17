"""Train the regressors that judge the appearance of RNA maxima, from mouse 1 only.

    python scripts/cortex_0_train_score.py data/raw/cortex OUTPUT_FOLDER [--repeats remove] [--check]

The trained regressors are distributed in models/cortex. --check compares with them.
Exact agreement needs the scikit-learn version given in requirements.txt.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from chromoloc import cortex, optics

SETTINGS = dict(max_iter=75, max_leaf_nodes=9, min_samples_leaf=150, learning_rate=.10, l2_regularization=2.,
                max_bins=255, random_state=817, early_stopping=False, categorical_features=None)


def targets(t, genes, pairs):
    """Closeness of each maximum to DNA near its gene, minus the mean over 15 rotations."""
    size = 300_000_000
    locus = np.sort((pairs.cell.to_numpy(np.int64)*32 + pairs.chrom)*size + pairs.mb*1e6)
    order = np.argsort((pairs.cell.to_numpy(np.int64)*32 + pairs.chrom)*size + pairs.mb*1e6)
    unit = t.cell_row.to_numpy(np.int64)*32 + t.chrom.to_numpy(np.int64)
    want = unit*size + genes.mid.to_numpy()[t.gene]
    j = np.searchsorted(locus, want)
    a, b = np.maximum(j-1, 0), np.minimum(j, len(locus)-1)
    near = np.where(abs(locus[a]-want) < abs(locus[b]-want), a, b)
    ok = np.flatnonzero((locus[near]//size == unit) & (abs(locus[near]-want) <= 2e6))
    d = pairs.iloc[order.iloc[near[ok]] if hasattr(order, 'iloc') else order[near[ok]]]
    y = np.stack([d.x1 + 1j*d.y1, d.x2 + 1j*d.y2], 1).astype('c8')
    x = t.x.to_numpy()[ok] + 1j*t.y.to_numpy()[ok]
    r = np.stack([abs(y - x[:, None]*np.exp(1j*k)).min(1) for k in 2*np.pi*np.arange(16)/16], 1)
    k = np.exp(-r*r/(2*.7**2))
    return ok, k[:, 0]-k[:, 1:].mean(1)


def arrays(models):
    """Five models as one table of nodes: feature (-1 in a leaf), threshold or value, left, right."""
    nodes, roots, bias = [], [], []
    start = 0
    for m in models:
        row = []
        for (tree,) in m._predictors:
            n = tree.nodes
            leaf = n['is_leaf'].astype(bool)
            nodes.append(np.column_stack([np.where(leaf, -1, n['feature_idx'].astype(int)), np.where(leaf, n['value'], n['num_threshold']),
                                          n['left']+start, n['right']+start]))
            row.append(start); start += len(n)
        roots.append(row); bias.append(m._baseline_prediction.item())
    return dict(nodes=np.vstack(nodes), roots=np.array(roots), bias=np.array(bias))


def train(t, rows, y, columns, fold):
    """Leave out one fifth of the chromosomes per model and, for fold >= 0, one fifth of the fields."""
    field, chrom = t.field.to_numpy()[rows] % 5, t.chrom.to_numpy()[rows] % 5
    x = t.loc[rows, columns]
    def one(c):
        k = (field != fold) & (chrom != c)
        return HistGradientBoostingRegressor(**SETTINGS).fit(x[k].to_numpy(float), y[k])
    with ThreadPoolExecutor(5) as pool:
        out = arrays(list(pool.map(one, range(5))))
    return dict(columns=np.array(columns), **out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('raw'); p.add_argument('out', type=Path); p.add_argument('--repeats', choices=['keep', 'remove'], default='keep')
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    genes, cells = optics.panel(), cortex.read_cells(a.raw, 0)
    rna = cortex.read_rna(a.raw, 0, genes)
    spots = cortex.dna_spots(cells, cortex.read_dna(a.raw, 0), set(rna.FOV_ID))
    if a.repeats == 'remove':
        rna = cortex.remove_repeats(rna, 0)
    ids, offset, xyz, gene = cortex.assign(cells, rna)
    t = optics.find_maxima(offset, xyz, gene, cells.FOV_ID.to_numpy()[ids], genes)
    t['cell_row'] = ids[t.cell]
    t = t[t.cell_row.isin(spots.cell.unique())].reset_index(drop=True)
    banks, name = dict(image=optics.IMAGE, ring=optics.RING), 'optics'
    if a.repeats == 'remove':
        t = optics.single_features(t, genes)
        banks, name = dict(main=optics.SINGLE), 'optics_single'
    rows, y = targets(t, genes, cortex.doublets(spots))
    print(len(rows), 'maxima with DNA near their gene', flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    final, folds = {}, {}
    for fold in (-1, 0, 1, 2, 3, 4):
        for k, columns in banks.items():
            for part, v in train(t, rows, y, columns, fold).items():
                if fold >= 0:
                    folds[f'f{fold}_{k}_{part}'] = v
                else:
                    final[('f-1_' if a.repeats == 'remove' else '') + f'{k}_{part}'] = v
        print('fold', fold, flush=True)
    np.savez_compressed(a.out/f'{name}.npz', **final); np.savez_compressed(a.out/f'{name}_folds.npz', **folds)
    if a.check:
        for f in (f'{name}.npz', f'{name}_folds.npz'):
            with np.load(a.out/f) as x, np.load(optics.MODELS/f) as z:
                print(f, 'identical' if set(x.files) == set(z.files) and all(np.array_equal(x[k], z[k]) for k in z.files)
                      else 'differs, largest change %g' % max(abs(x[k]-z[k]).max() if x[k].shape == z[k].shape else np.inf for k in z.files if 'columns' not in k))
