"""Find maxima of RNA density in cells and score how informative each one is.

Input is every assigned detection of one section. The score of a maximum combines
(1) two gradient-boosted regressors that judge its appearance, trained in one mouse
against DNA, (2) how often maxima of the same gene look compact in other imaging
fields of the section, and (3) how early the probes of the gene become available
during transcription. No DNA is used when a new section is scored.
"""
import ctypes as ct
from pathlib import Path

import numpy as np
import pandas as pd

from .native import library

DATA = Path(__file__).resolve().parents[1]/'data'
MODELS = Path(__file__).resolve().parents[1]/'models'/'cortex'
SITE = ('cell gene x y z raw n repeats ball tight total axial kernel spread nearest context distinct '
        'projected bg scale depth other dominated').split()
CROWD = 'very small medium large large2 largest smxy mdxy farxy closest'.split()
CROWD += [f'{r}_{k}' for r in ('inner', 'rim', 'outer') for k in ('count', 'shift', 'outward', 'tilt', 'cross')]
# Columns of the two regressors. The second adds RNA of other chromosomes around the maximum.
IMAGE = ('raw n repeats ball tight total axial kernel spread nearest context distinct projected bg scale depth '
         'other radius compact fraction').split()
RING = IMAGE + CROWD + 'shell1 shell2 shell3 logratio logmid logcore lognear logxy'.split()


def panel(path=DATA/'cortex_panel.tsv'):
    """Gene, chromosome, midpoint, transcript length and span, and probe visibility index."""
    return pd.read_csv(path, sep='\t')


def _lib():
    lib = library('optics')
    i, f, g, d = (np.ctypeslib.ndpointer(k, flags='C_CONTIGUOUS') for k in ('i', 'f', 'uint16', 'd'))
    lib.maxima.argtypes = [ct.c_int, i, f, g, i, f]
    lib.crowding.argtypes = [ct.c_int, i, f, i, i, f, f]
    lib.predict_trees.argtypes = [ct.c_int]*4 + [d, i, d, i, d, f]
    return lib


def find_maxima(offset, xyz, gene, field, genes):
    """Local maxima with the features used for scoring.

    offset delimits the detections of each cell, sorted by gene. xyz holds lateral
    displacements from the cell center in micrometers and the integer optical plane.
    """
    o, x, g = np.ascontiguousarray(offset, 'i'), np.ascontiguousarray(xyz, 'f'), np.ascontiguousarray(gene, 'uint16')
    if o[0] or o[-1] != len(g) or x.shape != (len(g), 3) or not np.isfinite(x).all() or (x[:, 2] != np.rint(x[:, 2])).any():
        raise ValueError('Expected finite positions on integer planes')
    chrom = np.ascontiguousarray(genes.chrom, 'i')
    out = np.empty((len(g), len(SITE)), 'f')
    n = _lib().maxima(len(o)-1, o, x, g, chrom, out)
    if n < 0:
        raise ValueError('Sort the detections of each cell by gene')
    v = pd.DataFrame(out[:n], columns=SITE)
    for k in ('cell', 'gene', 'raw', 'n', 'repeats', 'ball', 'tight', 'total', 'axial', 'context', 'distinct',
              'projected', 'bg', 'dominated'):
        v[k] = v[k].astype('i' if k == 'cell' else 'uint16')     # keeps derived features in single precision
    t = v[v.dominated == 0].reset_index(drop=True)
    crowd = np.empty((len(t), len(CROWD)), 'f')
    _lib().crowding(len(o)-1, np.r_[0, np.bincount(v.cell, minlength=len(o)-1).cumsum()].astype('i'),
                    np.ascontiguousarray(v[['x', 'y', 'z']], 'f'), chrom[v.gene],
                    np.ascontiguousarray(v.dominated, 'i'), np.ascontiguousarray(v.depth, 'f'), crowd)
    h = pd.DataFrame(crowd, columns=CROWD)
    h['shell1'], h['shell2'], h['shell3'] = h.small-h.very, h.medium-h.small, h.large-h.medium
    for name, a, b in (('logratio', 'medium', 'outer_count'), ('logmid', 'shell2', 'outer_count'),
                       ('logcore', 'small', 'outer_count'), ('lognear', 'shell1', 'outer_count'),
                       ('logxy', 'mdxy', 'farxy')):
        h[name] = np.log(h[a]+1.) - np.log(h[b]+1.)
    t['radius'] = np.hypot(t.x, t.y)
    t['chrom'] = chrom[t.gene]
    t['field'] = np.asarray(field)[t.cell]
    t['length'] = genes.length.to_numpy(float)[t.gene]
    t = pd.concat([t, h], axis=1)
    t['compact'] = t.kernel/(1.+t.context)
    t['fraction'] = t.kernel/t.n
    return t


def gene_quality(t):
    """Weight of each gene, from the other four fifths of the imaging fields in the same section."""
    compact = (t.kernel+t.repeats > 2.2) & (t.radius/5. < .7) & (abs(t.depth) < 1.2)
    z = pd.DataFrame(dict(gene=t.gene, cell=t.cell, fold=t.field % 5, tight=(t.kernel > 1.1) | (t.repeats >= 2),
                          triple=t.repeats >= 3, spread=t.spread.clip(upper=1), compact=compact))
    length = np.log1p(t.groupby('gene').length.mean())
    out = np.full(len(t), .05)
    for j in np.unique(z.fold):
        test, a = z.fold == j, z[z.fold != j]
        if not len(a):
            continue
        count = a.groupby(['gene', 'cell'], sort=False).compact.sum()
        cells = count.groupby(level='gene').size()
        two, three = ((count >= k).groupby(level='gene').mean() for k in (2, 3))
        b = a[a.tight].groupby('gene')
        n = b.size()
        triple = (b.triple.mean()*n + 3)/(n + 150)
        third = (three*cells + 2)/(two*cells + 12)
        body = np.exp(.4*(np.clip(length, 10., 14.) - 12.5))
        w = .08*np.sqrt(triple/.02)*np.sqrt(.25/third)*np.sqrt(.12/b.spread.mean().clip(.05, .3))*body
        out[test] = w.clip(.008, .4).reindex(t.gene.to_numpy()[test]).fillna(.05)
    return out


def predict_trees(t, name, bank):
    """Evaluate five regressors. Each chromosome group uses the one trained without it."""
    x = np.ascontiguousarray(t[list(bank[name+'_columns'])], 'd')
    roots, nodes = np.ascontiguousarray(bank[name+'_roots'], 'i'), np.ascontiguousarray(bank[name+'_nodes'], 'd')
    out = np.empty(len(t), 'f')
    status = _lib().predict_trees(*x.shape, roots.shape[1], len(nodes), x, np.ascontiguousarray(t.chrom % 5, 'i'),
                                  np.ascontiguousarray(bank[name+'_bias'], 'd'), roots, nodes, out)
    if status:
        raise ValueError('Invalid regression tree')
    return out


def load_bank(path, fold=None):
    prefix = '' if fold is None else f'f{fold}_'
    with np.load(path, allow_pickle=False) as f:
        return {k[len(prefix):]: f[k] for k in f.files if k.startswith(prefix)}


def score(t, genes, held_out_fields=False):
    """Score of each maximum. Use held_out_fields for the mouse that trained the regressors."""
    image = np.empty((2, len(t)), 'f')
    fold = t.field.to_numpy() % 5
    for j in range(5) if held_out_fields else [None]:
        bank = load_bank(MODELS/('optics_folds.npz' if held_out_fields else 'optics.npz'), j)
        k = np.ones(len(t), bool) if j is None else fold == j
        for i, name in enumerate(('image', 'ring')):
            image[i, k] = predict_trees(t[k], name, bank)
    def available(v):
        return (1e4+v)/(1.1e5+v)
    g = t.gene.to_numpy()
    return (.5*(image[0]+image[1])*(gene_quality(t)/.08)*available(genes.minbit_lag.to_numpy(float)[g])
            / available(.3*genes.span.to_numpy(float)[g]))


# The view without repeated detections has its own regressors. -------------------

SINGLE = ('n ball tight kernel spread nearest context distinct projected bg scale radius compact fraction absdepth '
          'medium large small shell1 shell2 logratio logcore logmid inner_count rim_count outer_count '
          'length span minbit_lag').split()


def single_features(t, genes):
    t = t.copy()
    t['absdepth'] = abs(t.depth)
    for k in ('span', 'minbit_lag'):
        t[k] = genes[k].to_numpy(float)[t.gene]
    return t


def score_single(t, genes, held_out_fields=False):
    t = single_features(t, genes)
    if not held_out_fields:
        return predict_trees(t, 'main', load_bank(MODELS/'optics_single.npz', -1)).astype(float)
    out = np.empty(len(t))
    fold = t.field.to_numpy() % 5
    for j in range(5):
        out[fold == j] = predict_trees(t[fold == j], 'main', load_bank(MODELS/'optics_single_folds.npz', j))
    return out
