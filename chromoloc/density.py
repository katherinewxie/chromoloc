"""The chromosome density: model, fitting and evaluation.

One *map* is one autosome in one cell. Its RNA maxima are the rows of
``Maps.sites`` and its DNA measurements are the rows of ``Maps.loci``.
The density at genomic position g is a mixture of Gaussians,

    f_g(x) = [phi_{a r}(x) + sum_{i,h} w_ih(g) phi_{s_h}(x - x_i)] / [1 + sum_{i,h} w_ih(g)]
    w_ih(g) = exp(-|g - g_i| / L_h) (b_h0 + b_h1 q_i + b_h2 q_i^2),   q_i = 10 clip(score_i, 0, 1)

with four chromosome-wide terms (L = infinity) and three local terms.
"""
import ctypes as ct
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import chndtr

from .native import library

WIDTH = np.array([.70, 1.15, 1.65, 2.10, .70, 1.15, 1.65])     # micrometers
DECAY = np.array([0, 0, 0, 0, 1/2, 1/12, 1/50])                # per megabase
# The order of the modes is shared with native/density.cpp.
MODES = ('regional', 'best_gene', 'best_maximum', 'chromosome', 'unscored')
RIDGE = 1e-5
UPPER = 10.


def basis(score):
    q = 10*np.clip(np.asarray(score, float), 0, 1)
    return np.stack([np.ones_like(q), q, q*q], axis=-1)


@dataclass(frozen=True)
class Model:
    """Fitted parameters. scale is a, coef has one row per term and one column per power of q."""
    scale: float
    coef: np.ndarray
    mode: str = 'regional'

    def __post_init__(self):
        coef = np.array(self.coef, float)
        if self.mode not in MODES or coef.shape != (len(WIDTH), 3) or not self.scale > 0:
            raise ValueError('Invalid model')
        if not np.isfinite(coef).all() or coef.min() < 0 or coef.max() > UPPER:
            raise ValueError('Weights must lie between 0 and 10')
        if self.mode == 'chromosome' and coef[4:].any() or self.mode == 'unscored' and coef[:, 1:].any():
            raise ValueError('Weights do not match the mode ' + self.mode)
        object.__setattr__(self, 'coef', coef)

    def to_dict(self):
        return dict(mode=self.mode, scale=float(self.scale), width_um=WIDTH.tolist(),
                    decay_per_mb=DECAY.tolist(), weights=self.coef.tolist())

    @classmethod
    def from_dict(cls, d):
        if not (np.allclose(d['width_um'], WIDTH) and np.allclose(d['decay_per_mb'], DECAY)):
            raise ValueError('Model was fitted with other widths or decay lengths')
        return cls(d['scale'], d['weights'], d['mode'])

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + '\n')

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def components(self, maxima, rms, mb):
        """Gaussian components of the map at one genomic position.

        maxima needs the columns x, y (micrometers from the cell center), score,
        mb (gene midpoint) and gene. rms is the root mean square distance of all
        RNA of the cell from its center. Returns x, y, sd and mass, summing to one.
        """
        m = maxima.reset_index(drop=True)
        if m.loc[m.score > 0, 'gene'].nunique() < 2:
            raise ValueError('A map needs positive maxima from at least two genes')
        lag = abs(m.mb.to_numpy(float) - mb)
        top = int(np.argmax(m.score.to_numpy()*np.exp(-lag/20)))
        if self.mode == 'best_gene':
            keep = (m.gene == m.gene[top]).to_numpy()
        elif self.mode == 'best_maximum':
            keep = np.arange(len(m)) == top
        else:
            keep = np.ones(len(m), bool)
        w = basis(m.score[keep]) @ self.coef.T * np.exp(-np.outer(lag[keep], DECAY))
        xy = m.loc[keep, ['x', 'y']].to_numpy(float)
        out = pd.DataFrame(np.vstack([[0., 0.], np.repeat(xy, len(WIDTH), axis=0)]), columns=['x', 'y'])
        out['sd'] = np.r_[self.scale*np.clip(rms, 2, 4), np.tile(WIDTH, len(xy))]
        mass = np.r_[1., w.ravel()]
        out['mass'] = mass/mass.sum()
        return out[out.mass > 0].reset_index(drop=True)


def evaluate_density(components, points):
    """Density per square micrometer at an array of points with last dimension two."""
    p = np.asarray(points, float)
    flat = p.reshape(-1, 2)
    var = np.square(components.sd.to_numpy())
    xy = components[['x', 'y']].to_numpy()
    amount = components.mass.to_numpy()/(2*np.pi*var)
    out = np.empty(len(flat))
    for i in range(0, len(flat), 4096):
        d = np.square(flat[i:i+4096, None] - xy).sum(2)
        out[i:i+4096] = np.exp(-.5*d/var) @ amount
    return out.reshape(p.shape[:-1])


# Data ----------------------------------------------------------------------

@dataclass
class Maps:
    """All maps of one section. Offsets delimit the rows of each map."""
    sites: np.ndarray          # x, y, score, Mb, gene index
    site_offset: np.ndarray
    loci: np.ndarray           # x1, y1, x2, y2, Mb
    locus_offset: np.ndarray
    rms: np.ndarray
    info: pd.DataFrame         # section, field, cell, chrom and any other columns
    near: np.ndarray = None    # distance from each locus to the closest panel gene, Mb

    def __post_init__(self):
        self.sites, self.loci = (np.ascontiguousarray(a, 'd') for a in (self.sites, self.loci))
        self.site_offset, self.locus_offset = (np.ascontiguousarray(a, 'i') for a in (self.site_offset, self.locus_offset))
        self.rms = np.ascontiguousarray(self.rms, 'd')
        self.near = np.full(len(self.loci), np.inf) if self.near is None else np.ascontiguousarray(self.near, 'd')
        for offset, table in ((self.site_offset, self.sites), (self.locus_offset, self.loci)):
            if (len(offset) != len(self.rms)+1 or offset[0] or offset[-1] != len(table)
                    or np.diff(offset).min() < 1 or table.shape[1] != 5 or not np.isfinite(table).all()):
                raise ValueError('Invalid map table')
        if self.rms.min() < 2 or self.rms.max() > 4:
            raise ValueError('The RNA size must be clipped to 2-4 micrometers')
        self.n = np.diff(self.locus_offset)
        self.owner = np.repeat(np.arange(len(self.n)), self.n)      # map of each locus
        self.xy = self.loci[:, :4].reshape(-1, 2, 2)
        self.r2 = np.square(self.xy).sum(2)

    def __len__(self):
        return len(self.rms)

    @property
    def chrom(self):
        return self.info.chrom.to_numpy()[self.owner]

    def mean(self, v):
        """Average a value per locus within each map."""
        return np.add.reduceat(v, self.locus_offset[:-1])/self.n

    def rotated(self):
        """Turn all RNA by half a turn about the cell center."""
        return Maps(self.sites*[-1, -1, 1, 1, 1], self.site_offset, self.loci, self.locus_offset,
                    self.rms, self.info, self.near)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, sites=self.sites, site_offset=self.site_offset, loci=self.loci,
                            locus_offset=self.locus_offset, rms=self.rms, near=self.near,
                            **{'info_'+k: self.info[k].to_numpy() for k in self.info})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            info = pd.DataFrame({k[5:]: f[k] for k in f.files if k.startswith('info_')})
            return cls(*(f[k] for k in ('sites', 'site_offset', 'loci', 'locus_offset', 'rms')), info, f['near'])


# Fitting -------------------------------------------------------------------

def _engine():
    lib = library('density')
    i, d = (np.ctypeslib.ndpointer(k, flags='C_CONTIGUOUS') for k in 'id')
    table = [ct.c_int, i, i, d, d]
    lib.design.argtypes = table + [ct.c_int, d, i]
    lib.objective.argtypes = [ct.c_int, ct.c_int, d, d, d, d, d]
    lib.order.argtypes = table + [d, d, ct.c_int, d, ct.c_int, d, d, d, d]
    lib.leading_genes.argtypes = table + [d, d, d]
    lib.other_chromosome.argtypes = [ct.c_int, i, i, i, i, d, d, d, d, d]
    return lib


def _tables(m):
    return len(m), m.site_offset, m.locus_offset, m.sites, m.loci


def design(m, mode):
    """Sums of kernels and weights per locus, and the leading maximum of each query."""
    out, top = np.empty((len(m.loci), 3, 21)), np.empty(len(m.loci), 'i')
    _engine().design(*_tables(m), MODES.index(mode), out, top)
    return out, top


def central(m, scale2):
    """Central Gaussian at both DNA positions. scale2 is a squared scale per locus or for all loci."""
    var = (np.broadcast_to(scale2, len(m.loci))*m.rms[m.owner]**2)[:, None]
    return np.exp(-.5*m.r2/var)/(2*np.pi*var)


def central_scale(m, keep):
    """Scale a of the central Gaussian. Every map has the same weight."""
    return np.sqrt(np.mean((m.mean(m.r2.mean(1))/(2*m.rms**2))[keep]))


def fit_weights(m, mode, base, keep, steps=20000):
    """Minimize the negative mean log score with bounded L-BFGS from zero."""
    a, _ = design(m, mode)
    mass = keep[m.owner]/m.n[m.owner]
    mass = np.ascontiguousarray(mass/mass.sum())
    base = np.ascontiguousarray(base)
    parts = np.empty((256, 22))
    units = np.tile([.03, .025, .008], 7)           # puts the three powers of q on one scale
    def f(z):
        w = z*units
        _engine().objective(len(parts), len(mass), a, base, mass, w, parts)
        v = parts.sum(0)
        return v[0] + RIDGE*(w @ w), (v[1:] + 2*RIDGE*w)*units
    r = minimize(f, np.zeros(21), jac=True, method='L-BFGS-B',
                 bounds=[(0., UPPER/u) for u in units],
                 options=dict(maxiter=steps, ftol=2e-12, gtol=1e-8, maxls=60))
    if not r.success:
        raise ArithmeticError('Fit did not converge: ' + str(r.message))
    return (r.x*units).clip(0, UPPER).reshape(7, 3)


def fit(m, mode, keep=None):
    keep = np.ones(len(m), bool) if keep is None else keep
    scale = central_scale(m, keep)
    return Model(scale, fit_weights(m, mode, central(m, scale**2), keep), mode)


# Evaluation ----------------------------------------------------------------

def _per_map(models, m):
    """Accept one model, or one model per map."""
    models = [models]*len(m) if isinstance(models, Model) else list(models)
    return (np.array([k.scale for k in models]), np.ascontiguousarray([k.coef for k in models]), models[0].mode)


def log_score(m, models, base=None, maps_for_rna=None):
    """Mean log density over the two DNA positions of each locus, in nats."""
    scale, coef, mode = _per_map(models, m)
    base = central(m, scale[m.owner]**2) if base is None else base
    a, _ = design(m if maps_for_rna is None else maps_for_rna, mode)
    t = np.einsum('njk,nk->nj', a, coef.reshape(-1, 21)[m.owner])
    return np.log(base + t[:, :2]).mean(1) - np.log1p(t[:, 2])


def leading_gene_scores(m, models):
    """Log score per locus when the leading 1, 2 and 4 genes are kept."""
    scale, coef, _ = _per_map(models, m)
    out = np.empty((len(m.loci), 3))
    _engine().leading_genes(*_tables(m), np.ascontiguousarray(central(m, scale[m.owner]**2)), coef, out)
    return out


def other_chromosome_score(m, models):
    """Mean score of each map's DNA under the maps of the other chromosomes of its cell."""
    scale, coef, mode = _per_map(models, m)
    if mode != 'chromosome':
        raise ValueError('Use the chromosome-wide model')
    source, target = [], []
    for ids in m.info.groupby(['field', 'cell'], sort=False).indices.values():
        a, b = np.meshgrid(ids, ids, indexing='ij')
        k = a != b
        source.append(a[k]); target.append(b[k])
    source, target = (np.ascontiguousarray(np.concatenate(v), 'i') for v in (source, target))
    out = np.empty(len(source))
    _engine().other_chromosome(len(source), target, source, m.site_offset, m.locus_offset, m.sites, m.loci,
                               np.ascontiguousarray(central(m, scale[m.owner]**2)), coef, out)
    n = np.bincount(target, minlength=len(m))
    return np.where(n > 0, np.bincount(target, out, len(m))/np.maximum(n, 1), np.nan)


# Bands of genomic separation, with a lower limit on the distance of both loci from any panel gene.
BANDS = {'2-5': (2, 5, 0), '5-10': (5, 10, 0), '10-20': (10, 20, 0), '20-40': (20, 40, 0), '40-80': (40, 80, 0),
         '>80': (80, np.inf, 0), '20-80': (20, 80, 0), '20-80, >5 from genes': (20, 80, 5),
         '20-80, >10 from genes': (20, 80, 10)}


def ordering(m, coef, mode, scale2, bands=BANDS):
    """Fraction of locus pairs assigned to the correct genomic positions, one column per band."""
    coef = np.ascontiguousarray(np.broadcast_to(coef, (len(m), 7, 3)))
    var = np.ascontiguousarray(np.broadcast_to(scale2, len(m.loci))*m.rms[m.owner]**2)
    low, high, reach = (np.array(v, 'd') for v in zip(*bands.values()))
    out = np.zeros((len(m), len(bands), 2))
    _engine().order(*_tables(m), var, coef, MODES.index(mode), m.near, len(bands), low, high, reach, out)
    with np.errstate(invalid='ignore', divide='ignore'):
        return pd.DataFrame(np.where(out[:, :, 0] > 0, out[:, :, 1]/out[:, :, 0], np.nan), columns=list(bands)), out[:, :, 0]


def disk_probability(m, models, radius=1.5, block=50000):
    """Predicted and observed probability of a disk around the leading maximum, per locus."""
    scale, coef, mode = _per_map(models, m)
    _, top = design(m, mode)
    center = m.sites[top, :2]
    seen = (np.linalg.norm(m.xy - center[:, None], axis=2) <= radius).mean(1)
    var = ((scale*m.rms)**2)[m.owner]
    inside = chndtr(radius**2/var, 2., np.square(center).sum(1)/var)
    total = np.ones(len(top))
    for start in range(0, len(top), block):
        rows = slice(start, start+block)
        owner = m.owner[rows]
        count = np.diff(m.site_offset)[owner]
        pos = np.repeat(np.arange(len(owner)), count)
        s = m.sites[np.arange(len(pos)) + np.repeat(m.site_offset[owner] - (count.cumsum()-count), count)]
        r2, where = np.unique(np.square(s[:, :2] - center[rows][pos]).sum(1), return_inverse=True)
        lag = abs(s[:, 3] - m.loci[rows, 4][pos])
        q = basis(s[:, 2])
        for h, (sd, rate) in enumerate(zip(WIDTH, DECAY)):
            w = (q*coef[owner[pos], h]).sum(1)*np.exp(-lag*rate)
            inside[rows] += np.bincount(pos, w*chndtr(radius**2/sd**2, 2., r2/sd**2)[where])
            total[rows] += np.bincount(pos, w)
    return inside/total, seen
