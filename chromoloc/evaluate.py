"""Fit the full set of models on one mouse and score every map of another."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import density
from .density import MODES, Maps, Model
from .position import AveragePosition
from .stats import field_interval

REACH = {'1-2': (1, 2), '2-5': (2, 5), '5-10': (5, 10), '10-20': (10, 20), '>20': (20, np.inf)}
# name: (first score, second score). A positive gain favors the first.
GAINS = {
    'chromosome - position': ('chromosome', 'position'),
    'chromosome - rotated': ('chromosome', 'rotated'),
    'chromosome - other chromosomes': ('chromosome_with_others', 'other_chromosomes'),
    'chromosome - center': ('chromosome', 'center'),
    'regional - position': ('regional', 'position'),
    'regional - center': ('regional', 'center'),
    'regional - best gene': ('regional', 'best_gene'),
    'regional - best maximum': ('regional', 'best_maximum'),
    'regional - unscored': ('regional', 'unscored'),
    'regional - chromosome': ('regional', 'chromosome'),
    'regional - one gene kept': ('regional', 'one_gene'),
    'regional - two genes kept': ('regional', 'two_genes'),
    'regional - four genes kept': ('regional', 'four_genes'),
    'position - center': ('position', 'center'),
    'combined - position': ('combined_regional', 'position'),
    'combined - regional': ('combined_regional', 'regional'),
    'combined - combined chromosome': ('combined_regional', 'combined_chromosome'),
}
# Paired differences in ordering accuracy
ORDERS = [('regional', 'best_gene'), ('regional', 'position'), ('combined_regional', 'position'),
          ('combined_regional', 'combined_chromosome')]


@dataclass
class Fitted:
    models: dict                # one Model per mode
    position: AveragePosition
    combined: dict              # weights of models whose central Gaussian is the average position

    def save(self, path):
        t = self.position.to_frame()
        d = dict(models={k: m.to_dict() for k, m in self.models.items()},
                 combined={k: w.tolist() for k, w in self.combined.items()},
                 position=dict(default=np.nan_to_num(self.position.default).tolist(), chrom=t.chrom.tolist(), mb=t.mb.tolist(), scale2=t.scale2.tolist()))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(d) + '\n')

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        q = d['position']
        s = pd.Series(q['scale2'], index=pd.MultiIndex.from_arrays([q['chrom'], q['mb']]))
        return cls({k: Model.from_dict(m) for k, m in d['models'].items()}, AveragePosition(s, q['default']),
                   {k: np.array(w) for k, w in d['combined'].items()})


def fit_all(m, keep):
    """Every model sees the same maps with the same weights."""
    models = {k: density.fit(m, k, keep) for k in MODES}
    # The combined model is fitted around widths that were estimated without the same fields.
    fold = m.info.field.to_numpy() % 5
    scale2 = np.empty(len(m.loci))
    for j in np.unique(fold[keep]):
        rows = fold[m.owner] == j
        scale2[rows] = AveragePosition.fit(m, keep & (fold != j)).scale2(m)[rows]
    scale2[~keep[m.owner]] = 1.
    base = density.central(m, scale2)
    combined = {k: density.fit_weights(m, k, base, keep) for k in ('regional', 'chromosome')}
    return Fitted(models, AveragePosition.fit(m, keep), combined)


def per_map(m, fitted):
    """All scores of each map. fitted is one Fitted, or one per map for held-out evaluation."""
    each = [fitted]*len(m) if isinstance(fitted, Fitted) else fitted
    pick = {k: [f.models[k] for f in each] for k in MODES}
    scale2 = np.array([k.scale for k in pick['regional']])[m.owner]**2
    place = np.empty(len(m.loci))
    for f in {id(f): f for f in each}.values():
        k = np.array([g is f for g in each])[m.owner]
        place[k] = f.position.scale2(m)[k]
    around = density.central(m, place)
    locus = {k: density.log_score(m, v) for k, v in pick.items()}
    locus['center'] = np.log(density.central(m, scale2)).mean(1)
    locus['position'] = np.log(around).mean(1)
    locus['rotated'] = density.log_score(m, pick['chromosome'], maps_for_rna=m.rotated())
    combined = {k: np.stack([f.combined[k] for f in each]) for k in ('regional', 'chromosome')}
    for k, w in combined.items():
        locus['combined_'+k] = density.log_score(m, [Model(1., c, k) for c in w], base=around)
    for k, v in zip(('one_gene', 'two_genes', 'four_genes'), density.leading_gene_scores(m, pick['regional']).T):
        locus[k] = v
    out = m.info.copy()
    for k, v in locus.items():
        out[k] = m.mean(v)
    out['other_chromosomes'] = density.other_chromosome_score(m, pick['chromosome'])
    out['chromosome_with_others'] = out.chromosome.where(out.other_chromosomes.notna())
    predicted, observed = density.disk_probability(m, pick['regional'])
    out['disk_predicted'], out['disk_observed'] = m.mean(predicted), m.mean(observed)
    # Regional gain by distance of a locus from the closest panel gene
    gain = locus['regional'] - locus['chromosome']
    for name, (lo, hi) in REACH.items():
        k = (m.near > lo) & (m.near <= hi)
        n = np.bincount(m.owner[k], minlength=len(m))
        out['reach:'+name] = np.where(n > 0, np.bincount(m.owner[k], gain[k], len(m))/np.maximum(n, 1), np.nan)
        out['reach_loci:'+name] = n
    flat = np.zeros((len(m), 7, 3))
    turned = m.rotated()
    coef = {k: np.stack([q.coef for q in v]) for k, v in pick.items()}
    for name, args in {'regional': (m, coef['regional'], 'regional', scale2), 'best_gene': (m, coef['best_gene'], 'best_gene', scale2),
                       'best_maximum': (m, coef['best_maximum'], 'best_maximum', scale2),
                       'rotated': (turned, coef['regional'], 'regional', scale2), 'position': (m, flat, 'regional', place),
                       'combined_regional': (m, combined['regional'], 'regional', place),
                       'combined_chromosome': (m, combined['chromosome'], 'regional', place)}.items():
        t, _ = density.ordering(*args)
        for band in t:
            out[f'{name}:order:{band}'] = t[band]
    return out


def summarize(t, subset='all'):
    """Estimates with 95% field intervals for each mouse."""
    rows = []
    for mouse, d in t.groupby('mouse'):
        def add(kind, name, v):
            rows.append(dict(mouse=mouse, subset=subset, kind=kind, name=name, **field_interval(v, d.section, d.field),
                             positive=float(np.mean(v.dropna() > 0))))
        for name, (a, b) in GAINS.items():
            if a in d and b in d:
                add('gain', name, d[a]-d[b])
        for c in d:
            if c.startswith('reach:'):
                add('gain by distance to gene', c[6:], d[c])
            if ':order:' in c:
                add('order accuracy', c.replace(':order:', ', ') + ' Mb', d[c])
        for a, b in ORDERS:
            for band in density.BANDS:
                x, y = (f'{k}:order:{band}' for k in (a, b))
                if x in d:
                    add('order difference', f'{a} - {b}, {band} Mb', d[x]-d[y])
        add('disk', 'predicted', d.disk_predicted); add('disk', 'observed', d.disk_observed)
        add('disk', 'predicted - observed', d.disk_predicted-d.disk_observed)
    return pd.DataFrame(rows)


def write(path, t):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(path, sep='\t', index=False, float_format='%.8g', na_rep='NA')
