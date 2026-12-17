"""Confidence intervals for means over maps."""
import numpy as np
import pandas as pd
from scipy.stats import t as student


def field_interval(value, section, field):
    """Mean over maps with a 95% interval clustered by imaging field, stratified by section."""
    d = pd.DataFrame(dict(v=np.asarray(value, float), s=np.asarray(section), f=np.asarray(field))).dropna()
    g = d.groupby(['s', 'f']).v.agg(['sum', 'size']).reset_index()
    n, mean = g['size'].sum(), g['sum'].sum()/g['size'].sum()
    g['e'] = g['sum'] - mean*g['size']
    var = df = 0
    for _, e in g.groupby('s').e:
        var += e.var(ddof=1)*len(e)
        df += len(e)-1
    half = np.sqrt(var)/n*student.ppf(.975, df)
    return dict(maps=n, fields=len(g), estimate=mean, lo=mean-half, hi=mean+half)


def cell_bootstrap(value, field, cell, draws=2000, seed=1):
    """Mean over maps with a 95% percentile interval from resampling cells."""
    rng = np.random.default_rng(seed) if not isinstance(seed, np.random.Generator) else seed
    d = pd.DataFrame(dict(v=np.asarray(value, float), f=np.asarray(field), c=np.asarray(cell))).dropna()
    g = d.groupby(['f', 'c']).v.agg(['sum', 'size']).to_numpy()
    b = []
    for _ in range(draws):
        i = rng.integers(0, len(g), len(g))
        b.append(g[i, 0].sum()/g[i, 1].sum())
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(maps=len(d), cells=len(g), estimate=d.v.mean(), lo=lo, hi=hi)
