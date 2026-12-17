"""Pairs of RNA foci of one gene, as markers of the two homologs.

find_pairs works on RNA alone. The functions after it compare the pairs with DNA of the same cell.
Homologs are told apart by the two published DNA traces. Their parental origin is unknown.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student

from . import cortex, optics

SPACING = 2.5           # minimum lateral distance between the two foci, micrometers
CUTOFF = .001           # fraction of cell-gene combinations that is kept in each section
TOLERANCE = 1.5         # a focus matches a DNA position within this lateral distance
WIDE = 1.25             # separation of the foci over the spread of other RNA that divides near from far pairs
CLOSE = 2.              # homologs are close at a locus below this distance
SITES = ['x1', 'y1', 'z1', 'x2', 'y2', 'z2']
BANDS = {'1-5': (1, 5), '5-20': (5, 20), '20-40': (20, 40), '40-80': (40, 80), '>80': (80, np.inf), '>20': (20, np.inf)}


# RNA only ------------------------------------------------------------------

def find_pairs(maxima, score, genes, cutoff=CUTOFF):
    """The best pair of foci of every gene in every cell, and its rank within the section.

    A pair is as good as its weaker focus. Combinations with fewer than two foci are not eligible.
    Returns the pairs above the cutoff and the number of eligible combinations.
    """
    q, gene = np.asarray(score, float), maxima.gene.to_numpy(np.int64)
    key = maxima.cell.to_numpy(np.int64)*len(genes) + gene
    order = np.lexsort((-q, key))
    start = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
    n = np.diff(np.r_[start, len(order)])
    ok = (n >= 2) & (genes.chrom.to_numpy()[key[order][start] % len(genes)] <= 19)
    start, n = start[ok], n[ok]
    slot = np.arange(6) < n[:, None]                                  # the six best foci are considered
    top = order[start[:, None] + np.where(slot, np.arange(6), 0)]
    x = maxima.x.to_numpy() + 1j*maxima.y.to_numpy()
    pick, low, high = np.zeros((len(start), 2), int), np.full(len(start), -np.inf), np.full(len(start), -np.inf)
    for j, k in zip(*np.triu_indices(6, 1)):
        a, b = top[:, j], top[:, k]
        better = slot[:, k] & (abs(x[a]-x[b]) > SPACING) & ((q[b] > low) | ((q[b] == low) & (q[a] > high)))
        pick[better] = np.c_[a, b][better]
        low[better], high[better] = q[b[better]], q[a[better]]
    rank = rankdata(-low, method='min')/len(start)
    keep = np.flatnonzero((rank <= cutoff) & (low > 0))
    cell, g = np.divmod(key[order][start[keep]], len(genes))
    out = pd.DataFrame(dict(cell=cell, gene=genes.gene.to_numpy()[g], chrom=genes.chrom.to_numpy()[g], mb=genes.mid.to_numpy()[g]*1e-6,
                            rank=rank[keep], weaker=low[keep], stronger=high[keep]))
    for i in (0, 1):
        for c in 'xyz':
            out[f'{c}{i+1}'] = maxima[c].to_numpy(float)[pick[keep, i]]
    return out, len(start)


def background(pairs, offset, xyz, chrom):
    """Root mean square radius and mean depth of RNA from the other chromosomes in the same cell."""
    size, depth = np.full(len(pairs), np.nan), np.zeros(len(pairs))
    for i, (u, c) in enumerate(zip(pairs.cell, pairs.chrom)):
        s = slice(offset[u], offset[u+1])
        x = xyz[s][chrom[s] != c].astype(float)
        if len(x):
            depth[i] = x[:, 2].mean()
        if len(x) >= 2 and x.var(0).sum() > 0:
            size[i] = np.sqrt(max(x.var(0).sum(), .2))
    return size, depth


def locate(raw, section, repeats='keep'):
    """Pairs of one section from its RNA. DNA is not read."""
    genes, cells = optics.panel(), cortex.read_cells(raw, section)
    rna = cortex.read_rna(raw, section, genes)
    if repeats != 'keep':
        rna = cortex.remove_repeats(rna, section, repeats == 'strict')
    ids, offset, xyz, gene = cortex.assign(cells, rna)
    field = cells.FOV_ID.to_numpy()[ids]
    maxima = optics.find_maxima(offset, xyz, gene, field, genes)
    rule = optics.score if repeats == 'keep' else optics.score_single
    pairs, eligible = find_pairs(maxima, rule(maxima, genes, held_out_fields=cortex.MOUSE[section] == 1), genes)
    pairs['size'], pairs['depth'] = background(pairs, offset, xyz, genes.chrom.to_numpy()[gene])
    detections = []
    for i, (u, g) in enumerate(zip(pairs.cell, genes.index[pd.Index(genes.gene).get_indexer(pairs.gene)])):
        s = slice(offset[u], offset[u+1])
        detections.append(pd.DataFrame(xyz[s][gene[s] == g], columns=list('xyz')).assign(pair=i))
    pairs['field'], pairs['cell'] = field[pairs.cell], ids[pairs.cell]
    pairs.insert(0, 'mouse', cortex.MOUSE[section]); pairs.insert(1, 'section', section)
    return pairs, pd.concat(detections, ignore_index=True), cells, genes, dict(
        section=section, mouse=cortex.MOUSE[section], eligible=eligible, pairs=len(pairs), cells=pairs.cell.nunique())


# DNA -----------------------------------------------------------------------

def reference(pairs, cells, genes, raw, section):
    """DNA of the cells with a pair: all spots, and loci with one spot on each of two traces."""
    rna_fields = set(cells.FOV_ID)
    spots = cortex.dna_spots(cells, cortex.read_dna(raw, section), rna_fields)
    spots = spots[spots.cell.isin(pairs.cell)].reset_index(drop=True)
    d = cortex.doublets(spots)
    swap = (d.trace1 > d.trace2).to_numpy()                           # homolog 1 is the same trace at every locus
    a, b = d[['x1', 'y1', 'z1', 'trace1']].to_numpy(), d[['x2', 'y2', 'z2', 'trace2']].to_numpy()
    d[['x1', 'y1', 'z1', 'trace1']], d[['x2', 'y2', 'z2', 'trace2']] = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    d[SITES] = d[SITES].astype(float)
    d['near'] = cortex.gene_distance(d.chrom.to_numpy(), d.mb.to_numpy(), genes)
    d.insert(0, 'section', section)
    return spots, d.drop(columns=['trace1', 'trace2'])


def points(t):
    return t[SITES].to_numpy(float).reshape(-1, 2, 3)


def match_error(a, b):
    """Larger lateral error of two positions after the better one-to-one assignment."""
    d = np.linalg.norm(a[:, :, None, :2]-b[:, None, :, :2], axis=-1)
    return np.minimum(np.maximum(d[:, 0, 0], d[:, 1, 1]), np.maximum(d[:, 0, 1], d[:, 1, 0]))


def link(pairs, loci, own=True):
    """All combinations of a pair with the loci of its cell, on its chromosome or on the others."""
    p = pairs.reset_index(names='pair')[['pair', 'section', 'cell', 'chrom', 'mb']]
    t = p.merge(loci.reset_index(names='locus'), on=['section', 'cell'], suffixes=('', '_locus'))
    t = t[(t.chrom == t.chrom_locus) == own]
    t['lag'] = abs(t.mb-t.mb_locus) if own else np.inf
    return t.sort_values(['pair', 'chrom_locus', 'mb_locus'], ignore_index=True)


def local_match(pairs, loci):
    """Compare both foci with DNA at the measured locus closest to the gene, at most 2 Mb away."""
    t = link(pairs, loci).sort_values(['pair', 'lag'], kind='stable').drop_duplicates('pair')
    t = t[t.lag <= 2].set_index('pair')
    x, y = points(pairs.loc[t.index]), points(t)
    flip = x*[[[-1, -1, 1], [1, 1, 1]]], x*[[[1, 1, 1], [-1, -1, 1]]]
    out = pd.DataFrame(index=pairs.index)
    out.loc[t.index, 'error'] = match_error(x, y)
    out.loc[t.index, 'reflected'] = np.minimum(*(match_error(f, y) for f in flip))
    out.loc[t.index, 'rna_gap'] = np.linalg.norm(x[:, 0, :2]-x[:, 1, :2], axis=1)
    out.loc[t.index, 'dna_gap'] = np.linalg.norm(y[:, 0, :2]-y[:, 1, :2], axis=1)
    out['locus'] = t.locus.reindex(pairs.index)
    return out


def match_by_distance(pairs, loci):
    """Fraction of loci whose two DNA copies match the two foci, by genomic distance and on other chromosomes."""
    x = points(pairs)
    out = pd.DataFrame(index=pairs.index)
    for own in (True, False):
        t = link(pairs, loci, own)
        hit = match_error(x[pairs.index.get_indexer(t.pair)], points(t)) <= TOLERANCE
        for name, (lo, hi) in ({'0-2': (-1, 2), '2-5': (2, 5), **{k: BANDS[k] for k in ('5-20', '20-40', '40-80', '>80')}} if own else {'other': (0, np.inf)}).items():
            k = (t.lag > lo) & (t.lag <= hi)
            out[name] = pd.Series(hit[k]).groupby(t.pair[k].to_numpy()).mean()
    return out


# Orientation ---------------------------------------------------------------

I, J = np.triu_indices(3)
W = np.where(I == J, 1., np.sqrt(2))


def axis(v):
    """Unit axis as the six distinct entries of its outer product. It does not depend on the sign of v."""
    v = v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), .01)
    return v[..., I]*v[..., J]*W


def rna_axes(pairs):
    """Axis through the two foci, and the average of the axes from the cell center to each focus."""
    x = points(pairs)
    r = x - np.c_[np.zeros((len(x), 2)), pairs.depth][:, None]
    return dict(foci=axis(x[:, 0]-x[:, 1]), radial=axis(r).mean(1))


def dna_axes(pairs, loci):
    """Mean axis between the homologs in each range of genomic distance, and on the other chromosomes."""
    out = {}
    for own in (True, False):
        t = link(pairs, loci[loci.near > 1], own)
        x = points(t)
        v = pd.DataFrame(axis(x[:, 0]-x[:, 1]))
        for name, (lo, hi) in (BANDS if own else {'other': (0, np.inf)}).items():
            k = ((t.lag > lo) & (t.lag <= hi)).to_numpy()
            g = v[k].groupby(t.pair[k].to_numpy())
            out[name] = g.mean().reindex(pairs.index).where(g.size().reindex(pairs.index) >= (1 if own else 10)).to_numpy()
    return out


def far_apart(pairs):
    x = points(pairs)
    return np.where(pairs['size'].notna(), np.linalg.norm(x[:, 0]-x[:, 1], axis=1)/pairs['size'] >= WIDE, np.nan)


class AxisModel:
    """Forecast (1-w) mean + w axis. The weight depends on whether the foci are near or far apart."""

    def __init__(self, mean, weights):
        self.mean, self.weights = np.asarray(mean, float), list(map(float, weights))      # pooled, near, far

    @classmethod
    def fit(cls, x, group, y):
        ok = np.isfinite(y).all(1)
        x, group, y = x[ok], group[ok], y[ok]
        mean = y.mean(0)

        def weight(k):
            r = x[k]-mean
            return float(np.clip(((y[k]-mean)*r).sum()/(r*r).sum(), 0, 1))
        return cls(mean, [weight(np.ones(len(x), bool)), *(weight(group == g) for g in (0, 1))])

    def predict(self, x, group):
        w = np.select([group == 0, group == 1], self.weights[1:], self.weights[0])[:, None]
        return w*x + (1-w)*self.mean


# The line midway between the foci ------------------------------------------

def agreement(side):
    """Probability that two loci are correctly called same or different homolog, from sides of shape (loci, 2)."""
    v = .5*(np.sign(side[:, 0])-np.sign(side[:, 1]))
    n = len(v)
    return .5*(1 + (v.sum()**2-(v*v).sum())/(n*(n-1)))


RADII = np.round(np.arange(.3, 1.51, .1), 2)


def partition(pairs, loci):
    """Accuracy of three rules on loci more than 20 Mb from the gene (own chromosome) and on other chromosomes.

    line: the side of the line midway between the foci. one, R: within R sizes of the stronger focus.
    """
    rows = []
    loci = loci[loci.near > 1]
    for own in (True, False):
        t = link(pairs, loci, own)
        t = t[t.lag > 20]
        y = points(t)[:, :, :2]
        for (p, c), k in t.groupby(['pair', 'chrom_locus']).indices.items():
            if len(k) < 2:
                continue
            x = points(pairs.loc[[p]])[0, :, :2]
            u = (x[0]-x[1])/np.linalg.norm(x[0]-x[1])
            r = dict(pair=p, own=own, loci=len(k), line=agreement((y[k]-x.mean(0)) @ u))
            if own and np.isfinite(pairs['size'][p]):
                d = np.linalg.norm(y[k]-x[0], axis=-1)/pairs['size'][p]
                r.update({f'one, {v}': agreement(v-d) for v in RADII})
            rows.append(r)
    t = pd.DataFrame(rows)
    out = t[t.own].set_index('pair').drop(columns='own').reindex(pairs.index)
    other = t[~t.own]
    out['line_other'] = other.groupby('pair').line.mean().reindex(pairs.index)      # each chromosome has equal weight
    return out


# Separation ----------------------------------------------------------------

def any_of_five(close):
    """Probability that at least one of five randomly drawn loci is close."""
    n, k = len(close), int(np.sum(close))
    j = np.arange(5)
    return 1-np.prod(np.maximum(0, n-k-j)/(n-j))


def separation(pairs, loci):
    """Distance between homologs at loci more than 20 Mb from the gene, and on other chromosomes."""
    out = pd.DataFrame(index=pairs.index)
    loci = loci[loci.near > 1]
    for own, tag in ((True, ''), (False, '_other')):
        t = link(pairs, loci, own)
        t = t[t.lag > 20]
        x = points(t)
        t['d'] = np.linalg.norm(x[:, 0]-x[:, 1], axis=1)
        g = t.groupby(['pair', 'chrom_locus']).d
        s = pd.DataFrame(dict(n=g.size(), gap=g.mean(), close=g.apply(lambda v: (v < CLOSE).mean()),
                              any=g.apply(lambda v: any_of_five(v < CLOSE) if len(v) >= 5 else np.nan)))
        s = s[s.n >= 5].groupby(level=0)[['gap', 'close', 'any']].mean()
        out[[k+tag for k in s]] = s.reindex(pairs.index)
    return out


# Intervals -----------------------------------------------------------------

def clustered(influence, section, field):
    """Half width of a 95% interval from influence values, clustered by imaging field within section."""
    d = pd.DataFrame(dict(e=influence, s=np.asarray(section), f=np.asarray(field))).groupby(['s', 'f']).e.sum()
    var = df = 0
    for _, e in d.groupby(level=0):
        var += e.var(ddof=1)*len(e); df += len(e)-1
    return np.sqrt(var)/len(influence)*student.ppf(.975, df)


def ratio(a, b, section, field):
    """Mean of a over mean of b."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, s, f = (np.asarray(v)[ok] for v in (a, b, section, field))
    v = a.mean()/b.mean()
    h = clustered((a-v*b)/b.mean(), s, f)
    return dict(pairs=len(a), estimate=v, lo=v-h, hi=v+h)


def mean(a, section, field):
    return ratio(a, np.ones(len(a)), section, field)


def contrast(a, near, section, field):
    """Mean for near pairs minus mean for far pairs."""
    ok = np.isfinite(a) & np.isfinite(near)
    a, g, s, f = (np.asarray(v)[ok] for v in (a, near, section, field))
    g = g.astype(bool)
    v = a[g].mean()-a[~g].mean()
    e = np.where(g, (a-a[g].mean())/g.mean(), -(a-a[~g].mean())/(~g).mean())
    h = clustered(e, s, f)
    return dict(pairs=len(a), estimate=v, lo=v-h, hi=v+h)
