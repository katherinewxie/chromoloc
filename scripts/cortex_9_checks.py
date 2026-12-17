"""Additional checks of the pairs and maps. Mouse 1 fits what is fitted, mice 2 and 3 are evaluated.

    python scripts/cortex_9_checks.py work/pairs work/cortex work/checks results --models models/cortex/models.json
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from chromoloc import density
from chromoloc import pairs as P
from chromoloc.density import Maps
from chromoloc.evaluate import Fitted, write
from chromoloc.position import AveragePosition
from chromoloc.stats import field_interval

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for k in ('pairs', 'maps', 'tables', 'results'):
    p.add_argument(k, type=Path)
p.add_argument('--models', type=Path, required=True)
a = p.parse_args()
out = a.results/'checks'
MOUSE = {0: 1, 1: 2, 2: 3, 3: 3}
rows = []


def add(check, name, mouse, r):
    rows.append(dict(check=check, name=name, mouse=mouse, **{k: r[k] for k in ('estimate', 'lo', 'hi')}, n=r.get('pairs', r.get('maps'))))


def both(check, name, v, d):
    """Mean with a field-clustered interval in each evaluation mouse."""
    v = np.asarray(v, float)
    for m in (2, 3):
        k = (d.section.map(MOUSE) == m).to_numpy() & np.isfinite(v)
        add(check, name, m, P.mean(v[k], d.section[k], d.field[k]))


def load_pairs(sections):
    q = pd.concat([pd.read_csv(a.pairs/f'section{s}_pairs.tsv', sep='\t') for s in sections], ignore_index=True)
    return q, pd.concat([pd.read_parquet(a.pairs/f'section{s}_loci.parquet') for s in sections], ignore_index=True)


def table(name, sections=(1, 2, 3)):
    return pd.concat([pd.read_parquet(a.tables/f'section{s}_{name}.parquet') for s in sections], ignore_index=True)


moments = {s: np.load(a.tables/f'section{s}_moments.npz') for s in range(4)}


def shape(section, cell, chrom):
    """Mean and covariance of the RNA of all other chromosomes in the cell."""
    mu, cov = np.empty((len(cell), 2)), np.empty((len(cell), 2, 2))
    for s in np.unique(section):
        k = np.flatnonzero(section == s)
        c, m = moments[s]['cell'], moments[s]['moments'].astype(float)
        order = np.argsort(c); i = order[np.searchsorted(c[order], cell[k])]
        t = m[i].sum(1) - m[i, chrom[k]]
        t /= np.maximum(t[:, :1], 1)
        mu[k] = t[:, 1:3]
        cov[k] = np.stack([t[:, 3]-t[:, 1]**2, t[:, 4]-t[:, 1]*t[:, 2], t[:, 4]-t[:, 1]*t[:, 2], t[:, 5]-t[:, 2]**2], -1).reshape(-1, 2, 2) + .05*np.eye(2)
    return mu, cov


# Pairs: controls for the match at the gene ----------------------------------
q, loci = load_pairs((1, 2, 3))
score = P.local_match(q, loci)
t = q.join(score)
ok = t.index[t.error.notna()]
x, y = P.points(q.loc[ok])[:, :, :2], P.points(loci.loc[t.locus[ok].astype(int)])[:, :, :2]
d = t.loc[ok]
hit = (d.error <= P.TOLERANCE).to_numpy(float)
angles = np.arange(15, 360, 15)*np.pi/180
turn = np.stack([[np.cos(angles), -np.sin(angles)], [np.sin(angles), np.cos(angles)]]).transpose(2, 0, 1)
null = np.stack([P.match_error(x @ r.T, y) <= P.TOLERANCE for r in turn])
both('match at the gene', 'RNA foci', hit, d)
both('match at the gene', 'both foci rotated together, mean of 23 angles', null.mean(0), d)
both('match at the gene', 'RNA foci - rotated', hit-null.mean(0), d)
for m in (2, 3):
    r = null[:, (d.mouse == m).to_numpy()].mean(1)
    add('match at the gene', 'largest rate among the 23 angles', m, dict(estimate=r.max(), lo=np.nan, hi=np.nan, pairs=int((d.mouse == m).sum())))
swap = np.full(len(d), np.nan)
group = d.groupby(['section', 'gene']).indices
for k in group.values():
    for i in k:
        j = k[k != i]
        if len(j):
            swap[i] = (P.match_error(x[j], np.repeat(y[i][None], len(j), 0)) <= P.TOLERANCE).mean()
both('match at the gene', 'foci of another cell, same gene and section', swap, d)
reflected_gap = np.hypot(*(x[:, 0]+x[:, 1]).T)
k = reflected_gap > P.SPACING
both('match at the gene', 'RNA foci, reflected foci also >2.5 um apart', np.where(k, hit, np.nan), d)
both('match at the gene', 'one focus reflected, still >2.5 um apart', np.where(k, d.reflected <= P.TOLERANCE, np.nan), d)

# Less selective cutoffs, and cell classes
c = table('candidates'); c = c[c.error.notna()]
for lo, hi in ((0, .0003), (.0003, .001), (.001, .003), (.003, .01), (.01, .03), (.03, .1), (.1, .3), (.3, 1)):
    k = c[(c['rank'] > lo) & (c['rank'] <= hi)]
    both('match by rank', f'{100*lo:g}-{100*hi:g}%', k.error <= P.TOLERANCE, k)
    both('match by rank, reflected', f'{100*lo:g}-{100*hi:g}%', k.reflected <= P.TOLERANCE, k)
k = c[c['rank'] <= P.CUTOFF]
for cls, v in k.groupby('cls'):
    if len(v) >= 20:
        both('match by cell class', cls, v.error <= P.TOLERANCE, v); both('match by cell class, reflected', cls, v.reflected <= P.TOLERANCE, v)
g = c[(c['rank'] <= P.CUTOFF) & (c.detections.notna())]

# Which cells are selected
s = table('selection')
share = c[c['rank'] <= P.CUTOFF].cls.value_counts(normalize=True)
for gene in ('Grm8', 'all'):
    v = s if gene == 'all' else s[s.gene == gene]
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 8), (8, 20)):
        k = v[(v.gap > lo) & (v.gap <= hi)]
        both(f'selected by DNA separation, {gene}', f'{lo}-{hi}', k.selected, k)
    for cls, k in v.groupby('cls'):
        if k.selected.sum() >= 5:
            both(f'selected by cell class, {gene}', cls, k.selected, k)
    for lo, hi in ((-1, 0), (0, 2), (2, 4), (4, 8), (8, 16), (16, 1000)):
        k = v[(v.detections > lo) & (v.detections <= hi)]
        both(f'selected by detections, {gene}', f'{lo+1}-{hi}', k.selected, k)

# Repeated detections
r = table('repeats')
size = q.groupby('section').size().sum()
for (view, draw), v in r.groupby(['view', 'draw']):
    tag = f'{view}, draw {draw}'
    first = v[v.original]
    rows += [dict(check='repeats', name=f'{tag}: original pairs that keep two scored foci', mouse=0, estimate=len(first)/size, lo=np.nan, hi=np.nan, n=size),
             dict(check='repeats', name=f'{tag}: original pairs selected again', mouse=0, estimate=first.reselected.sum()/size, lo=np.nan, hi=np.nan, n=size)]
    both('repeats', f'{tag}: original pairs, match', first.error.where(first.error.notna()).le(P.TOLERANCE).where(first.error.notna()), first)
    both('repeats', f'{tag}: original pairs, reflected', first.reflected.le(P.TOLERANCE).where(first.error.notna()), first)
    again = v[v.reselected]
    both('repeats', f'{tag}: new selection, match', again.error.le(P.TOLERANCE).where(again.error.notna()), again)
    both('repeats', f'{tag}: new selection, reflected', again.reflected.le(P.TOLERANCE).where(again.error.notna()), again)
genes = pd.concat({'all': q.gene.value_counts(), **{v: r[(r.view == v) & (r.draw == 0) & r.reselected].gene.value_counts() for v in ('remove', 'strict')}}, axis=1).fillna(0).astype(int)
write(out/'pairs_by_gene.tsv', genes.rename_axis('gene').reset_index().sort_values('all', ascending=False))

# The dividing line against lines without knowledge of the pair ---------------
far = loci[loci.near > 1]
L = P.link(q, far); L = L[L.lag > 20]
Y = P.points(L)[:, :, :2]
mu, cov = shape(q.section.to_numpy(), q.cell.to_numpy(), q.chrom.to_numpy())
theta = np.arange(36)*np.pi/18
line = {k: np.full(len(q), np.nan) for k in ('RNA foci', 'random direction, same distance from the center', 'shape of other RNA', 'one focus', 'DNA alone (two-means)')}
radius = P.partition(*load_pairs((0,)))[[f'one, {v}' for v in P.RADII]].mean().idxmax()
part = P.partition(q, loci)
for i, k in L.groupby('pair').indices.items():
    if len(k) < 2:
        continue
    f = P.points(q.loc[[i]])[0, :, :2]; u = (f[0]-f[1])/np.linalg.norm(f[0]-f[1]); off = f.mean(0) @ u
    line['RNA foci'][i] = P.agreement(Y[k] @ u - off)
    line['random direction, same distance from the center'][i] = np.mean([P.agreement(Y[k] @ np.array([np.cos(h), np.sin(h)]) - off) for h in theta])
    v = np.linalg.eigh(cov[i])[1][:, 1]
    line['shape of other RNA'][i] = P.agreement((Y[k]-mu[i]) @ v)
    z = Y[k].reshape(-1, 2); w = np.linalg.eigh(np.cov(z.T))[1][:, 1]; lab = (z-z.mean(0)) @ w > 0
    for _ in range(50):
        if lab.all() or not lab.any():
            break
        new = np.linalg.norm(z-z[lab].mean(0), axis=1) < np.linalg.norm(z-z[~lab].mean(0), axis=1)
        if (new == lab).all():
            break
        lab = new
    line['DNA alone (two-means)'][i] = P.agreement(np.where(lab, 1., -1.).reshape(-1, 2))
line['one focus'] = part[radius].to_numpy()
for k, v in line.items():
    both('dividing line', k, v, q)
    if k != 'RNA foci':
        both('dividing line', 'RNA foci - ' + k, line['RNA foci']-v, q)
both('dividing line', 'RNA foci, same chromosome - other chromosomes', part.line-part.line_other, q)

# Orientation on one other chromosome at a time, with as many loci as on the chromosome of the pair
rng = np.random.default_rng(0)


def axes(q, loci):
    """Target axis per pair and chromosome from loci >20 Mb from the gene, or from as many loci on another chromosome."""
    use, res = loci[loci.near > 1], []
    own = P.link(q, use); own = own[own.lag > 20]; n = own.groupby('pair').size()
    for same, t in ((True, own), (False, P.link(q, use, False))):
        t = t[t.pair.isin(n.index)]
        t = t.assign(u=rng.random(len(t))).sort_values(['pair', 'chrom_locus', 'u'], ignore_index=True)
        t = t[t.groupby(['pair', 'chrom_locus']).cumcount().to_numpy() < n.reindex(t.pair).to_numpy()].reset_index(drop=True)
        z = P.points(t); v = pd.DataFrame(P.axis(z[:, 0]-z[:, 1]))
        res.append(v.groupby([t.pair, t.chrom_locus]).mean())
    return res


q0, l0 = load_pairs((0,))
train, test = axes(q0, l0), axes(q, loci)
f0, f1 = P.rna_axes(q0)['foci'], P.rna_axes(q)['foci']
w0, w1 = P.far_apart(q0), P.far_apart(q)
for name, A, B in zip(('same chromosome', 'one other chromosome'), train, test):
    i, j = A.index.get_level_values(0), B.index.get_level_values(0)
    model = P.AxisModel.fit(f0[i], w0[i], A.to_numpy())
    yy, pred = B.to_numpy(), model.predict(f1[j], w1[j])
    m = q.mouse.to_numpy()[j]
    center = np.stack([yy[m == v].mean(0) if v > 1 else np.zeros(6) for v in range(4)])[m]
    e = pd.DataFrame(dict(gain=((yy-center)**2).sum(1)-((yy-pred)**2).sum(1), total=((yy-center)**2).sum(1))).groupby(j).mean().reindex(q.index)
    for mm in (2, 3):
        k = (q.mouse == mm) & e.total.notna()
        add('orientation, matched targets', name, mm, P.ratio(e.gain[k], e.total[k], q.section[k], q.field[k]))

# Near and far pairs, adjusted for RNA spread, gene, cell class and section
sep = P.separation(q, loci)
cand = table('candidates').drop_duplicates(['section', 'cell', 'gene']).set_index(['section', 'cell', 'gene'])
cls = cand.cls.reindex(pd.MultiIndex.from_frame(q[['section', 'cell', 'gene']])).to_numpy()
for m in (2, 3):
    for name, v in (('same chromosome', sep.gap), ('same - other chromosomes', sep.gap-sep.gap_other)):
        k = ((q.mouse == m) & v.notna() & np.isfinite(w1)).to_numpy()
        z = pd.concat([pd.Series(1-w1[k], name='near'), pd.Series(q['size'][k].to_numpy(), name='size')]
                      + [pd.get_dummies(pd.Series(np.asarray(c)[k]).astype(str), drop_first=True).reset_index(drop=True) for c in (q.gene, cls, q.section)], axis=1).astype(float)
        z.insert(0, 'one', 1.); z = z.loc[:, (z != 0).any()].to_numpy()
        beta = np.linalg.lstsq(z, v[k], rcond=None)[0]
        e = np.asarray(v[k]-z @ beta)
        infl = (np.linalg.pinv(z.T @ z)[1] @ z.T)*e*len(e)
        h = P.clustered(infl, q.section[k], q.field[k])
        add('distance between homologs, near - far, adjusted', name, m, dict(estimate=beta[1], lo=beta[1]-h, hi=beta[1]+h, pairs=len(e)))

# Maps ------------------------------------------------------------------------
fitted = Fitted.load(a.models)


def load_maps(s):
    m = Maps.load(a.maps/f'section{s}.npz')
    i = m.info
    mu, cov = shape(i.section.to_numpy(), i.cell.to_numpy(), i.chrom.to_numpy())
    return m, mu, cov


def spread(m, mu, cov, shift, stretch):
    """Squared distances of DNA in units of the RNA shape, and the determinant of that shape."""
    c = (1-stretch)*np.eye(2) + stretch*2*cov/np.trace(cov, axis1=1, axis2=2)[:, None, None]
    z = m.xy - shift*mu[m.owner][:, None]
    return np.einsum('nki,nij,nkj->nk', z, np.linalg.inv(c)[m.owner], z), np.linalg.det(c)[m.owner]


def shaped(m, mu, cov, shift, stretch, place=None):
    """Average position whose center and shape follow the RNA of the other chromosomes."""
    r2, det = spread(m, mu, cov, shift, stretch)
    kept, m.r2 = m.r2, r2
    place = AveragePosition.fit(m, np.ones(len(m), bool)) if place is None else place
    m.r2 = kept
    var = place.scale2(m)*m.rms[m.owner]**2
    return (-.5*r2/var[:, None]).mean(1) - np.log(2*np.pi*var) - .5*np.log(det), place


m0 = load_maps(0)
grid = [(b, c) for b in (0, .25, .5, .75, 1., 1.25) for c in (0, .25, .5, .75, 1.)]
fit = [m0[0].mean(shaped(*m0, *g)[0]).mean() for g in grid]
best = grid[int(np.argmax(fit))]
_, place = shaped(*m0, *best)
print('shape baseline: shift, stretch', best, 'gain in mouse 1', max(fit)-fit[0])
parts = []
for s in (1, 2, 3):
    m, mu, cov = load_maps(s)
    chrom_model = fitted.models['chromosome']
    pred, seen = density.disk_probability(m, chrom_model)
    parts.append(m.info.assign(shaped=m.mean(shaped(m, mu, cov, *best, place)[0]), position=m.mean(np.log(density.central(m, fitted.position.scale2(m))).mean(1)),
                               chromosome=m.mean(density.log_score(m, chrom_model)), best_gene=m.mean(density.log_score(m, fitted.models['best_gene'])),
                               predicted=m.mean(pred), observed=m.mean(seen), other=density.other_chromosome_score(m, chrom_model)))
t = pd.concat(parts, ignore_index=True)
t['gain'] = t.chromosome-t.position
every = table('maps')
cell = ['section', 'cell']
t['cls'] = every.drop_duplicates(cell).set_index(cell).cls.reindex(pd.MultiIndex.from_frame(t[cell])).to_numpy()
pair_cells = pd.MultiIndex.from_frame(q[cell])
t['pair'] = pd.MultiIndex.from_frame(t[cell]).isin(pair_cells)
both('maps', 'gain over average position', t.gain, t)
none = t[~t.pair]
both('maps', 'cells without a selected pair: over average position', none.gain, none)
both('maps', 'cells without a selected pair: over other chromosomes', none.chromosome-none.other, none)
both('maps', 'over average position shaped by other RNA', t.chromosome-t.shaped, t)
both('maps', 'shaped over plain average position', t.shaped-t.position, t)
both('maps', 'chromosome map over best gene', t.chromosome-t.best_gene, t)
both('maps', 'disk probability, predicted', t.predicted, t); both('maps', 'disk probability, observed', t.observed, t)

SCORE, GENES = [-np.inf, .02, .05, .1, .15, .3, np.inf], [1, 2, 3, 4, 6, 10, 100]
for v in (t, every):
    v['score_bin'] = pd.cut(v.top_score, SCORE).astype(str); v['gene_bin'] = pd.cut(v.genes, GENES).astype(str)
for k in ('score_bin', 'gene_bin', 'cls'):
    total = every[k].value_counts()
    for name, v in t.groupby(k):
        if len(v) >= 500:
            both(f'maps by {k}', f'{name} ({v.shape[0]/total[name]:.0%} measured)', v.gain, v)
# Gains reweighted to all maps, with or without DNA, of the same mouse
stratum = ['mouse', 'chrom', 'score_bin', 'gene_bin', 'cls']
every['mouse'], t['mouse'] = every.section.map(MOUSE), t.section.map(MOUSE)
weight = (every.groupby(stratum).size()/t.groupby(stratum).size()).rename('w')
t = t.join(weight, on=stratum)
for m in (2, 3):
    k = t[t.mouse == m]
    covered = k.drop_duplicates(stratum).set_index(stratum).index
    n = every[every.mouse == m].groupby(stratum).size()
    r = P.ratio(k.gain*k.w, k.w, k.section, k.field)
    add('maps', 'gain reweighted to all generated maps', m, r)
    add('maps', 'share of generated maps in strata with DNA', m, dict(estimate=n[n.index.isin(covered)].sum()/n.sum(), lo=np.nan, hi=np.nan, maps=int(n.sum())))
# Reliability of the disk probability
t['decile'] = t.groupby('mouse').predicted.transform(lambda v: pd.qcut(v, 10, labels=False))
write(out/'reliability.tsv', t.groupby(['mouse', 'decile'])[['predicted', 'observed']].mean().reset_index())
write(out/'estimates.tsv', pd.DataFrame(rows))
by = []
for (m, c), v in t.groupby(['mouse', 'chrom']):
    row = dict(mouse=m, chrom=c, maps=len(v), genes=v.genes.mean())
    for name, g in (('position', v.gain), ('other', v.chromosome-v.other)):
        r = field_interval(g, v.section, v.field)
        row.update({name: r['estimate'], name+'_lo': r['lo'], name+'_hi': r['hi']})
    by.append(row)
write(out/'by_chromosome.tsv', pd.DataFrame(by))
pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 90)
print(pd.DataFrame(rows).round(4).to_string())
