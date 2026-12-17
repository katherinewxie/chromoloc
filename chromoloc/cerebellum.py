"""Mouse cerebellum (Takei et al. 2025): public tables to maps, fitting and scoring.

The two biological replicates come in different public formats. Replicate 1 DNA is read
from the U-Chrom atlas and replicate 2 DNA from the authors' Zenodo archive.
"""
from pathlib import Path
import re
import tarfile

import numpy as np
import pandas as pd
import pyarrow.csv as csv

from . import density
from .density import Maps, Model
from .position import AveragePosition
from .stats import cell_bootstrap, field_interval

VOXEL = np.array([.103, .103, .250])            # micrometers per pixel
AUTOSOMES = [f'chr{i}' for i in range(1, 20)]
BANDWIDTH, SEPARATION = .4, 1.2                 # density maxima, micrometers
BIN, GAP = 2., 2.                               # DNA bins and distance from any gene, Mb
MODES = ('chromosome', 'regional', 'best_gene')
# Fifteen immune genes are excluded from all analyses.
RESERVED = set('IFNG GZMA GZMB PRF1 CXCL9 CXCL10 CXCL11 IRF1 STAT1 GBP1 GBP5 IFIT1 IFIT3 MX1 IDO1'.split())


def gene_table(raw):
    """Midpoint of every annotated gene."""
    t = pd.concat([pd.read_csv(Path(raw)/f, usecols=['gene', 'chrom', 'gene_start', 'gene_end'])
                   for f in ('loci_with_intron_genes.csv', 'loci_with_all_genes.csv')]).drop_duplicates('gene')
    t = t[t.chrom.isin(AUTOSOMES + ['chrX']) & ~t.gene.str.upper().isin(RESERVED)]
    return pd.DataFrame(dict(gene=t.gene, chrom=t.chrom, mb=(t.gene_start+t.gene_end)/2e6)).set_index('gene')


def read_rna(raw, replicate, genes):
    t = pd.read_csv(Path(raw)/'rna.csv', usecols=['rep', 'fov', 'cellID', 'geneID', 'x', 'y', 'z'])
    t = t[(t.rep == replicate) & t.geneID.isin(genes.index)].rename(columns={'geneID': 'gene'})
    t[['x', 'y', 'z']] *= VOXEL
    t['chrom'], t['mb'] = genes.chrom.reindex(t.gene).to_numpy(), genes.mb.reindex(t.gene).to_numpy()
    return t.drop(columns='rep').reset_index(drop=True)


def read_dna_replicate1(raw):
    """Spots of the U-Chrom atlas. Trace names hold the cell and the trace number."""
    raw = Path(raw)/'uchrom'
    cells = pd.read_parquet(raw/'cell_id.parquet').value.str.extract(r'^(\d+)_(\d+)_(\d+)$').astype(int)
    allele = pd.read_parquet(raw/'trace_id.parquet').value.str.extract(r'_a(\d+)$')[0].astype(int).to_numpy()
    bins = pd.read_parquet(raw/'bins.parquet')
    out = []
    for c in AUTOSOMES:
        q = pd.read_parquet(raw/f'{c}.parquet')
        b = bins.iloc[q.bin_id]
        k = cells.iloc[q.cell_id]
        d = pd.DataFrame(dict(rep=k[0].to_numpy(), fov=k[1].to_numpy(), cellID=k[2].to_numpy(), chrom=c,
                              trace=allele[q.trace_id], mb=(b.start.to_numpy()+b.end.to_numpy())/2e6, x=q.x, y=q.y))
        out.append(d[d.rep == 1].drop(columns='rep'))
    return pd.concat(out, ignore_index=True)


def read_dna_replicate2(raw):
    """Spots of the authors' archive, read without unpacking it."""
    raw = Path(raw)
    bins = pd.read_parquet(raw/'uchrom'/'bins.parquet')
    cells = pd.read_csv(raw/'cells.csv').query('rep==2')
    columns = ['rep', 'fov', 'cellID', 'x', 'y', 'name', 'chrom', 'dbscan_ldp_nbr_allele']
    parts = {}
    with tarfile.open(raw/'cerebellum_rep2.tar.gz', 'r|gz') as archive:
        for member in archive:
            field = re.fullmatch(r'cerebellum_rep2/cerebellum_rep2_pos(\d)\.csv', member.name)
            if not field:
                continue
            field = int(field[1])
            keep = []
            for batch in csv.open_csv(archive.extractfile(member), csv.ReadOptions(block_size=2**24),
                                      convert_options=csv.ConvertOptions(include_columns=columns)):
                q = batch.to_pandas()
                keep.append(q[q.cellID.isin(cells[cells.fov == field].cellID) & (q.dbscan_ldp_nbr_allele >= 1)
                              & q.chrom.isin(AUTOSOMES)])
            parts[field] = pd.concat(keep)
            print('field', field, len(parts[field]), flush=True)
    d = pd.concat([parts[f] for f in sorted(parts)], ignore_index=True)
    # A locus is named by chromosome and serial number. The n-th name is the n-th 25 kb bin of the atlas.
    names = pd.DataFrame(dict(name=d.name.astype(str).unique()))
    names[['chrom', 'i']] = names.name.str.extract(r'^(chr\d+)-(\d+)$')
    names['i'] = names.i.astype(int)
    place = {}
    for c, q in names.groupby('chrom'):
        b, q = bins[bins.chrom == c].sort_values('start'), q.sort_values('i')
        if len(b) != len(q) or (np.diff(b.start)/25000 == np.diff(q.i)).mean() < .99:
            raise ValueError('Loci and bins differ on ' + c)
        place.update(zip(q.name, (b.start.to_numpy()+b.end.to_numpy())/2e6))
    d['mb'] = d.name.astype(str).map(place)
    d['x'], d['y'] = d.x.astype(float)*VOXEL[0], d.y.astype(float)*VOXEL[1]
    return d.rename(columns={'dbscan_ldp_nbr_allele': 'trace'})[['fov', 'cellID', 'chrom', 'trace', 'mb', 'x', 'y']]


def find_maxima(xyz, limit=3000):
    """Separated maxima of one gene in one nucleus: lateral position and a compactness score."""
    if len(xyz) > limit:
        xyz = xyz[np.random.default_rng(0).choice(len(xyz), limit, False)]
    d2 = np.square(xyz[:, None]-xyz[None]).sum(2)
    k = np.exp(-d2/(2*BANDWIDTH**2))
    mass = k.sum(1)
    free, out = np.ones(len(xyz), bool), []
    for i in np.argsort(-mass, kind='stable')[:200]:
        if free[i]:
            free &= d2[i] > SEPARATION**2
            x, y, _ = (k[i][:, None]*xyz).sum(0)/k[i].sum()
            out.append([x, y, mass[i]/len(xyz)*min(1, mass[i]/4)])
    return np.array(out)


def build(rna, dna):
    """Maps of chromosomes with two traces, two genes and three measured bins away from genes."""
    panel = rna.drop_duplicates('gene').groupby('chrom').mb.apply(np.array).to_dict()
    sites, size, center = {}, {}, {}
    for key, q in rna.groupby(['fov', 'cellID']):
        p = q[['x', 'y', 'z']].to_numpy(float)
        center[key] = m = p[:, :2].mean(0)
        size[key] = np.sqrt(np.square(p[:, :2]-m).sum(1).mean())
        for gene, w in q.groupby('gene'):
            s = find_maxima(w[['x', 'y', 'z']].to_numpy(float))
            s[:, :2] -= m
            sites.setdefault((*key, w.chrom.iloc[0]), []).append((gene, np.c_[s, np.full(len(s), w.mb.iloc[0])]))
    dna = dna.assign(b=(dna.mb/BIN).astype(int))
    S, L, near, info, rms = [], [], [], [], []
    for (fov, cell, chrom), u in dna.groupby(['fov', 'cellID', 'chrom'], sort=True):
        traces = np.sort(u.trace.unique())
        found = sites.get((fov, cell, chrom), [])
        if len(traces) != 2 or len(found) < 2:
            continue
        a, b = (u[u.trace == t].groupby('b')[['x', 'y']].median() for t in traces)
        shared = a.index.intersection(b.index)
        mb = shared.to_numpy()*BIN + BIN/2
        gap = abs(mb[:, None]-panel[chrom]).min(1)
        if (gap > GAP).sum() < 3:
            continue
        k = gap > GAP
        c = center[fov, cell]
        L.append(np.c_[a.loc[shared].to_numpy()-c, b.loc[shared].to_numpy()-c, mb][k])
        near.append(gap[k])
        S.append(np.vstack([np.c_[s, np.full(len(s), i)] for i, (_, s) in enumerate(found)]))
        rms.append(size[fov, cell])
        info.append(dict(field=fov, cell=cell, chrom=int(chrom[3:]), genes=len(found), spots=u.groupby('trace').size().min()))
    offset = lambda t: np.r_[0, np.cumsum([len(v) for v in t])]
    return Maps(np.vstack(S), offset(S), np.vstack(L), offset(L), np.clip(rms, 2, 4), pd.DataFrame(info), np.concatenate(near))


def fit(m, keep):
    models = {k: density.fit(m, k, keep) for k in MODES}
    # A locus is shrunk toward the common width with half the mean weight of a locus.
    position = AveragePosition.fit(m, keep, toward=models['regional'].scale**2, strength=.5)
    return models, position


def per_map(m, models, position):
    scale2, place = models['regional'].scale**2, position.scale2(m)
    s = {k: m.mean(density.log_score(m, v)) for k, v in models.items()}
    rotated = m.mean(density.log_score(m, models['chromosome'], maps_for_rna=m.rotated()))
    center, position_score = (m.mean(np.log(density.central(m, v)).mean(1)) for v in (scale2, place))
    rna = density.ordering(m, models['regional'].coef, 'regional', scale2)[0]['20-80']
    average = density.ordering(m, np.zeros((7, 3)), 'regional', place)[0]['20-80']
    out = m.info.copy()
    out['chromosome - position'] = s['chromosome']-position_score
    out['chromosome - rotated'] = s['chromosome']-rotated
    out['chromosome - other chromosomes'] = s['chromosome']-density.other_chromosome_score(m, models['chromosome'])
    out['regional - best gene'] = s['regional']-s['best_gene']
    out['regional - chromosome'] = s['regional']-s['chromosome']
    out['position - center'] = position_score-center
    out['chromosome - center'] = s['chromosome']-center
    out['order accuracy, RNA'], out['order accuracy, position'] = rna, average
    out['order difference'] = rna-average
    return out


def summarize(t, label):
    """Intervals from resampling nuclei, and intervals that treat the fields as units."""
    rng, rows = np.random.default_rng(1), []
    for k in t.columns[t.columns.get_loc('spots')+1:]:
        f = field_interval(t[k], np.zeros(len(t)), t.field)
        means = t.groupby('field')[k].mean()
        rows.append(dict(sample=label, name=k, **cell_bootstrap(t[k], t.field, t.cell, seed=rng), field_lo=f['lo'],
                         field_hi=f['hi'], positive=float((t[k].dropna() > 0).mean()), by_field=' '.join(f'{v:.5f}' for v in means)))
    return pd.DataFrame(rows)
