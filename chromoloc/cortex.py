"""Mouse motor cortex (Liu et al. 2025, 4DN set 4DNESMTNNB3N): public tables to maps.

Each section is a cell table, an RNA table and a DNA table in FOF-CT format. RNA maps
are computed for every cell first. DNA is read afterwards and only attached to them.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import optics
from .density import Maps

MOUSE = {0: 1, 1: 2, 2: 3, 3: 3}                # mouse 1 fits the models, mice 2 and 3 evaluate them
CENTER = ['cell_center_x_global', 'cell_center_y_global']
RADIUS = 5.                                     # RNA assignment radius, micrometers


def sources():
    return pd.read_csv(optics.DATA/'cortex_sources.tsv', sep='\t')


def _read(path, types):
    """Read columns of a FOF-CT table, whose header names the columns."""
    with open(path) as f:
        for n, row in enumerate(f, 1):
            if row.startswith('##columns='):
                names = row.split('(', 1)[1].split(')', 1)[0].split(',')
                break
            if n > 80:
                raise ValueError('Missing FOF-CT header')
    return csv.read_csv(path, csv.ReadOptions(skip_rows=n, column_names=names, block_size=2**23),
                        convert_options=csv.ConvertOptions(include_columns=list(types), column_types=types))


def _path(raw, section, kind):
    s = sources()
    return Path(raw)/s[(s.section == section) & (s.kind == kind)].name.item()


def read_cells(raw, section):
    """Cell centers. The row number identifies a cell."""
    return _read(_path(raw, section, 'cell'), {'Cell_ID': pa.string(), 'FOV_ID': pa.int32(),
                                              **dict.fromkeys(CENTER, pa.float64())}).to_pandas()


def read_rna(raw, section, genes):
    xyz = ['x_global', 'y_global', 'z_global']
    t = _read(_path(raw, section, 'rna'), {'RNA_name': pa.string(), 'FOV_ID': pa.int32(), **dict.fromkeys(xyz, pa.float64())})
    k = pc.fill_null(pc.index_in(t['RNA_name'], value_set=pa.array(genes.gene)), -1)
    keep = pc.greater_equal(k, 0)
    r = t.drop(['RNA_name']).append_column('gene', k).filter(keep).to_pandas()
    return r.dropna().reset_index(drop=True)


def read_dna(raw, section):
    t = _read(_path(raw, section, 'dna'), {'FOV_ID': pa.int32(), 'Cell_ID': pa.string(), 'Trace_ID': pa.string(),
              'Chrom': pa.string(), 'Chrom_Start': pa.int32(), 'Chrom_End': pa.int32(), **dict.fromkeys('XYZ', pa.float32())})
    return t.to_pandas()


# RNA -----------------------------------------------------------------------

def assign(cells, rna):
    """Give each detection to the nearest center of its field within 5 micrometers.

    Returns the cell of each group of detections, offsets, displacements and genes.
    Cells are ordered by field and row. Detections are ordered by gene.
    """
    by_field = rna.groupby('FOV_ID').indices
    ids, count, xyz, gene = [], [], [], []
    for f, c in cells.groupby('FOV_ID', sort=True):
        if f not in by_field:
            continue
        r = rna.iloc[by_field[f]]
        p, g, center = r[['x_global', 'y_global', 'z_global']].to_numpy(float), r.gene.to_numpy(), c[CENTER].to_numpy(float)
        d, j = cKDTree(center).query(p[:, :2])
        k = np.flatnonzero(d <= RADIUS)
        k = k[np.lexsort((g[k], j[k]))]
        x = p[k]
        x[:, :2] -= center[j[k]]
        n = np.bincount(j[k], minlength=len(c))
        ids.append(c.index.to_numpy()[n > 0]); count.append(n[n > 0]); xyz.append(x.astype('f')); gene.append(g[k].astype('uint16'))
    ids, count, xyz, gene = map(np.concatenate, (ids, count, xyz, gene))
    return ids, np.r_[0, count.cumsum()], xyz, gene


def remove_repeats(rna, section, strict=False, draw=0):
    """Keep one random detection of each group linked across consecutive planes."""
    keep = []
    for field, ix in rna.groupby('FOV_ID', sort=True).indices.items():
        t = rna.iloc[ix]
        x, y, z, g = (t[k].to_numpy(float) for k in ('x_global', 'y_global', 'z_global', 'gene'))
        order = np.lexsort((y, x, z, g))
        x, y, z, g = x[order], y[order], z[order], g[order]
        i, j = cKDTree(np.c_[x, y, g]).query_pairs(.350000001, output_type='ndarray').T
        d, dz = np.hypot(x[i]-x[j], y[i]-y[j]), abs(z[i]-z[j])
        link = (dz <= 1) & (d <= .35) if strict else (dz == 1) & (d <= .20)
        seed = np.random.SeedSequence([20261216, 85335, section, int(field) & 0xffffffff, *([draw] if draw else [])])
        priority = np.random.PCG64(seed).random_raw(len(t))
        _, group = connected_components(coo_matrix((np.ones(link.sum()), (i[link], j[link])), shape=(len(t),)*2), directed=False)
        first = np.lexsort((priority, group))
        first = first[np.r_[True, np.diff(group[first]) != 0]]
        keep.append(ix[order[np.sort(first)]])
    return rna.iloc[np.concatenate(keep)].reset_index(drop=True)


def rna_maps(ids, cells, offset, xyz, maxima, score, genes):
    """One map per cell and autosome with positive maxima from at least two genes."""
    rms = np.sqrt(np.add.reduceat(np.square(xyz[:, :2].astype(float)).sum(1), offset[:-1])/np.diff(offset))
    t = maxima[['cell', 'gene', 'x', 'y', 'chrom']].assign(score=np.asarray(score, float))
    t = t[t.chrom <= 19].sort_values(['cell', 'chrom', 'gene'], kind='stable')
    key = t.cell.to_numpy(np.int64)*32 + t.chrom.to_numpy()
    positive = pd.Series(key[t.score > 0]).groupby(key[t.score > 0]).size()     # only to index eligible maps
    genes_seen = t[t.score > 0].groupby(key[t.score > 0]).gene.nunique().reindex(positive.index)
    good = genes_seen[genes_seen >= 2]
    t, key = t[np.isin(key, good.index)], key[np.isin(key, good.index)]
    unit, n = np.unique(key, return_counts=True)
    cell = unit//32
    top = t.score.groupby(key).max()
    strong = t[t.score >= .15].groupby(key[t.score >= .15]).gene.nunique().reindex(unit, fill_value=0)
    maps = pd.DataFrame(dict(field=cells.FOV_ID.to_numpy()[ids[cell]], cell=ids[cell], chrom=unit % 32, rms=rms[cell].clip(2, 4),
                             n=n, genes=good.reindex(unit).to_numpy(), top_score=top.reindex(unit).to_numpy(), strong_genes=strong.to_numpy()))
    sites = np.c_[t[['x', 'y', 'score']].to_numpy(float), genes.mid.to_numpy()[t.gene]*1e-6, t.gene]
    return maps, sites


def locate(raw, section, repeats='keep'):
    """RNA maps of a whole section. DNA is not read."""
    genes, cells = optics.panel(), read_cells(raw, section)
    rna = read_rna(raw, section, genes)
    if repeats != 'keep':
        rna = remove_repeats(rna, section, repeats == 'strict')
    ids, offset, xyz, gene = assign(cells, rna)
    maxima = optics.find_maxima(offset, xyz, gene, cells.FOV_ID.to_numpy()[ids], genes)
    rule = optics.score if repeats == 'keep' else optics.score_single
    maps, sites = rna_maps(ids, cells, offset, xyz, maxima, rule(maxima, genes, held_out_fields=MOUSE[section] == 1), genes)
    count = dict(section=section, mouse=MOUSE[section], centers=len(cells), empty_centers=len(cells)-len(ids),
                 assigned_rna=len(gene), maxima=len(maxima), cells_with_maps=maps.cell.nunique(), eligible_maps=len(maps),
                 retained_maxima=len(sites), positive_maxima=int((sites[:, 2] > 0).sum()), mean_genes=maps.genes.mean(),
                 maps_five_genes=int((maps.genes >= 5).sum()), strong_maps=int((maps.strong_genes >= 2).sum()),
                 top_score_maps=int((maps.top_score >= .15).sum()))
    return maps, sites, cells, genes, count


# DNA -----------------------------------------------------------------------

def register(source, target):
    """Affine map of DNA centroids to cell centers, dropping large residuals twice."""
    a = np.c_[source, np.ones(len(source))]
    keep = np.ones(len(a), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(a[keep], target[keep], rcond=None)[0]
        e = np.linalg.norm(a @ coef - target, axis=1)
        keep = e <= max(3., 3*np.median(e))
    return coef


def dna_spots(cells, dna, rna_fields):
    """Registered DNA of cells with at least 100 spots, in fields with at least 20 such cells."""
    at = pd.MultiIndex.from_frame(cells[['FOV_ID', 'Cell_ID']]).get_indexer(pd.MultiIndex.from_frame(dna[['FOV_ID', 'Cell_ID']]))
    xyz = dna[['X', 'Y', 'Z']].to_numpy('f')
    ok = np.flatnonzero((at >= 0) & np.isfinite(xyz).all(1))
    order = ok[np.argsort(at[ok], kind='stable')]
    hit, n = np.unique(at[order], return_counts=True)
    start = np.r_[0, n.cumsum()]
    mean = np.add.reduceat(xyz[order], start[:-1], axis=0, dtype=float)/n[:, None]
    out = []
    usable = pd.Series(np.flatnonzero(n >= 100)).groupby(cells.FOV_ID.to_numpy()[hit[n >= 100]])
    for field, u in usable:
        if len(u) < 20 or field not in rna_fields:
            continue
        u = u.to_numpy()
        center = cells[CENTER].to_numpy(float)[hit[u]]
        coef = register(mean[u, :2], center)
        for j, c in zip(u, center):
            rows = order[start[j]:start[j+1]]
            a = xyz[rows].astype(float)
            out.append((np.full(len(rows), hit[j]), rows, (a[:, :2] @ coef[:2] + coef[2] - c).astype('f')))
    cell, rows, xy = map(np.concatenate, zip(*out))
    d = dna.iloc[rows]
    c = d.Chrom.str[3:].replace({'X': '20', 'Y': '21'}).astype(int).to_numpy()
    return pd.DataFrame(dict(cell=cell, chrom=c, mb=.5e-6*(d.Chrom_Start.to_numpy(float)+d.Chrom_End.to_numpy()),
                             trace=d.Trace_ID.to_numpy(), x=xy[:, 0], y=xy[:, 1], z=d.Z.to_numpy()))


def doublets(spots, use_traces=True):
    """Loci with exactly two spots, on the two traces of a chromosome with exactly two traces."""
    d = spots[spots.chrom <= 19]
    key = ['cell', 'chrom', 'mb']
    if use_traces:
        trace = pd.factorize(d.trace)[0]
        traces = d.assign(t=trace).drop_duplicates('t').groupby(['cell', 'chrom']).size()
        two = traces[traces == 2].index
    d = d.sort_values(key, kind='stable')
    n = d.groupby(key, sort=False).cell.transform('size').to_numpy()
    d = d[n == 2]
    a, b = d.iloc[::2].reset_index(drop=True), d.iloc[1::2].reset_index(drop=True)
    if use_traces:
        ok = (a.trace != b.trace) & pd.MultiIndex.from_frame(a[['cell', 'chrom']]).isin(two)
        a, b = a[ok], b[ok]
    return pd.DataFrame(dict(cell=a.cell, chrom=a.chrom, mb=a.mb, x1=a.x, y1=a.y, z1=a.z, x2=b.x, y2=b.y, z2=b.z,
                             trace1=a.trace, trace2=b.trace)).reset_index(drop=True)


def gene_distance(chrom, mb, genes):
    """Distance in megabases to the closest panel gene on the chromosome, detected or not."""
    out = np.full(len(mb), np.inf)
    for c, g in genes.groupby('chrom'):
        k = chrom == c
        out[k] = abs(np.asarray(mb)[k, None] - g.mid.to_numpy()*1e-6).min(1)
    return out


def join(maps, sites, pairs, genes, section):
    """Attach DNA loci more than 1 Mb from every panel gene to their RNA maps."""
    near = gene_distance(pairs.chrom.to_numpy(), pairs.mb.to_numpy(), genes)
    d = pairs[near > 1].assign(near=near[near > 1])
    parent = pd.MultiIndex.from_frame(maps[['cell', 'chrom']]).get_indexer(pd.MultiIndex.from_frame(d[['cell', 'chrom']]))
    d, parent = d[parent >= 0], parent[parent >= 0]
    order = np.lexsort((d.mb, parent))
    d, parent = d.iloc[order], parent[order]
    use, n = np.unique(parent, return_counts=True)
    begin = np.r_[0, maps.n.cumsum()]
    rows = np.concatenate([np.arange(begin[i], begin[i+1]) for i in use])
    info = maps.iloc[use].drop(columns=['rms', 'n']).reset_index(drop=True)
    info.insert(0, 'section', section)
    return Maps(sites[rows], np.r_[0, maps.n.to_numpy()[use].cumsum()], d[['x1', 'y1', 'x2', 'y2', 'mb']].to_numpy(float),
                np.r_[0, n.cumsum()], maps.rms.to_numpy()[use], info, d.near.to_numpy())


def prepare(raw, section, repeats='keep'):
    """Maps with DNA. Returns the main set, the set that ignores trace labels and a table of counts."""
    maps, sites, cells, genes, count = locate(raw, section, repeats)
    spots = dna_spots(cells, read_dna(raw, section), set(cells.FOV_ID.to_numpy()[maps.cell]))
    main = join(maps, sites, doublets(spots), genes, section)
    count.update(dna_cells=spots.cell.nunique(), maps_in_dna_cells=int(maps.cell.isin(spots.cell).sum()), measured_maps=len(main),
                 measured_cells=main.info.cell.nunique(), measured_loci=len(main.loci))
    return main, join(maps, sites, doublets(spots, False), genes, section), count


def without_gene(m, gene, genes):
    """Remove one gene from all maps and reapply the rule of two genes."""
    g = int(genes.index[genes.gene == gene][0])
    owner = np.repeat(np.arange(len(m)), np.diff(m.site_offset))
    keep = m.sites[:, 4] != g
    positive = keep & (m.sites[:, 2] > 0)
    n = pd.DataFrame(dict(o=owner[positive], g=m.sites[positive, 4])).groupby('o').g.nunique().reindex(np.arange(len(m)), fill_value=0)
    ok = n.to_numpy() >= 2
    s, l = keep & ok[owner], ok[m.owner]
    return Maps(m.sites[s], np.r_[0, np.bincount(owner[s], minlength=len(m))[ok].cumsum()], m.loci[l], np.r_[0, m.n[ok].cumsum()],
                m.rms[ok], m.info[ok].reset_index(drop=True), m.near[l])
