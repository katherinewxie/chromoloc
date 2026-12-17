"""How often do colocalized RNAs come from one chromosome?

Pairs called by SCRIN and InSTAnT, two published tools, are compared with all pairs
they tested. Both tools measure closeness of different RNAs within cells. Neither
is told on which chromosome a gene lies.
"""
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .cerebellum import RESERVED


def gene_positions(path):
    """Autosome and midpoint of every gene in a UCSC ncbiRefSeqCurated table."""
    t = pd.read_csv(path, sep='\t', header=None, usecols=[2, 4, 5, 12], names=['chrom', 'start', 'end', 'gene'])
    t = t[t.chrom.isin([f'chr{i}' for i in range(1, 20)])]
    one = t.groupby('gene').chrom.nunique() == 1
    g = t[t.gene.map(one)].groupby('gene').agg(chrom=('chrom', 'first'), start=('start', 'min'), end=('end', 'max'))
    return pd.DataFrame(dict(chrom=g.chrom.str[3:].astype(int), mb=(g.start+g.end)/2e6))


def sample_cells(path, modulus=6):
    """Transcripts with quality of at least 20 in one sixth of the cells of a Xenium section."""
    columns = ['cell_id', 'feature_name', 'x_location', 'y_location', 'z_location', 'qv', 'is_gene']
    parts = []
    for b in pq.ParquetFile(path).iter_batches(4_000_000, columns=columns):
        keep = pc.and_(pc.and_(b['is_gene'], pc.greater_equal(b['qv'], 20)), pc.not_equal(b['cell_id'], 'UNASSIGNED'))
        d = b.filter(keep).drop_columns(['qv', 'is_gene']).to_pandas()
        parts.append(d[pd.util.hash_array(d.cell_id.to_numpy(object)) % modulus == 0])
    d = pd.concat(parts, ignore_index=True)
    d.columns = ['cell', 'gene', 'x', 'y', 'z']
    d = d[~d.gene.astype(str).str.upper().isin(RESERVED)]
    d = d[d.groupby('cell').gene.transform('size').between(30, 8000)]
    d['cell'] = pd.factorize(d.cell)[0]
    return d.sort_values('cell', kind='stable', ignore_index=True)[['x', 'y', 'z', 'gene', 'cell']]


def unordered(a, b):
    a, b = np.asarray(a, str), np.asarray(b, str)
    return np.where(a < b, a, b), np.where(a < b, b, a)


def same_chromosome(ranked, tested, genes, far=5.):
    """Share of pairs from one chromosome at the top of a ranking and among all tested pairs.

    The columns headed far leave out pairs on one chromosome at most 5 Mb apart.
    """
    def describe(pairs):
        (c1, m1), (c2, m2) = ((genes.chrom.reindex(g).to_numpy(), genes.mb.reindex(g).to_numpy()) for g in pairs)
        same = c1 == c2
        return same, ~same | (abs(m1-m2) > far)
    s0, f0 = describe(tested)
    s, f = describe(ranked)
    rows = []
    for top in (100, 500, 'all'):
        k = slice(None) if top == 'all' else slice(top)
        rows.append(dict(top=top, pairs=len(s[k]), same=s[k].mean(), tested=s0.mean(), far_same=s[f][k].mean(),
                         far_tested=s0[f0].mean(), far_ratio=s[f][k].mean()/s0[f0].mean()))
    return pd.DataFrame(rows)


def read_scrin(path, genes, keep='last'):
    """One row per pair of different autosomal genes, ordered as SCRIN orders them.

    SCRIN tests both directions of a pair and by default keeps the one with the larger q value
    (--pair_keep last). keep='first' is its more permissive option.
    """
    d = pd.read_csv(path, usecols=['gene_A', 'gene_B', 'qvalue_BH', 'enrichment_ratio'])
    d = d[d.gene_A.isin(genes.index) & d.gene_B.isin(genes.index) & (d.gene_A != d.gene_B)]
    d = d.sort_values(['qvalue_BH', 'enrichment_ratio'], ascending=[True, False], kind='stable')
    d['a'], d['b'] = unordered(d.gene_A, d.gene_B)
    return d.drop_duplicates(['a', 'b'], keep=keep)


def evaluate_scrin(path, genes, among=None):
    """Shares for both ways to merge directions, and for pairs of the genes in among."""
    out = []
    for keep in ('last', 'first'):
        d = read_scrin(path, genes, keep)
        for subset in (None, among):
            if subset is not None:
                d = d[d.a.isin(subset) & d.b.isin(subset)]
            names = np.array(sorted(set(d.a) | set(d.b)))
            called = d[d.qvalue_BH < 1e-5]
            by_ratio = called.sort_values('enrichment_ratio', ascending=False, kind='stable')
            for name, t in (('default', called), ('enrichment', by_ratio)):
                r = same_chromosome((t.a, t.b), (d.a, d.b), genes).assign(order=name, direction=keep, genes='all' if subset is None else 'InSTAnT genes')
                r['far_p'] = [permutation((t.a, t.b), names, genes, n) for n in r.top]
                out.append(r)
            if among is None:
                break
    return pd.concat(out)


def permutation(ranked, names, genes, top, draws=1000, seed=0):
    """P value for the share beyond 5 Mb when positions are permuted among genes.

    The pairs, and so the number of pairs of every gene, stay the same.
    """
    n = None if top == 'all' else int(top)
    i, j = (np.searchsorted(names, np.asarray(g, str)) for g in ranked)
    chrom, mb = genes.chrom.reindex(names).to_numpy(), genes.mb.reindex(names).to_numpy()

    def share(p):
        same = chrom[p[i]] == chrom[p[j]]
        return same[~same | (abs(mb[p[i]]-mb[p[j]]) > 5)][:n].mean()
    rng = np.random.default_rng(seed)
    seen = share(np.arange(len(names)))
    return (1 + sum(share(rng.permutation(len(names))) >= seen for _ in range(draws)))/(draws+1)


BANDS = {'0-1': (-1, 1), '1-5': (1, 5), '5-20': (5, 20), '20-50': (20, 50), '>50': (50, np.inf)}


def by_distance(path, genes):
    """Chance that SCRIN calls a pair, by genomic distance, over that of pairs on different chromosomes."""
    d = read_scrin(path, genes)
    called = (d.qvalue_BH < 1e-5).to_numpy()
    c1, c2, m1, m2 = (genes[k].reindex(g).to_numpy() for k in ('chrom', 'mb') for g in (d.a, d.b))
    same, gap = c1 == c2, abs(m1-m2)
    rows = [dict(distance='different chromosomes', tested=int((~same).sum()), called=int(called[~same].sum()))]
    for name, (lo, hi) in BANDS.items():
        k = same & (gap > lo) & (gap <= hi)
        rows.append(dict(distance=name, tested=int(k.sum()), called=int(called[k].sum())))
    t = pd.DataFrame(rows)
    t['fold'] = t.called/t.tested/(t.called[0]/t.tested[0])
    return t


def evaluate_instant(path, genes, seed=0):
    """Ties in the global p value are broken at random."""
    p = pd.read_csv(path, index_col=0)
    i, j = np.triu_indices(len(p), 1)
    g, v = p.index.astype(str).to_numpy(), p.to_numpy()[i, j]
    k = np.isin(g[i], genes.index) & np.isin(g[j], genes.index)
    a, b, v = g[i[k]], g[j[k]], v[k]
    o = np.lexsort((np.random.default_rng(seed).random(len(v)), v))
    t = same_chromosome((a[o], b[o]), (a, b), genes).assign(order='default', direction='-', genes='InSTAnT genes')
    t = t[t.top != 'all']
    return t.assign(far_p=[permutation((a[o], b[o]), np.unique(g[np.isin(g, genes.index)]), genes, n) for n in t.top])
