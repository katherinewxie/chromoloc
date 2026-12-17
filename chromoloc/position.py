"""Average nuclear position of each DNA locus, a baseline that uses no RNA.

Each locus has one central Gaussian whose width reflects how far that locus
tends to lie from the center of the cell. It knows the genomic position of a
query but nothing about where the chromosome lies in a particular cell.
"""
import numpy as np
import pandas as pd


class AveragePosition:
    """Squared widths in units of the squared RNA size of the cell."""

    def __init__(self, table, default):
        self.table, self.default = table, np.asarray(default, float)

    @staticmethod
    def _key(chrom, mb):
        return pd.MultiIndex.from_arrays([np.asarray(chrom), np.asarray(mb)])

    @classmethod
    def fit(cls, m, keep, toward='chromosome', strength=50.):
        """Shrink each locus toward its chromosome or toward a common value.

        strength is the weight of the shrinkage target, in measurements of a locus.
        With toward given as a number, strength is relative to the mean weight of a locus.
        """
        k = keep[m.owner]
        ratio = (m.r2.mean(1)/(2*m.rms[m.owner]**2))[k]
        mass = (1/m.n[m.owner])[k]
        chrom, mb = m.chrom[k], m.loci[k, 4]
        if toward == 'chromosome':
            mass = mass/mass.mean()
        g = pd.DataFrame(dict(m=mass, r=mass*ratio)).groupby([chrom, mb]).sum()
        by = np.bincount(chrom, mass*ratio, 23)/np.maximum(np.bincount(chrom, mass, 23), 1e-300)
        if toward == 'chromosome':
            center = by[g.index.get_level_values(0)]
            default = by
        else:
            center = toward
            strength = strength*g.m.mean()
            default = np.full(23, toward)
        return cls((g.r + strength*center)/(g.m + strength), default)

    def scale2(self, m):
        """Squared width of every locus of m. An unseen locus gets the default of its chromosome."""
        v = self.table.reindex(self._key(m.chrom, m.loci[:, 4])).to_numpy()
        return np.where(np.isnan(v), self.default[m.chrom], v)

    def to_frame(self):
        t = self.table.rename_axis(['chrom', 'mb']).rename('scale2').reset_index()
        return t
