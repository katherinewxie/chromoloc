"""Checks of the steps from detections to maps, on synthetic input."""
import numpy as np
import pandas as pd
import pytest

from chromoloc import cerebellum, colocalization, cortex, optics


def synthetic(seed=0, cells=60):
    rng = np.random.default_rng(seed)
    genes = optics.panel()
    centers = pd.DataFrame(dict(FOV_ID=np.arange(cells) % 10, Cell_ID=np.arange(cells).astype(str)))
    centers['cell_center_x_global'], centers['cell_center_y_global'] = 20.*np.arange(cells), 0.
    n = 400
    i, g = np.repeat(np.arange(cells), n), rng.integers(0, 40, cells*n)
    spot = rng.normal(0, 1.5, (cells, 40, 2))
    xy = spot[i, g] + rng.normal(0, .3, (cells*n, 2)); xy[:, 0] += 20.*i
    rna = pd.DataFrame(dict(FOV_ID=i % 10, x_global=xy[:, 0], y_global=xy[:, 1], z_global=rng.integers(0, 9, cells*n).astype(float), gene=g))
    return centers, rna, genes


def test_rna_maps():
    cells, rna, genes = synthetic()
    ids, offset, xyz, gene = cortex.assign(cells, rna)
    assert np.hypot(*xyz[:, :2].T).max() <= 5.0001 and offset[-1] == len(gene)
    t = optics.find_maxima(offset, xyz, gene, cells.FOV_ID.to_numpy()[ids], genes)
    assert t.repeats.sum() <= len(gene)
    s = optics.score(t, genes)
    assert np.isfinite(s).all()
    maps, sites = cortex.rna_maps(ids, cells, offset, xyz, t, s, genes)
    assert maps.n.sum() == len(sites) and (maps.genes >= 2).all() and maps.rms.between(2, 4).all()
    # The chromosome of every site matches its map.
    assert (genes.chrom.to_numpy()[sites[:, 4].astype(int)] == np.repeat(maps.chrom, maps.n)).all()


def test_repeats_are_removed():
    cells, rna, genes = synthetic(1)
    kept = cortex.remove_repeats(rna, 0)
    ids, offset, xyz, gene = cortex.assign(cells, kept)
    t = optics.find_maxima(offset, xyz, gene, cells.FOV_ID.to_numpy()[ids], genes)
    assert len(kept) < len(rna) and (t.repeats == 1).all()


def test_doublets_need_two_traces():
    d = pd.DataFrame(dict(cell=0, chrom=[1]*6 + [2]*3, mb=[5, 5, 9, 9, 9, 12, 5, 5, 7], trace=list('abaabb') + list('cde'), x=0., y=0., z=0.))
    assert cortex.doublets(d)[['chrom', 'mb']].to_numpy().tolist() == [[1, 5]]
    assert len(cortex.doublets(d, use_traces=False)) == 2


def test_registration_recovers_affine_map():
    rng = np.random.default_rng(2); x = rng.uniform(0, 200, (60, 2))
    a = np.array([[1.01, .02], [-.02, .99], [5, -3]]); y = np.c_[x, np.ones(60)] @ a; y[:4] += 60
    np.testing.assert_allclose(cortex.register(x, y), a, atol=1e-6)


def test_compact_maximum_scores_higher():
    rng = np.random.default_rng(3)
    tight = cerebellum.find_maxima(rng.normal(0, .1, (20, 3)))
    loose = cerebellum.find_maxima(rng.normal(0, 2., (20, 3)))
    assert len(tight) == 1 and tight[0, 2] > 2*loose[:, 2].max()


def test_same_chromosome_share():
    genes = pd.DataFrame(dict(chrom=[1, 1, 1, 2], mb=[1., 3., 50., 1.]), index=list('abcd'))
    tested = (np.array(list('aaabbc')), np.array(list('bcdcdd')))
    r = colocalization.same_chromosome((np.array(['a', 'a', 'a']), np.array(['b', 'c', 'd'])), tested, genes).iloc[-1]
    assert r.same == pytest.approx(2/3) and r.tested == .5 and r.far_same == .5 and r.far_tested == pytest.approx(2/5)
