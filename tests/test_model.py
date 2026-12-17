"""Checks of the density code against direct calculations on small random maps."""
import numpy as np
import pandas as pd
import pytest

from chromoloc import density
from chromoloc.density import Maps, Model
from chromoloc.position import AveragePosition
from chromoloc.stats import cell_bootstrap, field_interval

RNG = np.random.default_rng(7)


def maps(n=12, chromosomes=3):
    S, L, info = [], [], []
    for i in range(n):
        for c in range(1, chromosomes+1):
            k, m = RNG.integers(3, 9), RNG.integers(2, 7)
            gene = np.sort(RNG.integers(0, 4, k)); gene[0], gene[-1] = 0, 3
            S.append(np.c_[RNG.normal(0, 1.5, (k, 2)), RNG.uniform(.01, .4, k), 20.*gene+5*c, gene])
            L.append(np.c_[RNG.normal(0, 1.5, (m, 4)), np.sort(RNG.choice(200, m, False))*.5])
            info.append(dict(section=0, field=i % 6, cell=i, chrom=c))
    rms = np.repeat(RNG.uniform(2, 4, n), chromosomes)
    o = lambda t: np.r_[0, np.cumsum([len(v) for v in t])]
    return Maps(np.vstack(S), o(S), np.vstack(L), o(L), rms, pd.DataFrame(info))


M = maps()
COEF = np.array([[.1, .05, 0], [0, .2, .01], [.02, 0, 0], [0, .03, 0], [.1, .6, .3], [0, .1, 0], [.05, 0, .01]])


def model(mode):
    c = COEF.copy()
    if mode == 'chromosome':
        c[4:] = 0
    if mode == 'unscored':
        c[:, 1:] = 0
    return Model(.7, c, mode)


def direct(m, i, mb, mode, xy):
    s = pd.DataFrame(m.sites[m.site_offset[i]:m.site_offset[i+1]], columns=['x', 'y', 'score', 'mb', 'gene'])
    return np.log(density.evaluate_density(model(mode).components(s, m.rms[i], mb), xy))


@pytest.mark.parametrize('mode', density.MODES)
def test_fast_score_equals_explicit_mixture(mode):
    fast = density.log_score(M, model(mode))
    slow = [direct(M, M.owner[j], l[4], mode, l[:4].reshape(2, 2)).mean() for j, l in enumerate(M.loci)]
    np.testing.assert_allclose(fast, slow, atol=1e-10)


def test_density_integrates_to_one():
    s = pd.DataFrame(M.sites[:M.site_offset[1]], columns=['x', 'y', 'score', 'mb', 'gene'])
    u = np.linspace(-16, 16, 321)
    z = density.evaluate_density(model('regional').components(s, 3., 10.), np.stack(np.meshgrid(u, u), -1))
    assert z.sum()*.1**2 == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize('mode', ['regional', 'best_gene'])
def test_ordering_equals_explicit_swap(mode):
    bands = {'all': (0, np.inf, 0)}
    fast, pairs = density.ordering(M, model(mode).coef, mode, .7**2, bands)
    for i in range(len(M)):
        l = M.loci[M.locus_offset[i]:M.locus_offset[i+1]]
        win = []
        for a in range(len(l)):
            for b in range(a):
                f = lambda q, y: direct(M, i, l[q, 4], mode, l[y, :4].reshape(2, 2)).mean()
                d = f(a, a)+f(b, b)-f(a, b)-f(b, a)
                win.append(.5 if abs(d) < 1e-10 else float(d > 0))
        assert pairs[i, 0] == len(win) and fast['all'][i] == pytest.approx(np.mean(win))


def test_constant_map_cannot_order():
    fast, _ = density.ordering(M, model('chromosome').coef, 'regional', .7**2, {'all': (0, np.inf, 0)})
    assert (fast['all'] == .5).all()


def test_other_chromosome_score():
    got = density.other_chromosome_score(M, model('chromosome'))
    i = 4                                       # second map of the second cell
    l = M.loci[M.locus_offset[i]:M.locus_offset[i+1], :4].reshape(-1, 2)
    assert got[i] == pytest.approx(np.mean([direct(M, j, 0, 'chromosome', l).mean() for j in (3, 5)]))


def test_gene_truncation_with_all_genes_is_the_full_model():
    np.testing.assert_allclose(density.leading_gene_scores(M, model('regional'))[:, 2], density.log_score(M, model('regional')), atol=1e-12)


def test_disk_probability():
    p, seen = density.disk_probability(M, model('regional'))
    _, top = density.design(M, 'regional')
    u = np.linspace(-1.5, 1.5, 301); g = np.stack(np.meshgrid(u, u), -1); g = g[np.hypot(*np.moveaxis(g, -1, 0)) <= 1.5]
    z = np.exp(direct(M, 0, M.loci[0, 4], 'regional', g+M.sites[top[0], :2])).sum()*.01**2
    assert p[0] == pytest.approx(z, rel=.01) and set(np.unique(seen)) <= {0, .5, 1}


def test_fit_is_nested_and_locally_optimal():
    full, broad = density.fit(M, 'regional'), density.fit(M, 'chromosome')
    loss = lambda q: -M.mean(density.log_score(M, q)).mean() + density.RIDGE*np.square(q.coef).sum()
    assert loss(full) <= loss(broad) + 1e-9
    for _ in range(20):
        near = Model(full.scale, (full.coef + RNG.normal(0, 1e-3, (7, 3))).clip(0, 10))
        assert loss(full) <= loss(near) + 1e-9


def test_average_position_shrinkage():
    keep = np.ones(len(M), bool)
    raw = AveragePosition.fit(M, keep, strength=1e-9).scale2(M)
    tight = AveragePosition.fit(M, keep, strength=1e12).scale2(M)
    k = (M.chrom == M.chrom[0]) & (M.loci[:, 4] == M.loci[0, 4])
    ratio = M.r2.mean(1)/(2*M.rms[M.owner]**2)
    assert raw[0] == pytest.approx(np.average(ratio[k], weights=1/M.n[M.owner][k]))
    assert len(np.unique(tight[M.chrom == 1].round(9))) == 1


def test_save_and_load(tmp_path):
    M.save(tmp_path/'m.npz'); m = Maps.load(tmp_path/'m.npz')
    assert np.array_equal(m.sites, M.sites) and m.info.equals(M.info)
    model('regional').save(tmp_path/'p.json'); assert np.array_equal(Model.load(tmp_path/'p.json').coef, COEF)


def test_intervals():
    v, f = RNG.normal(1, 1, 400), np.arange(400) % 20
    a = field_interval(v, np.zeros(400), f); b = cell_bootstrap(v, f, np.arange(400))
    assert a['estimate'] == pytest.approx(v.mean()) and a['lo'] < 1 < a['hi'] and b['lo'] < 1 < b['hi']
    # With one map per field this is the ordinary interval for a mean.
    from scipy.stats import t
    c = field_interval(v[:30], np.zeros(30), np.arange(30))
    assert c['hi']-c['estimate'] == pytest.approx(t.ppf(.975, 29)*v[:30].std(ddof=1)/np.sqrt(30))
