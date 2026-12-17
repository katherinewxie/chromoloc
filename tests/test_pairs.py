"""Checks of the pairs of RNA foci, on synthetic input and against the numbers quoted in the paper."""
import itertools

import numpy as np
import pandas as pd
import pytest

from chromoloc import pairs as P
from chromoloc.figures import read


def test_find_pairs_matches_direct_search():
    rng = np.random.default_rng(0)
    genes = pd.DataFrame(dict(gene=['a', 'b', 'x'], chrom=[1, 2, 20], mid=[1e7, 2e7, 3e7]))
    t = pd.DataFrame(dict(cell=rng.integers(0, 40, 500), gene=rng.integers(0, 3, 500), x=rng.normal(0, 2, 500), y=rng.normal(0, 2, 500), z=0.))
    q = rng.normal(1, 1, 500)
    found, eligible = P.find_pairs(t, q, genes, cutoff=1)
    best, n = {}, 0
    for (c, g), k in t[t.gene < 2].groupby(['cell', 'gene']).indices.items():
        k = t[t.gene < 2].index[k]; k = k[np.argsort(-q[k])][:6]
        n += len(k) > 1
        s = [min(q[i], q[j]) for i, j in itertools.combinations(k, 2) if np.hypot(t.x[i]-t.x[j], t.y[i]-t.y[j]) > P.SPACING]
        if s and max(s) > 0:
            best[c, genes.gene[g]] = max(s)
    assert eligible == n
    assert {(r.cell, r.gene): r.weaker for r in found.itertuples()} == pytest.approx(best)


def test_match_error_ignores_order():
    a = np.array([[[0, 0, 0], [5, 0, 0]]], float); b = np.array([[[5, 1, 9], [0, .5, 9]]], float)
    assert P.match_error(a, b)[0] == P.match_error(a, b[:, ::-1])[0] == 1


def test_axis_ignores_sign():
    v = np.random.default_rng(1).normal(size=(5, 3))
    assert np.allclose(P.axis(v), P.axis(-v)) and np.allclose((P.axis(v)**2).sum(1), 1)


def test_agreement_matches_direct_count():
    side = np.random.default_rng(2).normal(size=(7, 2)); s = side > 0
    direct = [((s[i, a] == s[j, b]) == (a == b)) for i, j in itertools.combinations(range(7), 2) for a in (0, 1) for b in (0, 1)]
    assert P.agreement(side) == pytest.approx(np.mean(direct))


def test_any_of_five_matches_enumeration():
    close = np.array([1, 0, 0, 1, 0, 0, 0, 0], bool)
    assert P.any_of_five(close) == pytest.approx(np.mean([close[list(c)].any() for c in itertools.combinations(range(8), 5)]))


QUOTED = {'match': (.62, .66), 'match_reflected': (.055, .051), 'R2, 5-20, foci': (.37, .33), 'R2, 5-20, radial': (.19, .16), 'R2, >80, foci - radial': (.12, .09),
          'line': (.83, .82), 'one': (.79, .77), 'line_other': (.65, .65), 'gap, near': (4.4, 4.4), 'gap, far': (5.7, 5.8), 'any, near': (.26, .28), 'any, far': (.11, .07)}


@pytest.mark.parametrize('name', QUOTED)
def test_quoted(name):
    t = read('pairs/estimates.tsv'); t = t[(t.subset == 'all') & (t['name'] == name)].set_index('mouse').estimate
    for mouse, v in zip((2, 3), QUOTED[name]):
        assert abs(t[mouse]-v) <= .5*10**-len(str(v).split('.')[1]) + 1e-9


def test_counts():
    d = read('pairs/per_pair.tsv')
    assert len(d) == 1377 and d.groupby('section').cell.nunique().sum() == 1339 and d.gene.nunique() == 12
    assert round((d.gene == 'Grm8').mean(), 2) == .67
    assert d.error.notna().sum() == 473 and d.match.sum() == 303


CHECKS = {('match at the gene', 'both foci rotated together, mean of 23 angles'): (.07, .07), ('match at the gene', 'foci of another cell, same gene and section'): (.02, .03),
          ('repeats', 'remove, draw 0: original pairs, match'): (.41, .48), ('dividing line', 'random direction, same distance from the center'): (.68, .69),
          ('dividing line', 'DNA alone (two-means)'): (.92, .92), ('maps', 'cells without a selected pair: over average position'): (.129, .102),
          ('maps', 'over average position shaped by other RNA'): (.129, .096), ('maps', 'gain reweighted to all generated maps'): (.103, .076), ('maps', 'chromosome map over best gene'): (.047, .036)}


@pytest.mark.parametrize('key', CHECKS)
def test_checks(key):
    t = read('checks/estimates.tsv'); t = t[(t.check == key[0]) & (t['name'] == key[1])].set_index('mouse').estimate
    for mouse, v in zip((2, 3), CHECKS[key]):
        assert abs(t[mouse]-v) <= .5*10**-len(str(v).split('.')[1]) + 1e-3


def test_every_chromosome_is_specific():
    t = read('checks/by_chromosome.tsv')
    assert len(t) == 38 and (t.other_lo > 0).all()
    assert set(t[t.position < 0].chrom) == {7, 19}
