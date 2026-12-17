"""The numbers quoted in the paper, read from the released tables."""
import pytest

from chromoloc.figures import picker, read

T = read('cortex/estimates.tsv'); P = picker(T[T.subset == 'all'])
QUOTED = {('gain', 'chromosome - position'): (.135, .105), ('gain', 'chromosome - other chromosomes'): (.214, .182),
          ('gain', 'chromosome - rotated'): (.296, .245), ('gain', 'regional - best gene'): (.052, .039),
          ('gain', 'regional - chromosome'): (.0043, .0038), ('order accuracy', 'regional, 20-80 Mb'): (.555, .546),
          ('order accuracy', 'position, 20-80 Mb'): (.607, .607), ('order difference', 'combined_regional - position, 20-80 Mb'): (.008, .005)}


@pytest.mark.parametrize('key', QUOTED)
def test_cortex(key):
    for mouse, v in zip((2, 3), QUOTED[key]):
        digits = len(str(v).split('.')[1])
        assert round(P(*key, group=mouse)[0], digits) == v


def test_repeats_removed():
    t = read('cortex/estimates_remove.tsv'); p = picker(t[t.subset == 'all'])
    assert [round(p('gain', 'chromosome - position', group=k)[0], 3) for k in (2, 3)] == [.107, .085]


def test_cerebellum_criteria():
    d = read('cerebellum/replicate2.tsv').set_index('name')
    for name, v in {'chromosome - position': .043, 'chromosome - rotated': .075, 'chromosome - other chromosomes': .046}.items():
        assert round(d.estimate[name], 3) == v and d.lo[name] > 0 and min(map(float, d.by_field[name].split())) > 0


def test_colocalization():
    t = read('colocalization/shares.tsv'); t = t[(t.tool == 'SCRIN') & (t.top == 'all') & (t.order == 'default') & (t.genes == 'all')]
    last, first = (t[t.direction == k].set_index('section').same for k in ('last', 'first'))
    assert [round(last[s], 2) for s in ('GSM9730462', 'GSM9939628')] == [.49, .20]
    assert [round(first[s], 2) for s in ('GSM9730462', 'GSM9939628')] == [.46, .20]
    d = read('colocalization/by_distance.tsv')
    for _, v in d[d.distance != 'different chromosomes'].groupby('section'):
        assert (v.fold.diff().dropna() < 0).all() and v.fold.min() > 2
