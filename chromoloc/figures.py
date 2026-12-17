"""Figures of the paper, drawn from the tables in results/."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import pandas as pd

from .density import Model, evaluate_density
from .evaluate import Fitted
from .pairs import TOLERANCE

ROOT = Path(__file__).resolve().parents[1]
INK, SUB, GRID = '#1c2733', '#55626e', '#e3e7ea'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'
HOMOLOG = {1: '#4a3aa7', 2: '#1baf7a'}
MICE = {2: (BLUE, 'o', 'Mouse 2'), 3: (ORANGE, 'D', 'Mouse 3')}
BLUES = LinearSegmentedColormap.from_list('density', ['#ffffff', '#d7e6f8', '#9cc3ee', '#5a98df', '#2a6cbb', '#123f78'])
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.6, 'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#9aa5ae', 'axes.linewidth': .7, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': SUB, 'ytick.color': SUB, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'xtick.major.width': .6, 'ytick.major.width': .6, 'axes.axisbelow': True,
                     'legend.facecolor': 'white', 'legend.edgecolor': 'none', 'legend.framealpha': .85, 'legend.borderpad': .2, 'legend.fontsize': 7.4, 'xtick.labelsize': 7.4, 'ytick.labelsize': 7.4})


def read(name):
    return pd.read_csv(ROOT/'results'/name, sep='\t')


def title(f, x, y, letter, text):
    f.text(x, y, letter, fontsize=11, fontweight='bold', va='baseline')
    f.text(x+.027, y, text, fontsize=8.4, fontweight='bold', va='baseline')


def interval(a, x, y, lo, hi, color, marker, vertical=False, ms=5.2):
    e = [[y-lo], [hi-y]] if vertical else [[x-lo], [hi-x]]
    a.errorbar(x, y, **{'yerr' if vertical else 'xerr': e}, color=color, fmt=marker, ms=ms, mec='white', mew=.5,
               elinewidth=1.3, capsize=2, capthick=1, zorder=4)


def forest(a, rows, groups, xlabel):
    """Rows of (label, {group: (estimate, lo, hi)}) from top to bottom."""
    n = len(rows)
    for i, (_, v) in enumerate(rows):
        for j, (k, (c, mark, _)) in enumerate(groups.items()):
            est, lo, hi = v[k]
            interval(a, est, n-1-i + .15*(1-2*j), lo, hi, c, mark)
    a.set(yticks=range(n), yticklabels=[r[0] for r in rows[::-1]], ylim=(-.55, n-.45), xlabel=xlabel)
    a.tick_params(axis='y', length=0)
    a.spines['left'].set_visible(False)
    a.axvline(0, color=SUB, lw=.8)
    a.grid(axis='x', lw=.6, color=GRID)


def legend(a, groups, **k):
    h = [plt.Line2D([], [], color=c, marker=m, ls='none', ms=5.2, mec='white') for c, m, _ in groups.values()]
    a.legend(h, [g[2] for g in groups.values()], handletextpad=.2, **k)


def picker(t, scale=1.):
    def pick(kind, name, key='mouse', group=2):
        r = t[(t.kind == kind) & (t.name == name) & (t[key] == group)]
        if len(r) != 1:
            raise KeyError((kind, name, group))
        return tuple(scale*r[['estimate', 'lo', 'hi']].iloc[0])
    return pick


def checks(scale=1.):
    t = read('checks/estimates.tsv')

    def pick(check, name, mouse):
        r = t[(t.check == check) & (t['name'] == name) & (t.mouse == mouse)]
        if len(r) != 1:
            raise KeyError((check, name, mouse))
        return tuple(scale*r[['estimate', 'lo', 'hi']].iloc[0])
    return pick


def save(f, out, name):
    Path(out).mkdir(parents=True, exist_ok=True)
    f.savefig(Path(out)/f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    f.savefig(Path(out)/f'{name}.png', dpi=220)
    plt.close(f)


VIOLET = '#4a3aa7'
REPLICATES = {1: (VIOLET, 's', 'Replicate 1 (held-out fields)'), 2: (GREEN, 'o', 'Replicate 2 (confirmation)')}


# Cells ---------------------------------------------------------------------

def cell_axes(f, box):
    a = f.add_axes(box)
    a.add_patch(Circle((0, 0), 5, fc='#f6f8f9', ec='#9aa5ae', lw=.9, zorder=0))
    a.set(xlim=(-6, 6), ylim=(-6, 6), aspect='equal'); a.axis('off')
    return a


def scale_bar(a, x=-5.9, y=-5.6):
    a.plot([x, x+2], [y, y], color=INK, lw=1.6, solid_capstyle='butt'); a.text(x+1, y+.2, '2 µm', ha='center', va='bottom', fontsize=7)


def example(figure, name):
    e = read('pairs/example_cells.tsv'); e = e[(e.figure == figure) & (e.example == name)]
    rna, dna = (read(f'pairs/example_{k}.tsv') for k in ('rna', 'dna'))
    return e.iloc[0], rna[rna.row == e.index[0]], dna[dna.row == e.index[0]]


def foci(e):
    return np.array([[e.x1, e.y1], [e.x2, e.y2]])


def gene_dna(e, dna):
    """The two DNA copies at the measured locus closest to the gene, in the order of the foci."""
    one = dna[~dna.duplicated(['homolog', 'mb'], keep=False)]
    t = one.pivot(index='mb', columns='homolog', values=['x', 'y']).dropna()
    r = t.iloc[abs(t.index.to_numpy()-e.mb).argmin()]
    d, x = np.array([[r['x'][h], r['y'][h]] for h in (1, 2)]), foci(e)
    direct, crossed = (np.linalg.norm(x-d[o], axis=1) for o in ([0, 1], [1, 0]))
    order = [0, 1] if direct.max() <= crossed.max() else [1, 0]
    return d[order], np.array([1, 2])[order], min(direct, crossed, key=max)


def draw_rna(a, e, rna, others=False):
    if others:
        o = rna[rna.gene != e.gene]; a.scatter(o.x, o.y, s=2.2, color='#c3cbd1', linewidths=0, zorder=1)
    r = rna[rna.gene == e.gene]; a.scatter(r.x, r.y, s=15, color=INK, edgecolors='white', linewidths=.5, zorder=5)


def draw_foci(a, e):
    for x in foci(e):
        a.add_patch(Circle(x, .62, fc='none', ec=ORANGE, lw=1.7, zorder=6))


def draw_dna(a, e, dna, copies=True):
    for h, d in dna.groupby('homolog'):
        a.plot(d.x, d.y, color=HOMOLOG[h], lw=.4, alpha=.35, zorder=2)
        a.scatter(d.x, d.y, s=8, color=HOMOLOG[h], alpha=.6, linewidths=0, zorder=3)
    if copies:
        d, h, _ = gene_dna(e, dna)
        for x, k in zip(d, h):
            a.scatter(*x, s=78, marker='P', color=HOMOLOG[k], edgecolors='white', linewidths=1, zorder=5.5)


# Figure 1 ------------------------------------------------------------------

def schematic(f, boxes):
    """Drawn with invented positions. No data."""
    def path(c, seed, tilt):
        r = np.random.default_rng(seed); p = np.cumsum(r.normal(0, 1, (120, 2)), 0)
        p = np.stack([np.convolve(v, np.ones(9)/9, 'valid') for v in p.T], 1); p -= p.mean(0); p = p/abs(p).max()*1.75
        c_, s_ = np.cos(tilt), np.sin(tilt)
        return np.array(c) + p @ np.array([[c_, s_], [-s_, c_]])
    lines = {1: path((-2.1, 1.5), 3, .3), 2: path((2.0, -1.6), 8, 1.2)}
    loci = {h: p[58] for h, p in lines.items()}
    r = np.random.default_rng(12)
    near = {h: x + r.normal(0, .38, (6, 2)) for h, x in loci.items()}
    far = np.array([[-.6, -3.6], [.2, 1.2], [-3.9, -1.2], [.9, 4.2], [4.1, 1.2]])
    for k, box in enumerate(boxes):
        a = cell_axes(f, box)
        if k < 2:
            for h, p in lines.items():
                a.plot(*p.T, color=HOMOLOG[h], lw=1.7, alpha=1 if not k else .35, solid_capstyle='round', zorder=2)
                a.scatter(*loci[h], s=62, marker='P', color=HOMOLOG[h], edgecolors='white', linewidths=.9, zorder=6 if not k else 3)
        if k:
            a.scatter(*np.r_[near[1], near[2], far].T, s=15, color=INK, edgecolors='white', linewidths=.5, zorder=5)
        if not k:
            a.text(-2.1, 4.0, 'homolog 1', ha='center', va='center', fontsize=7.4); a.text(2.0, -4.05, 'homolog 2', ha='center', va='center', fontsize=7.4)
            a.annotate('same gene,\ntwo copies', loci[1], (2.5, 2.9), fontsize=7.4, ha='center', va='center', arrowprops=dict(arrowstyle='-', color=SUB, lw=.7, shrinkB=5))
            a.annotate('', loci[2], (2.5, 2.1), arrowprops=dict(arrowstyle='-', color=SUB, lw=.7, shrinkB=5))
        if k == 1:
            a.annotate('RNA that\nhas dispersed', far[0], (-2.4, -2.2), fontsize=7.4, ha='center', va='center', arrowprops=dict(arrowstyle='-', color=SUB, lw=.7, shrinkB=3))
        if k == 2:
            c = np.array([near[h].mean(0) for h in (1, 2)])
            for x in c:
                a.add_patch(Circle(x, .95, fc='none', ec=ORANGE, lw=1.7, zorder=6))
            u = (c[1]-c[0])/np.linalg.norm(c[1]-c[0])
            a.add_artist(FancyArrowPatch(c[0]+1.05*u, c[1]-1.05*u, arrowstyle='<|-|>', mutation_scale=8, color=ORANGE, lw=1.2, zorder=4))
            a.text(-1.7, -2.3, 'position,\norientation,\nseparation', ha='center', va='center', fontsize=7.4)


def figure1(out):
    f = plt.figure(figsize=(7.2, 8.05))
    X, S, H = (.02, .35, .68), .30, .30*7.2/8.05
    rows = (.672, .352, .022)
    title(f, .012, .977, 'a', 'Idea: RNA that stays near its gene marks both homologs')
    title(f, .012, .656, 'b', 'One real cell')
    title(f, .012, .327, 'c', 'Three more cells, with other genes')
    schematic(f, [[x, rows[0], S, H] for x in X])
    for x, text in zip(X, ('Two homologs carry the gene', 'RNA is made at each copy', 'RNA alone suggests where both lie')):
        f.text(x+S/2, rows[0]+H+.003, text, ha='center', fontsize=7.6)
    e, rna, dna = example('figure 1', 'Grm8')
    a = cell_axes(f, [X[0], rows[1], S, H]); draw_rna(a, e, rna, True); scale_bar(a)
    a.text(5.9, -5.7, f'{len(rna):,} RNAs, {(rna.gene == e.gene).sum()} of $\\it{{Grm8}}$', ha='right', va='bottom', fontsize=7)
    b = cell_axes(f, [X[1], rows[1], S, H]); draw_rna(b, e, rna); draw_foci(b, e)
    c = cell_axes(f, [X[2], rows[1], S, H]); draw_dna(c, e, dna); draw_rna(c, e, rna); draw_foci(c, e)
    _, _, d = gene_dna(e, dna)
    c.text(5.9, -5.7, 'RNA to DNA: ' + ' and '.join(f'{v:.2f}' for v in d) + ' µm', ha='right', va='bottom', fontsize=7)
    for x, text in zip(X, ('1. RNA image, $\\it{Grm8}$ in black', '2. Two foci found from RNA alone', '3. Measured DNA of both chromosomes 6')):
        f.text(x+S/2, rows[1]+H+.003, text, ha='center', fontsize=7.6)
    for x, g in zip(X, ('Inpp4b', 'Gpc6', 'Egfem1')):
        e, rna, dna = example('figure 1', g); a = cell_axes(f, [x, rows[2], S, H])
        draw_dna(a, e, dna); draw_rna(a, e, rna); draw_foci(a, e); _, _, d = gene_dna(e, dna)
        a.text(5.9, -5.7, ' and '.join(f'{v:.2f}' for v in d) + ' µm', ha='right', va='bottom', fontsize=7)
        f.text(x+S/2, rows[2]+H+.003, f'$\\it{{{g}}}$, chromosome {e.chrom}', ha='center', fontsize=7.6)
    h = [plt.Line2D([], [], marker='o', ls='none', color=INK, ms=4), plt.Line2D([], [], marker='o', ls='none', mfc='none', mec=ORANGE, mew=1.6, ms=8),
         *(plt.Line2D([], [], marker='o', ls='none', color=HOMOLOG[k], ms=3.6, alpha=.8) for k in (1, 2)), plt.Line2D([], [], marker='P', ls='none', color=SUB, ms=7, mec='white')]
    f.legend(h, ['RNA of the gene', 'RNA focus', 'DNA, homolog 1', 'DNA, homolog 2', 'DNA at the gene'], loc='lower center', bbox_to_anchor=(.5, -.006), ncols=5, handletextpad=.2, columnspacing=1.6)
    save(f, out, 'figure1')


# Figure 2 ------------------------------------------------------------------

def pair_picker(tag='', subset='all', scale=1.):
    t = read(f'pairs/estimates{tag}.tsv'); t = t[t.subset == subset].set_index(['mouse', 'name'])
    return lambda name, k: tuple(scale*t.loc[(k, name), ['estimate', 'lo', 'hi']].astype(float))


def bars(a, labels, names, pick, colors=None):
    """Two mice side by side for each label."""
    for i, n in enumerate(names):
        for k, (c, m, _) in MICE.items():
            e, lo, hi = pick(n, k); interval(a, i+.13*(2*k-5), e, lo, hi, c, m, True)
    a.set(xticks=range(len(labels)), xticklabels=labels, xlim=(-.55, len(labels)-.45)); a.grid(axis='y', lw=.6, color=GRID)


def figure2(out):
    t = read('pairs/per_pair.tsv'); d = t[t.error.notna()]; p = pair_picker(scale=100)
    f = plt.figure(figsize=(7.2, 7.4))
    title(f, .012, .968, 'a', 'Distance from RNA foci to DNA')
    a = f.add_axes([.085, .70, .365, .235])
    for k, (c, _, name) in MICE.items():
        v = d[d.mouse == k]
        for col, ls, lw in (('error', '-', 1.7), ('reflected', ':', 1.4)):
            x = np.sort(v[col]); a.plot(x, 100*np.arange(1, len(x)+1)/len(x), color=c, lw=lw, ls=ls)
    a.axvline(TOLERANCE, color=SUB, lw=.8, ls='--'); a.text(1.6, 3, '1.5 µm', fontsize=7.2, color=SUB)
    a.set(xlim=(0, 10), ylim=(0, 100), xlabel='Larger of the two distances (µm)', ylabel='Pairs within distance (%)'); a.grid(lw=.6, color=GRID)
    a.legend([*(plt.Line2D([], [], color=c, lw=1.7) for c, _, _ in MICE.values()), plt.Line2D([], [], color=SUB, lw=1.4, ls=':')], [*(m[2] for m in MICE.values()), 'One focus reflected'], loc='lower right')
    title(f, .515, .968, 'b', 'Match falls with distance along the genome')
    b = f.add_axes([.59, .70, .385, .235]); n = ['0-2', '2-5', '5-20', '20-40', '40-80', '>80', 'other']
    bars(b, [*(s.replace('-', '–') for s in n[:-1]), 'Other\nchrom.'], [f'match:{s}' for s in n], p)
    b.axvline(5.5, color=GRID, lw=1); b.set(ylim=(0, 78), ylabel='DNA pairs matching both foci (%)', xlabel='Distance from the gene (Mb)'); legend(b, MICE, loc='upper right')
    title(f, .012, .598, 'c', 'By gene')
    c_ = f.add_axes([.135, .375, .315, .19]); g = d.groupby('gene').match.agg(['size', 'sum']); refl = d.groupby('gene').match_reflected.sum()
    g = g[g['size'] >= 20].sort_values('size', ascending=False); o = d[~d.gene.isin(g.index)]
    rows = [(f'$\\it{{{i}}}$', int(r['sum']), int(r['size']), int(refl[i])) for i, r in g.iterrows()] + [(f'{o.gene.nunique()} others', int(o.match.sum()), len(o), int(o.match_reflected.sum()))]
    for i, (_, s, m, q) in enumerate(rows):
        y = len(rows)-1-i; c_.barh(y+.17, 100*s/m, .32, color=BLUE); c_.barh(y-.17, 100*q/m, .32, color='#c3cbd1'); c_.text(100*s/m+1.5, y+.17, f'{s} of {m}', va='center', fontsize=7.2)
    c_.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows[::-1]], xlim=(0, 100), xlabel='Pairs matching DNA (%)'); c_.tick_params(axis='y', length=0); c_.grid(axis='x', lw=.6, color=GRID)
    c_.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color='#c3cbd1')], ['RNA foci', 'One reflected'], loc='lower right', handlelength=1, bbox_to_anchor=(1.05, .97), ncols=2, columnspacing=1)
    title(f, .515, .598, 'd', 'Separation of the two copies')
    e_ = f.add_axes([.59, .375, .385, .19])
    for k, (c, m, name) in MICE.items():
        v = d[d.mouse == k]; e_.scatter(v.rna_gap, v.dna_gap, s=9, color=c, marker=m, alpha=.55, linewidths=0, label=f'{name}, r = {v.rna_gap.corr(v.dna_gap):.2f}')
    e_.plot([0, 10], [0, 10], color=SUB, lw=.8, ls='--'); e_.set(xlim=(2, 10), ylim=(0, 12.5), yticks=range(0, 11, 2), xlabel='Between RNA foci (µm)', ylabel='Between DNA copies (µm)'); e_.grid(lw=.6, color=GRID); e_.legend(loc='upper left', handletextpad=.1, bbox_to_anchor=(-.02, 1.07), ncols=2, columnspacing=1)
    title(f, .012, .292, 'e', 'Pairs across the range of errors, picked by rank of error')
    w = .232; h = w*7.2/7.4
    for i, q in enumerate((20, 40, 60, 80)):
        e, rna, dna = example('figure 2', f'{q}th percentile'); x = .012+.246*i
        a = cell_axes(f, [x, .022, w, h]); draw_dna(a, e, dna); draw_rna(a, e, rna); draw_foci(a, e)
        f.text(x+w/2, .022+h+.002, f'{q}th percentile, {e.error:.1f} µm', ha='center', fontsize=7.4)
        if not i:
            scale_bar(a)
    save(f, out, 'figure2')


# Figure 3 ------------------------------------------------------------------

def figure3(out):
    p, pct = pair_picker(), pair_picker(scale=100)
    f = plt.figure(figsize=(7.2, 6.1))
    title(f, .012, .962, 'a', 'RNA predicts the axis between homologs')
    a = f.add_axes([.085, .635, .435, .29]); n = ['1-5', '5-20', '20-40', '40-80', '>80', 'other']
    for k, (c, m, _) in MICE.items():
        for q, fill, dx in (('foci', c, 0), ('radial', 'white', 0)):
            v = np.array([p(f'R2, {s}, {q}', k) for s in n]); x = np.arange(6)+.09*(2*k-5) + np.r_[np.zeros(5), .3*(q == 'radial')-.15]
            a.errorbar(x, v[:, 0], yerr=[v[:, 0]-v[:, 1], v[:, 2]-v[:, 0]], color=c, fmt=m, ms=5, mfc=fill, mew=1.1, elinewidth=1.2, capsize=1.8, zorder=4)
            a.plot(x[:5], v[:5, 0], color=c, lw=1, alpha=.5, ls='-' if q == 'foci' else ':')
    a.axhline(0, color=SUB, lw=.8); a.axvline(4.5, color=GRID, lw=1); a.grid(axis='y', lw=.6, color=GRID)
    a.set(xticks=range(6), xticklabels=[*(s.replace('-', '–') for s in n[:-1]), 'Other\nchrom.'], ylim=(-.05, .62), xlabel='Distance from the gene (Mb)', ylabel='Variation explained ($R^2$)')
    a.legend([*(plt.Line2D([], [], color=c, marker=m, ls='none', ms=5) for c, m, _ in MICE.values()), plt.Line2D([], [], color=SUB, marker='o', ls='none', ms=5), plt.Line2D([], [], color=SUB, marker='o', mfc='white', ls='none', ms=5)],
             [*(m[2] for m in MICE.values()), 'Two RNA foci', 'Radial position'], loc='upper right', ncols=2, handletextpad=.2, columnspacing=1)
    title(f, .565, .962, 'b', 'A line from RNA separates the homologs')
    e, rna, dna = example('figure 3', 'median'); w = .345
    b = cell_axes(f, [.60, .535, w, w*7.2/6.1]); far = dna[(abs(dna.mb-e.mb) > 20) & (dna.scored == 1)]; draw_dna(b, e, far, False); draw_foci(b, e); scale_bar(b)
    x = foci(e); u = x[1]-x[0]; v = np.array([-u[1], u[0]])/np.linalg.norm(u); m = x.mean(0)
    b.plot(*np.c_[m-6.3*v, m+6.3*v], color=INK, lw=1.1, ls='--', zorder=5)
    b.text(5.9, -5.7, f'$\\it{{{e.gene}}}$, {100*e.line:.0f}% correct', ha='right', va='bottom', fontsize=7.2)
    title(f, .012, .468, 'c', 'Same homolog or not')
    q = checks(100); other = {'random': 'random direction, same distance from the center', 'dna': 'DNA alone (two-means)'}
    look = lambda n, k: q('dividing line', other[n], k) if n in other else pct(n, k)
    c = f.add_axes([.085, .14, .235, .285]); bars(c, ['Two\nfoci', 'One\nfocus', 'Random\nline', 'Other\nchr.'], ['line', 'one', 'random', 'line_other'], look)
    top = np.mean([look('dna', k)[0] for k in MICE]); c.axhline(top, color=SUB, lw=.8, ls=':'); c.text(3.5, top+.5, 'from DNA itself', ha='right', va='bottom', fontsize=7.2, color=SUB)
    c.axhline(50, color=SUB, lw=.8, ls='--'); c.text(3.5, 50.4, 'chance', ha='right', va='bottom', fontsize=7.2, color=SUB); c.set(ylim=(48, 98), ylabel='Loci paired correctly (%)'); legend(c, MICE, loc='upper right', bbox_to_anchor=(1.06, .86))
    title(f, .348, .468, 'd', 'Distance between homologs')
    d = f.add_axes([.425, .14, .235, .285]); title(f, .69, .468, 'e', 'Close approaches')
    g = f.add_axes([.75, .14, .235, .285])
    for ax, n, pick in ((d, 'gap', p), (g, 'any', pct)):
        bars(ax, ['near', 'far', 'near', 'far'], [f'{n}, near', f'{n}, far', f'{n}_other, near', f'{n}_other, far'], pick); ax.axvline(1.5, color=GRID, lw=1)
        for k, (col, *_) in MICE.items():
            for i, o in ((0, ''), (2, '_other')):
                ax.plot(i+np.arange(2)+.13*(2*k-5), [pick(f'{n}{o}, {s}', k)[0] for s in ('near', 'far')], color=col, lw=1, alpha=.5)
        ax.text(.5, -.13, 'Same\nchromosome', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7.4); ax.text(2.5, -.13, 'Other\nchromosomes', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7.4)
    d.set(ylabel='Mean distance (µm)', ylim=(4, 6.2)); g.set(ylabel='Any of 5 loci within 2 µm (%)', ylim=(0, 36))
    f.text(.705, .012, 'Near, far: separation of the two RNA foci', ha='center', fontsize=7.4, color=SUB)
    save(f, out, 'figure3')


# Figure 4 ------------------------------------------------------------------

def figure4(out):
    t = read('cortex/estimates.tsv'); pick = picker(t[t.subset == 'all'])
    g = lambda name: {k: pick('gain', name, group=k) for k in MICE}
    f = plt.figure(figsize=(7.2, 7.0))
    title(f, .012, .972, 'a', 'RNA maps of three chromosomes in one cell, with measured DNA')
    rna, dna = read('cortex/examples_rna.tsv'), read('cortex/examples_dna.tsv')
    model = Fitted.load(ROOT/'models/cortex/models.json').models['chromosome']
    u = np.linspace(-6, 6, 241); grid = np.stack(np.meshgrid(u, u), -1); d = rna[rna.example == 'median cell']
    for c, chrom in enumerate(sorted(d.chrom.unique())):
        a = f.add_axes([.02+.295*c, .665, .28, .288])
        s, k = d[d.chrom == chrom], dna[(dna.example == 'median cell') & (dna.chrom == chrom)]
        im = a.imshow(evaluate_density(model.components(s, s.rms.iloc[0], k.mb.iloc[0]), grid), extent=(-6, 6, -6, 6), origin='lower', cmap=BLUES, vmin=0, vmax=.045)
        a.scatter(*np.r_[k[['x1', 'y1']].to_numpy(), k[['x2', 'y2']].to_numpy()].T, s=15, marker='+', color=ORANGE, linewidths=1)
        a.set(xlim=(-6, 6), ylim=(-6, 6), xticks=[], yticks=[], aspect='equal'); a.spines[['top', 'right']].set_visible(True)
        a.text(-5.7, 5.6, f'Chromosome {chrom}', fontweight='bold', va='top', fontsize=7.8); a.text(5.7, -5.6, f'{s[s.score > 0].gene.nunique()} genes', ha='right', va='bottom', fontsize=7.4, color=SUB)
        if not c:
            scale_bar(a, -5.6, -5.5)
    b = f.add_axes([.925, .70, .013, .19]); f.colorbar(im, cax=b, ticks=[0, .02, .04], extend='max'); b.set_title('Density\n(µm$^{-2}$)', fontsize=7, pad=8); b.tick_params(labelsize=6.8)
    title(f, .012, .605, 'b', 'Cortex: gain of the chromosome map')
    a = f.add_axes([.20, .365, .30, .205])
    forest(a, [('Average position', g('chromosome - position')), ('Same RNA,\nrotated 180°', g('chromosome - rotated')), ('Maps of other\nchromosomes', g('chromosome - other chromosomes'))], MICE, 'Gain over each reference (nats)')
    a.set_xlim(-.012, .33); legend(a, MICE, loc='upper right', bbox_to_anchor=(1.07, 1.08))
    title(f, .565, .605, 'c', 'More genes, better maps')
    c_ = f.add_axes([.655, .365, .32, .205]); names = ('one gene', 'two genes', 'four genes')
    for k, (c, m, _) in MICE.items():
        v = -np.array([pick('gain', f'regional - {n} kept', group=k) for n in names]); x = np.arange(3)+.07*(2*k-5)
        for i in range(3):
            interval(c_, x[i], v[i, 0], v[i, 2], v[i, 1], c, m, True)
        c_.plot(x, v[:, 0], color=c, lw=1, alpha=.6)
    c_.axhline(0, color=SUB, lw=.8); c_.text(-.36, .001, 'all genes', va='bottom', fontsize=7.2, color=SUB)
    c_.set(xticks=range(3), xticklabels=['1', '2', '4'], xlim=(-.4, 2.45), ylim=(-.062, .009), xlabel='Leading genes kept', ylabel='Change in score (nats)'); c_.grid(axis='y', lw=.6, color=GRID)
    title(f, .012, .283, 'd', 'Cerebellum: replication in data from another laboratory')
    q = {1: read('cerebellum/replicate1.tsv').set_index('name'), 2: read('cerebellum/replicate2.tsv').set_index('name')}
    h = lambda name: {k: tuple(q[k].loc[name, ['estimate', 'lo', 'hi']].astype(float)) for k in q}
    a = f.add_axes([.20, .062, .30, .195])
    forest(a, [('Average position', h('chromosome - position')), ('Same RNA,\nrotated 180°', h('chromosome - rotated')), ('Maps of other\nchromosomes', h('chromosome - other chromosomes'))], REPLICATES, 'Gain over each reference (nats)')
    a.set(xlim=(-.004, .1), ylim=(-.55, 3.15))
    b = f.add_axes([.655, .062, .32, .195]); names = ['chromosome - position', 'chromosome - rotated', 'chromosome - other chromosomes']
    for i, n in enumerate(names):
        b.plot(i+np.linspace(-.2, .2, 4), [float(x) for x in q[2].by_field[n].split()], 'o', color=GREEN, ms=5.2, mec='white', mew=.5); b.plot([i-.3, i+.3], [q[2].estimate[n]]*2, color=INK, lw=1)
    b.set(xticks=range(3), xticklabels=['Average\nposition', 'Rotated\nRNA', 'Other\nchromosomes'], ylim=(0, .1), xlim=(-.5, 2.5), ylabel='Gain in each field (nats)'); b.grid(axis='y', lw=.6, color=GRID)
    f.text(.655, .264, 'Replicate 2, four imaging fields', fontsize=7.6)
    k = [plt.Line2D([], [], color=c, marker=m, ls='none', ms=5.2, mec='white') for c, m, _ in REPLICATES.values()]
    a.legend(k, ['Replicate 1', 'Replicate 2'], loc='upper right', bbox_to_anchor=(1.06, 1.08), handletextpad=.1, fontsize=7, ncols=2, columnspacing=.8)
    save(f, out, 'figure4')


# Figure 5 ------------------------------------------------------------------

def figure5(out):
    t = read('colocalization/shares.tsv'); t = t[(t.direction != 'first') & ((t.genes == 'all') | (t.tool == 'InSTAnT'))]
    f = plt.figure(figsize=(7.2, 5.0))
    rows = [('SCRIN, all significant', 'SCRIN', 'default', 'all'), ('SCRIN, top 500 by significance', 'SCRIN', 'default', '500'),
            ('SCRIN, top 500 by enrichment', 'SCRIN', 'enrichment', '500'), ('InSTAnT, top 500 by significance', 'InSTAnT', 'default', '500')]
    title(f, .012, .96, 'a', 'Pairs from one chromosome among colocalized pairs')
    for j, (s, name) in enumerate(SECTIONS.items()):
        a = f.add_axes([.275+.365*j, .545, .335, .335])
        for i, (_, tool, order, top) in enumerate(rows):
            r = t[(t.section == s) & (t.tool == tool) & (t.order == order) & (t.top.astype(str) == top)].iloc[0]
            for k, (v, base, c) in enumerate(((r.same, r.tested, BLUE), (r.far_same, r.far_tested, '#9cc3ee'))):
                y = 3-i+.19*(1-2*k); a.barh(y, 100*v, .34, color=c); a.text(100*v+1.5, y, f'{100*v:.0f}', va='center', fontsize=7.2)
                a.plot([100*base]*2, [y-.19, y+.19], color=ORANGE, lw=1.6)
        a.set(xlim=(0, 108), ylim=(-.5, 3.5), yticks=range(4), yticklabels=[r[0] for r in rows[::-1]] if not j else [], xlabel='Pairs from one chromosome (%)', xticks=[0, 25, 50, 75, 100]); a.tick_params(axis='y', length=0)
        a.set_title(name, fontsize=8, loc='left', pad=4); a.grid(axis='x', lw=.6, color=GRID)
        if j:
            a.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color='#9cc3ee'), plt.Line2D([], [], color=ORANGE, lw=1.6)], ['All pairs', 'Pairs ≤5 Mb apart removed', 'All tested pairs'], loc='lower right', bbox_to_anchor=(1.02, 1.07), handlelength=1, ncols=3, columnspacing=1, fontsize=7)
    title(f, .012, .425, 'b', 'Chance of being called colocalized, by distance along the chromosome')
    t = read('colocalization/by_distance.tsv'); b = f.add_axes([.275, .115, .70, .265]); n = [k for k in t.distance.unique() if k != 'different chromosomes']
    for (s, name), c, m in zip(SECTIONS.items(), (VIOLET, GREEN), 'so'):
        d = t[t.section == s].set_index('distance').fold[n]
        b.plot(range(len(n)), d, color=c, marker=m, ms=5.5, lw=1.5, mec='white', mew=.5, label=name)
        for i, v in enumerate(d):
            b.annotate(f'{v:.0f}×' if v >= 10 else f'{v:.1f}×', (i, v), (0, 5 if s == 'GSM9730462' else -11), textcoords='offset points', ha='center', fontsize=7.2)
    b.axhline(1, color=SUB, lw=.8, ls='--'); b.text(-.35, 1.06, 'pairs on different chromosomes', fontsize=7.2, color=SUB, va='bottom')
    b.set(yscale='log', ylim=(.75, 220), xlim=(-.4, 4.4), xticks=range(len(n)), xticklabels=[k.replace('-', '–') for k in n], yticks=[1, 10, 100], yticklabels=['1×', '10×', '100×'], xlabel='Distance between the two genes (Mb)', ylabel='Relative chance\nof being called'); b.minorticks_off(); b.grid(axis='y', lw=.6, color=GRID); b.legend(loc='upper right')
    save(f, out, 'figure5')


SECTIONS = {'GSM9730462': 'Section 1', 'GSM9939628': 'Section 2'}


# Supplementary figures -----------------------------------------------------

VIEWS = (('', 'All detections'), ('_remove', 'Repeats removed'), ('_strict', 'Repeats removed, strict'))


def figureS1(out):
    """Pairs after repeats are removed, and without the most frequent gene."""
    f = plt.figure(figsize=(7.2, 6.4))
    panels = [('Pairs matching DNA (%)', ('match', 'match_reflected'), 100, ('RNA foci', 'One reflected'), (0, 92)), ('Axis, $R^2$ at 5–20 Mb', ('R2, 5-20, foci', 'R2, 5-20, radial'), 1, ('Two foci', 'Radial position'), (-.14, .58)),
              ('Loci paired correctly (%)', ('line', 'one'), 100, ('Two foci', 'One focus'), (55, 94)), ('Any of five loci within 2 µm (%)', ('any, near', 'any, far'), 100, ('Foci near', 'Foci far'), (0, 112))]
    for i, (label, names, scale, words, lim) in enumerate(panels):
        x, y = .095+.49*(i % 2), .585-.485*(i//2)
        title(f, x-.083, y+.365, 'abcd'[i], label); a = f.add_axes([x, y, .385, .30])
        for j, subset in enumerate(('all', 'without Grm8')):
            for v, (tag, _) in enumerate(VIEWS):
                p = pair_picker(tag, subset, scale)
                for k, (c, m, _) in MICE.items():
                    for n, fill in zip(names, (c, 'white')):
                        e, lo, hi = p(n, k); z = 3.6*j+v+.15*(2*k-5)
                        a.errorbar(z, e, yerr=[[e-lo], [hi-e]], color=c, fmt=m, ms=4.8, mfc=fill, mew=1.1, elinewidth=1.1, capsize=1.6)
            a.text(3.6*j+1, 1.012, ('All genes', 'Without $\\it{Grm8}$')[j], transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=7.6)
        a.axvline(2.8, color=GRID, lw=1); a.grid(axis='y', lw=.6, color=GRID)
        if lim[0] < 0:
            a.axhline(0, color=SUB, lw=.8)
        a.set(xticks=[0, 1, 2, 3.6, 4.6, 5.6], xticklabels=['All', 'Removed', 'Strict']*2, ylim=lim, xlabel='Repeated detections')
        a.legend([*(plt.Line2D([], [], color=c, marker=m, ls='none', ms=4.8) for c, m, _ in MICE.values()), plt.Line2D([], [], color=SUB, marker='o', ls='none', ms=4.8), plt.Line2D([], [], color=SUB, marker='o', mfc='white', ls='none', ms=4.8)],
                 [*(m[2] for m in MICE.values()), *words], ncols=2, loc='upper right' if i != 1 else 'upper right', handletextpad=.1, columnspacing=.8, fontsize=6.8)
    save(f, out, 'figureS1')


def figureS2(out):
    """Distribution of the gains of maps, and the gains after repeats are removed."""
    t = read('cortex/estimates.tsv'); pick = picker(t[t.subset == 'all'])
    f = plt.figure(figsize=(7.2, 2.9))
    title(f, .012, .915, 'a', 'Gain over average position, map by map')
    h = read('cortex/histogram.tsv'); b = f.add_axes([.07, .17, .37, .66])
    for k, (c, _, name) in MICE.items():
        d = h[(h.mouse == k) & (h.comparison == 'chromosome - position')]; inner = np.isfinite(d.low) & np.isfinite(d.high)
        b.stairs(100*d.maps[inner]/d.maps.sum(), np.r_[d.low[inner], d.high[inner].iloc[-1]], color=c, lw=1.5)
        up = t[(t.subset == 'all') & (t.name == 'chromosome - position') & (t.mouse == k)].positive.iloc[0]
        b.text(.57, .95-.22*(k-2), f'{name}\n{100*up:.0f}% of maps above 0', transform=b.transAxes, va='top', fontsize=7.4)
        b.plot([.54], [.91-.22*(k-2)], color=c, marker='s', ms=5, transform=b.transAxes)
    b.axvline(0, color=SUB, lw=.8); b.set(xlabel='Gain in one map (nats per DNA position)', ylabel='Maps (%)', xlim=(-1.5, 2), ylim=(0, None)); b.grid(axis='y', lw=.6, color=GRID)
    title(f, .475, .915, 'b', 'Gains after removing repeated detections')
    r = read('cortex/estimates_remove.tsv'); pr = picker(r[r.subset == 'all']); d_ = f.add_axes([.68, .17, .30, .66])
    names = [('Over average position', 'chromosome - position'), ('Over other chromosomes', 'chromosome - other chromosomes'), ('Over best gene', 'regional - best gene')]
    for i, (_, n) in enumerate(names):
        for j, k in enumerate(MICE):
            for v, pk in enumerate((pick, pr)):
                e, lo, hi = pk('gain', n, group=k); y = 2-i+.27-.18*(2*j+v)
                d_.errorbar(e, y, xerr=[[e-lo], [hi-e]], color=MICE[k][0], fmt=MICE[k][1], ms=5, mfc='white' if v else MICE[k][0], mew=1.1, elinewidth=1.2, capsize=1.8, zorder=4)
    d_.set(yticks=range(3), yticklabels=[n[0] for n in names[::-1]], ylim=(-.6, 2.5), xlim=(-.01, .24), xlabel='Gain (nats per DNA position)'); d_.tick_params(axis='y', length=0)
    d_.spines['left'].set_visible(False); d_.axvline(0, color=SUB, lw=.8); d_.grid(axis='x', lw=.6, color=GRID)
    d_.legend([plt.Line2D([], [], color=SUB, marker='o', ls='none', ms=5), plt.Line2D([], [], color=SUB, marker='o', ls='none', ms=5, mfc='white')], ['All detections', 'Repeats removed'], loc='lower right', bbox_to_anchor=(1.03, -.02), handletextpad=.2)
    save(f, out, 'figureS2')


# Supplementary Figure 3 ------------------------------------------------------------------

def figureS3(out):
    t = read('cortex/estimates.tsv'); t = t[t.subset == 'all']; pick, pct = picker(t), picker(t, 100)
    f = plt.figure(figsize=(7.2, 5.3))
    title(f, .012, .955, 'a', 'Adding genomic position barely helps')
    a = f.add_axes([.235, .65, .245, .26])
    g = lambda name: {k: pick('gain', name, group=k) for k in MICE}
    forest(a, [('RNA over\naverage position', g('chromosome - position')), ('Pooling over\nbest gene', g('regional - best gene')),
               ('Regional over\nchromosome map', g('regional - chromosome'))], MICE, 'Gain (nats per DNA position)')
    a.set_xlim(-.008, .15); legend(a, MICE, loc='lower right', bbox_to_anchor=(1.05, .02))
    title(f, .535, .955, 'b', 'Most of the gain occurs near panel genes')
    b = f.add_axes([.61, .65, .365, .26]); bands = ['1-2', '2-5', '5-10', '10-20', '>20']
    for k, (c, m, _) in MICE.items():
        for i, n in enumerate(bands):
            v = [1000*x for x in pick('gain by distance to gene', n, group=k)]; interval(b, i+.08*(2*k-5), v[0], v[1], v[2], c, m, True)
    b.axhline(0, color=SUB, lw=.8); b.grid(axis='y', lw=.6, color=GRID)
    b.set(xticks=range(5), xticklabels=[s.replace('-', '–') for s in bands], xlabel='Distance from locus to nearest panel gene (Mb)', ylabel='Regional gain\n(10$^{-3}$ nats)')
    title(f, .012, .515, 'c', 'Average position orders two loci better than RNA does')
    bands = ['2-5', '5-10', '10-20', '20-40', '40-80', '>80']
    series = {'RNA map': ('regional', BLUE, 'o'), 'Average position': ('position', ORANGE, 'D'), 'Both': ('combined_regional', GREEN, 's')}
    for j, k in enumerate(MICE):
        x = f.add_axes([.075+.465*j, .12, .435, .335])
        for s, (key, c, m) in series.items():
            v = np.array([pct('order accuracy', f'{key}, {n} Mb', group=k) for n in bands])
            x.plot(v[:, 0], color=c, lw=1.6, marker=m, ms=5, mec='white', mew=.5, label=s); x.fill_between(range(6), v[:, 1], v[:, 2], color=c, alpha=.18, lw=0)
        x.axhline(50, color=SUB, lw=.8, ls='--'); x.text(5.15, 50.15, 'chance', ha='right', va='bottom', fontsize=7.2, color=SUB)
        x.set(xticks=range(6), xticklabels=[s.replace('-', '–') for s in bands], yticks=[50, 55, 60, 65], ylim=(49, 68), xlabel='Separation of the two loci (Mb)'); x.grid(axis='y', lw=.6, color=GRID)
        x.set_title(MICE[k][2], fontsize=8, loc='right', pad=3)
        if not j:
            x.set_ylabel('Correct order (%)'); x.legend(loc='upper left')
        else:
            x.set_yticklabels([])
    save(f, out, 'figureS3')


def figureS4(out):
    """Controls of the pairs, and where the maps work."""
    q, pct, t = checks(), checks(100), read('checks/estimates.tsv')
    f = plt.figure(figsize=(7.2, 7.9))

    def points_(a, check, names, labels, pick=pct, ls='-', fill=True, width=.16):
        for k, (c, m, _) in MICE.items():
            v = np.array([pick(check, n, k) for n in names]); x = np.arange(len(names))+width*(k-2.5)
            a.errorbar(x, v[:, 0], yerr=[v[:, 0]-v[:, 1], v[:, 2]-v[:, 0]], color=c, fmt=m, ms=4.8, mfc=c if fill else 'white', mew=1 if not fill else .5, mec=c if not fill else 'white', elinewidth=1.2, capsize=1.8, zorder=4)
        a.set(xticks=range(len(names)), xticklabels=labels); a.grid(axis='y', lw=.6, color=GRID)

    title(f, .012, .972, 'a', 'Controls for the match at the gene')
    a = f.add_axes([.075, .745, .375, .195])
    points_(a, 'match at the gene', ['RNA foci', 'one focus reflected, still >2.5 um apart', 'both foci rotated together, mean of 23 angles', 'foci of another cell, same gene and section'], ['RNA\nfoci', 'One\nreflected', 'Both\nrotated', 'Another\ncell'])
    a.set(ylim=(0, 80), ylabel='Pairs matching DNA (%)'); legend(a, MICE, loc='upper right')
    title(f, .505, .972, 'b', 'Match by rank of the RNA score')
    b = f.add_axes([.575, .745, .40, .195]); n = ['0-0.03%', '0.03-0.1%', '0.1-0.3%', '0.3-1%', '1-3%', '3-10%', '10-30%', '30-100%']
    w = ['<.03', '.03–.1', '.1–.3', '.3–1', '1–3', '3–10', '10–30', '>30']
    points_(b, 'match by rank', n, w); points_(b, 'match by rank, reflected', n, w, fill=False)
    b.axvline(1.5, color=SUB, lw=.8, ls='--'); b.text(1.6, 88, 'cutoff', fontsize=7.2, color=SUB, va='top'); b.set(ylim=(0, 90), xlabel='Rank among eligible combinations (%)', ylabel='Pairs matching DNA (%)'); b.tick_params(axis='x', labelsize=6.6)
    b.legend([plt.Line2D([], [], color=SUB, marker='o', ls='none', ms=5), plt.Line2D([], [], color=SUB, marker='o', mfc='white', ls='none', ms=5)], ['RNA foci', 'One reflected'], loc='upper right', handletextpad=.2)
    title(f, .012, .645, 'c', 'Cells selected by $\\it{Grm8}$')
    c = f.add_axes([.075, .425, .375, .18]); n = ['0-1', '1-2', '2-3', '3-4', '4-5', '5-6', '6-8', '8-20']
    points_(c, 'selected by DNA separation, Grm8', n, [k.replace('-', '–') for k in n[:-1]]+['>8']); c.set(ylim=(0, 17), xlabel='Distance between the DNA copies (µm)', ylabel='Cells selected (%)')
    title(f, .505, .645, 'd', 'Map gain by strongest RNA score')
    d = f.add_axes([.575, .425, .40, .18]); o = t[(t.check == 'maps by score_bin')].name.unique(); o = sorted(o, key=lambda s: float(s[1:].split(',')[0]))
    share = [s.split('(')[-1].split('%')[0] for s in o]; lab = ['<.02', '.02–.05', '.05–.1', '.1–.15', '.15–.3', '>.3']
    points_(d, 'maps by score_bin', o, [f'{x}\n{s}%' for x, s in zip(lab, share)], pick=q); d.axhline(0, color=SUB, lw=.8)
    d.set(xlabel='Strongest score, and share of maps with DNA', ylabel='Gain over average\nposition (nats)')
    title(f, .012, .325, 'e', 'Map gain by chromosome')
    e = f.add_axes([.075, .06, .56, .225]); g = read('checks/by_chromosome.tsv')
    for k, (col, m, _) in MICE.items():
        v = g[g.mouse == k].sort_values('chrom')
        for key, fill, dx in (('position', col, 0), ('other', 'white', 0)):
            e.errorbar(v.chrom+.15*(2*k-5), v[key], yerr=[v[key]-v[key+'_lo'], v[key+'_hi']-v[key]], color=col, fmt=m, ms=4.2, mfc=fill, mew=1, elinewidth=1, zorder=4)
    e.axhline(0, color=SUB, lw=.8); e.grid(axis='y', lw=.6, color=GRID); e.set(xticks=range(1, 20), xlim=(.3, 19.7), ylim=(-.11, .46), xlabel='Chromosome', ylabel='Gain (nats)')
    e.legend([plt.Line2D([], [], color=SUB, marker='o', ls='none', ms=5), plt.Line2D([], [], color=SUB, marker='o', mfc='white', ls='none', ms=5)], ['Over average position', 'Over maps of other chromosomes'], loc='upper right', ncols=2, handletextpad=.2)
    title(f, .675, .325, 'f', 'Calibration')
    h = f.add_axes([.745, .06, .23, .225]); r = read('checks/reliability.tsv')
    for k, (col, m, name) in MICE.items():
        v = r[r.mouse == k]; h.plot(100*v.predicted, 100*v.observed, color=col, marker=m, ms=4.5, lw=1, mec='white', mew=.5, label=name)
    h.plot([5, 32], [5, 32], color=SUB, lw=.8, ls='--'); h.set(xlim=(5, 31), ylim=(5, 31), xlabel='Predicted (%)', ylabel='Observed (%)'); h.grid(lw=.6, color=GRID)
    save(f, out, 'figureS4')


def draw_all(out):
    for draw in (figure1, figure2, figure3, figure4, figure5, figureS1, figureS2, figureS3, figureS4):
        draw(out)
