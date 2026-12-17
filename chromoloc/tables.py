"""LaTeX tables of the supplement, from the files in results/ and models/."""
import json
from pathlib import Path

from .density import DECAY, WIDTH
from .figures import ROOT, checks, pair_picker, picker, read

MICE = (2, 3)


def table(columns, rows, spec=None):
    out = [r'\begin{tabular}{@{}' + (spec or 'l' + 'r'*(len(columns)-1)) + '@{}}', r'\toprule', ' & '.join(columns) + r' \\', r'\midrule']
    out += [r'\addlinespace' if r is None else ' & '.join(map(str, r)) + r' \\' for r in rows]
    return '\n'.join(out + [r'\bottomrule', r'\end{tabular}', ''])


def number(v, digits):
    return f'{v:.{digits}f}'.replace('-', r'$-$')


def span(v, digits):
    return f'{number(v[0], digits)} ({number(v[1], digits)}, {number(v[2], digits)})'


def coverage():
    t = read('cortex/counts.tsv')
    names = dict(mouse='Mouse', centers='Cell centers', assigned_rna='Assigned RNA detections', maxima='RNA maxima',
                 cells_with_maps='Cells with a map', eligible_maps='Maps', mean_genes='Genes per map', maps_five_genes='Maps with five or more genes',
                 maps_in_dna_cells='Maps in cells with DNA', measured_maps='Measured maps', measured_cells='Cells with measured maps', measured_loci='Measured loci')
    return table(['Section', *map(str, t.section)],
                 [[n, *(f'{v:.2f}' if k == 'mean_genes' else f'{int(v):,}' for v in t[k])] for k, n in names.items()])


def weights():
    d = json.loads((ROOT/'models/cortex/models.json').read_text())['models']
    rows = []
    for h in range(7):
        rows.append([r'Chromosome-wide' if h < 4 else 'Local', f'{WIDTH[h]:.2f}', r'$\infty$' if h < 4 else f'{1/DECAY[h]:.0f}',
                     *(f'{v:.4f}' if v else '0' for m in ('regional', 'chromosome') for v in d[m]['weights'][h])])
    head = r'& & & \multicolumn{3}{c}{Regional map} & \multicolumn{3}{c}{Chromosome map}\\ \cmidrule(lr){4-6}\cmidrule(l){7-9} Term'
    return table([head, r'Width (\textmu m)', 'Range (Mb)', *[rf'$\beta_{{h{i}}}$' for i in (0, 1, 2)]*2], rows)


def gains():
    t = read('cortex/estimates.tsv'); p = picker(t[t.subset == 'all'])
    names = [('Chromosome map over average position', 'chromosome - position'), ('Chromosome map over cell center', 'chromosome - center'),
             ('Chromosome map over rotated RNA', 'chromosome - rotated'), ('Chromosome map over other chromosomes', 'chromosome - other chromosomes'), None,
             ('Regional map over average position', 'regional - position'), ('Regional map over chromosome map', 'regional - chromosome'),
             ('Regional map over best gene', 'regional - best gene'), ('Regional map over best maximum', 'regional - best maximum'),
             ('Regional map over fit without scores', 'regional - unscored'), None,
             ('All genes over leading gene', 'regional - one gene kept'), ('All genes over two leading genes', 'regional - two genes kept'),
             ('All genes over four leading genes', 'regional - four genes kept'), None,
             ('Average position over cell center', 'position - center'), ('Combined over average position', 'combined - position'),
             ('Combined over regional map', 'combined - regional'), ('Combined, regional over chromosome-wide', 'combined - combined chromosome')]
    return table(['Comparison', 'Mouse 2', 'Mouse 3'], [n and [n[0], *(span(p('gain', n[1], group=k), 4) for k in MICE)] for n in names])


def accuracy():
    t = read('cortex/estimates.tsv'); p = picker(t[t.subset == 'all'], 100)
    q = picker(t[t.subset == 'top score at least 0.15'], 100)
    rows = []
    for n, k in [('Regional map', 'regional'), ('Regional map, RNA rotated', 'rotated'), ('Best gene', 'best_gene'), ('Average position', 'position'), ('Combined, chromosome-wide RNA', 'combined_chromosome'), ('Combined, regional RNA', 'combined_regional')]:
        rows.append([n, *(span(p('order accuracy', f'{k}, 20-80 Mb', group=m), 1) for m in MICE)])
    for n, k in [('Regional map', 'regional'), ('Average position', 'position'), ('Combined, regional RNA', 'combined_regional')]:
        rows.append([n + r', both loci $>$5 Mb from genes', *(span(p('order accuracy', f'{k}, 20-80, >5 from genes Mb', group=m), 1) for m in MICE)])
    rows.append(None)
    for label, pick in (('all maps', p), ('top score at least 0.15', q)):
        for n, k in (('Predicted', 'predicted'), ('Observed', 'observed'), ('Predicted minus observed', 'predicted - observed')):
            rows.append([f'{n}, {label}', *(span(pick('disk', k, group=m), 1) for m in MICE)])
    return table(['', 'Mouse 2 (\\%)', 'Mouse 3 (\\%)'], rows)


def distance():
    import pandas as pd
    t = read('cortex/estimates.tsv'); p = picker(t[t.subset == 'all'], 1000)
    m = read('cortex/loci_by_distance.tsv').set_index(['mouse', 'distance']).share
    rows = [[b.replace('-', '--').replace('>', '$>$'), *(v for k in MICE for v in (f'{100*m[k, b]:.1f}', span(p('gain by distance to gene', b, group=k), 2)))] for b in ('1-2', '2-5', '5-10', '10-20', '>20')]
    return table(['Distance (Mb)', r'Mouse 2, loci (\%)', 'Gain', r'Mouse 3, loci (\%)', 'Gain'], rows)


def robustness():
    main = read('cortex/estimates.tsv'); sec = read('cortex/sections.tsv')
    views = [('All detections', main[main.subset == 'all']), ('Repeats removed', None), ('Repeats removed, strict', None), ('Any two spots', main[main.subset == 'ignoring trace labels']), (r'Without \gene{Grm8}', main[main.subset == 'without Grm8'])]
    for i, f in ((1, 'remove'), (2, 'strict')):
        e = read(f'cortex/estimates_{f}.tsv'); views[i] = (views[i][0], e[e.subset == 'all'])
    names = ['chromosome - position', 'chromosome - other chromosomes', 'regional - best gene', 'regional - chromosome']
    rows = []
    for k in MICE:
        for label, t in views:
            p = picker(t); rows.append([f'Mouse {k}', label, *(number(p('gain', n, group=k)[0], 4) for n in names), number(100*p('order accuracy', 'regional, 20-80 Mb', group=k)[0], 1)])
        rows.append(None)
    for s in ('2, section 1', '3, section 2', '3, section 3'):
        p = picker(sec); rows.append(['Mouse ' + s.split(',')[0], 'Section ' + s[-1] + ' alone', *(number(p('gain', n, group=s)[0], 4) for n in names), number(100*p('order accuracy', 'regional, 20-80 Mb', group=s)[0], 1)])
    h = read('cortex/mouse1_held_out.tsv'); p = picker(h)
    rows += [None, ['Mouse 1', 'Held-out fields', *(number(p('gain', n, group=1)[0], 4) for n in names), number(100*p('order accuracy', 'regional, 20-80 Mb', group=1)[0], 1)]]
    return table(['', 'View', r'\shortstack[r]{Over average\\position}', r'\shortstack[r]{Over other\\chromosomes}', r'\shortstack[r]{Over best\\gene}', r'\shortstack[r]{Regional over\\chromosome}', r'\shortstack[r]{Order\\(\%)}'], rows, 'llrrrrr')


def cerebellum():
    a, b = (read(f'cerebellum/replicate{i}.tsv').set_index('name') for i in (1, 2))
    names = [('RNA over average position', 'chromosome - position'), ('RNA over rotated RNA', 'chromosome - rotated'), ('Own over other chromosomes', 'chromosome - other chromosomes'),
             ('Pooling over best gene', 'regional - best gene'), ('Regional over chromosome map', 'regional - chromosome'), ('Average position over center', 'position - center'), None,
             (r'RNA, correct order (\%)', 'order accuracy, RNA'), (r'Average position, correct order (\%)', 'order accuracy, position'), ('Difference (points)', 'order difference')]
    rows = []
    for n in names:
        if n is None:
            rows.append(None); continue
        s, d = (100, 1) if 'order' in n[1] else (1, 4)
        rows.append([n[0], *(span([s*x.loc[n[1], k] for k in ('estimate', 'lo', 'hi')], d) for x in (a, b)),
                     f"({number(s*b.field_lo[n[1]], d)}, {number(s*b.field_hi[n[1]], d)})"])
    return table(['', 'Replicate 1', 'Replicate 2', 'Replicate 2, fields'], rows)


def colocalization():
    t = read('colocalization/shares.tsv'); t = t[t.direction != 'first']; rows = []
    for s, d in t.groupby('section', sort=False):
        for r in d.itertuples():
            own = r.tool == 'SCRIN' and r.genes != 'all'
            if r.top == 'all' and r.order == 'enrichment' or own and (str(r.top) == '100' or r.order == 'enrichment'):
                continue
            name = f'Top {r.top}' if r.top != 'all' else f'All significant ({r.pairs:,})'
            mark = r'$^\dagger$' if r.order == 'default' and str(r.top) == '500' and not own else ''
            rows.append([s, r.tool + (', InSTAnT genes' if own else ''), f'{name}{"" if r.top == "all" else ", by " + ("enrichment" if r.order == "enrichment" else "significance")}{mark}',
                         *(f'{100*v:.1f}' for v in (r.same, r.tested, r.far_same, r.far_tested)), f'{r.far_ratio:.1f}', f'{r.far_p:.3f}'])
        rows.append(None)
    head = r'& & & \multicolumn{2}{c}{All distances} & \multicolumn{4}{c}{Without pairs $\leq$5\Mb{} apart}\\ \cmidrule(lr){4-5}\cmidrule(l){6-9} Section'
    return table([head, 'Tool', 'Pairs', 'Ranked', 'Tested', 'Ranked', 'Tested', 'Ratio', '$P$'], rows[:-1], 'lllrrrrrr')


def additional():
    pick = checks(); rows = []
    plan = [('match at the gene', 100, 1, [('RNA foci', 'Match, RNA foci (\\%)'), ('both foci rotated together, mean of 23 angles', 'Match, both foci rotated (\\%)'), ('foci of another cell, same gene and section', 'Match, foci of another cell (\\%)')]),
            ('repeats', 100, 1, [('remove, draw 0: original pairs, match', 'Match, original pairs, repeats removed (\\%)'), ('strict, draw 0: original pairs, match', 'Match, original pairs, strict (\\%)')]),
            ('dividing line', 100, 1, [('RNA foci', 'Dividing line, RNA foci (\\%)'), ('random direction, same distance from the center', 'Random direction (\\%)'), ('shape of other RNA', 'Long axis of other RNA (\\%)'), ('DNA alone (two-means)', 'Two clusters of DNA (\\%)'), ('RNA foci, same chromosome - other chromosomes', 'RNA foci, own minus other chromosomes (points)')]),
            ('orientation, matched targets', 1, 3, [('same chromosome', 'Axis beyond 20\\Mb, same chromosome ($R^2$)'), ('one other chromosome', 'One other chromosome, equal numbers of loci ($R^2$)')]),
            ('distance between homologs, near - far, adjusted', 1, 2, [('same chromosome', 'Homolog distance, near minus far, adjusted (\\textmu m)')]),
            ('maps', 1, 3, [('gain over average position', 'Map gain, all measured maps'), ('cells without a selected pair: over average position', 'Cells without a selected pair'), ('cells without a selected pair: over other chromosomes', 'Same cells, over other chromosomes'), ('over average position shaped by other RNA', 'Over average position shaped by other RNA'), ('chromosome map over best gene', 'Over best gene'), ('gain reweighted to all generated maps', 'Reweighted to all maps')]),
            ('maps by cls', 1, 3, None)]
    words = dict(Gluta='Glutamatergic neurons', GABA='GABAergic neurons', Oligo='Oligodendrocyte lineage', Astro='Astrocytes', Endo='Endothelial cells', Micro='Microglia', Peri='Pericytes', SMC='Smooth muscle cells')
    t = read('checks/estimates.tsv')
    for check, scale, digits, names in plan:
        if names is None:
            found = t[t.check == check].name.unique()
            names = [(n, w) for k, w in words.items() for n in found if n.startswith(k + ' ')]
        rows += [[w, *(span([scale*v for v in pick(check, n, m)], digits) for m in MICE)] for n, w in names] + [None]
    return table(['', 'Mouse 2', 'Mouse 3'], rows[:-1])


def pairs():
    t = read('pairs/counts.tsv')
    d = read('pairs/per_pair.tsv'); d = d.assign(dna=d.line_loci.notna())
    n = {s: v for s, v in d.groupby('section')}
    rows = [['Mouse', *t.mouse], ['Cell--gene combinations with two or more foci', *(f'{v:,}' for v in t.eligible)], ['Pairs kept (top 0.1\\%)', *(f'{v:,}' for v in t.pairs)],
            ['Cells with a pair', *(f'{v:,}' for v in t.cells)], [r'Pairs of \gene{Grm8}', '--', *(str((n[s].gene == 'Grm8').sum()) for s in (1, 2, 3))],
            ['Pairs with DNA at the gene', '--', *(str(n[s].error.notna().sum()) for s in (1, 2, 3))], ['Both foci within 1.5\\um', '--', *(str(int(n[s].match.sum())) for s in (1, 2, 3))],
            [r'Pairs with DNA beyond 20\Mb', '--', *(str(n[s].dna.sum()) for s in (1, 2, 3))]]
    return table(['Section', *map(str, t.section)], rows)


def pair_results():
    rows = []
    names = [('Both foci match DNA at the gene (\\%)', 'match', 100, 1), ('One focus reflected (\\%)', 'match_reflected', 100, 1), None,
             (r'Axis at 5--20\Mb, two foci ($R^2$)', 'R2, 5-20, foci', 1, 3), ('Radial position ($R^2$)', 'R2, 5-20, radial', 1, 3), ('Difference', 'R2, 5-20, foci - radial', 1, 3), None,
             ('Dividing line, correct (\\%)', 'line', 100, 1), ('One focus, correct (\\%)', 'one', 100, 1), ('Difference (points)', 'line - one', 100, 1), None,
             ('Homolog distance, near pairs (\\textmu m)', 'gap, near', 1, 2), ('Homolog distance, far pairs (\\textmu m)', 'gap, far', 1, 2),
             ('Any of five loci close, near pairs (\\%)', 'any, near', 100, 1), ('Any of five loci close, far pairs (\\%)', 'any, far', 100, 1), ('Near minus far (points)', 'any, near - far', 100, 1),
             ('Near minus far, own minus other chromosomes (points)', 'any, near - far, over other', 100, 1)]
    picks = [pair_picker('', s) for s in ('all', 'without Grm8')]
    for n in names:
        rows.append(n and [n[0], *(span([n[2]*v for v in p(n[1], k)], n[3]) for p in picks for k in MICE)])
    head = r'& \multicolumn{2}{c}{All genes} & \multicolumn{2}{c}{Without \gene{Grm8}}\\ \cmidrule(lr){2-3}\cmidrule(l){4-5} '
    return table([head, 'Mouse 2', 'Mouse 3', 'Mouse 2', 'Mouse 3'], rows)


def pair_repeats():
    rows = []
    names = [('Match at the gene (\\%)', 'match', 100, 1), ('Reflected (\\%)', 'match_reflected', 100, 1), ('Axis, foci over radial ($R^2$)', 'R2, 5-20, foci - radial', 1, 3),
             ('Line over one focus (points)', 'line - one', 100, 1), ('Close, near minus far (points)', 'any, near - far', 100, 1)]
    for label, s in (('All genes', 'all'), (r'Without \gene{Grm8}', 'without Grm8')):
        for k in MICE:
            for n in names:
                rows.append([label, k, n[0], *(span([n[2]*v for v in pair_picker(tag, s)(n[1], k)], n[3]) for tag in ('', '_remove', '_strict'))])
            rows.append(None)
    return table(['Genes', 'Mouse', '', 'All detections', 'Repeats removed', 'Strict'], rows[:-1], 'lllrrr')


def write_all(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for f in (pairs, pair_results, pair_repeats, coverage, weights, gains, accuracy, distance, robustness, cerebellum, colocalization, additional):
        (out/f'{f.__name__}.tex').write_text(f())
