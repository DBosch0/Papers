"""Turn the Monte Carlo logs of Paper III into LaTeX table rows (paper3_data/*.tex).

  results/rem_minmax_g0.1.log           -> paper3_data/rem_minmax_table.tex   (tab:code)
  results/rem_coupled_g0.1_b0.5.log     -> paper3_data/rem_coupled_table.tex  (tab:coupled)
  results/rem_lifted_a2.log             -> paper3_data/rem_lifted_table.tex   (tab:lifted)

and the same Monte Carlo rows as whitespace-separated columns for the pgfplots figure fig:mc:

  results/rem_minmax_g0.1.log           -> paper3_data/rem_minmax_fig.dat
  results/rem_coupled_g0.1_b0.5.log     -> paper3_data/rem_coupled_fig.dat

Run from code/:  python rem_table.py
"""
import os

pm = lambda s: '$' + s.replace('±', r'\pm') + '$'


def convert(log, out, label, row):
    if not os.path.exists(log):
        print(f"skipping {log} (missing)")
        return
    rows = [row(line.split()) for line in open(log) if line.strip() and not line.startswith('#')]
    with open(out, 'w') as f:
        f.write(f"% Rows of {label}, copied from {log[3:]} by code/rem_table.py. Do not edit by hand.\n")
        f.write('\n'.join(rows) + '\n')
    print(open(out).read())


def row_code(c):
    p, n, M, v1, ch, v0, v00, gap = c
    return f"{p} & {n} & {M} & {pm(v1)} & {pm(ch)} & {pm(v0)} & {pm(v00)} & ${gap}$\\\\"


def row_coupled(c):
    p, n, M, v1, v00, v01, gap = c
    return f"{p} & {n} & {M} & {pm(v1)} & {pm(v00)} & {pm(v01)} & {pm(gap)}\\\\"


def row_lifted(c):
    g, sfm, inw, truth, xfm, gor, l1, kopt, kst, gap = c
    w = 'yes' if inw == 'True' else 'no'
    return f"{float(g):.2f} & {w} & {truth} & {xfm} & {gor} & {l1} & {float(kopt):.3f} & {float(kst):.3f} & ${(0.0 if abs(float(gap)) < 5e-7 else float(gap)):.6f}$\\\\"


convert('../results/rem_minmax_g0.1.log', '../paper3_data/rem_minmax_table.tex', 'tab:code', row_code)
convert('../results/rem_coupled_g0.1_b0.5.log', '../paper3_data/rem_coupled_table.tex', 'tab:coupled', row_coupled)
convert('../results/rem_lifted_a2.log', '../paper3_data/rem_lifted_table.tex', 'tab:lifted', row_lifted)


def convert_dat(log, out, names):
    """Write p and value/s.e. pairs as columns for pgfplots (fig:mc)."""
    if not os.path.exists(log):
        print(f"skipping {log} (missing)")
        return
    lines = []
    for line in open(log):
        if not line.strip() or line.startswith('#'):
            continue
        c = line.split()
        vals = []
        for tok in c[3:3 + len(names)]:
            v, e = tok.split('±')
            vals += [v.lstrip('+'), e]
        lines.append(' '.join([c[0]] + vals))
    head = ' '.join(['p'] + [f'{n} {n}se' for n in names])
    with open(out, 'w') as f:
        f.write(f"# copied from {log[3:]} by code/rem_table.py (fig:mc). Do not edit by hand.\n{head}\n")
        f.write('\n'.join(lines) + '\n')
    print(open(out).read())


convert_dat('../results/rem_minmax_g0.1.log', '../paper3_data/rem_minmax_fig.dat', ['vone', 'chern', 'vgor', 'vzero'])
convert_dat('../results/rem_coupled_g0.1_b0.5.log', '../paper3_data/rem_coupled_fig.dat', ['vone', 'vzero', 'vgor'])
