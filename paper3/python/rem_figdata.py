"""Collect numbers of Paper III from the logs into .dat files for its pgfplots figures.

paper3_data/cube_bounds.dat (fig:cube, tab:cube), the hypercube bounds of sec:cube:

  results/rem_cube.log      -> sqrt s_gamma, sqrt s_q, sqrt s_lm   (alpha = 1.3, 2, 4)
  results/rem_cubelift.log  -> x_lift                              (alpha = 1, 1.3, 2, 4)
  results/rem_cubesm_scaled.log    -> sqrt s_gamma at alpha = 1, plain second-moment bound, x_sm
  results/cube_sa.log       -> simulated annealing at alpha = 2, p = 1600, 4e6 sweeps

paper3_data/perc_value.dat (fig:perc), the one-level value of the perceptron (prop:percval):

  results/rem_percrs.log    -> S(alpha), B0*, first moment, lifted bound with X redrawn

Missing entries are written as nan. Run from code/:  python rem_figdata.py
"""
import re

alphas = [1.0, 1.3, 2.0, 4.0]
row = {a: dict(fm='nan', sq='nan', lm='nan', lift='nan', sm='nan', plain='nan', sa='nan', sase='nan') for a in alphas}

for line in open('../results/rem_cube.log'):
    m = re.search(r'alpha=([\d.]+): .*sqrt s_gamma=([\d.]+)\s+sqrt s_q=([\d.]+)\s+local-min bound sqrt s_lm=([\d.]+)', line)
    if m and float(m.group(1)) in row:
        row[float(m.group(1))].update(fm=m.group(2), sq=m.group(3), lm=m.group(4))

block = False
for line in open('../results/rem_cubelift.log'):
    if line.startswith('(1)-(2) hypercube'):
        block = True
        continue
    if block:
        c = line.split()
        if not c or line.startswith('('):
            block = False
            continue
        if c[0] == 'alpha':
            continue
        if float(c[0]) in row:
            row[float(c[0])]['lift'] = c[2]

for line in open('../results/rem_cubesm_scaled.log'):
    m = re.match(r'\s+alpha=([\d.]+): ([\d.]+) [\d.]+ [\d.]+\s+plain bound ([\d.]+)', line)
    if m:
        a = float(m.group(1))
        row[a]['plain'] = m.group(3)
        if row[a]['fm'] == 'nan':
            row[a]['fm'] = m.group(2)
    m = re.match(r'\s+alpha=([\d.]+): theta/alpha=[\d.]+\s+upper bound sqrt\(s\) = ([\d.]+)', line)
    if m:
        row[float(m.group(1))]['sm'] = m.group(2)

for line in open('../results/cube_sa.log'):
    c = line.split()
    if len(c) == 5 and c[:3] == ['1600', '2', '4000000']:
        row[2.0].update(sa=c[3], sase=c[4])

cols = ['fm', 'sq', 'lm', 'lift', 'sm', 'plain', 'sa', 'sase']
with open('../paper3_data/cube_bounds.dat', 'w') as f:
    f.write('# hypercube bounds (fig:cube, tab:cube), collected by code/rem_figdata.py from results/rem_cube.log, '
            'results/rem_cubelift.log, results/rem_cubesm_scaled.log, results/cube_sa.log. Do not edit by hand.\n')
    f.write('alpha ' + ' '.join(cols) + '\n')
    for a in alphas:
        f.write(f'{a} ' + ' '.join(row[a][c] for c in cols) + '\n')
print(open('../paper3_data/cube_bounds.dat').read())


# ---- perceptron (fig:perc)
def nonnegative(token):
    if float(token) < -1e-6:
        raise ValueError(f'Unexpected negative perceptron value {token}')
    return '0.000000' if float(token) <= 0 else token

perc = {}
mode = None
for line in open('../results/rem_percrs.log'):
    c = line.split()
    if line.startswith('alpha  S(alpha)'):
        mode = 'main'
        continue
    if line.startswith('B0 -> 1'):
        mode = None
    if line.startswith('one-level lifted'):
        mode = 'lift'
        continue
    if mode == 'main' and len(c) == 7:
        perc[float(c[0])] = dict(S=nonnegative(c[1]), B0=c[2], fm=nonnegative(c[5]), lift='nan')
    if mode == 'lift' and line.strip().startswith('alpha='):
        a = float(c[0].split('=')[1])
        perc[a]['lift'] = c[1].split('=')[1]
with open('../paper3_data/perc_value.dat', 'w') as f:
    f.write('# perceptron one-level value (fig:perc), collected by code/rem_figdata.py from results/rem_percrs.log. '
            'Negative residuals down to -0.000001 are clamped to zero. Do not edit by hand.\n')
    f.write('alpha S B0 fm lift\n')
    for a in sorted(perc):
        r = perc[a]
        f.write(f"{a} {r['S']} {r['B0']} {r['fm']} {r['lift']}\n")
print(open('../paper3_data/perc_value.dat').read())
