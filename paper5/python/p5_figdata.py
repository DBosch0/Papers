"""Collect numbers of Paper V from the logs into .dat files for its pgfplots figure (fig:cube).

paper5_data/cube_upper.dat, upper and lower bounds on the hypercube ground state:

  paper3_data/cube_bounds.dat  -> x_lift (lower bound), x_sm (second-moment upper bound)
  results/p5_amp.log           -> AMP values at tau = 0.002 (gamma = 0.9) and tau = 0.001
                                  (smallest value over gamma), always at the finest grid that was run

paper5_data/cube_levels.dat, zero-temperature cascade values at alpha = 2:

  results/p5_quad.log          -> one step with B0 = 0, one step with B0 free
  results/p5_cubeK_rounded.log -> two steps (NGH = 100 run)
  results/p5_cubeK.log         -> three steps (NGH = 60 run)

Missing entries are written as nan. Run from code/:  python p5_figdata.py
"""
import os
import re

alphas = ['1.0', '1.3', '2.0', '4.0']

cols, rem = None, {}
for line in open('../../paper3/paper3_data/cube_bounds.dat'):
    if line.startswith('#') or not line.strip():
        continue
    c = line.split()
    if cols is None:
        cols = c
    else:
        rem[c[0]] = dict(zip(cols, c))

# (alpha, tau) -> {gamma: (h, bound)}, keeping the smallest h for each gamma
amp = {}
pat = re.compile(r'^grid alpha=([\d.]+) gamma=([\d.]+) tau=([\d.]+) h=([\d.]+) ng=(\d+) .*bound=([\d.]+)')
for line in open('../results/p5_amp.log'):
    m = pat.match(line)
    if m:
        al, ga, tau, h, ng, b = map(float, m.groups())
        d = amp.setdefault((al, tau), {})
        if ga not in d or (h, -ng) < d[ga][0]:
            d[ga] = ((h, -ng), b)


def best(al, tau):
    d = amp.get((float(al), tau))
    return '%.5f' % min(b for _, b in d.values()) if d else 'nan'


os.makedirs('../paper5_data', exist_ok=True)
with open('../paper5_data/cube_upper.dat', 'w') as f:
    f.write('# hypercube bounds (fig:cube), collected by code/p5_figdata.py from paper3_data/cube_bounds.dat '
            '(lift, sm) and results/p5_amp.log (amp2: tau=0.002, amp1: tau=0.001). Do not edit by hand.\n')
    f.write('alpha lift sm amp2 amp1\n')
    for a in alphas:
        f.write(' '.join([a, rem[a]['lift'], rem[a]['sm'], best(a, 0.002), best(a, 0.001)]) + '\n')

q = open('../results/p5_quad.log').read()
k = open('../results/p5_cubeK.log').read()
rounded = open('../results/p5_cubeK_rounded.log').read()
lev = [
    re.search(r'alpha=2\.0, 1-step \(B0=0\):\s+sqrt\(2\*S\)=([\d.]+)', q).group(1),
    re.search(r'alpha=2\.0, 1-step \(B0 free\):\s+sqrt\(2\*S\)=([\d.]+)', q).group(1),
    re.search(r'alpha=2 K=2 NGH=100 eval sqrt\(2P\)=([\d.]+)', rounded).group(1),
    re.search(r'alpha=2 K=3 NGH=60 sqrt\(2S\)=([\d.]+)', k).group(1),
]
with open('../paper5_data/cube_levels.dat', 'w') as f:
    f.write('# zero-temperature cascade values at alpha=2 (fig:cube), collected by code/p5_figdata.py from '
            'results/p5_quad.log (idx 0-1), results/p5_cubeK_rounded.log (idx 2) and results/p5_cubeK.log (idx 3). Do not edit by hand.\n')
    f.write('idx value\n')
    for i, v in enumerate(lev):
        f.write('%d %s\n' % (i, v))
