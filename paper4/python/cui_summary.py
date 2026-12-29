# Summarises cui_erm.py logs: per alpha, mean (s.e.) of the positional-start and semantic-start objectives, of their minimum,
# the fraction of seeds where the semantic end point is lower, and mean overlaps. Usage: python cui_summary.py log1 [log2 ...]
import sys, re, numpy as np
for path in sys.argv[1:]:
    rows = {}
    for line in open(path):
        m = re.match(r'alpha=\s*([\d.]+) seed=(\d+) \| pos ([\d.]+) ([+-][\d.]+) ([+-][\d.]+) ([\d.]+) \| sem ([\d.]+) ([+-][\d.]+) ([+-][\d.]+) ([\d.]+)', line)
        if m:
            v = [float(x) for x in m.groups()]; rows.setdefault(v[0], []).append(v[2:])
    print(f'# {path}')
    print('# alpha  n  pos-start obj (se) [|th\'|, |m|]   sem-start obj (se) [|th\'|, |m|]   min obj (se)   frac(sem<pos)')
    for a in sorted(rows):
        R = np.array(rows[a]); k = len(R); se = lambda x: x.std(ddof=1)/np.sqrt(k) if k > 1 else np.nan
        p, s = R[:, 0], R[:, 4]; mn = np.minimum(p, s)
        print(f'{a:5.2f} {k:3d}  {p.mean():.5f} ({se(p):.5f}) [{abs(R[:,1]).mean():.3f}, {abs(R[:,2]).mean():.3f}]   '
              f'{s.mean():.5f} ({se(s):.5f}) [{abs(R[:,5]).mean():.3f}, {abs(R[:,6]).mean():.3f}]   {mn.mean():.5f} ({se(mn):.5f})   {np.mean(s < p):.2f}')
