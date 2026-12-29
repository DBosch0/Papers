"""Build both Paper II crossing panels from paired-error logs in results/."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ('k1s0', 'k1s1', 'k2s0', 'k2s1')
WINDOWS = ('0.4', '0.2', '0.1')


def panel(name):
    src = ROOT / 'results' / (name + '_paired.log')
    data = {}
    for line in src.read_text().splitlines():
        match = re.match(r'k=(\d+) set (\d+): E V1 - E V0 = ', line)
        if not match:
            continue
        key = 'k%ss%s' % match.groups()
        if key in data:
            raise ValueError(f'Duplicate set {key}')
        data[key] = {h: (float(r), float(se)) for h, r, se in
                     re.findall(r'h=([.\d]+): [^ ]+ ratio=([-\d.]+) paired_se=([.\d]+)', line)}
    if set(data) != set(KEYS) or any(set(row) != set(WINDOWS) for row in data.values()):
        raise ValueError(f'Incomplete crossing results in {src}')
    rows = [f'# Windowed crossing / mean endpoint gap, paired delta-method SE. Source: results/{src.name}',
            'h ' + ' '.join(f'{k} {k}_err' for k in KEYS)]
    for h in WINDOWS:
        rows.append(h + ' ' + ' '.join('%.6f %.6f' % data[k][h] for k in KEYS))
    return '\n'.join(rows) + '\n', [data[k]['0.1'] for k in KEYS]


if __name__ == '__main__':
    panels = {name: panel(name) for name in ('crossing_small', 'crossing')}
    ratios = [pair for _, values in panels.values() for pair in values]
    print('h=0.1, extrema and maximum absolute deviation in SEs',
          min(ratios), max(ratios), max(abs(r-1)/se for r, se in ratios))
    for name, (table, _) in panels.items():
        (ROOT / 'paper2_data' / (name + '.dat')).write_text(table)
