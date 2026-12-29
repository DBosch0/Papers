"""Validate the Gordon size study and rebuild Paper I's table and plot."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
results = root/'results'
data = root/'paper1_data'
sizes = [80,160,320,640,1280]


def read(name):
    lines = (results/name).read_text().splitlines()
    values = np.array([list(map(float,l.split())) for l in lines if l and l[0].isdigit()])
    failed = [int(l.split()[3]) for l in lines if l.startswith('# FAILED')]
    c, = [float(l.split('=')[1]) for l in lines if l.startswith('# cstar=')]
    assert np.isfinite(values).all() and values[:,6:8].max() <= 1e-8
    assert np.max(abs(values[:,2]-c-values[:,3]-values[:,4])) < 1e-12
    return values,failed,c


def fit(p, gap, se):
    # Weighted least squares with independent disjoint seed sets. Conditional
    # errors propagate the measured standard errors of the size means.
    X = np.column_stack([np.ones(len(p)),1/np.array(p)])
    W = X/np.array(se)[:,None]
    cov = np.linalg.inv(W.T@W)
    offset,slope = cov@W.T@(np.array(gap)/se)
    ea,eb = np.sqrt(np.diag(cov))
    print(f'p>={p[0]} offset={offset:.8g} SE={ea:.5g} slope={slope:.6g} SE={eb:.5g}')
    return offset,slope


c = None
gap,se = [],[]
lines = ['p invp mean se gap gap_se initial move distance']
rows = []
for p in sizes:
    v,failed,ref = read(f'match_size_{p}.log')
    if c is None:
        c = ref
        print("c_star", c)
    assert c==ref and (v[:,0]==p).all()
    assert sorted(list(v[:,1])+failed)==list(range(100*p,100*p+256))
    x = v[:,2]
    err = x.std(ddof=1)/np.sqrt(len(x))
    g = x.mean()-c
    gap.append(g)
    se.append(err)
    initial,move,distance = v[:,3:6].mean(0)
    print(f'p={p} n={len(x)} mean={x.mean():.9f} SE={err:.9f} z={g/err:.3f} p*gap={p*g:.6f} '
          f'p*SD={p*x.std(ddof=1):.5f} max_res={v[:,6:8].max():.3g} excluded={failed}')
    lines.append(' '.join(f'{a:.12g}' for a in (p,1/p,x.mean(),err,1000*g,1000*err,1000*initial,1000*move,distance)))
    rows.append(f'{p} & {len(x)}/256 & ' + rf'$\,{x.mean():.6f}\pm{err:.6f}$ & ' +
                f'{1000*initial:+.3f} & {1000*move:+.3f} & {1000*g:+.3f} & {distance:.3f}' + r'\\')
a,b = fit(sizes,gap,se)
fit(sizes[1:],gap[1:],se[1:])
print('fitted limit',c+a)
(data/'gordon_size.dat').write_text('\n'.join(lines)+'\n')
header = r"""\begin{tabular}{rccrrrr}\toprule
$p$ & retained & $D_p$ & $10^3 F_p$ & $10^3 J_p$ & $10^3(D_p-c_\star)$ & distance\\\midrule
"""
footer = r"""
\bottomrule\end{tabular}"""
(data/'gordon_size.tex').write_text(header+'\n'.join(rows)+footer+'\n')

(data/'gordon_fit.dat').write_text('invp gap\n0 %.10g\n12.5 %.10g\n' %
    (1000*a,1000*a+12.5*b))
