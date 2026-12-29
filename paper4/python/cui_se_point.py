# Check of the Monte Carlo s.e. of the branch values e_pos, e_sem in results/cui_point_lam0.01_digits.log (cui_point.py, seed 7,
# N = 1e5, s.e. from 10 sub-batches). Since e is a max over beta of an inf over Lam, its first-order fluctuation at fixed
# (beta, Qw) is that of M_Lam* = E prox value at the optimal Lam* (envelope theorem). We regenerate the seed-7 sample, compute the
# per-sample prox values at the logged (x, Qw, Lam*), and report the plug-in s.e. (s.d./sqrt(N)) and the 10- and 100-sub-batch
# estimates. Lam* is printed to 3 significant digits in the log, which is enough for a s.e.
# Usage (from code/): python cui_se_point.py > ../results/cui_se_point_lam0.01.log
import re, numpy as np
from multiprocessing import Pool
import cui_gordon as cg
N = 100000
def task(a):
    alpha, kind, x, q, lam_, se10_log = a
    G = cg.Gordon(1.0, 0.0, N=N, seed=7)
    w = G.fields(0.0, x, q) if kind == 'pos' else G.fields(x, 0.0, q)
    v = cg.g(w[:, 0], w[:, 1], G.t1, G.t2) if np.isinf(lam_) else cg.prox_min(w[:, 0], w[:, 1], G.t1, G.t2, lam_)[0]
    s10 = v.reshape(10, -1).mean(1).std(ddof=1)/np.sqrt(10); s100 = v.reshape(100, -1).mean(1).std(ddof=1)/np.sqrt(100)
    return alpha, kind, se10_log, v.std()/np.sqrt(N), s10, s100
if __name__ == '__main__':
    jobs = []
    for line in open('../results/cui_point_lam0.01_digits.log'):
        mm = re.match(r"\s*([\d.]+) \| pos [\d.]+ \(([\d.]+)\) \(m=([\d.]+), Qw=([\d.]+); b=[\d.e-]+, Lam=([\w.]+)\) \| sem [\d.]+ \(([\d.]+)\) \(th=([\d.]+), Qw=([\d.]+); b=[\d.e-]+, Lam=([\w.]+)\)", line)
        if mm:
            a = float(mm.group(1)); f = lambda s: np.inf if s == 'inf' else float(s)
            jobs += [(a, 'pos', float(mm.group(3)), float(mm.group(4)), f(mm.group(5)), float(mm.group(2))),
                     (a, 'sem', float(mm.group(7)), float(mm.group(8)), f(mm.group(9)), float(mm.group(6)))]
    print('# cui_se_point.py: s.e. of the branch values of cui_point_lam0.01_digits.log (seed 7, N=1e5) at fixed (x, Qw, Lam*): '
          'logged 10-batch s.e. | plug-in s.d./sqrt(N) | 10 and 100 sub-batches of the regenerated sample (values x1e-6)')
    with Pool(4) as P:
        for alpha, kind, sl, sp, s10, s100 in P.imap(task, jobs):
            print(f'alpha={alpha:4.2f} {kind} | log {sl*1e6:5.1f} | plug-in {sp*1e6:5.1f} | 10-batch {s10*1e6:5.1f} | 100-batch {s100*1e6:5.1f}', flush=True)
