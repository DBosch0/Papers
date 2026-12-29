# Branch values of the Gordon potential e(th', m, Qw) of cui_gordon.py (notes/paper4_transformers_notes.tex, sec:cui).
# For each alpha: positional branch (th' = 0, minimise over m, Qw), semantic branch (m = 0, minimise over th', Qw), and a
# full 3-parameter minimisation started from each branch optimum. The potential is even in th' and in m, so th', m >= 0.
# Usage: python cui_scan.py lam alpha1,alpha2,... [N]
import sys, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from cui_gordon import Gordon, sig, om
lam = float(sys.argv[1]); alphas = [float(a) for a in sys.argv[2].split(',')]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
LAMS = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 31))

def run(alpha):
    G = Gordon(alpha, lam, N=N, seed=0)
    ev = lambda thp, m, Qw: G.value(abs(thp), abs(m), Qw, Lams=LAMS)
    out = {}
    # positional: x = (m, log Qw); semantic: x = (th', log Qw); several starts each
    best = (np.inf, None)
    for m0 in (0.5, 1.0, 2.0):
        for lq in (-4.0, -1.0):
            r = minimize(lambda x: ev(0.0, x[0], np.exp(x[1])), [m0, lq], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-6, maxiter=150))
            if r.fun < best[0]: best = (r.fun, (0.0, abs(r.x[0]), np.exp(r.x[1])))
    out['pos'] = best
    best = (np.inf, None)
    for t0 in (0.5, 1.0, 2.0):
        for lq in (-4.0, -1.0):
            r = minimize(lambda x: ev(x[0], 0.0, np.exp(x[1])), [t0, lq], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-6, maxiter=150))
            if r.fun < best[0]: best = (r.fun, (abs(r.x[0]), 0.0, np.exp(r.x[1])))
    out['sem'] = best
    for key in ('pos', 'sem'):
        x0 = out[key][1]
        r = minimize(lambda x: ev(x[0], x[1], np.exp(x[2])), [x0[0]+0.05, x0[1]+0.05, np.log(x0[2])], method='Nelder-Mead',
                     options=dict(xatol=1e-3, fatol=1e-6, maxiter=300))
        out[key+'3d'] = (r.fun, (abs(r.x[0]), abs(r.x[1]), np.exp(r.x[2])))
    return alpha, out

if __name__ == '__main__':
    print(f'# cui_scan.py lam={lam} sig={sig} om={om} N={N} (Gordon potential, per-sample training objective incl. ridge)')
    print('# alpha | positional: e (th\', m, Qw) | semantic: e (th\', m, Qw) | 3d from pos | 3d from sem')
    with Pool(min(len(alphas), 14)) as P:
        for alpha, o in P.imap(run, alphas):
            f = lambda k: f'{o[k][0]:.5f} ({o[k][1][0]:.3f},{o[k][1][1]:.3f},{o[k][1][2]:.4f})'
            print(f'alpha={alpha:5.2f} | pos {f("pos")} | sem {f("sem")} | 3d<-pos {f("pos3d")} | 3d<-sem {f("sem3d")}', flush=True)
