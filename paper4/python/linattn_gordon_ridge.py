# Sanity check of the constants in thm:erm-lb (notes/paper4_transformers_notes.tex) in the convex case T=1, k=k*=1,
# phi(u)=u, phi*(z)=z, square loss, ridge: the Gordon lower bound must then equal the ridge training objective.
#   E(qL; a, qw) = -sqrt(qw qL)/sqrt(alpha) + inf_Lam [qL/(4 Lam) + Lam/(1+2 Lam) S] + lam/(2 alpha) (a^2 + qw),
#   S = qw + (a-1)^2 + sig^2 (the envelope M_Lam is explicit for the square loss), and in closed form
#   inf_Lam[...] = sqrt(S qL) - qL/2 if S > qL, else S/2.
# The inner inf over (a, qw) is taken on a fine grid followed by local refinement; the sup over qL by golden-section search.
# Compared with min_w (1/N)[ |Xw-y|^2/2 + lam |w|^2/2 ] at finite d (exact ridge solution).
import numpy as np
from scipy.optimize import minimize, minimize_scalar
sig, lam = 0.3, 0.2
def lamterm(S, qL): return np.where(S > qL, np.sqrt(S*qL) - qL/2, S/2)
def E(qL, a, qw, alpha):
    S = qw + (a-1)**2 + sig**2
    return -np.sqrt(qw*qL)/np.sqrt(alpha) + lamterm(S, qL) + lam/(2*alpha)*(a**2 + qw)
A = np.linspace(-1, 2, 601); LQ = np.linspace(-10, 3, 651)
def inf_inner(qL, alpha):
    G = E(qL, A[:, None], np.exp(LQ)[None, :], alpha); i, j = np.unravel_index(np.argmin(G), G.shape)
    r = minimize(lambda x: E(qL, x[0], np.exp(x[1]), alpha), [A[i], LQ[j]], method='Nelder-Mead',
                 options=dict(xatol=1e-12, fatol=1e-14, maxiter=10000))
    return min(r.fun, G[i, j])
def gordon(alpha):
    r = minimize_scalar(lambda t: -inf_inner(np.exp(t), alpha), bounds=(-10, 4), method='bounded', options=dict(xatol=1e-10))
    return -r.fun
def ridge(alpha, d, seeds):
    vals = []
    for s in range(seeds):
        rng = np.random.default_rng(s); N = int(alpha*d)
        X = rng.standard_normal((N, d))/np.sqrt(d); ws = rng.standard_normal(d); y = X@ws + sig*rng.standard_normal(N)
        w = np.linalg.solve(X.T@X + lam*np.eye(d), X.T@y)
        vals.append((0.5*np.sum((X@w-y)**2) + 0.5*lam*np.sum(w**2))/N)
    vals = np.array(vals); return vals.mean(), vals.std(ddof=1)/np.sqrt(seeds)
if __name__ == '__main__':
    # Optional arguments: alphas and ds (comma-separated) to run single cells, e.g. to complete an interrupted log;
    # with arguments the header line is not printed (append the output to the log).
    import sys
    AL = [float(a) for a in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0.5, 1.0, 2.0, 4.0]
    DS = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [1000, 2000, 4000]
    if len(sys.argv) == 1: print(f'# linattn_gordon_ridge.py  sig={sig} lam={lam}; exact ridge, 20 seeds; dev in standard errors')
    for alpha in AL:
        g = gordon(alpha)
        for d in DS:
            m, se = ridge(alpha, d, 20)
            print(f'alpha={alpha:4.1f} d={d:5d}  Gordon formula {g:.5f}   ridge {m:.5f} ({se:.5f})   dev/se {(m-g)/se:+.2f}', flush=True)
