# Finite-d empirical risk minimisation for the tied rank-one dot-product attention model (Cui et al. 2024), L = 2,
# in the normalisation of notes/paper4_transformers_notes.tex, sec:cui (value = x, positional term pi_l m):
#   h_l = x_l^T Q/sqrt(d) + pi_l u^T Q/sqrt(d),  u = 1_d/sqrt(d),  h*_l = x_l^T Q*/sqrt(d),  x_l ~ N(0, sig^2 I_d),
#   loss_mu = (1/(2d)) || T(h*) x - S(h) x ||_F^2   (exact token Gram x x^T/d, no replacement),
#   objective = (1/n) [ sum_mu loss_mu + (lam/2) ||Q||^2 ].
# Minimised by L-BFGS from a positional start (Q = c sqrt(d) u + small noise) and a semantic start (Q = c Q* + small noise).
# Usage: python cui_erm.py lam d alpha1,alpha2,... seeds
import sys, numpy as np
from scipy.optimize import minimize
from cui_gordon import sig, om, A, PI, logistic

def make(d, n, seed):
    r = np.random.default_rng(seed)
    X = sig*r.standard_normal((n, 2, d)); Qs = r.standard_normal(d); u = np.ones(d)/np.sqrt(d)
    hs = X@Qs/np.sqrt(d)
    T11 = (1-om)*logistic(hs[:, 0]*(hs[:, 0]-hs[:, 1])) + om*A[0, 0]
    T22 = (1-om)*logistic(hs[:, 1]*(hs[:, 1]-hs[:, 0])) + om*A[1, 1]
    T = np.stack([np.stack([T11, 1-T11], 1), np.stack([1-T22, T22], 1)], 1)     # (n,2,2)
    G = np.einsum('nld,nkd->nlk', X, X)/d                                        # exact token Gram
    return X, Qs, u, T, G, r

def obj(Q, X, u, T, G, lam, d):
    n = X.shape[0]; m = u@Q/np.sqrt(d)
    h = X@Q/np.sqrt(d) + PI[None, :]*m
    s1 = logistic(h[:, 0]*(h[:, 0]-h[:, 1])); s2 = logistic(h[:, 1]*(h[:, 1]-h[:, 0]))
    S = np.stack([np.stack([s1, 1-s1], 1), np.stack([1-s2, s2], 1)], 1)
    D = T - S; DG = D@G
    loss = 0.5*np.einsum('nlk,nlk->', DG, D)
    # dloss/dS = -(T-S)G ; S11 = s1, S12 = 1-s1, S21 = 1-s2, S22 = s2
    gs1 = -(DG[:, 0, 0] - DG[:, 0, 1]); gs2 = -(DG[:, 1, 1] - DG[:, 1, 0])
    d1 = s1*(1-s1); d2 = s2*(1-s2)
    gh1 = gs1*d1*(2*h[:, 0]-h[:, 1]) + gs2*d2*(-h[:, 1])
    gh2 = gs1*d1*(-h[:, 0]) + gs2*d2*(2*h[:, 1]-h[:, 0])
    gh = np.stack([gh1, gh2], 1)                                                 # (n,2)
    grad = np.einsum('nl,nld->d', gh, X)/np.sqrt(d) + u*(gh@PI).sum()/np.sqrt(d) + lam*Q
    return (loss + 0.5*lam*Q@Q)/n, grad/n

def fit(Q0, X, u, T, G, lam, d):
    r = minimize(obj, Q0, args=(X, u, T, G, lam, d), jac=True, method='L-BFGS-B', options=dict(maxiter=20000, gtol=1e-9, ftol=1e-15))
    return r.x, r.fun

if __name__ == '__main__':
    lam = float(sys.argv[1]); d = int(sys.argv[2]); alphas = [float(a) for a in sys.argv[3].split(',')]; seeds = int(sys.argv[4])
    print(f'# cui_erm.py lam={lam} d={d} sig={sig} om={om} seeds={seeds}: per-sample objective at the L-BFGS end point')
    print('# alpha seed | positional start: obj th\' m q | semantic start: obj th\' m q')
    for alpha in alphas:
        n = int(round(alpha*d))
        for s in range(seeds):
            X, Qs, u, T, G, r = make(d, n, 100*s + 7)
            res = []
            for Q0 in (1.0*np.sqrt(d)*u + 0.1*r.standard_normal(d), 1.0*Qs + 0.1*r.standard_normal(d)):
                Q, f = fit(Q0, X, u, T, G, lam, d)
                res.append((f, Q@Qs/d, u@Q/np.sqrt(d), Q@Q/d))
            print(f'alpha={alpha:5.2f} seed={s} | pos {res[0][0]:.5f} {res[0][1]:+.3f} {res[0][2]:+.3f} {res[0][3]:.3f} '
                  f'| sem {res[1][0]:.5f} {res[1][1]:+.3f} {res[1][2]:+.3f} {res[1][3]:.3f}', flush=True)
