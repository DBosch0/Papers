"""Zero-temperature shared-cascade sup-inf for the hypercube (Paper V notes, sec:cubeall / sec:idea2(c)),
with K levels: B_0 < ... < B_{K-1} < 1 (last level: susceptibility chi), kappa_1 < ... < kappa_K.

P(A,B) = T_out[A] + T_in[B] + quad, for Phi(y) = |y|^2/2, lambda -> infinity, with
  A increments s_0^2, ..., s_K^2 (A_l = s_0^2 + ... + s_l^2) on the same kappa-grid as B,
  T_in = 1/2 [ B_0/D_0 + sum_l log(D_{l-1}/D_l)/kappa_l ],  D_K = 1 + 2 chi,  D_{l-1} = D_l + kappa_l (B_l - B_{l-1}), B_K = 1,
  quad = 1/2 sum_l (kappa_l - kappa_{l-1}) (A_K - A_{l-1} B_{l-1}) + chi A_K   (kappa_0 = 0),
  T_out = -E kappa_1 f_1 / (kappa_1 alpha), recursion with the last level done in closed form (log ndtr).
K=1 and K=2 reproduce code/p5_quad.py. The value S_K = sup_B inf_A P is a lower bound on the K -> infinity
value when the inner minimiser is an interior critical point (then, by convexity of T_out, it is the
minimiser over all paths A); the script prints the inner gradient norm to check this.

Usage (from code/): python3 p5_cubeK.py ALPHA K [NGH]   (prints sqrt(2 S_K) and the optimiser)
       python3 p5_cubeK.py ALPHA K NGH eval B_0 .. B_{K-1} CHI KAPPA_1 .. KAPPA_K
           (inner minimum over A at the given B, chi, kappa: a lower bound on sup_B inf_A for that K)
       Optional environment: Y0="y_1,...,y_{2K+1}" (start of the outer search, in the coordinates of unpack),
       MAXFEV (cap on outer evaluations, default 600*K).
"""
import sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from numpy.polynomial.hermite import hermgauss

alpha = float(sys.argv[1]); K = int(sys.argv[2]); NGH = int(sys.argv[3]) if len(sys.argv) > 3 else 40
x, w = hermgauss(NGH); Z = np.sqrt(2.0) * x; W = w / np.sqrt(np.pi)


def T_out(s, kap):
    # s: (K+1,) amplitudes, kap: (K,) increasing
    c = kap[-1] * np.sqrt(alpha)
    sK = max(s[K], 1e-9)
    # mu over the K Gaussian levels 0..K-1, as a K-dim grid
    mu = 0.0
    for l in range(K):
        shape = [1] * K; shape[l] = NGH
        mu = mu + s[l] * Z.reshape(shape)
    t1 = c * mu + log_ndtr(mu / sK + c * sK)
    t2 = -c * mu + log_ndtr(-mu / sK + c * sK)
    m = np.maximum(t1, t2)
    f = m + np.log(np.exp(t1 - m) + np.exp(t2 - m)) + 0.5 * c * c * sK * sK   # = kappa_K f_K
    # integrate levels K-1, ..., 1 with ratio kappa_l / kappa_{l+1}
    for l in range(K - 1, 0, -1):
        v = (kap[l - 1] / kap[l]) * f
        mv = np.max(v, axis=-1, keepdims=True)
        f = mv[..., 0] + np.log(np.tensordot(np.exp(v - mv), W, axes=([-1], [0])))   # = kappa_l f_l
    return -np.dot(W, f) / (kap[0] * alpha) if K > 1 else -np.dot(W, f) / (kap[0] * alpha)


def P(s, B, chi, kap):
    A = np.cumsum(s ** 2)
    D = np.empty(K + 1); D[K] = 1 + 2 * chi
    Bf = np.append(B, 1.0)
    for l in range(K, 0, -1):
        D[l - 1] = D[l] + kap[l - 1] * (Bf[l] - Bf[l - 1])
    Tin = 0.5 * (B[0] / D[0] + sum(np.log(D[l - 1] / D[l]) / kap[l - 1] for l in range(1, K + 1)))
    k0 = np.concatenate([[0.0], kap])
    quad = 0.5 * sum((k0[l] - k0[l - 1]) * (A[K] - A[l - 1] * Bf[l - 1]) for l in range(1, K + 1)) + chi * A[K]
    return T_out(s, kap) + Tin + quad


def unpack(y):
    # B_0 = sigmoid, B_l = B_{l-1} + (1-B_{l-1}) sigmoid; chi = exp; kappa_1 = exp, increments exp
    B = np.empty(K); b = 0.0
    for l in range(K):
        sg = 1 / (1 + np.exp(-y[l])); b = sg if l == 0 else b + (1 - b) * sg; B[l] = b
    chi = np.exp(y[K]); kap = np.cumsum(np.exp(y[K + 1:2 * K + 1]))
    return B, chi, kap


s_warm = None


def inner(B, chi, kap):
    global s_warm
    best = None
    for init in ([s_warm] if s_warm is not None else []) + [np.full(K + 1, 0.3)]:
        r = minimize(lambda s: P(np.abs(s), B, chi, kap), init, method='Nelder-Mead',
                     options=dict(xatol=1e-10, fatol=1e-13, maxiter=20000, maxfev=20000))
        if best is None or r.fun < best.fun:
            best = r
    s_warm = np.abs(best.x)
    return best.fun, np.abs(best.x)


def grad_norm(s, B, chi, kap, h=1e-6):
    g = np.zeros(K + 1)
    for i in range(K + 1):
        e = np.zeros(K + 1); e[i] = h
        g[i] = (P(s + e, B, chi, kap) - P(s - e, B, chi, kap)) / (2 * h)
    return np.linalg.norm(g)


if __name__ == '__main__' and len(sys.argv) > 4 and sys.argv[4] == 'eval':
    t0 = time.time()
    vals = [float(v) for v in sys.argv[5:]]
    B = np.array(vals[:K]); chi = vals[K]; kap = np.array(vals[K + 1:2 * K + 1])
    s_warm = None
    v, s = inner(B, chi, kap)
    print('alpha=%g K=%d NGH=%d eval sqrt(2P)=%.7f  B=%s chi=%.5f kappa=%s  A=%s  |grad_s|=%.1e  (%.0fs)'
          % (alpha, K, NGH, np.sqrt(2 * v), B, chi, kap, np.round(np.cumsum(s ** 2), 4), grad_norm(s, B, chi, kap), time.time() - t0))
elif __name__ == '__main__':
    t0 = time.time()
    # initial guesses (from p5_quad.log optima where available)
    if K == 1:
        y0 = [-1.5, np.log(0.05), np.log(2.7)] if alpha > 1.5 else [-6.0, np.log(0.017), np.log(8.4)]
    elif K == 2:
        y0 = [-1.75, 3.2, np.log(0.020), np.log(2.61), np.log(2.53)] if alpha > 1.5 else [-6, 0.0, np.log(0.01), np.log(8.0), np.log(8.0)]
    else:
        y0 = [-1.9, 0.5, 3.2, np.log(0.01), np.log(2.5), np.log(1.5), np.log(4.0)] if alpha > 1.5 else \
             [-6, 0.0, 2.0, np.log(0.008), np.log(8.0), np.log(4.0), np.log(8.0)]
        y0 = y0 + [0.0] * (2 * K + 1 - len(y0))
    import os
    if os.environ.get('Y0'):
        y0 = [float(v) for v in os.environ['Y0'].split(',')]
    mf = int(os.environ.get('MAXFEV', 600 * K))
    obj = lambda y: -inner(*unpack(y))[0]
    r = minimize(obj, y0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-9, maxiter=mf, maxfev=mf))
    B, chi, kap = unpack(r.x); v, s = inner(B, chi, kap)
    print('alpha=%g K=%d NGH=%d sqrt(2S)=%.7f  B=%s chi=%.5f kappa=%s  A=%s  |grad_s|=%.1e  (%d evals, %.0fs)'
          % (alpha, K, NGH, np.sqrt(2 * v), np.round(B, 4), chi, np.round(kap, 4), np.round(np.cumsum(s ** 2), 4),
             grad_norm(s, B, chi, kap), r.nfev, time.time() - t0))
