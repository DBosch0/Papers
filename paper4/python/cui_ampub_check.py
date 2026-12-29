# Finite-d check of prop:ampub (paper4.tex): run the GAMP of cui_ampub.py on actual data (adaptive GAMP schedule with empirical
# divergences, beta=1000, T=15) and evaluate the exact objective eq:risk (exact token Gram matrix) at the iterates.
# Usage (from code/): python cui_ampub_check.py alpha thp m tau0 beta d seed   (logs combined in results/cui_ampub_check_lam0.01.log)
import sys, numpy as np
import cui_gordon as cg
from cui_ampub import ghnodes
sig = cg.sig; PI = cg.PI; om = cg.om; Am = cg.A

def softprox_div(w1, w2, t1, t2, tau, beta, nodes, chunk=4000):
    X1, X2, W = nodes; sd = np.sqrt(tau/beta)
    o1 = np.empty_like(w1); o2 = np.empty_like(w2); v = np.empty_like(w1)
    for i in range(0, len(w1), chunk):
        a1 = w1[i:i+chunk, None] + sd*X1[None]; a2 = w2[i:i+chunk, None] + sd*X2[None]
        E = -beta*cg.g(a1, a2, t1[i:i+chunk, None], t2[i:i+chunk, None]); E -= E.max(1, keepdims=True)
        P = W[None]*np.exp(E); P /= P.sum(1, keepdims=True)
        m1 = (P*a1).sum(1); m2 = (P*a2).sum(1)
        o1[i:i+chunk] = m1; o2[i:i+chunk] = m2
        v[i:i+chunk] = 0.5*((P*a1**2).sum(1) - m1**2 + (P*a2**2).sum(1) - m2**2)
    return o1, o2, v   # v: mean diagonal Gibbs variance; d E[h_l]/d w_l = (beta/tau) Var(h_l)

def exact_risk(x, Q, Qs, u, lam, d):
    n = x.shape[0]
    h = x @ Q/np.sqrt(d) + PI[None]*(u @ Q)/np.sqrt(d)   # positional encoding: fields + pi_l m, m = u^T Q/sqrt d
    hs = x @ Qs/np.sqrt(d)
    def Smat(h):
        M = h[:, :, None]*h[:, None, :]; M = M - M.max(2, keepdims=True); E = np.exp(M); return E/E.sum(2, keepdims=True)
    T = (1-om)*Smat(hs) + om*Am[None]; S = Smat(h)
    D = np.einsum('nij,njd->nid', T - S, x)
    return (np.sum(D**2)/(2*d) + lam/2*np.sum(Q**2))/n

def run(alpha, lam, thp, m, tau0, beta, d, T=15, seed=1, K=24):
    r = np.random.default_rng(seed); nodes = ghnodes(K)
    n = int(alpha*d); p = d-2; N = 2*n
    x = sig*r.standard_normal((n, 2, d))
    Qs = np.zeros(d); Qs[0] = np.sqrt(d); u = np.zeros(d); u[1] = 1.0
    z1 = x[:, :, 0]/sig; z2 = x[:, :, 1]/sig
    t1, t2 = cg.targets(sig*z1[:, 0], sig*z1[:, 1])
    b = sig*(thp*z1 + m*z2) + PI[None]*m
    A = (x[:, :, 2:]/sig).reshape(N, p)/np.sqrt(p)          # rows: tokens; entries N(0,1/p)
    kap = lam/sig**2
    xh = np.zeros(p); taux = tau0; shat_prev = np.zeros((n, 2)); aprev = 0.0
    for t in range(T+1):
        P = (A @ xh).reshape(n, 2) - aprev*shat_prev        # Onsager: a_{t-1} s^{t-1}
        if t >= 1:
            Q = np.zeros(d); Q[0] = np.sqrt(d)*thp; Q[1] = np.sqrt(d)*m; Q[2:] = np.sqrt(d)*xh/(sig*np.sqrt(p))
            print(f't={t:2d} Qw={xh@xh/p:.4f} taux={taux:.3f} exact risk={exact_risk(x, Q, Qs, u, lam, d)*1e3:.5f}e-3', flush=True)
        h1, h2, v = softprox_div(b[:, 0]+P[:, 0], b[:, 1]+P[:, 1], t1, t2, taux, beta, nodes)
        s = (np.stack([h1, h2], 1) - b - P)/taux
        taus = -((beta/taux)*v.mean() - 1)/taux
        u_ = A.T @ s.ravel() + (N/p)*taus*xh
        taur = 1/((N/p)*taus); at = taur/(1+kap*taur)
        xh = at*u_; shat_prev = s; aprev = at; taux = at

if __name__ == '__main__':
    alpha, thp, m, tau0, beta = map(float, sys.argv[1:6]); d = int(sys.argv[6]); seed = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    print(f'# finite-d GAMP alpha={alpha} thp={thp} m={m} beta={beta} d={d} seed={seed}'); run(alpha, 0.01, thp, m, tau0, beta, d, seed=seed)
