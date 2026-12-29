# Rigorous achievable upper bound for the Cui et al. attention model (paper4.tex, prop:linub): a ridge-type linear estimator
# in the orthogonal part of Q.
#
# Construction. Split Q = sqrt(d)(th' e1 + m e2) + Q_perp as in sec:split; the field of row (mu,l) is c_{mu l} + (G r)_{mu l},
# c_{mu l} = sig(th' z1 + m z2) + pi_l m, r = sig Q_perp / sqrt(d), G in R^{N x p} (N = 2n, p = d-2) i.i.d. N(0,1), independent of
# the row inputs z. Choose a target displacement delta(z) in R^2 per sample (any function of the sample's row inputs) and put
#     r = (G^T G + N c I)^{-1} G^T v,   v = delta / m1(c).
# Then G r = P v with P = G (G^T G + N c)^{-1} G^T, whose law is invariant under conjugation by O(N) and independent of v, so
#     G r = delta + s Z (+ o(1) in empirical W2),   Z i.i.d. N(0,1) independent of z,
#     s^2 = kap_s(c) D^2,  Q_w = ||r||^2 = kap_Q(c) D^2,  D^2 = E||delta||^2 / 2,
#     kap_s = (m2 - m1^2)/m1^2,  kap_Q = gam E[nu/(nu+c)^2]/m1^2,  m1 = gam E[nu/(nu+c)],  m2 = gam E[nu^2/(nu+c)^2],
# with nu ~ Marchenko-Pastur of ratio gam = p/N = 1/(2 alpha) and unit mean. Hence (lem:gram + LLN), almost surely,
#     limsup_d min_Q L_n(Q) <= U_lin = E g(c + delta + s Z, h*) + lam/(2 alpha) (th'^2 + m^2 + Q_w/sig^2).
# The bound holds for EVERY delta; the optimisation below only tries to make it small. delta is chosen per sample as the
# minimiser of the Gaussian-smoothed loss E_Z g(c + delta + s0 Z, h*) + mu ||delta||^2 for trial parameters (s0, mu); the value
# is then computed with the true s. The outer parameters (th', m, log c, s0, log mu) are optimised by Nelder-Mead on a fixed
# sample (common random numbers); the reported value is re-evaluated on a fresh independent sample, with E_Z by Gauss-Hermite
# quadrature and the Monte Carlo standard error over z from batches.
#
# Usage (from code/): python cui_linub.py lam alphas [Nopt] [Neval]
#   e.g. python cui_linub.py 0.01 0.5,0.75,1,1.25,1.5,1.75,2,2.5,3,4 > ../results/cui_linub_lam0.01.log
import sys, numpy as np
from multiprocessing import Pool
from scipy.integrate import quad
from scipy.optimize import minimize
import cui_gordon as cg

sig = cg.sig; PI = cg.PI

def mp_moments(gam, c):
    """m1, m2, k = gam*E[nu/(nu+c)], gam*E[nu^2/(nu+c)^2], gam*E[nu/(nu+c)^2] for nu ~ MP(gam) with unit mean.
    The atom at 0 (gam > 1) does not contribute to these integrands. Density of the continuous part:
    sqrt((b-x)(x-a)) / (2 pi gam x) on [a, b], a, b = (1 -+ sqrt(gam))^2 (total mass min(1, 1/gam))."""
    a, b = (1-np.sqrt(gam))**2, (1+np.sqrt(gam))**2
    # substitution x = (a+b)/2 + (b-a)/2 cos t removes the square-root endpoint singularities
    def integ(f):
        def h(t):
            x = 0.5*(a+b) + 0.5*(b-a)*np.cos(t)
            return f(x)*(0.5*(b-a)*np.sin(t))**2/(2*np.pi*gam*x)
        return quad(h, 0, np.pi, limit=200, epsabs=1e-13, epsrel=1e-12)[0]
    m1 = gam*integ(lambda x: x/(x+c)); m2 = gam*integ(lambda x: x*x/(x+c)**2); k = gam*integ(lambda x: x/(x+c)**2)
    return m1, m2, k

def kappas(alpha, c):
    m1, m2, k = mp_moments(1/(2*alpha), c)
    return (m2-m1**2)/m1**2, k/m1**2

def gh2(K):
    x, w = np.polynomial.hermite_e.hermegauss(K); w = w/w.sum()
    X1, X2 = np.meshgrid(x, x, indexing='ij'); W = np.outer(w, w)
    return X1.ravel(), X2.ravel(), W.ravel()

class Sample:
    def __init__(self, N, seed):
        r = np.random.default_rng(seed); self.z1 = r.standard_normal((N, 2)); self.z2 = r.standard_normal((N, 2))
        self.t1, self.t2 = cg.targets(sig*self.z1[:, 0], sig*self.z1[:, 1])
    def base(self, thp, m):
        return sig*(thp*self.z1 + m*self.z2) + PI[None, :]*m

def smoothed(a1, a2, t1, t2, s, nodes):
    """E_Z g(a + s Z, h*) by Gauss-Hermite; a1, a2, t1, t2 broadcastable arrays."""
    X1, X2, W = nodes; out = 0.0
    for x1, x2, w in zip(X1, X2, W):
        out = out + w*cg.g(a1 + s*x1, a2 + s*x2, t1, t2)
    return out

def choose_delta(S, c0, s0, mu, nodes, R=1.2, ng=13, nref=25):
    """per-sample minimiser of E_Z g(c0 + delta + s0 Z) + mu |delta|^2 (grid on [-R,R]^2, then backtracking descent)."""
    t1, t2 = S.t1, S.t2; u = np.linspace(-R, R, ng)
    f = lambda d1, d2: smoothed(c0[:, 0] + d1, c0[:, 1] + d2, t1, t2, s0, nodes) + mu*(d1*d1 + d2*d2)
    best = f(np.zeros(len(t1)), np.zeros(len(t1))); b1 = np.zeros(len(t1)); b2 = np.zeros(len(t1))
    for x in u:
        for y in u:
            v = f(np.full(len(t1), x), np.full(len(t1), y)); ok = v < best
            best = np.where(ok, v, best); b1 = np.where(ok, x, b1); b2 = np.where(ok, y, b2)
    step = np.full(len(t1), 0.25*(u[1]-u[0])); eps = 1e-6
    for _ in range(nref):
        f0 = f(b1, b2); g1 = (f(b1+eps, b2)-f(b1-eps, b2))/(2*eps); g2 = (f(b1, b2+eps)-f(b1, b2-eps))/(2*eps)
        nr = np.sqrt(g1**2 + g2**2) + 1e-300; d1 = b1 - step*g1/nr; d2 = b2 - step*g2/nr; ok = f(d1, d2) < f0
        b1 = np.where(ok, d1, b1); b2 = np.where(ok, d2, b2); step = np.where(ok, 1.2*step, 0.5*step)
    return b1, b2

def ulin(S, alpha, lam, par, nodes_in, nodes_out, NB=None):
    thp, m, lc, s0, lmu = par
    c = np.exp(lc); mu = np.exp(lmu); s0 = abs(s0)
    ks, kq = kappas(alpha, c)
    c0 = S.base(thp, m)
    d1, d2 = choose_delta(S, c0, s0, mu, nodes_in)
    D2 = 0.5*np.mean(d1*d1 + d2*d2); s = np.sqrt(ks*D2); Qw = kq*D2
    gv = smoothed(c0[:, 0] + d1, c0[:, 1] + d2, S.t1, S.t2, s, nodes_out)
    ridge = lam/(2*alpha)*(thp**2 + m**2 + Qw/sig**2)
    val = gv.mean() + ridge
    if NB is None: return val
    # Monte Carlo s.e. over z from NB batches; each batch recomputes D^2, hence s and Q_w, so their fluctuation is included
    vb = []
    for b in np.array_split(np.arange(len(d1)), NB):
        D2b = 0.5*np.mean(d1[b]**2 + d2[b]**2)
        gb = smoothed(c0[b, 0] + d1[b], c0[b, 1] + d2[b], S.t1[b], S.t2[b], np.sqrt(ks*D2b), nodes_out).mean()
        vb.append(gb + lam/(2*alpha)*(thp**2 + m**2 + kq*D2b/sig**2))
    se = np.std(vb, ddof=1)/np.sqrt(NB)
    return val, se, dict(thp=thp, m=m, c=c, s=s, Qw=Qw, D2=D2, s0=s0, mu=mu, loss=gv.mean(), ridge=ridge, ks=ks, kq=kq)

def run(args):
    alpha, lam, Nopt, Neval, starts = args
    nin = gh2(4); nout = gh2(12)
    S = Sample(Nopt, seed=11)
    best = None
    for p0 in starts:
        r = minimize(lambda p: ulin(S, alpha, lam, p, nin, nin), p0, method='Nelder-Mead',
                     options=dict(maxiter=400, xatol=1e-3, fatol=1e-7, initial_simplex=None))
        if best is None or r.fun < best.fun: best = r
    E = Sample(Neval, seed=12)
    val, se, info = ulin(E, alpha, lam, best.x, nin, nout, NB=10)
    return alpha, val, se, info, best.fun

if __name__ == '__main__':
    lam = float(sys.argv[1]); alphas = [float(a) for a in sys.argv[2].split(',')]
    Nopt = int(sys.argv[3]) if len(sys.argv) > 3 else 3000; Neval = int(sys.argv[4]) if len(sys.argv) > 4 else 100000
    # starts: (th', m, log c, s0, log mu); a semantic and a positional start
    starts = [np.array([0.6, 0.0, np.log(0.3), 0.15, np.log(0.01)]), np.array([0.0, 0.25, np.log(0.3), 0.15, np.log(0.01)])]
    print(f'# cui_linub.py lam={lam} sig={sig} om={cg.om} Nopt={Nopt} (seed 11) Neval={Neval} (seed 12, 10 batches); '
          'GH 4x4 inside the optimisation, 12x12 for the reported value')
    print('# U_lin = E g(c + delta + sZ, h*) + ridge: a rigorous upper bound on limsup min L_n for every parameter choice (prop:linub)')
    with Pool(min(len(alphas), 26)) as P:
        for alpha, val, se, info, fopt in P.imap(run, [(a, lam, Nopt, Neval, starts) for a in alphas]):
            print(f'alpha={alpha:5.2f} | U_lin {val:.6f} ({se:.1e}) | th\'={info["thp"]:.3f} m={info["m"]:.3f} c={info["c"]:.4g} '
                  f's={info["s"]:.4f} Qw={info["Qw"]:.4f} D2={info["D2"]:.4f} kap_s={info["ks"]:.3f} kap_Q={info["kq"]:.3f} '
                  f'(s0={info["s0"]:.3f} mu={info["mu"]:.3g}) loss={info["loss"]:.6f} ridge={info["ridge"]:.6f} | opt-sample {fopt:.6f}',
                  flush=True)
