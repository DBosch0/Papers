"""Local-minimum first moment for the hypercube (notes/paper3_notes.tex, sec:spectral, thm:cubelm).

V_1^2/n^2 = min_sigma |X sigma|^2/n over sigma in {-1,1}^p, X n x p with N(0,1/p) entries, n = alpha p.
The minimiser is a local minimum under single flips. Planting sigma = 1, v = X1 ~ N(0,I_n), |v|^2 = r n, the local fields are
h_j = r alpha + sqrt(r alpha) (g_j - gbar), g standard Gaussian, and a local minimum needs h_j <= |X_j|^2 = alpha + o(1) for all j, i.e.
max_j (g_j - gbar) <= t0(r) = sqrt(alpha/r)(1-r). The rate of that event is
   c(t) = inf_a sup_{lam>=0} [lam a - lam^2/2 - log Phi(t + a - lam)]          (Chernoff form, used in the proof)
        = inf KL(nu|N(0,1)) over nu supported in (-inf, t + mean(nu)]           (KL form, cross-check).
Bound: liminf V_1/n >= sqrt(s_lm), s_lm = sup{s : inf_{r<=s} [I(r) + c(t0(r))] > log 2}, I(r) = alpha/2 (r - 1 - log r).
Also prints s_gamma (first moment), s_q (spectral, rem_hierx.Iq), and a sanity check: simulated annealing at p = 100, 200, 400 and
exact enumeration at p = 16, 20, 24 (upper estimates of the finite-p minimum; they must lie above the bound in the limit).

Usage: python rem_cube.py      (log: results/rem_cube.log; about 15 minutes)
"""
import itertools
import numpy as np
from scipy import optimize, stats
from scipy.special import log_ndtr
import rem_hierx as hx


def c_chernoff(t):
    def R(a):
        f = lambda lam: -(lam * a - lam * lam / 2 - log_ndtr(t + a - lam))
        r = optimize.minimize_scalar(f, bounds=(0, 50), method='bounded', options=dict(xatol=1e-12))
        return max(-r.fun, -f(0.0))
    r = optimize.minimize_scalar(R, bounds=(-6, 6), method='bounded', options=dict(xatol=1e-12))
    return r.fun


def c_kl(t):
    mills = lambda z: np.exp(stats.norm.logpdf(z) - log_ndtr(z))
    def kl_b(b):
        tgt = b - t
        lam = optimize.brentq(lambda l: l - mills(b - l) - tgt, -60, b + max(60, 20 / t))
        return lam * tgt - (lam * lam / 2 + log_ndtr(b - lam))
    return optimize.minimize_scalar(kl_b, bounds=(t - 8, t + 8), method='bounded', options=dict(xatol=1e-12)).fun


def bound(al):
    I = lambda r: al / 2 * (r - 1 - np.log(r))
    t0 = lambda r: np.sqrt(al / r) * (1 - r)
    rs = np.linspace(1e-3, 0.999, 1999)
    F = np.array([I(r) + c_chernoff(t0(r)) for r in rs])
    Fmin = np.minimum.accumulate(F)              # inf over r <= s
    k = int(np.argmax(Fmin <= np.log(2)))
    s_lm = optimize.brentq(lambda s: I(s) + c_chernoff(t0(s)) - np.log(2), rs[k - 1], rs[k]) if F[k] <= np.log(2) else rs[k]
    sg = optimize.brentq(lambda s: I(s) - np.log(2), 1e-9, 1)
    return sg, s_lm, t0(sg)


def sa(G, rng, sweeps):
    p = G.shape[0]; s = rng.choice([-1., 1.], p); h = G @ s; E = s @ h; d = np.diag(G).copy(); best = E
    for T in np.geomspace(2.0, 0.005, sweeps) * np.mean(d):
        for i in rng.permutation(p):
            dE = -4 * s[i] * h[i] + 4 * d[i]
            if dE <= 0 or rng.random() < np.exp(-dE / T):
                h -= 2 * s[i] * G[:, i]; s[i] = -s[i]; E += dE
        best = min(best, E)
    while True:
        dE = -4 * s * h + 4 * d; i = int(np.argmin(dE))
        if dE[i] >= -1e-12: break
        h -= 2 * s[i] * G[:, i]; s[i] = -s[i]; E += dE[i]
    return min(best, E)


if __name__ == "__main__":
    print("# rem_cube.py")
    print("(1) rate c(t): Chernoff form vs KL form")
    for t in (0.5, 1.0, 1.5, 2.0, 3.0):
        print(f"    t={t}: chernoff={c_chernoff(t):.8f}  kl={c_kl(t):.8f}")
    print("(2) bounds for the hypercube (gamma = log 2)")
    for al in (1.3, 2.0, 4.0):
        hx.al = al; hx.wm, hx.wp = (1 - al**-.5)**2, (1 + al**-.5)**2
        sg, slm, t = bound(al)
        ys = 1 - al**-.5
        sq = sg if sg >= ys else optimize.brentq(lambda s: hx.Iq(s) - np.log(2), hx.wm + 1e-6, ys)
        print(f"    alpha={al}: y*={ys:.5f}  sqrt s_gamma={np.sqrt(sg):.5f}  sqrt s_q={np.sqrt(sq):.5f}  local-min bound sqrt s_lm={np.sqrt(slm):.5f}"
              f"  (c(t0(s_gamma))={c_chernoff(t):.5f})", flush=True)
    print("(3) sanity check at alpha=2: finite-p minima (upper estimates), mean +- s.e.")
    al = 2.0; rng = np.random.default_rng(2)
    allpm = lambda k: np.array(list(itertools.product([-1., 1.], repeat=k)))
    for p in (16, 20, 24):
        a = p // 2; A = allpm(a); B = allpm(p - a); B = B[B[:, 0] > 0]; out = []
        for _ in range(20 if p < 24 else 8):
            n = int(al * p); X = rng.standard_normal((n, p)) / np.sqrt(p)
            XA = A @ X[:, :a].T; XB = B @ X[:, a:].T; nA = (XA**2).sum(1); nB = (XB**2).sum(1); best = np.inf
            for c in range(0, len(XA), 1024):
                best = min(best, (nA[c:c + 1024, None] + nB[None, :] + 2 * XA[c:c + 1024] @ XB.T).min())
            out.append(np.sqrt(best / n))
        print(f"    exact enumeration p={p} ({len(out)} seeds): {np.mean(out):.4f} +- {np.std(out)/np.sqrt(len(out)):.4f}", flush=True)
    rng = np.random.default_rng(1)
    for p in (100, 200, 400):
        vals = []
        for _ in range(4):
            n = int(al * p); X = rng.standard_normal((n, p)) / np.sqrt(p); G = X.T @ X
            vals.append(np.sqrt(min(sa(G, rng, 400) for _ in range(2)) / n))
        print(f"    simulated annealing p={p} (4 seeds): {np.mean(vals):.5f} +- {np.std(vals)/np.sqrt(4):.5f}", flush=True)
