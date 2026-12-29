"""Lifted Gordon bounds for the pure random spherical code (Paper III notes, sec:cascade: thm:lifted, prop:liftcode, tab:lifted).

Model of prop:code: k = 1, Q_L = Q_R = 1, f = 0, I_L the sphere, I_R = M = e^{gamma p} uniform codewords, alpha = n/p.
Per unit of n:
  truth      lim V_1/n = sqrt(s_q), where J_q(s_q) = gamma and J_q is the quenched rate (per p) of u^T W u <= s for u uniform
             and W with the Marchenko--Pastur law (W = X^T X, entries of X N(0,1/p)/... normalised so that E u^T W u = 1):
             J_q(s) = sup_{0 <= t < 1/(2(s - w_-))} (1/2) int log(1 + 2t(w - s)) dmu(w)   (condensed regime included).
             Inside the window s > 1 - alpha^{-1/2}, J_q(s) = (alpha/2)(s - 1 - log s) (lem:mp), so sqrt(s_q) = x_FM.
  x_FM       first-moment value sqrt(s_gamma), (alpha/2)(s - 1 - log s) = gamma.
  Gordon     1 - sqrt((1 - e^{-2 gamma})/alpha)   (prop:code (iii) with a = 1).
  lifted-1   sup_kappa psi(kappa, 1), the one-level lifted Gordon bound (thm:lifted with r = 1), computed in closed form:
             psi(kappa,1) = min_r [sqrt r + (r - 1 - log r)/(2 kappa)] + min_x [m(x,kappa) + (C(x) - gamma)_+/(alpha kappa)] + kappa/2,
             m(x,kappa) = min_rho [-sqrt(rho/alpha) x + (rho - 1 - log rho)/(2 alpha kappa)], C(x) = -(1/2) log(1 - x^2).
  lifted-2   (optional, --two) the two-level bound with proportional variances (q, 1) and the code at the innermost level,
             maximised over (kappa_1 <= kappa_2, q) on grids of squared radii (accuracy about 3e-5).

Usage: python rem_lifted.py [--two]
"""
import sys
import numpy as np
from scipy import optimize, integrate

alpha = 2.0
wm, wp = (1 - alpha ** -0.5) ** 2, (1 + alpha ** -0.5) ** 2
mp = lambda w: alpha * np.sqrt(max((wp - w) * (w - wm), 0.0)) / (2 * np.pi * w)
C = lambda x: -0.5 * np.log1p(-x * x)
I1 = lambda r: (r - 1 - np.log(r)) / 2


def Jq(s):
    if s >= 1:
        return 0.0
    tmax = 1 / (2 * (s - wm))
    f = lambda t: 0.5 * integrate.quad(lambda w: np.log1p(2 * t * (w - s)) * mp(w), wm, wp, limit=400)[0]
    r = optimize.minimize_scalar(lambda t: -f(t), bounds=(0, tmax * (1 - 1e-13)), method='bounded', options={'xatol': 1e-14})
    return max(-r.fun, f(tmax * (1 - 1e-13)))


def m_rho(x, k):
    u = (k * x * np.sqrt(alpha) + np.sqrt(k * k * x * x * alpha + 4)) / 2
    rho = u * u
    return -np.sqrt(rho / alpha) * x + I1(rho) / (alpha * k)


def psi1(k, g):
    sr = (-k + np.sqrt(k * k + 4)) / 2
    rpart = sr + I1(sr * sr) / k
    xg = np.sqrt(-np.expm1(-2 * g))
    f = lambda x: m_rho(x, k) + max(C(x) - g, 0.0) / (alpha * k)
    xs = np.linspace(xg, 1 - 1e-12, 4001)
    v = np.array([f(x) for x in xs])
    i = int(np.argmin(v))
    r = optimize.minimize_scalar(f, bounds=(xs[max(i - 1, 0)], xs[min(i + 1, 4000)]), method='bounded', options={'xatol': 1e-14})
    return rpart + min(r.fun, v[i]) + k / 2


def lifted1(g):
    ks = np.geomspace(1e-3, 30, 400)
    v = np.array([psi1(k, g) for k in ks])
    best = (-np.inf, None)
    for i in range(1, len(ks) - 1):          # every local maximum (there can be two branches)
        if v[i] >= v[i - 1] and v[i] >= v[i + 1]:
            r = optimize.minimize_scalar(lambda k: -psi1(k, g), bounds=(ks[i - 1], ks[i + 1]), method='bounded',
                                         options={'xatol': 1e-11})
            if -r.fun > best[0]:
                best = (-r.fun, r.x)
    return best


def lifted2(k1, k2, q, g, Gr=np.geomspace(1e-4, 3e4, 1400), X=np.linspace(0, 1 - 1e-10, 3001)):
    def K(rho, a, s2):
        if a <= 1e-14:
            return I1(rho / s2)
        u = (-s2 + np.sqrt(s2 * s2 + 4 * a * rho)) / (2 * a)
        t = (1 - 1 / u) / (2 * s2)
        return t * rho - t * a * u - 0.5 * np.log(u)
    h = np.min(-np.sqrt(Gr[:, None] / alpha) * X[None, :] + np.maximum(C(X) - g, 0)[None, :] / (alpha * k2), axis=1)
    Kg = np.array([K(Gr, q * r1, 1 - q) for r1 in Gr])
    A = np.min(np.min(h[None, :] + Kg / (alpha * k2), axis=1) + I1(Gr) / (alpha * k1))
    B = np.min(np.min(np.sqrt(Gr)[None, :] + Kg / k2, axis=1) + I1(Gr) / k1)
    return A + B + (k1 * q + k2 * (1 - q)) / 2


if __name__ == '__main__':
    print(f"# rem_lifted.py alpha={alpha}; window edge 1-alpha^(-1/2)={1 - alpha ** -0.5:.5f} for s; pure code")
    print("# gamma  s_FM  in_window  truth  x_FM  Gordon  lifted1  kappa_opt  kappa*=(1-s)/sqrt(s)  truth-lifted1")
    for g in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0):
        sfm = optimize.brentq(lambda s: alpha / 2 * (s - 1 - np.log(s)) - g, 1e-14, 1 - 1e-14, xtol=1e-15)
        inw = sfm > 1 - alpha ** -0.5
        sq = sfm if inw else optimize.brentq(lambda s: Jq(s) - g, wm + 1e-12, 1 - alpha ** -0.5 + 1e-9, xtol=1e-14)
        gor = 1 - np.sqrt(-np.expm1(-2 * g) / alpha)
        l1, kopt = lifted1(g)
        print(f"{g:5.2f}  {sfm:.5f}  {str(inw):5s}  {np.sqrt(sq):.6f}  {np.sqrt(sfm):.6f}  {gor:.6f}  {l1:.6f}  {kopt:.4f}  "
              f"{(1 - sfm) / np.sqrt(sfm):.4f}  {np.sqrt(sq) - l1:+.6f}", flush=True)
    if '--two' in sys.argv:
        for g in (0.1, 1.0):
            best = (-1, None)
            for k1 in np.geomspace(0.05, 10, 16):
                for rr in (1.3, 2, 4, 8, 16):
                    for q in (0.1, 0.3, 0.5, 0.7, 0.9):
                        v = lifted2(k1, min(k1 * rr, 60), q, g)
                        if v > best[0]:
                            best = (v, (k1, min(k1 * rr, 60), q))
            f = lambda w: -lifted2(np.exp(w[0]), np.exp(w[0]) + np.exp(w[1]), 1 / (1 + np.exp(-w[2])), g) if max(w[0], w[1]) < 4.2 else 1e3
            k1, k2, q = best[1]
            res = optimize.minimize(f, [np.log(k1), np.log(k2 - k1), np.log(q / (1 - q))], method='Nelder-Mead',
                                    options={'xatol': 1e-5, 'fatol': 1e-8, 'maxiter': 400})
            print(f"# two levels, gamma={g}: best {-res.fun:.6f} at kappa1={np.exp(res.x[0]):.4f}, "
                  f"kappa2={np.exp(res.x[0]) + np.exp(res.x[1]):.4f}, q={1 / (1 + np.exp(-res.x[2])):.2e} "
                  f"(one level on the same grid: {max(lifted2(k, k, 0.0, g) for k in np.geomspace(0.05, 10, 200)):.6f})", flush=True)
