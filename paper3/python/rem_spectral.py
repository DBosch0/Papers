"""Conditioning on the spectrum (Paper III notes, sec:spectral: prop:allcodes, rem:spectralparisi).

k = 1, Q_L = Q_R = 1, f = 0, I_L the sphere, alpha = n/p = 2.  W' = X^T X / alpha has limiting law mu' (Marchenko--Pastur,
support [w'_-, w'_+] = [(1 - alpha^{-1/2})^2, (1 + alpha^{-1/2})^2], mean 1), and |XR|^2/n = u^T W' u for u = R/sqrt(p).
  I_q(m)  quenched rate (per p) of u^T W' u ~ m for u uniform, given the spectrum (lem:qradial):
          sup over t in T(m) of (1/2) int log(1 + 2t(w - m)) dmu'(w), T(m) = [0, 1/(2(m - w'_-))) for m < 1,
          (-1/(2(w'_+ - m)), 0] for m > 1.
  s_q     I_q(s_q) = gamma: lim V_1/n = sqrt(s_q) for every spherical code (lower bound) and almost every random code
          (prop:allcodes).  x_FM = sqrt(s_gamma) with (alpha/2)(s - 1 - log s) = gamma.
  pair    R_q(s,q) = inf { I_q(m+) + I_q(m-) : (1+q) m+ + (1-q) m- = 2s }.  By lem:ranktwo (paper3.tex) the quenched
          two-point rate is at most R_q (a lower bound on the pair probability, proved in every regime); this is the
          direction the hypercube check needs.  (Earlier versions assumed equality.)
  check   E(q) = ent(q) + R_q(s,q) - 2 I_q(s) at s = s_q + 1e-3, with ent = C(q) = -(1/2)log(1-q^2) (random code: must be
          >= 0 up to grid error, by the exact identity E_code[pairs] = M^2 q^2) and ent = I_bin(q) (hypercube, gamma = log 2).
  Gordon  for the hypercube: 1 - sqrt(2/(pi alpha)).

Usage: python rem_spectral.py    (about a minute)
"""
import numpy as np
from scipy import optimize, integrate

alpha = 2.0
wm, wp = (1 - alpha ** -0.5) ** 2, (1 + alpha ** -0.5) ** 2
mp = lambda w: alpha * np.sqrt(max((wp - w) * (w - wm), 0.0)) / (2 * np.pi * w)
C = lambda q: -0.5 * np.log1p(-q * q)
Ibin = lambda q: 0.5 * ((1 + q) * np.log1p(q) + (1 - q) * np.log1p(-q))


def Iq(m):
    if m <= wm or m >= wp:
        return np.inf
    if abs(m - 1) < 1e-12:
        return 0.0
    f = lambda t: 0.5 * integrate.quad(lambda w: np.log1p(2 * t * (w - m)) * mp(w), wm, wp, limit=200)[0]
    lo, hi = (0.0, 1 / (2 * (m - wm))) if m < 1 else (-1 / (2 * (wp - m)), 0.0)
    e = 1e-12 * (hi - lo)
    r = optimize.minimize_scalar(lambda t: -f(t), bounds=(lo + e, hi - e), method='bounded', options={'xatol': 1e-13})
    edge = f(hi - e) if m < 1 else f(lo + e)
    return max(-r.fun, edge)


ms = np.linspace(wm + 1e-5, wp - 1e-5, 3000)
Is = np.array([Iq(m) for m in ms])
If = lambda m: np.interp(m, ms, Is, left=np.inf, right=np.inf)
mgrid = np.linspace(wm + 1e-5, wp - 1e-5, 40000)


def Rq(s, q):
    mm = (2 * s - (1 + q) * mgrid) / (1 - q)
    return (If(mgrid) + If(mm)).min()


print(f"# rem_spectral.py alpha={alpha}; w'_- = {wm:.5f}, w'_+ = {wp:.5f}, window edge 1-alpha^(-1/2) = {1 - alpha ** -0.5:.5f}")
qs = np.linspace(0.01, 0.99, 99)
for g in (0.3, 1.0, np.log(2)):
    sq = optimize.brentq(lambda s: If(s) - g, wm + 2e-4, 0.999)
    sfm = optimize.brentq(lambda s: alpha / 2 * (s - 1 - np.log(s)) - g, 1e-12, 1 - 1e-12)
    s = sq + 1e-3
    ec = np.array([C(q) + Rq(s, q) - 2 * If(s) for q in qs])
    eb = np.array([Ibin(q) + Rq(s, q) - 2 * If(s) for q in qs])
    print(f"gamma={g:.4f}  s_q={sq:.6f}  sqrt(s_q)={np.sqrt(sq):.6f}  x_FM={np.sqrt(sfm):.6f}  "
          f"in_window={sfm > 1 - alpha ** -0.5}")
    print(f"   random code: min_q E = {ec.min():+.2e} at q={qs[ec.argmin()]:.2f};  max over q<=0.6 of |E| = {np.abs(ec[qs <= 0.6]).max():.2e}")
    if abs(g - np.log(2)) < 1e-12:
        print(f"   hypercube:   min_q E = {eb.min():+.4f} at q={qs[eb.argmin()]:.2f}")
print(f"# hypercube, gamma = log 2: Gordon 1 - sqrt(2/(pi alpha)) = {1 - np.sqrt(2 / (np.pi * alpha)):.6f}")
