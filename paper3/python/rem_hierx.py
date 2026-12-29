"""Closed-form sup-inf of the shared-X functional of the pure code (notes/paper3_notes.tex, sec:hier, thm:hiercode).

Checks, at alpha = 2:
  (1) the Marchenko-Pastur identity L(z(u)) = A(u) for u <= u_e, with z(u) = 1/(1+u) - 1/(alpha u),
      A(u) = alpha log(1+u) - alpha u/(1+u) - log(alpha u), L(z) = int log(w - z) dmu'(w);
  (2) the root representation sup_{B in [0,1)} K(s;B) = I_q(s), K = alpha I_h(s;B) - D(B);
  (3) the closed-form optimiser (kappa*, B0*, A0*) and the value sqrt(s_q), to compare with results/rem_hier_g*.log;
  (4) at gamma = 1, P(A0*, tau^2, B0*, kappa*) from rem_hier.py is sqrt(s_q) for every tau^2 >= tau2_min and larger below.

Usage: python rem_hierx.py      (log: results/rem_hierx.log)
"""
import numpy as np
from scipy import integrate, optimize

al = 2.0
wm, wp = (1 - al**-.5)**2, (1 + al**-.5)**2
ue = 1 / (np.sqrt(al) - 1)


def mp(w):
    return al * np.sqrt(max((wp - w) * (w - wm), 0.0)) / (2 * np.pi * w)


def L(z):
    return integrate.quad(lambda w: np.log(w - z) * mp(w), wm, wp, limit=400)[0]


def A(u):
    return al * np.log1p(u) - al * u / (1 + u) - np.log(al * u)


def z_of(u):
    return 1 / (1 + u) - 1 / (al * u)


def Iq(s):
    """sup over z < w_- of (L(z) - log(s - z))/2, i.e. eq:Iq with t = 1/(2(s-z))."""
    f = lambda t: .5 * integrate.quad(lambda w: np.log1p(2 * t * (w - s)) * mp(w), wm, wp, limit=400)[0]
    hi = 1 / (2 * (s - wm))
    e = 1e-12 * hi
    r = optimize.minimize_scalar(lambda t: -f(t), bounds=(e, hi - e), method='bounded', options=dict(xatol=1e-14))
    return max(-r.fun, f(hi - e))


def IY(s, B):
    """Lower-tail rate (per n) of |Y|^2/n, Y = sqrt(B) h0 + sqrt(1-B) h1, |h0|^2/n = 1."""
    s2 = 1 - B
    g = lambda t: -(-t * s + t * B / (1 + 2 * t * s2) + .5 * np.log1p(2 * t * s2))
    return -optimize.minimize_scalar(g, bounds=(0, 1e7), method='bounded', options=dict(xatol=1e-13)).fun


def D(B):
    return B / (2 * (1 - B)) + .5 * np.log(1 - B)


def K(s, B):
    return al * IY(s, B) - D(B)


def supK(s):
    Bs = np.linspace(0, 0.98, 99)
    i = int(np.argmax([K(s, b) for b in Bs]))
    r = optimize.minimize_scalar(lambda b: -K(s, b), bounds=(max(0, Bs[i] - .02), min(.995, Bs[i] + .02)),
                                 method='bounded', options=dict(xatol=1e-12))
    return max(-r.fun, K(s, 0.0))


if __name__ == "__main__":
    print(f"# rem_hierx.py alpha={al}  w_-={wm:.6f}  u_e={ue:.6f}  z(u_e)={z_of(ue):.6f}")
    print("(1) MP identity L(z(u)) = A(u), u <= u_e")
    for u in [0.1, 0.5, 1.0, 2.0, ue]:
        print(f"  u={u:.5f}  z={z_of(u):+.6f}  L={L(z_of(u)):.10f}  A={A(u):.10f}  diff={L(z_of(u)) - A(u):.2e}")
    print("(2) root representation: sup_B K(s;B) vs I_q(s)")
    for s in [0.9, 0.6, 0.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1]:
        a, b = supK(s), Iq(s)
        print(f"  s={s:.3f}  sup_B K={a:.10f}  I_q={b:.10f}  diff={a - b:.2e}")
    print("(3) closed-form optimiser")
    opt = {}
    for name, g in [("0.3", 0.3), ("log2", np.log(2)), ("1", 1.0), ("1.5", 1.5)]:
        sq = optimize.brentq(lambda s: Iq(s) - g, wm + 1e-9, 1 - 1e-9, xtol=1e-14)
        x = np.sqrt(sq)
        u = min(ue, 1 / sq - 1)
        z = z_of(u)
        B0 = 1 - al * u * (sq - z)
        kap = x / (al * (sq - z))
        A0 = B0 / (al * kap**2 * (1 - B0)**2)
        cond = "condensed" if u == ue else "window"
        gord = 1 - np.sqrt((1 - np.exp(-2 * g)) / al)
        t2min = ((1 - B0) * np.exp(2 * g) - 1) / (al * kap**2 * (1 - B0)) if B0 > 0 else float('nan')
        opt[name] = (g, x, B0, kap, A0, t2min)
        print(f"  gamma={name:5s} {cond:9s} sqrt(s_q)={x:.6f}  kappa*={kap:.5f}  B0*={B0:.5f}  A0*={A0:.5f}"
              f"  v_gamma^2={1 - np.exp(-2 * g):.5f}  c_min={1 - al * (1 - x)**2:.5f} >= e^(-2g)={np.exp(-2 * g):.5f}"
              f"  Gordon={gord:.6f}  tau2_min={t2min:.5f}")
    print("(4) flat direction in tau^2 at gamma = 1 (P from rem_hier.py)")
    import rem_hier
    g, x, B0, kap, A0, t2min = opt["1"]
    for f in [0.2, 0.6, 1.0, 1.5, 5.0, 15.0]:
        print(f"  tau2 = {f:4.1f} tau2_min = {f * t2min:.5f}   P = {rem_hier.P(A0, f * t2min, B0, kap, g):.8f}   sqrt(s_q) = {x:.8f}")
