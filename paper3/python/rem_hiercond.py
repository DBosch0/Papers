"""Edge conditioning for the pure code (notes/paper3_notes.tex, sec:hier, prop:rootcond and thm:twophase), alpha = 2.

(1) The condensed fraction m of a near-minimal codeword along the bottom eigenvector of W' (tilted measure of lem:qradial at
    t_e = 1/(2(s_q - w_-))), and m_L = w_- m / s_q, compared with B0* and A0* of thm:hiersupinf (results/rem_hierx.log).
(2) The two-phase formula: f(m) = -log(1-m)/2 + I(y(m)), y(m) = (s - w_- m)/(1-m), I(y) = alpha/2 (y - 1 - log y);
    min over y(m) >= 1 - alpha^{-1/2} equals I_q(s); f is non-decreasing; the unconstrained minimum is the annealed rate (m = 0).

Usage: python rem_hiercond.py      (log: results/rem_hiercond.log)
"""
import numpy as np
from scipy import integrate
import rem_hierx as hx

al, wm, mp = hx.al, hx.wm, hx.mp
ys = 1 - al**-.5


def cond_fraction(s):
    te = 1 / (2 * (s - wm))
    N0 = integrate.quad(lambda w: mp(w) / (1 + 2 * te * (w - s)), wm, hx.wp, limit=400)[0]
    N1 = integrate.quad(lambda w: w * mp(w) / (1 + 2 * te * (w - s)), wm, hx.wp, limit=400)[0]
    Y = (N1 - s * N0) / (s - wm)
    return Y / (Y + N0), N0


def f(m, s):
    y = (s - wm * m) / (1 - m)
    return -.5 * np.log(1 - m) + (al / 2) * (y - 1 - np.log(y)), y


if __name__ == "__main__":
    print(f"# rem_hiercond.py alpha={al}  w_-={wm:.6f}  window edge y*={ys:.6f}")
    print("(1) condensed fractions vs the cascade root")
    for name, x, B0, A0 in [("log2", 0.482204, 0.29151, 0.10755), ("1", 0.406472, 0.61646, 0.32008),
                            ("1.5", 0.339129, 0.85890, 0.64067)]:
        s = x * x
        m, N0 = cond_fraction(s)
        print(f"  gamma={name:4s} m={m:.6f} (B0*={B0})  m_L=w_- m/s={wm * m / s:.6f} (A0*={A0})  1-N0={1 - N0:.6f}")
    print("(2) two-phase formula")
    for s in [0.6, 0.4, 0.3, 0.25, 0.2, 0.16522, 0.115008, 0.1]:
        mg = np.linspace(0, 0.999, 20000)
        vals = np.array([f(m, s) for m in mg])
        feas = vals[:, 1] >= ys - 1e-12
        cmin = vals[feas, 0].min()
        mono = bool(np.all(np.diff(vals[:, 0]) >= -1e-12))
        print(f"  s={s:.6f}  constrained min f={cmin:.8f}  I_q={hx.Iq(s):.8f}  annealed f(0)={vals[0, 0]:.8f}  f non-decreasing: {mono}")
