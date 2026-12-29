"""Shared-X cascade functional for the pure random spherical code (Paper III notes, sec:hier).

k = 1, Q_L = Q_R = 1, f = 0, I_L the sphere (Phi(y) = sqrt(n)|y|), M = e^{gamma p} i.i.d. uniform codewords, alpha = n/p = 2.
One cascade level below the root.  Parameters: tilt path A0 <= A1 (tau2 = A1 - A0), inner-sharing path B0 <= B1 = 1, kappa > 0.
Per-n limit of the shared-X functional P^sh (lem:hiercode):

  P(A0, tau2, B0, kappa) = Jin(B0, kappa) - Jt(A0, tau2, kappa) + kappa/2 (A1 - A0 B0),

  Jin = inf_{c, w>0} [ sqrt(c^2 + w) + ((c - sqrt B0)^2/(2 s2) + (w/s2 - 1 - log(w/s2))/2) / kappa ],   s2 = 1 - B0,
        (inner field Y = sqrt(B0) h0 + sqrt(1-B0) h1, |Y|^2/n = c^2 + w; Jin = 1 if B0 = 1),
  Jt  = sup_{0<=v<=v_g, w>=0} [ sqrt(A0) v/sqrt(alpha) + tau2 kappa v^2/2 + g_b(w) - (C2(v, w) - gamma)_+/(alpha kappa) ],
        v_g = sqrt(1 - e^{-2 gamma}),  C2(v, w) = -(1/2) log(1 - v^2 - w^2),
        g_b(w) = sup_b [ b w/sqrt(alpha) - (b^2/tau2 - 1 - log(b^2/tau2))/(2 alpha kappa) ]  (closed form below).
  (v: cosine of the best codeword with the shared tilt direction g0, fixed at level 0; w: its cosine with the block part
  of the tilt; the component zeta of the block part along g0 has been optimised in closed form, giving tau2 kappa v^2/2.)

Checks and outputs:
  1. One level (A0 = B0 = 0): sup_kappa inf_a P = x_FM (thm:cascade).
  2. Two levels: sup_{kappa, B0} inf_{A0, tau2} P, to be compared with the limit sqrt(s_q) of prop:allcodes
     (results/rem_spectral_a2.log: gamma = 1: sqrt(s_q) = 0.406473, x_FM = 0.398239; gamma = 0.3: both 0.641181).
  3. The reverse order inf_{A0, tau2} sup_{kappa, B0} at the optimiser, as a saddle check (evaluated on the inner argmin).

Usage: python rem_hier.py GAMMA      (tens of minutes)
"""
import sys
import numpy as np
from scipy.optimize import minimize, minimize_scalar

al = 2.0


def Jin(B0, k):
    if B0 >= 1 - 1e-12:
        return 1.0
    s2 = 1 - B0

    def f(x):
        c, lw = x
        w = np.exp(lw)
        return np.sqrt(c * c + w) + ((c - np.sqrt(B0)) ** 2 / (2 * s2) + .5 * (w / s2 - 1 - np.log(w / s2))) / k

    return min((minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-11, fatol=1e-13, maxiter=6000))
                for x0 in ([np.sqrt(B0), np.log(s2)], [0.3 * np.sqrt(B0), np.log(0.3 * s2)])), key=lambda r: r.fun).fun


def gb(w, tau2, k):
    if tau2 <= 0:
        return 0.0
    b = (k * np.sqrt(al) * w * tau2 + np.sqrt(k * k * al * w * w * tau2 ** 2 + 4 * tau2)) / 2
    return b * w / np.sqrt(al) - (b * b / tau2 - 1 - np.log(b * b / tau2)) / (2 * al * k)


def _jt_obj(v, w, A0, tau2, k, gam):
    C2 = -.5 * np.log(np.maximum(1 - v * v - w * w, 1e-300))
    return np.sqrt(A0) * v / np.sqrt(al) + tau2 * k * v * v / 2 + gb(w, tau2, k) - np.maximum(C2 - gam, 0) / (al * k)


def Jt(A0, tau2, k, gam):
    """sup over 0 <= v <= v_g, 0 <= w < sqrt(1 - v^2): vectorised grid, then a bounded local polish."""
    vg = np.sqrt(1 - np.exp(-2 * gam))
    V, S = np.meshgrid(np.linspace(0, vg, 301), np.linspace(0, 1, 801), indexing='ij')
    W = S * np.sqrt(1 - V * V) * (1 - 1e-9)
    val = _jt_obj(V, W, A0, tau2, k, gam)
    i, j = np.unravel_index(np.argmax(val), val.shape)
    v0, s0 = V[i, j], S[i, j]
    f = lambda x: -_jt_obj(min(max(x[0], 0), vg), min(max(x[1], 0), 1) * np.sqrt(1 - min(max(x[0], 0), vg) ** 2) * (1 - 1e-9),
                           A0, tau2, k, gam)
    r = minimize(f, [v0, s0], method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=2000))
    return max(-r.fun, val[i, j])


def P(A0, tau2, B0, k, gam):
    return Jin(B0, k) - Jt(A0, tau2, k, gam) + k / 2 * (A0 + tau2 - A0 * B0)


def inf_A(k, B0, gam):
    f = lambda x: P(x[0] ** 2, x[1] ** 2, B0, k, gam)
    grid = sorted((f([a, t]), a, t) for a in np.sqrt([0, .02, .05, .1, .2, .4, .8, 1.6]) for t in np.sqrt([.05, .2, .5, 1, 2, 4]))
    r = min((minimize(f, [a, t], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-11, maxiter=4000))
             for _, a, t in grid[:3]), key=lambda r: r.fun)
    return r.fun, r.x ** 2


if __name__ == "__main__":
    gam = float(sys.argv[1])
    print(f"# rem_hier.py alpha={al} gamma={gam}")
    one = max((minimize_scalar(lambda a: P(0, a, 0, k, gam), bounds=(0, 8), method='bounded').fun, k)
              for k in np.linspace(0.2, 4.0, 39))
    r1 = minimize_scalar(lambda k: -minimize_scalar(lambda a: P(0, a, 0, k, gam), bounds=(0, 8), method='bounded').fun,
                         bounds=(max(0.1, one[1] - 0.2), one[1] + 0.2), method='bounded', options=dict(xatol=1e-6))
    print(f"one level (A0=B0=0): sup_kappa inf_a P = {-r1.fun:.6f} at kappa = {r1.x:.5f}", flush=True)
    ks = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5] if gam > 0.5 else [0.3, 0.5, 0.8, 1.2]
    grid = max((inf_A(k, B0, gam)[0], k, B0) for k in ks for B0 in (0.2, 0.4, 0.6, 0.7))
    print(f"two levels, grid: {grid[0]:.6f} at kappa = {grid[1]}, B0 = {grid[2]}", flush=True)
    obj = lambda x: 1e3 if not (0 < x[1] < 0.99 and x[0] > 0.1) else -inf_A(x[0], x[1], gam)[0]
    r = minimize(obj, [grid[1], grid[2]], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-9))
    k_, B0_ = r.x
    v, (A0_, tau2_) = inf_A(k_, B0_, gam)
    print(f"two levels: sup_(kappa,B0) inf_(A0,tau2) P = {v:.6f} at kappa = {k_:.5f}, B0 = {B0_:.5f}; "
          f"inner argmin A0 = {A0_:.5f}, A1 = {A0_ + tau2_:.5f}", flush=True)
    rr = minimize(lambda x: -P(A0_, tau2_, x[1], x[0], gam) if (0 < x[1] < 0.99 and x[0] > 0.1) else 1e3, [k_, B0_],
                  method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-10))
    print(f"saddle check: sup_(kappa,B0) P at that (A0,A1) = {-rr.fun:.6f} at kappa = {rr.x[0]:.5f}, B0 = {rr.x[1]:.5f}")
