"""Shared-X cascade functional (r = 1) for the coupled random code of paper3 (prop:hiercoupled).

Model: k = 1, n = alpha p, M = e^{gamma p} i.i.d. pairs (R_i, b_i), R_i uniform on the sphere of radius sqrt(p),
b_i uniform on the sphere of radius beta0 sqrt(n), Phi_i(y) = sqrt(n) |y + b_i|.

After the infimum over the tilt (A0, tau^2) in closed form, the functional is
  inf_A P(B0, kappa) = inf_{c, s>0, c0, c1} [ val + (R_in(c, s^2; B0) + C2(c0, c1)) / kappa
                                              - lam (gamma + D'(B0, c0)) ],   lam = 1/(alpha kappa),
  val = sqrt(c^2 + s^2 + beta0^2 + 2 beta0 (c0 c + c1 s)),
  R_in = (c - sqrt(B0))^2 / (2(1-B0)) + (w/(1-B0) - 1 - log(w/(1-B0)))/2,  w = s^2,
  C2(c0, c1) = -log(1 - c0^2 - c1^2)/2,
  D'(B0, c0) = sup_{0 <= y <= ymax} [ log(1-y)/2 + y/(2(1-B0)) ],  ymax = 1 - exp(-2(gamma - alpha C(c0))),
subject to alpha C(c0) <= gamma, C(c0) = -log(1-c0^2)/2.
The script computes sup_kappa inf_A P at each B0 on a grid, and the overall sup-inf. At B0 = 0 the value must be the
first-moment value x_FM = 0.88181 of results/rem_coupled_limits_g0.1_b0.5.log (alpha = 2, gamma = 0.1, beta0 = 0.5).

The script also computes the limit x_q of prop:remclassq: Lambda_q(x) = inf_r [I_q(r) + J(x, r)] = gamma, with
J(x, r) = alpha C(y), y = (r + beta0^2 - x^2)/(2 beta0 sqrt(r)) (J = 0 for y <= 0), and I_q in closed form
(lem:rootrep: I_q(r) = I(r) in the window, (A(u_e) - log(r - w'_-))/2 below it). With beta0 = 0 it is sqrt(s_q).

Usage: python rem_hiercoupled.py [gamma] [beta0]
  defaults gamma = 0.1, beta0 = 0.5 (log: results/rem_hiercoupled.log);
  python rem_hiercoupled.py 1 0.5 and 1 0 (logs: results/rem_hiercoupled_g1*.log).
"""
import sys
import numpy as np
from scipy import optimize

al = 2.0
gam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
b0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
wm, wp = (1 - al**-.5)**2, (1 + al**-.5)**2
ystar = 1 - al**-.5
ue = 1 / (np.sqrt(al) - 1)


def Iq(r):
    if r <= wm or r >= 1 + al**-.5:
        return np.inf
    if r >= ystar:
        return 0.5 * al * (r - 1 - np.log(r))
    A = al * np.log1p(ue) - al * ue / (1 + ue) - np.log(al * ue)
    return 0.5 * (A - np.log(r - wm))


def Jc(x, r):
    if b0 == 0:
        return 0.0 if x * x >= r else np.inf
    y = (r + b0 * b0 - x * x) / (2 * b0 * np.sqrt(r))
    if y <= 0:
        return 0.0
    if y >= 1:
        return np.inf
    return -0.5 * al * np.log(1 - y * y)


def Lamq(x):
    rs = np.linspace(wm + 1e-9, 1 + al**-.5 - 1e-9, 4001)
    v = np.array([Iq(r) + Jc(x, r) for r in rs])
    i = int(np.argmin(v))
    r = optimize.minimize_scalar(lambda r: Iq(r) + Jc(x, r), bounds=(rs[max(i - 1, 0)], rs[min(i + 1, len(rs) - 1)]),
                                 method='bounded', options=dict(xatol=1e-12))
    return r.fun, r.x


def xq():
    x = optimize.brentq(lambda x: Lamq(x)[0] - gam, 0.05, np.sqrt(1 + b0 * b0) - 1e-6, xtol=1e-12)
    return x, Lamq(x)[1]


c0max = np.sqrt(1 - np.exp(-2 * gam / al))


def Dp(B0, c0):
    room = gam + 0.5 * al * np.log(1 - c0**2)
    if room < 0:
        return -np.inf
    ymax = 1 - np.exp(-2 * room)
    y = min(B0, ymax)
    return 0.5 * np.log(1 - y) + y / (2 * (1 - B0))


def obj(z, B0, ka):
    c, ls, t0, t1 = z
    s = np.exp(ls)
    c0 = c0max * np.tanh(t0) if b0 > 0 else 0.0
    r1 = np.sqrt(1 - c0**2)
    c1 = r1 * np.tanh(t1) if b0 > 0 else 0.0
    w = s * s
    q = 1 - B0
    v2 = c * c + w + b0 * b0 + 2 * b0 * (c0 * c + c1 * s)
    val = np.sqrt(max(v2, 0.0))
    Rin = (c - np.sqrt(B0))**2 / (2 * q) + 0.5 * (w / q - 1 - np.log(w / q))
    C2 = -0.5 * np.log(1 - c0**2 - c1**2) if b0 > 0 else 0.0
    return val + (Rin + C2) / ka - (gam + Dp(B0, c0)) / (al * ka)


def infA(B0, ka):
    best = np.inf
    for st in [(np.sqrt(B0), 0.0, -0.5, -1.0), (0.5, -0.2, -1.0, -2.0), (0.0, -0.4, -0.2, -0.5), (0.8, 0.0, -2.0, -0.5)]:
        r = optimize.minimize(obj, st, args=(B0, ka), method='Nelder-Mead',
                              options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000, maxfev=40000))
        best = min(best, r.fun)
    return best


def supk(B0):
    ks = np.exp(np.linspace(np.log(0.05), np.log(40), 40))
    vals = [infA(B0, k) for k in ks]
    i = int(np.argmax(vals))
    lo, hi = ks[max(i - 1, 0)], ks[min(i + 1, len(ks) - 1)]
    r = optimize.minimize_scalar(lambda lk: -infA(B0, np.exp(lk)), bounds=(np.log(lo), np.log(hi)), method='bounded',
                                 options=dict(xatol=1e-8))
    return -r.fun, np.exp(r.x)


if __name__ == '__main__':
    print(f"# rem_hiercoupled.py alpha={al} gamma={gam} beta0={b0}")
    x, r = xq()
    print(f"# limit x_q of prop:remclassq: {x:.6f}  (optimal radius r = {r:.5f}; window edge y* = {ystar:.5f})")
    print("# B0      sup_kappa inf_A P     argmax kappa")
    res = []
    for B0 in [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        v, k = supk(B0)
        res.append((B0, v, k))
        print(f"{B0:5.2f}   {v:.6f}            {k:.5f}", flush=True)
    B0s, vs, _ = zip(*res)
    j = int(np.argmax(vs))
    print(f"# sup over the B0 grid: {vs[j]:.6f} at B0 = {B0s[j]:.2f}")
    lo, hi = B0s[max(j - 1, 0)], B0s[min(j + 1, len(B0s) - 1)]
    if hi > lo:
        rb = optimize.minimize_scalar(lambda B: -supk(B)[0], bounds=(lo, hi), method='bounded', options=dict(xatol=1e-6))
        print(f"# refined sup over B0 in [{lo:.2f}, {hi:.2f}]: {-rb.fun:.6f} at B0 = {rb.x:.5f}")
    print(f"# difference sup-inf minus x_q: {max(vs[j], -rb.fun if hi > lo else vs[j]) - x:.2e}")
