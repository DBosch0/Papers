"""The one-level shared-X formula for the margin-0 Ising perceptron beyond capacity (paper3.tex, prop:percval, rem:percrs).

S(alpha) = sup_{B0 in [0,1)} sup_{kappa>0} min_{x>=0} [ x + (I_B0(x^2) - e1(B0) - s_alpha(B0)/alpha) / kappa ],
where
  I_B0(u) = sup_{w>=0} [ -w u - Lam_B0(-w) ]  (u <= 1/2),  Lam_B0(theta) = E_z0 log E_z1 exp(theta (sqrt(B0) z0 + sqrt(1-B0) z1)_+^2),
  e1(B0)  = -E log Phi(-sqrt(B0/(1-B0)) z)  (= I_B0(0)),
  s_alpha = replica-symmetric (Gardner) entropy (rem_frozenkm.py).
Also: the "root" form x_root(B0) = the x with I_B0(x^2) = e1(B0) + s_alpha(B0)/alpha (inf-sup), the first-moment value (B0 = 0),
and the one-level lifted bound with X redrawn (rem_cubelift.py, section 3), which is a proved lower bound.
Usage: python rem_percrs.py   (log: results/rem_percrs.log)
"""
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar, brentq
from scipy.interpolate import CubicSpline
from rem_frozenkm import ent, xg, wg

LOG2 = np.log(2)


def Lam(w, B0):
    """Lam_B0(-w), w >= 0."""
    v = 1 - B0
    mu = np.sqrt(B0) * xg
    c = 1 + 2 * w * v
    t1 = log_ndtr(-mu / np.sqrt(v))
    t2 = -0.5 * np.log(c) - w * mu ** 2 / c + log_ndtr(mu / np.sqrt(v * c))
    return float(np.sum(wg * np.logaddexp(t1, t2)))


def e1(B0):
    return -float(np.sum(wg * log_ndtr(-np.sqrt(B0 / (1 - B0)) * xg)))


def I(u, B0):
    if u >= 0.5:
        return 0.0
    f = lambda om: np.exp(om) * u + Lam(np.exp(om), B0)
    r = minimize_scalar(f, bounds=(-25, 40), method='bounded', options={'xatol': 1e-11})
    return max(-r.fun, 0.0)


def s_alpha(q, al):
    return ent(q)[0] + al * float(np.sum(wg * log_ndtr(np.sqrt(q / (1 - q)) * xg)))


class Rate:
    def __init__(self, B0):
        self.B0 = B0
        self.xs = np.linspace(0, np.sqrt(0.5), 401)
        self.Is = np.array([e1(B0)] + [I(x * x, B0) for x in self.xs[1:]])
        self.sp = CubicSpline(self.xs, self.Is)

    def val(self, kappa, C):
        """min_x [x + (I(x^2) + C)/kappa]"""
        g = self.xs + (self.Is + C) / kappa
        i = int(np.argmin(g))
        lo, hi = self.xs[max(i - 1, 0)], self.xs[min(i + 1, len(self.xs) - 1)]
        r = minimize_scalar(lambda x: x + (self.sp(x) + C) / kappa, bounds=(lo, hi), method='bounded', options={'xatol': 1e-12})
        return min(r.fun, g[i])

    def root(self, C):
        """smallest x with I(x^2) + C <= 0 (inf_x sup_kappa)"""
        if self.Is[0] + C <= 0:
            return 0.0
        if self.Is[-1] + C > 0:
            return np.nan
        j = int(np.argmax(self.Is + C <= 0))
        return brentq(lambda x: self.sp(x) + C, self.xs[j - 1], self.xs[j], xtol=1e-13)


def supkappa(R, C):
    r = minimize_scalar(lambda lk: -R.val(np.exp(lk), C), bounds=(-6, 12), method='bounded', options={'xatol': 1e-10})
    return -r.fun, np.exp(r.x)


rates = {}


def S_of_B0(B0, al):
    if B0 not in rates:
        rates[B0] = Rate(B0)
    R = rates[B0]
    C = -s_alpha(B0, al) / al - R.Is[0] if B0 > 0 else -LOG2 / al
    v, k = supkappa(R, C)
    return v, k, R.root(C)


if __name__ == '__main__':
    print('check: B0=0 rate vs closed form log(1/2+1/2(1+2w)^(-1/2)):', Lam(0.7, 0.0), np.log(0.5 + 0.5 / np.sqrt(2.4)))
    print('check: I_B0(0) = e1(B0):', [(b, round(I(1e-10, b), 6), round(e1(b), 6)) for b in (0.3, 0.6)])
    B0grid = np.round(np.arange(0.0, 0.951, 0.05), 3)
    print('alpha  S(alpha)  B0*  kappa*  x_root(B0*)  firstmoment(B0=0)  min_q s_alpha')
    for al in [0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0]:
        vals = [(S_of_B0(b, al), b) for b in B0grid]
        (v, k, xr), b = max(vals, key=lambda t: t[0][0])
        # refine B0
        lo, hi = max(b - 0.05, 0.0), min(b + 0.05, 0.95)
        rr = minimize_scalar(lambda bb: -S_of_B0(float(bb), al)[0], bounds=(lo, hi), method='bounded', options={'xatol': 1e-6})
        if -rr.fun > v:
            b = float(rr.x); v, k, xr = S_of_B0(b, al)
        fm = vals[0][0][0]
        ms = min(s_alpha(q, al) for q in np.linspace(0.01, 0.98, 98))
        print(f'{al:5.2f}  {v:.6f}  {b:.4f}  {k:9.4f}  {xr:.6f}  {fm:.6f}  {ms:+.5f}', flush=True)
    print('B0 -> 1: S at fixed B0 (supremum over kappa) decreases towards B0 = 1')
    for al in [1.5, 3.0]:
        print(f'  alpha={al}:', ' '.join(f'B0={b}: {S_of_B0(b, al)[0]:.6f}' for b in [0.8, 0.9, 0.95, 0.98, 0.99, 0.995]), flush=True)
    print('one-level lifted lower bound with X redrawn (proved, lem:lifted1), sup over kappa')
    import rem_cubelift as rc
    for al in [1.25, 1.5, 2.0, 3.0]:
        ks = np.exp(np.linspace(-3, 6, 91)); v = [rc.lifted_pos(k, al) for k in ks]; i = int(np.argmax(v))
        r = minimize_scalar(lambda lk: -rc.lifted_pos(np.exp(lk), al), bounds=(np.log(ks[max(i - 1, 0)]), np.log(ks[min(i + 1, 90)])), method='bounded', options={'xatol': 1e-9})
        print(f'  alpha={al:.2f} lifted={max(-r.fun, v[i]):.6f} kappa*={np.exp(r.x):.4f}', flush=True)
