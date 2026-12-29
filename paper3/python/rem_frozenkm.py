"""The frozen shared-X functional of the Ising perceptron is the Krauth--Mezard entropy (paper3.tex, prop:frozenkm, rem:perceptron).

G(B0,a,t) = -E log Phi(-sqrt(B0/(1-B0)) z) - (1/alpha) E_z0 log E_z1 exp(sqrt(alpha)|sqrt(a) z0 + sqrt(t) z1|) + (a(1-B0)+t)/2.
prop:frozenkm: G is decreasing in t, with limit G_inf(B0,a) = -E log Phi(...) - (1/alpha)[E log 2cosh(sqrt(alpha a) z) - alpha a (1-B0)/2];
hence inf_{a,t} G = -s_alpha(B0)/alpha with the replica-symmetric (Gardner) entropy
   s_alpha(q) = sup_{qh>=0} [E log 2cosh(sqrt(qh) z) - qh(1-q)/2] + alpha E log Phi(sqrt(q/(1-q)) z).
Checks: (1) monotonicity in t and the identity inf_a G_inf = -s/alpha at sample points, against a direct minimisation of G;
(2) the critical points of s_alpha on a grid of q for several alpha (unique interior minimum);
(3) the threshold alpha with min_q s_alpha(q) = 0 (Krauth--Mezard), the RS fixed point there, and the RS equation q = E tanh^2(sqrt(qh) z).
Usage: python rem_frozenkm.py   (log: results/rem_frozenkm.log; a few minutes)
"""
import numpy as np
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar, minimize, brentq

xg, wg = np.polynomial.hermite_e.hermegauss(301)
wg = wg / wg.sum()
logcosh = lambda x: np.abs(x) + np.log1p(np.exp(-2 * np.abs(x))) - np.log(2)
E = lambda v: float(np.sum(wg * v))


def G(B0, a, t, al):
    e1 = -E(log_ndtr(-np.sqrt(B0 / (1 - B0)) * xg))
    m, s, h = np.sqrt(al), np.sqrt(t), np.sqrt(a) * xg
    L = m * m * s * s / 2 + np.logaddexp(m * h + log_ndtr(h / s + m * s), -m * h + log_ndtr(-h / s + m * s))
    return e1 - E(L) / al + (a * (1 - B0) + t) / 2


def Ginf(B0, a, al):
    return -E(log_ndtr(-np.sqrt(B0 / (1 - B0)) * xg)) - (E(np.log(2) + logcosh(np.sqrt(al * a) * xg)) - al * a * (1 - B0) / 2) / al


def ent(q):
    """sup_{qh>=0} [E log 2cosh(sqrt(qh) z) - qh(1-q)/2] and its maximiser."""
    f = lambda u: -(np.log(2) + E(logcosh(np.sqrt(u) * xg)) - u * (1 - q) / 2)
    hi = 50.0 / (1 - q) ** 2
    r = minimize_scalar(f, bounds=(0, hi), method='bounded', options={'xatol': 1e-12})
    return -r.fun, r.x


def s(q, al):
    return ent(q)[0] + al * E(log_ndtr(np.sqrt(q / (1 - q)) * xg))


def min_s(al):
    qs = np.linspace(0.01, 0.95, 95)
    v = np.array([s(q, al) for q in qs])
    i = int(np.argmin(v))
    r = minimize_scalar(lambda q: s(q, al), bounds=(qs[max(i - 1, 0)], qs[min(i + 1, 94)]), method='bounded', options={'xatol': 1e-12})
    return r.fun, r.x


if __name__ == '__main__':
    print('(1) monotonicity in t and inf_{a,t} G = -s/alpha')
    for al, B0, a in [(0.83, 0.56, 0.5), (0.9, 0.3, 2.0), (0.7, 0.8, 0.1)]:
        ts = [0.1, 1, 10, 100, 1e4]
        print(f'  alpha={al} B0={B0} a={a}: G(t) =', ' '.join(f'{G(B0, a, t, al):.8f}' for t in ts), f' G_inf={Ginf(B0, a, al):.8f}')
    for al, B0 in [(0.83, 0.56), (0.9, 0.3), (0.7, 0.8)]:
        ra = minimize_scalar(lambda a: Ginf(B0, a, al), bounds=(0, 50), method='bounded', options={'xatol': 1e-12})
        direct = min((minimize(lambda v: G(B0, v[0] ** 2, v[1] ** 2, al), [x0, 30.0], method='Nelder-Mead',
                               options={'xatol': 1e-10, 'fatol': 1e-13, 'maxiter': 6000}) for x0 in [0.3, 1, 2]), key=lambda r: r.fun).fun
        print(f'  alpha={al} B0={B0}: inf_a G_inf={ra.fun:.9f}  -s/alpha={-s(B0, al) / al:.9f}  direct inf_(a,t<=900) G={direct:.9f}')
    print('(2) critical points of s_alpha on q in [0.005,0.995] (sign changes of the finite-difference derivative)')
    qs = np.linspace(0.005, 0.995, 397)
    for al in [0.6, 0.8, 0.8330786, 0.86, 1.0, 1.2]:
        v = np.array([s(q, al) for q in qs])
        d = np.diff(v)
        idx = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
        crit = [(qs[i + 1], v[i + 1], 'min' if d[i] < 0 else 'max') for i in idx]
        print(f'  alpha={al}: s(0.005)={v[0]:+.6f} s(0.995)={v[-1]:+.4f}  critical points:', ', '.join(f'q={c[0]:.4f} ({c[2]}, s={c[1]:+.6f})' for c in crit))
    print('(3) threshold: min_q s_alpha(q) = 0')
    ac = brentq(lambda al: min_s(al)[0], 0.75, 0.95, xtol=1e-10)
    val, qstar = min_s(ac)
    _, qh = ent(qstar)
    print(f'  alpha_c = {ac:.9f}, q* = {qstar:.7f}, qhat* = {qh:.7f}, min s = {val:.2e}')
    print(f'  RS equation: q* - E tanh^2(sqrt(qhat*) z) = {qstar - E(np.tanh(np.sqrt(qh) * xg) ** 2):.2e}')
    print('  compare: threshold of the frozen functional in results/rem_cubelift.log: 0.8330786 at B0* = 0.56395; Krauth-Mezard 0.83308')
