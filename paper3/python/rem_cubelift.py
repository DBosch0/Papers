"""Lifted Gordon bound, zero-temperature 1RSB and the shared-X functional for Ising outer sets (paper3.tex, sec:cube, sec:hier).

Setting: I_R = {-1,1}^p, k = 1, Q_L = Q_R = 1, n = alpha p, X with N(0,1/p) entries. Two inner problems:
  'sq'  : I_L = sphere,           V_1/n = min_sigma |X sigma|/sqrt(n)        (the hypercube problem, prob:cube; Stojnic's
                                                                           negative Hopfield form, value_Stojnic = sqrt(alpha) * ours)
  'pos' : I_L = sphere ∩ {L >= 0}, V_1/n = min_sigma |(X sigma)_+|/sqrt(n)  (Ising perceptron, margin 0, rem:secmomfail(c);
                                                                           V_1 = 0 iff a solution exists)

(1) One-level lifted Gordon bound (notes, thm:lifted, r = 1, q_1 = 1). g and h enter V_0 additively and independently, so
       lifted(kappa) = min_x [x + I_l(x^2)/kappa] - (log 2 + log Phi(kappa sqrt(alpha))) / (alpha kappa),
    with I_l the Cramer rate of (1/n) sum l(h_i), l(y) = y^2 or y_+^2. sup_kappa lifted(kappa) <= liminf E V_1/n (rigorous, given
    thm:lifted; the inner sphere is handled by a net as in cor:hiersign).
(2) Zero-temperature 1RSB (q0 = 0) replica functional for min |X sigma|^2/n:
       Phi = -Qh chi/2 + (log 2 + log Phi(mu sqrt(Qh)))/mu - alpha/(2 mu) log(1 + 2 mu/(1+2 chi)),  e = -Phi/alpha,
    stationary in (Qh, chi), maximised over mu. Checked: sqrt(e_1RSB) = sup lifted, with mu = kappa/(2 sqrt e).
    RS (q -> 1) gives Gordon's 1 - sqrt(2/(pi alpha)); chi -> 0 gives the first moment.
(3) Perceptron: the lifted bound only gives the first-moment capacity alpha_c <= 1.
(4) Shared-X functional P^sh_1 (thm:hierid, r = 1) with a root (A0, B0), frozen limit kappa -> infinity:
       kappa P -> G = -E log Phi(-sqrt(B0/(1-B0)) z) - (1/alpha) E_z0 log E_z1 exp(sqrt(alpha)|sqrt(a) z0 + sqrt(t) z1|) + (a(1-B0)+t)/2,
    (a = kappa^2 A0, t = kappa^2 tau^2). The threshold alpha where sup_B0 inf_{a,t} G = 0 is the Krauth--Mezard capacity.

Usage: python rem_cubelift.py      (log: results/rem_cubelift.log; a few minutes)
"""
import numpy as np
from scipy.stats import norm
from scipy.special import log_ndtr
from scipy.optimize import minimize_scalar, minimize, brentq

LOG2 = np.log(2)
xg, wg = np.polynomial.hermite_e.hermegauss(161)
wg = wg / wg.sum()


# ---------- (1) lifted bound, hypercube ----------
def inner_sq(k):
    x = (-k + np.sqrt(k * k + 4)) / 2          # stationary point of x + (x^2 - 1 - 2 log x)/(2k)
    return x + (x * x - 1 - 2 * np.log(x)) / (2 * k)


def lifted_sq(k, a):
    return inner_sq(k) - (LOG2 + norm.logcdf(k * np.sqrt(a))) / (a * k)


def best_lifted_sq(a):
    r = minimize_scalar(lambda k: -lifted_sq(k, a), bounds=(1e-3, 50), method='bounded', options={'xatol': 1e-12})
    return -r.fun, r.x


# ---------- (2) zero-temperature 1RSB, q0 = 0 ----------
def phi1(Qh, chi, mu, a):
    return -0.5 * Qh * chi + (LOG2 + norm.logcdf(mu * np.sqrt(Qh))) / mu - a / (2 * mu) * np.log1p(2 * mu / (1 + 2 * chi))


def e1rsb(mu, a):
    """Stationary point in (Qh, chi) at fixed mu; chi-equation gives Qh, then solve the Qh-equation for chi."""
    def Qh_of(chi):
        k = mu / (1 + 2 * chi)
        return 4 * a / ((1 + 2 * chi) ** 2 * (1 + 2 * k))

    def F(chi):
        Qh = Qh_of(chi)
        A = mu * np.sqrt(Qh)
        return chi - np.exp(norm.logpdf(A) - norm.logcdf(A)) / np.sqrt(Qh)
    cs = np.geomspace(1e-8, 1e3, 400)
    v = np.array([F(c) for c in cs])
    out = []
    for i in range(len(cs) - 1):
        if np.sign(v[i]) != np.sign(v[i + 1]):
            c = brentq(F, cs[i], cs[i + 1], xtol=1e-15)
            out.append(-phi1(Qh_of(c), c, mu, a) / a)
    return max(out) if out else -np.inf


def best_1rsb(a, mu0):
    r = minimize_scalar(lambda m: -e1rsb(m, a), bounds=(0.5 * mu0, 1.5 * mu0), method='bounded', options={'xatol': 1e-12})
    return np.sqrt(-r.fun), r.x


# ---------- (3) lifted bound, perceptron margin 0 ----------
Lam_pos = lambda t: np.log(0.5 + 0.5 / np.sqrt(1 + 2 * t))      # log E exp(-t z_+^2)


def I_pos(r):
    if r <= 0:
        return LOG2
    res = minimize_scalar(lambda u: u * r + Lam_pos(u), bounds=(-0.5 + 1e-12, 1e8), method='bounded', options={'xatol': 1e-12})
    return -res.fun


def lifted_pos(k, a):
    g = lambda x: x + I_pos(x * x) / k
    xs = np.linspace(0, 1.2, 121)
    v = [g(x) for x in xs]
    i = int(np.argmin(v))
    r = minimize_scalar(g, bounds=(xs[max(i - 1, 0)], xs[min(i + 1, 120)]), method='bounded', options={'xatol': 1e-12})
    return min(r.fun, v[i]) - (LOG2 + norm.logcdf(k * np.sqrt(a))) / (a * k)


# ---------- (4) frozen shared-X functional, perceptron ----------
def G(B0, a_, t, al):
    e1 = -np.sum(wg * log_ndtr(-np.sqrt(B0 / (1 - B0)) * xg))
    m = np.sqrt(al)
    s = np.sqrt(max(t, 1e-14))
    h = np.sqrt(max(a_, 0)) * xg
    L = m * m * s * s / 2 + np.logaddexp(m * h + log_ndtr(h / s + m * s), -m * h + log_ndtr(-h / s + m * s))
    return e1 - np.sum(wg * L) / al + (a_ * (1 - B0) + t) / 2


def infG(B0, al):
    f = lambda v: G(B0, v[0] ** 2, v[1] ** 2, al)
    return min((minimize(f, [x0, y0], method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-13, 'maxiter': 5000})
                for x0 in [0.3, 1, 2] for y0 in [0.3, 1, 2]), key=lambda r: r.fun).fun


def supG(al):
    bs = np.linspace(0.02, 0.95, 48)
    v = [infG(b, al) for b in bs]
    i = int(np.argmax(v))
    r = minimize_scalar(lambda b: -infG(b, al), bounds=(bs[max(i - 1, 0)], bs[min(i + 1, 47)]), method='bounded',
                        options={'xatol': 1e-9})
    return -r.fun, r.x


if __name__ == '__main__':
    print('(1)-(2) hypercube: Gordon, one-level lifted bound (rigorous), zero-temperature 1RSB (q0=0)')
    print(f'{"alpha":>6} {"Gordon":>10} {"lifted-1":>12} {"kappa*":>10} {"1RSB":>12} {"mu*":>10} {"kappa/(2v)":>10} {"sqrt(a)*lifted":>15}')
    for a in [1.0, 1.3, 2.0, 3.5, 4.0]:
        v, k = best_lifted_sq(a)
        mu0 = k / (2 * v)
        e, mu = best_1rsb(a, mu0)
        print(f'{a:6.2f} {1 - np.sqrt(2 / (np.pi * a)):10.6f} {v:12.9f} {k:10.6f} {e:12.9f} {mu:10.6f} {mu0:10.6f} {np.sqrt(a) * v:15.6f}')
    print('(3) perceptron, margin 0, one-level lifted bound: sup_kappa lifted(kappa) (kappa grid up to 500)')
    for a in [0.85, 0.95, 1.0, 1.1]:
        ks = np.geomspace(0.02, 500, 80)
        vals = np.array([lifted_pos(k, a) for k in ks])
        print(f'  alpha={a:.2f}  sup={vals.max():+.3e}  at kappa={ks[vals.argmax()]:.3g}')
    print('(4) perceptron, frozen shared-X functional with root: sup_B0 inf_(a,t) G')
    for a in [0.80, 0.83, 0.84, 0.90]:
        v, b = supG(a)
        print(f'  alpha={a:.2f}  sup inf G={v:+.6e}  B0*={b:.5f}')
    ac = brentq(lambda a: supG(a)[0], 0.8, 0.9, xtol=1e-8)
    print(f'  threshold alpha = {ac:.7f}, B0* = {supG(ac)[1]:.5f}   (Krauth-Mezard capacity 0.83308)')
