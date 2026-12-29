"""Random spherical code: an explicitly solvable glassy min-max problem (Paper III notes, sec:example).

k = 1, Q_L = Q_R = 1, f = 0, I_L = sphere of radius sqrt(n), I_R = M = ceil(exp(gamma p)) i.i.d. uniform points on the
sphere of radius sqrt(p), independent of X.  Then

    V_1 / n   = min_R |X R| / sqrt(n)                       (inner max in closed form)
    V_0^a / n = |h| / sqrt(n) + sqrt(alpha a) min_R <g,R> / n   (auxiliary with g-variance a, h-variance 1)

By rotation invariance, conditionally on X, |XR|^2 = p u^T W u with u uniform on S^{p-1} in the eigenbasis of W = X^T X,
and <g,R> = sqrt(p)|g| u_1.  So only the eigenvalues of W and uniform vectors u are needed.

Predictions (p -> infinity, n = alpha p):
  quenched  : V_1/n -> sqrt(s_q),  J(s_q) = gamma,  J(s) = sup_theta 1/2 int log(1 + 2 theta (w - s alpha)) dmu_W(w),
              mu_W = alpha * Marchenko-Pastur(ratio 1/alpha) (support [(sqrt(alpha)-1)^2, (sqrt(alpha)+1)^2]).
  annealed  : first-moment lower bound sqrt(s_a), alpha (s_a - 1 - log s_a)/2 = gamma  (|XR|^2 ~ chi^2_n).
  Gordon    : E V_0^a / n -> 1 - sqrt(a c_gamma / alpha),  c_gamma = 1 - exp(-2 gamma);  a = 1 is the matrix Gordon value.

Usage: python rem_minmax.py [gamma] [seeds] [p1 p2 ...]
"""
import sys
import numpy as np
from scipy import integrate, optimize

alpha = 2.0


def mp_density(alpha):
    """Density of the limiting spectral law of W = X^T X, X n x p with N(0,1/p) entries, n = alpha p."""
    lo, hi = (np.sqrt(alpha) - 1) ** 2, (np.sqrt(alpha) + 1) ** 2

    def rho(w):
        return np.sqrt(max((hi - w) * (w - lo), 0.0)) / (2 * np.pi * w)

    return lo, hi, rho


def J_limit(s, alpha):
    """Quenched rate J(s) (per p) of {u^T W u <= s alpha}, and the optimal theta with an interiority flag."""
    lo, hi, rho = mp_density(alpha)
    if s * alpha <= lo:
        return np.inf, np.nan, False
    thmax = 1.0 / (2 * (s * alpha - lo))  # 1 + 2 theta (w - s alpha) > 0 on the support

    def val(th):
        f = lambda w: 0.5 * np.log(1 + 2 * th * (w - s * alpha)) * rho(w)
        return integrate.quad(f, lo, hi, limit=200)[0]

    res = optimize.minimize_scalar(lambda th: -val(th), bounds=(0, thmax * (1 - 1e-9)), method='bounded',
                                   options={'xatol': 1e-12})
    th = res.x
    return val(th), th, th < 0.999 * thmax


def J_finite(s, w, alpha):
    """Same rate with the empirical eigenvalues w (exact Chernoff exponent at finite p, per p)."""
    c = w - s * alpha
    cmin = c.min()
    thmax = np.inf if cmin >= 0 else 1.0 / (2 * (-cmin))
    if not np.isfinite(thmax):
        return np.inf
    f = lambda th: -0.5 * np.mean(np.log1p(2 * th * c))
    res = optimize.minimize_scalar(f, bounds=(0, thmax * (1 - 1e-12)), method='bounded', options={'xatol': 1e-14})
    return -res.fun


def solve_s(rate, target, lo, hi=1.0):
    return optimize.brentq(lambda s: rate(s) - target, lo, hi - 1e-12)


def predictions(gamma, alpha):
    lo, _, _ = mp_density(alpha)
    s_q = solve_s(lambda s: J_limit(s, alpha)[0], gamma, lo / alpha * (1 + 1e-9))
    _, th, interior = J_limit(s_q, alpha)
    s_a = optimize.brentq(lambda s: alpha * (s - 1 - np.log(s)) / 2 - gamma, 1e-12, 1 - 1e-12)
    c_g = 1 - np.exp(-2 * gamma)
    return dict(sq=np.sqrt(s_q), sa=np.sqrt(s_a), gordon=1 - np.sqrt(c_g / alpha), theta=th, interior=interior,
                a_eff=alpha * (1 - np.sqrt(s_q)) ** 2 / c_g)


def run(p, gamma, seeds, rng, chunk=2 ** 21):
    n = int(round(alpha * p))
    M = int(np.ceil(np.exp(gamma * p)))
    v1, v0, v00, pred = [], [], [], []
    for _ in range(seeds):
        X = rng.standard_normal((n, p)) / np.sqrt(p)
        w = np.linalg.eigvalsh(X.T @ X)
        best_quad, best_u1 = np.inf, np.inf
        # Independent auxiliary projection in the eigenbasis, shared by all codewords.
        direction = rng.standard_normal(p)
        direction /= np.linalg.norm(direction)
        left = M
        while left > 0:
            b = min(left, max(1, chunk // p))
            z = rng.standard_normal((b, p))
            z /= np.linalg.norm(z, axis=1, keepdims=True)
            best_quad = min(best_quad, ((z * z) @ w).min())
            best_u1 = min(best_u1, (z @ direction).min())
            left -= b
        h = rng.standard_normal(n)
        g = rng.standard_normal(p)
        v1.append(np.sqrt(best_quad / alpha))                       # V_1 / n
        hn = np.linalg.norm(h) / np.sqrt(n)
        v0.append(hn + np.sqrt(alpha) * np.sqrt(p) * np.linalg.norm(g) * best_u1 / n)  # V_0^{a=1} / n
        v00.append(hn)                                             # V_0^{a=0} / n
        lo = w.min() / alpha
        pred.append(np.sqrt(solve_s(lambda s: J_finite(s, w, alpha), np.log(M) / p, lo * (1 + 1e-9))))
    f = lambda a: (np.mean(a), np.std(a, ddof=1) / np.sqrt(len(a)))
    return n, M, f(v1), f(v0), f(v00), f(pred)


if __name__ == '__main__':
    gamma = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    ps = [int(x) for x in sys.argv[3:]] or [20, 40, 60, 80, 100, 120]
    pr = predictions(gamma, alpha)
    print(f"# rem_minmax.py  alpha={alpha} gamma={gamma} seeds={seeds}")
    print(f"# limits: quenched sqrt(s_q)={pr['sq']:.5f} (theta*={pr['theta']:.4f}, interior={pr['interior']}), "
          f"first-moment sqrt(s_a)={pr['sa']:.5f}, Gordon a=1: {pr['gordon']:.5f}, a=0: 1, a_eff={pr['a_eff']:.4f}")
    print("#   p     n        M   V1/n           finite-p quenched   V0(a=1)/n      V0(a=0)/n      (V1-V0(a=1))/n")
    rng = np.random.default_rng(12345)
    for p in ps:
        n, M, a1, a0, a00, pq = run(p, gamma, seeds, rng)
        print(f"{p:5d} {n:5d} {M:8d}   {a1[0]:.4f}±{a1[1]:.4f}  {pq[0]:.4f}±{pq[1]:.4f}     {a0[0]:.4f}±{a0[1]:.4f}  "
              f"{a00[0]:.4f}±{a00[1]:.4f}  {a1[0]-a0[0]:.4f}", flush=True)


def prefactor_table(gamma, ps):
    """Limit prediction with log M/p lowered by log(p)/(2p) (Bahadur-Rao prefactor p^{-1/2} of q_X); no Monte Carlo."""
    from scipy import optimize as _o
    print(f"# rem_minmax.py prefactor  alpha={alpha} gamma={gamma}: sqrt(s) at rate log(M)/p - log(p)/(2p)")
    for p in ps:
        M = int(np.ceil(np.exp(gamma * p)))
        g_eff = np.log(M) / p - np.log(p) / (2 * p)
        s = _o.brentq(lambda s: alpha * (s - 1 - np.log(s)) / 2 - g_eff, 1e-12, 1 - 1e-12)
        print(f"{p:5d}  gamma_eff={g_eff:.5f}  sqrt(s)={np.sqrt(s):.4f}")
