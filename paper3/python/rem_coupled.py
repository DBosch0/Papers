"""Random spherical code with an i.i.d. rotation-invariant landscape (Paper III notes, prop:rotinv, prop:remclass).

k = 1, Q_L = Q_R = 1, alpha = n/p = 2.  I_L = sphere of radius sqrt(n); I_R = {R_1..R_M}, M = ceil(exp(gamma p)), i.i.d.
uniform on the sphere of radius sqrt(p); f(L, R_i) = <L, b_i> with b_i i.i.d. uniform on the sphere of radius beta sqrt(n)
in R^n; everything independent of X, g, h.  The inner maximum is explicit, Phi_i(y) = sqrt(n) |y + b_i|, so

    V_1 / n   = min_i |X R_i + b_i| / sqrt(n)
    V_0^a / n = min_i [ sqrt(alpha a) <g, R_i> / n + |h + b_i| / sqrt(n) ]      (a = 0: no tilt; a = 1: Gordon)

Simulation.  |X R_i + b_i|^2 = |X R_i|^2 + beta^2 n + 2 beta sqrt(n) |X R_i| cos_i, where cos_i is the cosine between a
uniform direction in R^n and a fixed vector (b_i is uniform and independent of X R_i).  |X R_i|^2 = sum_j w_j v_ij^2 with
w the eigenvalues of X^T X and v_i uniform on the sphere of radius sqrt(p).  Likewise <g, R_i> = |g| sqrt(p) cos'_i and
|h + b_i|^2 = |h|^2 + beta^2 n + 2 beta sqrt(n) |h| cos''_i, with independent uniform cosines in R^p and R^n.

Limits (prop:remclass).  With I(r) = (alpha/2)(r - 1 - log r) (radial rate of |XR|^2 = r n, per unit of p) and
J(x, r) = -(alpha/2) log(1 - y^2), y = (r + beta^2 - x^2) / (2 beta sqrt r) (angular rate, per unit of p; 0 if y <= 0),
    V_1 / n   -> x_FM = inf{x : min_r [I(r) + J(x, r)] < gamma}      (first moment; needs r* in (1 - a^-1/2, 1 + a^-1/2))
    V_0^0 / n -> x_00 = inf{x : J(x, 1) < gamma}                       (radius frozen at r = 1)
    V_0^1 / n -> min over cap angles (see limit_V0)
x_FM is cross-checked against the lower-tail rate of the noncentral chi^2_n(n beta^2) / n.

Usage: python rem_coupled.py [gamma] [beta] [seeds] [p1 p2 ...]
       python rem_coupled.py --limits [gamma] [beta]     (limits only, with the effective tilt a_eff)
"""
import sys
import numpy as np
from scipy import optimize

alpha = 2.0


def I_rad(r):
    return alpha / 2 * (r - 1 - np.log(r))


def J_ang(x, r, beta):
    y = (r + beta ** 2 - x ** 2) / (2 * beta * np.sqrt(r))
    if y <= 0:
        return 0.0
    if y >= 1:
        return np.inf
    return -alpha / 2 * np.log1p(-y ** 2)


def total_rate(x, beta):
    """min over r of I(r) + J(x, r); returns (rate, argmin r)."""
    rs = np.linspace(1e-3, 6, 6001)
    v = np.array([I_rad(r) + J_ang(x, r, beta) for r in rs])
    i = int(np.argmin(v))
    r = optimize.minimize_scalar(lambda r: I_rad(r) + J_ang(x, r, beta),
                                 bounds=(rs[max(i - 1, 0)], rs[min(i + 1, len(rs) - 1)]), method='bounded',
                                 options={'xatol': 1e-12})
    return r.fun, r.x


def limit_FM(gamma, beta):
    x = optimize.brentq(lambda x: total_rate(x, beta)[0] - gamma, 1e-6, np.sqrt(1 + beta ** 2) - 1e-9, xtol=1e-12)
    return x, total_rate(x, beta)[1]


def limit_FM_ncx2(gamma, beta):
    """Cross-check: lower-tail rate (per n) of a noncentral chi^2_n(n beta^2)/n at s = x^2, equal to gamma/alpha."""
    def rate(s):
        f = lambda th: -(0.5 * np.log1p(2 * th) + th * beta ** 2 / (1 + 2 * th) - th * s)
        return -optimize.minimize_scalar(f, bounds=(0, 1e5), method='bounded', options={'xatol': 1e-13}).fun
    s = optimize.brentq(lambda s: rate(s) - gamma / alpha, 1e-9, 1 + beta ** 2 - 1e-9, xtol=1e-14)
    return np.sqrt(s)


def limit_V00(gamma, beta):
    return optimize.brentq(lambda x: J_ang(x, 1.0, beta) - gamma, abs(1 - beta) + 1e-12, np.sqrt(1 + beta ** 2) - 1e-12,
                           xtol=1e-12)


def limit_V0(gamma, beta, a):
    """min over cosines x (with g, in R^p) and y (with b, in R^n) of -sqrt(a/alpha) x + sqrt(1+beta^2-2 beta y),
    subject to -1/2 log(1-x^2) - (alpha/2) log(1-y^2) <= gamma (rates per p)."""
    def val(x):
        rem = gamma + 0.5 * np.log1p(-x ** 2)
        if rem < 0:
            return np.inf
        y = np.sqrt(-np.expm1(-2 * rem / alpha))
        return -np.sqrt(a / alpha) * x + np.sqrt(1 + beta ** 2 - 2 * beta * y)
    xmax = np.sqrt(-np.expm1(-2 * gamma))
    r = optimize.minimize_scalar(val, bounds=(0, xmax), method='bounded', options={'xatol': 1e-12})
    return min(r.fun, val(0.0), val(xmax))


def unif_cos(rng, size, dim):
    z1 = rng.standard_normal(size)
    return z1 / np.sqrt(z1 ** 2 + rng.chisquare(dim - 1, size))


def run(p, gamma, beta, seeds, rng, chunk=2 ** 23):
    n = int(round(alpha * p))
    M = int(np.ceil(np.exp(gamma * p)))
    out = {k: [] for k in ('v1', 'v00', 'v01')}
    for _ in range(seeds):
        X = rng.standard_normal((n, p)) / np.sqrt(p)
        w = np.linalg.eigvalsh(X.T @ X)
        hn = np.linalg.norm(rng.standard_normal(n))
        gn = np.linalg.norm(rng.standard_normal(p))
        b1 = b0 = b01 = np.inf
        left = M
        while left > 0:
            m = min(left, max(1, chunk // p))
            v = rng.standard_normal((m, p))
            q = (v ** 2 @ w) * p / (v ** 2).sum(1)                       # |X R_i|^2
            c1 = unif_cos(rng, m, n)
            d1 = q + beta ** 2 * n + 2 * beta * np.sqrt(n) * np.sqrt(q) * c1
            b1 = min(b1, np.sqrt(max(d1.min(), 0.0) / n))
            c2 = unif_cos(rng, m, n)
            hb = np.sqrt(np.maximum(hn ** 2 + beta ** 2 * n + 2 * beta * np.sqrt(n) * hn * c2, 0.0) / n)
            gr = gn * np.sqrt(p) * unif_cos(rng, m, p) / n
            b0 = min(b0, hb.min())
            b01 = min(b01, (np.sqrt(alpha) * gr + hb).min())
            left -= m
        out['v1'].append(b1)
        out['v00'].append(b0)
        out['v01'].append(b01)
    f = lambda a: (np.mean(a), np.std(a, ddof=1) / np.sqrt(len(a)))
    return n, M, {k: f(v) for k, v in out.items()}


def print_limits(gamma, beta):
    xfm, rstar = limit_FM(gamma, beta)
    a_eff = optimize.brentq(lambda a: limit_V0(gamma, beta, a) - xfm, 1e-9, 1.0, xtol=1e-12)
    print(f"# rem_coupled.py --limits alpha={alpha} gamma={gamma} beta={beta}")
    print(f"first-moment value x_FM (V1/n)        {xfm:.5f}")
    print(f"  noncentral chi^2 cross-check        {limit_FM_ncx2(gamma, beta):.5f}")
    print(f"  optimal radius r*                   {rstar:.4f}   window W = ({1 - alpha ** -.5:.4f}, {1 + alpha ** -.5:.4f})")
    print(f"V0^0/n limit x_00 (radius frozen)     {limit_V00(gamma, beta):.5f}")
    print(f"V0^1/n limit (Gordon)                 {limit_V0(gamma, beta, 1.0):.5f}")
    print(f"effective tilt a_eff (V0^a = x_FM)    {a_eff:.4f}")
    print(f"trivial upper bound sqrt(1+beta^2)    {np.sqrt(1 + beta ** 2):.5f}")


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '--limits':
    print_limits(float(sys.argv[2]) if len(sys.argv) > 2 else 0.1, float(sys.argv[3]) if len(sys.argv) > 3 else 0.5)
    sys.exit()

if __name__ == '__main__':
    gamma = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    beta = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    ps = [int(x) for x in sys.argv[4:]] or [20, 40, 60, 80, 100, 120]
    xfm, rstar = limit_FM(gamma, beta)
    x00 = limit_V00(gamma, beta)
    x01 = limit_V0(gamma, beta, 1.0)
    print(f"# rem_coupled.py alpha={alpha} gamma={gamma} beta={beta} seeds={seeds}")
    print(f"# limits: V1 (first moment) {xfm:.5f} [noncentral chi2 check {limit_FM_ncx2(gamma, beta):.5f}], optimal radius "
          f"r*={rstar:.4f} (window ({1 - alpha ** -.5:.3f}, {1 + alpha ** -.5:.3f}));  V0^0 {x00:.5f};  "
          f"V0^1 (Gordon) {x01:.5f};  (V0^0-V1)/n {x00 - xfm:.5f};  trivial bound sqrt(1+beta^2) {np.sqrt(1 + beta ** 2):.5f}")
    print("#   p     n        M   V1/n           V0^0/n         V0^1/n         (V0^0-V1)/n")
    rng = np.random.default_rng(2025)
    for p in ps:
        n, M, r = run(p, gamma, beta, seeds, rng)
        d = r['v00'][0] - r['v1'][0]
        se = np.hypot(r['v1'][1], r['v00'][1])
        cols = '  '.join(f"{r[k][0]:.4f}±{r[k][1]:.4f}" for k in ('v1', 'v00', 'v01'))
        print(f"{p:5d} {n:5d} {M:8d}   {cols}  {d:+.4f}±{se:.4f}", flush=True)
