"""Restricted second moment for the hypercube: an upper bound on lim V_1/n (paper3.tex, sec:cube, prop:cubesm).

V_1^2/n^2 = min_sigma |X sigma|^2/n over sigma in {-1,1}^p, X n x p with N(0,1/p) entries, n = alpha p.
Count N = #{sigma : |X sigma|^2 <= s n and h_j(sigma) <= theta for all j}, h_j(sigma) = sigma_j X_j . X sigma.
Every sigma in the count is a witness for V_1 <= sqrt(s) n, so P(V_1 <= sqrt(s) n) >= (E N)^2 / E N^2, and Gaussian
concentration of V_1 (thm:secmom(i)) turns E N^2 <= e^{o(n)} (E N)^2 into limsup E V_1/n <= sqrt(s).

First moment (per p):  F1(s,theta) = inf_{r<=s} [ I(r) + c((theta - r alpha)/sqrt(r alpha)) ],  I(r) = alpha/2 (r-1-log r),
   c(t) = rate of {max_j (g_j - gbar) <= t} (thm:cubelm).
Second moment, pairs at overlap q (a=(1+q)/2, d=(1-q)/2; sigma = 1, sigma' = -1 on a set D of size dp):
   u = X 1_A ~ N(0,a I_n), w = X 1_D ~ N(0,d I_n), Gram (U,W,C) = (|u|^2,|w|^2,u.w)/n with Wishart rate
   J = 1/2 [U/a + W/d - 2 - log((UW-C^2)/(ad))] (per n).
   Given (u,w), the fields (h_j,h'_j) are, in block A, alpha(U+C,U-C)/a + (zeta_j - zetabar_A), zeta_j iid N(0, alpha M_A),
   M_A = [[S,P],[P,S']], S = U+W+2C, S' = U+W-2C, P = U-W; in block D, alpha(C+W,W-C)/d + centred N(0, alpha M_D), M_D = [[S,-P],[-P,S']].
   Block rate K(Sigma,tau) = sup_lam [ -lam.Sigma.lam/2 - log P(g <= tau - Sigma lam) ], g ~ N(0,Sigma)  (Chernoff; the block
   mean is independent of the centred fields, so the centring cell is b = 0).
   F2(q) = inf_{U+W+-2C <= s} [ alpha J + a K_A + d K_D ].
Condition: F1 < log 2 and E2(q) = I_bin(q) + F2(q) - 2 F1 >= 0 for all q in (0,1)  =>  limsup E V_1/n <= sqrt(s).

Output: checks (bivariate cdf, 1-d reduction, q=0 factorisation, Gram grid), the plain second-moment thresholds, and for each
alpha and theta the smallest sqrt(s) at which the condition holds on the q-grid (bisection), plus a dense-grid check at the best point.

Usage: python rem_cubesm.py     (needs jax; log: results/rem_cubesm_scaled.log; about 59 minutes with CUBESM_WORKERS=1 on a Ryzen 7 8845HS)
"""
import os
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
from multiprocessing import get_context
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import log_ndtr as jlog_ndtr, logsumexp
from scipy import optimize, integrate, stats
from scipy.special import log_ndtr

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platforms", "cpu")
_xg, _wg = np.polynomial.legendre.leggauss(160)
XG, WG = jnp.array(_xg), jnp.array(_wg)


def Ib(q):
    return (1 + q) / 2 * np.log1p(q) + (1 - q) / 2 * np.log1p(-q)


def logcdf2(c, S):
    """log P(g <= c) for g ~ N(0,S) in R^2 (Gauss-Legendre in the smaller standardised coordinate)."""
    s1, s2 = jnp.sqrt(S[0, 0]), jnp.sqrt(S[1, 1])
    r0 = S[0, 1] / (s1 * s2)
    rho = jnp.clip(r0, -0.9999, 0.9999)
    u = jnp.array([c[0] / s1, c[1] / s2]); u1, u2 = jnp.min(u), jnp.max(u)
    lo = jnp.minimum(u1, -6.0) - 10.0
    z = 0.5 * (u1 - lo) * XG + 0.5 * (u1 + lo); w = 0.5 * (u1 - lo) * WG
    f = -0.5 * z * z - 0.5 * jnp.log(2 * jnp.pi) + jlog_ndtr((u2 - rho * z) / jnp.sqrt(1 - rho * rho))
    # the orthant probability increases with rho (Slepian), so both replacements below can only over-estimate it,
    # i.e. under-estimate the rate: for rho > 0.9999 use the rho = 1 value Phi(min u), for rho < -0.9999 the clipped rho
    return jnp.where(r0 > 0.9999, jlog_ndtr(u1), logsumexp(f, b=w))


def _inner(lam, S, tau):
    Sl = S @ lam
    return -0.5 * lam @ Sl - logcdf2(tau - Sl, S)


_g, _h = jax.grad(_inner), jax.hessian(_inner)


def K(S, tau):
    """sup over lam in R^2 of the concave Chernoff exponent (40 damped Newton steps)."""
    def step(lam, _):
        d = jnp.linalg.solve(_h(lam, S, tau) - 1e-9 * jnp.eye(2), -_g(lam, S, tau))
        return lam + jnp.clip(d, -2., 2.), None
    lam, _ = jax.lax.scan(step, jnp.zeros(2), None, length=40)
    # any lam gives a valid Chernoff bound; keep the better of the Newton iterate and lam = 0 (guards against divergence)
    return jnp.maximum(_inner(jax.lax.stop_gradient(lam), S, tau), _inner(jnp.zeros(2), S, tau))


def _F(z, q, theta, al):
    U, W, C = z[0], z[1], z[2]; a = (1 + q) / 2; d = (1 - q) / 2
    J = 0.5 * (U / a + W / d - 2 - jnp.log((U * W - C * C) / (a * d)))
    S = U + W + 2 * C; Sp = U + W - 2 * C; P = U - W
    MA = al * jnp.array([[S, P], [P, Sp]]); MD = al * jnp.array([[S, -P], [-P, Sp]])
    tA = theta - al * jnp.array([U + C, U - C]) / a; tD = theta - al * jnp.array([C + W, W - C]) / d
    return al * J + a * K(MA, tA) + d * K(MD, tD)


Fj = jax.jit(_F); dFj = jax.jit(jax.grad(_F))


def F2(q, s, theta, al):
    a = (1 + q) / 2; d = (1 - q) / 2
    # Optimise U/a, W/d and correlation. This keeps the domain regular as d -> 0.
    def gram(x):
        u, w, rho = x
        return np.array([a*u, d*w, rho*np.sqrt(a*d*u*w)])

    def jac(x):
        u, w, rho = x
        root = np.sqrt(a*d*u*w)
        return np.array([[a, 0., 0.], [0., d, 0.], [rho*root/(2*u), rho*root/(2*w), root]])

    A = np.array([[1., 1., 2.], [1., 1., -2.]])
    cons = dict(type='ineq', fun=lambda x: s-A@gram(x), jac=lambda x: -A@jac(x))
    def objective(x):
        z = jnp.asarray(gram(x))
        return float(Fj(z, q, theta, al)), np.asarray(dFj(z, q, theta, al)) @ jac(x)

    best = None
    accepted = 0
    for fr in (0.9, 0.6, 0.3):
        for cw in (0.0, 0.3):
            scale = fr*s/(2*a)
            r = optimize.minimize(objective, [scale, scale*(1+cw), 0.], jac=True,
                                  method='SLSQP', constraints=cons,
                                  bounds=[(1e-10, s/a), (1e-10, s/d), (-1+1e-10, 1-1e-10)],
                                  options=dict(maxiter=500, ftol=1e-12))
            z = gram(r.x)
            slack = min(s-A@z)
            if (not r.success or not np.isfinite(r.fun) or not np.isfinite(z).all()
                    or slack < -1e-12 or z[0]*z[1] <= z[2]**2):
                continue
            accepted += 1
            if best is None or r.fun < best.fun:
                r.scaled_x, r.x, r.slack = r.x, z, slack
                best = r
    if best is None:
        raise RuntimeError(f'No feasible converged Gram solution at {q=}, {s=}, {theta=}, {al=}')
    best.accepted = accepted
    return best


def c1(t):
    def Rf(a):
        f = lambda lam: -(lam * a - lam * lam / 2 - log_ndtr(t + a - lam))
        r = optimize.minimize_scalar(f, bounds=(0, 50), method='bounded', options=dict(xatol=1e-12))
        return max(-r.fun, -f(0.0))
    return optimize.minimize_scalar(Rf, bounds=(-6, 6), method='bounded', options=dict(xatol=1e-12)).fun


def F1(s, theta, al):
    I = lambda r: al / 2 * (r - 1 - np.log(r))
    f = lambda r: I(r) + (c1((theta - r * al) / np.sqrt(r * al)) if theta > r * al else 50.0)
    rs = np.linspace(1e-3, s, 200); v = [f(r) for r in rs]; k = int(np.argmin(v))
    r = optimize.minimize_scalar(f, bounds=(rs[max(k - 1, 0)], rs[min(k + 1, len(rs) - 1)]), method='bounded',
                                 options=dict(xatol=1e-12))
    return min(r.fun, min(v))


DNEAR = np.array([5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 3e-6, 1e-6])   # d = (1-q)/2 near q = 1
QS = np.concatenate([[0.01, 0.03, 0.07, 0.15, 0.25], np.linspace(0.35, 0.98, 36), 1 - 2 * DNEAR])
HMIN = -1e-6 * np.log(1e-6) - (1 - 1e-6) * np.log1p(-1e-6)   # binary entropy at the smallest d on the grid


def worst(x, theta, al, qs=QS):
    """(min_q E2(q)/q^2, argmin q), or (-inf,'FM') if the restricted first moment is not exponentially large."""
    s = x * x; f1 = F1(s, theta, al)
    if f1 >= np.log(2) - HMIN:   # below the grid, d < 1e-6, the crude bound P_k <= P(E(1)) needs h(d) < log 2 - F1
        return -np.inf, 'FM'
    return min(((Ib(q) + F2(q, s, theta, al).fun - 2 * f1) / q ** 2, q) for q in qs)


def threshold(args):
    al, tr = args; th = tr * al
    try:
        xfm = optimize.brentq(lambda x: F1(x * x, th, al) - np.log(2), 0.2, 0.95)
    except ValueError:
        return al, tr, np.nan, np.nan, None
    lo, hi = xfm, xfm + 0.02
    while worst(hi, th, al)[0] < 0:
        if hi >= 1: raise RuntimeError(f'No threshold bracket for {al=}, {tr=}')
        lo, hi = hi, min(1., hi + 0.02)
    for _ in range(12):
        x = 0.5 * (lo + hi)
        if worst(x, th, al)[0] >= 0:
            hi = x
        else:
            lo = x
    return al, tr, xfm, hi, worst(hi, th, al)


def plain(al):
    """Plain count: near-pair threshold and MP edge (rem:secmomfail)."""
    I = lambda s: al / 2 * (s - 1 - np.log(s))
    def R(s, q):
        f = lambda u: -(0.5 * np.log((1 + u) ** 2 - u * u * q * q) - u * s)
        return -optimize.minimize_scalar(f, bounds=(0, 1e3), method='bounded', options=dict(xatol=1e-13)).fun
    sg = optimize.brentq(lambda s: I(s) - np.log(2), 1e-6, 0.999)
    far = lambda s: min(Ib(q) + al * R(s, q) - 2 * I(s) for q in np.linspace(0.5, 0.999, 500))
    sn = optimize.brentq(far, sg, 0.95)
    return np.sqrt(sg), np.sqrt(sn), np.sqrt(1 - al ** -.5)


GRID = {1.0: (0.94, 0.95, 0.96, 0.97, 0.98), 1.3: (0.89, 0.90, 0.91, 0.92, 0.93), 2.0: (0.83, 0.84, 0.845, 0.85, 0.86), 4.0: (0.85, 0.86, 0.87, 0.88, 0.89)}

if __name__ == "__main__":
    print("# rem_cubesm.py (code/rem_cubesm.py): restricted second moment for the hypercube, prop:cubesm")
    print("(1) checks")
    rng = np.random.default_rng(0); err = 0.0
    for _ in range(300):
        s11, s22 = rng.uniform(0.05, 3, 2); rho = rng.uniform(-0.98, 0.98); s12 = rho * np.sqrt(s11 * s22)
        c = rng.uniform(-5, 5, 2) * np.sqrt([s11, s22]); u1, u2 = c / np.sqrt([s11, s22])
        ref = integrate.quad(lambda z: stats.norm.pdf(z) * stats.norm.cdf((u2 - rho * z) / np.sqrt(1 - rho * rho)),
                             -np.inf, u1, epsabs=0, epsrel=1e-12, limit=200)[0]
        err = max(err, abs(float(logcdf2(jnp.array(c), jnp.array([[s11, s12], [s12, s22]]))) - np.log(ref)))
    print(f"    bivariate log-cdf vs adaptive quadrature, 300 random cases: max abs error {err:.2e}")
    for t in (0.5, 1.0, 2.0):
        k2 = float(K(jnp.array([[1., .3], [.3, 2.]]), jnp.array([t, 40.])))
        print(f"    1-d reduction t={t}: K(second threshold 40) = {k2:.10f}, c(t) = {c1(t):.10f}")
    al, x, tr = 1.3, 0.388, 0.93; th = tr * al; s = x * x; f1 = F1(s, th, al)
    print(f"    q->0 factorisation (alpha={al}, x={x}, theta/alpha={tr}): F2(1e-6) = {F2(1e-6, s, th, al).fun:.10f}, 2 F1 = {2 * f1:.10f}")
    for q in (0.85, 0.92):
        r = F2(q, s, th, al); best = np.inf
        for U in np.linspace(0.002, s, 60):
            for W in np.linspace(0.001, s - U, 40):
                for C in (np.linspace(-(s - U - W) / 2, (s - U - W) / 2, 5) if s - U - W > 1e-9 else [0.0]):
                    if U * W - C * C > 1e-9:
                        best = min(best, float(Fj(jnp.array([U, W, C]), q, th, al)))
        print(f"    Gram minimisation q={q}: SLSQP {r.fun:.6f} at (U,W,C)={np.round(r.x, 4)}, 60x40x5 grid min {best:.6f}")
    print("(2) plain count (rem:secmomfail(b)): sqrt s_gamma, near-pair threshold, sqrt of MP edge; plain bound = max of the last two")
    for al in GRID:
        a, b, c = plain(al)
        print(f"    alpha={al}: {a:.5f} {b:.5f} {c:.5f}  plain bound {max(b, c):.5f}", flush=True)
    print("(3) restricted count: theta/alpha, restricted first-moment threshold, smallest x with the condition on the q-grid,")
    print("    binding (min_q E2/q^2, q) at that x")
    with get_context('spawn').Pool(int(os.environ.get('CUBESM_WORKERS', '20'))) as pool:
        res = pool.map(threshold, [(al, tr) for al in GRID for tr in GRID[al]])
    best = {}
    for al, tr, xfm, xs, w in res:
        print(f"    alpha={al} theta/alpha={tr}: FM {xfm:.5f}  x* {xs:.5f}  {w}", flush=True)
        if np.isfinite(xs) and (al not in best or xs < best[al][1]):
            best[al] = (tr, xs)
    print("(4) dense check at the best point (q on 0.002..0.998, 250 points, and 40 points with d=(1-q)/2 in [1e-6,1e-3]; x = x* + 1e-5),")
    print("    then the Gram minimisation at the three q with the smallest E2, against a grid (U: 60, W/d: 40, C/sqrt(UW): 7)")
    for al, (tr, xs) in best.items():
        th = tr * al; x = xs + 1e-5; s = x * x; f1 = F1(s, th, al)
        qs = np.concatenate([np.linspace(0.002, 0.998, 250), 1 - 2 * np.geomspace(1e-3, 1e-6, 40)])
        fits = [F2(q, s, th, al) for q in qs]
        e2 = np.array([Ib(q) + r.fun - 2*f1 for q, r in zip(qs, fits)])
        print(f'    dense grid: min converged starts {min(r.accepted for r in fits)}/6, min slack {min(r.slack for r in fits):.2e}')
        if not np.isfinite(e2).all() or min(e2) < 0 or f1 >= np.log(2)-HMIN:
            raise RuntimeError(f'Dense check failed for {al=}, {x=}')
        k = int(np.argmin(e2 / qs ** 2))
        print(f"    alpha={al}: theta/alpha={tr}  upper bound sqrt(s) = {x:.5f}  log2-F1 = {np.log(2) - f1:.2e}  "
              f"min_q E2/q^2 = {e2[k] / qs[k] ** 2:+.3e} at q={qs[k]:.6f}", flush=True)
        for q in qs[np.unique(np.r_[np.argsort(e2)[:3], k, len(qs)-1])]:
            r = F2(q, s, th, al); g = np.inf
            d = (1 - q) / 2
            for U in np.linspace(0.002, s, 60):
                for om in np.linspace(0.05, 3.0, 40):          # W = d * om
                    W = d * om
                    for rho in np.linspace(-0.9, 0.9, 7):       # C = rho * sqrt(U W)
                        C = rho * np.sqrt(U * W)
                        if U + W + 2 * abs(C) <= s:
                            g = min(g, float(Fj(jnp.array([U, W, C]), q, th, al)))
            print(f"        q={q:.6f}: E2={Ib(q) + r.fun - 2 * f1:+.3e}  SLSQP F2={r.fun:.6f}  grid F2={g:.6f} feasible={r.accepted}/6 slack={r.slack:.2e}", flush=True)
