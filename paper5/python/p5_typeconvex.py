"""Convexity of the fixed-type outer functional g_nu(q) for finite single-site sets.

For a finite set Lam in [-1,1] with uniform reference measure mu, a probability vector nu
on Lam and a step path q = (q_0 <= ... <= q_r) on the cells [l/(r+1), (l+1)/(r+1)), put

  psi_f(q) = -E log int int exp( sqrt2 w_q(alpha) tau - q_r tau^2 + f(tau) ) dmu(tau) dR(alpha)

(Ruelle cascade with zeta_l = l/(r+1)), and g_nu(q) = sup_f { psi_f(q) + <nu, f> }.
This is the outer one-body functional at fixed type used in notes/paper5_notes.tex
(sec:compact, hyp:Ctype).  The script tests midpoint convexity of q -> g_nu(q) on random
pairs of step paths, and checks lem:twopoint (Lam={0,1} against Lam={-1,1}).

Usage: python3 p5_typeconvex.py [r] [N] [npairs] [seed]
"""
import sys
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import logsumexp

r = int(sys.argv[1]) if len(sys.argv) > 1 else 1
N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
NPAIRS = int(sys.argv[3]) if len(sys.argv) > 3 else 200
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1

z, wz = hermegauss(N)
wz = wz / wz.sum()
zeta = np.arange(1, r + 1) / (r + 1.0)


def psi_and_grad(q, f, lam):
    """psi_f(q) and its gradient in f, for step path q (length r+1)."""
    q = np.asarray(q, float)
    inc = np.diff(np.concatenate([[0.0], q]))
    inc = np.maximum(inc, 0.0)
    # field x on the tensor grid, shape (N,)*(r+1)
    x = 0.0
    for l in range(r + 1):
        shape = [1] * (r + 1)
        shape[l] = N
        x = x + np.sqrt(2 * inc[l]) * z.reshape(shape)
    expo = x[..., None] * lam - q[-1] * lam ** 2 + f - np.log(len(lam))
    X = logsumexp(expo, axis=-1)                      # leaf log-partition
    P = np.exp(expo - X[..., None])                   # leaf Gibbs prob of tau
    Xs = [X]
    Ws = []
    for l in range(r, 0, -1):                         # average over z_l with parameter zeta_l
        ax = l
        shape = [1] * X.ndim
        shape[ax] = N
        wl = wz.reshape(shape)
        a = zeta[l - 1] * X
        m = a.max(axis=ax, keepdims=True)
        S = (wl * np.exp(a - m)).sum(axis=ax, keepdims=True)
        W = wl * np.exp(a - m) / S                    # tilted weights at level l
        X = (m + np.log(S)).squeeze(ax) / zeta[l - 1]
        Ws.append(W)
        Xs.append(X)
    shape0 = [1] * X.ndim
    shape0[0] = N
    W0 = wz.reshape(shape0)
    val = (W0 * X).sum()
    # gradient: total weight of each leaf = product of level weights
    Wtot = W0.reshape([N] + [1] * r)
    for W in reversed(Ws):
        Wtot = Wtot * W.reshape(W.shape + (1,) * (r + 1 - W.ndim))
    grad = (Wtot[..., None] * P).reshape(-1, len(lam)).sum(axis=0)
    return -val, -grad


def g_nu(q, nu, lam):
    """g_nu(q) = sup_f psi_f(q) + <nu,f>, gauge f[0]=0."""
    def obj(fr):
        f = np.concatenate([[0.0], fr])
        v, gr = psi_and_grad(q, f, lam)
        return -(v + nu @ f), -(gr + nu)[1:]
    res = minimize(obj, np.zeros(len(lam) - 1), jac=True, method='BFGS',
                   options={'gtol': 1e-13, 'maxiter': 500})
    return -res.fun, res


def random_path(rng, qmax):
    return np.sort(rng.uniform(0, qmax, r + 1))


def test_convexity(lam, nus, qmax, rng, label):
    worst = np.inf
    worst_rel = None
    for nu in nus:
        for _ in range(NPAIRS):
            q1, q2 = random_path(rng, qmax), random_path(rng, qmax)
            g1, _ = g_nu(q1, nu, lam)
            g2, _ = g_nu(q2, nu, lam)
            gm, _ = g_nu((q1 + q2) / 2, nu, lam)
            gap = (g1 + g2) / 2 - gm
            scale = np.abs(q1 - q2).sum() ** 2
            if gap / scale < worst:
                worst = gap / scale
                worst_rel = (nu, q1, q2, gap)
    print(f"{label}: min over pairs of midpoint gap / |q1-q2|_1^2 = {worst:.3e}")
    nu, q1, q2, gap = worst_rel
    print(f"   attained at nu={np.round(nu,3)}, q1={np.round(q1,3)}, q2={np.round(q2,3)}, gap={gap:.3e}")
    return worst


def test_psi_field(lam, f, qmax, rng, label):
    """Midpoint convexity of q -> psi_f(q) at a FIXED field f (no slicing)."""
    worst = np.inf
    for _ in range(NPAIRS):
        q1, q2 = random_path(rng, qmax), random_path(rng, qmax)
        p1 = psi_and_grad(q1, f, lam)[0]
        p2 = psi_and_grad(q2, f, lam)[0]
        pm = psi_and_grad((q1 + q2) / 2, f, lam)[0]
        worst = min(worst, ((p1 + p2) / 2 - pm) / np.abs(q1 - q2).sum() ** 2)
    print(f"{label}: min midpoint gap / |q1-q2|_1^2 = {worst:.3e}")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    print(f"r={r} N={N} npairs={NPAIRS} seed={SEED}")
    # 1. lem:twopoint: Lam={0,1} vs Lam={-1,1}: g^{01}_nu(q) = g^{pm}_m(q/4) + (1/4+m/2) int q
    lam01 = np.array([0.0, 1.0])
    lampm = np.array([-1.0, 1.0])
    err = 0.0
    for _ in range(20):
        nb = rng.uniform(0.05, 0.95)
        nu = np.array([1 - nb, nb])
        m = 2 * nb - 1
        q = random_path(rng, 3.0)
        a, _ = g_nu(q, nu, lam01)
        b, _ = g_nu(q / 4, nu, lampm)
        intq = q.mean()
        err = max(err, abs(a - (b + (0.25 + 0.5 * m) * intq)))
    print(f"lem:twopoint check (20 random nu, q): max |g01 - [gpm(q/4) + (1/4+m/2) int q]| = {err:.2e}")
    # 2. sanity: the test detects non-convexity: Ising with a large fixed field (BM: not convex)
    test_psi_field(lampm, np.array([-3.0, 3.0]), 4.0, rng, "Ising psi(q; h=3), no slicing")
    test_psi_field(np.array([-1.0, 0.0, 1.0]), np.zeros(3), 4.0, rng, "{-1,0,1} psi(q; f=0), no slicing")
    # 3. two-point sets at fixed type (should be convex)
    nus2 = [np.array([1 - t, t]) for t in (0.1, 0.3, 0.5, 0.8)]
    test_convexity(lampm, nus2, 4.0, rng, "{-1,1} fixed type")
    test_convexity(lam01, nus2, 4.0, rng, "{0,1} fixed type")
    # 4. three-point sets at fixed type (hyp:Ctype, numerical)
    nus3 = [np.array(v) for v in ([1/3, 1/3, 1/3], [0.6, 0.2, 0.2], [0.1, 0.8, 0.1], [0.2, 0.3, 0.5], [0.05, 0.05, 0.9])]
    test_convexity(np.array([-1.0, 0.0, 1.0]), nus3, 4.0, rng, "{-1,0,1} fixed type")
    test_convexity(np.array([0.0, 0.5, 1.0]), nus3, 4.0, rng, "{0,1/2,1} fixed type")
    test_convexity(np.array([-1.0, 0.2, 1.0]), nus3, 4.0, rng, "{-1,0.2,1} fixed type")
    test_convexity(np.array([-1.0, -0.9, 1.0]), nus3, 4.0, rng, "{-1,-0.9,1} fixed type")
