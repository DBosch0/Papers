"""Structure of the Hessian of the fixed-type outer functional g_nu (notes/paper5_notes.tex,
sec:ctype, hyp:Ctype) for three-point sets Lam = {-1, a, 1}.

Notation as in p5_typeconvex.py: step path q = (q_0 <= ... <= q_r), cascade zeta_l = l/(r+1),
cell weights w_i = 1/(r+1),
  psi_f(q) = -E log int int exp(sqrt2 w_q tau - q_r tau^2 + f(tau)) dmu dR,
  g_nu(q)  = sup_f psi_f(q) + <nu, f>            (fixed type),
  W_h(q,m) = sup_y psi_{h + y tau}(q) + y m       (fixed magnetization, fixed rest h of the field).

Tests (finite differences of BFGS-converged values):
 1. Hessian in the heights of W_h (magnetization slice): eigenvalues, off-diagonals, row sums.
    For |Lam| = 2 this is Boursier-Mourrat's g_m (convex). For |Lam| = 3 it need not be convex.
 2. Hessian of g_nu (type slice): eigenvalues, off-diagonals (BM: <= 0), row sums (BM: >= 0).
 3. One-height (replica-symmetric) paths: second derivative of q -> g_nu(q); convexity of
    U(q, nu') = E[m(nu_q)^2] in the starting type nu' (directional second derivatives on the
    simplex); split of the row-sum condition b'D^2U b = d^2/dz^2 U(nu(z)) - DU . nu''(z) along the
    fixed-field curve through nu, parametrised by its magnetization z.

Usage: python3 p5_ctype_structure.py [npts_r1] [npts_r2] [seed]
"""
import sys
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize, brentq
from scipy.special import logsumexp

NP1 = int(sys.argv[1]) if len(sys.argv) > 1 else 24
NP2 = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
NODES = {1: 40, 2: 26}


def make_psi(r, N):
    z, wz = hermegauss(N)
    wz = wz / wz.sum()
    zeta = np.arange(1, r + 1) / (r + 1.0)

    def psi_and_grad(q, f, lam):
        q = np.asarray(q, float)
        inc = np.maximum(np.diff(np.concatenate([[0.0], q])), 0.0)
        x = 0.0
        for l in range(r + 1):
            shape = [1] * (r + 1)
            shape[l] = N
            x = x + np.sqrt(2 * inc[l]) * z.reshape(shape)
        expo = x[..., None] * lam - q[-1] * lam ** 2 + f - np.log(len(lam))
        X = logsumexp(expo, axis=-1)
        P = np.exp(expo - X[..., None])
        Ws = []
        for l in range(r, 0, -1):
            shape = [1] * X.ndim
            shape[l] = N
            wl = wz.reshape(shape)
            a = zeta[l - 1] * X
            m = a.max(axis=l, keepdims=True)
            S = (wl * np.exp(a - m)).sum(axis=l, keepdims=True)
            Ws.append(wl * np.exp(a - m) / S)
            X = (m + np.log(S)).squeeze(l) / zeta[l - 1]
        shape0 = [1] * X.ndim
        shape0[0] = N
        W0 = wz.reshape(shape0)
        val = (W0 * X).sum()
        Wtot = W0.reshape([N] + [1] * r)
        for W in reversed(Ws):
            Wtot = Wtot * W.reshape(W.shape + (1,) * (r + 1 - W.ndim))
        grad = (Wtot[..., None] * P).reshape(-1, len(lam)).sum(axis=0)
        return -val, -grad
    return psi_and_grad


def g_type(psi, q, nu, lam):
    def obj(fr):
        f = np.concatenate([[0.0], fr])
        v, gr = psi(q, f, lam)
        return -(v + nu @ f), -(gr + nu)[1:]
    res = minimize(obj, np.zeros(len(lam) - 1), jac=True, method='BFGS',
                   options={'gtol': 1e-13, 'maxiter': 1000})
    return -res.fun


def w_mag(psi, q, h, m, lam):
    def obj(y):
        v, gr = psi(q, h + y[0] * lam, lam)
        return -(v + y[0] * m), -np.array([gr @ lam + m])
    res = minimize(obj, np.zeros(1), jac=True, method='BFGS', options={'gtol': 1e-13})
    return -res.fun


def hessian(F, q, e=2e-3):
    n = len(q)
    H = np.zeros((n, n))
    I = np.eye(n) * e
    for i in range(n):
        for j in range(i, n):
            H[i, j] = (F(q + I[i] + I[j]) - F(q + I[i] - I[j]) - F(q - I[i] + I[j])
                       + F(q - I[i] - I[j])) / (4 * e * e)
            H[j, i] = H[i, j]
    return H


def structure(H):
    off = H[np.triu_indices(len(H), 1)]
    return np.linalg.eigvalsh(H).min(), off.max(), H.sum(1).min()


def hessian_tests(r, npts, rng):
    psi = make_psi(r, NODES[r])
    print(f"\n== Hessians in the heights, r={r} ({r+1} heights), {NODES[r]} nodes/level, {npts} points per set")
    for a in (0.0, 0.5, -0.9):
        lam = np.array([-1.0, a, 1.0])
        worst_mag = [np.inf, -np.inf, np.inf]
        worst_typ = [np.inf, -np.inf, np.inf]
        neg_mag = 0
        ex = None
        done = 0
        while done < npts:
            q = np.sort(rng.uniform(0.1, 3.0, r + 1))
            if np.min(np.diff(q)) < 0.15 or q[0] < 0.1:
                continue
            done += 1
            c = rng.uniform(-3, 3)
            m = rng.uniform(-0.6, 0.6)
            Hm = hessian(lambda qq: w_mag(psi, qq, c * lam ** 2, m, lam), q)
            sm = structure(Hm)
            if sm[0] < 0:
                neg_mag += 1
                if ex is None or sm[0] < ex[0]:
                    ex = (sm[0], np.round(q, 3), round(c, 3), round(m, 3))
            nu = rng.dirichlet(np.ones(3))
            nu = 0.02 + 0.94 * nu
            nu = nu / nu.sum()
            Ht = hessian(lambda qq: g_type(psi, qq, nu, lam), q)
            st = structure(Ht)
            for k, (wm, wt) in enumerate(zip(sm, st)):
                if k == 1:
                    worst_mag[k] = max(worst_mag[k], wm)
                    worst_typ[k] = max(worst_typ[k], wt)
                else:
                    worst_mag[k] = min(worst_mag[k], wm)
                    worst_typ[k] = min(worst_typ[k], wt)
        print(f" Lam={{-1,{a},1}}")
        print(f"  magnetization slice W_h (h = c tau^2, c~U[-3,3], m~U[-.6,.6]): min eig {worst_mag[0]:.3e}, "
              f"max offdiag {worst_mag[1]:.3e}, min row sum {worst_mag[2]:.3e}; negative eigenvalue at {neg_mag}/{npts} points")
        if ex is not None:
            print(f"    most negative: eig {ex[0]:.3e} at q={ex[1]}, c={ex[2]}, m={ex[3]}")
        print(f"  type slice g_nu: min eig {worst_typ[0]:.3e}, max offdiag {worst_typ[1]:.3e}, min row sum {worst_typ[2]:.3e}")


# ---------------- one-height (replica-symmetric) paths ----------------
zR, wR = hermegauss(160)
wR = wR / wR.sum()


def rs_psi(q, f, lam):
    e = np.sqrt(2 * q) * zR[:, None] * lam - q * lam ** 2 + f
    X = logsumexp(e, axis=1)
    P = np.exp(e - X[:, None])
    return -(wR @ X), -(wR @ P)


def rs_g(q, nu, lam, f0=None):
    def obj(fr):
        f = np.concatenate([[0.0], fr])
        v, gr = rs_psi(q, f, lam)
        return -(v + nu @ f), -(gr + nu)[1:]
    x0 = np.zeros(len(lam) - 1) if f0 is None else f0
    res = minimize(obj, x0, jac=True, method='BFGS', options={'gtol': 1e-14, 'maxiter': 2000})
    return -res.fun, res.x


def tilt(f, q, lam):
    """Random law mu_{f + sqrt(2q) Z tau} on Lam (rows: Gauss-Hermite nodes)."""
    e = np.sqrt(2 * q) * zR[:, None] * lam + f
    return np.exp(e - logsumexp(e, axis=1)[:, None])


def field_of_type(nu, q, lam, f0):
    def obj(fr):
        f = np.concatenate([[0.0], fr])
        e = np.sqrt(2 * q) * zR[:, None] * lam + f
        X = logsumexp(e, axis=1)
        return wR @ X - nu @ f, ((wR @ np.exp(e - X[:, None])) - nu)[1:]
    res = minimize(obj, f0, jac=True, method='BFGS', options={'gtol': 1e-14, 'maxiter': 3000})
    return res.x


def U_rs(nu, q, lam, f0):
    fr = field_of_type(nu, q, lam, f0)
    P = tilt(np.concatenate([[0.0], fr]), q, lam)
    return wR @ ((P @ lam) ** 2), fr


def rs_tests(rng):
    print("\n== One-height paths (replica symmetric), 160 Gauss-Hermite nodes")
    worst = (np.inf, None)
    for a in np.linspace(-0.95, 0.95, 13):
        lam = np.array([-1.0, a, 1.0])
        for _ in range(40):
            nu = rng.dirichlet(np.ones(3) * 0.7)
            if nu.min() < 1e-3:
                continue
            for q in (0.05, 0.2, 0.5, 1, 2, 4, 8):
                hh = 1e-3 * max(q, 0.2)
                v0, x = rs_g(q, nu, lam)
                vp, _ = rs_g(q + hh, nu, lam, x)
                vm, _ = rs_g(q - hh, nu, lam, x)
                d2 = (vp + vm - 2 * v0) / hh ** 2
                if d2 < worst[0]:
                    worst = (d2, (round(a, 3), np.round(nu, 3), q))
    print(f" min over a in [-0.95,0.95] (13 values), types, q in {{0.05,...,8}} of d^2 g_nu/dq^2: {worst[0]:.3e} at (a, nu, q) = {worst[1]}")
    worst = (np.inf, None)
    for a in np.linspace(-0.9, 0.9, 7):
        lam = np.array([-1.0, a, 1.0])
        for _ in range(60):
            nu = rng.dirichlet(np.ones(3))
            if nu.min() < 0.02:
                continue
            d = rng.normal(size=3)
            d -= d.mean()
            d /= np.abs(d).sum()
            for q in (0.1, 0.5, 2, 5):
                t = 1e-3
                u0, fr = U_rs(nu, q, lam, np.zeros(2))
                up, _ = U_rs(nu + t * d, q, lam, fr)
                um, _ = U_rs(nu - t * d, q, lam, fr)
                c = (up + um - 2 * u0) / t ** 2
                if c < worst[0]:
                    worst = (c, (round(a, 3), np.round(nu, 3), np.round(d, 3), q))
    print(f" convexity of nu' -> U(q,nu') on the simplex: min directional 2nd derivative {worst[0]:.3e} at (a, nu, dir, q) = {worst[1]}")
    res = []
    for a in (-0.6, 0.0, 0.3, 0.8):
        lam = np.array([-1.0, a, 1.0])
        for _ in range(25):
            nu = rng.dirichlet(np.ones(3))
            if nu.min() < 0.03:
                continue
            q = rng.choice([0.2, 1.0, 3.0])
            fr = field_of_type(nu, q, lam, np.zeros(2))
            f = np.concatenate([[0.0], fr])

            def nux(x):
                return wR @ tilt(f + x * lam, q, lam)
            m0 = nu @ lam

            def xz(zz):
                return brentq(lambda x: nux(x) @ lam - zz, -40, 40)
            hh = 2e-3
            Nn = [nux(xz(m0 + k * hh)) for k in (-1, 0, 1)]
            nupp = (Nn[2] + Nn[0] - 2 * Nn[1]) / hh ** 2
            t = 1e-4 / np.abs(nupp).sum()
            up, _ = U_rs(nu + t * nupp, q, lam, fr)
            um, _ = U_rs(nu - t * nupp, q, lam, fr)
            DUn = (up - um) / (2 * t)
            Uc = [U_rs(n, q, lam, fr)[0] for n in Nn]
            d2c = (Uc[2] + Uc[0] - 2 * Uc[1]) / hh ** 2
            res.append((DUn, d2c, d2c - DUn))
    res = np.array(res)
    print(f" row-sum split along the fixed-field curve ({len(res)} points):")
    print(f"   curvature term DU.nu''(z): min {res[:,0].min():.3e}, max {res[:,0].max():.3e} (positive = works against convexity)")
    print(f"   curve term d^2/dz^2 U(nu(z)) (>= 0 by the 1D argument): min {res[:,1].min():.3e}")
    print(f"   b'D^2U b = curve term - curvature term: min {res[:,2].min():.3e}")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    print(f"npts_r1={NP1} npts_r2={NP2} seed={SEED}")
    hessian_tests(1, NP1, rng)
    hessian_tests(2, NP2, rng)
    rs_tests(rng)
