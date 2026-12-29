"""Block (vector) sites: Lam a finite subset of R^D, cavity field isotropic N(0, q I_D) (scalar overlap),
as for R in Lam^{p/D} seen as a vector in R^p.  notes/paper5_notes.tex, rem:sphere.

  psi(q; y) = -E log int int exp( sqrt2 <w, tau> - q(1)|tau|^2 + <y, tau> ) dmu dR      (mu uniform on Lam)
  g_m(q)    = sup_y  psi(q; y) + <y, m>        (vector-magnetization slice, m in R^D)

r-level cascade with zeta_l = l/(r+1), heights q_0 < ... < q_r = q(1).  Hessian of q -> g_m(q) by central
finite differences (step 2e-3); reports the smallest eigenvalue over random (q, m), with m = 0.85 * (random
convex combination of Lam), and the same for the unsliced functional psi(q; y) at a random fixed field y.
Sanity: product sets (square, cube) factorise into Ising slices, convex by Boursier-Mourrat Prop. 6.10.

Usage: python3 p5_spherecvx.py D r N npts seed      (N = Gauss-Hermite nodes per axis)
"""
import sys
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import logsumexp

D, R, N, NPT, SEED = (int(a) for a in sys.argv[1:6])
z1, w1 = hermegauss(N)
w1 = w1 / w1.sum()
grids = np.meshgrid(*([z1] * D), indexing='ij')
Z = np.stack(grids, -1).reshape(-1, D)
WZ = np.ones(1)
for _ in range(D):
    WZ = np.multiply.outer(WZ, w1)
WZ = WZ.reshape(-1)
M = len(WZ)
zeta = np.arange(1, R + 1) / (R + 1.0)


def psi(q, y, L):
    inc = np.maximum(np.diff(np.concatenate([[0.0], q])), 0)
    x = 0.0
    for l in range(R + 1):
        sh = [1] * (R + 1)
        sh[l] = M
        x = x + np.sqrt(2 * inc[l]) * Z.reshape(sh + [D])
    e = np.einsum('...d,kd->...k', x, L) - q[-1] * (L ** 2).sum(1) + L @ y
    lse = logsumexp(e, axis=-1)
    X = lse - np.log(len(L))
    P = np.exp(e - lse[..., None])
    Ws = []
    for l in range(R, 0, -1):
        sh = [1] * X.ndim
        sh[l] = M
        wl = WZ.reshape(sh)
        a = zeta[l - 1] * X
        mx = a.max(axis=l, keepdims=True)
        S = (wl * np.exp(a - mx)).sum(axis=l, keepdims=True)
        Ws.append(wl * np.exp(a - mx) / S)
        X = (mx + np.log(S)).squeeze(l) / zeta[l - 1]
    sh0 = [1] * X.ndim
    sh0[0] = M
    W0 = WZ.reshape(sh0)
    val = (W0 * X).sum()
    Wt = W0.reshape([M] + [1] * R)
    for W in reversed(Ws):
        Wt = Wt * W.reshape(W.shape + (1,) * (R + 1 - W.ndim))
    mean = (Wt[..., None] * (P @ L)).reshape(-1, D).sum(0)
    return -val, -mean


def g(q, m, L, y0):
    def obj(y):
        v, gr = psi(q, y, L)
        return -(v + y @ m), -(gr + m)
    r = minimize(obj, y0, jac=True, method='BFGS', options={'gtol': 1e-12, 'maxiter': 2000})
    return -r.fun, r.x


def hess(F, q, e=2e-3):
    n = len(q)
    H = np.zeros((n, n))
    I = np.eye(n) * e
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = (F(q + I[i] + I[j]) - F(q + I[i] - I[j]) - F(q - I[i] + I[j])
                                 + F(q - I[i] - I[j])) / (4 * e * e)
    return H


def poly(k, ph=0.0):
    t = ph + 2 * np.pi * np.arange(k) / k
    return np.stack([np.cos(t), np.sin(t)], 1)


def sets(D):
    if D == 2:
        return {
            'square (product of two Ising, sanity)': poly(4, np.pi / 4),
            'triangle (Z3 orbit, 3-state Potts)': poly(3),
            'pentagon (Z5 orbit)': poly(5),
            '12-gon (approximates the circle U(1))': poly(12),
            'scalene triangle on the circle (no symmetry)': np.stack([np.cos([0, 2.0, 3.6]), np.sin([0, 2.0, 3.6])], 1),
            '4 random points on the circle': np.stack([np.cos([0.3, 1.4, 3.0, 4.4]), np.sin([0.3, 1.4, 3.0, 4.4])], 1),
            'quadrilateral, not on a circle, all points extreme': np.array([[1, 0], [0, 1], [-1, 0], [0, -0.4]]),
            'triangle plus its centre (centre not extreme)': np.vstack([poly(3), [[0, 0]]]),
            'collinear {-1,0,1} (the scalar case)': np.array([[-1, 0], [0, 0], [1, 0.0]]),
        }
    ph = (1 + np.sqrt(5)) / 2
    ico = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            ico += [[0, s1, s2 * ph], [s1, s2 * ph, 0], [s2 * ph, 0, s1]]
    ico = np.array(ico, float)
    ico /= np.linalg.norm(ico[0])
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    rng = np.random.default_rng(5)
    rnd = rng.normal(size=(5, 3))
    rnd /= np.linalg.norm(rnd, axis=1)[:, None]
    return {
        'cube vertices (product of three Ising, sanity)': np.array([[a, b, c] for a in (1, -1) for b in (1, -1)
                                                                    for c in (1, -1)]) / np.sqrt(3),
        'tetrahedron (A4 orbit, 4-state Potts)': tet,
        'octahedron (+-e_i)': np.vstack([np.eye(3), -np.eye(3)]),
        'icosahedron (A5 orbit)': ico,
        '5 random points on the sphere': rnd,
        'tetrahedron plus its centre (centre not extreme)': np.vstack([tet, [[0, 0, 0]]]),
    }


rng = np.random.default_rng(SEED)
print(f"D={D}, r={R}, {N} Gauss-Hermite nodes per axis, up to {NPT} points per set, seed {SEED}", flush=True)
for name, L in sets(D).items():
    worst, worstf, neg, tot = np.inf, np.inf, 0, 0
    for it in range(NPT):
        q = np.sort(rng.uniform(0.2, 2.5, R + 1))
        if R > 0 and np.min(np.diff(q)) < 0.2:
            continue
        m = 0.85 * rng.dirichlet(np.ones(len(L))) @ L
        _, y0 = g(q, m, L, np.zeros(D))
        H = hess(lambda qq: g(qq, m, L, y0)[0], q)
        e = np.linalg.eigvalsh(H).min()
        worst = min(worst, e)
        neg += e < 0
        tot += 1
        yf = rng.normal(size=D) * 2.5
        Hf = hess(lambda qq: psi(qq, yf, L)[0], q)
        worstf = min(worstf, np.linalg.eigvalsh(Hf).min())
    print(f"  {name:52s} slice g_m: min eig {worst: .3e}, negative at {neg}/{tot} | "
          f"unsliced psi(.;y), |y|~2.5: min eig {worstf: .3e}", flush=True)
