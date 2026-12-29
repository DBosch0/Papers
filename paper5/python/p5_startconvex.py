"""Counterexamples to a multi-dimensional version of Boursier-Mourrat's Lemma 6.9(1)
(convexity in the starting point of the magnetization process) for the type process of
notes/paper5_notes.tex, sec:ctype (rem:startconvex).  Lam = {-1, a, 1}, uniform mu.

Single strip with zeta = 0 (one height q): starting type nu' corresponds to the field f with
E[mu_{f + sqrt(2q) Z tau}] = nu' (the tau^2 terms are absorbed in f), and
  u_phi(nu') = E[ phi(mu_{f + sqrt(2q) Z tau}) ].
Two heights q_0 < q_1 (zeta_1 = 1/2): U_i(q, nu') = level-i overlap E<tau^1 tau^2>_i at the
optimal field for the type nu', i.e. the gradient d g_nu / d q_i divided by the cell length.

Midpoint second differences (u(nu+t d) + u(nu-t d) - 2u(nu))/t^2 at several t and two grids.
 (a) phi(nu) = (<c,nu> - c0)_+                  (a convex function of the type)
 (b) phi(nu) = |m_nu - c0| and sqrt(0.01 + (m_nu - c0)^2)   (convex functions of the magnetization)
 (c) U_0 at two heights, along a transverse direction d and along the direction of motion b
     (tangent of x -> type of the field f* + x tau).
 (d) control: phi = m^2 in a single strip, random scan.

Usage: python3 p5_startconvex.py
"""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import logsumexp

# ---------- single strip, trapezoid grid in Z ----------
G = {}


def grid(n, L):
    z = np.linspace(-L, L, n)
    w = np.exp(-z ** 2 / 2)
    G['z'], G['w'] = z, w / w.sum()


def tilt(f, q, lam):
    e = np.sqrt(2 * q) * G['z'][:, None] * lam + f
    return np.exp(e - logsumexp(e, axis=1)[:, None])


def field(nu, q, lam, f0):
    z, w = G['z'], G['w']

    def obj(fr):
        f = np.concatenate([[0.0], fr])
        e = np.sqrt(2 * q) * z[:, None] * lam + f
        X = logsumexp(e, axis=1)
        return w @ X - nu @ f, ((w @ np.exp(e - X[:, None])) - nu)[1:]
    r = minimize(obj, f0, jac=True, method='BFGS', options={'gtol': 1e-15, 'maxiter': 5000})
    return r.x


def u1(nu, q, lam, phi, f0):
    fr = field(nu, q, lam, f0)
    return G['w'] @ phi(tilt(np.concatenate([[0.0], fr]), q, lam)), fr


def second_diff(F, nu, d, t, f0):
    u0, fr = F(nu, f0)
    up, _ = F(nu + t * d, fr)
    um, _ = F(nu - t * d, fr)
    return (up + um - 2 * u0) / t ** 2


def single_strip_case(label, a, nu, d, q, phi):
    lam = np.array([-1.0, a, 1.0])
    nu = np.asarray(nu, float)
    nu = nu / nu.sum()
    d = np.asarray(d, float)
    d = d - d.mean()
    print(f" {label}: a={a}, nu={np.round(nu,3)}, d={np.round(d,3)}, q={q}")
    for n, L in ((24001, 12.0), (96001, 14.0)):
        grid(n, L)
        vals = [second_diff(lambda x, f0: u1(x, q, lam, lambda P: phi(P, lam), f0), nu, d, t, np.zeros(2))
                for t in (0.01, 0.03, 0.06)]
        print(f"   grid {n} pts on [-{L},{L}]: second differences at t=0.01,0.03,0.06: "
              + ", ".join(f"{v:.4e}" for v in vals))


# ---------- two heights, Gauss-Hermite ----------
def two_heights(N):
    z, wz = hermegauss(N)
    wz = wz / wz.sum()
    zeta = 0.5

    def parts(q, f, lam):
        x = np.sqrt(2 * q[0]) * z[:, None] + np.sqrt(2 * (q[1] - q[0])) * z[None, :]
        e = x[..., None] * lam - q[1] * lam ** 2 + f
        X = logsumexp(e, axis=-1)
        P = np.exp(e - X[..., None])
        a = zeta * X
        mx = a.max(1, keepdims=True)
        S = (wz[None, :] * np.exp(a - mx)).sum(1, keepdims=True)
        W1 = wz[None, :] * np.exp(a - mx) / S
        X1 = (mx + np.log(S))[:, 0] / zeta
        grad = (wz[:, None, None] * W1[..., None] * P).sum((0, 1))
        return -(wz @ X1), -grad, P, W1

    def fstar(q, nu, lam, f0):
        def obj(fr):
            f = np.concatenate([[0.0], fr])
            v, g, _, _ = parts(q, f, lam)
            return -(v + nu @ f), -(g + nu)[1:]
        return minimize(obj, f0, jac=True, method='BFGS', options={'gtol': 1e-14, 'maxiter': 3000}).x

    def U(q, nu, lam, f0):
        fr = fstar(q, nu, lam, f0)
        _, _, P, W1 = parts(q, np.concatenate([[0.0], fr]), lam)
        ml = P @ lam
        M1 = (W1 * ml).sum(1)
        return np.array([wz @ (M1 ** 2), wz @ ((W1 * ml ** 2).sum(1))]), fr
    return parts, fstar, U


if __name__ == "__main__":
    print("(a) convex function of the type, single strip")
    single_strip_case("phi=(<c,nu>-c0)_+, c=(-1.52,1.05,2.02), c0=-0.55", -0.567,
                      [0.688, 0.191, 0.121], [-0.042, -0.458, 0.5], 0.5,
                      lambda P, lam: np.maximum(P @ np.array([-1.52, 1.05, 2.02]) + 0.55, 0))
    print("(b) convex functions of the magnetization, single strip")
    single_strip_case("phi=|m-c0|, c0=-0.52", 0.028, [0.685, 0.043, 0.272], [0.136, -0.5, 0.364], 2.0,
                      lambda P, lam: np.abs(P @ lam + 0.52))
    single_strip_case("phi=sqrt(0.01+(m-c0)^2), c0=-0.52", 0.028, [0.685, 0.043, 0.272], [0.136, -0.5, 0.364], 2.0,
                      lambda P, lam: np.sqrt(0.01 + (P @ lam + 0.52) ** 2))
    print("(c) U_0 = level-0 overlap at two heights q=(1.14,2.09), a=0.187, nu=(0.399,0.117,0.484)")
    for N in (80, 140):
        parts, fstar, U = two_heights(N)
        lam = np.array([-1.0, 0.187, 1.0])
        q = np.array([1.14, 2.09])
        nu = np.array([0.399, 0.117, 0.484])
        nu = nu / nu.sum()
        d = np.array([0.25, -0.5, 0.25])
        fr = fstar(q, nu, lam, np.zeros(2))
        f = np.concatenate([[0.0], fr])
        h = 1e-4
        b = (-parts(q, f + h * lam, lam)[1] + parts(q, f - h * lam, lam)[1]) / (2 * h)
        b = b / np.abs(b).sum()
        for name, e in (("transverse d=(0.25,-0.5,0.25)", d), (f"motion b={np.round(b,3)}", b)):
            vals = [second_diff(lambda x, f0: U(q, x, lam, f0), nu, e, t, fr)[0] for t in (0.01, 0.02, 0.04)]
            print(f"   {N} nodes, U_0 along {name}: t=0.01,0.02,0.04: " + ", ".join(f"{v:.4e}" for v in vals))
    print("(d) control: phi=m^2, single strip, random scan (24001-pt grid, t in {0.02,0.05})")
    grid(24001, 12.0)
    rng = np.random.default_rng(11)
    worst, n = np.inf, 0
    for it in range(150):
        a = rng.uniform(-0.95, 0.95)
        lam = np.array([-1.0, a, 1.0])
        nu = rng.dirichlet(np.ones(3))
        t = rng.choice([0.02, 0.05])
        d = rng.normal(size=3)
        d -= d.mean()
        d /= np.abs(d).sum()
        if (nu - t * d).min() < 0.02 or (nu + t * d).min() < 0.02:
            continue
        q = rng.choice([0.1, 0.5, 2.0, 5.0])
        v = second_diff(lambda x, f0: u1(x, q, lam, lambda P: (P @ lam) ** 2, f0), nu, d, t, np.zeros(2))
        worst = min(worst, v)
        n += 1
    print(f"   {n} points: min second difference {worst:.4e}")
