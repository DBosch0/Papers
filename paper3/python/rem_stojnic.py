"""Checks of Stojnic's fully lifted random duality theory (arXiv 2311.18092, 2311.18097, 2312.00070, 2312.00071) for paper3.tex, rem:cube1rsb.

(1) The interpolation identity (2311.18092, Thm 1; restated as 2311.18097, Thm 2) at r = 1, n = m = 1, s = +-1, by tensor
    Gauss-Hermite quadrature, against a finite difference in t. The identity is correct; the exact limit is not a consequence of it
    (2311.18097, Thm 3 ASSUMES that the overlaps concentrate along the path).
(2) Hypercube at alpha = 1 (there his normalisation equals ours): the plain second-moment upper bound of cor:secmom(b), recomputed
    independently of rem_cubesm.py. Pairs at overlap rho have rate
        inf over Gram matrices K with diagonal <= s of (alpha/2)[tr(Sigma^-1 K)/alpha - 2 - log det(K/alpha) + log det Sigma].
    This is convex in K and symmetric, so the infimum has equal diagonal entries, equal to s; one variable (off-diagonal) is left.
(3) His functional (2312.00071, eq. (92)) for the negative Hopfield form at r = 3 (p3 = q3 = 0) and r = 4 (p4 = q4 = 0), at the
    parameters of his Table 2, and the stationary points found from there. Table 2 lists c4, c3, c2 from left to right.
Run from code/:  python3 rem_stojnic.py > ../results/rem_stojnic.log      (under a minute)
"""
import itertools
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import brentq, root
from scipy.stats import norm

# ---------------------------------------------------------------- (1)
X = np.array([1., -.7, .4]); Y = np.array([.9, -.5, .6]); BETA = .8

def interp(t, p1, q1, m1, s, N=10):
    """psi(t) and the right-hand side of the identity; p0 = q0 = 1."""
    z, w = hermegauss(N); w = w / w.sum()
    a, b, c = np.sqrt([1 - p1*q1, p1*q1]), np.sqrt([1 - p1, p1]), np.sqrt([1 - q1, q1])
    O = np.array(list(itertools.product(range(N), repeat=4))); I = np.array(list(itertools.product(range(N), repeat=3)))
    wO, wI, zO, zI = np.prod(w[O], 1), np.prod(w[I], 1), z[O], z[I]
    XX, YY = np.meshgrid(X, Y, indexing='ij'); ax, ay = abs(XX), abs(YY)
    st, s1 = np.sqrt(t), np.sqrt(1 - t); e = (slice(None), None, None)
    psi = D1 = D2 = 0.
    inner = s1*ax*YY*b[0]*zI[:, 0][e] + st*ax*ay*a[0]*zI[:, 1][e] + s1*ay*XX*c[0]*zI[:, 2][e]
    for k in range(0, len(O), 500):
        o, wo = zO[k:k+500], wO[k:k+500]
        outer = st*o[:, 0][e]*XX*YY + s1*ax*YY*b[1]*o[:, 1][e] + st*ax*ay*a[1]*o[:, 2][e] + s1*ay*XX*c[1]*o[:, 3][e]
        A = np.exp(BETA*(outer[:, None] + inner[None]))
        C = A.sum(-1); Cs = C**s; Z = Cs.sum(-1); Zm = Z**m1; EZ = (Zm*wI).sum(1)
        psi += (wo*np.log(EZ)).sum()/(BETA*abs(s)*m1)
        g0 = A*(Cs/C/Z[..., None])[..., None]; W = Zm*wI/EZ[:, None]
        m = [(g0*f).sum((-1, -2)) for f in (ax*ay, ax*YY, XX*ay, XX*YY)]
        g1 = [(W*u*u).sum(1) for u in m]; g2 = [(W*u).sum(1)**2 for u in m]
        D1 += (wo*(g1[0] - g1[1] - g1[2] + g1[3])).sum()
        D2 += (wo*(p1*q1*g2[0] - p1*g2[1] - q1*g2[2] + g2[3])).sum()
    return psi, np.sign(s)*BETA/2*(-s*(1 - m1)*D1 - s*m1*D2)

# ---------------------------------------------------------------- (2)
def second_moment(al=1.0, npts=6000):
    F1 = lambda s: .5*al*(s/al - 1 - np.log(s/al))
    fm = brentq(lambda s: F1(s) - np.log(2), 1e-9, al - 1e-9)
    d = np.concatenate([np.logspace(-9, -2, npts), np.linspace(.01, .5, npts)]); rho = 1 - 2*d
    h = -(d*np.log(d) + (1 - d)*np.log(1 - d))
    def F2(s):
        t = s/al; lo, hi = -t*np.ones_like(rho), t*np.ones_like(rho); g = (5**.5 - 1)/2
        f = lambda c: .5*al*((2*t - 2*rho*c)/(1 - rho**2) - 2 - np.log(t*t - c*c) + np.log(1 - rho**2))
        for _ in range(120):
            c1, c2 = hi - g*(hi - lo), lo + g*(hi - lo); m = f(c1) < f(c2)
            hi, lo = np.where(m, c2, hi), np.where(m, lo, c1)
        return f((lo + hi)/2)
    E = lambda s: np.log(2) - h + F2(s) - 2*F1(s)
    lo, hi = fm, .9*al
    for _ in range(50):
        mid = (lo + hi)/2
        lo, hi = (lo, mid) if E(mid).min() > -1e-9 else (mid, hi)
    return np.sqrt(fm), np.sqrt(hi), rho[np.argmin(E(lo))]

# ---------------------------------------------------------------- (3)
def lse(M, ax):
    m = M.max(ax, keepdims=True); return (m + np.log(np.exp(M - m).sum(ax, keepdims=True))).squeeze(ax)

def psi4(v, N=70):
    p2, p3, q2, q3, c2, c3, c4, g = v
    x, w = hermegauss(N); lw = np.log(w/w.sum())
    u = np.sqrt(q2 - q3)*x[None, :] + np.sqrt(q3)*x[:, None]
    a, b = c2*np.sqrt(1 - q2), c2*u
    L = a*a/2 + np.logaddexp(b + norm.logcdf(a + b/a), -b + norm.logcdf(a - b/a))
    B = lse(lse(L*c3/c2 + lw[None, :], 1)*c4/c3 + lw, 0)/c4
    T1 = 2*g; T2 = T1 + c2*(1 - p2); T3 = T2 + c3*(p2 - p3); T4 = T3 + c4*p3
    return (.5*((1 - p2*q2)*c2 + (p2*q2 - p3*q3)*c3 + p3*q3*c4) - B + g
            + .5*(np.log(T2/T1)/c2 + np.log(T3/T2)/c3 + np.log(T4/T3)/c4))

def psi3(v, N=70):
    p2, q2, c2, c3, g = v                     # p3 = q3 = 0: c4 drops out
    return psi4(np.array([p2, 0., q2, 0., c2, c3, c3, g]), N)

def grad(f, v, h=1e-5):
    r = []
    for i in range(len(v)):
        d = np.zeros(len(v)); d[i] = h*max(abs(v[i]), .05); r.append((f(v + d) - f(v - d))/(2*d[i]))
    return np.array(r)

def report(name, f, v):
    s = root(lambda y: grad(f, y), v, tol=1e-10).x
    print(f"    {name}: table point {f(v):.6f}, |grad|_max {abs(grad(f, v)).max():.1e}; stationary point {f(s):.7f} "
          f"(N=110 nodes: {f(s, 110):.7f}), |grad|_max {abs(grad(f, s)).max():.1e}\n        at {np.round(s, 4)}")
    return f(s)

if __name__ == "__main__":
    np.set_printoptions(suppress=True, linewidth=160)
    print("(1) interpolation identity, r=1, n=m=1, t=1/2")
    for s in (1., -1.):
        P = dict(p1=.6, q1=.35, m1=.45, s=s); h = 1e-3
        fd = (interp(.5 + h, **P)[0] - interp(.5 - h, **P)[0])/(2*h)
        print(f"    s={s:+.0f}: finite difference {fd:.8f}, identity {interp(.5, **P)[1]:.8f}")
    print("(2) hypercube, alpha=1")
    for n in (3000, 6000):
        fm, sm, rho = second_moment(npts=n)
        print(f"    grid 2x{n}: first-moment lower bound {fm:.7f}, plain second-moment upper bound {sm:.7f}, binding overlap {rho:.4f}")
    print("(3) functional of arXiv 2312.00071, negative Hopfield form, alpha=1")
    v3 = report("r=3 (p2,q2,c2,c3,gamma)", psi3, np.array([.5722, .0599, 2.2264, 10.54, .1748]))
    v4 = report("r=4 (p2,p3,q2,q3,c2,c3,c4,gamma)", psi4, np.array([.6836, .3639, .1282, .0107, 2.1306, 5.07, 27.98, .1766]))
    r2 = np.array([.303, .030, 2.6916, 2.6916, .1654]); report("r=3, embedded r=2 solution c2=c3", psi3, r2)
    print(f"    r=4 value minus plain upper bound: {v4 - sm:+.2e};  r=3 value minus plain upper bound: {v3 - sm:+.2e}")
