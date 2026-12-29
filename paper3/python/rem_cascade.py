"""One-level cascade functional for random spherical codes (Paper III notes, sec:cascade, lem:laplace, thm:cascade).

k = 1, Q_L = Q_R = 1, alpha = n/p = 2, M = e^{gamma p} codewords, Haar-rotated landscape Phi_i(y) = sqrt(n)|y + b_i| with
|b_i| = beta sqrt(n) (beta = 0 is the pure code of prop:code).  Per unit of n, the limit of the cascade functional
    P_1(kappa, a)/n = -(1/(kappa n)) log E exp(-kappa V_0^a) + kappa a / 2
is (lem:laplace)
    psi(kappa, a) = min over r, rho, x, z of
        z - sqrt(a rho / alpha) x + [ I(r)/alpha + (rho - 1 - log rho)/(2 alpha) + (C(x) + J(z, r) - gamma)_+ / alpha ] / kappa
      + kappa a / 2,
with I(r) = (alpha/2)(r - 1 - log r), C(x) = -(1/2) log(1 - x^2), and J(z, r) the angular rate (see rem_coupled.py).
For the pure code J(z, r) = 0 if z >= sqrt(r), +infinity otherwise.

The script evaluates sup_kappa inf_a psi by brute force (no use of the analytic reduction of thm:cascade), compares it with
the first-moment value x_FM, with the dual formula sup_mu inf_z [z + mu (Lambda(z) - gamma)], and with the closed forms of
the saddle point (kappa* = -Lambda'(x_FM)/alpha), and checks convexity of Lambda on a grid.

Usage: python rem_cascade.py [gamma]
"""
import sys
import numpy as np
from scipy import optimize
from rem_coupled import alpha, I_rad, J_ang, total_rate, limit_FM

C_cap = lambda x: -0.5 * np.log1p(-x * x)


def J(z, r, beta):
    if beta == 0:
        return 0.0 if z >= np.sqrt(r) else np.inf
    return J_ang(z, r, beta)


def psi(kappa, a, gamma, beta):
    """Brute-force evaluation of psi(kappa, a): minimise over (r, rho, x, z)."""
    def obj(w):
        r, rho, x = np.exp(w[0]), np.exp(w[1]), np.tanh(w[2])
        z = np.sqrt(r) if beta == 0 else w[3]   # pure code: z >= sqrt(r) is a hard constraint, and z = sqrt(r) is optimal
        Jz = J(z, r, beta)
        if not np.isfinite(Jz):
            return 1e6 + (np.sqrt(r) - z) * 1e3
        pen = I_rad(r) / alpha + (rho - 1 - np.log(rho)) / (2 * alpha) + max(C_cap(x) + Jz - gamma, 0.0) / alpha
        return z - np.sqrt(a * rho / alpha) * x + pen / kappa
    best = np.inf
    for w0 in ([-0.3, 0.3, 0.5, 0.7], [0.0, 0.0, 0.2, 1.0], [-0.6, 0.6, 1.0, 0.5], [-0.2, 0.2, 0.3, 0.9]):
        r = optimize.minimize(obj, w0, method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-14, 'maxiter': 20000})
        best = min(best, r.fun)
    return best + kappa * a / 2


def saddle(gamma, beta):
    inner = lambda k: optimize.minimize_scalar(lambda a: psi(k, a, gamma, beta), bounds=(0, 5), method='bounded',
                                               options={'xatol': 1e-10})
    r = optimize.minimize_scalar(lambda k: -inner(k).fun, bounds=(0.05, 3), method='bounded', options={'xatol': 1e-9})
    return -r.fun, r.x, inner(r.x).x


def Lam(z, gamma, beta):
    if beta == 0:
        return I_rad(z * z) if z < 1 else 0.0
    return total_rate(z, beta)[0]


def dual(gamma, beta):
    zs = np.linspace(0.3, 1.0 if beta == 0 else np.sqrt(1 + beta ** 2), 4000)
    L = np.array([Lam(z, gamma, beta) for z in zs])
    g = lambda mu: np.min(zs + mu * (L - gamma))
    r = optimize.minimize_scalar(lambda mu: -g(mu), bounds=(0, 50), method='bounded', options={'xatol': 1e-12})
    return -r.fun, r.x, zs, L


if __name__ == '__main__':
    gamma = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
    print(f"# rem_cascade.py alpha={alpha} gamma={gamma}")
    for beta in (0.0, 0.5):
        if beta == 0:
            s = optimize.brentq(lambda s: alpha / 2 * (s - 1 - np.log(s)) - gamma, 1e-9, 1 - 1e-12, xtol=1e-15)
            xfm = np.sqrt(s)
            k_cf = (1 - s) / np.sqrt(s)
            a_cf = np.expm1(2 * gamma) / (alpha * k_cf ** 2)
        else:
            xfm = limit_FM(gamma, beta)[0]
        sv, ks, as_ = saddle(gamma, beta)
        dv, mu, zs, L = dual(gamma, beta)
        d2 = np.diff(L, 2)
        conv = bool(np.all(d2[np.isfinite(d2)] > -1e-9))
        print(f"beta={beta}:")
        print(f"  first-moment value x_FM                   {xfm:.10f}")
        print(f"  cascade saddle sup_kappa inf_a psi         {sv:.10f}   at kappa*={ks:.5f} (one minimising a: {as_:.5f}; the minimiser in a is not unique)")
        print(f"  dual sup_mu inf_z [z + mu(Lambda - gamma)]  {dv:.10f}   (grid of 4000 points)")
        print(f"  kappa* from -Lambda'(x_FM)/alpha           {(-(Lam(xfm + 1e-6, gamma, beta) - Lam(xfm - 1e-6, gamma, beta)) / 2e-6 / alpha):.5f}")
        if beta == 0:
            print(f"  closed forms: kappa*=(1-s)/sqrt(s)={k_cf:.5f}, smallest minimising a=(e^(2 gamma)-1)/(alpha kappa*^2)={a_cf:.5f}")
        print(f"  Lambda convex on the grid                  {conv}")
        # condition (C) of prop:liftcode: (1/2) log(1 + alpha kappa*^2 Q_L) >= I(r*), with Q_L = 1 and r* the radial optimiser at x_FM
        if beta == 0:
            rstar = s
        else:
            rstar = limit_FM(gamma, beta)[1]
        print(f"  condition (C): (1/2)log(1+alpha kappa*^2) = {0.5 * np.log1p(alpha * ks ** 2):.5f} >= I(r*) = {I_rad(rstar):.5f}"
              f"  (r* = {rstar:.5f}): {0.5 * np.log1p(alpha * ks ** 2) >= I_rad(rstar)}")
        print(f"  psi(kappa*, Q_L=1) = {psi(ks, 1.0, gamma, beta):.10f}")
        print(f"  free tilt below Q_L: psi(kappa*, 0.3) = {psi(ks, 0.3, gamma, beta):.6f} (exceeds the limit x_FM: not a bound)")
