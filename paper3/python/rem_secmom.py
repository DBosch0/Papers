"""Two-replica (second-moment) condition of thm:secmom (Paper III notes, sec:secmom: prop:fixedcode, rem:secmomfail).

Model: k = 1, Q_L = Q_R = 1, f = 0, I_L the sphere, so Phi(y) = sqrt(n)|y| and {Phi(XR) <= sqrt(s) n} = {|XR|^2 <= s n}.
Rates per unit of p, alpha = n/p:
  I(s)    = (alpha/2)(s - 1 - log s)                      one point, |y|^2 <= s n, y ~ N(0, I_n)
  R2(s,q) = alpha sup_{u>=0} [ (1/2) log((1+u)^2 - u^2 q^2) - u s ]
            two points with correlation q (exact exponent of P(|y|^2 + |y'|^2 <= 2 s n), Cramer; by symmetry and convexity it is
            also the exponent of P(|y|^2 <= s n, |y'|^2 <= s n))
  pair entropies (per p) relative to M^2:  random spherical code  -C(q) = (1/2) log(1 - q^2)
                                            hypercube {+-1}^p      -I_bin(q), I_bin(q) = ((1+q)/2) log(1+q) + ((1-q)/2) log(1-q)
The second moment is sharp at level s iff  E(q) := ent(q) + R2(s,q) - 2 I(s) >= 0 for all q in (0,1].
Part 1: spherical codes. The minimum of E over q changes sign exactly at the Marchenko--Pastur edge s = 1 - alpha^{-1/2}
        (prop:fixedcode proves the '>=' side with u fixed at (1-s)/s; the second-order term gives the '<' side).
Part 2: hypercube at the first-moment level s_gamma, gamma = log 2 (I(s_gamma) = log 2): min_q E < 0 for every alpha tested,
        attained near q = 0.9, so the plain second moment fails (rem:secmomfail).

Usage: python rem_secmom.py
"""
import numpy as np
from scipy import optimize

C = lambda q: -0.5 * np.log1p(-q * q)
Ibin = lambda q: 0.5 * ((1 + q) * np.log1p(q) + (1 - q) * np.log1p(-q)) if q < 1 else np.log(2.0)


def I1(s, al):
    return al / 2 * (s - 1 - np.log(s))


def R2(s, q, al):
    a, b = 1 + q, 1 - q
    f = lambda u: -(0.5 * np.log1p(u * a) + 0.5 * np.log1p(u * b) - u * s)
    r = optimize.minimize_scalar(f, bounds=(0, 1e4), method='bounded', options={'xatol': 1e-12})
    return al * max(-r.fun, 0.0)


def minE(s, al, ent, qs):
    v = np.array([ent(q) + R2(s, q, al) - 2 * I1(s, al) for q in qs])
    i = int(np.argmin(v))
    return v[i], qs[i]


qs = np.concatenate([np.linspace(1e-3, 0.99, 991), np.linspace(0.9901, 1 - 1e-9, 100)])

print('Part 1: random spherical code, min_q E(q) as a function of s (sign change at the MP edge 1 - alpha^{-1/2})')
print(f"{'alpha':>6} {'edge':>8} {'s':>8} {'s-edge':>8} {'min_q E':>12} {'argmin q':>9}")
for al in [1.5, 2.0, 4.0]:
    edge = 1 - al ** -0.5
    for ds in [-0.05, -0.02, -0.005, 0.005, 0.02, 0.05, 0.2]:
        s = edge + ds
        v, q = minE(s, al, C, qs)
        print(f"{al:6.2f} {edge:8.4f} {s:8.4f} {ds:8.3f} {v:12.3e} {q:9.4f}")

print()
print('Part 1b: gamma = 0.1, alpha = 2 (tab:code): s_gamma, beta = (1-s_gamma)^2, alpha*beta (prop:fixedcode(b) needs <= 1)')
al, g = 2.0, 0.1
sg = optimize.brentq(lambda s: I1(s, al) - g, 1e-12, 1 - 1e-12)
print(f"s_gamma = {sg:.6f}  sqrt = {np.sqrt(sg):.6f}  beta = {(1 - sg) ** 2:.6f}  alpha*beta = {al * (1 - sg) ** 2:.6f}")

print()
print('Part 2: hypercube, gamma = log 2, at s slightly above s_gamma (I(s_gamma) = log 2)')
print(f"{'alpha':>6} {'s_gamma':>8} {'edge':>8} {'min_q E':>12} {'argmin q':>9}")
for al in [1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 2.0, 3.0, 4.0]:
    sg = optimize.brentq(lambda s: I1(s, al) - np.log(2), 1e-12, 1 - 1e-12)
    v, q = minE(sg + 1e-6, al, Ibin, qs)
    print(f"{al:6.2f} {sg:8.4f} {1 - al ** -0.5:8.4f} {v:12.3e} {q:9.4f}")
