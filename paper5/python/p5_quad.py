"""Paper V notes, Section 'Five further directions' (sec:five):
1. Verify closed-form integral identity for T_in[B] on quadratic Phi(y) = K |y|^2 / 2.
2. Test midpoint convexity of B_{<r} -> T_in[B_{<r}, 1] for quadratic, Huber, squared-hinge, and quartic losses.
3. Evaluate S(lambda) and g'(1-) at lambda <= 1 for Phi(y) = |y|^2 / 2 (Corollary cor:ub benchmark).
4. Evaluate zero-temperature (lambda -> inf) sup-inf of S(lambda) for Phi(y) = |y|^2 / 2 at alpha = 1, 2:
   - 1-step with B_0 = 0 (matches Paper III x_lift = 0.320163 at alpha=1, 0.487830 at alpha=2),
   - 1-step with shared root B_0 >= 0 + susceptibility chi,
   - 2-step with shared root B_0 < B_1 < 1 - 2*chi/lambda at alpha = 2.

Usage (from inside code/): python3 p5_quad.py > ../results/p5_quad.log
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from numpy.polynomial.hermite import hermgauss

gh_x, gh_w = hermgauss(70)
gh_z = np.sqrt(2.0) * gh_x
gh_p = gh_w / np.sqrt(np.pi)


def T_in_quad_rec(b, lam=5.0, K=1.5):
    r = len(b) - 1
    delta = 1.0 / (r + 1)
    gam = lam * K
    c = 0.0
    for l in range(r, 0, -1):
        zeta = l * delta
        db = b[l] - b[l - 1]
        D = 1.0 + zeta * gam * db
        c += 0.5 / (lam * zeta) * np.log(D)
        gam = gam / D
    c += 0.5 * (gam / lam) * b[0]
    return c


def T_in_quad_int(b, lam=5.0, K=1.5):
    r = len(b) - 1
    delta = 1.0 / (r + 1)
    pts = np.concatenate(([0.0], b))
    ans = 0.0
    for j in range(len(pts) - 1):
        x0, x1 = pts[j], pts[j + 1]
        if x1 <= x0:
            continue
        D0 = delta * np.sum(1.0 - np.maximum(x0, b))
        D1 = delta * np.sum(1.0 - np.maximum(x1, b))
        if abs(D1 - D0) < 1e-14:
            ans += (x1 - x0) / (1.0 + lam * K * D0)
        else:
            slope = lam * K * (D1 - D0) / (x1 - x0)
            ans += np.log((1.0 + lam * K * D1) / (1.0 + lam * K * D0)) / slope
    return 0.5 * K * ans


print("# 1. Check T_in integral identity for Phi(y) = K |y|^2 / 2 (lam=5.0, K=1.5)")
rng = np.random.default_rng(2026)
max_id_err = 0.0
for r in [1, 2, 5]:
    for _ in range(50):
        b = np.append(np.sort(rng.uniform(0.0, 1.0, r)), 1.0)
        max_id_err = max(max_id_err, abs(T_in_quad_rec(b) - T_in_quad_int(b)))
print(f"max_abs_diff_rec_vs_integral = {max_id_err:.3e}")

gh_x3, gh_w3 = hermgauss(45)
gh_z3 = np.sqrt(2.0) * gh_x3
gh_p3 = gh_w3 / np.sqrt(np.pi)


def T_in_1d_r2(b, u_fn, lam=4.0):
    b0, b1, b2 = b
    z0 = np.sqrt(b0) * gh_z3[:, None, None]
    z1 = np.sqrt(max(b1 - b0, 0.0)) * gh_z3[None, :, None]
    z2 = np.sqrt(max(b2 - b1, 0.0)) * gh_z3[None, None, :]
    y = z0 + z1 + z2
    zeta1, zeta2 = 1.0 / 3.0, 2.0 / 3.0
    v2 = -lam * u_fn(y)
    m2 = np.max(zeta2 * v2, axis=2, keepdims=True)
    f1 = (m2[..., 0] + np.log(np.sum(gh_p3[None, None, :] * np.exp(zeta2 * v2 - m2), axis=2))) / zeta2
    m1 = np.max(zeta1 * f1, axis=1, keepdims=True)
    f0 = (m1[..., 0] + np.log(np.sum(gh_p3[None, :] * np.exp(zeta1 * f1 - m1), axis=1))) / zeta1
    return -np.sum(gh_p3 * f0) / lam


print("\n# 2. Midpoint convexity of (b0, b1) -> T_in[b0, b1, 1] at r=2, lam=4.0 (100 random pairs each)")
print("# loss                   max_defect    min_defect    frac(d>0)")
for name, u_fn in [
    ("quadratic y^2/2", lambda y: 0.5 * y**2),
    ("Huber sqrt(y^2+0.1)", lambda y: np.sqrt(y**2 + 0.1)),
    ("hinge^2 ((1-y)_+)^2/2", lambda y: 0.5 * np.maximum(1.0 - y, 0.0) ** 2),
    ("quartic y^4/4", lambda y: 0.25 * y**4),
]:
    ds = []
    for _ in range(100):
        b1 = np.append(np.sort(rng.uniform(0.0, 1.0, 2)), 1.0)
        b2 = np.append(np.sort(rng.uniform(0.0, 1.0, 2)), 1.0)
        bm = 0.5 * (b1 + b2)
        ds.append(T_in_1d_r2(bm, u_fn) - 0.5 * (T_in_1d_r2(b1, u_fn) + T_in_1d_r2(b2, u_fn)))
    ds = np.array(ds)
    print(f"{name:22s} {ds.max(): .3e}   {ds.min(): .3e}   {np.mean(ds > 0):.3f}")


# 3. Positive-temperature value at lam <= 1 (RS, r -> inf check at lam=1: note at lam=1=1/K, RS vs 1RSB)
def P_posT_1step(s0, s1, B0, zeta1, lam, alpha):
    s0, s1 = abs(s0), abs(s1)
    x = lam * np.sqrt(alpha) * (s0 * gh_z[:, None] + s1 * gh_z[None, :])
    lc = np.abs(x) + np.log1p(np.exp(-2.0 * np.abs(x))) - np.log(2.0)
    m = np.max(zeta1 * lc, axis=1, keepdims=True)
    f0 = (m[:, 0] + np.log(np.sum(gh_p[None, :] * np.exp(zeta1 * lc - m), axis=1))) / zeta1
    T_out = -np.sum(gh_p * f0) / (lam * alpha)
    D = 1.0 + zeta1 * lam * (1.0 - B0)
    T_in = 0.5 / (lam * zeta1) * np.log(D) + 0.5 * B0 / D
    A0 = s0**2
    A1 = A0 + s1**2
    quad = 0.5 * lam * zeta1 * (A1 - A0 * B0)
    return T_out + T_in + quad


print("\n# 3. Unconditional positive-temperature bounds at lam=1 (K=1) for Phi(y) = |y|^2 / 2")
for alpha in [1.0, 2.0]:
    vals = {}
    for lam in [0.99, 1.00]:
        best = -1e9
        for zeta1 in [0.1, 0.5, 0.999]:
            for B0 in np.linspace(0.0, 0.9, 19):
                r = minimize(lambda x: P_posT_1step(x[0], x[1], B0, zeta1, lam, alpha), [0.1, 0.4], method="Nelder-Mead",
                             options=dict(xatol=1e-11, fatol=1e-13, maxiter=3000))
                best = max(best, r.fun)
        vals[lam] = best
    slope = (1.00 * vals[1.00] - 0.99 * vals[0.99]) / 0.01
    print(f"alpha={alpha:.1f}: S(1)={vals[1.00]:.6f} (sqrt(2*S(1))={np.sqrt(2*vals[1.00]):.6f}), "
          f"secant_slope[0.99,1.00]={slope:.6f} (sqrt(2*slope)={np.sqrt(2*slope):.6f})")


# 4. Zero-temperature (lam -> inf) evaluation for Phi(y) = |y|^2 / 2
def zeroT_P_K1(s0, s1, B0, chi, kap1, alpha):
    s0 = abs(s0)
    s1 = max(abs(s1), 1e-12)
    c = kap1 * np.sqrt(alpha)
    mu = s0 * gh_z
    t1 = c * mu + log_ndtr(mu / s1 + c * s1)
    t2 = -c * mu + log_ndtr(-mu / s1 + c * s1)
    m = np.maximum(t1, t2)
    lse = m + np.log(np.exp(t1 - m) + np.exp(t2 - m)) + 0.5 * c**2 * s1**2
    T_out = -np.sum(gh_p * lse) / (kap1 * alpha)
    D0 = 1.0 + 2.0 * chi + kap1 * (1.0 - B0)
    T_in = 0.5 * (B0 / D0 + np.log(D0 / (1.0 + 2.0 * chi)) / kap1)
    A0 = s0**2
    A1 = s0**2 + s1**2
    quad = 0.5 * kap1 * (A1 - A0 * B0) + chi * A1
    return T_out + T_in + quad


def inner_min_K1(B0, chi, kap1, alpha):
    best = 1e9
    best_x = None
    for init in [(0.0, 0.45), (0.14, 0.46), (0.25, 0.35)]:
        r = minimize(lambda x: zeroT_P_K1(x[0], x[1], B0, chi, kap1, alpha), init, method="Nelder-Mead",
                     options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000))
        if r.fun < best:
            best = r.fun
            best_x = np.abs(r.x)
    return best, best_x


print("\n# 4. Zero-temperature shared-cascade values sqrt(2*S) for Phi(y) = |y|^2 / 2")
for alpha in [1.0, 2.0]:
    # B0 = 0 (1RSB without shared root)
    r0 = minimize(lambda y: -inner_min_K1(0.0, abs(y[0]), abs(y[1]) + 0.1, alpha)[0],
                  [0.05, 2.6 if alpha == 2.0 else 8.3], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-11))
    v0 = -r0.fun
    print(f"alpha={alpha:.1f}, 1-step (B0=0):    sqrt(2*S)={np.sqrt(2*v0):.7f}  (kap1={abs(r0.x[1])+0.1:.4f}, chi={abs(r0.x[0]):.5f})")

    # Optimize over B0 in [0, 0.9), chi > 0, kap1 > 0
    r1 = minimize(lambda y: -inner_min_K1(1.0 / (1.0 + np.exp(-y[0])), np.exp(y[1]), np.exp(y[2]), alpha)[0],
                  [-1.5 if alpha == 2.0 else -6.0, np.log(0.05 if alpha == 2.0 else 0.017), np.log(2.7 if alpha == 2.0 else 8.4)],
                  method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-10, maxiter=400))
    v1 = -r1.fun
    B0_opt = 1.0 / (1.0 + np.exp(-r1.x[0]))
    chi_opt = np.exp(r1.x[1])
    kap_opt = np.exp(r1.x[2])
    print(f"alpha={alpha:.1f}, 1-step (B0 free): sqrt(2*S)={np.sqrt(2*v1):.7f}  (B0={B0_opt:.4f}, kap1={kap_opt:.4f}, chi={chi_opt:.5f})")

# Also 2-step + root (B0 < B1 < 1 - 2*chi/lam) at alpha = 2.0
gh_x2, gh_w2 = hermgauss(45)
gh_z2 = np.sqrt(2.0) * gh_x2
gh_p2 = gh_w2 / np.sqrt(np.pi)


def zeroT_P_K2(s0, s1, s2, B0, B1, chi, kap1, kap2, alpha=2.0):
    s0, s1, s2 = np.clip(abs(s0), 0, 3), np.clip(abs(s1), 0, 3), np.clip(abs(s2), 1e-8, 3)
    c2 = kap2 * np.sqrt(alpha)
    mu = s0 * gh_z2[:, None] + s1 * gh_z2[None, :]
    t1 = c2 * mu + log_ndtr(mu / s2 + c2 * s2)
    t2 = -c2 * mu + log_ndtr(-mu / s2 + c2 * s2)
    m2 = np.maximum(t1, t2)
    kap2_f2 = m2 + np.log(np.exp(t1 - m2) + np.exp(t2 - m2)) + 0.5 * c2**2 * s2**2
    v1 = (kap1 / kap2) * kap2_f2
    mv1 = np.max(v1, axis=1, keepdims=True)
    kap1_f1 = mv1[:, 0] + np.log(np.sum(gh_p2[None, :] * np.exp(v1 - mv1), axis=1))
    T_out = -np.sum(gh_p2 * kap1_f1) / (kap1 * alpha)
    D2 = 1.0 + 2.0 * chi
    D1 = D2 + kap2 * (1.0 - B1)
    D0 = D1 + kap1 * (B1 - B0)
    T_in = 0.5 * (B0 / D0 + np.log(D0 / D1) / kap1 + np.log(D1 / D2) / kap2)
    A0 = s0**2
    A1 = A0 + s1**2
    A2 = A1 + s2**2
    quad = 0.5 * (kap1 * (A2 - A0 * B0) + (kap2 - kap1) * (A2 - A1 * B1)) + chi * A2
    return T_out + T_in + quad


def obj_K2(y):
    B0 = 1.0 / (1.0 + np.exp(-y[0]))
    B1 = B0 + (1.0 - B0) / (1.0 + np.exp(-y[1]))
    chi = np.exp(y[2])
    kap1 = np.exp(y[3])
    kap2 = kap1 + np.exp(y[4])
    r = minimize(lambda x: zeroT_P_K2(x[0], x[1], x[2], B0, B1, chi, kap1, kap2, 2.0),
                 [0.12, 0.20, 0.42], method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=3000))
    return -r.fun


r2 = minimize(obj_K2, [-1.75, 3.2, np.log(0.020), np.log(2.61), np.log(2.53)],
              method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-8, maxiter=250))
y2 = r2.x
B0_2 = 1.0 / (1.0 + np.exp(-y2[0]))
B1_2 = B0_2 + (1.0 - B0_2) / (1.0 + np.exp(-y2[1]))
chi_2 = np.exp(y2[2])
kap1_2 = np.exp(y2[3])
kap2_2 = kap1_2 + np.exp(y2[4])
print(f"alpha=2.0, 2-step (B0<B1):   sqrt(2*S)={np.sqrt(-2*r2.fun):.7f}  "
      f"(B0={B0_2:.4f}, B1={B1_2:.4f}, kap1={kap1_2:.4f}, kap2={kap2_2:.4f}, chi={chi_2:.5f})")
