"""Paper V notes, hypothesis hyp:Cjoint for Paper III's coupled random code (prop:hiercoupled):
Tests whether partial outer convexity (A_0, tau^2) -> T_joint(A_0, tau^2; B_0, kappa) = -F(A_0, tau^2; B_0, kappa)/(alpha*kappa)
holds for fixed (B_0, kappa) when beta_0 > 0 (where the leaf energy min_i [sqrt(n)|h_nu + b_i| + sqrt(alpha) g_nu . R_i]
does NOT decouple into T_out + T_in).

Self-checks:
1. At beta_0 = 0, T_joint(A_0, tau^2; B_0, kappa) matches J_in(B_0, kappa) - J_t(A_0, tau^2, kappa) of p5_convexity.py.
2. For beta_0 > 0, inf_{A_0 >= 0, tau^2 > 0} [ T_joint(A_0, tau^2; B_0, kappa) + 0.5*kappa*(A_0 + tau^2 - A_0 B_0) ]
   matches the closed-form inf_A P(B_0, kappa) of Paper III prop:hiercoupled (code/rem_hiercoupled.py).

Usage (from code/): python3 p5_coupled_cvx.py   (about 25 s; log: results/p5_coupled_cvx.log)
"""
import time
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize

import rem_hiercoupled as rhc

al = 2.0


def h_leaf(tau, w, ka):
    c = tau * w * ka * np.sqrt(al)
    s = 0.5 * (c + np.sqrt(c * c + 4.0))
    rho = s * s
    return tau * s * w / np.sqrt(al) - (rho - 1.0 - np.log(rho)) / (2.0 * al * ka)


def _ref_Jt(A0, t2, ka, g, n=801):
    vg = np.sqrt(1.0 - np.exp(-2.0 * g))
    tau = np.sqrt(t2)
    v = np.linspace(0.0, vg, n)[:, None]
    w = np.linspace(0.0, 1.0, n)[None, :]
    ok = v * v + w * w < 1.0 - 1e-12
    C2 = -0.5 * np.log(np.maximum(1.0 - v * v - w * w, 1e-300))
    F = np.sqrt(A0) * v / np.sqrt(al) + 0.5 * t2 * ka * v * v + h_leaf(tau, w, ka) - np.maximum(C2 - g, 0.0) / (al * ka)
    F = np.where(ok, F, -np.inf)
    i, j = np.unravel_index(np.argmax(F), F.shape)
    f = lambda x: -(np.sqrt(A0) * x[0] / np.sqrt(al) + 0.5 * t2 * ka * x[0] ** 2 + h_leaf(tau, x[1], ka)
                    - max(-0.5 * np.log(1.0 - x[0] ** 2 - x[1] ** 2) - g, 0.0) / (al * ka)) if (
        x[0] ** 2 + x[1] ** 2 < 1.0 and 0.0 <= x[0] <= vg and x[1] >= 0.0) else 1e9
    r = minimize(f, [v[i, 0], w[0, j]], method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000))
    return max(-float(r.fun), float(F[i, j]))


def _ref_Jin(B0, ka):
    q = 1.0 - B0
    f = lambda x: (np.sqrt(x[0] ** 2 + x[1])
                   + ((x[0] - np.sqrt(B0)) ** 2 / (2.0 * q) + 0.5 * (x[1] / q - 1.0 - np.log(x[1] / q))) / ka) if x[1] > 0.0 else 1e9
    best = min((minimize(f, [c0, w0], method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000))
                for c0 in (0.2, 0.6) for w0 in (0.2, 0.6)), key=lambda r: r.fun)
    return float(best.fun)


def solve_h_in_grid(d_arr, e_arr, B0, ka, b0, n_iter=26):
    """Vectorized damped Newton solver for the strictly convex inner objective over (c >= 0, r > 0)."""
    q = 1.0 - B0
    sb = np.sqrt(B0)
    bd = b0 * d_arr
    be = b0 * e_arr
    rem2 = np.maximum(b0 * b0 * (1.0 - d_arr * d_arr - e_arr * e_arr), 1e-30)

    c = np.maximum(sb, 0.05) * np.ones_like(d_arr)
    r = np.sqrt(q) * np.ones_like(d_arr)

    for _ in range(n_iter):
        dc = c - bd
        dr = r - be
        U2 = dc * dc + dr * dr + rem2
        U = np.sqrt(U2)
        U3 = U2 * U

        gc = dc / U + (c - sb) / (ka * q)
        gr = dr / U + (r / q - 1.0 / r) / ka

        hcc = (dr * dr + rem2) / U3 + 1.0 / (ka * q)
        hrr = (dc * dc + rem2) / U3 + (1.0 / q + 1.0 / (r * r)) / ka
        hcr = -(dc * dr) / U3

        det = hcc * hrr - hcr * hcr
        step_c = (hrr * gc - hcr * gr) / det
        step_r = (-hcr * gc + hcc * gr) / det

        alpha = np.ones_like(r)
        mask_r = step_r > 0.7 * r
        alpha = np.where(mask_r, np.minimum(alpha, 0.7 * r / np.maximum(step_r, 1e-30)), alpha)
        c = np.maximum(c - alpha * step_c, 0.0)
        r = np.maximum(r - alpha * step_r, 1e-12)

    U = np.sqrt((c - bd) ** 2 + (r - be) ** 2 + rem2)
    Rin = (c - sb) ** 2 / (2.0 * q) + 0.5 * (r * r / q - 1.0 - 2.0 * np.log(r) + np.log(q))
    return U + Rin / ka


class CoupledFunctional:
    """Fast high-precision evaluator for T_joint(A_0, tau^2; B_0, kappa) = -F(A_0, tau^2; B_0, kappa)/(alpha * kappa).

    Exploits the two-stage decomposition:
      -T_joint(A_0, tau^2) = sup_{s1 in [0, gam], u1 >= 0} [ g_1(s1, u1; A_0, tau^2) - Psi_in(s1, s1 + u1) ],
    where Psi_in(s1, t1) = inf_{0 <= s2 <= gam - s1, u2 >= 0} [ h_in(s2, u2) + max(t1 + s2 + u2 - gam, 0)/(alpha * kappa) ]
    depends ONLY on (gam, b0, B0, ka) and NOT on (A_0, tau^2), so it is precomputed once on a fine 2D grid and splined!
    """

    def __init__(self, gam, b0, B0, ka, n_grid=121):
        self.gam = float(gam)
        self.b0 = float(b0)
        self.B0 = float(B0)
        self.ka = float(ka)
        self.u_max = max(3.5 * gam + 4.0, 6.0)

        self.s1_grid = np.linspace(0.0, gam, n_grid)
        self.u1_grid = np.linspace(0.0, self.u_max, n_grid)
        self.v_grid = np.sqrt(np.maximum(1.0 - np.exp(-2.0 * self.s1_grid), 0.0))[:, None]
        self.w_grid = (np.exp(-self.s1_grid)[:, None]) * np.sqrt(
            np.maximum(1.0 - np.exp(-2.0 * self.u1_grid)[None, :], 0.0)
        )
        self.t1_grid = self.s1_grid[:, None] + self.u1_grid[None, :]

        if b0 == 0.0:
            h0 = float(solve_h_in_grid(np.zeros((1, 1)), np.zeros((1, 1)), B0, ka, 0.0)[0, 0])
            self.h0_const = h0
            self.psi_in_grid = h0 + np.maximum(self.t1_grid - gam, 0.0) / (al * ka)
            self.s2_fine = None
            self.u2_fine = None
            self.hin_spline = None
        else:
            # Fine 181x181 inner grid for h_in(s2, u2)
            n_in = 181
            self.s2_fine = np.linspace(0.0, gam, n_in)
            self.u2_fine = np.linspace(0.0, self.u_max, n_in)
            d_g = np.sqrt(np.maximum(1.0 - np.exp(-2.0 * self.s2_fine / al), 0.0))[:, None]
            e_g = (np.exp(-self.s2_fine / al)[:, None]) * np.sqrt(
                np.maximum(1.0 - np.exp(-2.0 * self.u2_fine / al)[None, :], 0.0)
            )
            hin_fine = solve_h_in_grid(d_g, e_g, B0, ka, b0)
            self.hin_spline = RectBivariateSpline(self.s2_fine, self.u2_fine, hin_fine, kx=3, ky=3)

            # Precompute 1D profile m_uncon(s2) = min_{u2 >= 0} h_in(s2, u2) and 1D profile along fixed t2 = s2 + u2:
            # Even simpler: precompute Psi_in(s1, u1) on the 121x121 outer grid in ~0.15s!
            t2_fine = self.s2_fine[:, None] + self.u2_fine[None, :]
            self.psi_in_grid = np.empty((n_grid, n_grid))
            for i1, s1 in enumerate(self.s1_grid):
                m_s2 = int(np.searchsorted(self.s2_fine, gam - s1 + 1e-12, side='right'))
                # For each u1, min over (:m_s2, :) of hin_fine + max(t1 + t2 - gam, 0)/(al*ka)
                # Notice t1_vec has shape (n_grid,); compute in chunks of 31 to stay cache-friendly
                t1_vec = self.t1_grid[i1]
                for c0 in range(0, n_grid, 31):
                    c1 = min(c0 + 31, n_grid)
                    pen = np.maximum(t1_vec[c0:c1, None, None] + t2_fine[None, :m_s2, :] - gam, 0.0) / (al * ka)
                    self.psi_in_grid[i1, c0:c1] = np.min(hin_fine[None, :m_s2, :] + pen, axis=(1, 2))

            # Store argmin (s2, u2) on the 121x121 outer grid for warm-starting 4D local polish!
            self.hin_fine = hin_fine
            self.t2_fine = t2_fine

    def _exact_val4(self, s1, u1, s2, u2, A0, t2):
        if s1 < 0.0 or u1 < 0.0 or s2 < 0.0 or u2 < 0.0 or s1 + s2 > self.gam + 1e-14:
            return -1e9
        v = np.sqrt(max(1.0 - np.exp(-2.0 * s1), 0.0))
        w = np.exp(-s1) * np.sqrt(max(1.0 - np.exp(-2.0 * u1), 0.0))
        tau = np.sqrt(t2)
        g_val = np.sqrt(A0) * v / np.sqrt(al) + 0.5 * t2 * self.ka * v * v + h_leaf(tau, w, self.ka)
        if self.b0 == 0.0:
            return float(g_val - self.h0_const - max(s1 + u1 - self.gam, 0.0) / (al * self.ka))
        if s2 <= self.gam and u2 <= self.u_max:
            hin_v = float(self.hin_spline.ev(s2, u2))
        else:
            d = np.sqrt(max(1.0 - np.exp(-2.0 * s2 / al), 0.0))
            e = np.exp(-s2 / al) * np.sqrt(max(1.0 - np.exp(-2.0 * u2 / al), 0.0))
            hin_v = float(solve_h_in_grid(np.array([d]), np.array([e]), self.B0, self.ka, self.b0)[0])
        pen = max(s1 + u1 + s2 + u2 - self.gam, 0.0) / (al * self.ka)
        return float(g_val - hin_v - pen)

    def _exact_val4_newton(self, s1, u1, s2, u2, A0, t2):
        v = np.sqrt(max(1.0 - np.exp(-2.0 * s1), 0.0))
        w = np.exp(-s1) * np.sqrt(max(1.0 - np.exp(-2.0 * u1), 0.0))
        tau = np.sqrt(t2)
        g_val = np.sqrt(A0) * v / np.sqrt(al) + 0.5 * t2 * self.ka * v * v + h_leaf(tau, w, self.ka)
        if self.b0 == 0.0:
            return float(g_val - self.h0_const - max(s1 + u1 - self.gam, 0.0) / (al * self.ka))
        d = np.sqrt(max(1.0 - np.exp(-2.0 * s2 / al), 0.0))
        e = np.exp(-s2 / al) * np.sqrt(max(1.0 - np.exp(-2.0 * u2 / al), 0.0))
        hin_v = float(solve_h_in_grid(np.array([d]), np.array([e]), self.B0, self.ka, self.b0, n_iter=28)[0])
        pen = max(s1 + u1 + s2 + u2 - self.gam, 0.0) / (al * self.ka)
        return float(g_val - hin_v - pen)

    def T_joint(self, A0, t2):
        tau = np.sqrt(t2)
        g_mat = (np.sqrt(A0) * self.v_grid / np.sqrt(al)
                 + 0.5 * t2 * self.ka * (self.v_grid ** 2)
                 + h_leaf(tau, self.w_grid, self.ka))
        tot = g_mat - self.psi_in_grid
        i1, j1 = np.unravel_index(np.argmax(tot), tot.shape)
        s1_0, u1_0 = float(self.s1_grid[i1]), float(self.u1_grid[j1])

        if self.b0 == 0.0:
            res = minimize(lambda z: -self._exact_val4(z[0], z[1], 0.0, 0.0, A0, t2),
                           [s1_0, u1_0], method='Nelder-Mead',
                           options=dict(xatol=1e-12, fatol=1e-13, maxiter=2500))
            best = max(float(tot[i1, j1]), -float(res.fun))
            return -best

        # Locate best (s2_0, u2_0) at (s1_0, u1_0) on the 181x181 fine inner grid
        m_s2 = int(np.searchsorted(self.s2_fine, self.gam - s1_0 + 1e-12, side='right'))
        pen0 = np.maximum(s1_0 + u1_0 + self.t2_fine[:m_s2, :] - self.gam, 0.0) / (al * self.ka)
        i2, j2 = np.unravel_index(np.argmin(self.hin_fine[:m_s2, :] + pen0), (m_s2, len(self.u2_fine)))
        s2_0, u2_0 = float(self.s2_fine[i2]), float(self.u2_fine[j2])

        # Parameterize 0 <= s1, 0 <= s2, s1 + s2 <= gam smoothly and polish with fast spline
        def unpack_free(th):
            sa = 1.0 / (1.0 + np.exp(-np.clip(th[0], -30.0, 30.0)))
            sb = 1.0 / (1.0 + np.exp(-np.clip(th[1], -30.0, 30.0)))
            return self.gam * sa * sb, th[2] * th[2], self.gam * sa * (1.0 - sb), th[3] * th[3]

        s_tot = np.clip((s1_0 + s2_0) / max(self.gam, 1e-12), 1e-6, 1.0 - 1e-6)
        frac = np.clip(s1_0 / max(s1_0 + s2_0, 1e-12), 1e-6, 1.0 - 1e-6)
        th0 = np.array([np.log(s_tot / (1.0 - s_tot)), np.log(frac / (1.0 - frac)),
                        np.sqrt(max(u1_0, 1e-10)), np.sqrt(max(u2_0, 1e-10))])

        res = minimize(lambda th: -self._exact_val4(*unpack_free(th), A0, t2),
                       th0, method='Nelder-Mead',
                       options=dict(xatol=1e-11, fatol=1e-12, maxiter=3500))
        z_best = unpack_free(res.x)
        best = self._exact_val4_newton(*z_best, A0, t2)

        # Also polish directly on the kink hyperplane s1 + u1 + s2 + u2 = gam if near it
        if abs(sum(z_best) - self.gam) < 0.25:
            def unpack_kink(th):
                w = np.exp(np.clip(th, -20.0, 20.0))
                p = w / np.sum(w)
                return self.gam * p[0], self.gam * p[1], self.gam * p[2], self.gam * p[3]

            p_init = np.maximum(np.array(z_best), 1e-6)
            p_init = p_init / np.sum(p_init)
            res_k = minimize(lambda th: -self._exact_val4(*unpack_kink(th), A0, t2),
                             np.log(p_init), method='Nelder-Mead',
                             options=dict(xatol=1e-11, fatol=1e-12, maxiter=2500))
            zk = unpack_kink(res_k.x)
            best = max(best, self._exact_val4_newton(*zk, A0, t2))

        return -best


def run_checks():
    t0 = time.time()
    print("# p5_coupled_cvx.py: partial outer convexity hyp:Cjoint for Paper III's coupled random code (alpha=2)", flush=True)

    # 1. Self-check at beta_0 = 0 against p5_convexity.py
    cf0 = CoupledFunctional(gam=1.0, b0=0.0, B0=0.4, ka=2.55858)
    err0 = 0.0
    for A0, t2 in ((0.3, 0.7), (0.05, 1.8), (1.1, 0.25)):
        v_cf = cf0.T_joint(A0, t2)
        v_ref = _ref_Jin(0.4, 2.55858) - _ref_Jt(A0, t2, 2.55858, 1.0)
        err0 = max(err0, abs(v_cf - v_ref))
    print(f"# self-check 1 (beta_0=0 vs p5_convexity.py): max_err = {err0:.3e}", flush=True)

    # 2. Self-check at beta_0 > 0: inf_{A0, t2} [T_joint + (ka/2)*(A0 + t2 - A0*B0)] vs rem_hiercoupled.py
    for gam, b0, B0, ka in ((0.1, 0.5, 0.0, 2.0), (1.0, 0.2, 0.45, 5.2), (1.0, 0.5, 0.2, 2.5)):
        rhc.gam = gam
        rhc.b0 = b0
        rhc.c0max = np.sqrt(1.0 - np.exp(-2.0 * gam / al))
        ref_inf = rhc.infA(B0, ka)
        cf = CoupledFunctional(gam=gam, b0=b0, B0=B0, ka=ka)

        def P_of_u(u):
            A0 = u[0] * u[0]
            t2 = np.exp(u[1])
            return cf.T_joint(A0, t2) + 0.5 * ka * (A0 + t2 - A0 * B0)

        best_p = np.inf
        for st in ((0.35, -0.3), (0.05, 0.1)):
            r = minimize(P_of_u, st, method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-9, maxiter=400))
            best_p = min(best_p, float(r.fun))
        print(f"# self-check 2 (gam={gam}, b0={b0}, B0={B0}, ka={ka}): inf_A P = {best_p:.8f} vs rem_hiercoupled = {ref_inf:.8f} (diff={abs(best_p - ref_inf):.2e})", flush=True)

    # 3. Midpoint convexity test of (A_0, tau^2) -> T_joint(A_0, tau^2; B_0, kappa)
    #    d = T_joint(mid) - 0.5*(T_joint(x) + T_joint(y)); convex <=> d <= 0 (up to solver tolerance ~1e-8)
    rng = np.random.default_rng(7)
    print("# Midpoint test of T_joint(A0, tau^2; B0, kappa): d = T_joint(mid) - (T_joint(x)+T_joint(y))/2; convex <=> d <= 0", flush=True)
    print("# gamma  beta0   B0     kappa   n_pairs   max_d        min_d        frac(d>1e-7)", flush=True)
    configs = [
        (0.1, 0.5, 0.00, 2.10),
        (0.1, 0.5, 0.30, 2.50),
        (1.0, 0.2, 0.45, 5.20),
        (1.0, 0.2, 0.00, 3.00),
        (1.0, 0.5, 0.00, 2.40),
        (1.0, 0.5, 0.35, 3.20),
    ]
    for gam, b0, B0, ka in configs:
        cf = CoupledFunctional(gam=gam, b0=b0, B0=B0, ka=ka)
        ds = []
        for _ in range(50):
            x = rng.uniform([0.0, 0.02], [1.5, 3.0])
            y = rng.uniform([0.0, 0.02], [1.5, 3.0])
            m = 0.5 * (x + y)
            d = cf.T_joint(*m) - 0.5 * (cf.T_joint(*x) + cf.T_joint(*y))
            ds.append(d)
        ds = np.array(ds)
        print(f"{gam:6.3f} {b0:6.3f} {B0:6.2f} {ka:7.3f} {len(ds):7d}   {ds.max(): .3e}   {ds.min(): .3e}   {np.mean(ds > 1e-7):.3f}", flush=True)

    print(f"# elapsed: {time.time() - t0:.1f} s", flush=True)


if __name__ == '__main__':
    run_checks()
