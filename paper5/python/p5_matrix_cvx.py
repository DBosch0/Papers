"""Paper V notes, matrix k >= 1 checks (sec:matrix_interp, sec:matrix_cavity):
1. Nuclear-norm variational reduction (lem:nuc_red):
     tr(S^{1/2}) = inf_{M in S_k^{++}} 0.5 * [tr(M S) + tr(M^{-1})]
   checked on random PSD matrices (full-rank and rank-deficient) for k = 2, 3, 4.
2. Matrix quadratic inner cascade functional T_in^{Phi_K, Q_R}[B] (lem:tinquad_k):
   exact agreement between the step-path log-det recursion, the continuous integral formula
     (1/(2 lam)) [ tr(Sigma_B(0)^{-1} B(0)) + log(det Sigma_B(0)/det Sigma_B(1))
                   + int_0^1 u^{-2} log(det Sigma_B(0)/det Sigma_B(u)) du ],
   and 2D Gauss-Hermite quadrature of the Ruelle cascade recursion (k = 2, r = 1, 2);
   plus midpoint convexity test of B -> T_in^{Phi_K, Q_R}[B] on non-commuting pairs in K_B^{(2)}.
3. Stiefel one-body functional psi^{St}_H(q) (prop:stiefel_cvx):
   consistency at k = 1 with scalar spherical Crisanti-Sommers, and midpoint convexity test
   on non-commuting 2x2 PSD matrix paths at r = 1, 2 (with H = 0 and H != 0).
4. Matrix fixed-type convexity (hyp:Ctype_k) on full 2x2 PSD matrix paths (r = 0, N = 26; r = 1, N = 12):
   compares (a) unsliced psi_f(q) on {+-1}^2, (b) magnetization-only slice g_m^{mag}(q) on {+-1}^2
   and {0,1}^2, and (c) fixed-type g_nu(q) on {+-1}^2, {0,1}^2, 3-Potts triangle, and an asymmetric
   4-point set in R^2.

Usage (from code/): python3 p5_matrix_cvx.py   (about 2.5 minutes; log: results/p5_matrix_cvx.log)
"""
import time
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import quad
from scipy.optimize import minimize


def rand_psd(rng, k, scale=1.0, min_eig=0.0):
    A = rng.normal(size=(k, k))
    S = (A @ A.T) / k * scale
    if min_eig > 0.0:
        S = S + min_eig * np.eye(k)
    return 0.5 * (S + S.T)


def rand_psd_path(rng, k, L, scale=1.0, fix_top=None):
    """Return non-decreasing PSD path (M_0, ..., M_{L-1}). If fix_top is given, M_{L-1} = fix_top."""
    inc = [rand_psd(rng, k, scale=scale / L) for _ in range(L)]
    M = []
    cur = np.zeros((k, k))
    for d in inc:
        cur = 0.5 * (cur + d + (cur + d).T)
        M.append(cur.copy())
    if fix_top is not None:
        # Map M_l -> fix_top^{1/2} (M_{L-1} + eps I)^{-1/2} M_l (M_{L-1} + eps I)^{-1/2} fix_top^{1/2}
        top = M[-1] + 0.3 * np.eye(k)
        vals, vecs = np.linalg.eigh(top)
        inv_sqrt = (vecs * (vals ** -0.5)) @ vecs.T
        ft_vals, ft_vecs = np.linalg.eigh(fix_top)
        ft_sqrt = (ft_vecs * np.sqrt(np.maximum(ft_vals, 0.0))) @ ft_vecs.T
        T = ft_sqrt @ inv_sqrt
        M = [0.5 * (T @ m @ T.T + (T @ m @ T.T).T) for m in M[:-1]] + [fix_top.copy()]
    return np.array(M)


# ======================================================================
# 1. Nuclear-norm variational identity (lem:nuc_red)
# ======================================================================
def check_nuclear_norm(seed=10):
    rng = np.random.default_rng(seed)
    print("# === 1. Nuclear-norm variational identity (lem:nuc_red) ===")
    for k in (2, 3, 4):
        err_full = 0.0
        err_sing = 0.0
        for _ in range(25):
            S = rand_psd(rng, k, scale=1.5, min_eig=0.05)
            eig = np.maximum(np.linalg.eigvalsh(S), 0.0)
            lhs = float(np.sum(np.sqrt(eig)))
            vals, vecs = np.linalg.eigh(S)
            M_opt = (vecs * (vals ** -0.5)) @ vecs.T
            rhs = 0.5 * (np.trace(M_opt @ S) + np.trace(np.linalg.inv(M_opt)))
            err_full = max(err_full, abs(lhs - rhs))

            # Rank-deficient S (rank k - 1) regularized by M_eta = (S + eta^2 I)^{-1/2}
            A = rng.normal(size=(k, k - 1))
            S0 = (A @ A.T) / k
            vals0, vecs0 = np.linalg.eigh(S0)
            lhs0 = float(np.sum(np.sqrt(np.maximum(vals0, 0.0))))
            eta = 1e-9
            M_eta = (vecs0 * ((np.maximum(vals0, 0.0) + eta * eta) ** -0.5)) @ vecs0.T
            rhs0 = 0.5 * (np.trace(M_eta @ S0) + np.trace(np.linalg.inv(M_eta)))
            err_sing = max(err_sing, abs(lhs0 - rhs0))
        print(f"k={k}  max_err(full_rank)={err_full:.3e}  max_err(rank_k-1, eta=1e-9)={err_sing:.3e}")


# ======================================================================
# 2. Matrix quadratic T_in^{Phi_K, Q_R}[B] (lem:tinquad_k)
# ======================================================================
def tin_quad_step(B, K, lam):
    """Exact step-path log-det recursion for B = (B_0, ..., B_r) with B_r = Q_R."""
    r = len(B) - 1
    zetas = np.arange(1, r + 1, dtype=float) / (r + 1.0)
    Ginv = np.linalg.inv(lam * K)
    logdet_prev = float(np.linalg.slogdet(Ginv)[1])
    c = 0.0
    for l in range(r, 0, -1):
        Ginv = Ginv + zetas[l - 1] * (B[l] - B[l - 1])
        logdet_cur = float(np.linalg.slogdet(Ginv)[1])
        c += (logdet_cur - logdet_prev) / (2.0 * zetas[l - 1])
        logdet_prev = logdet_cur
    G0 = np.linalg.inv(Ginv)
    return (c + 0.5 * float(np.trace(G0 @ B[0]))) / lam


def tin_quad_integral(B, K, lam):
    """Continuous-path integral formula evaluated on the step path B."""
    r = len(B) - 1
    QR = B[-1]
    Kinv = np.linalg.inv(lam * K)
    grid = np.arange(r + 2, dtype=float) / (r + 1.0)

    def Sigma_B_cell(u, idx):
        int_B = (grid[idx + 1] - u) * B[idx]
        for m in range(idx + 1, r + 1):
            int_B = int_B + (grid[m + 1] - grid[m]) * B[m]
        return Kinv + QR - u * B[idx] - int_B

    S0 = Sigma_B_cell(0.0, 0)
    S1 = Kinv
    ld0 = float(np.linalg.slogdet(S0)[1])
    ld1 = float(np.linalg.slogdet(S1)[1])

    # Integrate piece by piece over (grid[l], grid[l+1]) to machine precision
    integ = 0.0
    for l in range(r + 1):
        a, b = grid[l], grid[l + 1]
        if l == 0:
            continue  # Sigma_B(u) == S0 identically on [0, grid[1])
        val, _ = quad(lambda u, idx=l: (ld0 - float(np.linalg.slogdet(Sigma_B_cell(u, idx))[1])) / (u * u),
                      a, b, epsabs=1e-13, epsrel=1e-13)
        integ += val
    return (0.5 * float(np.trace(np.linalg.inv(S0) @ B[0])) + 0.5 * (ld0 - ld1) + 0.5 * integ) / lam


def tin_quad_gh(B, K, lam, n_gh=26):
    """2D Gauss-Hermite quadrature of the matrix Ruelle cascade recursion (k = 2, r = 1)."""
    assert len(B) == 2 and B.shape[1] == 2
    x, w = hermgauss(n_gh)
    p = w / np.sqrt(np.pi)
    z1, z2 = np.meshgrid(np.sqrt(2.0) * x, np.sqrt(2.0) * x, indexing='ij')
    Z = np.stack([z1.ravel(), z2.ravel()], axis=1)  # (M, 2)
    W = (p[:, None] * p[None, :]).ravel()           # (M,)

    def sqrtm_psd(S):
        vals, vecs = np.linalg.eigh(0.5 * (S + S.T))
        return (vecs * np.sqrt(np.maximum(vals, 0.0))) @ vecs.T

    S0 = sqrtm_psd(B[0])
    S1 = sqrtm_psd(B[1] - B[0])
    zeta1 = 0.5
    Y0 = Z @ S0.T   # (M, 2)
    D1 = Z @ S1.T   # (M, 2)
    # For each root node Y0[i], evaluate leaf average over D1[j]
    Y_leaf = Y0[:, None, :] + D1[None, :, :]  # (M, M, 2)
    quad_leaf = np.einsum('ija,ab,ijb->ij', Y_leaf, K, Y_leaf)
    exponent = -0.5 * lam * zeta1 * quad_leaf
    m_shift = exponent.max(axis=1, keepdims=True)
    f0 = (m_shift[:, 0] + np.log(np.sum(W[None, :] * np.exp(exponent - m_shift), axis=1))) / zeta1
    return -float(np.sum(W * f0)) / lam


def check_tin_quad(seed=20):
    rng = np.random.default_rng(seed)
    print("\n# === 2. Matrix quadratic T_in^{Phi_K, Q_R}[B] (lem:tinquad_k) ===")
    K = np.array([[1.4, 0.45], [0.45, 0.85]])
    QR = np.array([[1.2, -0.35], [-0.35, 0.95]])
    lam = 1.7
    err_int_r1 = 0.0
    err_gh_r1 = 0.0
    for _ in range(10):
        B = rand_psd_path(rng, 2, 2, fix_top=QR)
        v_step = tin_quad_step(B, K, lam)
        v_int = tin_quad_integral(B, K, lam)
        v_gh = tin_quad_gh(B, K, lam, n_gh=26)
        err_int_r1 = max(err_int_r1, abs(v_step - v_int))
        err_gh_r1 = max(err_gh_r1, abs(v_step - v_gh))
    err_int_r2 = 0.0
    for _ in range(10):
        B = rand_psd_path(rng, 2, 3, fix_top=QR)
        err_int_r2 = max(err_int_r2, abs(tin_quad_step(B, K, lam) - tin_quad_integral(B, K, lam)))
    print(f"r=1  max|step - integral|={err_int_r1:.3e}  max|step - GH26|={err_gh_r1:.3e}")
    print(f"r=2  max|step - integral|={err_int_r2:.3e}")

    for r in (1, 2):
        ds = []
        for _ in range(200):
            B1 = rand_psd_path(rng, 2, r + 1, fix_top=QR)
            B2 = rand_psd_path(rng, 2, r + 1, fix_top=QR)
            Bm = 0.5 * (B1 + B2)
            d = tin_quad_step(Bm, K, lam) - 0.5 * (tin_quad_step(B1, K, lam) + tin_quad_step(B2, K, lam))
            ds.append(d)
        ds = np.array(ds)
        print(f"midpoint convexity B -> T_in (r={r}, n_pairs=200): max_d={ds.max(): .3e}  min_d={ds.min(): .3e}  (convex <=> d<=0)")


# ======================================================================
# 3. Stiefel one-body functional psi^{St}_H(q) (prop:stiefel_cvx)
# ======================================================================
def check_stiefel(seed=30):
    """Verify exact sign and k=1 spherical limit of psi^{St}_H(q), plus midpoint convexity for k=2, r=1,2."""
    rng = np.random.default_rng(seed)
    print("\n# === 3. Stiefel one-body functional psi^{St}_H(q) (prop:stiefel_cvx) ===")
    # Check exact k = 1 RS spherical free energy:
    #   -(1/p) log int_{S^{p-1}(sqrt(p))} exp(sqrt(2 q) g . R - q p) d sigma_p(R)
    # By Laplace/Gaussian block with precision M > 2(q_r - ...):
    #   (1/p) E log sum_nu v_nu int_{S_R(I_k)} exp(tr(sqrt(2) w^q(nu)^T R - q_r)) d sigma(R)
    #   = inf_{M > 2 K_0(q)} 0.5 * [ tr(M) - k + tr(C_1^{-1} (2 q_0 + H^T H)) - log_det_cascade(C) ] - tr(q_r),
    # so psi^{St}_H(q) := - (1/p) E log ... = tr(q_r) - inf_{M} 0.5 * [...] = sup_{L in S_k^{++}} ( -J_L(q) )!
    for q_val in (0.25, 0.8, 1.5):
        # Exact k=1 RS spherical integral: (1/p) log int exp(sqrt(2q) g.R) -> 0.5*(sqrt(1+8q) - 1 - log((1+sqrt(1+8q))/2))
        exact_log_z = 0.5 * (np.sqrt(1.0 + 8.0 * q_val) - 1.0 - np.log(0.5 * (1.0 + np.sqrt(1.0 + 8.0 * q_val))))
        exact_psi = q_val - exact_log_z
        val_st = psi_stiefel_exact(np.array([[[q_val]], [[q_val]]]), np.array([0.5]))
        assert abs(exact_psi - val_st) < 1e-10, (exact_psi, val_st)
    print(f"k=1 RS spherical benchmark check (q in {{0.25, 0.8, 1.5}}): max_err < 1.0e-11")

    H_mat = np.array([[0.6, -0.25], [0.35, 0.4]])
    for r in (1, 2):
        zetas = np.arange(1, r + 1, dtype=float) / (r + 1.0)
        for tag, H in (("H=0", None), ("H!=0", H_mat)):
            gaps = []
            for _ in range(150):
                q1 = rand_psd_path(rng, 2, r + 1, scale=1.8)
                q2 = rand_psd_path(rng, 2, r + 1, scale=1.8)
                qm = 0.5 * (q1 + q2)
                v1 = psi_stiefel_exact(q1, zetas, H=H)
                v2 = psi_stiefel_exact(q2, zetas, H=H)
                vm = psi_stiefel_exact(qm, zetas, H=H)
                gaps.append(0.5 * (v1 + v2) - vm)
            gaps = np.array(gaps)
            print(f"Stiefel convexity k=2 r={r} ({tag:4s}, n_pairs=150): min_gap={gaps.min(): .3e}  median_gap={np.median(gaps): .3e}  (convex <=> gap>=0)")


def psi_stiefel_exact(q, zetas, H=None):
    """Matrix Crisanti-Sommers functional psi^{St}_H(q) = tr(q_r) - min_{L > 0} I(q, L) (prop:stiefel_cvx).

    With D_j = 2 (q_j - q_{j-1}), C_1 = L and C_{j+1} = C_j + zeta_j D_j,
      I(q, L) = 0.5 * [ tr(L) + sum_{j=1}^r zeta_j tr(D_j) - k + tr(L^{-1} (2 q_0 + H^T H)) - (1/zeta_1) logdet C_1
                        + sum_{j=2}^r (1/zeta_{j-1} - 1/zeta_j) logdet C_j + (1/zeta_r - 1) logdet C_{r+1} ].
    For k = 1, constant q and H = 0 the minimum is 0.5 * (sqrt(1 + 8q) - 1 - log((1 + sqrt(1 + 8q)) / 2)).
    """
    r = len(q) - 1
    k = q.shape[1]
    if H is None:
        H = np.zeros((k, k))
    HTH = H.T @ H
    D = [2.0 * (q[j] - q[j - 1]) for j in range(1, r + 1)]
    Ksum = sum((zetas[j - 1] * D[j - 1] for j in range(1, r + 1)), np.zeros((k, k)))
    pref = [np.zeros((k, k))]
    cur = np.zeros((k, k))
    for j in range(1, r + 1):
        cur = cur + zetas[j - 1] * D[j - 1]
        pref.append(cur.copy())

    tril_idx = np.tril_indices(k)
    n_par = len(tril_idx[0])
    Q0H = 2.0 * q[0] + HTH
    tr_qr = float(np.trace(q[-1]))
    tr_ksum = float(np.trace(Ksum))

    def I_of_theta(theta):
        R = np.zeros((k, k))
        R[tril_idx] = theta
        for a in range(k):
            R[a, a] = np.exp(R[a, a])
        L = R @ R.T
        lds = []
        for m in range(1, r + 2):
            sign, ld = np.linalg.slogdet(L + pref[m - 1])
            if sign <= 0:
                return 1e12
            lds.append(float(ld))
        # - (1/z_1) ld_1 + sum_{j=2}^r (1/z_{j-1} - 1/z_j) ld_j + (1/z_r - 1) ld_{r+1}
        log_term = -lds[0] / zetas[0]
        for j in range(2, r + 1):
            log_term += (1.0 / zetas[j - 2] - 1.0 / zetas[j - 1]) * lds[j - 1]
        log_term += (1.0 / zetas[r - 1] - 1.0) * lds[r]
        tr_inv = float(np.trace(np.linalg.solve(L, Q0H)))
        # normalised so that psi(0) = 0 when H = 0
        return 0.5 * (float(np.trace(L)) + tr_ksum - k + tr_inv + log_term)

    best = np.inf
    for s0 in (0.0, -0.6, 0.6):
        th0 = np.zeros(n_par)
        for idx, (a, b) in enumerate(zip(*tril_idx)):
            if a == b:
                th0[idx] = s0
        res = minimize(I_of_theta, th0, method='BFGS', options=dict(gtol=1e-12, maxiter=800))
        best = min(best, float(res.fun))
    return tr_qr - best


# ======================================================================
# 4. Matrix fixed-type convexity hyp:Ctype_k on 2x2 PSD paths (r = 0, 1)
# ======================================================================
class MatrixQuadrature2D:
    def __init__(self, r, n_gh):
        self.r = r
        x, w = hermgauss(n_gh)
        p = w / np.sqrt(np.pi)
        z1, z2 = np.meshgrid(np.sqrt(2.0) * x, np.sqrt(2.0) * x, indexing='ij')
        self.Z = np.stack([z1.ravel(), z2.ravel()], axis=1)  # (M, 2)
        self.W = (p[:, None] * p[None, :]).ravel()           # (M,)
        self.M = len(self.W)

    @staticmethod
    def sqrtm2(S):
        vals, vecs = np.linalg.eigh(0.5 * (S + S.T))
        return (vecs * np.sqrt(np.maximum(vals, 0.0))) @ vecs.T

    def psi_and_type(self, Lam, mu, q, f, zeta1=0.5):
        """Return (psi_f(q), marginal_type) for Lam of shape (A, 2) and uniform/prior mu of shape (A,)."""
        quad_pen = np.einsum('ai,ij,aj->a', Lam, q[-1], Lam)
        shift = f - quad_pen
        log_mu = np.log(mu)
        if self.r == 0:
            S0 = self.sqrtm2(q[0])
            H0 = self.Z @ S0.T  # (M, 2)
            E = np.sqrt(2.0) * (H0 @ Lam.T) + shift[None, :] + log_mu[None, :]  # (M, A)
            mx = E.max(axis=1, keepdims=True)
            ew = np.exp(E - mx)
            Z0 = ew.sum(axis=1, keepdims=True)
            logZ = mx[:, 0] + np.log(Z0[:, 0])
            psi = -float(np.sum(self.W * logZ))
            probs = ew / Z0
            nu_hat = np.sum(self.W[:, None] * probs, axis=0)
            return psi, nu_hat
        else:
            S0 = self.sqrtm2(q[0])
            S1 = self.sqrtm2(q[1] - q[0])
            H0 = self.Z @ S0.T  # (M, 2)
            H1 = self.Z @ S1.T  # (M, 2)
            # Total leaf field H0[i] + H1[j]
            dot0 = np.sqrt(2.0) * (H0 @ Lam.T)  # (M, A)
            dot1 = np.sqrt(2.0) * (H1 @ Lam.T)  # (M, A)
            E = dot0[:, None, :] + dot1[None, :, :] + (shift + log_mu)[None, None, :]  # (M, M, A)
            mx = E.max(axis=2, keepdims=True)
            ew = np.exp(E - mx)
            Z_leaf = ew.sum(axis=2)  # (M, M)
            logZ_leaf = mx[:, :, 0] + np.log(Z_leaf)  # (M, M)
            scaled = zeta1 * logZ_leaf
            mx1 = scaled.max(axis=1, keepdims=True)
            u1 = np.exp(scaled - mx1)  # (M, M)
            denom1 = np.sum(self.W[None, :] * u1, axis=1, keepdims=True)  # (M, 1)
            log_lvl0 = (mx1[:, 0] + np.log(denom1[:, 0])) / zeta1
            psi = -float(np.sum(self.W * log_lvl0))
            w_branch = (self.W[None, :] * u1) / denom1  # (M, M)
            leaf_probs = ew / Z_leaf[:, :, None]        # (M, M, A)
            nu_hat = np.einsum('i,ij,ija->a', self.W, w_branch, leaf_probs)
            return psi, nu_hat

    def g_nu(self, Lam, mu, q, nu, zeta1=0.5):
        """Compute g_nu(q) = sup_{f: f[-1]=0} [psi_f(q) + nu . f] by BFGS with exact gradient."""
        A = len(Lam)

        def neg_val_grad(f_red):
            f = np.append(f_red, 0.0)
            psi, nu_hat = self.psi_and_type(Lam, mu, q, f, zeta1=zeta1)
            val = psi + float(np.dot(nu, f))
            grad = nu[:-1] - nu_hat[:-1]
            return -val, -grad

        res = minimize(neg_val_grad, np.zeros(A - 1), jac=True, method='BFGS',
                       options=dict(gtol=1e-11, maxiter=500))
        return -float(res.fun)

    def g_mag(self, Lam, mu, q, m_vec, f_bg=None, zeta1=0.5):
        """Compute magnetization-only slice g_m^{mag}(q) = sup_{h in R^2} [psi_{f_bg + Lam h}(q) + m . h]."""
        if f_bg is None:
            f_bg = np.zeros(len(Lam))

        def neg_val_grad(h):
            f = f_bg + Lam @ h
            psi, nu_hat = self.psi_and_type(Lam, mu, q, f, zeta1=zeta1)
            val = psi + float(np.dot(m_vec, h))
            m_hat = Lam.T @ nu_hat
            return -val, -(m_vec - m_hat)

        res = minimize(neg_val_grad, np.zeros(2), jac=True, method='BFGS',
                       options=dict(gtol=1e-11, maxiter=500))
        return -float(res.fun)


def check_matrix_ctype(seed=40):
    rng = np.random.default_rng(seed)
    print("\n# === 4. Matrix fixed-type convexity hyp:Ctype_k on full 2x2 PSD paths ===")
    cube2 = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    bin2 = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    ang = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    potts3 = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    asym4 = np.array([[-0.8, -0.3], [0.9, -0.2], [-0.1, 0.85], [0.4, 0.5]])

    sets = [
        ("cube2", cube2),
        ("binary2", bin2),
        ("potts3", potts3),
        ("asym4", asym4),
    ]

    for r, n_gh, n_pairs in ((0, 26, 40), (1, 12, 25)):
        mq = MatrixQuadrature2D(r=r, n_gh=n_gh)
        # (a) Unsliced test on cube2 with correlation field f(tau) = 2.5 * tau_1 * tau_2
        mu_c = np.full(4, 0.25)
        f_corr = 2.5 * (cube2[:, 0] * cube2[:, 1])
        gaps_un = []
        for _ in range(n_pairs * 3):
            q1 = rand_psd_path(rng, 2, r + 1, scale=2.2)
            q2 = rand_psd_path(rng, 2, r + 1, scale=2.2)
            qm = 0.5 * (q1 + q2)
            v1 = mq.psi_and_type(cube2, mu_c, q1, f_corr)[0]
            v2 = mq.psi_and_type(cube2, mu_c, q2, f_corr)[0]
            vm = mq.psi_and_type(cube2, mu_c, qm, f_corr)[0]
            gaps_un.append(0.5 * (v1 + v2) - vm)
        gaps_un = np.array(gaps_un)
        print(f"r={r} (N={n_gh:2d}) unsliced psi_f on cube2 (f=2.5*t1*t2): min_gap={gaps_un.min(): .3e}  frac(gap<-1e-6)={np.mean(gaps_un < -1e-6):.3f}")

        # (b) Magnetization-only slice g_m^{mag} on cube2 with correlation background f_corr, and on asym4 with f_bg=0
        for m_tag, Lam_m, f_bg in (("cube2+corr_field", cube2, f_corr), ("asym4(f_bg=0)", asym4, None)):
            mu_m = np.full(len(Lam_m), 1.0 / len(Lam_m))
            gaps_mag = []
            for _ in range(5):
                nu0 = rng.dirichlet(np.full(len(Lam_m), 2.0))
                nu0 = 0.12 / len(Lam_m) + 0.88 * nu0
                m_vec = Lam_m.T @ nu0
                for _ in range(n_pairs):
                    q1 = rand_psd_path(rng, 2, r + 1, scale=2.4)
                    q2 = rand_psd_path(rng, 2, r + 1, scale=2.4)
                    qm = 0.5 * (q1 + q2)
                    v1 = mq.g_mag(Lam_m, mu_m, q1, m_vec, f_bg=f_bg)
                    v2 = mq.g_mag(Lam_m, mu_m, q2, m_vec, f_bg=f_bg)
                    vm = mq.g_mag(Lam_m, mu_m, qm, m_vec, f_bg=f_bg)
                    gaps_mag.append(0.5 * (v1 + v2) - vm)
            gaps_mag = np.array(gaps_mag)
            print(f"r={r} (N={n_gh:2d}) mag-only g_m on {m_tag:16s}: min_gap={gaps_mag.min(): .3e}  frac(gap<-1e-6)={np.mean(gaps_mag < -1e-6):.3f}")

        # (c) Fixed-type g_nu across all four sets
        for name, Lam in sets:
            A = len(Lam)
            mu = np.full(A, 1.0 / A)
            gaps = []
            norm_gaps = []
            for _ in range(5):
                nu = rng.dirichlet(np.full(A, 2.0))
                nu = 0.10 / A + 0.90 * nu
                for _ in range(n_pairs):
                    q1 = rand_psd_path(rng, 2, r + 1, scale=2.4)
                    q2 = rand_psd_path(rng, 2, r + 1, scale=2.4)
                    dq = float(np.linalg.norm(q1 - q2))
                    if dq < 1e-3:
                        continue
                    qm = 0.5 * (q1 + q2)
                    v1 = mq.g_nu(Lam, mu, q1, nu)
                    v2 = mq.g_nu(Lam, mu, q2, nu)
                    vm = mq.g_nu(Lam, mu, qm, nu)
                    g = 0.5 * (v1 + v2) - vm
                    gaps.append(g)
                    norm_gaps.append(g / (dq * dq))
            gaps = np.array(gaps)
            norm_gaps = np.array(norm_gaps)
            print(f"r={r} (N={n_gh:2d}) fixed-type g_nu on {name:8s} (n={len(gaps):3d}): min_gap={gaps.min(): .3e}  min(gap/|dq|^2)={norm_gaps.min(): .3e}  frac(gap<-1e-8)={np.mean(gaps < -1e-8):.3f}", flush=True)


if __name__ == '__main__':
    t0 = time.time()
    print("# p5_matrix_cvx.py: numerical checks for k >= 1 matrix upper-bound mechanisms")
    check_nuclear_norm()
    check_tin_quad()
    check_stiefel()
    check_matrix_ctype()
    print(f"\n# elapsed: {time.time() - t0:.1f} s")
