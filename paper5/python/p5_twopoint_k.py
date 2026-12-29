"""Paper V notes, lem:twopoint_k: the fixed-type functional of a two-point set {a,b} in R^2 on full 2x2 PSD
step paths reduces to the Ising functional at the scalar path d^T q d plus linear terms:
    g_nu(q) = g_m(d^T q d) + int (c^T q c + 2 m c^T q d) ds - sum_x nu_x log(2 mu(x)),
with c=(a+b)/2, d=(b-a)/2, m=nu_b-nu_a.  Both sides use the quadrature of p5_matrix_cvx.py (zeta_1=1/2 for r=1).
Also reports the quadrature error of g_nu in p5_matrix_cvx.py (r=1 with 12 nodes, r=0 with 26 nodes).
Usage (from code/): python3 p5_twopoint_k.py      (about 3 minutes; log: results/p5_twopoint_k.log)
"""
import numpy as np
from p5_matrix_cvx import MatrixQuadrature2D, rand_psd_path

ising = np.array([[-1.0, 0.0], [1.0, 0.0]])
print("# p5_twopoint_k.py")
print("# 1. two-point identity: max |lhs - rhs| over 10 random (a, b, nu, mu, q), by number of nodes", flush=True)
for r, nodes in ((0, (20, 40, 80, 160)), (1, (12, 20, 32))):
    for n_gh in nodes:
        rng = np.random.default_rng(11)
        mq = MatrixQuadrature2D(r=r, n_gh=n_gh)
        err = 0.0
        for _ in range(10):
            a, b = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 2)
            c, d = (a + b) / 2, (b - a) / 2
            nub = rng.uniform(0.15, 0.85)
            nu = np.array([1 - nub, nub])
            m = nu[1] - nu[0]
            mub = rng.uniform(0.2, 0.8)
            mu = np.array([1 - mub, mub])
            q = rand_psd_path(rng, 2, r + 1, scale=1.5)
            qi = np.zeros_like(q)
            qi[:, 0, 0] = [d @ x @ d for x in q]
            lin = np.mean([c @ x @ c + 2 * m * (c @ x @ d) for x in q])
            lhs = mq.g_nu(np.stack([a, b]), mu, q, nu)
            rhs = mq.g_nu(ising, np.array([0.5, 0.5]), qi, nu) + lin - nu @ np.log(2 * mu)
            err = max(err, abs(lhs - rhs))
        print(f"r={r} N={n_gh:3d}: max_err = {err:.3e}", flush=True)

print("# 2. quadrature error of the midpoint gap of g_nu, as in part 4 of p5_matrix_cvx.py (10 pairs per set)")
ang = np.array([0.0, 2.0, 4.0]) * np.pi / 3.0
sets = {"cube2": np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]),
        "binary2": np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]),
        "potts3": np.stack([np.cos(ang), np.sin(ang)], axis=1),
        "asym4": np.array([[-0.8, -0.3], [0.9, -0.2], [-0.1, 0.85], [0.4, 0.5]])}
for r, lo, hi in ((0, 26, 80), (1, 12, 24)):
    m_lo, m_hi = MatrixQuadrature2D(r=r, n_gh=lo), MatrixQuadrature2D(r=r, n_gh=hi)
    for name, Lam in sets.items():
        rng = np.random.default_rng(5)
        A = len(Lam)
        mu = np.full(A, 1.0 / A)
        rows = []
        for _ in range(10):
            nu = 0.1 / A + 0.9 * rng.dirichlet(np.full(A, 2.0))
            q1, q2 = (rand_psd_path(rng, 2, r + 1, scale=2.4) for _ in range(2))
            gap = [0.5 * (mq.g_nu(Lam, mu, q1, nu) + mq.g_nu(Lam, mu, q2, nu)) - mq.g_nu(Lam, mu, (q1 + q2) / 2, nu)
                   for mq in (m_lo, m_hi)]
            rows.append(gap)
        rows = np.array(rows)
        print(f"r={r} {name:8s} N={lo}->{hi}: max |change of gap| = {np.abs(rows[:, 0] - rows[:, 1]).max():.2e}, "
              f"min gap at N={hi}: {rows[:, 1].min(): .3e}", flush=True)
