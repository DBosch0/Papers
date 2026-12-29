# One-level lifted Gordon bound (Paper III lem:lifted1) for paper4: first-order criterion at the branch optima.
# R = E_z Var_zeta m_Lam(c(z)+sqrt(Qw) zeta) / (beta^2 Qw); the lifted bound improves e at first order in kappa iff R < 1.
# Optima (th', m, Qw, beta, Lam) from results/cui_point_lam0.01_digits.log. Output of results/cui_lifted_ratio_lam0.01.log.
import sys, numpy as np
import cui_gordon as cg
from multiprocessing import Pool
sig = cg.sig
# (label, alpha, th', m, Qw, beta, Lam) from results/cui_point_lam0.01_digits.log
CASES = [('pos',0.5,0,0.220,0.0199,0.00645,0.0227), ('pos',1.0,0,0.247,0.0306,0.00706,0.0286), ('pos',1.25,0,0.250,0.0345,0.00736,0.0312),
         ('pos',2.0,0,0.253,0.0402,0.00804,0.04), ('sem',1.25,0.485,0,0.0254,0.00543,0.0267), ('sem',1.5,0.554,0,0.0204,0.00516,0.0312),
         ('sem',2.0,0.647,0,0.0135,0.00467,0.04), ('sem',3.0,0.747,0,0.0065,0.00392,0.0593), ('sem',4.0,0.797,0,0.0036,0.00343,0.0806)]
NZ, NX = 150, 128
def one(args):
    lab, a, thp, m, Qw, b, Lam, seed = args
    r = np.random.default_rng(seed)
    z1 = r.standard_normal((NZ, 2)); z2 = r.standard_normal((NZ, 2)); ze = r.standard_normal((NZ, NX, 2))
    t1, t2 = cg.targets(sig*z1[:, 0], sig*z1[:, 1])
    c = cg.PI[None, :]*m + sig*thp*z1 + sig*m*z2
    w = c[:, None, :] + np.sqrt(Qw)*ze
    T1 = np.repeat(t1, NX); T2 = np.repeat(t2, NX)
    v, _, _ = cg.prox_min(w[..., 0].ravel(), w[..., 1].ravel(), T1, T2, Lam)
    v = v.reshape(NZ, NX)
    return v
if __name__ == '__main__':
    with Pool(26) as P:
        for cs in CASES:
            lab, a, thp, m, Qw, b, Lam = cs
            vs = np.concatenate(P.map(one, [cs + (s,) for s in range(26)]))
            cv = vs.var(1, ddof=1).mean(); tot = vs.var()
            ref = 2*Lam**2*Qw**2/a; bq = b**2*Qw
            # per-z conditional variances, SE over z
            se = vs.var(1, ddof=1).std()/np.sqrt(len(vs))
            print(f"{lab} a={a}: E m={vs.mean():.6f}  E_z Var_zeta m={cv:.4e} (se {se:.1e})  total Var={tot:.4e}  b^2Qw={bq:.4e}  2Lam^2Qw^2/a={ref:.4e}  R={cv/bq:.3f}", flush=True)
