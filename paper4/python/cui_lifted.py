# One-level lifted Gordon bound (Paper III lem:lifted1) for paper4: full functional F(kappa) - F(0) at the branch optima,
# sup over beta, inf over Lam (grid up to 4096 Lam*), x-term in closed form. z quenched, NX=256 zeta draws per z (log-mean-exp
# biased upwards at large kappa). Output of results/cui_lifted_lam0.01.log.
import sys, numpy as np
import cui_gordon as cg
from multiprocessing import Pool
from scipy.special import logsumexp
sig = cg.sig
CASES = [('pos',0.5,0,0.220,0.0199,0.00645,0.0227), ('pos',1.0,0,0.247,0.0306,0.00706,0.0286),
         ('sem',1.25,0.485,0,0.0254,0.00543,0.0267), ('sem',2.0,0.647,0,0.0135,0.00467,0.04)]
NZ, NX = 100, 256
LF = np.concatenate([np.exp(np.linspace(np.log(0.25), np.log(8.0), 17)), 2.0**np.arange(4, 13)])   # Lam / Lam* grid
def one(args):
    lab, a, thp, m, Qw, b, Lam, seed = args
    r = np.random.default_rng(1000+seed)
    z1 = r.standard_normal((NZ, 2)); z2 = r.standard_normal((NZ, 2)); ze = r.standard_normal((NZ, NX, 2))
    t1, t2 = cg.targets(sig*z1[:, 0], sig*z1[:, 1])
    c = cg.PI[None, :]*m + sig*thp*z1 + sig*m*z2
    w = c[:, None, :] + np.sqrt(Qw)*ze
    T1 = np.repeat(t1, NX); T2 = np.repeat(t2, NX)
    return np.stack([cg.prox_min(w[..., 0].ravel(), w[..., 1].ravel(), T1, T2, Lam*f)[0].reshape(NZ, NX) for f in LF])
xs = np.linspace(0.2, 3.0, 5601)
if __name__ == '__main__':
    with Pool(26) as P:
        for cs in CASES:
            lab, a, thp, m, Qw, b0, Lam = cs
            V = np.concatenate(P.map(one, [cs + (s,) for s in range(26)]), axis=1)   # (nL, NZ, NX)
            Lams = Lam*LF
            betas = b0*np.exp(np.linspace(np.log(0.2), np.log(5), 601))
            c = np.sqrt(2*Qw/a)
            def F(kap):
                if kap == 0: per = V.mean((1, 2))
                else: per = (-(logsumexp(-kap*V, axis=2) - np.log(V.shape[2]))/kap).mean(1)
                inner = (betas[:, None]**2/(2*Lams[None, :]) + per[None, :]).min(1)
                if kap == 0: gt = -betas*c
                else:
                    u = a*kap*betas*c; x = (u + np.sqrt(u**2+4))/2
                    gt = -betas*c*x + (x**2-1-2*np.log(x))/(2*a*kap)
                tot = kap*betas**2*Qw + gt + inner
                i = tot.argmax(); return tot[i], betas[i]/b0
            F0, _ = F(0)
            out = [f"{lab} a={a}: F(0)={F0:.7f} (b/b*={F(0)[1]:.2f})"]
            for kap in [10, 30, 100, 300, 1000, 3000, 1e4, 3e4, 1e5]:
                v, bb = F(kap); out.append(f"k={kap:g}: {v-F0:+.2e} (b/b*={bb:.2f})")
            print(" | ".join(out), flush=True)
