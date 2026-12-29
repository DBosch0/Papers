# Approximate achievability for paper4: G(D) = E[g(hhat(w)+Delta) - g(hhat(w))] at the branch optima (stationary constant
# schedule, P' = cP + sqrt(Q(1-c^2)) xi, c = 1 - D/(2Q)), so that U_T = e + G(D_T). Hard prox (ng=81, nref=150), 52 x 2e4 samples.
# Optima from results/cui_point_lam0.01_digits.log. Output: results/cui_dgap_lam0.01.log.
import sys, numpy as np
import cui_gordon as cg
from multiprocessing import Pool
sig = cg.sig
CASES = [('pos',0.5,0,0.220,0.0199,0.0227), ('pos',1.0,0,0.247,0.0306,0.0286), ('pos',2.0,0,0.253,0.0402,0.04),
         ('sem',1.25,0.485,0,0.0254,0.0267), ('sem',2.0,0.647,0,0.0135,0.04), ('sem',4.0,0.797,0,0.0036,0.0806)]
Ds = [1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2]
NS = 20000
def one(args):
    lab, a, thp, m, Qw, Lam, seed = args
    r = np.random.default_rng(seed)
    z1 = r.standard_normal((NS, 2)); z2 = r.standard_normal((NS, 2)); x = r.standard_normal((NS, 2)); xi = r.standard_normal((NS, 2))
    t1, t2 = cg.targets(sig*z1[:, 0], sig*z1[:, 1])
    b = cg.PI[None, :]*m + sig*thp*z1 + sig*m*z2
    P = np.sqrt(Qw)*x
    _, h1, h2 = cg.prox_min(b[:, 0]+P[:, 0], b[:, 1]+P[:, 1], t1, t2, Lam, ng=81, nref=150)
    g0 = cg.g(h1, h2, t1, t2)
    out = [g0.sum()]
    for D in Ds:
        c = 1 - D/(2*Qw); Pn = c*P + np.sqrt(Qw*(1-c**2))*xi; d = Pn - P
        out.append((cg.g(h1+d[:, 0], h2+d[:, 1], t1, t2) - g0).sum())
    return np.array(out)
if __name__ == '__main__':
    with Pool(26) as P:
        for cs in CASES:
            R = np.array(P.map(one, [cs + (s,) for s in range(52)])); N = NS*len(R)
            per = R/NS; mean = per.mean(0); se = per.std(0, ddof=1)/np.sqrt(len(R))
            print(f"{cs[0]} a={cs[1]}: E g(h)={mean[0]:.6f} | " + " | ".join(f"D={D:g}: G={mean[i+1]:+.3e}({se[i+1]:.1e}) G/D={mean[i+1]/D:+.3f}" for i, D in enumerate(Ds)), flush=True)
