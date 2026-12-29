# Finite-d check of prop:linub (paper4.tex): build the ridge-type weight of cui_linub.py explicitly from the data and evaluate
# the exact ERM objective (exact token Gram, cui_erm.obj). Should approach U_lin(params) as d grows.
# Usage: python cui_linub_check.py lam alpha thp m c s0 mu d1,d2,.. seeds
import sys, numpy as np
import cui_gordon as cg, cui_linub as cl, cui_erm as ce
sig = cg.sig
lam, alpha, thp, m, c, s0, mu = map(float, sys.argv[1:8]); ds = [int(x) for x in sys.argv[8].split(',')]; seeds = int(sys.argv[9])
nin, nout = cl.gh2(4), cl.gh2(12)
# limit value at these parameters (fresh large sample)
S = cl.Sample(100000, 12)
val, se, info = cl.ulin(S, alpha, lam, np.array([thp, m, np.log(c), s0, np.log(mu)]), nin, nout, NB=10)
print(f'# cui_linub_check.py lam={lam} alpha={alpha} th\'={thp} m={m} c={c} s0={s0} mu={mu}: limit U_lin = {val:.6f} ({se:.1e}), '
      f'predicted Qw={info["Qw"]:.4f}, s={info["s"]:.4f}')
m1 = cl.mp_moments(1/(2*alpha), c)[0]
for d in ds:
    n = int(round(alpha*d)); N = 2*n; out = []
    for sd in range(seeds):
        X, Qs, u, T, Gram, r = ce.make(d, n, 100*sd + 7)
        e1 = Qs/np.linalg.norm(Qs); e2 = u - (u@e1)*e1; e2 /= np.linalg.norm(e2)
        z1 = X@e1/sig; z2 = X@e2/sig                                     # (n,2) row inputs
        Ssmp = cl.Sample(1, 0); Ssmp.z1, Ssmp.z2 = z1, z2
        Ssmp.t1, Ssmp.t2 = T[:, 0, 0], T[:, 1, 1]                          # exact targets (h* uses ||Q*|| exactly)
        c0 = Ssmp.base(thp, m)
        d1, d2 = cl.choose_delta(Ssmp, c0, s0, mu, nin)
        v = np.stack([d1, d2], 1).reshape(N)/m1
        Xp = (X - z1[:, :, None]*sig*e1 - z2[:, :, None]*sig*e2).reshape(N, d)/sig
        rt = np.linalg.solve(Xp.T@Xp + N*c*np.eye(d), Xp.T@v)
        Q = np.sqrt(d)*(thp*e1 + m*e2) + np.sqrt(d)*rt/sig
        f, _ = ce.obj(Q, X, u, T, Gram, lam, d)
        Gr = (Xp@rt).reshape(n, 2) - np.stack([d1, d2], 1)
        out.append((f, rt@rt, Gr.std()))
    o = np.array(out)
    print(f'd={d:5d} n={n:5d} | exact objective {o[:, 0].mean():.6f} ({o[:, 0].std(ddof=1)/np.sqrt(seeds):.1e}) | '
          f'Qw {o[:, 1].mean():.4f} | std of G r - delta {o[:, 2].mean():.4f}', flush=True)
