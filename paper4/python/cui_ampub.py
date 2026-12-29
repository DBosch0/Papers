# Upper bound from finitely many GAMP steps with a Gibbs-smoothed proximal denoiser (paper4.tex, prop:ampub; exploratory).
#
# Weight: Q = sqrt(d)(th' e1 + m e2) + Q_perp, with Q_perp = sqrt(d) x^T / (sig sqrt(p)) the T-th iterate of the AMP below, run on
# A = (P_perp tokens)/(sig sqrt p) in R^{N x p} (rows = tokens, N = 2n, entries N(0,1/p)), independent of the row inputs z.
#   p^t = A x^t - a_{t-1} s^{t-1},  s^t = (softprox_{tau_t}(b + p^t) - b - p^t)/tau_t  (per sample, 2 rows),
#   u^t = A^T s^t + (N/p) <-div s^t> x^t,  x^{t+1} = a_t u^t,  x^0 = 0,
# softprox_tau(w) = Gibbs mean of exp(-beta[g(h,h*) + |h-w|^2/(2 tau)]): globally Lipschitz since 0 <= g <= 2 sig^2.
# The schedule (tau_t, a_t) is FROZEN (chosen on a pilot sample), so the algorithm is a fixed Lipschitz AMP and state evolution
# (berthiermontanaringuyen2020, gerbelotberthier2023) gives, for each fixed T, the limit of the exact risk of the iterate:
#   U_T = E g(b + p^T + a_{T-1} s^{T-1}(p^{T-1}), h*) + lam/(2 alpha)(th'^2 + m^2 + K_TT/sig^2),
# with (p^t)_t a centred Gaussian process per token, independent of z, E p^t p^s = K_ts, K_{t+1,s+1} = 2 alpha a_t a_s E[s^t s^s].
# Pilot mode chooses (beta, overlap, T) with GAMP's adaptive schedule; eval mode re-runs the frozen schedule on independent
# samples (R replicates of the whole recursion) and reports mean and standard error over replicates.
#
# Usage (from code/): python cui_ampub.py lam [alphas betas R] > ../results/cui_ampub_lam0.01.log   (defaults: all alphas of BRANCH,
#   betas 700,1000,1500,2000, R=5)
import sys, numpy as np
from multiprocessing import Pool
import cui_gordon as cg
sig = cg.sig; PI = cg.PI

def ghnodes(K):
    x, w = np.polynomial.hermite_e.hermegauss(K); w = w/w.sum()
    X1, X2 = np.meshgrid(x, x, indexing='ij'); return X1.ravel(), X2.ravel(), np.outer(w, w).ravel()

def softprox(w1, w2, t1, t2, tau, beta, nodes, chunk=4000):
    if np.isinf(beta):                                       # hard (global) proximal map, for comparison only: not Lipschitz
        _, h1, h2 = cg.prox_min(w1, w2, t1, t2, 1/(2*tau)); return h1, h2
    X1, X2, W = nodes; sd = np.sqrt(tau/beta)
    o1 = np.empty_like(w1); o2 = np.empty_like(w2)
    for i in range(0, len(w1), chunk):
        a1 = w1[i:i+chunk, None] + sd*X1[None]; a2 = w2[i:i+chunk, None] + sd*X2[None]
        E = -beta*cg.g(a1, a2, t1[i:i+chunk, None], t2[i:i+chunk, None]); E -= E.max(1, keepdims=True)
        P = W[None]*np.exp(E); P /= P.sum(1, keepdims=True)
        o1[i:i+chunk] = (P*a1).sum(1); o2[i:i+chunk] = (P*a2).sum(1)
    return o1, o2

def se(alpha, lam, thp, m, beta, T, N, seed, K=24, tau0=17.0, sched=None):
    """state evolution; sched=None: adaptive GAMP schedule (returned); else frozen (taus, as). Returns risks[t] (t=1..T),
    per-batch risks at each t (10 batches), schedule."""
    r = np.random.default_rng(seed); nodes = ghnodes(K)
    z1 = r.standard_normal((N, 2)); z2 = r.standard_normal((N, 2)); xi = r.standard_normal((N, 2, T+1))
    t1, t2 = cg.targets(sig*z1[:, 0], sig*z1[:, 1])
    b = sig*(thp*z1 + m*z2) + PI[None]*m; kap = lam/sig**2
    Kc = np.zeros((T+2, T+2)); S = []; taus = []; As = []; risks = []
    tau = tau0 if sched is None else sched[0][0]
    for t in range(T+1):
        if t == 0: p = np.zeros((N, 2))
        else:
            Lc = np.linalg.cholesky(Kc[1:t+1, 1:t+1] + 1e-14*np.eye(t)); p = xi[:, :, :t] @ Lc[t-1, :t]
        if t >= 1:
            f = b + p + As[t-1]*S[t-1]
            val = cg.g(f[:, 0], f[:, 1], t1, t2) + lam/(2*alpha)*(thp**2 + m**2 + Kc[t, t]/sig**2)
            risks.append(val.mean())
            if t == T: break
        if sched is not None: tau = sched[0][t]
        h1, h2 = softprox(b[:, 0]+p[:, 0], b[:, 1]+p[:, 1], t1, t2, tau, beta, nodes)
        s = (np.stack([h1, h2], 1) - b - p)/tau
        if sched is None:
            if t == 0:
                eps = 1e-4
                g1, _ = softprox(b[:, 0]+eps, b[:, 1], t1, t2, tau, beta, nodes); k1, _ = softprox(b[:, 0]-eps, b[:, 1], t1, t2, tau, beta, nodes)
                _, g2 = softprox(b[:, 0], b[:, 1]+eps, t1, t2, tau, beta, nodes); _, k2 = softprox(b[:, 0], b[:, 1]-eps, t1, t2, tau, beta, nodes)
                ds = (0.5*(((g1-k1)/(2*eps)).mean() + ((g2-k2)/(2*eps)).mean()) - 1)/tau
            else:
                ds = (s*p).mean()/Kc[t, t]                     # Stein: E[ds/dp] = E[s p]/K_tt
            taur = 1/(2*alpha*(-ds)); at = taur/(1+kap*taur)
        else:
            at = sched[1][t]
        taus.append(tau); As.append(at); S.append(s)
        for u in range(t+1):
            Kc[t+1, u+1] = Kc[u+1, t+1] = at*As[u]*2*alpha*(S[t]*S[u]).mean()
        tau = at                                               # GAMP: prox parameter = Onsager coefficient
    return np.array(risks), (taus, As), Kc

def pilot(args):
    alpha, lam, br, x, beta, T = args
    thp, m = (0.0, x) if br == 'pos' else (x, 0.0)
    risks, sched, _ = se(alpha, lam, thp, m, beta, T, 20000, seed=21)
    return args, risks, sched

def evaluate(args):
    alpha, lam, br, x, beta, T, sched, rep, K = args
    thp, m = (0.0, x) if br == 'pos' else (x, 0.0)
    risks, _, Kc = se(alpha, lam, thp, m, beta, T, 100000, seed=1000+rep, K=K, sched=sched)
    return args, risks[-1], Kc[T, T]

BRANCH = {0.5: [('pos', 0.220)], 0.75: [('pos', 0.239)], 1.0: [('pos', 0.247)], 1.25: [('pos', 0.250), ('sem', 0.485)],
          1.5: [('sem', 0.554)], 1.75: [('sem', 0.606)], 2.0: [('sem', 0.647)], 2.5: [('sem', 0.707)], 3.0: [('sem', 0.747)],
          4.0: [('sem', 0.797)]}   # branch optima of e from results/cui_point_lam0.01.log

def hardcheck(alpha, lam, m, T=12, N=20000, thp=0.0):
    """adaptive GAMP state evolution on the positional branch with the hard prox (beta=inf) and with beta=1000: Q_w, correlation of
    successive iterates, risk of the iterate"""
    for beta in (np.inf, 1000.0):
        risks, (taus, As), Kc = se(alpha, lam, thp, m, beta, T, N, seed=5)
        for t in range(1, T+1):
            rho = Kc[t, t-1]/np.sqrt(Kc[t, t]*Kc[t-1, t-1]) if t >= 2 else 0.0
            print(f'beta={beta} t={t:2d} Qw={Kc[t, t]:.4f} corr(p^t,p^(t-1))={rho:.7f} tau={taus[t-1] if t-1 < len(taus) else float("nan"):.4f} '
                  f'risk={risks[t-1]*1e3:.5f}e-3', flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'hard':      # python cui_ampub.py hard [alpha thp m T] > ../results/cui_ampub_hardprox_lam0.01.log
        a_, th_, m_, T_ = (1.0, 0.0, 0.247, 12) if len(sys.argv) < 6 else (float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
        print(f'# cui_ampub.py hard: alpha={a_}, th\'={th_}, m={m_}, lam=0.01, N=2e4 (seed 5), adaptive GAMP schedule, tau_0=17, T={T_}')
        hardcheck(a_, 0.01, m_, T=T_, thp=th_); sys.exit()
    # optional: alphas (comma list), betas (comma list), number of replicates R
    lam = float(sys.argv[1]); T = 20
    if len(sys.argv) > 2:
        al = [float(a) for a in sys.argv[2].split(',')]
        BRANCH = {a: BRANCH.get(a, [('pos', 0.250), ('sem', float(np.interp(a, [1.0, 1.25, 1.5], [0.393, 0.485, 0.554])))]) for a in al}
    betas = [int(b) for b in sys.argv[3].split(',')] if len(sys.argv) > 3 else [700, 1000, 1500, 2000]
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 5; offs = [-0.04, 0.0, 0.04]
    print(f'# cui_ampub.py lam={lam} sig={sig} om={cg.om}; pilot N=2e4 (seed 21), adaptive GAMP schedule, T<={T}, '
          f'beta in {betas}, overlap offsets {offs} around the branch optimum (interpolated where not computed), GH 24x24 for the Gibbs mean;')
    print(f'# eval: frozen schedule and T from the best pilot, N=1e5, {R} independent replicates (seeds 1000+r) of the whole '
          'recursion; U_amp = mean, s.e. = std/sqrt(R); plus one replicate with GH 40x40 (quadrature check)', flush=True)
    jobs = [(a, lam, br, x0+dx, be, T) for a, L in BRANCH.items() for br, x0 in L for be in betas for dx in offs]
    best = {}
    with Pool(26) as P:
        for args, risks, sched in P.imap_unordered(pilot, jobs):
            a, _, br, x, be, _ = args; tb = int(np.argmin(risks[4:])) + 5     # stop at t >= 5
            print(f'pilot alpha={a:4.2f} {br} x={x:.3f} beta={be:5d} | best t={tb:2d} risk {risks[tb-1]*1e3:.5f}e-3 | '
                  f'last {risks[-1]*1e3:.5f}e-3', flush=True)
            key = (a, br)
            if key not in best or risks[tb-1] < best[key][0]:
                best[key] = (risks[tb-1], x, be, tb, (sched[0][:tb], sched[1][:tb]))
        ev = [(a, lam, br, x, be, tb, sch, rep, 24) for (a, br), (_, x, be, tb, sch) in best.items() for rep in range(R)]
        ev += [(a, lam, br, x, be, tb, sch, 0, 40) for (a, br), (_, x, be, tb, sch) in best.items()]
        res = {}
        for args, val, Qw in P.imap_unordered(evaluate, ev):
            res.setdefault((args[0], args[2], args[8]), []).append((args[7], val, Qw))
    for (a, br) in sorted(best):
        _, x, be, tb, _ = best[(a, br)]
        rr = sorted(res[(a, br, 24)]); v = np.array([r[1] for r in rr]); q = np.mean([r[2] for r in rr]); v40 = res[(a, br, 40)][0][1]
        print(f'alpha={a:4.2f} {br} | U_amp {v.mean():.6f} ({v.std(ddof=1)/np.sqrt(len(v)):.1e}) | x={x:.3f} beta={be} T={tb} '
              f'Qw={q:.4f} | GH40 rep0 {v40:.6f} vs GH24 rep0 {v[0]:.6f}', flush=True)
