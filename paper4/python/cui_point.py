# Precise branch values of the Gordon potential e (paper4.tex, def:potential) at a few points near the branch optima found by
# cui_branches.py on the N=4000 grids, with a large independent Monte Carlo sample (seed 7). For each alpha and branch:
# the grid optimum (x*, r*); where the positional optimum has m < 0.1, also the m = 0.25 basin that finite-d ERM finds, at
# the Qw minimising e for m = 0.25 on the grid. Since e is stationary at the optimum, evaluating there is accurate to second
# order in the location error. Monte Carlo standard error from 10 batches. The infimum over Lam uses a log grid on
# [3e-3, 30] together with the exact limit Lam -> infinity, M_inf = E g(w, h*) (no minimisation); omitting Lam in (30, inf)
# can only raise the computed value, and the optimal Lam is flagged if it lies at an end of the grid.
# M values are cached in cui_point_lam<lam>_N<N>.npz (reused if present).
# Usage: python cui_point.py lam N [digits]   (optional third argument: number of decimals printed, default 5; reads results/cui_branches_lam<lam>.log and code/cui_grid_pos.npz)
import sys, os, re, numpy as np
from multiprocessing import Pool
from scipy.interpolate import CubicSpline
import cui_gordon as cg
lam = float(sys.argv[1]); N = int(sys.argv[2]); NB = 10; DIG = int(sys.argv[3]) if len(sys.argv) > 3 else 5
LAMS = np.exp(np.linspace(np.log(3e-3), np.log(30.0), 49))
FL = np.linspace(np.log(3e-3), np.log(30.0), 961); FLAM = np.exp(FL)
BETA = np.concatenate([[0.0], np.logspace(-6, 1, 1401)])

def evalue(Ms, Minf, r, alpha, x):
    Mf = CubicSpline(np.log(LAMS), Ms)(FL)
    G = lambda b: min((cg.L*b*b/(4*FLAM) + Mf).min(), Minf)
    F = lambda b: -b*np.sqrt(cg.L*r/alpha) + G(b)
    Fs = np.array([F(b) for b in BETA]); ib = int(Fs.argmax())
    a, b = BETA[max(ib-1, 0)], BETA[min(ib+1, len(BETA)-1)]; gr = (np.sqrt(5)-1)/2
    for _ in range(60):
        c, d = b-gr*(b-a), a+gr*(b-a)
        if F(c) >= F(d): b = d
        else: a = c
    bs = 0.5*(a+b); fb = F(bs)
    if Fs[ib] > fb: fb, bs = Fs[ib], BETA[ib]
    V = cg.L*bs*bs/(4*FLAM) + Mf; jl = int(V.argmin()); inf_used = Minf < V[jl]
    return fb + lam/(2*alpha)*(x*x + r/cg.sig**2), bs, (np.inf if inf_used else FLAM[jl]), (jl in (0, len(FL)-1)) and not inf_used

G = None
def init():
    global G; G = cg.Gordon(1.0, 0.0, N=N, seed=7)
def task(args):
    key, thp, m, r, l = args
    w = G.fields(thp, m, r); v, _, _ = cg.prox_min(w[:, 0], w[:, 1], G.t1, G.t2, l)
    return key, l, v.mean(), v.reshape(NB, -1).mean(1)

if __name__ == '__main__':
    opt = {}
    for line in open(f'../results/cui_branches_lam{lam:g}.log'):
        m = re.match(r"\s*([\d.]+) \| pos [\d.]+ \(m=([\d.]+), Qw=([\d.]+);.*\| sem [\d.]+ \(th'=([\d.]+), Qw=([\d.]+);", line)
        if m: a = float(m.group(1)); opt[a] = dict(pos=(float(m.group(2)), float(m.group(3))), sem=(float(m.group(4)), float(m.group(5))))
    from scipy.optimize import minimize_scalar
    from scipy.interpolate import RegularGridInterpolator
    def best_r_pos(m, alpha):
        Z = np.load('cui_grid_pos.npz'); M = Z['M'][0]; lr = np.log(Z['RS']); ll = np.log(Z['LAMS'])
        I = [RegularGridInterpolator((Z['MS'], lr), M[:, :, j], method='cubic') for j in range(len(ll))]
        def e(lrv):
            Ms = np.array([f([[m, lrv]])[0] for f in I]); Mf = CubicSpline(ll, Ms)(np.linspace(ll[0], ll[-1], 961))
            FLg = np.exp(np.linspace(ll[0], ll[-1], 961))
            F = lambda b: -b*np.sqrt(cg.L*np.exp(lrv)/alpha) + (cg.L*b*b/(4*FLg) + Mf).min()
            return max(F(b) for b in BETA) + lam/(2*alpha)*(m*m + np.exp(lrv)/cg.sig**2)
        return float(np.exp(minimize_scalar(e, bounds=(lr[0], lr[-1]), method='bounded').x))
    pts = {}
    for a, o in opt.items():
        for kind in ('pos', 'sem'):
            x, r = o[kind]; cand = [(x, r)]
            if kind == 'pos' and x < 0.1: cand.append((0.25, round(best_r_pos(0.25, a), 5)))
            for c in cand: pts.setdefault((kind, round(c[0], 4), round(c[1], 5)), set()).add(a)
    cache = f'cui_point_lam{lam:g}_N{N}.npz'
    keys = sorted(pts)
    if os.path.exists(cache):
        Z = np.load(cache, allow_pickle=True); Mfull = dict(zip(map(tuple, Z['keys']), Z['Mfull'])); Mb = dict(zip(map(tuple, Z['keys']), Z['Mb']))
        Mfull = {(k[0], float(k[1]), float(k[2])): v for k, v in Mfull.items()}; Mb = {(k[0], float(k[1]), float(k[2])): v for k, v in Mb.items()}
    else:
        jobs = []
        for (kind, x, r) in keys:
            thp, m = (x, 0.0) if kind == 'sem' else (0.0, x)
            jobs += [((kind, x, r), thp, m, r, l) for l in LAMS]
        Mfull = {k: np.zeros(len(LAMS)) for k in keys}; Mb = {k: np.zeros((len(LAMS), NB)) for k in keys}
        li = {l: i for i, l in enumerate(LAMS)}
        with Pool(26, initializer=init) as P:
            for key, l, mf, mb in P.imap_unordered(task, jobs, chunksize=2): Mfull[key][li[l]] = mf; Mb[key][li[l]] = mb
        np.savez(cache, keys=np.array(keys, dtype=object), Mfull=np.array([Mfull[k] for k in keys]), Mb=np.array([Mb[k] for k in keys]))
    # M at Lam = infinity: E g(w, h*), no minimisation
    Gm = cg.Gordon(1.0, 0.0, N=N, seed=7); Minf, Minfb = {}, {}
    for (kind, x, r) in keys:
        thp, m = (x, 0.0) if kind == 'sem' else (0.0, x)
        w = Gm.fields(thp, m, r); v = cg.g(w[:, 0], w[:, 1], Gm.t1, Gm.t2); Minf[(kind, x, r)] = v.mean(); Minfb[(kind, x, r)] = v.reshape(NB, -1).mean(1)
    print(f'# cui_point.py lam={lam} N={N} seed=7 sig={cg.sig} om={cg.om}: e at points near the branch optima of cui_branches.py;')
    print('# best point per branch, MC s.e. from 10 batches; "pts" lists every evaluated (x, Qw): e')
    for a in sorted(opt):
        out = []
        for kind in ('pos', 'sem'):
            res = []
            for (k, x, r) in pts:
                if k != kind or a not in pts[(k, x, r)]: continue
                v, b, l, edge = evalue(Mfull[(k, x, r)], Minf[(k, x, r)], r, a, x)
                vb = np.array([evalue(Mb[(k, x, r)][:, j], Minfb[(k, x, r)][j], r, a, x)[0] for j in range(NB)])
                res.append((v, vb.std(ddof=1)/np.sqrt(NB), x, r, b, l, edge))
            res.sort(); out.append((kind, res))
        line = f'{a:5.2f}'
        for kind, res in out:
            v, se, x, r, b, l, edge = res[0]
            line += f' | {kind} {v:.{DIG}f} ({se:.{DIG}f}) ({"th" if kind == "sem" else "m"}={x:.3f}, Qw={r:.4f}; b={b:.3g}, Lam={l:.3g}{", Lam-edge" if edge else ""})'
        print(line, flush=True)
        for kind, res in out:
            print('#   ' + kind + ' pts: ' + '  '.join(f'({x:.3f},{r:.4f}): {v:.5f}' for v, se, x, r, *_ in sorted(res, key=lambda t: (t[2], t[3]))))
