# Restricted Gordon lower bounds for cor:uncond (paper4.tex): infima of the Gordon potential e over the overlap regions
#   R_sem(delta) = {|th'| <= delta}   (a semantic minimiser is proved where inf_{R_sem} e > U_lin)
#   R_pos(delta) = {|th'| >= delta}   (|th'| < delta is proved where inf_{R_pos} e > U_lin)
#   R_m(delta')  = {|m| <= delta'}    (|m| > delta' is proved where inf_{R_m} e > U_lin)
# with U_lin from cui_linub.py. The low parts of the regions (near the branch optima and the region boundaries, located
# on the N = 4000 full grid of cui_offbranch.py) are tabulated with a large independent sample (N = 1e5, seed 13); the rest of
# each region is covered by the full grid, whose values are shifted down by the largest offset (grid - fine) observed on the
# grid points common to both, and reported separately.
#
# Numerical conventions as in cui_offbranch.py: grid and local refinement for the inner prox (cui_gordon.prox_min); inf over Lam by a cubic spline in
# log Lam on a log grid together with the limit Lam -> infinity; max over beta on a log grid with golden-section refinement;
# min over Qw by a cubic spline in log Qw. Common random numbers at all points. Monte Carlo s.e. from 10 batches, at the
# minimising point (Qw, Lam, beta fixed at their full-sample optimum).
#
# Usage (from code/):
#   python cui_regions.py tab [N]               tabulate (resumable checkpoint cui_regions_M.npz; about 20 min on 26 cores)
#   python cui_regions.py eval lam alphas ulin  ulin = results/cui_linub_lam<lam>.log (for the margins)
# The s.e. of a fine-grid minimum is recomputed from 100 sub-batches by cui_se.py (the 10-batch estimate, also printed, is
# unreliable for seed 13; see cui_se.py). ROBUST_SE=0 restores the 10-batch s.e.
import sys, os, re, time, numpy as np
from multiprocessing import Pool
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
import cui_gordon as cg
import cui_offbranch as ob

TH1 = np.array([0.0, 0.04, 0.08, 0.12, 0.16]); M1 = np.array([0.0, 0.06, 0.12, 0.18, 0.21, 0.24, 0.27, 0.30])
TH2 = np.array([0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.44, 0.48]); M2 = np.array([0.0, 0.06])
PTS = [(t, m) for t in TH1 for m in M1] + [(t, m) for t in TH2 for m in M2]
RS = np.exp(np.linspace(np.log(0.006), np.log(0.15), 10))
LAMS = np.exp(np.linspace(np.log(0.005), np.log(0.5), 13))
NB = 10; CK = 'cui_regions_M.npz'; DEL = 0.16; DELM = 0.06

# Optional follow-up for the rounded tie at alpha=1.15 and the positional
# tail at alpha=1. Import-time configuration also reaches forkserver workers.
EXTEND = os.environ.get('CUI_EXTEND') == '1'
if EXTEND:
    BASE_COUNT = len(PTS)
    PTS += [(t, m) for t in (0., .04, .08, .12, .16) for m in (.31, .32, .34, .36)]
    PTS += [(t, m) for t in (.50, .52, .54, .56, .58, .60, .64) for m in (0., .06)]
    CK = 'cui_regions_extended_M.npz'

G = None
def init(N):
    global G; G = cg.Gordon(1.0, 0.0, N=N, seed=13)
def task(ijk):
    i, k, l = ijk; t, m = PTS[i]
    w = G.fields(t, m, RS[k])
    if l < len(LAMS):
        v = cg.prox_min(w[:, 0], w[:, 1], G.t1, G.t2, LAMS[l])[0]
    else:
        v = cg.g(w[:, 0], w[:, 1], G.t1, G.t2)
    return ijk, v.mean(), v.reshape(NB, -1).mean(1)

def mapped_tasks(fn, jobs, workers, initializer=None, initargs=(), chunksize=1):
    # Avoid allocating an extra Python interpreter for a serial run.
    if workers == 1:
        if initializer:
            initializer(*initargs)
        yield from map(fn, jobs)
    else:
        with Pool(workers, initializer=initializer, initargs=initargs) as pool:
            yield from pool.imap_unordered(fn, jobs, chunksize=chunksize)

def tabulate(N):
    shape = (len(PTS), len(RS), len(LAMS)+1)            # last Lam slot: Lam = infinity (M_inf = E g(w, h*))
    if os.path.exists(CK):
        Z = np.load(CK); M, MB, done = Z['M'], Z['MB'], Z['done']; assert M.shape == shape and int(Z['N']) == N
    else:
        M = np.zeros(shape); MB = np.zeros(shape + (NB,)); done = np.zeros(shape, bool)
        if EXTEND and CK == 'cui_regions_extended_M.npz':
            with np.load('cui_regions_M.npz') as base:
                if int(base['N']) != N or not base['done'].all():
                    raise ValueError('Need the completed original regions grid with matching N')
                M[:BASE_COUNT], MB[:BASE_COUNT] = base['M'], base['MB']
                done[:BASE_COUNT] = True
    jobs = [ijk for ijk in np.ndindex(*shape) if not done[ijk]]
    print(f'{done.sum()} of {done.size} done; {len(jobs)} to go', flush=True)
    save = lambda: np.savez(CK, M=M, MB=MB, done=done, N=N)
    t0 = time.time(); n = 0
    workers = int(os.environ.get('CUI_WORKERS', '26'))
    for ijk, v, vb in mapped_tasks(task, jobs, workers, init, (N,), 4):
        M[ijk] = v; MB[ijk] = vb; done[ijk] = True; n += 1
        if n % (20 if workers == 1 else 200) == 0 or n == len(jobs):
            save(); el = time.time()-t0
            print(f'  {done.sum()}/{done.size}, {el/60:.1f} min, about {el/n*(len(jobs)-n)/60:.1f} min left', flush=True)
    save(); print('tabulation complete', flush=True)

FL = np.linspace(np.log(LAMS[0]), np.log(LAMS[-1]), 481); FLAM = np.exp(FL)
BETA = np.concatenate([[0.0], np.logspace(-6, 1, 1401)])
def e_val(Ms, Minf, r, alpha, lam, x2, beta=None):
    """e at one point from M on the Lam grid (+ Lam = inf); returns (value, beta, edge flag). With beta given, evaluates the
    bracket at that beta (used for batch s.e.)."""
    Mf = CubicSpline(np.log(LAMS), Ms)(FL)
    Gf = lambda b: min((cg.L*b*b/(4*FLAM) + Mf).min(), Minf)
    F = lambda b: -b*np.sqrt(cg.L*r/alpha) + Gf(b)
    ridge = lam/(2*alpha)*(x2 + r/cg.sig**2)
    if beta is not None: return F(beta) + ridge, beta, False
    Fs = np.array([F(b) for b in BETA]); ib = int(Fs.argmax())
    a, b = BETA[max(ib-1, 0)], BETA[min(ib+1, len(BETA)-1)]; gr = (np.sqrt(5)-1)/2
    for _ in range(50):
        c, d = b-gr*(b-a), a+gr*(b-a)
        if F(c) >= F(d): b = d
        else: a = c
    bs = 0.5*(a+b); v = F(bs)
    if Fs[ib] > v: v, bs = Fs[ib], BETA[ib]
    V = cg.L*bs*bs/(4*FLAM) + Mf; jl = int(V.argmin())
    edge = (Minf >= V[jl]) and jl in (0, len(FL)-1)
    return v + ridge, bs, edge

def point_min(M, MB, i, alpha, lam):
    """min over Qw at fine point i: spline in log Qw; returns value, Qw*, s.e., flags."""
    t, m = PTS[i]; x2 = t*t + m*m; lr = np.log(RS)
    vals = []; edges = 0
    for k in range(len(RS)):
        v, _, ed = e_val(M[i, k, :-1], M[i, k, -1], RS[k], alpha, lam, x2); vals.append(v); edges += ed
    vals = np.array(vals); k0 = int(vals.argmin()); qedge = k0 in (0, len(RS)-1)
    f = CubicSpline(lr, vals)
    if qedge: best, lq = vals[k0], lr[k0]
    else:
        r = minimize_scalar(f, bounds=(lr[k0-1], lr[k0+1]), method='bounded'); best, lq = (r.fun, r.x) if r.fun < vals[k0] else (vals[k0], lr[k0])
    # batch s.e. at the nearest Qw grid point, with beta fixed at its full-sample optimum
    _, bs, _ = e_val(M[i, k0, :-1], M[i, k0, -1], RS[k0], alpha, lam, x2)
    eb = [e_val(MB[i, k0, :-1, j], MB[i, k0, -1, j], RS[k0], alpha, lam, x2, beta=bs)[0] for j in range(NB)]
    return best, np.exp(lq), np.std(eb, ddof=1)/np.sqrt(NB), qedge, edges

def coarse_grid(alpha, lam):
    Z = np.load(ob.CK); M, Minf = Z['M'], Z['Minf']; lr = np.log(ob.RS); E = np.zeros((len(ob.TH), len(ob.MS)))
    for i in range(len(ob.TH)):
        for j in range(len(ob.MS)):
            x2 = ob.TH[i]**2 + ob.MS[j]**2
            vals = np.array([ob.e_point(M[i, j, k], Minf[i, j, k], ob.RS[k], alpha, lam, x2)[0] for k in range(len(ob.RS))])
            k0 = int(vals.argmin())
            if k0 in (0, len(ob.RS)-1): E[i, j] = vals[k0]; continue
            r = minimize_scalar(CubicSpline(lr, vals), bounds=(lr[k0-1], lr[k0+1]), method='bounded'); E[i, j] = min(r.fun, vals[k0])
    return E

def evaluate(lam, alphas, ulog):
    Z = np.load(CK); assert Z['done'].all(); M, MB = Z['M'], Z['MB']
    U = {}
    for line in open(ulog):
        mm = re.match(r'alpha=\s*([\d.]+) \| U_lin ([\d.]+) \(([\d.e+-]+)\)', line)
        if mm: U[float(mm.group(1))] = (float(mm.group(2)), float(mm.group(3)))
    print(f'# checkpoint {CK}')
    print(f'# cui_regions.py lam={lam} N={int(Z["N"])} (seed 13), {NB} batches; regions R_sem={{|th\'|<={DEL}}}, '
          f'R_pos={{|th\'|>={DEL}}}, R_m={{|m|<={DELM}}}; U_lin from {ulog}')
    print('# fine: inf over the fine N=1e5 point set within the region (min over Qw by spline), with its s.e. and location;')
    print('# rest: min of the N=4000 full grid over region points outside the fine set, shifted down by the largest offset')
    print('#       (grid - fine) on common points with e within 0.5e-3 of the fine minimum; region inf = min(fine, rest).')
    print('# margin = region inf - U_lin, in units of the combined s.e.; flags: Qw at grid edge / Lam at grid edge (counts).')
    fine_set = set((round(t, 3), round(m, 3)) for t, m in PTS)
    for alpha in alphas:
        res = [point_min(M, MB, i, alpha, lam) for i in range(len(PTS))]
        Ef = np.array([r[0] for r in res])
        E = coarse_grid(alpha, lam)
        offs = []
        for i, (t, m) in enumerate(PTS):
            ii = np.where(np.isclose(ob.TH, t))[0]; jj = np.where(np.isclose(ob.MS, m))[0]
            if len(ii) and len(jj) and Ef[i] < Ef.min() + 0.5e-3: offs.append(E[ii[0], jj[0]] - Ef[i])
        off = max(offs)
        ulin, use = U.get(alpha, (np.nan, np.nan))
        print(f'alpha={alpha:5.2f} | U_lin {ulin:.6f} ({use:.1e}) | grid-fine offset on {len(offs)} common points: '
              f'max {1e3*off:+.3f}e-3, min {1e3*min(offs):+.3f}e-3')
        regions = {'R_sem': (lambda t, m: abs(t) <= DEL + 1e-12), 'R_pos': (lambda t, m: abs(t) >= DEL - 1e-12),
                   'R_m': (lambda t, m: abs(m) <= DELM + 1e-12)}
        for name, inR in regions.items():
            idx = [i for i, (t, m) in enumerate(PTS) if inR(t, m)]
            i0 = idx[int(np.argmin(Ef[idx]))]; vf, qf, sef, qe, le = res[i0]
            rest = [E[i, j] for i in range(len(ob.TH)) for j in range(len(ob.MS))
                    if inR(ob.TH[i], ob.MS[j]) and (round(ob.TH[i], 3), round(ob.MS[j], 3)) not in fine_set]
            vr = min(rest) - off; inf_ = min(vf, vr)
            se10 = sef
            if os.environ.get('ROBUST_SE', '1') == '1':
                import cui_se; sef = cui_se.robust_se(13, RS, M[i0], *PTS[i0], alpha, lam)[0]
            se = np.hypot(sef, use) if vf <= vr else np.nan
            print(f'   {name:5s}: fine {vf:.10f} ({sef:.1e}; 10-batch {se10:.1e}) at (th\'={PTS[i0][0]:.2f}, m={PTS[i0][1]:.2f}, Qw={qf:.4f}) | '
                  f'rest {vr:.10f} | inf {inf_:.10f} | margin {1e3*(inf_-ulin):+.3f}e-3 = {(inf_-ulin)/se:+.1f} s.e. | '
                  f"source={'fine' if vf <= vr else 'rest'} | "
                  f'flags Qw {int(qe)} Lam {le}', flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'tab': tabulate(int(sys.argv[2]) if len(sys.argv) > 2 else 100000)
    elif sys.argv[1] == 'eval': evaluate(float(sys.argv[2]), [float(a) for a in sys.argv[3].split(',')], sys.argv[4])
