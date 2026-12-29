# Check of hyp:branch (paper4.tex): is the infimum of the Gordon potential e(th', m, Qw) attained on one of the two branches
# th' = 0 (positional) or m = 0 (semantic)?  Tabulates the Moreau envelope M_Lam(th', m, Qw) of cui_gordon.py on a full
# (th', m) grid, minimises e over Qw at every grid point, and compares the best off-branch value with the best on-branch value.
#
# Resumable: results are checkpointed to cui_offbranch_M.npz after every batch of tasks; rerunning the same command continues
# where it stopped (e.g. after a shutdown). Delete the checkpoint to start afresh.
#
# Usage (from code/):
#   python cui_offbranch.py tab  [N]          tabulate M (about 20-50 min on 26 cores at N=4000; resumable)
#   python cui_offbranch.py eval lam alphas   evaluate e on the grid and print the comparison (a few minutes)
#   python cui_offbranch.py test              tiny grid, small N, separate checkpoint: checks that everything runs
# Typical:
#   python cui_offbranch.py tab 4000 && python cui_offbranch.py eval 0.01 0.5,0.75,1,1.25,1.5,1.75,2,2.5,3,4 > ../results/cui_offbranch_lam0.01.log
#
# Same numerical conventions as cui_branches.py / cui_point.py: inner prox uses a grid and local refinement (cui_gordon.prox_min);
# inf over Lam on a log grid plus the exact limit Lam -> infinity, M_inf = E g(w, h*); max over beta on a log grid plus
# golden-section refinement (e is concave in beta). Common random numbers (seed 0) at all grid points, so differences between
# grid points are much more accurate than the absolute Monte Carlo error (about 5e-5 at N=4000 on the positional side).
import sys, os, time, numpy as np
from multiprocessing import Pool
from scipy.interpolate import CubicSpline
import cui_gordon as cg

TEST = len(sys.argv) > 1 and sys.argv[1] == 'test'
if TEST:
    TH = np.array([0.0, 0.5]); MS = np.array([0.0, 0.25]); RS = np.exp(np.linspace(np.log(3e-3), np.log(0.2), 4))
    LAMS = np.exp(np.linspace(np.log(3e-3), np.log(30.0), 6)); CK = 'cui_offbranch_M_test.npz'
else:
    # Coverage: e >= lam/(2 alpha) (th'^2 + m^2 + Qw/sig^2), so any point with e below the branch value e_b (at most 2.6e-3 here)
    # has th'^2 + m^2 <= 2 alpha e_b/lam and Qw <= 2 alpha sig^2 e_b/lam: at alpha = 4, lam = 0.01 a disc of radius about 1.44
    # and Qw <= 0.52. The grids cover this (fine where the branch optima lie, coarse further out); eval reports the bound.
    TH = np.concatenate([np.linspace(0.0, 0.96, 13), [1.12, 1.28, 1.44]])           # semantic overlap th' (optima 0 ... 0.80)
    MS = np.concatenate([np.linspace(0.0, 0.36, 7), [0.48, 0.72, 0.96, 1.2, 1.44]])  # positional overlap m (optima about 0.25)
    RS = np.exp(np.linspace(np.log(2e-3), np.log(0.6), 16))                          # Qw (optima 0.0036 ... 0.055)
    LAMS = np.exp(np.linspace(np.log(3e-3), np.log(30.0), 25))  # optimal Lam on the branches: 0.015 ... 0.08
    CK = 'cui_offbranch_M.npz'
BETA = np.concatenate([[0.0], np.logspace(-6, 1, 1401)])

G = None
def init(N):
    global G; G = cg.Gordon(1.0, 0.0, N=N, seed=0)
def task(ijk):
    i, j, k = ijk
    w = G.fields(TH[i], MS[j], RS[k])
    Ms = np.array([cg.prox_min(w[:, 0], w[:, 1], G.t1, G.t2, l)[0].mean() for l in LAMS])
    Minf = cg.g(w[:, 0], w[:, 1], G.t1, G.t2).mean()
    return ijk, Ms, Minf

def tabulate(N):
    shape = (len(TH), len(MS), len(RS))
    if os.path.exists(CK):
        Z = np.load(CK); M, Minf, done = Z['M'], Z['Minf'], Z['done']
        assert M.shape == shape + (len(LAMS),) and int(Z['N']) == N, 'checkpoint has a different grid or N: delete it'
    else:
        M = np.zeros(shape + (len(LAMS),)); Minf = np.zeros(shape); done = np.zeros(shape, bool)
    jobs = [(i, j, k) for i in range(shape[0]) for j in range(shape[1]) for k in range(shape[2]) if not done[i, j, k]]
    print(f'{done.sum()} of {done.size} grid points already done; {len(jobs)} to go', flush=True)
    t0 = time.time(); n = 0
    save = lambda: np.savez(CK, M=M, Minf=Minf, done=done, N=N, TH=TH, MS=MS, RS=RS, LAMS=LAMS)
    with Pool(2 if TEST else 26, initializer=init, initargs=(N,)) as P:
        for (i, j, k), Ms, mi in P.imap_unordered(task, jobs, chunksize=1):
            M[i, j, k] = Ms; Minf[i, j, k] = mi; done[i, j, k] = True; n += 1
            if n % 50 == 0 or n == len(jobs):
                save(); el = time.time()-t0
                print(f'  {done.sum()}/{done.size} done, {el/60:.1f} min elapsed, about {el/n*(len(jobs)-n)/60:.1f} min left', flush=True)
    save(); print('tabulation complete', flush=True)

def e_point(Ms, Minf, r, alpha, lam, x2):
    """e at one (th', m, Qw) from M on the Lam grid; x2 = th'^2 + m^2."""
    FL = np.linspace(np.log(LAMS[0]), np.log(LAMS[-1]), 481); FLAM = np.exp(FL)
    Mf = CubicSpline(np.log(LAMS), Ms)(FL)
    Gf = lambda b: min((cg.L*b*b/(4*FLAM) + Mf).min(), Minf)
    F = lambda b: -b*np.sqrt(cg.L*r/alpha) + Gf(b)
    Fs = np.array([F(b) for b in BETA]); ib = int(Fs.argmax())
    a, b = BETA[max(ib-1, 0)], BETA[min(ib+1, len(BETA)-1)]; gr = (np.sqrt(5)-1)/2
    for _ in range(50):
        c, d = b-gr*(b-a), a+gr*(b-a)
        if F(c) >= F(d): b = d
        else: a = c
    v = max(F(0.5*(a+b)), Fs[ib])
    V = cg.L*(0.5*(a+b))**2/(4*FLAM) + Mf; jl = int(V.argmin())
    edge = Minf >= V[jl] and jl in (0, len(FL)-1)
    return v + lam/(2*alpha)*(x2 + r/cg.sig**2), edge

def evaluate(lam, alphas):
    Z = np.load(CK); assert Z['done'].all(), 'tabulation not complete: run the tab step first'
    M, Minf = Z['M'], Z['Minf']; lr = np.log(RS)
    print(f'# cui_offbranch.py lam={lam} N={int(Z["N"])} seed=0 sig={cg.sig} om={cg.om}: Gordon potential e minimised over Qw on a')
    print(f'# {len(TH)}x{len(MS)} grid th\' in [{TH[0]}, {TH[-1]}], m in [{MS[0]}, {MS[-1]}]; Qw in [{RS[0]:.3g}, {RS[-1]:.3g}] ({len(RS)} log points,')
    print('# cubic in log Qw, then bounded 1-d minimisation). "on" = best on the branches (th\'=0 row or m=0 column), "off" = best with')
    print('# th\' > 0 and m > 0. hyp:branch is contradicted if off < on beyond the grid/interpolation error (see the full grid below).')
    from scipy.optimize import minimize_scalar
    for alpha in alphas:
        E = np.zeros((len(TH), len(MS))); flags = []
        for i in range(len(TH)):
            for j in range(len(MS)):
                x2 = TH[i]**2 + MS[j]**2
                vals = np.array([e_point(M[i, j, k], Minf[i, j, k], RS[k], alpha, lam, x2)[0] for k in range(len(RS))])
                f = CubicSpline(lr, vals); k0 = int(vals.argmin())
                if k0 in (0, len(RS)-1): flags.append((i, j)); E[i, j] = vals[k0]; continue
                r = minimize_scalar(f, bounds=(lr[k0-1], lr[k0+1]), method='bounded'); E[i, j] = min(r.fun, vals[k0])
        on = min(E[0, :].min(), E[:, 0].min()); off = E[1:, 1:].min()
        io, jo = np.unravel_index(E.argmin(), E.shape); i2, j2 = np.unravel_index(E[1:, 1:].argmin(), E[1:, 1:].shape)
        verdict = 'branch' if off >= on else 'OFF-BRANCH LOWER'
        rad = np.sqrt(2*alpha*on/lam); qmax = 2*alpha*cg.sig**2*on/lam
        cover = 'covered' if (rad <= min(TH[-1], MS[-1]) and qmax <= RS[-1]) else 'NOT COVERED'
        # region minima for the margin-based statements: inf e over |th'| >= delta and over |th'| <= delta (all m, Qw on the grid)
        reg = '  '.join(f'd={dl:.2f}: inf(|th|>=d) {E[TH >= dl - 1e-12].min():.5f}, inf(|th|<=d) {E[TH <= dl + 1e-12].min():.5f}'
                        for dl in (0.08, 0.16, 0.24))
        print(f'# alpha={alpha:.2f} ridge bound: minimisers have th^2+m^2 <= {rad**2:.3f} (radius {rad:.2f}) and Qw <= {qmax:.3f}: {cover}')
        print('# region minima: ' + reg)
        print(f'alpha={alpha:5.2f} | on {on:.5f} | off {off:.5f} at (th\'={TH[i2+1]:.2f}, m={MS[j2+1]:.2f}) | off-on {off-on:+.5f} | '
              f'grid min at (th\'={TH[io]:.2f}, m={MS[jo]:.2f}) | {verdict} | Qw-edge points {len(flags)}', flush=True)
        print('#   e x 1e3, rows th\' = ' + ' '.join(f'{t:.2f}' for t in TH) + '; columns m = ' + ' '.join(f'{m:.2f}' for m in MS))
        for i in range(len(TH)): print('#   ' + ' '.join(f'{1e3*E[i, j]:.3f}' for j in range(len(MS))))

if __name__ == '__main__':
    if TEST:
        tabulate(400); evaluate(0.01, [1.0, 2.0])
    elif sys.argv[1] == 'tab':
        tabulate(int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
    elif sys.argv[1] == 'eval':
        evaluate(float(sys.argv[2]), [float(a) for a in sys.argv[3].split(',')])
    else:
        print(__doc__ if __doc__ else 'usage: see the header of this file')
