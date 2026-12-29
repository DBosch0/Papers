# High-precision restricted infimum of the Gordon potential e near the positional branch optimum (paper4.tex, cor:uncond (a) at
# alpha = 1.25): e at th' = 0 and m on a 0.01 grid, with M_Lam from 10 independent batches of 1e5 samples (seeds 100..109,
# independent of every other run), Qw on a log grid around the optimum, and the Lam grid of cui_regions.py (plus Lam = infinity).
# Conventions of cui_regions.py: inf over Lam by cubic spline in log Lam, max over beta with golden-section refinement, min over Qw
# by cubic spline in log Qw. The s.e. comes from the 10 batches (each batch gives its own e, optimised in the same way).
# Points with th' > 0 are higher (cui_regions_lam0.01.log, common random numbers), so the infimum over |th'| <= 0.16 is attained at th' = 0
# up to the coarse-grid check done there.
# Usage (from code/): python cui_refine.py lam alpha > ../results/cui_refine_lam0.01_a1.25.log   (resumable: cui_refine_M.npz)
# Options (environment): REFINE_BRANCH=sem refines e(th', 0) on the semantic side instead (the infimum over |th'| >= 0.16, attained at
# m = 0 up to the coarse-grid check of cui_regions_lam0.01_extra.log); REFINE_PTS = comma list of the m (or th') values;
# REFINE_RS = "lo,hi" for the Qw log grid; REFINE_CK = checkpoint file. Defaults reproduce the alpha = 1.25 run.
import sys, os, time, numpy as np
from multiprocessing import Pool
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
import cui_gordon as cg
import cui_regions as R

BR = os.environ.get("REFINE_BRANCH", "pos")
MS = np.array([float(v) for v in os.environ.get("REFINE_PTS", "0.23,0.24,0.25,0.26,0.27").split(",")])
_lo, _hi = (float(v) for v in os.environ.get("REFINE_RS", "0.022,0.048").split(","))
RS = np.exp(np.linspace(np.log(_lo), np.log(_hi), 7))
def pt(x): return (0.0, x) if BR == "pos" else (x, 0.0)
NB = 10; NPER = int(os.environ.get("REFINE_N", 100000)); CK = os.environ.get("REFINE_CK", "cui_refine_M.npz")
G = {}
def task(ijkb):
    i, k, l, b = ijkb
    if b not in G: G.clear(); G[b] = cg.Gordon(1.0, 0.0, N=NPER, seed=100+b)
    g = G[b]; w = g.fields(*pt(MS[i]), RS[k])
    if l < len(R.LAMS): v = cg.prox_min(w[:, 0], w[:, 1], g.t1, g.t2, R.LAMS[l])[0]
    else: v = cg.g(w[:, 0], w[:, 1], g.t1, g.t2)
    return ijkb, v.mean()

def tabulate():
    shape = (len(MS), len(RS), len(R.LAMS)+1, NB)
    if os.path.exists(CK): Z = np.load(CK); MB, done = Z['MB'], Z['done']
    else: MB = np.zeros(shape); done = np.zeros(shape, bool)
    jobs = sorted([ijkb for ijkb in np.ndindex(*shape) if not done[ijkb]], key=lambda x: (x[3], x[0], x[1], x[2]))
    print(f'# {done.sum()} of {done.size} done; {len(jobs)} to go', file=sys.stderr, flush=True)
    t0 = time.time(); n = 0
    with Pool(26) as P:
        for ijkb, v in P.imap_unordered(task, jobs, chunksize=2):
            MB[ijkb] = v; done[ijkb] = True; n += 1
            if n % 100 == 0 or n == len(jobs):
                np.savez(CK, MB=MB, done=done); el = time.time()-t0
                print(f'#  {done.sum()}/{done.size}, {el/60:.1f} min, about {el/n*(len(jobs)-n)/60:.1f} min left', file=sys.stderr, flush=True)
    return MB

def e_min(Mb, alpha, lam, m):
    """min over Qw of e at (0, m) (or (m, 0) on the semantic side) from M[k, l] (Lam grid + inf)."""
    vals = np.array([R.e_val(Mb[k, :-1], Mb[k, -1], RS[k], alpha, lam, m*m)[0] for k in range(len(RS))])
    k0 = int(vals.argmin()); lr = np.log(RS)
    if k0 in (0, len(RS)-1): return vals[k0], RS[k0], True
    r = minimize_scalar(CubicSpline(lr, vals), bounds=(lr[k0-1], lr[k0+1]), method='bounded')
    return (min(r.fun, vals[k0]), np.exp(r.x), False)

if __name__ == '__main__':
    lam = float(sys.argv[1]); alpha = float(sys.argv[2])
    MB = tabulate(); M = MB.mean(-1)
    print(f'# cui_refine.py lam={lam} alpha={alpha}: e{"(0, m)" if BR == "pos" else "(th, 0)"} with N = {NB} x {NPER} (seeds 100..{99+NB}); Qw grid {np.round(RS, 4).tolist()}; '
          'Lam grid of cui_regions.py + inf; s.e. over batches')
    best = []
    for i, m in enumerate(MS):
        v, q, edge = e_min(M[i], alpha, lam, m)
        vb = np.array([e_min(MB[i, :, :, b], alpha, lam, m)[0] for b in range(NB)])
        best.append((v, vb))
        print(f'{"m" if BR == "pos" else "th"}={m:.2f} | e {v*1e3:.5f}e-3 (s.e. {vb.std(ddof=1)/np.sqrt(NB)*1e3:.5f}e-3) | Qw*={q:.4f}{" (Qw edge)" if edge else ""}', flush=True)
    vals = np.array([b[0] for b in best]); i0 = int(vals.argmin())
    # quadratic refinement in m through the three points around the grid minimum (per batch for the s.e.)
    def qmin(y):
        j = min(max(i0, 1), len(MS)-2); x = MS[j-1:j+2]; c = np.polyfit(x, y[j-1:j+2], 2)
        xm = -c[1]/(2*c[0]) if c[0] > 0 else x[1]
        xm = min(max(xm, x[0]), x[2]); return min(np.polyval(c, xm), y.min()), xm
    vq, xq = qmin(vals)
    vqb = np.array([qmin(np.array([b[1][j] for b in best]))[0] for j in range(NB)])
    print(f'grid min {vals[i0]*1e3:.5f}e-3 at m={MS[i0]:.2f} (s.e. {best[i0][1].std(ddof=1)/np.sqrt(NB)*1e3:.5f}e-3) | '
          f'quadratic refinement {vq*1e3:.5f}e-3 at m={xq:.4f} (s.e. {vqb.std(ddof=1)/np.sqrt(NB)*1e3:.5f}e-3)')
