# Robust Monte Carlo standard errors for the fine point sets of cui_regions.py (seed 13) and cui_localise.py (seed 14).
# Those scripts estimate the s.e. of e at a point from 10 sub-batches of their one N = 1e5 sample. The loss g has heavy tails
# (kurtosis about 15 at the positional optimum), and with only 10 sub-batches the estimate is itself noisy: for seed 13 it is
# 2.3 times too small at (th', m) = (0, 0.24) (per-sample s.d. 5.9e-3 against 2.5e-3 implied by the 10 sub-batches; seeds 14
# and 100 give 6.8e-3 and 4.0e-3 from 10 sub-batches and 5.8e-3 from 1000). This module regenerates the same sample at a given
# point and Qw (bit-identical to the tabulation), stores 100 sub-batch means for every Lam slot, and returns the s.e. of e from
# the 100 sub-batches (beta fixed at its full-sample optimum, as in cui_regions.point_min). Results are cached in cui_se_cache.npz.
import os, numpy as np
import cui_gordon as cg
import cui_regions as R

NBR = 100; CACHE = 'cui_se_cache.npz'; N = 100000
_G = {}

def _task(args):
    seed, t, m, q, l = args
    if seed not in _G: _G.clear(); _G[seed] = cg.Gordon(1.0, 0.0, N=N, seed=seed)
    G = _G[seed]; w = G.fields(t, m, q)
    v = cg.prox_min(w[:, 0], w[:, 1], G.t1, G.t2, R.LAMS[l])[0] if l < len(R.LAMS) else cg.g(w[:, 0], w[:, 1], G.t1, G.t2)
    return l, v.mean(), v.reshape(NBR, -1).mean(1)

def _key(seed, t, m, q): return f'{seed}|{t:.4f}|{m:.4f}|{q:.8f}'

def _load():
    if not os.path.exists(CACHE): return {}
    Z = np.load(CACHE); return {k: Z[k] for k in Z.files}

def subbatches(seed, t, m, q, workers=7):
    """(M_full[14], MB[14, NBR]) at one point and Qw, from the cache or computed."""
    C = _load(); k = _key(seed, t, m, q)
    if k not in C:
        Mf = np.zeros(len(R.LAMS)+1); MB = np.zeros((len(R.LAMS)+1, NBR))
        workers = min(workers, int(os.environ.get('CUI_WORKERS', workers)))
        jobs = [(seed, t, m, q, l) for l in range(len(R.LAMS)+1)]
        for l, v, vb in R.mapped_tasks(_task, jobs, workers):
            Mf[l] = v; MB[l] = vb
        C = _load(); C[k] = np.vstack([Mf[None, :], MB.T]); np.savez(CACHE, **C)
    A = C[k]; return A[0], A[1:].T

def robust_se(seed, rs, M_i, t, m, alpha, lam):
    """s.e. of e at fine point (t, m) of a set with Qw grid rs and full-sample table M_i[k, l] (Lam slots + inf), from 100 sub-batches
    at the minimising Qw grid point; also returns the full-sample value recomputed from the regenerated sample (a consistency check)."""
    x2 = t*t + m*m
    vals = [R.e_val(M_i[k, :-1], M_i[k, -1], rs[k], alpha, lam, x2) for k in range(len(rs))]
    k0 = int(np.argmin([v[0] for v in vals])); bs = vals[k0][1]
    Mf, MB = subbatches(seed, t, m, rs[k0])
    chk = R.e_val(Mf[:-1], Mf[-1], rs[k0], alpha, lam, x2, beta=bs)[0] - vals[k0][0]
    eb = np.array([R.e_val(MB[:-1, j], MB[-1, j], rs[k0], alpha, lam, x2, beta=bs)[0] for j in range(NBR)])
    return eb.std(ddof=1)/np.sqrt(NBR), chk
