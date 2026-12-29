# Localisation of the overlaps of every near-minimiser (paper4.tex, cor:localise), without hyp:branch: restricted infima of the
# Gordon potential e over the complement of a box around the branch optimum, compared with the upper bound Ubar = min(U_lin, U_amp).
# By cor:uncond, a region C with inf_C e > Ubar contains no near-minimiser.
#
# Fine point sets (N = 1e5 each, common random numbers within a set):
#   - the set of cui_regions.py (seed 13; th' <= 0.16 x m <= 0.30, and th' in [0.20, 0.48] x m in {0, 0.06}), checkpoint cui_regions_M.npz;
#   - a new set around the semantic optima (seed 14): th' in [0.40, 0.96] with step 0.02 at m = 0, 0.04 at m = 0.06, 0.08 at m = 0.12; Qw on a 10-point log grid [0.002, 0.15]
#     (the semantic optimum has Qw = 0.0036 at alpha = 4), checkpoint cui_localise_M.npz.
# The rest of each region is covered by the N = 4000 full grid of cui_offbranch.py, shifted down by the largest offset (grid - fine)
# observed on common points of either set (as in cui_regions.py).
# Regions, with (th*, m*) the branch optimum of cui_point_lam0.01_digits.log:
#   semantic alpha: {|th'| <= th* - d}, {|th'| >= th* + d}, {|m| >= 0.06};  positional alpha: {|m| <= m* - d}, {|m| >= m* + d}, {|th'| >= 0.16}.
# The s.e. of each fine-grid minimum comes from 100 sub-batches (cui_se.py); ROBUST_SE=0 restores the 10-batch s.e. of cui_regions.py.
# Usage (from code/): python cui_localise.py tab [N]     (resumable)
#                     python cui_localise.py eval lam   > ../results/cui_localise_lam0.01.log
import sys, os, re, numpy as np
import cui_regions as R
import cui_offbranch as ob

LOC_PTS = ([(t, 0.0) for t in np.round(np.arange(0.40, 0.961, 0.02), 2)] + [(t, 0.06) for t in np.round(np.arange(0.40, 0.961, 0.04), 2)]
           + [(t, 0.12) for t in np.round(np.arange(0.40, 0.961, 0.08), 2)])
LOC_RS = np.exp(np.linspace(np.log(0.002), np.log(0.15), 10))
LOC_CK = 'cui_localise_M.npz'
REG = dict(PTS=R.PTS, RS=R.RS, CK=R.CK)

def use(which):
    """switch the module-level point set of cui_regions (the Pool workers fork after this)."""
    if which == 'loc': R.PTS, R.RS, R.CK = LOC_PTS, LOC_RS, LOC_CK
    else: R.PTS, R.RS, R.CK = REG['PTS'], REG['RS'], REG['CK']

def init14(N):
    # Pool workers are started by forkserver (Python 3.14 default) and re-import cui_regions, so the point set must be
    # switched here, in each worker, and not only in the parent (the first tabulation, cui_localise_M_bad.npz, missed this
    # and computed the cui_regions points under the labels of this set).
    import cui_gordon as cg
    use('loc'); R.G = cg.Gordon(1.0, 0.0, N=N, seed=14)

def fine_values(which, alpha, lam):
    use(which); Z = np.load(R.CK); assert Z['done'].all(); M, MB = Z['M'], Z['MB']
    out = [(R.PTS[i], R.point_min(M, MB, i, alpha, lam) + ((13 if which == 'reg' else 14), R.RS, M[i])) for i in range(len(R.PTS))]
    use('reg'); return out

def ubar(alpha):
    U = []
    for line in open('../results/cui_linub_lam0.01.log'):
        mm = re.match(r'alpha=\s*([\d.]+) \| U_lin ([\d.]+) \(([\d.e+-]+)\)', line)
        if mm and np.isclose(float(mm.group(1)), alpha): U.append((float(mm.group(2)), float(mm.group(3))))
    for f in ('../results/cui_ampub_lam0.01.log', '../results/cui_ampub_lam0.01_a1.25.log', '../results/cui_ampub_lam0.01_extra.log'):
        try:
            for line in open(f):
                mm = re.match(r'alpha=\s*([\d.]+) (\w+) \| U_amp ([\d.]+) \(([\d.e+-]+)\)', line)
                if mm and np.isclose(float(mm.group(1)), alpha): U.append((float(mm.group(3)), float(mm.group(4))))
        except FileNotFoundError: pass
    return min(U) if U else (np.nan, np.nan)

def branch_opt():
    out = {}
    for line in open('../results/cui_point_lam0.01_digits.log'):
        mm = re.match(r"\s*([\d.]+) \| pos ([\d.]+) \(([\d.]+)\) \(m=([\d.]+),.*\| sem ([\d.]+) \(([\d.]+)\) \(th=([\d.]+),", line)
        if mm:
            a = float(mm.group(1)); pos, sem = float(mm.group(2)), float(mm.group(5))
            out[a] = ('pos', float(mm.group(4))) if pos < sem else ('sem', float(mm.group(7)))
    return out

def evaluate(lam):
    E_cache = {}
    print(f'# cui_localise.py lam={lam}: restricted infima of e over the complement of a box around the branch optimum (fine sets: '
          f"{REG['CK']} seed 13, cui_localise_M.npz seed 14, N=1e5 each; rest: N=4000 grid of cui_offbranch.py shifted down by the "
          f'largest grid-fine offset); Ubar = min(U_lin, U_amp) from the logs; margin in units of sqrt(se_region^2 + se_Ubar^2).')
    print('# a region is excluded (no near-minimiser) if its margin is >= 3 s.e.; d* = smallest tried d for which both overlap regions are excluded.')
    for alpha, (kind, x) in sorted(branch_opt().items()):
        U, use_ = ubar(alpha)
        fine = fine_values('reg', alpha, lam) + fine_values('loc', alpha, lam)
        E = R.coarse_grid(alpha, lam)
        best_f = min(f[1][0] for f in fine)
        offs = []
        for (t, m), r in fine:
            ii = np.where(np.isclose(ob.TH, t))[0]; jj = np.where(np.isclose(ob.MS, m))[0]
            if len(ii) and len(jj) and r[0] < best_f + 0.5e-3: offs.append(E[ii[0], jj[0]] - r[0])
        off = max(offs)
        fset = set((round(t, 3), round(m, 3)) for (t, m), _ in fine)
        def region_inf(inR):
            fv = [(r[0], r[2], t, m, r[5], r[6], r[7]) for (t, m), r in fine if inR(t, m)]
            vf, sef, tf, mf, sd, rs, Mi = min(fv, key=lambda x: x[0]) if fv else (np.inf, 0, np.nan, np.nan, None, None, None)
            if fv and os.environ.get('ROBUST_SE', '1') == '1':
                import cui_se; sef = cui_se.robust_se(sd, rs, Mi, tf, mf, alpha, lam)[0]
            rest = [E[i, j] for i in range(len(ob.TH)) for j in range(len(ob.MS)) if inR(ob.TH[i], ob.MS[j])
                    and (round(ob.TH[i], 3), round(ob.MS[j], 3)) not in fset]
            vr = min(rest) - off if rest else np.inf
            return (vf, sef, tf, mf) if vf <= vr else (vr, np.nan, np.nan, np.nan)
        print(f'alpha={alpha:4.2f} {kind} optimum {"th" if kind == "sem" else "m"}*={x:.3f} | Ubar {U*1e3:.5f}e-3 ({use_*1e3:.5f}) | offset {off*1e3:+.3f}e-3 on {len(offs)} points', flush=True)
        if kind == 'sem':
            regs = {'|m|>=0.06': (None, lambda t, m: abs(m) >= 0.06 - 1e-9)}
            for d in (0.03, 0.06, 0.09, 0.12, 0.15):
                regs[f'|th\'|<=th*-{d:.2f}'] = (d, (lambda d: lambda t, m: abs(t) <= x - d + 1e-9)(d))
                regs[f'|th\'|>=th*+{d:.2f}'] = (d, (lambda d: lambda t, m: abs(t) >= x + d - 1e-9)(d))
        else:
            regs = {'|th\'|>=0.16': (None, lambda t, m: abs(t) >= 0.16 - 1e-9)}
            for d in (0.03, 0.06, 0.09, 0.12):
                regs[f'|m|<=m*-{d:.2f}'] = (d, (lambda d: lambda t, m: abs(m) <= x - d + 1e-9)(d))
                regs[f'|m|>=m*+{d:.2f}'] = (d, (lambda d: lambda t, m: abs(m) >= x + d - 1e-9)(d))
        ok = {}; cross_ok = False
        for name, (d, inR) in regs.items():
            v, se, t, m = region_inf(inR); z = (v - U)/np.hypot(se, use_)
            print(f'   {name:16s}: inf {v*1e3:.5f}e-3 at (th\'={t:.2f}, m={m:.2f}) | margin {(v-U)*1e3:+.4f}e-3 = {z:+.1f} s.e.', flush=True)
            if d is None: cross_ok = z >= 3
            else: ok.setdefault(d, []).append(z >= 3)
        ds = [d for d in sorted(ok) if cross_ok and all(ok[d])]
        print(f'   => d* = {ds[0] if ds else "none"}', flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'tab':
        use('loc'); R.init = init14; R.tabulate(int(sys.argv[2]) if len(sys.argv) > 2 else 100000)
    elif sys.argv[1] == 'eval': evaluate(float(sys.argv[2]))
