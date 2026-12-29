# Jumps of the hard proximal map and the two-time state evolution (paper4.tex, rem:jumps, hyp:conv).
#
# The hard prox  h_hat(w) = argmin_h [ g(h, h*) + |h - w|^2 / (2 tau) ]  is discontinuous across curves in w where two minimisers tie.
# At the fixed point (Qw, tau) of the unsmoothed GAMP state evolution (results/cui_ampub_hardprox_*_a*.log) the stationary
# two-time map of the recursion of prop:ampub / prop:amp, in terms of the per-coordinate distance D = E(P_l - P'_l)^2 of two
# successive iterates, is
#     F(D) = alpha * E sum_l ( [h_hat(w') - h_hat(w)]_l - [P' - P]_l )^2,      w = b(z) + P,  w' = b(z) + P',
# with (P, P') centred Gaussian, per-coordinate variance Qw and E(P_l - P'_l)^2 = D. Two-time convergence (hyp:conv) needs the
# iteration D -> F(D) to reach 0. A jump of size J across a curve carrying Gaussian surface weight A contributes about
# alpha * J^2 * A * sqrt(2D/pi), which beats D for small D: the iteration then stops at D* > 0.
#
# Modes (run from code/):
#   python cui_jumpset.py weight  > ../results/cui_jumpset_weight_lam0.01.log
#       for each branch fixed point: Gaussian surface weight A(h*) of the jump set of h_hat(. ; h*) (jumps > 0.2 between neighbouring
#       points of a 281 x 281 grid on [-3.5, 3.5]^2, density of w given h*), over NH draws of h*; A is a crossed-edge count, so it is
#       an estimate up to a factor in [1, sqrt 2].
#   python cui_jumpset.py twotime > ../results/cui_jumpset_twotime_lam0.01.log
#       F(D) on a grid of D with fresh samples (N per D), its jump part (pairs with |h_hat(w') - h_hat(w)| > 0.2) and smooth part,
#       and the fixed point D* of D -> F(D) (log-log interpolation), with the implied corr(P, P') = 1 - D*/(2 Qw).
import sys, numpy as np
from multiprocessing import Pool
import cui_gordon as cg
sig = cg.sig; PI = cg.PI
# (label, alpha, th', m, Qw, tau) at the end of the unsmoothed GAMP state evolution, T = 25 (results/cui_ampub_hardprox_*_a*.log)
CASES = [('pos', 0.5, 0.0, 0.220, 0.0189, 20.6667), ('pos', 0.75, 0.0, 0.239, 0.0244, 18.3890), ('pos', 1.25, 0.0, 0.250, 0.0324, 15.1015),
         ('sem', 1.25, 0.485, 0.0, 0.0247, 18.1181), ('sem', 1.5, 0.554, 0.0, 0.0200, 15.8129), ('sem', 2.0, 0.647, 0.0, 0.0135, 12.4890),
         ('sem', 3.0, 0.747, 0.0, 0.0066, 8.4720), ('sem', 4.0, 0.797, 0.0, 0.0036, 6.2333)]
JUMP = 0.2

def prox(w1, w2, t1, t2, Lam):
    return cg.prox_min(w1, w2, t1, t2, Lam, ng=81, nref=150)[1:]

def weight_task(args):
    case, k, seed = args; br, alpha, thp, m, Qw, tau = case
    r = np.random.default_rng(seed); z1 = r.standard_normal(2); z2 = r.standard_normal(2)
    t1, t2 = cg.targets(np.array([sig*z1[0]]), np.array([sig*z1[1]]))
    # w = b(z) + P, b = sig(th' z1 + m z2) + pi m; given h* = sig z1, w is Gaussian with mean sig th' z1 + pi m, sd sqrt(sig^2 m^2 + Qw)
    mean = sig*thp*z1 + PI*m; sd = np.sqrt(sig**2*m**2 + Qw)
    u = np.linspace(-3.5, 3.5, 281); h = u[1]-u[0]; W1, W2 = np.meshgrid(u, u, indexing='ij')
    b1, b2 = prox(W1.ravel(), W2.ravel(), np.full(W1.size, t1[0]), np.full(W1.size, t2[0]), 1/(2*tau))
    B1 = b1.reshape(W1.shape); B2 = b2.reshape(W1.shape)
    jx = np.hypot(np.diff(B1, axis=0), np.diff(B2, axis=0)); jy = np.hypot(np.diff(B1, axis=1), np.diff(B2, axis=1))
    Jx = jx > JUMP; Jy = jy > JUMP
    dens = lambda a, b: np.exp(-((a-mean[0])**2 + (b-mean[1])**2)/(2*sd**2))/(2*np.pi*sd**2)
    mx = (0.5*(W1[1:]+W1[:-1]), W2[1:]); my = (W1[:, 1:], 0.5*(W2[:, 1:]+W2[:, :-1]))
    dx = dens(*mx)[Jx]; dy = dens(*my)[Jy]
    A = (dx.sum() + dy.sum())*h/np.sqrt(2)
    J2 = ((dx*jx[Jx]**2).sum() + (dy*jy[Jy]**2).sum())/max(dx.sum() + dy.sum(), 1e-320)   # density-weighted mean squared jump
    dist = np.concatenate([np.hypot(mx[0]-mean[0], mx[1]-mean[1])[Jx], np.hypot(my[0]-mean[0], my[1]-mean[1])[Jy]])
    return case, k, A, J2, (dist.min()/sd if dist.size else np.inf)

def twotime_task(args):
    case, D, N, seed = args; br, alpha, thp, m, Qw, tau = case
    r = np.random.default_rng(seed)
    z1 = r.standard_normal((N, 2)); z2 = r.standard_normal((N, 2))
    t1, t2 = cg.targets(sig*z1[:, 0], sig*z1[:, 1]); b = sig*(thp*z1 + m*z2) + PI[None]*m
    c = 1 - D/(2*Qw); P = np.sqrt(Qw)*r.standard_normal((N, 2)); Pp = c*P + np.sqrt(Qw*(1-c**2))*r.standard_normal((N, 2))
    w = b + P; wp = b + Pp
    a1, a2 = prox(w[:, 0], w[:, 1], t1, t2, 1/(2*tau)); c1, c2 = prox(wp[:, 0], wp[:, 1], t1, t2, 1/(2*tau))
    dh = np.stack([c1-a1, c2-a2], 1); jump = np.linalg.norm(dh, axis=1) > JUMP
    terms = alpha*((dh - (Pp - P))**2).sum(1)
    return case, D, N, terms.sum(), (terms**2).sum(), terms[jump].sum(), int(jump.sum())

def init():
    np.seterr(all='ignore')

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'weight':
        NH = 48
        print(f'# cui_jumpset.py weight: lam=0.01 sig={sig} om={cg.om}; hard prox at the unsmoothed-SE fixed point (Qw, tau) of each branch '
              f'(results/cui_ampub_hardprox_*_a*.log); NH={NH} draws of h* (seed 100+k); jump = |h_hat difference| > {JUMP} between '
              f'neighbours of a 281x281 grid on [-3.5,3.5]^2; A = Gaussian surface weight of the jump set (crossed-edge estimate, '
              f'within a factor sqrt 2); J2 = weighted mean squared jump; dist = nearest jump from the mean of w|h*, in sd units', flush=True)
        jobs = [(case, k, 100+k) for case in CASES for k in range(NH)]
        res = {}
        with Pool(26, initializer=init) as Pl:
            for case, k, A, J2, dist in Pl.imap_unordered(weight_task, jobs):
                res.setdefault(case, []).append((k, A, J2, dist))
        for case in CASES:
            rr = sorted(res[case]); A = np.array([x[1] for x in rr]); J2 = np.array([x[2] for x in rr]); dist = np.array([x[3] for x in rr])
            Am = A.mean(); Jm = (A*J2).sum()/max(A.sum(), 1e-320)
            print(f'{case[0]} alpha={case[1]:4.2f} (th\'={case[2]}, m={case[3]}, Qw={case[4]}, tau={case[5]}) | A mean {Am:.2e} '
                  f'(s.e. {A.std(ddof=1)/np.sqrt(len(A)):.1e}) | draws with A>1e-6: {(A > 1e-6).sum()}/{len(A)} | '
                  f'weighted J^2 {Jm:.2f} | nearest jump (sd): min {dist.min():.1f}, median {np.median(dist):.1f} | '
                  f'predicted D* ~ (alpha J^2 A)^2 (2/pi) = {(case[1]*Jm*Am)**2*2/np.pi:.1e}', flush=True)
    elif mode == 'twotime':
        Ds = [1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2]; NCH = 100000
        NS = {'pos': 4, 'sem': 4}     # chunks of 1e5 fresh samples per D
        print(f'# cui_jumpset.py twotime: lam=0.01 sig={sig} om={cg.om}; stationary two-time map F(D) of the unsmoothed SE at its fixed '
              f'point (Qw, tau) (results/cui_ampub_hardprox_*_a*.log); fresh samples, {NS["pos"]}e5 (pos) / {NS["sem"]}e5 (sem) per D; '
              f'jump part = pairs with |h_hat(w\')-h_hat(w)| > {JUMP}; D* = fixed point of D -> F(D) by log-log interpolation', flush=True)
        jobs = [(case, D, NCH, 1000*i + j) for case in CASES for i, D in enumerate(Ds) for j in range(NS[case[0]])]
        acc = {}
        with Pool(26, initializer=init) as Pl:
            for case, D, N, s, s2, sj, nj in Pl.imap_unordered(twotime_task, jobs):
                a = acc.setdefault((case, D), [0, 0.0, 0.0, 0.0, 0]); a[0] += N; a[1] += s; a[2] += s2; a[3] += sj; a[4] += nj
        for case in CASES:
            print(f'{case[0]} alpha={case[1]:4.2f} (th\'={case[2]}, m={case[3]}, Qw={case[4]}, tau={case[5]}) | SE log corr: see '
                  f'cui_ampub_hardprox_{case[0]}_a{case[1]}.log', flush=True)
            F = []
            for D in Ds:
                N, s, s2, sj, nj = acc[(case, D)]; Fm = s/N; se = np.sqrt(max(s2/N - Fm**2, 0)/N)
                F.append(Fm)
                print(f'   D={D:.0e} | F(D)={Fm:.3e} ({se:.1e}) | F/D={Fm/D:8.3f} | jump part {sj/N:.3e} ({nj} pairs) | '
                      f'smooth part / D = {(s-sj)/N/D:.3f}', flush=True)
            F = np.array(F); r = F/np.array(Ds)
            if r[0] < 1:
                print('   => F(D) < D down to the smallest D: no fixed point D* >= 1e-6 detected', flush=True)
            else:
                i = int(np.argmax(r < 1)) if (r < 1).any() else None
                if i is None:
                    print(f'   => F(D) > D on the whole grid: D* > {Ds[-1]:.0e}', flush=True)
                else:
                    l0, l1 = np.log(Ds[i-1]), np.log(Ds[i]); f0, f1 = np.log(r[i-1]), np.log(r[i])
                    Ds_ = np.exp(l0 + (l1-l0)*f0/(f0-f1))
                    print(f'   => fixed point D* ~ {Ds_:.2e}, implied corr(P^t, P^(t-1)) ~ {1 - Ds_/(2*case[4]):.4f}', flush=True)
