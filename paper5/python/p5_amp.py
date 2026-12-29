"""Incremental AMP upper bound for the hypercube problem (Paper V notes, sec:amp).

Problem: V/n = min_{sigma in {-1,1}^p} |X sigma| / sqrt(n), X with iid N(0,1/p) entries, n = alpha p.

Algorithm (prop:amp in notes/paper5_notes.tex): soft spins m^k, increments f^k = w(m^k) * Delta^k,
w(m) = (1-m^2)_+^gamma, Var(Delta^k) = tau in state evolution, output sign(m^K).
State evolution reduces to the scalar chain M_1 = sqrt(tau) xi_0, M_{k+1} = M_k + w(M_k) sqrt(tau) xi_k:
    a_0 = tau, a_k = tau E w(M_k)^2, beta_k = E w(M_k), c_k = sqrt(tau/(alpha a_k)),
    E_K = sum_{k=0}^{K-2} (1 - beta_{k+1} c_k)^2 a_k + a_{K-1}     (= lim |X m^K|^2 / n),
    d_K^2 = E (sign M_K - M_K)^2,  bound = sqrt(E_K) + (1 + alpha^{-1/2}) d_K.

Subcommands (run from inside code/):
  grid  ALPHA GAMMA TAU H NG      deterministic quadrature of the chain (interior spacing H, NG geometric
                                  points per side towards +-1); value of the K-step algorithm
  mc    ALPHA GAMMA TAU N SEED    Monte Carlo of the same chain (check)
  pde   ALPHA GAMMA J DT          continuum limit tau -> 0: Fokker-Planck for dm = w(m) dB, absorbed at +-1,
                                  E = int (sqrt(E w^2) - E w / sqrt(alpha))^2 dt
  pdeopt ALPHA J DT               minimise the continuum value over gamma
  sim   ALPHA GAMMA TAU P SEED    empirical coefficients and adaptive stopping on one matrix
  Append a schedule.npz path to grid to save coefficients and to sim to use that fixed schedule.
  uniform ALPHA                   closed form of the continuum value for w = 1{|m|<1} (uniform speed):
                                  1 - 2 alpha^{-1/2} int S^{3/2} + alpha^{-1} int S^2, S = survival of the
                                  exit time of Brownian motion from [-1,1]
Only numpy and scipy are needed.
"""
import sys, time
import numpy as np
from scipy.special import ndtr
import scipy.sparse as sp
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar


def wfun(m, gam):
    return np.clip(1.0 - m * m, 0.0, None) ** gam


def make_grid(h, ng, b=0.05, zmin=1e-12, over=0.3, ho=0.002):
    inner = np.arange(-1 + b, 1 - b + h / 2, h)
    z = np.geomspace(zmin, b, ng, endpoint=False)
    right = 1 - z[::-1]
    ov = np.arange(ho, over, ho)
    return np.unique(np.concatenate([-1 - ov[::-1], [-1.0], -right[::-1], inner, right, [1.0], 1 + ov]))


def grid_value(alpha, gam, tau, h, ng, tol=1e-14, schedule=None):
    x = make_grid(h, ng)
    J = len(x)
    edges = np.concatenate([[-np.inf], (x[:-1] + x[1:]) / 2, [np.inf]])
    w = wfun(x, gam)
    rows, cols, vals = [], [], []
    for j in range(J):
        s = w[j] * np.sqrt(tau)
        if s == 0:
            rows.append(np.array([j])); cols.append(np.array([j])); vals.append(np.array([1.0]))
            continue
        lo = max(0, np.searchsorted(edges, x[j] - 8 * s) - 1)
        hi = min(J, np.searchsorted(edges, x[j] + 8 * s) + 1)
        cdf = ndtr((edges[lo:hi + 1] - x[j]) / s)
        pr = np.diff(cdf); pr[0] += cdf[0]; pr[-1] += 1 - cdf[-1]
        rows.append(np.arange(lo, hi)); cols.append(np.full(hi - lo, j)); vals.append(pr)
    T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(J, J))
    P = np.diff(ndtr(edges / np.sqrt(tau)))          # law of M_1
    a, c, E, k = tau, 1 / np.sqrt(alpha), 0.0, 1
    while True:
        Ew = P @ w; Ew2 = P @ (w * w)
        if tau * Ew2 < tol:
            break  # at M_k the final energy term is still a_{k-1}
        if schedule is not None:
            schedule.append((Ew, 1 / np.sqrt(alpha * Ew2)))
        E += (1 - Ew * c) ** 2 * a
        a = tau * Ew2
        c = np.sqrt(tau / (alpha * a)); P = T @ P; k += 1
    E += a
    d2 = P @ ((np.where(x >= 0, 1.0, -1.0) - x) ** 2)
    return E, d2, k, J


def mc_value(alpha, gam, tau, N, seed):
    rng = np.random.default_rng(seed)
    M = np.sqrt(tau) * rng.standard_normal(N)
    a, c, E, k = tau, 1 / np.sqrt(alpha), 0.0, 1
    while True:
        wk = wfun(M, gam); Ew = wk.mean(); Ew2 = (wk * wk).mean()
        if tau * Ew2 < 1e-14:
            break
        E += (1 - Ew * c) ** 2 * a
        a = tau * Ew2
        c = np.sqrt(tau / (alpha * a)); M = M + wk * np.sqrt(tau) * rng.standard_normal(N); k += 1
    E += a
    return E, np.mean((np.where(M >= 0, 1., -1.) - M) ** 2), k


def pde_value(alpha, gam, J, dt, tmax=60.0, width=0.02):
    x = np.linspace(-1, 1, J + 2)[1:-1]; h = x[1] - x[0]
    rho = np.exp(-x ** 2 / (2 * width ** 2)); rho /= rho.sum()
    D = wfun(x, gam) ** 2; phi = np.sqrt(D)
    main = -D / h ** 2; off = 0.5 * D / h ** 2
    ab = np.zeros((3, J)); ab[0, 1:] = -dt * off[1:]; ab[1, :] = 1 - dt * main; ab[2, :-1] = -dt * off[:-1]
    E, t = 0.0, 0.0
    while t < tmax:
        s2 = np.sum(D * rho)
        if s2 < 1e-10:
            break
        E += (np.sqrt(s2) - np.sum(phi * rho) / np.sqrt(alpha)) ** 2 * dt
        rho = solve_banded((1, 1), ab, rho); t += dt
    return E, rho.sum()


def simulate(alpha, gam, tau, p, seed, kmax=100000, schedule=None):
    rng = np.random.default_rng(seed); n = int(round(alpha * p))
    X = rng.standard_normal((n, p))
    X /= np.sqrt(p)  # Avoid a second 2.3 GB allocation at p=12000.
    f = np.sqrt(tau) * rng.standard_normal(p); a = np.mean(f ** 2); m = f.copy()
    if schedule is not None:
        kmax = len(schedule) + 1
        c = 1 / np.sqrt(alpha)
    else:
        c = np.sqrt(tau / (alpha * a))
    y = X @ f; g = -c * y; S = alpha * c * f
    u = X.T @ g + S; dU = u.copy(); k = 1
    while k < kmax:
        wk = wfun(m, gam); beta = np.mean(wk)
        f = wk * dU; a = np.mean(f ** 2)
        if schedule is None:
            if a < 1e-12:
                break
            c_next = np.sqrt(tau / (alpha * a))
        else:
            beta, c_next = schedule[k-1]
        y = X @ f + beta * c * y          # y^k = X f^k + beta_k c_{k-1} y^{k-1}
        c = c_next
        g = g - c * y
        S += alpha * c * f; un = X.T @ g + S; dU = un - u; u = un; m += f; k += 1
    if not np.isfinite(m).all():
        raise FloatingPointError('Nonfinite AMP iterate')
    s = np.where(m >= 0, 1.0, -1.0)
    return np.linalg.norm(X @ m) / np.sqrt(n), np.linalg.norm(X @ s) / np.sqrt(n), np.mean(m ** 2), k


if __name__ == '__main__':
    cmd = sys.argv[1]; t0 = time.time()
    if cmd == 'grid':
        al, gm, tau, h, ng = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
        schedule = []
        E, d2, K, J = grid_value(al, gm, tau, h, ng, schedule=schedule)
        if len(sys.argv) > 7:
            np.savez(sys.argv[7], params=[al, gm, tau], schedule=np.array(schedule).reshape(-1, 2))
        print('grid alpha=%g gamma=%g tau=%g h=%g ng=%d J=%d K=%d E_K=%.8f x_K=%.6f d_K=%.2e bound=%.6f (%.0fs)'
              % (al, gm, tau, h, ng, J, K, E, np.sqrt(E), np.sqrt(d2), np.sqrt(E) + (1 + al ** -0.5) * np.sqrt(d2), time.time() - t0))
    elif cmd == 'mc':
        al, gm, tau, N, sd = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
        E, d2, K = mc_value(al, gm, tau, N, sd)
        print('mc alpha=%g gamma=%g tau=%g N=%d seed=%d K=%d E_K=%.7f x_K=%.6f d_K=%.2e (%.0fs)'
              % (al, gm, tau, N, sd, K, E, np.sqrt(E), np.sqrt(d2), time.time() - t0))
    elif cmd == 'pde':
        al, gm, J, dt = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
        E, alive = pde_value(al, gm, J, dt)
        print('pde alpha=%g gamma=%g J=%d dt=%g E=%.7f x=%.6f alive=%.1e (%.0fs)' % (al, gm, J, dt, E, np.sqrt(E), alive, time.time() - t0))
    elif cmd == 'pdeopt':
        al, J, dt = float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
        r = minimize_scalar(lambda g: pde_value(al, g, J, dt)[0], bounds=(0.6, 1.0), method='bounded', options={'xatol': 3e-3})
        print('pdeopt alpha=%g J=%d dt=%g gamma*=%.3f E=%.7f x=%.6f (%.0fs)' % (al, J, dt, r.x, r.fun, np.sqrt(r.fun), time.time() - t0))
    elif cmd == 'uniform':
        from scipy.integrate import quad
        al = float(sys.argv[2]); kk = np.arange(0, 80)
        S = lambda t: 1.0 if t < 1e-3 else float(np.sum(4 / np.pi * (-1.0) ** kk / (2 * kk + 1) * np.exp(-(2 * kk + 1) ** 2 * np.pi ** 2 * t / 8)))
        I1 = quad(S, 0, 40, limit=400)[0]; I32 = quad(lambda t: S(t) ** 1.5, 0, 40, limit=400)[0]; I2 = quad(lambda t: S(t) ** 2, 0, 40, limit=400)[0]
        E = 1 - 2 / np.sqrt(al) * I32 + I2 / al
        print('uniform alpha=%g int S=%.8f int S^1.5=%.8f int S^2=%.8f E=%.7f x=%.6f' % (al, I1, I32, I2, E, np.sqrt(E)))
    elif cmd == 'sim':
        al, gm, tau, p, sd = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
        schedule = None
        if len(sys.argv) > 7:
            with np.load(sys.argv[7]) as grid:
                if not np.array_equal(grid['params'], [al, gm, tau]):
                    raise ValueError('Schedule parameters differ from simulation')
                schedule = grid['schedule']
        print('# schedule:', 'adaptive' if schedule is None else 'fixed from grid')
        xm, xs, q, K = simulate(al, gm, tau, p, sd, schedule=schedule)
        print('sim alpha=%g gamma=%g tau=%g p=%d seed=%d K=%d |Xm|/sqrt(n)=%.5f |X sign(m)|/sqrt(n)=%.5f q=%.5f (%.0fs)'
              % (al, gm, tau, p, sd, K, xm, xs, q, time.time() - t0))
