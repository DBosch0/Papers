"""Stationary points of the Gordon auxiliary near the frozen BEN saddle.

Run from code/ with e.g. python match.py 20,40,80 12.
Only the original smooth, full-rank problem contributes to the summaries.
"""
import sys
import numpy as np
import jax
import jax.numpy as jnp
from bencore import lstar, lstar1
from ben_frozen import K, k, P, wq, HpR, alpha, const, run

jax.config.update("jax_enable_x64", True)
TOL = 1e-8
RADII = (.1, .03, .01, .003, .001, .0001, .00001)


def split(y, n):
    return y[:n*k].reshape(n, k), y[n*k:].reshape(-1, k)


def root(X, radius):
    w, V = jnp.linalg.eigh(X.T @ X)
    return (V * jnp.sqrt(w + radius**2)) @ V.T


def objective(y, radius, eps, g, hh, sv, bR):
    L, R = split(y, len(eps))
    V1, V2 = L[:, :K] @ P, L[:, K:] @ P
    fn = jnp.sum((-lstar(V1, jnp) + lstar(V2, jnp) - eps[:, None]*(V1-V2))*wq) + jnp.sum(sv*L[:, :K])
    fp = .5*jnp.sum((R @ HpR)*R) + jnp.sum(bR*R)
    return (jnp.trace(g.T @ R @ root(L, radius)) +
            jnp.trace(hh.T @ L @ root(R, radius))) / np.sqrt(len(R)) + fn + fp


gradient = jax.jit(jax.grad(objective))
hessian = jax.jit(jax.hessian(objective))


def check(y, eps, g, hh, sv, bR):
    # Independent unsmoothed gradient from Lemma psiold. Use the SVD directly
    # to avoid squaring the condition number in a nearly singular Gram matrix.
    L, R = split(y, len(eps))
    def factors(X, M):
        _, s, vt = np.linalg.svd(X, full_matrices=False)
        if s[-1] <= np.sqrt(np.finfo(float).eps)*s[0]:
            raise ValueError("numerically rank deficient")
        B = (vt.T*s) @ vt
        Z = vt @ ((M+M.T)/2) @ vt.T
        S = vt.T @ (Z/(s[:, None]+s)) @ vt
        return B, S, s[-1]

    A, SL, sL = factors(L, g.T @ R)
    B, SR, sR = factors(R, hh.T @ L)
    g1 = ((-lstar1(L[:, :K] @ P)-eps[:, None])*wq) @ P.T + sv
    g2 = ((lstar1(L[:, K:] @ P)+eps[:, None])*wq) @ P.T
    gl = np.hstack([g1, g2]) + (hh @ B + 2*L @ SL)/np.sqrt(len(R))
    gr = R @ HpR + bR + (g @ A + 2*R @ SR)/np.sqrt(len(R))
    return max(np.max(abs(gl)), np.max(abs(gr))), sL, sR


def newton(start, radius, args):
    # The Hessian is indefinite. Backtrack on the gradient norm, not the value.
    y = start.copy()
    for it in range(40):
        grad = np.asarray(gradient(y, radius, *args))
        norm = np.linalg.norm(grad)
        if not np.isfinite(norm) or norm < 1e-10:
            break
        H = np.asarray(hessian(y, radius, *args))
        try:
            step = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(step).all():
            break
        for j in range(24):
            t = 2.**(-j)
            candidate = y + t*step
            if np.linalg.norm(gradient(candidate, radius, *args)) <= (1-.1*t)*norm:
                y = candidate
                break
        else:
            break
    return y, float(np.max(abs(np.asarray(gradient(y, radius, *args)))))


def solve(y0, args, label):
    for method in ('damped', 'continuation'):
        y = y0
        if method == 'continuation':
            # Smoothing only supplies a starting point. Never report its value.
            for radius in RADII:
                y, res = newton(y, radius, args)
                if radius <= .001:
                    sv = [np.linalg.svd(x, compute_uv=False)[-1] for x in split(y, len(args[0]))]
                    print(f'{label} radius={radius:g} residual={res:.3g} sigma_min(L,R)={sv[0]:.5g},{sv[1]:.5g}')
        y, res = newton(y, 0., args)
        try:
            independent, sL, sR = check(y, *args)
        except (ValueError, np.linalg.LinAlgError):
            independent, sL, sR = np.inf, np.nan, np.nan
        print(f'{label} {method} residual={res:.4g} independent={independent:.4g} sigma_min(L,R)={sL:.5g},{sR:.5g}')
        if res <= TOL and independent <= TOL:
            return y, max(res, independent)
    return None


def compare(p, count):
    rows = []
    for seed in range(1000, 1000+count):
        label = f'p={p} seed={seed}'
        ends, start, args = run(p, seed, endpoints=True)
        if not all(np.isfinite(v) and r <= TOL for v, r in ends.values()):
            print(label, 'excluded: frozen endpoint failure')
            continue
        result = solve(start, args, label)
        if result is None:
            print(label, 'excluded: no verified full-rank stationary point')
            continue
        y, residual = result
        value = float(objective(y, 0., *args))
        H = np.asarray(hessian(y, 0., *args))
        if not np.isfinite(value) or not np.isfinite(H).all():
            print(label, 'excluded: nonfinite objective or Hessian')
            continue
        gap = np.min(abs(np.linalg.eigvalsh((H+H.T)/2)))
        diff = (value-ends[0.][0])/(alpha*p)
        distance = np.linalg.norm(y-start)/np.linalg.norm(start)
        print(f'{label} accepted diff={diff:.10g} distance={distance:.6g} min_abs_eig={gap:.6g}', flush=True)
        rows.append((diff, (value-ends[1.][0])/(alpha*p), distance, gap, residual))
    if len(rows) < 2:
        print(f'p={p} insufficient converged seeds ({len(rows)}/{count})')
        return
    r = np.asarray(rows)
    print("p=%3d (%d/%d seeds): (V_aux - V_frozen(0))/n = %.5f +- %.5f  [predicted c* = %.5f] | (V_aux - V_original)/n = %+.5f +- %.5f | |x_aux - x_frozen|/|x_frozen| = %.3f | min|eig H_aux| = %.3f | res %.2g"%(
        p,len(r),count,r[:,0].mean(),r[:,0].std(ddof=1)/np.sqrt(len(r)),const,r[:,1].mean(),r[:,1].std(ddof=1)/np.sqrt(len(r)),r[:,2].mean(),r[:,3].min(),r[:,4].max()),flush=True)


if __name__ == '__main__':
    for size in map(int, sys.argv[1].split(',')):
        compare(size, int(sys.argv[2]))
