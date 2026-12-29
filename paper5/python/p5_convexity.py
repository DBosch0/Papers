"""Paper V notes, hypothesis (C): is A -> P(A_0, A_1-A_0, B_0, kappa) convex for the pure code?

P = J_in(B_0,kappa) - J_t(A_0,tau^2,kappa) + kappa/2 (A_0 + tau^2 - A_0 B_0)   (Paper III, lem:hiercode)
Only -J_t depends on A, and (A_0,A_1) -> (A_0,tau^2) is linear, so (C) <=> -J_t convex in (A_0,tau^2).
J_t = sup_{0<=v<=v_g, w>=0} [ sqrt(A_0) v/sqrt(a) + tau^2 kappa v^2/2 + h(tau,w) - (C_2(v,w)-g)_+/(a kappa) ],
h(tau,w) = sup_b [ b w/sqrt(a) - (b^2/tau^2-1-log(b^2/tau^2))/(2 a kappa) ]  (closed form below).
Test: midpoint convexity of -J_t on random pairs. Also prints second differences of J_in in B_0
(convexity of the inner term; the argument of notes/paper5_notes.tex does not need it).
Usage: python3 p5_convexity.py   (about a minute)
"""
import numpy as np
from scipy.optimize import minimize

al = 2.0
rng = np.random.default_rng(1)

def h(tau, w, ka):
    c = tau*w*ka*np.sqrt(al)
    s = (c+np.sqrt(c*c+4))/2; rho = s*s
    return tau*s*w/np.sqrt(al) - (rho-1-np.log(rho))/(2*al*ka)

def C2(v, w):
    return -0.5*np.log(np.maximum(1-v*v-w*w, 1e-300))

def Jt(A0, t2, ka, g, n=1201):
    vg = np.sqrt(1-np.exp(-2*g)); tau = np.sqrt(t2)
    v = np.linspace(0, vg, n)[:, None]; w = np.linspace(0, 1, n)[None, :]
    ok = v*v+w*w < 1-1e-12
    F = np.sqrt(A0)*v/np.sqrt(al) + t2*ka*v*v/2 + h(tau, w, ka) - np.maximum(C2(v, w)-g, 0)/(al*ka)
    F = np.where(ok, F, -np.inf)
    i, j = np.unravel_index(np.argmax(F), F.shape)
    f = lambda x: -(np.sqrt(A0)*x[0]/np.sqrt(al) + t2*ka*x[0]**2/2 + h(tau, x[1], ka)
                    - max(C2(x[0], x[1])-g, 0)/(al*ka)) if (x[0]**2+x[1]**2 < 1 and 0 <= x[0] <= vg and x[1] >= 0) else 1e9
    r = minimize(f, [v[i, 0], w[0, j]], method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000))
    return max(-r.fun, F[i, j])

def Jin(B0, ka):
    f = lambda x: np.sqrt(x[0]**2+x[1]) + ((x[0]-np.sqrt(B0))**2/(2*(1-B0))
                    + 0.5*(x[1]/(1-B0)-1-np.log(x[1]/(1-B0))))/ka if x[1] > 0 else 1e9
    best = min((minimize(f, [c0, w0], method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000))
                for c0 in (0.2, 0.6) for w0 in (0.2, 0.6)), key=lambda r: r.fun)
    return best.fun

print("# alpha=2. Midpoint test of -J_t: d = -J_t(mid) - (-J_t(x)-J_t(y))/2 ; convexity <=> d<=0 (up to optimiser error ~1e-9)")
print("# gamma  kappa   n_pairs  max_d        min_d        frac(d>1e-8)")
for g, ka in [(1.0, 2.55858), (np.log(2), 1.64312), (1.5, 5.80266), (0.3, 1.0), (1.0, 1.0), (1.0, 5.0)]:
    ds = []
    for _ in range(60):
        x = rng.uniform([0.0, 0.01], [1.5, 3.0]); y = rng.uniform([0.0, 0.01], [1.5, 3.0]); m = (x+y)/2
        d = -Jt(*m, ka, g) - 0.5*(-Jt(*x, ka, g) - Jt(*y, ka, g))
        ds.append(d)
    ds = np.array(ds)
    print(f"{g:.4f} {ka:8.5f} {len(ds):5d} {ds.max(): .3e} {ds.min(): .3e} {np.mean(ds > 1e-8):.3f}", flush=True)

print("# J_in(B0) at kappa=2.55858: second differences (convex <=> >=0), B0 step 0.05")
B = np.arange(0.05, 0.951, 0.05); J = np.array([Jin(b, 2.55858) for b in B])
d2 = J[2:]-2*J[1:-1]+J[:-2]
print("# B0      J_in       2nd diff")
for b, jj, dd in zip(B[1:-1], J[1:-1], d2):
    print(f"{b:.2f} {jj:.8f} {dd: .3e}")
