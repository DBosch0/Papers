# Full-batch gradient descent on a single-head linear-attention layer (identity score function), Gaussian tokens,
# teacher-student, and its DMFT (frozen-path s=0 process) with token-diagonal memory kernels.  Working notes:
# notes/paper4_transformers_notes.tex, sec:dmft and sec:numerics.
#
# Clipping: every token projection z is replaced by tau(z) = Kc tanh(z/Kc) before the attention (bounded derivatives, as
# Paper I's (A1) requires); Kc = inf is plain linear attention.
# Model: a sequence X_mu in R^{T x d}, tokens x_{mu,s} iid N(0, I_d/d). Weights W = [q, k, v] in R^{d x 3} (rank-one heads).
# Token fields z_s = W^T x_s in R^3 = (a_s, b_s, c_s). Prediction (query = last token, identity score function):
#     phi(Z) = (1/T) sum_s (a_T b_s) c_s       [ = (1/T) (x_T^T q)(sum_s (x_s^T k)(x_s^T v)) ]
# Teacher W* with iid N(0, I_3) rows, labels y = phi(Z*) + sig*eps. Loss l = (phi(Z) - y)^2 / 2 per sequence.
# GD: W_{t+1} = (1 - eta lam) W_t - Xs^T U_t, U_t = eta * grad_Z l (row per token), Xs = stacked (nT) x d token matrix.
# DMFT (alpha = nT/d):
#   token side:  z_s(t) = theta_s(t) - sum_{t'<t} Gw[t,t'] u_s(t'),  u_s(t) = eta grad_{z_s} l(Z(t), Z*, eps),
#                (theta_s(0..M), theta*_s) ~ N(0, C) independently over the T tokens, C = E[(w(0..M), w*)(...)^T]
#   weight side: w(t+1) = (1 - eta lam) w(t) - xi(t) - alpha sum_{t'<=t} Gu[t,t'] w(t') - alpha Gu[t,*] w*,
#                xi ~ N(0, alpha Cu), Cu[t,t'] = (1/T) sum_s E u_s(t) u_s(t')^T
#   Gu[t,t'] = (1/T) sum_s E d u_s(t) / d(kick on z_s(t'))   (same token only; the kick propagates through all tokens)
#   Gu[t,*]  = (1/T) sum_s E d u_s(t) / d(kick on z*_s),  Gw[t,t'] = d w(t) / d(kick on w(t'+1)) (deterministic here).
# Usage:  python linattn_dmft.py [N_dmft] [d1,d2,...] [seeds] [variant] [Kc]
#   variant 'full' (default) or 'nocross': 'nocross' drops the indirect (cross-token) part of the response, as a control.
import sys, time, numpy as np
T, M = 3, 8
alpha, eta, lam, sig, rho = 3.0, 0.3, 0.1, 0.1, 0.5
K = 3
Ndm = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
dlist = [int(s) for s in sys.argv[2].split(',')] if len(sys.argv) > 2 else [250, 500, 1000, 2000]
nseed = int(sys.argv[3]) if len(sys.argv) > 3 else 10
variant = sys.argv[4] if len(sys.argv) > 4 else 'full'
Kc = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0

def phi0(Z):                     # raw linear attention, Z: (..., T, 3)
    a = Z[..., T-1, 0]; S = (Z[..., :, 1]*Z[..., :, 2]).sum(-1)
    return a*S/T
def gphi0(Z):                    # gradient of phi0, (..., T, 3)
    G = np.zeros_like(Z); a = Z[..., T-1, 0]
    G[..., :, 1] = a[..., None]*Z[..., :, 2]/T
    G[..., :, 2] = a[..., None]*Z[..., :, 1]/T
    G[..., T-1, 0] = (Z[..., :, 1]*Z[..., :, 2]).sum(-1)/T
    return G
def hphi0(Z, V):                 # D(grad phi0)[V]
    H = np.zeros(np.broadcast_shapes(Z.shape, V.shape)); a = Z[..., T-1, 0]; va = V[..., T-1, 0]
    H[..., :, 1] = (va[..., None]*Z[..., :, 2] + a[..., None]*V[..., :, 2])/T
    H[..., :, 2] = (va[..., None]*Z[..., :, 1] + a[..., None]*V[..., :, 1])/T
    H[..., T-1, 0] = (V[..., :, 1]*Z[..., :, 2] + Z[..., :, 1]*V[..., :, 2]).sum(-1)/T
    return H
# clipped linear attention: each projection passes through tau(z) = Kc tanh(z/Kc) (Kc = inf: no clipping)
def tau(Z):   return Z if np.isinf(Kc) else Kc*np.tanh(Z/Kc)
def tau1(Z):  return np.ones_like(Z) if np.isinf(Kc) else 1/np.cosh(Z/Kc)**2
def tau2(Z):  return np.zeros_like(Z) if np.isinf(Kc) else -2/Kc*np.tanh(Z/Kc)/np.cosh(Z/Kc)**2
def phi(Z):   return phi0(tau(Z))
def gphi(Z):  return gphi0(tau(Z))*tau1(Z)
def hphi(Z, V):
    t1 = tau1(Z); return hphi0(tau(Z), t1*V)*t1 + gphi0(tau(Z))*tau2(Z)*V
def loss(Z, y): return 0.5*(phi(Z)-y)**2
def ugrad(Z, y): return eta*(phi(Z)-y)[..., None, None]*gphi(Z)
def uhess(Z, y, V):              # eta * Hess_Z l [V]
    gp = gphi(Z); dphi = (gp*V).sum((-2, -1))
    return eta*(dphi[..., None, None]*gp + (phi(Z)-y)[..., None, None]*hphi(Z, V))

def chol(C):                     # causal (lower-triangular) factor: the field at time t uses C up to t only
    C = (C+C.T)/2; j = 1e-12*max(np.trace(C), 1e-300)
    w, V = np.linalg.eigh(C)
    if w.min() > 1e-10*max(w.max(), 1e-300): return np.linalg.cholesky(C)
    # near-singular: pivot-free LDL via eigen-regularisation
    return np.linalg.cholesky(C + (abs(min(w.min(), 0))+j+1e-10*max(w.max(), 1e-300))*np.eye(len(C)))
def msqrt(C):
    w, V = np.linalg.eigh((C+C.T)/2); return V*np.sqrt(np.clip(w, 0, None))

# ------------------------------------------------------------------ DMFT
def token_side(theta, ths, eps, Gw):
    # theta: (N,T,M+1,3), ths: (N,T,3); returns z,u: (N,T,M+1,3)
    ys = phi(ths) + sig*eps
    z = np.zeros_like(theta); u = np.zeros_like(theta)
    for t in range(M+1):
        z[:, :, t] = theta[:, :, t] - np.einsum('tab,nstb->nsa', Gw[t, :t], u[:, :, :t]) if t > 0 else theta[:, :, 0]
        u[:, :, t] = ugrad(z[:, :, t], ys)
    return z, u, ys

def token_resp(z, ths, ys, Gw):
    # Gu[t,t'] (M x M x 3 x 3), Gus[t] (M x 3 x 3): same-token responses, averaged over tokens and samples.
    N = z.shape[0]; Gu = np.zeros((M, M, K, K)); Gus = np.zeros((M, K, K))
    for tp in range(M):
        for s in range(T):
            for b in range(K):
                dz = np.zeros((N, T, M, K)); du = np.zeros((N, T, M, K))
                for t in range(tp, M):
                    acc = -np.einsum('tab,nstb->nsa', Gw[t, tp:t], du[:, :, tp:t]) if t > tp else np.zeros((N, T, K))
                    if t == tp: acc[:, s, b] += 1.0
                    if variant == 'nocross':      # control: kill propagation to other tokens
                        mask = np.zeros((1, T, 1)); mask[0, s, 0] = 1.0; acc = acc*mask
                    dz[:, :, t] = acc
                    du[:, :, t] = uhess(z[:, :, t], ys, dz[:, :, t])
                    if variant == 'nocross': du[:, :, t] *= mask
                Gu[:, tp, :, b] += du[:, s, :, :].mean(0)/T
    # teacher response: kick on z*_s changes y by grad phi(Z*)[e], du = -eta (dy) grad phi(Z)
    gps = gphi(ths)
    for s in range(T):
        for b in range(K):
            dy = gps[:, s, b]
            for t in range(M):
                du = -eta*dy[:, None, None]*gphi(z[:, :, t])
                Gus[t, :, b] += du[:, s, :].mean(0)/T
    return Gu, Gus

def weight_side(xi, ws, w0, Gu, Gus):
    N = ws.shape[0]; w = np.zeros((N, M+1, K)); w[:, 0] = w0
    for t in range(M):
        mem = np.einsum('tab,ntb->na', Gu[t, :t+1], w[:, :t+1]) + ws@Gus[t].T
        w[:, t+1] = (1-eta*lam)*w[:, t] - xi[:, t] - alpha*mem
    return w

def weight_resp(Gu):
    Gw = np.zeros((M+1, M, K, K))   # Gw[t,t'] = d w(t)/d kick on w(t'+1)
    for tp in range(M):
        dw = np.zeros((M+1, K, K)); dw[tp+1] = np.eye(K)
        for t in range(tp+1, M):
            dw[t+1] = (1-eta*lam)*dw[t] - alpha*np.einsum('tab,tbc->ac', Gu[t, tp+1:t+1], dw[tp+1:t+1])
        Gw[:, tp] = dw
    return Gw

def solve_dmft(N, seed=0):
    rng = np.random.default_rng(seed)
    Zt = rng.standard_normal((N, T, (M+2)*K)); eps = rng.standard_normal(N)
    Zw = rng.standard_normal((N, M, K)); ws = rng.standard_normal((N, K))
    w0 = rho*ws + np.sqrt(1-rho**2)*rng.standard_normal((N, K))
    Gu = np.zeros((M, M, K, K)); Gus = np.zeros((M, K, K)); Gw = np.zeros((M+1, M, K, K))
    Cu = np.zeros((M*K, M*K)); w = None
    for it in range(3*M+6):
        xi = (Zw.reshape(N, M*K)@chol(alpha*Cu).T).reshape(N, M, K) if it > 0 else np.zeros((N, M, K))
        w = weight_side(xi, ws, w0, Gu, Gus)
        Wall = np.concatenate([ws, w.reshape(N, (M+1)*K)], 1)       # teacher first, then time order
        C = Wall.T@Wall/N
        th = (Zt@chol(C).T)
        ths = th[:, :, :K]; theta = th[:, :, K:].reshape(N, T, M+1, K)
        z, u, ys = token_side(theta, ths, eps, Gw)
        Gu_n, Gus_n = token_resp(z, ths, ys, Gw)
        Gw_n = weight_resp(Gu_n)
        uu = u[:, :, :M].reshape(N*T, M*K); Cu_n = uu.T@uu/(N*T)
        dif = max(abs(Gu_n-Gu).max(), abs(Gus_n-Gus).max(), abs(Gw_n-Gw).max(), abs(Cu_n-Cu).max())
        Gu, Gus, Gw, Cu = Gu_n, Gus_n, Gw_n, Cu_n
        if dif < 1e-11: break
    Lt = loss(z.transpose(0, 2, 1, 3), ys[:, None]).mean(0)   # per-time training loss (M+1,)
    Q = np.einsum('nta,ntb->tab', w, w)/N; m = np.einsum('nta,nb->tab', w, ws)/N
    return dict(L=Lt, Q=Q, m=m, Gu=Gu, Gus=Gus, Gw=Gw, it=it, dif=dif)

# ------------------------------------------------------------------ test error from overlaps (exact for Gaussian tokens)
_rt = np.random.default_rng(12345).standard_normal((400000, T, 2*K))
def test_err(Q, m, Qs=np.eye(K)):
    C = np.block([[Q, m], [m.T, Qs]])
    if np.linalg.eigvalsh(C).min() < -1e-9:
        raise ValueError('Invalid joint student and teacher covariance')
    g = _rt@msqrt(C).T
    return np.mean((phi(g[..., :K]) - phi(g[..., K:]))**2)

# ------------------------------------------------------------------ finite-d gradient descent
def run(d, seed):
    rng = np.random.default_rng(1000+seed); n = int(round(alpha*d/T))
    X = rng.standard_normal((n, T, d))/np.sqrt(d)
    Ws = rng.standard_normal((d, K)); W = rho*Ws + np.sqrt(1-rho**2)*rng.standard_normal((d, K))
    ys = phi(X@Ws) + sig*rng.standard_normal(n)
    L = np.zeros(M+1); Q = np.zeros((M+1, K, K)); m = np.zeros((M+1, K, K))
    for t in range(M+1):
        Z = X@W; L[t] = loss(Z, ys).mean(); Q[t] = W.T@W/d; m[t] = W.T@Ws/d
        if t < M:
            U = ugrad(Z, ys)                                   # (n,T,3)
            W = (1-eta*lam)*W - np.einsum('nsd,nsa->da', X, U)
    return L, Q, m, Ws.T@Ws/d

if __name__ == '__main__':
    t0 = time.time()
    print("# finite-d test Gram = empirical")
    print(f'# linattn_dmft.py  T={T} M={M} alpha=nT/d={alpha} eta={eta} lam={lam} sig={sig} rho={rho} variant={variant} clip Kc={Kc}')
    try:
        with np.errstate(all='ignore'): D = solve_dmft(Ndm); D2 = solve_dmft(Ndm, seed=1)
        ok = all(np.isfinite(E_[k_]).all() for E_ in (D, D2) for k_ in ('L', 'Q', 'm', 'Gu', 'Gw'))
        if not ok: print('# DMFT values: L =', D['L'])
    except np.linalg.LinAlgError as e:
        ok = False
    if not ok:
        print(f'# DMFT failed: non-finite values (overflow) at N={Ndm}; finite-d runs:')
        for d in dlist:
            for s_ in range(nseed):
                with np.errstate(all='ignore'): L, Q, m, teacher = run(d, s_)
                print(f'sim d={d} seed={s_} train_loss(t=0..{M}) = ' + ' '.join(f'{v:.4g}' for v in L))
        sys.exit(1)
    print(f'# DMFT: N={Ndm}, iterations={D["it"]+1}, final change={D["dif"]:.2e}, time={time.time()-t0:.0f}s')
    Ed = [test_err(D['Q'][t], D['m'][t]) for t in range(M+1)]
    # D2 (computed above) is a second DMFT seed: Monte Carlo error of the DMFT itself
    Ed2 = [test_err(D2['Q'][t], D2['m'][t]) for t in range(M+1)]
    print('# DMFT  t   train_loss   [seed2]    test_err   [seed2]    Q11     m11')
    for t in range(M+1):
        print(f'DMFT {t:2d}  {D["L"][t]:.5f}  [{D2["L"][t]:.5f}]  {Ed[t]:.5f}  [{Ed2[t]:.5f}]  {D["Q"][t][0,0]:.4f}  {D["m"][t][0,0]:.4f}')
    for d in dlist:
        Ls, Es, Qs, ms = [], [], [], []
        for s in range(nseed):
            L, Q, m, teacher = run(d, s); Ls.append(L); Qs.append(Q[:, 0, 0]); ms.append(m[:, 0, 0])
            Es.append([test_err(Q[t], m[t], teacher) for t in range(M+1)])
        Ls, Es, Qs, ms = map(np.array, (Ls, Es, Qs, ms)); se = lambda A: A.std(0, ddof=1)/np.sqrt(len(A))
        print(f'# d={d} n={int(round(alpha*d/T))} seeds={nseed}: t  train_loss (+-se) dev/se | test_err (+-se) dev/se | Q11 | m11')
        for t in range(M+1):
            print(f'sim d={d:5d} {t:2d}  {Ls[:,t].mean():.5f} ({se(Ls)[t]:.5f}) {(Ls[:,t].mean()-D["L"][t])/se(Ls)[t]:+6.2f} | '
                  f'{Es[:,t].mean():.5f} ({se(Es)[t]:.5f}) {(Es[:,t].mean()-Ed[t])/se(Es)[t]:+6.2f} | '
                  f'{Qs[:,t].mean():.4f} | {ms[:,t].mean():.4f}')
        sys.stdout.flush()
    print(f'# total time {time.time()-t0:.0f}s')
