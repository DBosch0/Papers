"""Low-memory size study of Paper I's Gordon comparison. Run from code/.
Only V(0) and V_aux are needed. Keep the draw order of ben_frozen.run,
including its unused X. Use the row reduction of Lemma reduction, then
check the unsmoothed full gradient independently by JAX and by SVD.
"""
import sys
import resource
import numpy as np
from scipy.linalg import solve_sylvester
from bencore import lstar1, lstar2, srcsd, sigeps
from ben_frozen import P, wq, HpR, K, k, alpha, Ah, Bh, SL, SR, const, sy
from match import objective, gradient, check, solve, TOL


def draw(p, seed):
    n = int(alpha*p)
    rng = np.random.default_rng(seed)
    for i in range(0, n, 64):
        rng.standard_normal((min(64, n-i), p))
    eps = sigeps*rng.standard_normal(n)
    g = rng.standard_normal((p,k))
    h = rng.standard_normal((n,k))
    sr = rng.standard_normal((p,K))*srcsd(K)
    sv = rng.standard_normal((n,K))*srcsd(K)
    return eps, g, h, sv, np.hstack([np.zeros_like(sr), sr])


def rows(params, L, args):
    A, B, S, T = params
    eps, g, h, sv, bR = args
    R = np.linalg.solve(HpR+2*T, -(bR+np.sqrt(alpha)*g@A).T).T
    src = h@B
    H = np.empty((len(L), k, k))
    weights = (P[:,None,:]*P[None,:,:]*wq).reshape(K*K, -1).T
    for _ in range(20):
        v, w = L[:,:K]@P, L[:,K:]@P
        gl = src+2*L@S
        gl[:,:K] += ((-lstar1(v)-eps[:,None])*wq)@P.T+sv
        gl[:,K:] += ((lstar1(w)+eps[:,None])*wq)@P.T
        if np.max(abs(gl)) < 1e-12:
            return L, R
        H[:] = 2*S
        H[:,:K,:K] -= (lstar2(v)@weights).reshape(-1,K,K)
        H[:,K:,K:] += (lstar2(w)@weights).reshape(-1,K,K)
        L = L-np.linalg.solve(H,gl[:,:,None])[:,:,0]
    raise RuntimeError("row solve failed")


def update(L, R, args):
    _, g, h, _, _ = args
    def sqrt_gram(X):
        w,V = np.linalg.eigh(X.T@X/len(X))
        if w[0] <= 0:
            raise RuntimeError("singular Gram")
        return (V*np.sqrt(w))@V.T
    A,B = sqrt_gram(L), sqrt_gram(R)
    S = solve_sylvester(A,A,sy(g.T@R)/len(R)/np.sqrt(alpha))
    T = solve_sylvester(B,B,sy(h.T@L)/len(L)*alpha)
    return np.array([A,B,sy(S),sy(T)])


def collective(params, L0, R0, args):
    L,R = L0,R0
    hist, diffs = [], []
    for it in range(100):
        new = update(L,R,args)
        residual = new-params
        if np.max(abs(residual)) < 2e-11:
            break
        # Anderson acceleration on the four symmetric matrices.
        hist.append(new.ravel())
        diffs.append(residual.ravel())
        if len(hist)>9:
            hist.pop(0)
            diffs.pop(0)
        if len(hist)>1:
            weights = np.linalg.lstsq(np.diff(diffs,axis=0).T,diffs[-1],rcond=1e-10)[0]
            params = new-(weights@np.diff(hist,axis=0)).reshape(new.shape)
        else:
            params = new
        L,R = rows(params,L,args)
    else:
        raise RuntimeError("collective iteration limit")
    return np.r_[L.ravel(),R.ravel()], it


def trial(p, seed):
    args = draw(p,seed)
    _,g,h,_,_ = args
    params = np.array([Ah,Bh,SL,SR])
    L0,R0 = rows(params, np.zeros((len(h),k)), args)
    y0 = np.r_[L0.ravel(),R0.ravel()]
    n = len(L0)
    base = float(objective(y0,0.,*args))/n
    A,B,_,_ = update(L0,R0,args)
    # Auxiliary minus frozen at the same point. Common local terms cancel.
    shift = (np.sqrt(alpha)*np.trace(g.T@R0@(A-Ah)) + np.trace(h.T@L0@(B-Bh))
             -np.sum((L0@SL)*L0)-np.sum((R0@SR)*R0))/n
    try:
        y,it = collective(params,L0,R0,args)
    except (RuntimeError,ValueError,np.linalg.LinAlgError) as err:
        if p>80:  # keep the dense Hessian out of large-size runs
            raise
        print('# fallback',p,seed,err)
        result = solve(y0,args,f'# p={p} seed={seed}')
        if result is None:
            raise RuntimeError("dense retry failed") from err
        y,it = result[0],-1
    r1 = float(np.max(abs(np.asarray(gradient(y,0.,*args)))))
    r2, sL, sR = check(y,*args)
    if not (r1<=TOL and r2<=TOL):
        raise RuntimeError(f"gradient {r1} {r2}")
    move = float(objective(y,0.,*args))/n-base
    return shift+move, shift-const, move, np.linalg.norm(y-y0)/np.linalg.norm(y0), r1,r2,sL,sR,it


if __name__ == '__main__':
    print(f'# cstar={const:.14g}')
    print('# p seed diff frozen_gap movement distance jax svd sigma_L sigma_R iterations')
    for p in map(int,sys.argv[1].split(',')):
        start = int(sys.argv[2])
        for seed in range(start,start+int(sys.argv[3])):
            try:
                row = trial(p,seed)
                print(p,seed,*('%.13g'%v for v in row),flush=True)
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as e:
                print('# FAILED',p,seed,e,flush=True)
        print('# peak RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
