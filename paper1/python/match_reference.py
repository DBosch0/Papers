"""Stress test the shared BEN calibration in Paper I. Fixed auxiliary data.
V_aux is independent of the calibration at a fixed stationary point. Recompute
the paired target V(0)/n+c_star on the same disorder under each calibration.
"""
import numpy as np
from bencore import lstar
from ben_frozen import K, k, P, wq, HpR, alpha, Ah, Bh, SL, SR, const, sy
from limit_ben import solve_limit_ben
from match_size import draw, rows


def target(params, c, args):
    eps, g, h, sv, bR = args
    A, B, S, T = params
    L, R = rows(params, np.zeros_like(h), args)
    v, w = L[:, :K]@P, L[:, K:]@P
    local = (np.sum((-lstar(v)+lstar(w)-eps[:,None]*(v-w))*wq)
             + np.sum(sv*L[:, :K]) + .5*np.sum((R@HpR)*R) + np.sum(bR*R))
    gaussian = np.sqrt(alpha)*np.trace(g.T@R@A)+np.trace(h.T@L@B)
    penalty = np.sum((L@S)*L)+np.sum((R@T)*R)
    return (local+gaussian+penalty)/len(h)+c


if __name__ == '__main__':
    print('# calibration_seed M cstar p mean_target_change paired_se')
    sizes = (80,1280)
    baseline = (Ah,Bh,SL,SR)
    for seed in range(1,9):
        o = solve_limit_ben(K, M=20000, seed=seed)
        assert o['dif'] < 1e-10
        S,T = sy(o['SL']),sy(o['SR'])
        c = -np.trace(S@o['KLn'])-np.trace(T@o['KRp'])/alpha
        params = o['Ah'],o['Bh'],S,T
        for p in sizes:
            delta = []
            for i in range(100*p,100*p+256):
                args = draw(p,i)
                delta.append(target(params,c,args)-target(baseline,const,args))
            print(seed,20000,'%.10f'%c,p,'%.9g'%np.mean(delta),
                  '%.9g'%(np.std(delta,ddof=1)/np.sqrt(len(delta))),flush=True)
