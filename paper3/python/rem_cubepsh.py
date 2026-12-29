# shared-X functional P^sh_1 (paper sec:hier) for Ising outer set {+-1}^p, k=1, r=1, per unit n:
# P = min_x [x + I_B0(x^2)/kappa] - (1/(alpha kappa)) E_z0 log E_z1 exp(kappa sqrt(alpha)|sqrt(A0) z0 + tau z1|) + kappa/2 (A0 + tau^2 - A0 B0)
# inner loss: 'sq' (hypercube, I_L sphere) or 'pos' (perceptron margin 0, I_L sphere ∩ cone)
# Usage: python rem_cubepsh.py sq 2   (log: results/rem_cubepsh_sq2.log; about 20 minutes). Numerical optimisation, not certified.
import numpy as np, sys
from scipy.special import log_ndtr, logsumexp
from scipy.optimize import minimize_scalar, minimize
xg,wg=np.polynomial.hermite_e.hermegauss(101); wg=wg/wg.sum()
def Lam(t,B0,loss):
    s2=1-B0
    if loss=='sq': return -0.5*np.log(1+2*t*s2)-t*B0/(1+2*t*s2)
    # pos: E_z1 exp(-t (c + s z)_+^2), c=sqrt(B0) z0 ; = Phi(-c/s) + (1+2ts^2)^{-1/2} exp(-t c^2/(1+2ts^2)) Phi(c/(s sqrt(1+2ts^2)))
    c=np.sqrt(B0)*xg; s=np.sqrt(s2); u=1+2*t*s2
    a=log_ndtr(-c/s); b=-0.5*np.log(u)-t*c*c/u+log_ndtr(c/(s*np.sqrt(u)))
    return np.sum(wg*np.logaddexp(a,b))
def Irate(r,B0,loss):
    res=minimize_scalar(lambda t: t*r+Lam(t,B0,loss),bounds=(-1/(2*(1-B0))+1e-10,1e7),method='bounded',options={'xatol':1e-11})
    return -res.fun
def inner(k,B0,loss):
    g=lambda x: x+Irate(x*x,B0,loss)/k
    xs=np.linspace(1e-6,1.3,66); v=[g(x) for x in xs]; i=int(np.argmin(v))
    r=minimize_scalar(g,bounds=(xs[max(i-1,0)],xs[min(i+1,65)]),method='bounded',options={'xatol':1e-11})
    return min(r.fun,v[i])
def outer(k,A0,tau,a):
    m=k*np.sqrt(a); h=np.sqrt(A0)*xg; s=max(tau,1e-12)
    L=m*m*s*s/2+np.logaddexp(m*h+log_ndtr(h/s+m*s),-m*h+log_ndtr(-h/s+m*s))
    return -np.sum(wg*L)/(a*k)
def infA(k,B0,a,loss):
    J=inner(k,B0,loss)
    f=lambda v: outer(k,v[0]**2,abs(v[1]),a)+k/2*(v[0]**2+v[1]**2-v[0]**2*B0)
    best=min((minimize(f,[a0,t0],method='Nelder-Mead',options={'xatol':1e-9,'fatol':1e-12,'maxiter':3000}) for a0 in [0.0,0.5,1.0] for t0 in [0.5,1.5,3.0]),key=lambda r:r.fun)
    return J+best.fun, best.x
if __name__=='__main__':
    loss=sys.argv[1]; a=float(sys.argv[2])
    for B0 in [0.0,0.2,0.4,0.6]:
        ks=np.geomspace(0.1,30,25)
        vals=[(infA(k,B0,a,loss)[0],k) for k in ks]
        v,k=max(vals)
        r=minimize_scalar(lambda kk:-infA(kk,B0,a,loss)[0],bounds=(k/1.4,k*1.4),method='bounded',options={'xatol':1e-6})
        print(loss,a,'B0',B0,'sup_k inf_A',-r.fun,'kappa',r.x,'A',infA(r.x,B0,a,loss)[1],flush=True)
