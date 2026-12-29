# Explicit upper bounds on the global ERM minimum of the Cui et al. model (notes/paper4_transformers_notes.tex, prop:cui-explicit):
# for Q = a Q* + b sqrt(d) u (no component orthogonal to Q*, u), the per-sample objective converges almost surely to
#     U(a, b) = E g(h, h*) + lam/(2 alpha) (a^2 + b^2),  h_l = sig (a z1_l + b z2_l) + pi_l b,  h*_l = sig z1_l,
# so lim sup min_Q (objective) <= min_{a,b} U(a,b). Reports the pure positional (a = 0), pure semantic (b = 0) and mixed minima.
# Usage: python cui_candidates.py lam alpha1,alpha2,... [N]
import sys, numpy as np
from scipy.optimize import minimize, minimize_scalar
from cui_gordon import g, targets, sig, om, PI
lam = float(sys.argv[1]); alphas = [float(a) for a in sys.argv[2].split(',')]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 1000000
r = np.random.default_rng(1); z1 = r.standard_normal((N, 2)); z2 = r.standard_normal((N, 2))
t1, t2 = targets(sig*z1[:, 0], sig*z1[:, 1])
def Eg(a, b):
    h = sig*(a*z1 + b*z2) + PI[None, :]*b
    v = g(h[:, 0], h[:, 1], t1, t2); return v.mean(), v.std()/np.sqrt(N)
print(f'# cui_candidates.py lam={lam} sig={sig} om={om} N={N}: explicit upper bounds (per-sample objective incl. ridge), MC s.e. in brackets')
for alpha in alphas:
    U = lambda a, b: Eg(a, b)[0] + lam/(2*alpha)*(a*a + b*b)
    rp = minimize_scalar(lambda b: U(0.0, b), bounds=(0, 4), method='bounded', options=dict(xatol=1e-6))
    rs = minimize_scalar(lambda a: U(a, 0.0), bounds=(0, 4), method='bounded', options=dict(xatol=1e-6))
    best = min(((U(a, b), a, b) for a in np.linspace(0, 2, 21) for b in np.linspace(0, 2, 21)))
    rm = minimize(lambda x: U(x[0], x[1]), [best[1], best[2]], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-10))
    print(f'alpha={alpha:5.2f}  pos {rp.fun:.5f} [{Eg(0, rp.x)[1]:.1e}] (b={rp.x:.3f})  sem {rs.fun:.5f} [{Eg(rs.x, 0)[1]:.1e}] (a={rs.x:.3f})  '
          f'mixed {rm.fun:.5f} (a={rm.x[0]:.3f}, b={rm.x[1]:.3f})', flush=True)
