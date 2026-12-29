# Branch values of the Gordon potential e (cui_gordon.py; notes/paper4_transformers_notes.tex, thm:cui-lb) from the tabulated
# Moreau envelopes cui_grid_{pos,sem}.npz:  positional branch th' = 0 (minimise over m, Qw), semantic branch m = 0 (minimise over
# th', Qw). Interpolation: cubic in (x, log Qw) for each Lam, then cubic spline in log Lam. Flags optima on a grid edge.
# Usage: python cui_branches.py lam alpha1,alpha2,... [seed]   (seed of the tabulated grids, default 0)
import sys, numpy as np
from scipy.interpolate import RegularGridInterpolator, CubicSpline
from scipy.optimize import minimize
from cui_gordon import sig, L, om
lam = float(sys.argv[1]); alphas = [float(a) for a in sys.argv[2].split(',')]
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
FL = np.linspace(np.log(1e-3), np.log(1e3), 961); FLAM = np.exp(FL)
# beta is of order 1e-2 at the optimum (the losses are of order 1e-3), so a log grid followed by golden-section refinement.
BETA = np.concatenate([[0.0], np.logspace(-6, 1, 1401)])

class Branch:
    def __init__(self, kind):
        Z = np.load(f'cui_grid_{kind}.npz' if SEED == 0 else f'cui_grid_{kind}_s{SEED}.npz'); self.kind = kind
        self.X = Z['TH'] if kind == 'sem' else Z['MS']
        M = Z['M'][:, 0] if kind == 'sem' else Z['M'][0]                 # (x, r, Lam)
        self.lr = np.log(Z['RS']); self.ll = np.log(Z['LAMS'])
        self.I = [RegularGridInterpolator((self.X, self.lr), M[:, :, j], method='cubic') for j in range(len(self.ll))]
    def e(self, x, r, alpha, info=False):
        Ms = np.array([I([[x, np.log(r)]])[0] for I in self.I])
        Mf = CubicSpline(self.ll, Ms)(FL)
        G = lambda b: (L*b*b/(4*FLAM) + Mf).min()
        F = lambda b: -b*np.sqrt(L*r/alpha) + G(b)
        Fs = np.array([F(b) for b in BETA]); ib = int(Fs.argmax())
        lo, hi = BETA[max(ib-1, 0)], BETA[min(ib+1, len(BETA)-1)]
        g = (np.sqrt(5)-1)/2; a, b = lo, hi
        for _ in range(60):                                   # F is concave in beta (a minimum of linear functions)
            c, d = b-g*(b-a), a+g*(b-a)
            if F(c) >= F(d): b = d
            else: a = c
        bs = 0.5*(a+b); fb = max(F(bs), Fs[ib]); bs = bs if F(bs) >= Fs[ib] else BETA[ib]
        val = fb + lam/(2*alpha)*(x*x + r/sig**2)
        if not info: return val
        jl = int((L*bs*bs/(4*FLAM) + Mf).argmin())
        edge = []
        if ib == len(BETA)-1: edge.append('beta')
        if bs > 0 and jl in (0, len(FL)-1): edge.append('Lam')
        return val, bs, FLAM[jl], edge
    def opt(self, alpha):
        xs = np.linspace(self.X[0], self.X[-1], 25); rs = np.exp(np.linspace(self.lr[0], self.lr[-1], 25))
        best = min((self.e(x, r, alpha), x, r) for x in xs for r in rs)
        res = minimize(lambda z: self.e(np.clip(z[0], self.X[0], self.X[-1]), np.exp(np.clip(z[1], self.lr[0], self.lr[-1])), alpha),
                       [best[1], np.log(best[2])], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-9))
        x = float(np.clip(res.x[0], self.X[0], self.X[-1])); r = float(np.exp(np.clip(res.x[1], self.lr[0], self.lr[-1])))
        val, b, l, edge = self.e(x, r, alpha, info=True)
        if x in (self.X[0], self.X[-1]) and not (self.kind and x == 0.0): edge.append('x')
        if np.log(r) in (self.lr[0], self.lr[-1]): edge.append('Qw')
        return val, x, r, b, l, edge

if __name__ == '__main__':
    P, S = Branch('pos'), Branch('sem')
    print(f'# cui_branches.py lam={lam} sig={sig} om={om} grid seed={SEED}: Gordon potential, branch minima (per-sample objective incl. ridge)')
    print('# alpha | positional e (m, Qw; beta, Lam) | semantic e (th\', Qw; beta, Lam) | e_sem - e_pos | flags')
    for a in alphas:
        p = P.opt(a); s = S.opt(a)
        print(f'{a:5.2f} | pos {p[0]:.5f} (m={p[1]:.3f}, Qw={p[2]:.4f}; b={p[3]:.3g}, Lam={p[4]:.3g}) | '
              f'sem {s[0]:.5f} (th\'={s[1]:.3f}, Qw={s[2]:.4f}; b={s[3]:.3g}, Lam={s[4]:.3g}) | {s[0]-p[0]:+.5f} | {p[5]}{s[5]}', flush=True)
