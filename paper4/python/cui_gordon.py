# Gordon lower bound (scalar, k = 1) for the tied rank-one dot-product attention model of Cui, Behrens, Krzakala, Zdeborova
# (NeurIPS 2024), as set up in notes/paper4_transformers_notes.tex, sec:cui. L = 2 tokens.
#
# Model (per sample): fields h_l = x_l^T Q / sqrt(d) + pi_l m,  m = u^T Q / sqrt(d), pi = (+1, -1);
# teacher fields h*_l = x_l^T Q* / sqrt(d); tokens x_l ~ N(0, sig^2 I_d); ||Q*||^2 = d.
# Attention S(h)_{l.} = softmax_l'(h_l h_l'); for L = 2: s_1 = S_11 = logistic(h_1 (h_1 - h_2)), s_2 = S_22 = logistic(h_2 (h_2 - h_1)).
# Target T = (1-om) S(h*) + om A. Per-sample loss (after x x^T/d -> sig^2 I, lem:gram):
#     g(h, h*) = (sig^2/2) ||T - S||_F^2 = sig^2 [ (T_11 - s_1)^2 + (T_22 - s_2)^2 ].
# ERM objective per sample: (1/n) [ sum_mu g + (lam/2) ||Q||^2 ].
#
# Gordon value (per sample), thm:cui-lb:
#   e(th', m, Qw) = max_{b >= 0} { -b sqrt(L Qw / alpha) + inf_{Lam > 0} [ L b^2 / (4 Lam) + M_Lam ] } + lam/(2 alpha) (th'^2 + m^2 + Qw/sig^2)
#   M_Lam = E min_{h in R^L} [ g(h, h*) + Lam ||h - w||^2 ],
#   h*_l = sig z1_l,  w_l = pi_l m + (th/sig) z1_l + sqrt(q - th^2/sig^2) z2_l,  th = sig^2 th',  q = sig^2 (th'^2 + m^2) + Qw.
# th' = Q^T Q*/d (semantic overlap), m = positional overlap, Qw = sig^2 ||Q_perp||^2 / d.
import numpy as np
L = 2; sig = 0.5; om = 0.3; A = np.array([[0.6, 0.4], [0.4, 0.6]]); PI = np.array([1.0, -1.0])
def logistic(z): return 0.5*(1+np.tanh(0.5*z))
def s12(h1, h2): return logistic(h1*(h1-h2)), logistic(h2*(h2-h1))
def targets(hs1, hs2):
    a, b = s12(hs1, hs2); return (1-om)*a + om*A[0, 0], (1-om)*b + om*A[1, 1]
def g(h1, h2, t1, t2):
    s1, s2 = s12(h1, h2); return sig**2*((t1-s1)**2 + (t2-s2)**2)
GMAX = 2*sig**2

def prox_min(w1, w2, t1, t2, Lam, ng=33, nref=60):
    """Approximate the minimum over h of g(h) + Lam |h-w|^2, vectorised over samples: grid on the disc |h-w|^2 <= GMAX/Lam, then
    gradient refinement with backtracking from the best grid point. Returns (value, h1, h2)."""
    # Each sample has its own independent minimisation. Limit temporary
    # grid arrays without changing the order of samples or the final mean.
    if w1.ndim == 1 and len(w1) > 10000:
        blocks = [prox_min(w1[i:i+10000], w2[i:i+10000], t1[i:i+10000],
                           t2[i:i+10000], Lam, ng, nref)
                  for i in range(0, len(w1), 10000)]
        return tuple(np.concatenate(parts) for parts in zip(*blocks))
    R = np.sqrt(GMAX/Lam)
    u = np.linspace(-R, R, ng); U1, U2 = np.meshgrid(u, u, indexing='ij'); mask = (U1**2+U2**2) <= R**2*1.0001
    U1, U2 = U1[mask], U2[mask]
    best = np.full(w1.shape, np.inf); b1 = w1.copy(); b2 = w2.copy()
    for k in range(0, len(U1), 64):
        H1 = w1[:, None] + U1[None, k:k+64]; H2 = w2[:, None] + U2[None, k:k+64]
        V = g(H1, H2, t1[:, None], t2[:, None]) + Lam*((H1-w1[:, None])**2 + (H2-w2[:, None])**2)
        j = V.argmin(1); v = V[np.arange(len(j)), j]; better = v < best
        best = np.where(better, v, best); b1 = np.where(better, H1[np.arange(len(j)), j], b1); b2 = np.where(better, H2[np.arange(len(j)), j], b2)
    # refinement: gradient descent with backtracking (finite-difference gradient), monotone in the objective
    f = lambda a, b: g(a, b, t1, t2) + Lam*((a-w1)**2 + (b-w2)**2)
    step = np.full(w1.shape, 0.25*(u[1]-u[0])); eps = 1e-6
    for _ in range(nref):
        f0 = f(b1, b2)
        g1 = (f(b1+eps, b2)-f(b1-eps, b2))/(2*eps); g2 = (f(b1, b2+eps)-f(b1, b2-eps))/(2*eps)
        nr = np.sqrt(g1**2+g2**2) + 1e-300
        c1 = b1 - step*g1/nr; c2 = b2 - step*g2/nr; fc = f(c1, c2); ok = fc < f0
        b1 = np.where(ok, c1, b1); b2 = np.where(ok, c2, b2); step = np.where(ok, step*1.2, step*0.5)
    return f(b1, b2), b1, b2

class Gordon:
    def __init__(self, alpha, lam, N=20000, seed=0):
        r = np.random.default_rng(seed); self.z1 = r.standard_normal((N, L)); self.z2 = r.standard_normal((N, L))
        self.alpha, self.lam = alpha, lam
        self.t1, self.t2 = targets(sig*self.z1[:, 0], sig*self.z1[:, 1])
    def fields(self, thp, m, Qw):
        th = sig**2*thp; q = sig**2*(thp**2+m**2) + Qw
        w = PI[None, :]*m + (th/sig)*self.z1 + np.sqrt(max(q - th**2/sig**2, 0.0))*self.z2
        return w
    def M(self, thp, m, Qw, Lam):
        w = self.fields(thp, m, Qw); v, _, _ = prox_min(w[:, 0], w[:, 1], self.t1, self.t2, Lam); return v.mean()
    def value(self, thp, m, Qw, Lams=None, betas=None, ret=False):
        """e(th', m, Qw): inf over Lam on a log grid (M is computed once per Lam), max over b on a fine grid."""
        if Lams is None: Lams = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 49))
        Ms = np.array([self.M(thp, m, Qw, l) for l in Lams])
        c = np.sqrt(L*Qw/self.alpha)
        if betas is None: betas = np.linspace(0, 20, 4001)
        G = (L*betas[:, None]**2/(4*Lams[None, :]) + Ms[None, :]).min(1)     # inf over Lam (grid)
        F = -c*betas + G; i = F.argmax()
        val = F[i] + self.lam/(2*self.alpha)*(thp**2 + m**2 + Qw/sig**2)
        if ret: return val, dict(beta=betas[i], Lam=Lams[(L*betas[i]**2/(4*Lams) + Ms).argmin()], Ms=Ms, Lams=Lams)
        return val
