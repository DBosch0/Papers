# Diagnostic for unclipped linear attention (Kc = inf): solve the DMFT of linattn_dmft.py with N = 20000 effective sequences
# for horizons M = 2..8 and print the DMFT training loss at each step. A blow-up of a single time entry (orders of magnitude)
# signals a rare effective sequence whose fields run away under the degree-5 gradient (see notes/paper4_transformers_notes.tex,
# rem:noclip). Different M use different random numbers (the sample arrays change shape).
import sys, numpy as np
sys.argv = ['linattn_dmft.py', '20000', '250', '1', 'full', 'inf']
exec(open('linattn_dmft.py').read().split("if __name__ == '__main__':")[0])
print(f'# linattn_noclip_diag.py  T={T} alpha={alpha} eta={eta} lam={lam} sig={sig} rho={rho} Kc=inf  N=20000')
for MM in [2, 3, 4, 5, 6, 8]:
    M = MM
    with np.errstate(all='ignore'):
        try:
            D = solve_dmft(20000)
            print(f'M={MM}  DMFT train loss t=0..M: ' + ' '.join(f'{v:.4g}' for v in D['L']) + f'   max|Q|={np.nanmax(abs(D["Q"])):.4g}')
        except np.linalg.LinAlgError:
            print(f'M={MM}  DMFT failed (non-finite covariance, eigh did not converge)')
