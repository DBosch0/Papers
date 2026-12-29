"""Reverse-order checks for the shared-X functional of the pure code (notes/paper3_notes.tex, sec:hier, adaptive interpolation).

(1) Global saddle check: P(A0*, tau^2, B0, kappa*) on a grid of B0 in [0, 0.99], at the inner argmin (A0, A1) logged in
    results/rem_hier_g*.log. (The saddle check in rem_hier.py is a local Nelder-Mead search; at gamma = 0.3 it starts on the
    boundary B0 = 0 and does not move.)
(2) The inf-sup W(kappa) = inf_{A0, tau^2} sup_{B0} P at fixed kappa, the value an adaptive interpolation with constant tilt
    gives when the self-consistent B is bounded by its supremum. The infimum over tau^2 is done in closed form:
    inf_{tau^2}[-J_t + kappa tau^2/2] = -sup_{v <= v_gamma}[sqrt(A0) v/sqrt(alpha) + (gamma + log(1-v^2)/2)/(alpha kappa)].

Usage: python rem_hierad.py      (log: results/rem_hierad.log; about 10 minutes)
"""
import numpy as np
import rem_hier as h

al = 2.0


def G(A0, k, g):
    v = np.linspace(0, np.sqrt(1 - np.exp(-2 * g)), 4001)
    return -np.max(np.sqrt(A0) * v / np.sqrt(al) + (g + .5 * np.log(1 - v**2)) / (al * k))


if __name__ == "__main__":
    print(f"# rem_hierad.py alpha={al}")
    print("(1) global saddle check: max over B0 grid of P(A0*, A1*-A0*, B0, kappa*)")
    Bg = np.linspace(0, 0.99, 100)
    for name, g, x, k, A0, A1 in [("0.3", 0.3, 0.641181, 0.91844, 0.0, 1.11550),
                                  ("log2", np.log(2), 0.482204, 1.64312, 0.10755, 3.99755),
                                  ("1", 1.0, 0.406472, 2.55858, 0.32009, 5.18066),
                                  ("1.5", 1.5, 0.339129, 5.80267, 0.64067, 4.46215)]:
        v = np.array([h.P(A0, A1 - A0, b, k, g) for b in Bg])
        i = int(np.argmax(v))
        print(f"  gamma={name:5s} sqrt(s_q)={x:.6f}  P at B0=0: {v[0]:.6f}  max_B0 P = {v[i]:.6f} at B0 = {Bg[i]:.2f}", flush=True)
    print("(2) W(kappa) = inf_{A0,tau2} sup_{B0} P (B0 grid of 64 points, A0 grid step 0.01)")
    Bs = np.concatenate([np.linspace(0, 0.9, 46), np.linspace(0.91, 0.995, 18)])
    A = np.linspace(0, 3, 301)
    for name, g, x, ks in [("0.3", 0.3, 0.641181, [0.6, 0.91844, 1.3]),
                           ("1", 1.0, 0.406472, [1.5, 2.0, 2.55858, 3.0, 4.0]),
                           ("1.5", 1.5, 0.339129, [5.80267, 7.0])]:
        for k in ks:
            J = np.array([h.Jin(b, k) for b in Bs])
            w = [G(a, k, g) + k * a / 2 + np.max(J - k * a * Bs / 2) for a in A]
            i = int(np.argmin(w))
            print(f"  gamma={name:4s} kappa={k:.5f}: W = {w[i]:.6f} at A0 = {A[i]:.2f}   sqrt(s_q) = {x}", flush=True)
