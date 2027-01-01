# §9, the velocity terms' bounds. For pairs across the strong-coupling range (g = 14, μ₀ = 0.15,
# masses to 5, optionally gravity), the least eigenvalue of ∂ẋ/∂P (H's Hessian in P) at rest and
# at speed, and the fastest drift a light body reaches beside a moving heavy one: with the gate on
# Y (gate_v=False) and on Yv = g Σ m (1 + μ̄ρ)K_Y (DERIVATIONS.md §9's).
import numpy as np
from yh import World

def least_eig(W, x, P, e=1e-6):
    n = P.size; f = lambda PP: W.velocity(x, PP.reshape(P.shape)).ravel(); Hm = np.zeros((n, n))
    for i in range(n):
        d = np.zeros(n); d[i] = e; Hm[:, i] = (f(P.ravel() + d) - f(P.ravel() - d)) / (2 * e)
    return np.linalg.eigvalsh(0.5 * (Hm + Hm.T)).min()

def P_for(W, x, vkin):
    """P whose kinetic velocity v = ∂h/∂P is vkin (flat: P = M γ v)."""
    st = W.state(x, np.zeros_like(x)); M = st['M']
    return M[:, None] * vkin / np.sqrt(1 - (vkin**2).sum(1))[:, None]

for gate in (False, True):
    print('gate on', 'Yv' if gate else 'Y')
    for grav in (False, True):
        for mm in (1.0, 2.5, 5.0):
            worst = (1e9, None)
            for r in np.linspace(0.3, 40, 400):
                W = World([mm, mm], gravity=grav, gate_v=gate); x = np.array([[0, 0], [r, 0.0]])
                for P in (np.zeros((2, 2)), P_for(W, x, np.array([[0.5, 0.0], [-0.5, 0.0]])), P_for(W, x, np.array([[0.0, 0.5], [0.0, -0.5]]))):
                    if grav and W.state(x, P)['Phi'].max() > 1.5: continue
                    ev = least_eig(W, x, P)
                    if ev < worst[0]: worst = (ev, r)
            print(f'   equal pair m = {mm}, gravity {int(grav)}: least eigenvalue of ∂ẋ/∂P {worst[0]:+.4f} at r = {worst[1]:.2f}')
    for mh in (1.0, 5.0):
        top = (0, None)
        for r in np.linspace(0.3, 30, 300):
            W = World([mh, 0.05], gate_v=gate); x = np.array([[0, 0], [r, 0.0]])
            for vb in (0.3, 0.6, 0.9):
                for va in np.linspace(-0.95, 0.95, 39):
                    P = P_for(W, x, np.array([[vb, 0.0], [va, 0.0]]))
                    sp = np.abs(W.velocity(x, P)[1, 0])
                    if sp > top[0]: top = (sp, (r, vb, va))
        print(f'   heavy {mh} moving, light 0.05: fastest |ẋ| {top[0]:.4f} at r, v_heavy, v_light = {np.round(top[1], 2)}')
