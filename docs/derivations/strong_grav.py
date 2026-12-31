# strong.py's case c (three bodies, gravity on, falling together through contact,
# g = 14, μ₀ = 0.15) and a pair of 5 through r ≈ 14, under yh_grav (the term on, κ = 3), against the
# adopted H: Störmer–Verlet closure, drift below c, the deepest Y and the least gravitating charge.
import numpy as np

# sv_step and static_V as in ../yukawa-h/strong.py
def sv_step(W, x, P, dt):
    Ph = P.copy()
    for it in range(60):
        Pn = P + 0.5 * dt * W.force(x, Ph)
        if np.abs(Pn - Ph).max() < 1e-13 * (1 + np.abs(Pn).max()): Ph = Pn; break
        Ph = Pn
    else: raise RuntimeError('P stage did not converge')
    v1 = W.velocity(x, Ph); xn = x + dt * v1
    for it in range(60):
        xx = x + 0.5 * dt * (v1 + W.velocity(xn, Ph))
        if np.abs(xx - xn).max() < 1e-13 * (1 + np.abs(xx).max()): xn = xx; break
        xn = xx
    else: raise RuntimeError('x stage did not converge')
    return xn, Ph + 0.5 * dt * W.force(xn, Ph)

def static_V(W, x):
    s = W.state(x, np.zeros_like(x)); m = W.m; n = len(m)
    return -sum(W.g * m[a] * m[b] * s['pr'][a, b]['ky'][0] for a in range(n) for b in range(a + 1, n))

from yh import World as Adopted
from yh_grav import World

def run(name, W, x, P, T, dt):
    E0 = W.H(x, P); Es = [E0]; vmax = 0; Ymax = 0; Mgmin = 9; Vpk = 0
    for k in range(int(T / dt)):
        x, P = sv_step(W, x, P, dt)
        s = W.state(x, P); Es.append(W.H(x, P))
        vmax = max(vmax, np.hypot(*W.velocity(x, P).T).max()); Ymax = max(Ymax, s['Y'].max())
        Mgmin = min(Mgmin, (s.get('Mg', s['M']) / W.m).min()); Vpk = max(Vpk, -static_V(W, x))
    Es = np.array(Es)
    print(f'  {name:34s} dt 1/{round(1/dt):<4d} swing {(Es.max() - Es.min()) / Vpk:9.2e} of peak |V| {Vpk:7.3f}   '
          f'1 − max |ẋ| {1 - vmax:+.1e}   max Y {Ymax:6.2f}   min M^g/m {Mgmin:.4f}')

for cls, tag in ((Adopted, 'adopted'), (World, 'with the term')):
    for dt in (1 / 32, 1 / 128):
        W = cls([1.0, 0.6, 0.3], gravity=True)
        x = np.array([[-6.0, 0.0], [5.0, 2.0], [1.0, -6.0]]); P = np.array([[0.0, 0.05], [-0.03, 0.0], [0.02, 0.01]])
        run(f'1, 0.6, 0.3 + gravity, {tag}', W, x, P, 40, dt)
    W = cls([5.0, 5.0], gravity=True); x = np.array([[-9.0, -0.5], [9.0, 0.5]]); P = np.zeros((2, 2))
    run(f'5, 5 + gravity, {tag}', W, x, P, 40, 1 / 32)
