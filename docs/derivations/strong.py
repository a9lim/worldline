# §9, strong coupling. g = 14, μ₀ = 0.15 (the defaults when derived; the sim runs g = 1), on the compact kernel:
#   a. two bodies of mass 1 released at rest 20 apart, offset 0.5, falling through each other
#      (Y reaches ≈ 17 in contact);
#   b. a body of 0.05 thrown at 0.3 through a body of 5 (the heavy–light case);
#   c. three bodies with gravity on as well (gravity on the dressed masses), falling together;
#   d. two bodies of 5, with and without gravity (the radial velocity coupling at μr ≈ 2);
#   e. a body of 5 moving at 0.6 past one of 0.05 moving the other way (the drag).
# Störmer–Verlet for general H at fixed steps; the energy's swing relative to the run's peak
# |static Yukawa energy|, the fastest coordinate speed |ẋ|, the deepest Y, the least F, and ∂H/∂m
# (the Higgs's charge per unit m′) at the deepest point.
import numpy as np
from yh import World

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

def run(name, W, x, P, T, dt):
    E0 = W.H(x, P); Es = [E0]; vmax = 0; Ymax = 0; Fmin = 1; Vpk = 0; deep = None
    for k in range(int(T / dt)):
        x, P = sv_step(W, x, P, dt)
        s = W.state(x, P); Es.append(W.H(x, P))
        vmax = max(vmax, np.hypot(*W.velocity(x, P).T).max())
        if s['Y'].max() > Ymax: Ymax = s['Y'].max(); deep = (x.copy(), P.copy())
        Fmin = min(Fmin, s['F'].min()); Vpk = max(Vpk, -static_V(W, x))
    Es = np.array(Es); dm = W.dHdm(*deep)
    print(f'  {name:30s} dt 1/{round(1/dt):<4d} swing {(Es.max() - Es.min()) / Vpk:9.2e} of peak |V| {Vpk:7.3f}   '
          f'1 − max |ẋ| {1 - vmax:+.1e}   max Y {Ymax:6.2f}   min F {Fmin:.4f}   ∂H/∂m there {np.array2string(dm, precision=2)}')

print('a. equal masses 1 through contact')
for dt in (1 / 32, 1 / 128):
    W = World([1.0, 1.0]); x = np.array([[-10.0, -0.25], [10.0, 0.25]]); P = np.zeros((2, 2))
    run('m = 1, 1', W, x, P, 60, dt)
print('b. 0.05 thrown at 0.3 through 5')
for dt in (1 / 32, 1 / 128):
    W = World([5.0, 0.05]); x = np.array([[0.0, 0.0], [-12.0, 0.3]])
    P = np.zeros((2, 2)); v0 = np.array([[0, 0], [0.3, 0]])
    for _ in range(200): P = P - (W.velocity(x, P) - v0) * W.state(x, P)['M'][:, None] * 0.5
    run('m = 5, 0.05', W, x, P, 60, dt)
print('c. three bodies with gravity')
for dt in (1 / 32, 1 / 128):
    W = World([1.0, 0.6, 0.3], gravity=True)
    x = np.array([[-6.0, 0.0], [5.0, 2.0], [1.0, -6.0]]); P = np.array([[0.0, 0.05], [-0.03, 0.0], [0.02, 0.01]])
    run('m = 1, 0.6, 0.3 + gravity', W, x, P, 40, dt)
print('d. equal masses 5 released 18 apart, offset 1, through r ≈ 14 (μr ≈ 2), without and with gravity')
for grav in (False, True):
    for dt in (1 / 32, 1 / 128):
        W = World([5.0, 5.0], gravity=grav); x = np.array([[-9.0, -0.5], [9.0, 0.5]]); P = np.zeros((2, 2))
        if grav and W.state(x, P)['Phi'].max() > 1.5: continue
        run('m = 5, 5' + (' + gravity' if grav else ''), W, x, P, 40, dt)
print('e. 5 moving at 0.6 past 0.05 moving at −0.5, offset 2')
for dt in (1 / 32, 1 / 128):
    W = World([5.0, 0.05]); x = np.array([[-15.0, 0.0], [15.0, 2.0]])
    P = np.zeros((2, 2)); v0 = np.array([[0.6, 0], [-0.5, 0]])
    for _ in range(300): P = P - (W.velocity(x, P) - v0) * W.state(x, P)['M'][:, None] * 0.5
    run('m = 5 at 0.6, 0.05 at −0.5', W, x, P, 50, dt)
