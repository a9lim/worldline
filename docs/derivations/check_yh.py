# §9, the closed forms. yh.py's velocity, force and mass slope against central differences
# of its H, for random bodies some of which overlap (inside contact the kernel and its support
# move with the mass), with and without gravity and the Higgs, at g = 14 and at strong coupling.
import numpy as np
from yh import World, F_hinge, F_pade, G_bare, G_smooth

rng = np.random.default_rng(7)


def fd(fun, z, eps=1e-6):
    out = np.zeros_like(z)
    for i in np.ndindex(z.shape):
        zp = z.copy(); zm = z.copy(); zp[i] += eps; zm[i] -= eps
        out[i] = (fun(zp) - fun(zm)) / (2 * eps)
    return out


def rel(a, b):
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-12)


worst = dict(v=0, f=0, m=0)
for trial in range(16):
    n = rng.integers(2, 6)
    m = rng.uniform(0.05, 3, n)
    spread = [0.6, 3, 12][trial % 3]                     # deep overlap, contact, apart
    x = rng.normal(0, spread, (n, 2))
    P = rng.normal(0, 0.5, (n, 2)) * m[:, None]
    gravity = trial % 2 == 1; higgs = trial % 4 >= 2
    Ff, Gf = [(F_hinge, None), (F_pade, None), (F_hinge, G_smooth), (F_hinge, G_bare)][trial % 4 if trial < 12 else 0]
    w = World(m, g=14.0, mu0=0.15, base=m * rng.uniform(0.6, 1.6, n), higgs=higgs, gravity=gravity, F=Ff, G=Gf)
    if gravity:                                          # keep Φ below the isotropic horizon (no floor here)
        st = w.state(x, P)
        if st['Phi'].max() > 1.5: continue
    H = lambda xx, PP, mm=None: w.H(xx, PP, mm)
    ev = rel(w.velocity(x, P), fd(lambda PP: H(x, PP), P))
    ef = rel(w.force(x, P), -fd(lambda xx: H(xx, P), x))
    em = rel(w.dHdm(x, P), fd(lambda mm: H(x, P, mm), m))
    st = w.state(x, P)
    print(f'{Ff.__name__:7s} {getattr(Gf, "__name__", "G_smooth"):8s} n={n} spread={spread:4} grav={int(gravity)} higgs={int(higgs)}  max Y={st["Y"].max():6.2f}  '
          f'max Φ={st["Phi"].max():.2f}  err v {ev:.1e}  f {ef:.1e}  ∂H/∂m {em:.1e}')
    worst['v'] = max(worst['v'], ev); worst['f'] = max(worst['f'], ef); worst['m'] = max(worst['m'], em)
print('worst relative errors:', {k: f'{v:.1e}' for k, v in worst.items()})
