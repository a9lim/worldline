# The static pair force at the sim's μ₀ = 0.15 with gravity on, along r, for equal pairs and a
# heavy–light pair (Gemini's probe, 2026-12-31): the total radial force (Yukawa, gravity, the term)
# with the C part linear and exponentiated, against the adopted H. Reports the least ratio to the
# adopted force over r ∈ [2, 39.5] (μ̄r < 6) and whether it turns repulsive.
import numpy as np
from yh import World as Adopted
from yh_grav import World

rs = np.linspace(2.0, 39.5, 151)


def radial(W, r):
    x = np.array([[0.0, 0.0], [r, 0.0]]); f = W.force(x, np.zeros((2, 2)))
    return f[1, 0]                       # on the second body, + is away from the first


for g in (14.0, 1.0):
    for masses in ([1, 1], [2, 2], [3, 3], [5, 5], [3, 0.01], [5, 0.01]):
        m = np.array(masses, float)
        Wa = Adopted(m, g=g, mu0=0.15, gravity=True)
        out = []
        for resum in (False, True):
            W = World(m, g=g, mu0=0.15, gravity=True, resum_C=resum)
            fa = np.array([radial(Wa, r) for r in rs]); fn = np.array([radial(W, r) for r in rs])
            ratio = fn / fa; i = np.argmin(ratio)
            rep = ', repulsive on [%.1f, %.1f]' % (rs[fn > 0].min(), rs[fn > 0].max()) if (fn > 0).any() else ''
            out.append(f'{"exp" if resum else "lin"} min {ratio[i]:+.3f} at r = {rs[i]:4.1f}{rep}')
        print(f'  g = {g:4}, m = {masses}:   ' + '   '.join(out))
