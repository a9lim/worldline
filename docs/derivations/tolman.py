# What the term fixes, as the equivalence principle sees it: a bound Yukawa pair's pull on a far
# test body. For a circular orbit 2T = −V_grav − (1 + μr)V_Y, so the Tolman mass m₁ + m₂ + 3T + 2V_grav
# + (2 + μr)V_Y equals the energy E. The seagull alone carries 2V_Y; the field's own (negative) active
# mass carries μr·V_Y. So without the μ²φ² term the pair gravitates as E + μr|V_Y|, with it as E.
# Measured: M_grav = D²|F_test|/m_test for a test body at D = 300, averaged over four orientations
# of the pair (the quadrupole cancels), against E = H of the pair alone (rest masses included).
import numpy as np
from yh import World as Adopted
from yh_grav import World

g, mu, m, r, D, mt = 14.0, 0.3, 0.005, 3.0, 300.0, 1e-7


def setup(W, th):
    n = np.array([np.cos(th), np.sin(th)]); t = np.array([-np.sin(th), np.cos(th)])
    x = np.array([-0.5 * r * n, 0.5 * r * n, [D, 0.0]])
    Fr = m * m / r**2 + g * m * m * (1 + mu * r) * np.exp(-mu * r) / r**2      # Newtonian pull between the pair
    v = np.sqrt(Fr * 0.5 * r / m)
    v0 = np.array([-v * t, v * t, [0.0, 0.0]])
    P = v0 * np.array([m, m, mt])[:, None]
    for _ in range(300):
        P = P - (W.velocity(x, P) - v0) * W.state(x, P)['M'][:, None] * 0.5
    return x, P, v


print(f'pair of {m} at r = {r} (μr = {mu * r}), g = {g}; test body {mt} at D = {D}')
for name, cls, kw in (('adopted (seagull only)', Adopted, {}), ('with the μ²φ² term', World, {})):
    Mg = []; Es = []
    for th in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        W3 = cls([m, m, mt], g=g, mu0=mu, gravity=True, **kw)
        x, P, v = setup(W3, th)
        f = W3.force(x, P)[2]
        Mg.append(-f[0] * D**2 / mt)
        W2 = cls([m, m], g=g, mu0=mu, gravity=True, **kw)
        Es.append(W2.H(x[:2], P[:2]))
    Mg, E = np.mean(Mg), np.mean(Es)
    VY = -g * m * m * np.exp(-mu * r) / r
    print(f'  {name:24s} M_grav − E = {Mg - E:+.4e}   μr|V_Y| = {mu * r * abs(VY):.4e}   ratio {(Mg - E) / (mu * r * abs(VY)):+.4f}'
          f'   (E − 2m = {E - 2 * m:+.3e}, v = {v:.3f})')

# A contact cluster at the sim's couplings: what gravity's charge becomes. Linear: m(F(Y) − ½Z) (the
# O(Gg) term taken literally beside the dressed inertia); resummed: M^g = m F(Y + ½Z) (yh_grav).
print('\ncontact clusters, μ₀ = 0.15, compact kernel: Σ M (inertia), Σ M^g (resummed), Σ m(F(Y) − ½Z) (linear)')
rng = np.random.default_rng(2)
for gg in (14.0, 1.0):
    for n, spread in ((3, 0.6), (6, 1.0), (12, 2.0)):
        mm = rng.uniform(0.3, 2.0, n); xx = rng.normal(0, spread, (n, 2))
        W = World(mm, g=gg, mu0=0.15, gravity=True); s = W.state(xx, np.zeros((n, 2)))
        lin = mm * (s['F'] - 0.5 * s['Z'])
        pr = s['pr']; Psi = np.array([sum(mm[c] * pr[a, c]['q'][0] for c in range(n) if c != a) for a in range(n)])
        lit = -0.5 * (mm * s['Z'] * Psi).sum()                 # the spread's O(Gg) form −½Σ m Z Ψ, taken literally
        sp_ = sum((s['Mg'][a] * s['M'][b] + s['M'][a] * s['Mg'][b] - 2 * s['M'][a] * s['M'][b]) * pr[a, b]['q'][0]
                  for a in range(n) for b in range(a + 1, n))   # as yh_grav spreads it
        print(f'  g = {gg:4}, n = {n:2}, spread {spread}: Σm {mm.sum():.2f}  ΣM {s["M"].sum():.3f}  ΣM^g {s["Mg"].sum():.3f}'
              f'  linear {lin.sum():+.3f} (min body {lin.min():+.3f})   max Y {s["Y"].max():.2f}, max Z {s["Z"].max():.2f}'
              f'   spread: literal {lit:+.3f}, bounded {sp_:+.4f}')
