# yh_grav.py's closed forms against finite differences of its H, and its O(G g) content.
#  1. velocity ∂H/∂P, force −∂H/∂x and mass slope ∂H/∂m against central differences (random bodies,
#     overlaps, gravity on, the Higgs on and off, g = 14 and g = 1).
#  2. With masses scaled by ε² (positions fixed), H_grav − H_adopted against the pair-local
#     O(G g) form ½Σ m_aZ_aΦ̃_a + Σ_pairs remainder (κ = 3) (→ ratio 1, the residual O(ε²) relative), and
#     against the exact N-body term (closed_forms.py's T for every triple): their ratio is the
#     pair-local form's error, independent of ε.
import numpy as np
from yh import World as Adopted
from yh_grav import World, Afun, Cfun
from closed_forms import T_closed, A, C, B

rng = np.random.default_rng(5)


def fd(fun, z, eps=1e-6):
    out = np.zeros_like(z)
    for i in np.ndindex(z.shape):
        zp = z.copy(); zm = z.copy(); zp[i] += eps; zm[i] -= eps
        out[i] = (fun(zp) - fun(zm)) / (2 * eps)
    return out


def rel(a, b):
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-12)


print('1. closed forms against finite differences of H')
worst = dict(v=0, f=0, m=0)
for trial in range(18):
    n = rng.integers(2, 6)
    m = rng.uniform(0.05, 3, n)
    spread = [0.6, 3, 12][trial % 3]
    x = rng.normal(0, spread, (n, 2))
    P = rng.normal(0, 0.5, (n, 2)) * m[:, None]
    higgs = trial % 2 == 1; gg = [14.0, 1.0][(trial // 3) % 2]
    w = World(m, g=gg, mu0=0.15, base=m * rng.uniform(0.6, 1.6, n), higgs=higgs, gravity=True, split=trial % 6 != 5,
              kappa=None if trial % 4 == 3 else 3.0)
    st = w.state(x, P)
    if st['Phi'].max() > 1.5: continue
    H = lambda xx, PP, mm=None: w.H(xx, PP, mm)
    ev = rel(w.velocity(x, P), fd(lambda PP: H(x, PP), P))
    ef = rel(w.force(x, P), -fd(lambda xx: H(xx, P), x))
    em = rel(w.dHdm(x, P), fd(lambda mm: H(x, P, mm), m))
    print(f'  g={gg:4} n={n} spread={spread:4} higgs={int(higgs)} split={int(w.split)} κ={w.kappa}  max Y={st["Y"].max():6.2f} max Z={st["Z"].max():5.2f} '
          f'max Φ={st["Phi"].max():.2f}  err v {ev:.1e}  f {ef:.1e}  ∂H/∂m {em:.1e}')
    worst['v'] = max(worst['v'], ev); worst['f'] = max(worst['f'], ef); worst['m'] = max(worst['m'], em)
print('  worst relative errors:', {k: f'{v:.1e}' for k, v in worst.items()})

print('\n2. the O(G g) content: masses ε²·m, positions fixed (outside contact), g = 3, μ = 0.4, no Higgs')
n = 4; m0 = rng.uniform(0.5, 1.5, n); x = np.array([[0, 0], [3.1, 0.4], [1.2, 2.6], [-2.4, 1.9]], float)
P = np.zeros((n, 2)); g, mu = 3.0, 0.4
for e in (0.2, 0.1, 0.05):
    m = e * e * m0
    Hg = World(m, g=g, mu0=mu, gravity=True).H(x, P); Ha = Adopted(m, g=g, mu0=mu, gravity=True).H(x, P)
    # pair-local O(Gg) form and the exact N-body term, point kernel (outside contact)
    D = np.linalg.norm(x[:, None] - x[None], axis=2)
    Phi = np.array([sum(m[b] / D[a, b] for b in range(n) if b != a) for a in range(n)])
    Z = np.array([sum(g * m[b] * mu * np.exp(-mu * D[a, b]) for b in range(n) if b != a) for a in range(n)])
    Phit = np.array([sum(m[b] * (1 - np.exp(-3 * mu * D[a, b])) / D[a, b] for b in range(n) if b != a) for a in range(n)])
    local = 0.5 * (m * Z * Phit).sum(); point = 0.5 * (m * Z * Phi).sum(); exact = 0.0
    for a in range(n):
        for b in range(a + 1, n):
            r = D[a, b]; xx = mu * r; w2 = g * m[a] * m[b] * (m[a] + m[b]) / r**2
            local += w2 * (Afun(xx)[0] + Cfun(xx, 3.0)[0]); point += w2 * (Afun(xx)[0] + Cfun(xx, None)[0])
            exact += w2 * B(xx)
            for c in range(n):
                if c in (a, b): continue
                exact += 2 * g * mu**2 * m[a] * m[b] * m[c] * T_closed(D[c, a] + D[c, b], r, mu)
    print(f'  ε = {e:5}: (H_grav − H_adopted)/pair-local(κ=3) = {(Hg - Ha) / local:.6f}   '
          f'pair-local/exact: κ=3 {local / exact:.5f}, point form {point / exact:.5f}')
