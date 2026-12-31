# The term's size at the sim's values (μ₀ = 0.15; everything at O(G g) is linear in g, so per g).
# 1. An equal pair of mass 1 (support h = 2) on the compact kernel, x = μρ, ρ = 1/K:
#    seagull Σ m_aΦ_aY_a = g m m (m + m) K K_Y; the two-body bulk g m m (m + m) K² B(x);
#    and per unit background potential Φ̄ of the rest, the far shares: seagull 2|V| = 2 g m m K_Y,
#    bulk μρ|V| (ratio μρ/2).
# 2. Crowds at the sim's scale: N bodies of 0.3–2 in a disk, spacing ≥ 2, point kernel: the seagull,
#    the exact bulk (two-body B and every triple's T) and the pair-local form, per g.
import numpy as np
from yh import kernel
from closed_forms import B, T_closed
from yh_grav import Afun, Cfun

mu = 0.15
print('1. equal pair of 1 (h = 2), μ = 0.15, per g')
print('    r     ρ      x=μρ   seagull    bulk(2-body)  bulk/seagull   far: bulk/seagull = x/2')
for r in (0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0):
    K = kernel(max(r, 1e-9), 2.0)[0]; rho = 1 / K; x = mu * rho
    sea = 2 * K * K * np.exp(-x); blk = 2 * K * K * B(x)
    print(f'  {r:5.1f}  {rho:5.2f}  {x:6.3f}  {sea:9.3e}  {blk:+11.3e}   {blk / sea:+8.3f}       {x / 2:.3f}')

rng = np.random.default_rng(11)
print('\n2. crowds, μ = 0.15, per g (point kernel, spacing ≥ 2)')
for N, rad in ((10, 8.0), (30, 12.0), (30, 25.0), (60, 20.0)):
    out = []
    for trial in range(4):
        X = []
        while len(X) < N:                       # random sequential placement, spacing ≥ 2
            th = rng.uniform(0, 2 * np.pi); rr = rad * np.sqrt(rng.uniform(0, 1))
            p = np.array([rr * np.cos(th), rr * np.sin(th)])
            if all(np.hypot(*(p - q)) > 2.0 for q in X): X.append(p)
        X = np.array(X); Dm = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(N) * 1e9
        m = rng.uniform(0.3, 2.0, N)
        sea = two = three = loc = 0.0
        Phi = np.array([sum(m[b] / Dm[a, b] for b in range(N) if b != a) for a in range(N)])
        Z = np.array([sum(m[b] * mu * np.exp(-mu * Dm[a, b]) for b in range(N) if b != a and mu * Dm[a, b] < 6) for a in range(N)])
        loc = 0.5 * (m * Z * Phi).sum()
        for a in range(N):
            for b in range(a + 1, N):
                R = Dm[a, b]; x = mu * R
                if x >= 6: continue
                sea += m[a] * m[b] * (m[a] + m[b]) * np.exp(-x) / R**2
                two += m[a] * m[b] * (m[a] + m[b]) * B(x) / R**2
                loc += m[a] * m[b] * (m[a] + m[b]) * (Afun(x)[0] + Cfun(x)[0]) / R**2
                for c in range(N):
                    if c in (a, b): continue
                    sea += m[a] * m[b] * m[c] * np.exp(-x) / R * (1 / Dm[c, a] + 1 / Dm[c, b])
                    three += 2 * mu**2 * m[a] * m[b] * m[c] * T_closed(Dm[c, a] + Dm[c, b], R, mu)
        ex = two + three
        out.append((ex / sea, three / ex, (loc - ex) / ex))
    o = np.array(out)
    print(f'  N = {N:2}, disk {rad:4}: bulk/seagull {np.median(o[:, 0]):.2f} [{o[:, 0].min():.2f}, {o[:, 0].max():.2f}]'
          f'   three-body share {np.median(o[:, 1]):.2f}   pair-local error {np.median(o[:, 2]):+.3f} [{o[:, 2].min():+.3f}, {o[:, 2].max():+.3f}]')
