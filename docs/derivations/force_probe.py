# Force-level error of the per-body far form (P: ½Σ m Z Φ with C̃ in the pairs) and of the κ = 3
# smoothing (S3: Φ̃ = Σ m_c (1 − e^{−3μ r})/r, C̃₃ = C − (x/2)e^{−x}(1 − e^{−3x})), against the exact
# bulk term (two-body B and every triple's T), point kernel, μ = 0.15, per g. Forces by central
# differences of each energy; errors relative to the RMS exact bulk force and to the RMS seagull force.
import numpy as np
from closed_forms import T_closed, B
from yh_grav import Afun, Cfun

mu = 0.15; EG = np.euler_gamma


def energies(X, m):
    N = len(m); D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(N) * 1e9
    Phi = (m[None] / D).sum(1); Phit = (m[None] * (1 - np.exp(-3 * mu * D)) / D).sum(1)
    Z = (m[None] * mu * np.exp(-mu * D)).sum(1)
    sea = ex = 0.0; P = 0.5 * (m * Z * Phi).sum(); S = 0.5 * (m * Z * Phit).sum()
    for a in range(N):
        for b in range(a + 1, N):
            R = D[a, b]; x = mu * R; w2 = m[a] * m[b] * (m[a] + m[b]) / R**2
            sea += m[a] * m[b] * np.exp(-x) / R * (Phi[a] + Phi[b] - m[b] / R - m[a] / R) + w2 * np.exp(-x)
            ex += w2 * B(x)
            At = Afun(x)[0]; Ct = Cfun(x)[0]
            P += w2 * (At + Ct)
            S += w2 * (At + Ct + 0.5 * x * np.exp(-x) * np.exp(-3 * x))
            for c in range(N):
                if c in (a, b): continue
                ex += 2 * mu**2 * m[a] * m[b] * m[c] * T_closed(D[c, a] + D[c, b], R, mu)
    return np.array([sea, ex, P, S])


rng = np.random.default_rng(3)
for N, rad in ((12, 8.0), (20, 12.0)):
    X = []
    while len(X) < N:
        th = rng.uniform(0, 2 * np.pi); rr = rad * np.sqrt(rng.uniform(0, 1))
        p = np.array([rr * np.cos(th), rr * np.sin(th)])
        if all(np.hypot(*(p - q)) > 2.0 for q in X): X.append(p)
    X = np.array(X); m = rng.uniform(0.3, 2.0, N)
    F = np.zeros((4, N, 2)); h = 1e-4
    for i in range(N):
        for k in range(2):
            Xp = X.copy(); Xm = X.copy(); Xp[i, k] += h; Xm[i, k] -= h
            F[:, i, k] = -(energies(Xp, m) - energies(Xm, m)) / (2 * h)
    E = energies(X, m)
    rms = lambda f: np.sqrt((f**2).sum(1).mean())
    print(f'N = {N}, disk {rad}: energy P/exact {E[2] / E[1]:.3f}  S3/exact {E[3] / E[1]:.3f}  exact/seagull {E[1] / E[0]:.3f}')
    for name, j in (('P', 2), ('S3', 3)):
        d = F[j] - F[1]
        print(f'   {name:3s} force error: RMS {rms(d) / rms(F[1]):.3f} of the bulk force, {rms(d) / rms(F[0]):.3f} of the seagull force;'
              f' worst body {np.sqrt((d**2).sum(1)).max() / rms(F[1]):.2f} of the bulk RMS')
