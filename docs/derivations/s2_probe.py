# Probe: per-body forms of the three-body share in sizes.py's crowds (spacing ≥ 2; μ = argv, default 0.15),
# energy error against the exact T. P is the point trapezoid ½Σ m Z Φ; S_κ replaces each 1/r_c· by
# (1 − e^{−κμ̄r})/r, which needs a second potential Φ̃ per pair's μ̄ (κ = 1 was pair_local.py's S).
import numpy as np
from closed_forms import T_closed
import sys; mu = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15; print('μ =', mu); rng = np.random.default_rng(11); kap = (1.0, 2.0, 3.0, 4.0)
for N, rad in ((10, 8.0), (30, 12.0), (30, 25.0), (60, 20.0)):
    out = []
    for trial in range(4):
        X = []
        while len(X) < N:
            th = rng.uniform(0, 2 * np.pi); rr = rad * np.sqrt(rng.uniform(0, 1))
            p = np.array([rr * np.cos(th), rr * np.sin(th)])
            if all(np.hypot(*(p - q)) > 2.0 for q in X): X.append(p)
        X = np.array(X); D = np.linalg.norm(X[:, None] - X[None], axis=2) + np.eye(N) * 1e9
        m = rng.uniform(0.3, 2.0, N); ex = 0.0; P = 0.0; S = np.zeros(len(kap))
        for a in range(N):
            for b in range(a + 1, N):
                R = D[a, b]
                if mu * R >= 6: continue
                e = np.exp(-mu * R) / (2 * mu)
                for c in range(N):
                    if c in (a, b): continue
                    w = 2 * mu**2 * m[a] * m[b] * m[c]; r1, r2 = D[c, a], D[c, b]
                    ex += w * T_closed(r1 + r2, R, mu)
                    P += w * e * 0.5 * (1 / r1 + 1 / r2)
                    for i, k in enumerate(kap):
                        S[i] += w * e * 0.5 * ((1 - np.exp(-k * mu * r1)) / r1 + (1 - np.exp(-k * mu * r2)) / r2)
        out.append([(P - ex) / ex] + list((S - ex) / ex))
    o = np.median(np.array(out), 0)
    print(f'N = {N:2}, disk {rad:4}: three-body error  P {o[0]:+.3f}   ' + '   '.join(f'S{k:g} {v:+.3f}' for k, v in zip(kap, o[1:])))
