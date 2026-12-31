# §9, the test-body limit. A light body (m → 0) in the static field of a fixed source
# of mass 0.15 under CTW's linear coupling, whose exact Lagrangian is −m(1 − Y)√(1 − v²),
# H = √(m²(1 − Y)² + p²), Y = g·0.15·e^{−μr}/r. Against it: DERIVATIONS.md §9's single-body limit
# √(M² + p²) − M + m − mY with M = m/(1 + Y), and CTW's (65) at one body, √(m² + p²) − mY + Yp²/2m.
# The orbit is the binary's (apoapsis 24, Kepler e = 0.5), so the speed at periapsis is near 0.6.
import numpy as np, torch
from scipy.integrate import solve_ivp
torch.set_default_dtype(torch.float64)
g, mu, Ms, m = 14.0, 0.02, 0.15, 1.0
ra, e = 24.0, 0.5; a = ra / (1 + e); vap = np.sqrt(g * Ms * (1 - e) / (a * (1 + e)))

def Y(x): r = torch.sqrt(x @ x); return g * Ms * torch.exp(-mu * r) / r
H = {
    'exact (linear theory)': lambda x, p: torch.sqrt((m * (1 - Y(x)))**2 + p @ p),
    '§9, F = 1/(1+Y)': lambda x, p: torch.sqrt((m / (1 + Y(x)))**2 + p @ p) - m / (1 + Y(x)) + m - m * Y(x),
    '§9 with F = 1 − Y': lambda x, p: torch.sqrt((m * (1 - Y(x)))**2 + p @ p) - m * (1 - Y(x)) + m - m * Y(x),
    '§9, F = 1/(1+Y+Y²)': lambda x, p: torch.sqrt((m / (1 + Y(x) + Y(x)**2))**2 + p @ p) - m / (1 + Y(x) + Y(x)**2) + m - m * Y(x),
    'CTW (65), one body': lambda x, p: torch.sqrt(m * m + p @ p) - m * Y(x) + Y(x) * (p @ p) / (2 * m),
}
def rates(Hf):
    def f(t, y):
        z = torch.tensor(y, requires_grad=True); Hv = Hf(z[:2], z[2:]); (gr,) = torch.autograd.grad(Hv, z)
        gr = gr.numpy(); return np.concatenate([gr[2:], -gr[:2]])
    return f
for name, Hf in H.items():
    # p with ẋ = (0, vap) at apoapsis
    p = vap * m
    for _ in range(60):
        z = torch.tensor([ra, 0.0, 0.0, p], requires_grad=True); (gr,) = torch.autograd.grad(Hf(z[:2], z[2:]), z)
        p -= (gr[3].item() - vap) * m * 0.9
    sol = solve_ivp(rates(Hf), (0, 2000), [ra, 0, 0, p], method='DOP853', rtol=1e-12, atol=1e-13, dense_output=True)
    ts = np.linspace(0, 2000, 200001); X = sol.sol(ts)
    r = np.hypot(X[0], X[1]); idx = [i for i in range(1, len(r) - 1) if r[i] < r[i - 1] and r[i] <= r[i + 1]]
    ang = np.unwrap([np.arctan2(X[1, i], X[0, i]) for i in idx])
    vmax = max(np.hypot(*rates(Hf)(0, sol.sol(ts[i]))[:2]) for i in idx[:1])
    print(f'{name:28s} periapsis {r[idx[0]]:.4f}  speed there {vmax:.4f}  advance/orbit {np.degrees(np.mean(np.diff(ang))):+8.3f}°')
