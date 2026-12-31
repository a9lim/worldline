# DERIVATIONS.md §9. The eccentric Yukawa binary (g = 14, masses 0.1 and
# 0.05, μ = 0.02, apoapsis 24, Kepler e = 0.5 for g(m₁ + m₂), so periapsis 8 and a relative
# speed there near 0.6) under three dynamics:
#   A  today's: Newtonian Yukawa plus scalar Breit order-reduced (shared-breit.wgsl, ported term
#      for term), w = γv, booked with the Lagrangian's energy (compute-stats.wgsl);
#   B  the Hamiltonian of DERIVATIONS.md §9 (yh.py), w = P/m canonical, booked as H;
#   C  CTW's Hamiltonian, eq. (65) with exact kinetics, for comparison of the orbits.
# Each runs by DOP853 at tight tolerance (the flow's own conservation) and by fixed steps of
# 1/8 and 1/32: A by the sim's leapfrog, B by Störmer–Verlet for general H (implicit, symplectic)
# and by an explicit kick–midpoint-drift like the sim's. The swing is (max − min)/peak |V| over
# the run. Also: the periapsis advance per orbit, as a coarse comparison of the orbits.
import numpy as np, torch
from scipy.integrate import solve_ivp
from yh import World, F_hinge, F_pade, G_bare, G_smooth, G_F2

torch.set_default_dtype(torch.float64)
g, mu = 14.0, 0.02
m = np.array([0.1, 0.05])
ra, e = 24.0, 0.5
GM = g * m.sum(); a = ra / (1 + e)
vrel = np.sqrt(GM * (1 - e) / (a * (1 + e)))
x0 = np.array([[-ra * m[1] / m.sum(), 0.0], [ra * m[0] / m.sum(), 0.0]])
v0 = np.array([[0.0, -vrel * m[1] / m.sum()], [0.0, vrel * m[0] / m.sum()]])
T_kep = 2 * np.pi * np.sqrt(a**3 / GM)
peakV = g * m[0] * m[1] * np.exp(-mu * 8) / 8


# ---------- A: order-reduced scalar Breit (outside contact: K = 1/r) ----------
def breit_force(xo, xs, vo, vs, mo, ms):
    r = xs - xo; rl = np.hypot(*r); K = 1 / rl; g3 = K**3
    ky = np.array([K * np.exp(-mu * rl), g3 * (1 + mu * rl) * np.exp(-mu * rl)])
    f = r * g * mo * ms * ky[1]
    invRSq = rl * g3; rho = rl; muR = mu * rho; expMuR = np.exp(-muR)
    n = r / rl; aa = n @ vo; b = n @ vs; alpha = 1 + muR
    beta = 0.5 * g * mo * ms * expMuR * invRSq
    D = alpha**2 + alpha + 1; mb = ms
    f0 = 2 * alpha * beta * (mb / ms)
    Hh = rho * f0 * (2 / mo + (1 - alpha) / mb)
    f += beta * (n * (-alpha * (vo @ vo) - D * b * b + Hh) + 2 * alpha * ((aa - b) * vo + b * vs))
    return f


def A_rates(x, w):
    v = w / np.sqrt(1 + (w**2).sum(1))[:, None]
    dw = np.array([breit_force(x[0], x[1], v[0], v[1], m[0], m[1]) / m[0],
                   breit_force(x[1], x[0], v[1], v[0], m[1], m[0]) / m[1]])
    return v, dw


def A_energy(x, w):
    v = w / np.sqrt(1 + (w**2).sum(1))[:, None]
    r = x[1] - x[0]; rl = np.hypot(*r); Ky = np.exp(-mu * rl) / rl; g3y = (1 + mu * rl) * np.exp(-mu * rl) / rl**3
    E = (m * np.sqrt(1 + (w**2).sum(1))).sum() - g * m[0] * m[1] * Ky
    E += 0.5 * g * m[0] * m[1] * (Ky * (-(v[0] @ v[0]) - (v[1] @ v[1]) + v[0] @ v[1]) - g3y * (r @ v[0]) * (r @ v[1]))
    return E


# ---------- B: §9's H ----------
W = World(m, g=g, mu0=mu)                 # DERIVATIONS.md §9's choice: F hinge, G smooth
B_H = lambda x, P: W.H(x, P)
B_vel = lambda x, P: W.velocity(x, P)
B_force = lambda x, P: W.force(x, P)
VARIANTS = [('F = 1/(1+Y), ν = mF²', dict(F=F_pade, G=G_F2(F_pade))), ('F hinge, ν = mF²', dict(G=G_F2(F_hinge))),
            ('F hinge, ν = m (bare)', dict(G=G_bare))]


# ---------- C: CTW (65) with exact kinetics, by autograd ----------
def C_Ht(z):
    x = z[:4].reshape(2, 2); P = z[4:].reshape(2, 2); mm = torch.tensor(m)
    r = x[0] - x[1]; rl = torch.sqrt(r @ r); Ky = torch.exp(-mu * rl) / rl; g3y = (1 + mu * rl) * torch.exp(-mu * rl) / rl**3
    Y = g * mm.flip(0) * Ky
    E = torch.sqrt(mm**2 + (P**2).sum(1)).sum() - g * mm[0] * mm[1] * Ky
    E = E + (Y * (P**2).sum(1) / (2 * mm)).sum()
    E = E - 0.5 * g * (Ky * (P[0] @ P[1]) - g3y * (r @ P[0]) * (r @ P[1]))
    return E


def C_grad(x, P):
    z = torch.tensor(np.concatenate([x.ravel(), P.ravel()]), requires_grad=True)
    Hv = C_Ht(z); (gr,) = torch.autograd.grad(Hv, z); Hv = Hv.detach()
    gr = gr.numpy(); return float(Hv), gr[4:].reshape(2, 2), -gr[:4].reshape(2, 2)




def run_dop(rates, y0, T):
    sol = solve_ivp(lambda t, y: rates(y), (0, T), y0, method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True)
    return sol


def swing(E):
    return (E.max() - E.min()) / peakV


def periapsides(ts, xs):
    r = np.hypot(*(xs[:, 0] - xs[:, 1]).T)
    idx = [i for i in range(1, len(r) - 1) if r[i] < r[i - 1] and r[i] <= r[i + 1]]
    out = []
    for i in idx:    # parabolic refine of the angle at the minimum
        rel = xs[i, 0] - xs[i, 1]; out.append((ts[i], np.arctan2(rel[1], rel[0]), r[i]))
    return out


def report(name, ts, xs, E):
    pa = periapsides(ts, xs)
    adv = [np.degrees((pa[k + 1][1] - pa[k][1] + np.pi) % (2 * np.pi) - np.pi) for k in range(len(pa) - 1)]
    print(f'  {name:34s} swing {swing(E) * 100:9.2e}% of peak |V|   periapsis {pa[0][2] if pa else float("nan"):.3f}'
          f'   advance/orbit {np.mean(adv) if adv else float("nan"):+.3f}°')


if __name__ == '__main__':
    Tn = 2.2 * T_kep
    print(f'binary: relative speed at apoapsis {vrel:.4f}, Kepler period {T_kep:.1f}, peak |V| {peakV:.5f}')
    # A
    w0 = v0 / np.sqrt(1 - (v0**2).sum(1))[:, None]
    def A_y(y):
        x = y[:4].reshape(2, 2); w = y[4:].reshape(2, 2); v, dw = A_rates(x, w)
        return np.concatenate([v.ravel(), dw.ravel()])
    sol = run_dop(A_y, np.concatenate([x0.ravel(), w0.ravel()]), Tn)
    ts = np.linspace(0, Tn, 20000); Y = sol.sol(ts).T
    xs = Y[:, :4].reshape(-1, 2, 2); E = np.array([A_energy(Y[i, :4].reshape(2, 2), Y[i, 4:].reshape(2, 2)) for i in range(len(ts))])
    print('A  today\'s order-reduced Breit')
    report('DOP853 rtol 1e-12', ts, xs, E)
    for spu in (8, 32):
        dt = 1 / spu; x = x0.copy(); w = w0.copy(); _, dw = A_rates(x, w)
        whalf = w - 0.5 * dt * dw          # leapfrog start: w half a step behind
        Es, Xs, tt = [], [], []
        nsteps = int(Tn * spu)
        for k in range(nsteps):
            wpred = whalf + 0.5 * dt * dw  # w at the force's time, predicted by the last kick
            _, dw = A_rates(x, wpred)
            Es.append(A_energy(x, whalf + 0.5 * dt * dw)); Xs.append(x.copy()); tt.append(k * dt)
            whalf = whalf + dt * dw
            x = x + dt * (whalf / np.sqrt(1 + (whalf**2).sum(1))[:, None])
        report(f'leapfrog, {spu} substeps/unit', np.array(tt), np.array(Xs), np.array(Es))

    # B
    P0 = W.m[:, None] * w0                 # start: canonical P with ẋ = v0
    for _ in range(100):
        P0 = P0 - (B_vel(x0, P0) - v0) * (W.m * 1.0)[:, None] * 0.8
    print('B  DERIVATIONS.md §9\'s H (F hinge, G smooth)   (ẋ − v0 at start', f'{np.abs(B_vel(x0, P0) - v0).max():.1e})')
    def B_y(y):
        x = y[:4].reshape(2, 2); P = y[4:].reshape(2, 2)
        return np.concatenate([B_vel(x, P).ravel(), B_force(x, P).ravel()])
    sol = run_dop(B_y, np.concatenate([x0.ravel(), P0.ravel()]), Tn)
    ts = np.linspace(0, Tn, 20000); Yb = sol.sol(ts).T
    xs = Yb[:, :4].reshape(-1, 2, 2); E = np.array([B_H(Yb[i, :4].reshape(2, 2), Yb[i, 4:].reshape(2, 2)) for i in range(len(ts))])
    report('DOP853 rtol 1e-12', ts, xs, E)
    for spu in (8, 32):
        dt = 1 / spu; x = x0.copy(); P = P0.copy(); Es, Xs, tt = [], [], []
        for k in range(int(Tn * spu)):
            Es.append(B_H(x, P)); Xs.append(x.copy()); tt.append(k * dt)
            # Störmer–Verlet for general H: P½ = P − h/2 F(x, P½); x' = x + h/2 [ẋ(x, P½) + ẋ(x', P½)]; P' = P½ − ...
            Ph = P.copy()
            for _ in range(30):
                Pn = P + 0.5 * dt * B_force(x, Ph)
                if np.abs(Pn - Ph).max() < 1e-15: Ph = Pn; break
                Ph = Pn
            v1 = B_vel(x, Ph); xn = x + dt * v1
            for _ in range(30):
                xx = x + 0.5 * dt * (v1 + B_vel(xn, Ph))
                if np.abs(xx - xn).max() < 1e-15: xn = xx; break
                xn = xx
            x = xn; P = Ph + 0.5 * dt * B_force(x, Ph)
        report(f'Störmer–Verlet, {spu} substeps/unit', np.array(tt), np.array(Xs), np.array(Es))
    for spu in (8, 32):
        # the sim's shape: kick with P predicted half a kick ahead, drift at the midpoint
        dt = 1 / spu; x = x0.copy(); F = B_force(x0, P0); Ph = P0 - 0.5 * dt * F; Es, Xs, tt = [], [], []
        for k in range(int(Tn * spu)):
            F = B_force(x, Ph + 0.5 * dt * F)
            Es.append(B_H(x, Ph + 0.5 * dt * F)); Xs.append(x.copy()); tt.append(k * dt)
            Ph = Ph + dt * F
            xm = x + 0.5 * dt * B_vel(x, Ph)
            x = x + dt * B_vel(xm, Ph)
        report(f'explicit kick–midpoint, {spu}/unit', np.array(tt), np.array(Xs), np.array(Es))

    for name, kw in VARIANTS:
        Wv = World(m, g=g, mu0=mu, **kw); P0v = W.m[:, None] * w0
        for _ in range(100):
            P0v = P0v - (Wv.velocity(x0, P0v) - v0) * W.m[:, None] * 0.8
        def V_y(y, Wv=Wv):
            x = y[:4].reshape(2, 2); P = y[4:].reshape(2, 2)
            return np.concatenate([Wv.velocity(x, P).ravel(), Wv.force(x, P).ravel()])
        sol = run_dop(V_y, np.concatenate([x0.ravel(), P0v.ravel()]), Tn)
        Yv = sol.sol(ts).T; xs = Yv[:, :4].reshape(-1, 2, 2)
        E = np.array([Wv.H(Yv[i, :4].reshape(2, 2), Yv[i, 4:].reshape(2, 2)) for i in range(len(ts))])
        report('variant ' + name, ts, xs, E)

    # C
    P0c = W.m[:, None] * w0
    for _ in range(100):
        P0c = P0c - (C_grad(x0, P0c)[1] - v0) * W.m[:, None] * 0.8
    def C_y(y):
        x = y[:4].reshape(2, 2); P = y[4:].reshape(2, 2); _, v, f = C_grad(x, P)
        return np.concatenate([v.ravel(), f.ravel()])
    sol = run_dop(C_y, np.concatenate([x0.ravel(), P0c.ravel()]), Tn)
    ts = np.linspace(0, Tn, 20000); Yc = sol.sol(ts).T
    xs = Yc[:, :4].reshape(-1, 2, 2); E = np.array([C_grad(Yc[i, :4].reshape(2, 2), Yc[i, 4:].reshape(2, 2))[0] for i in range(len(ts))])
    print('C  CTW (65), exact kinetics')
    report('DOP853 rtol 1e-12', ts, xs, E)
