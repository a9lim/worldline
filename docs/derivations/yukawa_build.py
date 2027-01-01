"""§12, As built: the reaction as yukawa-react.wgsl runs it for prescribed bodies, in f64.

Each body keeps a coarse history, a sample each unit of the world-line clock, 256 deep; its own
reaction is the local term in reduced order, with the driven dw/dt the curve's (prescribed.wgsl
writes it into the body's force) and its jerk by differencing across a substep, and the tail over the ring (tapered over its older half, the
trapezoid's endpoint weights) less the same sums over uniform motion at the present velocity, whose
exact values are known; the cloud's momentum term differences X = m(ϕ_R − ½gmμ) across a substep.
The partners act at dipole order, each through its ρ = m[ȧ/(3γ) − μa/(2γ) − μ²∫J₂(μτ)/τ²(Δx − vτ)dτ]
from the last substep, faded between 1/μ and 2/μ. A prescribed body's reaction is booked, not
applied, as the GPU books it for the agent.

Checks (the GPU oracle page's 'prescribed circles' case takes its numbers from here):
  1. one body on a circle at v = 0.05, Ω = 0.5, 0.2 and 0.1 (the fundamental below the gap): its
     pions' rate against the exact own balance (yukawa_delayed.py's exact_power), to the step's
     error at 1/32;
  2. an equal pair opposite each other on one circle at v = 0.2, Ω = 0.5, whose odd harmonics
     cancel: the build's total, printed against the bodies' own (what they'd radiate alone) and the
     exact coherent rate. The partners' dipole-order fields cancel the own reactions' dipole order,
     the first harmonic's leading part; the first harmonic's higher orders stay, and the
     quadrupole's coherence, which doubles the second harmonic here, is left out.

Run from docs/: python3 derivations/yukawa_build.py (about a minute).
"""
import os
import numpy as np
from scipy.special import jv

# yukawa_delayed.py's definitions, above the rule that starts its checks
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yukawa_delayed.py')).read()
_ns = {}
exec(_src.split('# ════')[0], _ns)
circle, exact_power, taper = _ns['circle'], _ns['exact_power'], _ns['taper']

g, mu = 1.0, 0.15
RING, H = 256, 1.0
ok = True


def check(name, got, want, tol):
    global ok
    good = abs(got - want) < tol
    ok &= good
    print(f"  {name}: {got:.5f} vs {want:.5f}  ({got - want:+.1e}) {'ok' if good else 'FAIL'}")


def Fz(z):
    z = np.maximum(z, 0.0); s = np.sqrt(z); x = mu * s
    return np.where(x > 1e-3, jv(1, np.maximum(x, 1e-30)) / np.maximum(s, 1e-30), mu * (0.5 - x**2 / 16))


def Fpz(z):
    z = np.maximum(z, 0.0); x = mu * np.sqrt(z)
    return -0.5 * mu**3 * np.where(x > 1e-3, jv(2, np.maximum(x, 1e-30)) / np.maximum(x, 1e-30)**2, 1 / 8 - x**2 / 96)


def J2t2(s):
    x = mu * s
    return np.where(x > 1e-3, jv(2, np.maximum(x, 1e-30)) / np.maximum(s, 1e-30)**2, mu**2 * (1 / 8 - x**2 / 96))


def gamma(w):
    return np.sqrt(1 + w @ w)


class Body:
    def __init__(self, m, curve):
        self.m, self.curve = m, curve
        self.x, self.w, _ = curve(0.0)
        self.hist = []                       # newest last: (t, x, 1/γ)
        self.wdot = None
        self.X = None
        self.rho = np.zeros(2)
        self.acc = 0.0
        self.next_sample = None


def own(b, t):
    """ϕ_R, ∇ϕ_R and the partners' integral from now and the ring, each less the same quadrature
    over uniform motion at the present velocity (exactly g m μ, 0 and v/2): exact in uniform motion.
    Past the oldest sample the history is uniform motion at the oldest interval's velocity."""
    ig = 1 / gamma(b.w); v = b.w * ig
    hist = b.hist[::-1]
    if len(hist) < RING:
        if len(hist) >= 2:
            (t0, x0, _), (t1, x1, _) = hist[-1], hist[-2]
            vo = (x1 - x0) / (t1 - t0)
        elif hist:
            t0, x0, _ = hist[-1]; vo = v
        else:
            t0, x0 = t, b.x.copy(); vo = v
        k = 1
        while len(hist) < RING:
            tt = t0 - k * H
            hist.append((tt, x0 + vo * (tt - t0), np.sqrt(max(1 - vo @ vo, 1e-12)))); k += 1
    ts = np.array([t] + [e[0] for e in hist])
    xs = np.array([b.x] + [e[1] for e in hist])
    igs = np.array([ig] + [e[2] for e in hist])
    age = t - ts
    d = np.diff(age)
    wt = np.empty_like(age)
    wt[0], wt[-1], wt[1:-1] = d[0] / 2, d[-1] / 2, (d[1:] + d[:-1]) / 2
    wt *= taper(age, RING * H)
    dx = b.x[None, :] - xs
    dxu = age[:, None] * v[None, :]
    s2, s2u = age**2 - (dx**2).sum(1), age**2 * (1 - v @ v)
    c = g * b.m * mu
    phi = c * (1.0 + np.sum(wt * (igs * Fz(s2) - ig * Fz(s2u))))
    grad = -2 * c * (np.sum((wt * igs * Fpz(s2))[:, None] * dx, axis=0) - np.sum((wt * ig * Fpz(s2u))[:, None] * dxu, axis=0))
    I = v / 2 + np.sum((wt * J2t2(age))[:, None] * (dx - dxu), axis=0)
    return phi, grad, I


def run(bodies, dt, T, t_meas):
    """The pions' rate of each body over [t_meas, T], by a fit to its accumulator."""
    t, rec = 0.0, []
    while t < T:
        t_new = t + dt
        Fc = [np.zeros(2) for _ in bodies]
        for i, a in enumerate(bodies):
            for j, c in enumerate(bodies):
                if i != j:
                    s = np.clip(np.linalg.norm(a.x - c.x) * mu - 1, 0, 1)
                    Fc[i] += g * a.m * (1 - s * s * (3 - 2 * s)) * c.rho
        for i, b in enumerate(bodies):
            b.x, b.w, wd = b.curve(t_new)
            jerk = (wd - b.wdot) / dt if b.wdot is not None else np.zeros(2)
            gam = gamma(b.w); v = b.w / gam; vw = v @ wd
            Floc = (g * b.m**2 / 3) * (vw * wd + gam * jerk - gam**2 * (wd @ wd - vw**2) * v)
            phi, grad, I = own(b, t_new)
            X = b.m * (phi - 0.5 * g * b.m * mu)
            dX = 0.0 if b.X is None else (X - b.X) / dt
            b.X = X
            Fown = Floc - (b.m / gam) * grad - dX * b.w + Fc[i] - X * wd
            b.acc -= (v @ Fown) * dt
            b.rho = b.m * (jerk / (3 * gam) - mu / 2 * wd / gam - mu**2 * (I - v / 2))
            b.wdot = wd
        t = t_new
        for b in bodies:
            if b.next_sample is None or t >= b.next_sample:
                b.hist.append((t, b.x.copy(), 1 / gamma(b.w)))
                if len(b.hist) > RING:
                    b.hist.pop(0)
                b.next_sample = np.floor(t) + 1
        rec.append((t, [b.acc for b in bodies]))
    ts = np.array([r[0] for r in rec]); accs = np.array([r[1] for r in rec])
    sel = ts >= t_meas
    return [np.polyfit(ts[sel], accs[sel, k], 1)[0] for k in range(len(bodies))]


def on_circle(r, Om, ph):
    def curve(t):
        v = r * Om; gm = 1 / np.sqrt(1 - v * v); a = ph + Om * t
        return (np.array([r * np.cos(a), r * np.sin(a)]), gm * v * np.array([-np.sin(a), np.cos(a)]),
                -gm * v * Om * np.array([np.cos(a), np.sin(a)]))
    return curve


dt, t_meas = 1 / 32, 260.0
massless = lambda v, Om: (1 / 3) * (v * Om)**2 / (1 - v * v)**2

print("1. One body on a circle at v = 0.05: the pions' rate over the massless one, against the exact")
print("   own balance, to the step's error at 1/32")
for Om in (0.5, 0.2, 0.1):
    v = 0.05; r = v / Om; period = 2 * np.pi / Om
    T = t_meas + period * max(2, int(np.ceil(25 / period)))
    P = run([Body(1.0, on_circle(r, Om, 0.0))], dt, T, t_meas)[0]
    exact = -exact_power([circle(1.0, r, Om)], Om)[:, 0, 0].sum()
    check(f"Ω = {Om}", P / massless(v, Om), exact / massless(v, Om), 5e-3)

print("2. An equal pair opposite each other at v = 0.2, Ω = 0.5, over one body's massless rate")
v, Om = 0.2, 0.5
r = v / Om; period = 2 * np.pi / Om
T = t_meas + period * max(2, int(np.ceil(25 / period)))
P = run([Body(1.0, on_circle(r, Om, 0.0)), Body(1.0, on_circle(r, Om, np.pi))], dt, T, t_meas)
ex = -exact_power([circle(1.0, r, Om), circle(1.0, r, Om, np.pi)], Om)
alone = ex[:, 0, 0].sum() + ex[:, 1, 1].sum()
print(f"  the build (dipole-order partners): {sum(P) / massless(v, Om):.4f} "
      f"({P[0] / massless(v, Om):.4f} a body); alone {alone / massless(v, Om):.4f}; "
      f"exact coherent {ex.sum() / massless(v, Om):.4f}")
by_n = ex.sum((1, 2)) / massless(v, Om)
print(f"  the exact coherent rate by harmonic: n = 1 {by_n[1]:.4f}, n = 2 {by_n[2]:.4f}, n = 3 {by_n[3]:.4f}")

print("all ok" if ok else "SOME FAILED")
