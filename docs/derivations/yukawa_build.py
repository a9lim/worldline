"""§12, As built: the reaction as yukawa-react.wgsl runs it for prescribed bodies, in f64.

Each body keeps a coarse history, a sample each unit of the world-line clock, 256 deep; its own
reaction is the local term in reduced order, with the driven dw/dt the curve's (prescribed.wgsl
writes it into the body's force) and its jerk by differencing across a substep, and the tail over
the ring (tapered over its older half, the trapezoid's endpoint weights) less the same sums over
uniform motion at the present velocity, whose exact values are known; the cloud's momentum term
differences X = m(ϕ_R − ½gmμ) across a substep.

Each body takes its nearest four partners within 2/μ by their full delayed fields, less the near
zone H holds: Δϕ = (LC − LC_U) + (ϕ_B − ϕ_near) + gμ(T − T_U), the light cone at the partner's
delayed point (here its exact curve, on the GPU its world line) less uniform motion's at its present
velocity, the boosted Yukawa of that uniform motion less the near zone at the present velocity and
acceleration, and the tail over the partner's ring less uniform motion's, each integral from its own
cone. The force is −(m/γ)∇(WΔϕ) − d(mWΔϕ w)/dt, its momentum term differencing each partner's
WΔϕ across a substep; the weight W is the window w(R), 1 to 1/μ and 0 at 2/μ, times the full
fields' share against contact, 1 from H's pair support r_a + r_b out (where the pair's kernel is the
point form) and 0 from half of it in; the rest of the weight stays at dipole order (the partner's
ρ = m[ȧ/(3γ) − μa/(2γ) − μ²∫J₂(μτ)/τ²(Δx − vτ)dτ] from the last substep), as do the partners past
the nearest four. A prescribed body's reaction is booked, not applied, as the GPU books it for the
agent.

Checks (the GPU oracle page's 'prescribed circles' case takes its numbers from here):
  1. one body on a circle at v = 0.05, Ω = 0.5, 0.2 and 0.1 (the fundamental below the gap): its
     pions' rate against the exact own balance (yukawa_delayed.py's exact_power), to the step's
     error at 1/32;
  2. an equal pair opposite each other on one circle at v = 0.2, Ω = 0.25, m = 0.5 (1.6 apart,
     just outside H's contact), whose odd harmonics cancel: the total against the exact coherent
     rate, with what the bodies radiate alone and what dipole-order partners gave printed beside
     it;
  3. an unequal pair, m = 0.5 and 0.3, the heavier at v = 0.06 on Ω = 0.1 (1.6 apart), whose
     fundamental is below the gap and which radiates through its second harmonic: the partners'
     tails cancel the bodies' own truncated ones, so the total holds to the exact coherent rate
     though the bodies' own rates alone don't.

Run from docs/: python3 derivations/yukawa_build.py (about three minutes).
"""
import os
import numpy as np
from scipy.special import jv
from scipy.optimize import brentq

# yukawa_delayed.py's definitions, above the rule that starts its checks
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'yukawa_delayed.py')).read()
_ns = {}
exec(_src.split('# ════')[0], _ns)
circle, exact_power, taper = _ns['circle'], _ns['exact_power'], _ns['taper']

g, mu = 1.0, 0.15
RING, H = 256, 1.0
FULL = 4          # partners by their full fields (config.js YUKAWA_FULL_PARTNERS)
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
        self.memory = {}                     # partner → its WΔϕ at the last substep


def history(b, t):
    """Ages, x_now − z and √(1 − v²) at the ring's nodes, the present first; past the oldest sample
    uniform motion at the oldest interval's velocity."""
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
    return t - ts, b.x[None, :] - xs, igs, v, ig


def own(b, t):
    """ϕ_R, ∇ϕ_R and the partners' integral from now and the ring, each less the same quadrature
    over uniform motion at the present velocity (exactly g m μ, 0 and v/2): exact in uniform motion."""
    age, dx, igs, v, ig = history(b, t)
    d = np.diff(age)
    wt = np.empty_like(age)
    wt[0], wt[-1], wt[1:-1] = d[0] / 2, d[-1] / 2, (d[1:] + d[:-1]) / 2
    wt *= taper(age, RING * H)
    dxu = age[:, None] * v[None, :]
    s2, s2u = age**2 - (dx**2).sum(1), age**2 * (1 - v @ v)
    c = g * b.m * mu
    phi = c * (1.0 + np.sum(wt * (igs * Fz(s2) - ig * Fz(s2u))))
    grad = -2 * c * (np.sum((wt * igs * Fpz(s2))[:, None] * dx, axis=0) - np.sum((wt * ig * Fpz(s2u))[:, None] * dxu, axis=0))
    I = v / 2 + np.sum((wt * J2t2(age))[:, None] * (dx - dxu), axis=0)
    return phi, grad, I


def from_cone(age, Dl, s, tau0, s0, Rv0):
    """The tail's ∫ s F(σ²) and its gradient's −2∫ s F′(σ²)(x − z) from the cone at τ₀ back over the
    nodes older than it, by the trapezoid, tapered."""
    sel = age > tau0
    a_ = np.concatenate([[tau0], age[sel]])
    Ds = np.concatenate([Rv0[None, :], Dl[sel]])
    ss = np.concatenate([[s0], s[sel]])
    s2 = a_**2 - (Ds**2).sum(1)
    s2[0] = 0.0
    tp = taper(a_, RING * H)
    d = np.diff(a_)
    wt = np.zeros_like(a_); wt[:-1] += d / 2; wt[1:] += d / 2
    return np.sum(wt * tp * ss * Fz(s2)), np.sum((wt * tp * ss * -2 * Fpz(s2))[:, None] * Ds, axis=0)


def light_cone(m, Rv, v, a):
    """−g m√(1 − v²)/(κR) at a delayed point Rv = x − z, and its gradient in x."""
    R = np.hypot(*Rv); n = Rv / R; f = np.sqrt(1 - v @ v); kap = 1 - n @ v; kR = kap * R
    grad = -g * m * ((v @ a) * n / (kap * f) / kR - f * (n * (1 - v @ v + Rv @ a) / kap - v) / kR**2)
    return -g * m * f / kR, grad, n, kap, f


def near_zone(m, D, v, a):
    """ϕ_near = −g m[√(1 − v²)e^{−μr}/r − ∂t²(e^{−μr}/(2μ))] of a source at present velocity v and
    acceleration a (yukawa_delayed.py's phi_near with a), and its gradient."""
    r = np.hypot(*D); n = D / r; s = np.sqrt(1 - v @ v); E = np.exp(-mu * r)
    q, p, v2 = D @ v, D @ a, v @ v
    P = -s / r + 0.5 * mu * q * q / r**2 - 0.5 * v2 / r + 0.5 * q * q / r**3 + 0.5 * p / r
    dP = (s * n / r**2 + mu * (q * v / r**2 - q * q * n / r**3) + 0.5 * v2 * n / r**2
          + q * v / r**3 - 1.5 * q * q * n / r**4 + 0.5 * (a / r - p * n / r**2))
    return g * m * E * P, g * m * E * (dP - mu * P * n)


def boosted(m, D, v):
    """Uniform motion's whole field, −g m e^{−μr′}/r′ with r′ the rest-frame distance, and its gradient."""
    gm2 = 1 / (1 - v @ v); rp = np.sqrt(D @ D + gm2 * (v @ D)**2); E = np.exp(-mu * rp)
    return -g * m * E / rp, g * m * E * (1 + mu * rp) / rp**2 * (D + gm2 * (v @ D) * v) / rp


def partner(a, b, t):
    """Δϕ at a from b and its gradient, the decomposition in the docstring."""
    D = a.x - b.x
    age, dx, s, vb, igb = history(b, t)
    tau_r = brentq(lambda tau: tau - np.hypot(*(a.x - b.curve(t - tau)[0])), 1e-9, 50.0, xtol=1e-15, rtol=1e-15)
    zr, wr, wdr = b.curve(t - tau_r)
    gr = gamma(wr); vr = wr / gr
    Rv = a.x - zr
    pL, gL, nL, kL, fL = light_cone(b.m, Rv, vr, (wdr - vr * (vr @ wdr)) / gr)
    Ta, Ga = from_cone(age, D[None, :] + dx, s, tau_r, fL, Rv)
    q = D @ vb; v2 = vb @ vb
    tau_u = (q + np.sqrt(q * q + (1 - v2) * (D @ D))) / (1 - v2)
    RvU = D + vb * tau_u
    pLU, gLU, nU, kU, fU = light_cone(b.m, RvU, vb, np.zeros(2))
    Tu, Gu = from_cone(age, D[None, :] + age[:, None] * vb[None, :], np.full_like(age, igb), tau_u, fU, RvU)
    pB, gB = boosted(b.m, D, vb)
    _, wb, wdb = b.curve(t)
    pN, gN = near_zone(b.m, D, vb, (wdb - vb * (vb @ wdb)) * igb)
    c = g * b.m * mu
    phi = (pL - pLU) + (pB - pN) + c * (Ta - Tu)
    grad = (gL - gLU) + (gB - gN) + c * ((Ga - fL * (mu / 2) * nL / kL) - (Gu - fU * (mu / 2) * nU / kU))
    return phi, grad


def contact_share(R, h):
    """The full fields' share of the weight and its slope in R: 1 from H's pair support h = r_a + r_b
    out, where the pair's kernel is the point form, 0 from h/2 in, a smoothstep between
    (yukawa-react.wgsl contactShare)."""
    s = np.clip((R - 0.5 * h) / (0.5 * h), 0, 1)
    return s * s * (3 - 2 * s), 12 * s * (1 - s) / h


def window(R):
    """w(R): 1 to 1/μ, a smoothstep to 0 at 2/μ; and its slope."""
    sw = np.clip(R * mu - 1, 0, 1)
    return 1 - sw * sw * (3 - 2 * sw), (-6 * sw * (1 - sw) * mu if 0 < sw < 1 else 0.0)


def run(bodies, dt, T, t_meas, full=True):
    """The pions' rate of each body over [t_meas, T], by a fit to its accumulator."""
    t, rec = 0.0, []
    while t < T:
        t_new = t + dt
        for b in bodies:
            b.x, b.w, b.wd = b.curve(t_new)
        Fc = [np.zeros(2) for _ in bodies]
        for i, a in enumerate(bodies):
            ga = gamma(a.w)
            near = sorted((np.hypot(*(a.x - c.x)), j) for j, c in enumerate(bodies) if j != i)
            near = [(R, j) for R, j in near if R < 2 / mu][:FULL] if full else []
            memory, a.memory, phiW, phiDot = a.memory, {}, 0.0, 0.0
            for j, c in enumerate(bodies):
                if j == i: continue
                R = np.hypot(*(a.x - c.x))
                w, dw = window(R)
                k, dk = contact_share(R, np.cbrt(a.m) + np.cbrt(c.m)) if any(j == jj for _, jj in near) else (0.0, 0.0)
                Fc[i] += g * a.m * w * (1 - k) * c.rho
                if k > 0:
                    dp, gd = partner(a, c, t_new)
                    W, gW = w * k, (dw * k + w * dk) * (a.x - c.x) / R
                    Fc[i] -= (a.m / ga) * (W * gd + dp * gW)
                    phiW += W * dp
                    a.memory[j] = W * dp
                    if j in memory: phiDot += (W * dp - memory[j]) / dt
            Fc[i] -= a.m * (phiW * a.wd + phiDot * a.w)
        for i, b in enumerate(bodies):
            wd = b.wd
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

print("2. An equal pair opposite each other at v = 0.2, Ω = 0.25, m = 0.5, over one body's massless rate")
v, Om, m = 0.2, 0.25, 0.5
r = v / Om; period = 2 * np.pi / Om
T = t_meas + period * max(2, int(np.ceil(25 / period)))
pair = lambda: [Body(m, on_circle(r, Om, 0.0)), Body(m, on_circle(r, Om, np.pi))]
P = run(pair(), dt, T, t_meas)
Pd = run(pair(), dt, T, t_meas, full=False)
ex = -exact_power([circle(m, r, Om), circle(m, r, Om, np.pi)], Om)
unit = m * m * massless(v, Om)
alone = (ex[:, 0, 0].sum() + ex[:, 1, 1].sum()) / unit
check("the build's total, against the exact coherent rate", sum(P) / unit, ex.sum() / unit, 2e-3)
by_n = ex.sum((1, 2)) / unit
print(f"  alone {alone:.4f}; dipole-order partners {sum(Pd) / unit:.4f}; the exact coherent rate by harmonic: "
      f"n = 1 {by_n[1]:.4f}, n = 2 {by_n[2]:.4f}, n = 3 {by_n[3]:.4f}")

print("3. An unequal pair, m = 0.5 and 0.3, the heavier at v = 0.06 on Ω = 0.1, over the exact coherent rate")
m1, m2, v, Om = 0.5, 0.3, 0.06, 0.1
r1 = v / Om; r2 = r1 * m1 / m2; period = 2 * np.pi / Om
T = t_meas + period * max(2, int(np.ceil(25 / period)))
P = run([Body(m1, on_circle(r1, Om, 0.0)), Body(m2, on_circle(r2, Om, np.pi))], dt, T, t_meas)
ex = -exact_power([circle(m1, r1, Om), circle(m2, r2, Om, np.pi)], Om)
check("the build's total", sum(P) / ex.sum(), 1.0, 1e-2)
own_ex = [ex[:, 0, 0].sum(), ex[:, 1, 1].sum()]
print(f"  the coherent rate by harmonic: n = 1 {ex[1].sum() / ex.sum():.4f}, n = 2 {ex[2].sum() / ex.sum():.4f}; "
      f"the bodies alone {sum(own_ex) / ex.sum():.4f} of it")
unit = m1 * m1 * massless(v, Om)
print(f"  over the heavier's massless rate: the build's {sum(P) / unit:.5f}, the exact {ex.sum() / unit:.5f}")

print("all ok" if ok else "SOME FAILED")
