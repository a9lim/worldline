"""§12: Yukawa's delayed field, its column and the pions' gap.

The scalar of the sim's Yukawa (LITERATURE §11): a body couples as L = −m(1 + ϕ)√(1 − v²), and
(∂t² − ∇² + μ²)ϕ = −4πg Σ m√(1 − v²)δ³, so a static body's field is −g m e^{−μr}/r and a pair's
energy −g m₁m₂ e^{−μr}/r. The delayed field of a world line z(τ) is ϕ = −g m ∫dτ G(x − z(τ)), with
the massive Green's function G = δ(t − R)/R − μθ(t − R)J₁(μσ)/σ, σ² = t² − R²: a light-cone part,
the scalar Liénard–Wiechert potential −g m/(γκR), and a tail inside the cone, g m μ∫dτ F(σ²) with
F(z) = J₁(μ√z)/√z.

Checks, each against an independent route:
  1. the tail sums to e^{−μR}/R for a static source, and to the boosted Yukawa for uniform motion;
  2. G's transform is e^{ikR}/R, k = √(ω² − μ²): it dissipates above the gap and not below;
  3. the gradient and time derivative the build would use (the light cone's closed forms, the
     tail's integrals and boundary terms) against finite differences on a circular world line;
  4. the power identity of the column's force (sympy), and Δϕ = ϕ_delayed − ϕ_near in uniform
     motion against its v⁴ terms;
  5. a body's own regular field: gmμ in uniform motion, with no force; its inertia at low
     frequency, ½gm²μ; an adiabatic boost, which radiates nothing once the momentum term
     subtracts ½gmμ and gains ½gm²μ(γ − 1) if it subtracts gmμ;
  6. on circles, the energy the field takes from a binary, the exact frequency-domain balance
     −2g Σₙ ωₙ ∫∫ Re[ρₙ*ρₙ′] sin(kₙR)/R, against each body's own reaction (the massless local
     term plus its own tail) and the partners' delayed fields (the column's work); by harmonic,
     the coherent total against the bodies' own. The partners' whole delayed field enters: H's
     near-zone share does no work over a period;
  7. the same on a non-circular periodic binary, where speed and γ change: the work of the full
     force −(m/γ)∇ϕ − d(mϕγv)/dt, whose average is ⟨−(m/γ)v·∇ϕ⟩ + ⟨mϕγ v·a⟩;
  8. the dipole order: the self force's closed form and its gapped power (1/3)gm²a²(k/ω)³, and
     the R² coefficient of G against −ik³/6;
  9. the tail on a finite history, sampled as a ring would be: its error against the history's
     length and spacing, above, near and below the gap, on circles and the non-circular path;
 10. for scale (printed, not asserted): Yukawa-bound circles at g = 1, and how long each rate
     takes to radiate their kinetic energy.

Run from docs/: python3 derivations/yukawa_delayed.py (under a minute).
"""
import numpy as np
import mpmath as mp
import sympy as sp
from numpy.polynomial.legendre import leggauss
from scipy.special import jv, erf
from scipy.optimize import brentq
from scipy.integrate import quad

g, mu = 1.0, 0.15
GX, GW = leggauss(16)
ok = True


def check(name, got, want, tol, scale=None):
    global ok
    err = abs(got - want) / (scale if scale is not None else max(abs(want), 1e-300))
    good = err < tol
    ok &= good
    print(f"  {name}: {got:.10g} vs {want:.10g}  ({err:.1e}) {'ok' if good else 'FAIL'}")


# ─── the kernel ───

def F(z):
    """J₁(μ√z)/√z for z = σ² ≥ 0, entire in z."""
    z = np.maximum(np.asarray(z, float), 0.0)
    s = np.sqrt(z)
    x = mu * s
    out = np.empty_like(z)
    big = x > 1e-3
    out[big] = jv(1, x[big]) / s[big]
    xs = x[~big]
    out[~big] = mu * (0.5 - xs**2 / 16 + xs**4 / 384)
    return out


def Fp(z):
    """dF/dz = −μJ₂(μ√z)/(2z), finite on the cone: −μ³/16 at z = 0."""
    z = np.maximum(np.asarray(z, float), 0.0)
    x = mu * np.sqrt(z)
    out = np.empty_like(z)
    big = x > 1e-3
    out[big] = jv(2, x[big]) / x[big]**2
    xs = x[~big]
    out[~big] = 1 / 8 - xs**2 / 96 + xs**4 / 3072
    return -0.5 * mu**3 * out


def nodes(a, b, width=0.25):
    """Composite Gauss–Legendre nodes and weights on [a, b]."""
    n = max(1, int(np.ceil((b - a) / width)))
    edges = np.linspace(a, b, n + 1)
    mid, half = (edges[1:] + edges[:-1]) / 2, (edges[1:] - edges[:-1]) / 2
    return (mid[:, None] + half[:, None] * GX).ravel(), (half[:, None] * GW).ravel()


def taper(age, T, frac=0.5):
    """1 to age T(1 − frac), then a raised cosine to 0 at T: a history's end without its ringing."""
    x = np.clip((age - T * (1 - frac)) / (T * frac), 0, 1)
    return 0.5 * (1 + np.cos(np.pi * x))


# ─── world lines ───

class Path:
    """A prescribed world line: x(t), v(t), a(t) on arrays of lab times, each (2, n)."""

    def __init__(self, m, x, v, a):
        self.m, self.x, self.v, self.a = m, x, v, a

    def inv_gamma(self, t):
        return np.sqrt(1 - (self.v(t)**2).sum(0))

    def at(self, t):
        t = np.array([t])
        return self.x(t)[:, 0], self.v(t)[:, 0], self.a(t)[:, 0]


def circle(m, r, Om, ph=0.0):
    c = lambda t: np.cos(Om * np.asarray(t, float) + ph)
    s = lambda t: np.sin(Om * np.asarray(t, float) + ph)
    return Path(m, lambda t: r * np.array([c(t), s(t)]),
                lambda t: r * Om * np.array([-s(t), c(t)]),
                lambda t: -r * Om**2 * np.array([c(t), s(t)]))


def uniform(m, u):
    u = np.array(u, float)[:, None]
    t_ = lambda t: np.asarray(t, float)[None, :]
    return Path(m, lambda t: u * t_(t), lambda t: u + 0 * t_(t), lambda t: 0 * u * t_(t))


def figure(m, A, B, C, Om, k=1.0):
    """k·(A cos θ + C cos 2θ, B sin θ), θ = Ωt: a periodic path whose speed and γ change."""
    th = lambda t: Om * np.asarray(t, float)
    return Path(m, lambda t: k * np.array([A * np.cos(th(t)) + C * np.cos(2 * th(t)), B * np.sin(th(t))]),
                lambda t: k * Om * np.array([-A * np.sin(th(t)) - 2 * C * np.sin(2 * th(t)), B * np.cos(th(t))]),
                lambda t: -k * Om**2 * np.array([A * np.cos(th(t)) + 4 * C * np.cos(2 * th(t)), B * np.sin(th(t))]))


# ─── a source's field at x, t ───

def t_ret(p, x, t):
    f = lambda tr: t - tr - np.hypot(*(x - p.at(tr)[0]))
    lo = t - 1.0
    while f(lo) < 0:
        lo = t - 2 * (t - lo)
    return brentq(f, lo, t, xtol=1e-15, rtol=1e-15)


def light_cone(p, x, t):
    """ϕ = −g m√(1 − v²)/(κR) at the delayed point, its gradient and its ∂t, in closed form."""
    tr = t_ret(p, x, t)
    z, v, a = p.at(tr)
    Rv = x - z
    R = np.hypot(*Rv)
    n = Rv / R
    f = np.sqrt(1 - v @ v)
    kap = 1 - n @ v
    kR = kap * R
    phi = -g * p.m * f / kR
    # ∇t_r = −n/κ, ∂t t_r = 1/κ; ∇(κR) = n(1 − v² + R·a)/κ − v, ∂t(κR) = (v² − n·v − R·a)/κ
    grad = -g * p.m * ((v @ a) * n / (kap * f) / kR - f * (n * (1 - v @ v + Rv @ a) / kap - v) / kR**2)
    dt = -g * p.m * (-(v @ a) / (kap * f) / kR - f * ((v @ v - n @ v - Rv @ a) / kap) / kR**2)
    return phi, grad, dt


def tail(p, x, t, T, t_end=None, width=0.25):
    """g m μ ∫dτ F(σ²) over the source's past inside the cone, its gradient and ∂t: the integrals of
    ∂F and the cone's boundary term γ⁻¹F(0)∇t_r. The history runs back T from t_end (default t),
    tapered, so it stays put while a finite difference moves x or t."""
    t_end = t if t_end is None else t_end
    tr = t_ret(p, x, t)
    tt, w = nodes(t_end - T, tr, width)
    w = w * taper(t_end - tt, T) * p.inv_gamma(tt)
    d = x[:, None] - p.x(tt)
    s2 = (t - tt)**2 - (d**2).sum(0)
    phi = np.sum(w * F(s2))
    grad = np.sum(w * Fp(s2) * (-2) * d, axis=1)
    dt = np.sum(w * Fp(s2) * 2 * (t - tt))
    z, v, _ = p.at(tr)
    n = (x - z) / np.hypot(*(x - z))
    kap = 1 - n @ v
    edge = np.sqrt(1 - v @ v) * mu / 2
    c = g * p.m * mu
    return c * phi, c * (grad - edge * n / kap), c * (dt + edge / kap)


def own_tail(p, t, T, width=0.25):
    """A body's own tail at itself: finite, and its gradient and ∂t with the cone's boundary term
    averaged over directions in the body's rest frame, where ⟨∂_α τ_r⟩ = −u_α, i.e. (γ, −γv)."""
    x, v, _ = p.at(t)
    tt, w = nodes(t - T, t, width)
    w = w * taper(t - tt, T) * p.inv_gamma(tt)
    d = x[:, None] - p.x(tt)
    s2 = (t - tt)**2 - (d**2).sum(0)
    gam = 1 / np.sqrt(1 - v @ v)
    c = g * p.m * mu
    return (c * np.sum(w * F(s2)),
            c * (np.sum(w * Fp(s2) * (-2) * d, axis=1) - gam * v * mu / 2),
            c * (np.sum(w * Fp(s2) * 2 * (t - tt)) + gam * mu / 2))


def local_power(p, t):
    """The massless local reaction's power, averaged: −(1/3)g m² a·a with a the four-acceleration
    (its Schott term ∝ ȧ⁰ is a total derivative)."""
    _, v, a = p.at(t)
    gam2 = 1 / (1 - v @ v)
    return -(g * p.m**2 / 3) * gam2**2 * (a @ a + gam2 * (v @ a)**2)


# ─── the exact balance ───

def exact_power(paths, Om, period_pts=384, nmax=40):
    """⟨power on matter⟩ by harmonic and pair (a, b), for paths of period 2π/Ω:
    −2g ωₙ (1/P²)∫∫dt dt′ m_aγ_a⁻¹(t) m_bγ_b⁻¹(t′) cos ωₙ(t − t′) sin(kₙR)/R, R = |z_a(t) − z_b(t′)|."""
    ts = np.linspace(0, 2 * np.pi / Om, period_pts, endpoint=False)
    X = [p.x(ts) for p in paths]
    W = [p.m * p.inv_gamma(ts) for p in paths]
    out = np.zeros((nmax + 1, len(paths), len(paths)))
    dT = ts[:, None] - ts[None, :]
    for i in range(len(paths)):
        for j in range(len(paths)):
            R = np.hypot(X[i][0][:, None] - X[j][0][None, :], X[i][1][:, None] - X[j][1][None, :])
            ww = W[i][:, None] * W[j][None, :]
            for n in range(1, nmax + 1):
                w = n * Om
                if w <= mu:
                    continue
                k = np.sqrt(w * w - mu * mu)
                S = np.where(R > 1e-12, np.sin(k * R) / np.maximum(R, 1e-300), k)
                out[n, i, j] = -2 * g * w * np.mean(ww * np.cos(w * dT) * S)
    return out


# ════════════════════════════════════════════════════════════════════════════════

print("1. The tail sums to Yukawa")
mp.mp.dps = 20
for R in (0.5, 3.0, 12.0):
    I = mp.quadosc(lambda s: mp.besselj(1, mu * s) / mp.sqrt(s * s + R * R), [0, mp.inf],
                   zeros=lambda n: mp.besseljzero(1, n) / mu)
    check(f"static, R = {R}: 1/R − μ∫J₁(μs)/√(s² + R²)", float(1 / R - mu * I), np.exp(-mu * R) / R, 1e-12)
for u, X in (((0.3, 0.0), (2.0, 1.5)), ((0.0, 0.6), (-1.0, 3.0))):
    p = uniform(1.0, u)
    x = np.array(X)
    got = light_cone(p, x, 0.0)[0] + tail(p, x, 0.0, T=8000.0, width=0.5)[0]
    gam = 1 / np.sqrt(1 - u[0]**2 - u[1]**2)
    V = np.array(u) / np.hypot(*u)
    Rp = np.sqrt(gam**2 * (x @ V)**2 + x @ x - (x @ V)**2)      # rest-frame distance at equal lab time
    check(f"uniform, v = {u}: against −g e^(−μr′)/r′", got, -g * np.exp(-mu * Rp) / Rp, 1e-8)

print("2. The transform of G: e^{ikR}/R")
R = 2.0
for w in (0.3, 0.1):
    part = lambda fn: quad(lambda s: fn(w * np.sqrt(s * s + R * R)) * jv(1, mu * s) / np.sqrt(s * s + R * R),
                           0, 3000, limit=20000)[0]
    G = np.exp(1j * w * R) / R - mu * (part(np.cos) + 1j * part(np.sin))
    k = np.sqrt(w * w - mu * mu + 0j)
    want = np.exp(1j * k * R) / R
    check(f"ω = {w}, Re", G.real, want.real, 2e-3, scale=abs(want))
    check(f"ω = {w}, Im" + ("" if w > mu else " (none below the gap)"), G.imag, want.imag, 2e-3, scale=abs(want))

print("3. The field's derivatives against finite differences, on a circle")
p = circle(1.0, 1.2, 0.35, 0.4)
x, h = np.array([3.0, -1.7]), 1e-4
for name, fn in (("light cone", lambda y, s: light_cone(p, y, s)),
                 ("tail", lambda y, s: tail(p, y, s, 400.0, t_end=0.0))):
    _, gr, dt = fn(x, 0.0)
    fd = [(fn(x + h * e, 0.0)[0] - fn(x - h * e, 0.0)[0]) / (2 * h) for e in np.eye(2)]
    fdt = (fn(x, h)[0] - fn(x, -h)[0]) / (2 * h)
    scale = np.hypot(*fd)
    check(f"{name} ∂x", gr[0], fd[0], 1e-6, scale)
    check(f"{name} ∂y", gr[1], fd[1], 1e-6, scale)
    check(f"{name} ∂t", dt, fdt, 1e-6, scale)

print("4. The column's force")
print("  v·δF = −m d(γΔϕ)/dt + (m/γ)∂tΔϕ (sympy)")
t = sp.symbols('t')
m_ = sp.symbols('m', positive=True)
xs, ys, vx, vy = [sp.Function(n)(t) for n in ('x', 'y', 'vx', 'vy')]
Dp = sp.Function('D')(xs, ys, t)
gam = 1 / sp.sqrt(1 - vx**2 - vy**2)
ddt = lambda e: sp.diff(e, t).subs({sp.Derivative(xs, t): vx, sp.Derivative(ys, t): vy})
Dx, Dy = sp.diff(Dp, xs), sp.diff(Dp, ys)
Dt = ddt(Dp) - vx * Dx - vy * Dy                     # ∂t at fixed x
dF = [-m_ / gam * Dx - m_ * ddt(Dp * gam * vx), -m_ / gam * Dy - m_ * ddt(Dp * gam * vy)]
resid = sp.simplify(vx * dF[0] + vy * dF[1] - (-m_ * ddt(gam * Dp) + m_ / gam * Dt))
print(f"  residual: {resid}  {'ok' if resid == 0 else 'FAIL'}")
ok &= resid == 0


def phi_near(v, X):
    """−g m[√(1 − v²)e^{−μr}/r − ∂t²(e^{−μr}/(2μ))] of a unit source moving uniformly at v through the
    origin, at x = X and t = 0, ∂t at fixed x: ∂t r = −n·v, ∂t²r = (v² − (n·v)²)/r."""
    r = np.hypot(*X)
    n = X / r
    nv = n @ v
    d2f = (mu / 2) * np.exp(-mu * r) * nv**2 - 0.5 * np.exp(-mu * r) * (v @ v - nv**2) / r
    return -g * (np.sqrt(1 - v @ v) * np.exp(-mu * r) / r - d2f)


def phi_exact(v, X):
    """The boosted Yukawa, −g e^{−μr′}/r′ with r′ the rest-frame distance."""
    vh = v / np.hypot(*v)
    gam = 1 / np.sqrt(1 - v @ v)
    rp = np.sqrt(X @ X + (gam**2 - 1) * (X @ vh)**2)
    return -g * np.exp(-mu * rp) / rp


print("  Δϕ in uniform motion, past ϕ_near's O(v²): transverse −(1/8)gmv⁴e^(−μb)/b, along the")
print("  motion (1/8)gmμ(1 − μR)v⁴e^(−μR), each to O(v⁶)")
for b in (0.5, 4.0):
    v = np.array([0.02, 0.0])
    check(f"transverse, b = {b}", phi_exact(v, np.array([0.0, b])) - phi_near(v, np.array([0.0, b])),
          -g * v[0]**4 * np.exp(-mu * b) / (8 * b), 2e-3)
    check(f"along, R = {b}", phi_exact(v, np.array([b, 0.0])) - phi_near(v, np.array([b, 0.0])),
          g * mu * (1 - mu * b) * v[0]**4 * np.exp(-mu * b) / 8, 2e-3)

print("5. A body's own regular field and the mass it renormalizes")
for u in ((0.0, 0.0), (0.5, 0.2)):
    phiR, gR, dtR = own_tail(uniform(1.0, u), 0.0, 8000.0, width=0.5)
    check(f"uniform, v = {u}: ϕ_R against gmμ", phiR, g * mu, 1e-8)
    check(f"uniform, v = {u}: |∇ϕ_R| + |∂tϕ_R| (no force)", np.hypot(*gR) + abs(dtR), 0.0, 1e-8, scale=g * mu**2)
# slow motion, Ω ≪ μ: the tail's force is inertial, +½gm²μ d(γv)/dt
for v in (0.001, 0.3, 0.6):
    q = circle(1.0, v / 0.005, 0.005)
    _, gR, _ = own_tail(q, 0.0, 3000.0, width=1.0)
    _, vv, a = q.at(0.0)
    gam_ = 1 / np.sqrt(1 - vv @ vv)
    check(f"slow circle, v = {v}: −(m/γ)∇ϕ_R along a, over gm²μγ|a|",
          -(q.m / gam_) * gR @ a / (a @ a) / (g * q.m**2 * mu * gam_), 0.5, 2e-3)
# so the momentum term subtracts ½gmμ: m(1 + ϕ_R)γv less the tail's inertia is (m + ½gm²μ)γv, the
# physical mass of LITERATURE §13. An adiabatic boost 0 → 0.5 (ramp 100 ≫ 1/μ) radiates nothing:
vf, tau = 0.5, 100.0
boost = Path(1.0, lambda t: np.array([vf / 2 * (np.asarray(t, float) * (1 + erf(np.asarray(t, float) / tau))
                                                + tau / np.sqrt(np.pi) * np.exp(-(np.asarray(t, float) / tau)**2)),
                                      0 * np.asarray(t, float)]),
             lambda t: np.array([vf / 2 * (1 + erf(np.asarray(t, float) / tau)), 0 * np.asarray(t, float)]),
             lambda t: np.array([vf * np.exp(-(np.asarray(t, float) / tau)**2) / (np.sqrt(np.pi) * tau),
                                 0 * np.asarray(t, float)]))
ts = np.linspace(-500, 500, 801)
dts = ts[1] - ts[0]
rows = []
for t0 in ts:
    phiR, gR, _ = own_tail(boost, t0, 1500.0, width=1.0)
    _, vv, a = boost.at(t0)
    rows.append((phiR, gR, vv, a, 1 / np.sqrt(1 - vv @ vv), local_power(boost, t0)))
scale = 0.5 * g * mu * (1 / np.sqrt(1 - vf**2) - 1)
for C, lab in ((0.5, "½gmμ"), (1.0, "gmμ")):
    # ∫v·F dt, F = local − (m/γ)∇ϕ_R − d(Xv)/dt with X = m(ϕ_R − C)γ, and ∫v·d(Xv)/dt = [Xv²] − ∫X v·a
    X = np.array([boost.m * (r[0] - C * g * boost.m * mu) * r[4] for r in rows])
    W = (sum(-(boost.m / r[4]) * r[2] @ r[1] + r[5] for r in rows) * dts
         - (X[-1] * rows[-1][2] @ rows[-1][2] - X[0] * rows[0][2] @ rows[0][2])
         + sum(X[i] * rows[i][2] @ rows[i][3] for i in range(len(rows))) * dts)
    want = 0.0 if C == 0.5 else scale
    check(f"adiabatic boost, subtracting {lab}: the own force's work, over ½gm²μ(γ − 1)", W / scale, want / scale,
          1e-5, scale=1.0)
print(f"  (the local term alone: {sum(r[5] for r in rows) * dts / scale:+.3f} of it, which the tail cancels)")

print("6. Circles: the field's take from a binary, against the exact balance")
T6 = 4000.0
for label, v, Om in (("v = 0.05, Ω = 0.5 (above the gap)", 0.05, 0.5),
                     ("v = 0.2, Ω = 0.5", 0.2, 0.5),
                     ("v = 0.05, Ω = 0.2 (above, near it)", 0.05, 0.2),
                     ("v = 0.05, Ω = 0.1 (the fundamental below it)", 0.05, 0.1)):
    m1, m2 = 1.0, 0.6                       # Σ m x = 0: m₁r₁ = m₂r₂
    r1 = v / Om
    A, B = circle(m1, r1, Om), circle(m2, r1 * m1 / m2, Om, np.pi)
    ex = exact_power([A, B], Om)
    print(f" {label}")
    own, own_dt, cross, cross_dt = [], [], [], 0.0
    for q, s in ((A, B), (B, A)):
        xq, vq, _ = q.at(0.0)
        _, gR, dtR = own_tail(q, 0.0, T6)
        f = q.m * q.inv_gamma(np.array([0.0]))[0]
        own.append(local_power(q, 0.0) - f * vq @ gR)
        own_dt.append(local_power(q, 0.0) + f * dtR)
        _, g1, d1 = light_cone(s, xq, 0.0)
        _, g2, d2 = tail(s, xq, 0.0, T6)
        cross.append(-f * vq @ (g1 + g2))
        cross_dt += f * (d1 + d2)
    E = ex.sum(0)
    check("body 1's own", own[0], E[0, 0], 1e-5)
    check("body 2's own", own[1], E[1, 1], 1e-5)
    check("the partners' (the column's work)", sum(cross), E[0, 1] + E[1, 0], 1e-5)
    # the ∂t form's far tail is position-independent and falls as s^(−3/2), the gradient's as
    # s^(−5/2), so on the same history it is the less accurate, most visibly below the gap
    print(f"  the ∂t form on the same history: own {own_dt[0] / E[0, 0] - 1:+.1e}, "
          f"partners' {cross_dt / (E[0, 1] + E[1, 0]) - 1:+.1e}")
    coh = ex.sum((1, 2))
    byown = ex[:, 0, 0] + ex[:, 1, 1]
    rows = [f"n = {n}: {coh[n] / byown[n]:.3f}" for n in (1, 2, 3) if byown[n] != 0]
    print(f"  coherent over own, by harmonic: {', '.join(rows)}; all: {coh.sum() / byown.sum():.3e}")
    print(f"  each body's own plus its partner's work on it, over its own: "
          f"{(own[0] + cross[0]) / own[0]:.3e}, {(own[1] + cross[1]) / own[1]:.3e}")

print("7. A non-circular binary: speed and γ change along the path")
T7 = 3000.0
for label, Om, k in (("Ω = 0.5", 0.5, 1.0), ("Ω = 0.12, the fundamental below the gap", 0.12, 0.6)):
    m1, m2 = 1.0, 0.6
    A = figure(m1, 0.16, 0.1, 0.04, Om, k)
    B = figure(m2, 0.16, 0.1, 0.04, Om, -k * m1 / m2)
    exn = exact_power([A, B], Om)
    ex = exn.sum(0)
    ts = np.linspace(0, 2 * np.pi / Om, 24, endpoint=False)
    own, cross = np.zeros(2), 0.0
    work = lambda q, t0, phi, grad: (-(q.m * q.inv_gamma(np.array([t0]))[0]) * q.at(t0)[1] @ grad
                                     + q.m * phi * (q.at(t0)[1] @ q.at(t0)[2]) / q.inv_gamma(np.array([t0]))[0])
    for t0 in ts:
        for i, (q, s) in enumerate(((A, B), (B, A))):
            xq = q.at(t0)[0]
            phiR, gR, _ = own_tail(q, t0, T7, width=0.5)
            own[i] += local_power(q, t0) + work(q, t0, phiR - 0.5 * g * q.m * mu, gR)
            p1, g1, _ = light_cone(s, xq, t0)
            p2, g2, _ = tail(s, xq, t0, T7, width=0.5)
            cross += work(q, t0, p1 + p2, g1 + g2)
    own, cross = own / len(ts), cross / len(ts)
    print(f" {label}: speeds {np.hypot(*A.v(ts)).min():.3f}–{np.hypot(*B.v(ts)).max():.3f}")
    check("body 1's own", own[0], ex[0, 0], 1e-4)
    check("body 2's own", own[1], ex[1, 1], 1e-4)
    check("the partners'", cross, ex[0, 1] + ex[1, 0], 1e-4)
    coh, byown = exn.sum((1, 2)), exn[:, 0, 0] + exn[:, 1, 1]
    rows = [f"n = {n}: {coh[n] / byown[n]:.3f}" for n in (1, 2, 3) if byown[n] != 0]
    print(f"  coherent over own, by harmonic: {', '.join(rows)}; all: {coh.sum() / byown.sum():.3e}"
          f" (the path's 2Ω term puts dipole in the second harmonic, which cancels)")

print("8. The dipole order")
# the self force F = (gm²/3)ȧ + (gm²μ²/2)v − gm²μ²∫₀^∞ J₂(μτ)/τ² [z(t) − z(t − τ)] dτ on a slow circle:
# v·F = gm²v²[−Ω²/3 + μ²/2 − (μ²/Ω)∫J₂(μτ)sin(Ωτ)/τ² dτ]
for Om in (0.5, 0.2, 0.1):
    I = float(mp.quadosc(lambda s: mp.besselj(2, mu * s) * mp.sin(Om * s) / s**2, [0, mp.inf],
                         omega=(Om + mu) / 2))
    got = -Om**2 / 3 + mu**2 / 2 - mu**2 / Om * I
    want = -(Om**2 / 3) * max(1 - mu**2 / Om**2, 0)**1.5
    check(f"Ω = {Om}: v·F/(gm²v²) against −(Ω²/3)(1 − μ²/Ω²)^(3/2)", got, want, 1e-9, scale=Om**2 / 3)
    ex = exact_power([circle(1.0, 1e-3 / Om, Om)], Om, nmax=1)[1, 0, 0]
    check(f"Ω = {Om}: exact n = 1 at v = 10⁻³ against the same", ex / 1e-6, want, 1e-5, scale=Om**2 / 3)
# the R² coefficient C₂(t) = −δ‴/6 − (μ²/4)δ′ − (μ²/2)θ(t)J₂(μt)/t², with ∫e^{iωt}δ⁽ⁿ⁾ = (−iω)ⁿ
for w in (0.0, 0.1, 0.3):
    tc = quad(lambda t: np.cos(w * t) * jv(2, mu * t) / t**2, 0, 4000, limit=40000)[0]
    tsn = quad(lambda t: np.sin(w * t) * jv(2, mu * t) / t**2, 0, 4000, limit=40000)[0]
    C2 = -((-1j * w)**3) / 6 - (mu**2 / 4) * (-1j * w) - (mu**2 / 2) * (tc + 1j * tsn)
    want = -1j * np.sqrt(w * w - mu * mu + 0j)**3 / 6
    check(f"ω = {w}: C̃₂, Re", C2.real, want.real, 1e-4, scale=mu**3 / 6)
    check(f"ω = {w}: C̃₂, Im" + (" (none below the gap)" if w < mu else ""), C2.imag, want.imag, 1e-4,
          scale=mu**3 / 6)

print("9. The tail on a finite history: a ring sampled every h, tapered over its older half, with")
print("   the trapezoid's endpoint correction at the cone, (h²/12)f′(0), f′(0) = −2√(1 − v²)F′(0)v;")
print("   the error in a body's own power as a fraction of the massless rate, v = 0.05")


def ring_own(q, t0, T, h, C=0.5):
    """A body's own field from ring samples: ϕ_R and ∇ϕ_R, as the build would sum them."""
    ages = np.arange(0, T + 1e-9, h)
    w = np.full_like(ages, h)
    w[0] = w[-1] = h / 2
    tt = t0 - ages
    w = w * taper(ages, T) * q.inv_gamma(tt)
    x0, v0, _ = q.at(t0)
    d = x0[:, None] - q.x(tt)
    s2 = (t0 - tt)**2 - (d**2).sum(0)
    gam = 1 / np.sqrt(1 - v0 @ v0)
    integ = np.sum(w * Fp(s2) * (-2) * d, axis=1) + (h * h / 12) * (-2) * np.sqrt(1 - v0 @ v0) * (-mu**3 / 16) * v0
    phi = np.sum(w * F(s2))               # F's age-derivative vanishes at the cone: no correction
    c = g * q.m * mu
    return c * phi - C * g * q.m * mu, c * (integ - gam * v0 * mu / 2)


cases = ((128, 0.5), (256, 0.5), (256, 1.0), (512, 1.0))
print("   path            exact/massless   " + "   ".join(f"T={T:>4}, h={h}" for T, h in cases))
for Om in (2.0, 0.5, 0.2, 0.16, 0.1):
    q = circle(1.0, 0.05 / Om, Om)
    ex = exact_power([q], Om)[:, 0, 0].sum()
    loc = local_power(q, 0.0)
    errs = []
    for T, h in cases:
        _, gR = ring_own(q, 0.0, T, h)
        _, v0, _ = q.at(0.0)
        errs.append((loc - q.m * np.sqrt(1 - v0 @ v0) * v0 @ gR - ex) / abs(loc))
    print(f"   circle, Ω = {Om:<4} {ex / loc:<16.3e} " + "   ".join(f"{e:+15.1e}" for e in errs))
for Om, k in ((0.5, 1.0), (0.12, 0.6)):
    q = figure(1.0, 0.16, 0.1, 0.04, Om, k)
    ex = exact_power([q], Om)[:, 0, 0].sum()
    ts = np.linspace(0, 2 * np.pi / Om, 24, endpoint=False)
    loc = np.mean([local_power(q, t0) for t0 in ts])
    errs = []
    for T, h in cases:
        P = 0.0
        for t0 in ts:
            phi, gR = ring_own(q, t0, T, h)
            _, v0, a0 = q.at(t0)
            f = np.sqrt(1 - v0 @ v0)
            P += local_power(q, t0) - q.m * f * v0 @ gR + q.m * phi * (v0 @ a0) / f
        errs.append((P / len(ts) - ex) / abs(loc))
    print(f"   figure, Ω = {Om:<4} {ex / loc:<16.3e} " + "   ".join(f"{e:+15.1e}" for e in errs))

print("10. Yukawa-bound circles (equal unit masses, g = 1, Ω from the static force balance): how many")
print("    orbits each rate takes to radiate the pair's kinetic energy")
print("    d      v      Ω      massless (today)   own, gapped   coherent")
for d in (2.0, 5.0, 10.0):
    v = np.sqrt(g * np.exp(-mu * d) * (1 + mu * d) / (2 * d))
    Om = 2 * v / d
    A, B = circle(1.0, d / 2, Om), circle(1.0, d / 2, Om, np.pi)
    exn = exact_power([A, B], Om, nmax=60)
    KE, T = 2 * (1 / np.sqrt(1 - v * v) - 1), 2 * np.pi / Om
    rates = (2 * local_power(A, 0.0), (exn[:, 0, 0] + exn[:, 1, 1]).sum(), exn.sum())
    print(f"    {d:<6} {v:<6.3f} {Om:<6.3f} " + "   ".join(f"{KE / abs(r) / T:>14.3g}" for r in rates))

print("all ok" if ok else "SOME FAILED")
