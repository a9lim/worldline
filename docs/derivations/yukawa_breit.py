# §9, the matching. Bodies' masses scale as ε² and velocities as ε (g, μ fixed), so a
# difference that starts at 2PN shrinks as ε⁸ (ratio 256 per halving) and a 1PN mismatch as ε⁶ (64).
#   1. Yukawa alone, N = 3, the Hamiltonian as the sim would run it (v = ∂h/∂P, the pairs at
#      those v) against Chen–Tu–Wang's eq. (65), summed over pairs, with exact kinetics.
#   2. Yukawa with near-zone gravity: the Lagrangian of §9's H (§4's resummed L on the
#      dressed masses M, the Yukawa statics, both sets of pair velocity terms) against 1PN
#      EIH + scalar Breit + the seagull −Σ m_aΦ_aY_a (Damour–Esposito-Farèse; Khalil et al. 2018
#      eq. 3.1 at q = 0, α₁α₂ = g), at μ = 0 where that is the printed result and at μ ≠ 0. Also the
#      variant with gravity sourced by the bare masses, which misses half the seagull.
#   3. The test body: DERIVATIONS.md §9's single-body h is CTW's exact −m(1 − Y)√(1 − v²) below Y = ½.
import sympy as sp, random, mpmath
random.seed(11); mpmath.mp.dps = 60
eps = sp.symbols('epsilon', positive=True)
g, mu = sp.symbols('g mu', positive=True)
dot = lambda a, b: (a.T * b)[0]
N = 3
X = [sp.Matrix(sp.symbols(f'X{a}x X{a}y')) for a in range(N)]
V = [sp.Matrix(sp.symbols(f'V{a}x V{a}y')) for a in range(N)]
Pm = [sp.Matrix(sp.symbols(f'P{a}x P{a}y')) for a in range(N)]
Ms = sp.symbols('M0:3')
R = lambda a, b: sp.sqrt(dot(X[a] - X[b], X[a] - X[b]))
m = [eps**2 * Ms[a] for a in range(N)]
KY = lambda a, b: sp.exp(-mu * R(a, b)) / R(a, b)
rKYp = lambda a, b: -(1 + mu * R(a, b)) * sp.exp(-mu * R(a, b)) / R(a, b)      # r K_Y′
nn = lambda a, b, u, w: dot(X[a] - X[b], u) * dot(X[a] - X[b], w) / R(a, b)**2
Yb = [g * sum(m[b] * KY(a, b) for b in range(N) if b != a) for a in range(N)]    # bare Yukawa potential


def numeric(expr, extra, trials=3, eps_vals=('0.02', '0.01', '0.005'), label=''):
    syms = [s for x in X for s in x] + [s for vv in V for s in vv] + [s for p in Pm for s in p] + list(Ms) + [g, mu]
    f = sp.lambdify(syms + [eps], expr, 'mpmath')
    for t in range(trials):
        vals = [mpmath.mpf(random.uniform(-3, 3)) for _ in range(6)] + [mpmath.mpf(random.uniform(-.5, .5)) for _ in range(6)] \
             + [mpmath.mpf(random.uniform(-.5, .5)) for _ in range(6)] + [mpmath.mpf(random.uniform(.3, 2)) for _ in range(3)] \
             + [mpmath.mpf(extra['g']), mpmath.mpf(extra['mu'])]
        d = [f(*vals, mpmath.mpf(e)) for e in eps_vals]
        print(f'  {label} trial {t}: ratios {float(d[0] / d[1]):6.1f}, {float(d[1] / d[2]):6.1f}')


# ---- 1. Yukawa alone: §9's H against CTW (65) ----
P = [eps**3 * Pm[a] for a in range(N)]                     # momenta ~ m v
Mdr = [m[a] * (1 - Yb[a]) for a in range(N)]              # F = 1 − Y below ½
nu = m                                                    # G = 1 below ½
epsa = [sp.sqrt(Mdr[a]**2 + dot(P[a], P[a])) for a in range(N)]
v = [P[a] / epsa[a] for a in range(N)]
H1 = sum(epsa[a] - Mdr[a] + m[a] for a in range(N))
for a in range(N):
    for b in range(a + 1, N):
        H1 += -g * m[a] * m[b] * KY(a, b)
        H1 += -sp.Rational(1, 2) * g * nu[a] * nu[b] * (KY(a, b) * dot(v[a], v[b]) + rKYp(a, b) * nn(a, b, v[a], v[b]))
Hctw = sum(sp.sqrt(m[a]**2 + dot(P[a], P[a])) for a in range(N))
for a in range(N):
    for b in range(a + 1, N):
        V0 = -g * m[a] * m[b] * KY(a, b)
        Hctw += V0 - V0 * dot(P[a], P[a]) / (2 * m[a]**2) - V0 * dot(P[b], P[b]) / (2 * m[b]**2)
        Hctw += (V0 * dot(P[a], P[b]) + rKYp(a, b) / KY(a, b) * V0 * dot(X[a] - X[b], P[a]) * dot(X[a] - X[b], P[b]) / R(a, b)**2) / (2 * m[a] * m[b])
print('1. Yukawa, N = 3: H of DERIVATIONS §9 − CTW (65)   (ε⁸ → 256; a 1PN mismatch → 64)')
numeric(H1 - Hctw, dict(g=14, mu=0.3), label='g = 14, μ = 0.3')

# ---- 2. With gravity: Lagrangians ----
def lagr_ours(gravity_source='dressed'):
    Md = [m[a] * (1 - Yb[a]) for a in range(N)]
    src = Md if gravity_source == 'dressed' else m
    Phi = [sum(src[b] / R(a, b) for b in range(N) if b != a) for a in range(N)]
    S = [(1 + Phi[a] / 2)**2 for a in range(N)]; Nl = [1 - Phi[a]**2 / 4 for a in range(N)]
    vv = [eps * V[a] for a in range(N)]
    L = 0
    for a in range(N):
        A = (Nl[a] / S[a])**2; B = S[a]**2
        L += -Md[a] * sp.sqrt(A - B * dot(vv[a], vv[a])) + Md[a] - m[a]
        L += -sp.Rational(1, 2) * (Md[a] if gravity_source == 'dressed' else Md[a]) * Phi[a]
    for a in range(N):
        for b in range(a + 1, N):
            r = R(a, b)
            ga, gb = (Md[a], Md[b]) if gravity_source == 'dressed' else (m[a], m[b])
            L += ga * gb / r * (-sp.Rational(7, 2) * dot(vv[a], vv[b]) - sp.Rational(1, 2) * nn(a, b, vv[a], vv[b]))
            L += g * m[a] * m[b] * KY(a, b)
            L += sp.Rational(1, 2) * g * m[a] * m[b] * (KY(a, b) * dot(vv[a], vv[b]) + rKYp(a, b) * nn(a, b, vv[a], vv[b]))
    return L

vv = [eps * V[a] for a in range(N)]
PhiB = [sum(m[b] / R(a, b) for b in range(N) if b != a) for a in range(N)]
Lref = 0
for a in range(N):
    v2 = dot(vv[a], vv[a])
    Lref += -m[a] + m[a] * v2 / 2 + m[a] * v2**2 / 8
    Lref += sp.Rational(1, 2) * m[a] * PhiB[a] + sp.Rational(3, 2) * m[a] * PhiB[a] * v2 - sp.Rational(1, 2) * m[a] * PhiB[a]**2
    Lref += -m[a] * PhiB[a] * Yb[a]                                                   # the seagull
for a in range(N):
    for b in range(a + 1, N):
        r = R(a, b)
        Lref += m[a] * m[b] / r * (-sp.Rational(7, 2) * dot(vv[a], vv[b]) - sp.Rational(1, 2) * nn(a, b, vv[a], vv[b]))
        Lref += g * m[a] * m[b] * (KY(a, b) * (1 - dot(vv[a], vv[a]) / 2 - dot(vv[b], vv[b]) / 2 + dot(vv[a], vv[b]) / 2)
                                   + rKYp(a, b) * nn(a, b, vv[a], vv[b]) / 2)
print('2. Yukawa + gravity, N = 3: L of DERIVATIONS.md §9 − (EIH + scalar Breit + seagull)')
numeric(lagr_ours('dressed') - Lref, dict(g=3, mu=0), label='μ = 0, dressed source')
numeric(lagr_ours('dressed') - Lref, dict(g=3, mu=0.4), label='μ = 0.4, dressed source')
numeric(lagr_ours('bare') - Lref, dict(g=3, mu=0.4), trials=1, label='μ = 0.4, bare source (half the seagull)')

# ---- 3. The test body ----
Yt, mt, pt = sp.symbols('Y m p', positive=True)
h = sp.sqrt((mt * (1 - Yt))**2 + pt**2) - mt * (1 - Yt) + mt - mt * Yt
print('3. test body, h − √(m²(1 − Y)² + p²) =', sp.simplify(h - sp.sqrt(mt**2 * (1 - Yt)**2 + pt**2)))
