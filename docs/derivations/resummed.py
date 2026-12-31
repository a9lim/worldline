# DERIVATIONS.md §4. The resummed Lagrangian: Σ_a[−m_a√(A − B v_a²) − q_aΨ_a/S] − ½Σm_aΦ_a + ½Σq_aΨ_a + pair velocity terms,
# A = (1 − (Φ²−Ψ²)/4)²/S², B = S², S = (1 + Φ/2)² − Ψ²/4 (Reissner–Nordström in isotropic coordinates).
import sympy as sp, random, mpmath
random.seed(5); mpmath.mp.dps = 50
eps = sp.symbols('epsilon', positive=True)
dot = lambda a, b: (a.T*b)[0]
N = 3
X = [sp.Matrix(sp.symbols(f'X{a}x X{a}y X{a}z')) for a in range(N)]
V = [sp.Matrix(sp.symbols(f'V{a}x V{a}y V{a}z')) for a in range(N)]
M = sp.symbols('M0:3'); Q = sp.symbols('Q0:3')
R = lambda a, b: sp.sqrt(dot(X[a]-X[b], X[a]-X[b]))
S_ = lambda P, Y: (1 + P/2)**2 - Y**2/4
A_ = lambda P, Y: (1 - (P**2 - Y**2)/4)**2/S_(P, Y)**2
B_ = lambda P, Y: S_(P, Y)**2
m = [eps**2*M[a] for a in range(N)]; q = [eps**2*Q[a] for a in range(N)]; v = [eps*V[a] for a in range(N)]
Phi = [sum(m[b]/R(a, b) for b in range(N) if b != a) for a in range(N)]
Psi = [sum(q[b]/R(a, b) for b in range(N) if b != a) for a in range(N)]
pairv = 0
for a in range(N):
    for b in range(a+1, N):
        n = (X[a]-X[b])/R(a, b); r = R(a, b)
        pairv += m[a]*m[b]/r*(-sp.Rational(7, 2)*dot(v[a], v[b]) - sp.Rational(1, 2)*dot(n, v[a])*dot(n, v[b]))
        pairv += q[a]*q[b]/(2*r)*(dot(v[a], v[b]) + dot(n, v[a])*dot(n, v[b]))
Lc = pairv
for a in range(N):
    Lc += -m[a]*sp.sqrt(A_(Phi[a], Psi[a]) - B_(Phi[a], Psi[a])*dot(v[a], v[a])) - q[a]*Psi[a]/S_(Phi[a], Psi[a])
    Lc += -sp.Rational(1, 2)*m[a]*Phi[a] + sp.Rational(1, 2)*q[a]*Psi[a]
# reference: 1PN Einstein–Maxwell (EIH + Darwin + Bażański's mixed statics), kinetic to v⁴
Le = pairv
for a in range(N):
    v2 = dot(v[a], v[a])
    Le += -m[a] + m[a]*v2/2 + m[a]*v2**2/8 + sp.Rational(3, 2)*m[a]*Phi[a]*v2
    Le += sp.Rational(1, 2)*m[a]*Phi[a] - sp.Rational(1, 2)*q[a]*Psi[a]
    Le += -sp.Rational(1, 2)*m[a]*(Phi[a]**2 + Psi[a]**2) + q[a]*Phi[a]*Psi[a]
syms = [s for x in X for s in x] + [s for vv in V for s in vv] + list(M) + list(Q)
fc = sp.lambdify(syms + [eps], Lc, 'mpmath'); fe = sp.lambdify(syms + [eps], Le, 'mpmath')
for t in range(3):
    vals = [mpmath.mpf(random.uniform(-3, 3)) for _ in range(9)] + [mpmath.mpf(random.uniform(-.5, .5)) for _ in range(9)] \
         + [mpmath.mpf(random.uniform(.3, 2)) for _ in range(3)] + [mpmath.mpf(random.uniform(-1.5, 1.5)) for _ in range(3)]
    d = [fc(*vals, e) - fe(*vals, e) for e in (mpmath.mpf('0.02'), mpmath.mpf('0.01'), mpmath.mpf('0.005'))]
    print(f'charged N = 3, trial {t}: ratios {float(d[0]/d[1]):.1f}, {float(d[1]/d[2]):.1f}  (ε⁸ → 256; a 1PN mismatch → 64)')
# Majumdar–Papapetrou to all orders: q = m for every body, static → L constant
vals = [mpmath.mpf(random.uniform(-3, 3)) for _ in range(9)] + [0]*9
ms = [mpmath.mpf(random.uniform(.3, 2)) for _ in range(3)]
Lstat = sp.lambdify(syms + [eps], Lc, 'mpmath')
for e in (mpmath.mpf(1), mpmath.mpf(3)):
    print('MP, all q = m, at rest, ε =', float(e), ': L + Σm =', float(Lstat(*(vals + ms + ms), e) + e**2*sum(ms)))

# Test body about one Reissner–Nordström hole: ISCO against the areal-radius cubic MR³ − 6M²R² + 9MQ²R − 4Q⁴ = 0
r = sp.symbols('r', positive=True); Om2 = sp.symbols('Om2', positive=True)
for Qh in (0, 0.5, 0.9, 1.0):
    P, Y = 1/r, sp.Float(Qh)/r
    Ai, Bi = A_(P, Y), B_(P, Y)
    rad = sp.diff(-sp.sqrt(Ai - Bi*r**2*Om2), r)
    om2 = [s for s in sp.solve(sp.numer(sp.together(rad)), Om2) if s != 0][0]
    ell = Bi*r**2*sp.sqrt(om2)/sp.sqrt(Ai - Bi*r**2*om2)
    fl = sp.lambdify(r, sp.diff(ell, r), 'mpmath')
    import numpy as np
    grid = np.linspace(0.6, 12, 4000); vals = []
    for g_ in grid:
        try:
            y = complex(fl(g_)); vals.append(y.real if abs(y.imag) < 1e-12 else np.nan)
        except Exception: vals.append(np.nan)
    br = [(grid[i], grid[i+1]) for i in range(len(grid)-1) if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1] < 0]
    ri = mpmath.findroot(fl, br[-1], solver='bisect')
    Rareal = float(ri*S_(1/ri, Qh/ri))
    import numpy as np; roots = [round(float(x.real), 6) for x in np.roots([1, -6, 9*Qh**2, -4*Qh**4]) if abs(x.imag) < 1e-6 and x.real > 1e-9]
    print(f'RN Q = {Qh}: ISCO isotropic r = {float(ri):.6f}, areal R = {Rareal:.6f}; cubic roots {sorted(roots)}')

# Schwarzschild in isotropic r (M = 1): photon sphere where r√(B/A) is extremal, marginally bound where a circular
# orbit's E = A/√(A − Br²Ω²) is 1; against the closed forms (2+√3)/2, (3+2√2)/2 and the ISCO's (5+2√6)/2.
P = 1/r; Ai, Bi = A_(P, 0), B_(P, 0)
ps = mpmath.findroot(sp.lambdify(r, sp.diff(r*sp.sqrt(Bi/Ai), r), 'mpmath'), 1.9)
rad = sp.diff(-sp.sqrt(Ai - Bi*r**2*Om2), r)
om2 = [s_ for s_ in sp.solve(sp.numer(sp.together(rad)), Om2) if s_ != 0][0]
E = Ai/sp.sqrt(Ai - Bi*r**2*om2)
mb = mpmath.findroot(sp.lambdify(r, E - 1, 'mpmath'), 2.9)
areal = lambda x: x*(1 + 1/(2*x))**2
print(f'photon sphere: r = {float(ps):.9f} vs (2+√3)/2 = {(2+3**.5)/2:.9f}, areal {float(areal(ps)):.6f}')
print(f'marginally bound: r = {float(mb):.9f} vs (3+2√2)/2 = {(3+2*2**.5)/2:.9f}, areal {float(areal(mb)):.6f}')
