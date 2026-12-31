# DERIVATIONS.md §1–2. The N-body 1PN force in two passes against direct Euler–Lagrange (N = 3, charged),
# then the compact kernel: K from the cubic-spline density; the lab-frame form factor's W (∇²W = 2K) and its
# tail; and the boost condition W′ = rK that the covariant form factor gives instead.
import sympy as sp, random, math
random.seed(11)
dot = lambda a, b: (a.T*b)[0]
N = 3
X = [sp.Matrix(sp.symbols(f'X{a}x X{a}y X{a}z')) for a in range(N)]
V = [sp.Matrix(sp.symbols(f'V{a}x V{a}y V{a}z')) for a in range(N)]
M = sp.symbols('M0:3'); Q = sp.symbols('Q0:3')
R = lambda a, b: sp.sqrt(dot(X[a]-X[b], X[a]-X[b]))
L = 0
for a in range(N):
    for b in range(N):
        if a == b: continue
        rab = R(a, b); n = (X[a]-X[b])/rab
        L += sp.Rational(1, 2)*M[a]*M[b]/rab - sp.Rational(1, 2)*Q[a]*Q[b]/rab
        L += sp.Rational(3, 2)*M[a]*M[b]*dot(V[a], V[a])/rab
        L -= M[a]*M[b]/(4*rab)*(7*dot(V[a], V[b]) + dot(V[a], n)*dot(V[b], n))
        for c in range(N):
            if c == a: continue
            L += (-sp.Rational(1, 2)*M[a]*M[b]*M[c] + Q[a]*Q[b]*M[c] - sp.Rational(1, 2)*M[a]*Q[b]*Q[c])/(rab*R(a, c))
# Newtonian accelerations (gravity + Coulomb), the order reduction's input
A = []
for a in range(N):
    acc = sp.zeros(3, 1)
    for b in range(N):
        if b == a: continue
        n = (X[a]-X[b])/R(a, b)
        acc += (-M[b] + Q[a]*Q[b]/M[a])*n/R(a, b)**2
    A.append(acc)
# direct EL for body 0 (exact kinetics on the left, so this is the force on m γ v)
a0 = 0
pv = [sp.diff(L, V[a0][i]) for i in range(3)]
Fdirect = sp.Matrix([sp.diff(L, X[a0][i]) - sum(sp.diff(pv[i], X[c][j])*V[c][j] + sp.diff(pv[i], V[c][j])*A[c][j]
                     for c in range(N) for j in range(3)) for i in range(3)])
syms = [s for x in X for s in x] + [s for v in V for s in v] + list(M) + list(Q)
fdir = sp.lambdify(syms, list(Fdirect), 'math')

def pass_form(x, v, m, q, a):
    """Pass 1: Φ, Ψ, A per body. Pass 2: one pair sum for body a. Plain floats."""
    sub = lambda p, r: [p[i]-r[i] for i in range(3)]
    d3 = lambda p, r: sum(p[i]*r[i] for i in range(3))
    Phi, Psi, Acc = [], [], []
    for i in range(N):
        ph = ps = 0.0; ac = [0.0]*3
        for j in range(N):
            if j == i: continue
            rv = sub(x[i], x[j]); r = math.sqrt(d3(rv, rv)); n = [c/r for c in rv]
            ph += m[j]/r; ps += q[j]/r
            for k in range(3): ac[k] += (-m[j] + q[i]*q[j]/m[i])*n[k]/r**2
        Phi.append(ph); Psi.append(ps); Acc.append(ac)
    F = [0.0]*3
    va = v[a]
    for k in range(3): F[k] += -3*m[a]*Phi[a]*Acc[a][k]          # order reduction, own acceleration
    for b in range(N):
        if b == a: continue
        rv = sub(x[a], x[b]); r = math.sqrt(d3(rv, rv)); n = [c/r for c in rv]
        vb = v[b]; vab = sub(va, vb)
        nva, nvb, nvab = d3(n, va), d3(n, vb), d3(n, vab)
        mm = m[a]*m[b]
        # Newtonian gravity and Coulomb
        for k in range(3): F[k] += (-mm + q[a]*q[b])*n[k]/r**2
        # ∂/∂x_a of (mm/r)[3/2(va²+vb²) − 7/2 va·vb − ½(n·va)(n·vb)]
        S = 1.5*(d3(va, va) + d3(vb, vb)) - 3.5*d3(va, vb) - 0.5*nva*nvb
        for k in range(3):
            dn_va = (va[k] - n[k]*nva)/r; dn_vb = (vb[k] - n[k]*nvb)/r   # ∂(n·v)/∂x_a
            F[k] += mm*(-n[k]/r**2*S + (1/r)*(-0.5)*(dn_va*nvb + nva*dn_vb))
        # − d/dt of ∂L/∂v_a's velocity parts: ∂L/∂v_a ∋ 3(mm/r)va − (mm/2r)(7vb + n(n·vb))
        rdot = nvab                                  # d r/dt
        ndot = [(vab[k] - n[k]*nvab)/r for k in range(3)]
        for k in range(3):
            F[k] -= 3*mm*va[k]*(-rdot/r**2)
            F[k] += (mm/2)*((-rdot/r**2)*(7*vb[k] + n[k]*nvb) + (1/r)*(ndot[k]*nvb + n[k]*d3(ndot, vb)))
        # order reduction, source's acceleration
        nAb = d3(n, Acc[b])
        for k in range(3): F[k] += (mm/(2*r))*(7*Acc[b][k] + n[k]*nAb)
        # statics: G² and mixed, from per-body Φ, Ψ
        coef = (-m[a]*Phi[a]*m[b] - m[a]*Psi[a]*q[b] + q[a]*Psi[a]*m[b] + q[a]*Phi[a]*q[b]
                - m[b]*Phi[b]*m[a] - m[b]*Psi[b]*q[a] + q[b]*Psi[b]*m[a] + q[b]*Phi[b]*q[a])
        for k in range(3): F[k] += coef*(-n[k]/r**2)
    return F

worst = 0
for _ in range(6):
    x = [[random.uniform(-3, 3) for _ in range(3)] for _ in range(N)]
    v = [[random.uniform(-.4, .4) for _ in range(3)] for _ in range(N)]
    m = [random.uniform(.3, 2) for _ in range(N)]; q = [random.uniform(-1, 1) for _ in range(N)]
    vals = [c for p in x for c in p] + [c for p in v for c in p] + m + q
    d = fdir(*vals); p = pass_form(x, v, m, q, a0)
    worst = max(worst, max(abs(d[i] - p[i]) for i in range(3)) / max(1e-12, max(abs(c) for c in d)))
print(f'two-pass force vs direct Euler–Lagrange (N = 3, charged): max relative difference {worst:.1e}', 'OK' if worst < 1e-12 else 'FAIL')

# ── The compact kernel: the potential of the cubic-spline density, and the velocity kernel's deficit ──
u, s, h = sp.symbols('u s h', positive=True)
rho1 = 8/sp.pi*(1 - 6*u**2 + 6*u**3); rho2 = 8/sp.pi*2*(1 - u)**3   # per h³, support u < 1 (h = full support)
mass = lambda r_: sp.integrate(4*sp.pi*s**2*rho1.subs(u, s), (s, 0, sp.Min(r_, sp.Rational(1, 2)))) + \
    (sp.integrate(4*sp.pi*s**2*rho2.subs(u, s), (s, sp.Rational(1, 2), r_)) if r_ > sp.Rational(1, 2) else 0)
print('spline mass normalization:', sp.nsimplify(mass(sp.Integer(1))))
# K(u) for h = 1: potential −Φ of a unit mass, K = ∫_u^∞ M(s)/s² ds
uu = sp.symbols('uu', positive=True)
M_in = sp.integrate(4*sp.pi*s**2*rho1.subs(u, s), (s, 0, uu))
M_out = sp.integrate(4*sp.pi*s**2*rho1.subs(u, s), (s, 0, sp.Rational(1, 2))) + sp.integrate(4*sp.pi*s**2*rho2.subs(u, s), (s, sp.Rational(1, 2), uu))
K_out = 1/uu
K_mid = sp.integrate((M_out/uu**2).subs(uu, s), (s, uu, 1)) + 1
K_in = sp.integrate((M_in/uu**2).subs(uu, s), (s, uu, sp.Rational(1, 2))) + K_mid.subs(uu, sp.Rational(1, 2))
W2_in = -sp.Rational(16, 3)*uu**2 + sp.Rational(48, 5)*uu**4 - sp.Rational(32, 5)*uu**5 + sp.Rational(14, 5)
W2_mid = -sp.Rational(1, 15)/uu - sp.Rational(32, 3)*uu**2 + 16*uu**3 - sp.Rational(48, 5)*uu**4 + sp.Rational(32, 15)*uu**5 + sp.Rational(16, 5)
print('K inside  == −W2 (Springel–Yoshida–White form):', sp.simplify(sp.expand(K_in - W2_in)) == 0)
print('K middle  == −W2:', sp.simplify(sp.expand(K_mid - W2_mid)) == 0)
D = sp.integrate((s**2*(1/s - K_in.subs(uu, s))), (s, 0, sp.Rational(1, 2))) + sp.integrate((s**2*(1/s - K_mid.subs(uu, s))), (s, sp.Rational(1, 2), 1))
print('deficit D = ∫ s²(1/s − K) ds over the support, in units of h²:', sp.nsimplify(D), '=', float(D))

# second moment of the spline density, and the tail it gives W = ρ * r beyond the support
m2 = sp.integrate(4*sp.pi*s**4*rho1.subs(u, s), (s, 0, sp.Rational(1, 2))) + sp.integrate(4*sp.pi*s**4*rho2.subs(u, s), (s, sp.Rational(1, 2), 1))
print('spline ⟨s²⟩ / h² =', sp.nsimplify(m2), '; 6D =', sp.nsimplify(6*D), '(so W′ = 1 − 2D/r² = 1 − ⟨s²⟩/3r² beyond h)')
# the lab-frame W: W′(r) = (2/r²)∫₀^r s²K ds, inside and out (W̃ = W − 2D·K would cancel its tail)
Ks = lambda x: K_in.subs(uu, x) if x < sp.Rational(1, 2) else (K_mid.subs(uu, x) if x < 1 else 1/x)
def Wp(x):
    x = sp.nsimplify(x)
    I = sp.integrate(s**2*K_in.subs(uu, s), (s, 0, sp.Min(x, sp.Rational(1, 2))))
    if x > sp.Rational(1, 2): I += sp.integrate(s**2*K_mid.subs(uu, s), (s, sp.Rational(1, 2), sp.Min(x, 1)))
    if x > 1: I += sp.integrate(s, (s, 1, x))
    return 2*I/x**2
Kp = lambda x: sp.diff(K_in, uu).subs(uu, x) if x < sp.Rational(1, 2) else (sp.diff(K_mid, uu).subs(uu, x) if x < 1 else -1/x**2)
for x in (sp.Rational(5, 4), 2, 4):
    print(f'r = {float(x)}h: W′ = {float(Wp(x)):.6f} (1 − 2D/r² = {float(1 - 2*D/x**2):.6f}); W̃′ = W′ − 2D·K′ = {float(Wp(x) - 2*D*Kp(x)):.12f}')

# Boost consistency at O(v²): a co-moving pair (v₁ = v₂ = v) must have L_int = K(r′)/γ with the rest-frame
# separation r′² = r² + γ²(v·r)², for any radial K. With (v₁·∇₁)(v₂·∇₂)W = −K v₁·v₂ − rK′(n·v₁)(n·v₂), i.e.
# W′ = rK, Darwin's bracket matches; ∇²W = 2K matches only when K ∝ 1/r.
Kf = sp.Function('K'); rr, vv, cth, lam = sp.symbols('r v c lambda', positive=True)
nv = vv*cth                                  # n·v
boosted = sp.series(sp.sqrt(1 - lam**2*vv**2)*Kf(sp.sqrt(rr**2 + lam**2*rr**2*nv**2/(1 - lam**2*vv**2))), lam, 0, 3).removeO()
# Darwin at q₁q₂ = −1 (so the static term is +K): −K + ½[K v·v − rK′(n·v)²] with v₁ = v₂ = v, as L_int = −(q₁q₂)(…)
darwin = Kf(rr) + lam**2*(-(sp.Rational(1, 2))*(Kf(rr)*vv**2 - rr*sp.diff(Kf(rr), rr)*nv**2))
print('co-moving pair, Darwin with W′ = rK minus boosted static:', sp.simplify(sp.expand((boosted - darwin).doit())))
