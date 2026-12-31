# DERIVATIONS.md §4. Two holes at rest: the resummed form's static energy against Brill–Lindquist's.
# Brill–Lindquist (Phys. Rev. 131, 471, 1963) is exact time-symmetric data for two holes, conformally flat with ψ = 1 + α₁/2r₁ + α₂/2r₂:
# its energy is α₁ + α₂, and each hole's mass, at its own inner asymptotic end, is m_a = α_a(1 + α_b/2r).
# The resummed form at rest, two neutral bodies: Σ m_a(1 − Φ_a/2)/(1 + Φ_a/2) + ½Σ m_aΦ_a, Φ_a = m_b/r (the shared
# well's χ vanishes for two bodies). Both are in conformally flat (isotropic) coordinates, the same family, though
# beyond 1PN a static energy at a coordinate separation is not gauge-invariant; ADM's 2PN point-particle Hamiltonian
# at p = 0 (Buonanno and Damour 1999, eq. 2.6c: −(1 + 3ν)/4q³ per μ) is listed beside them.
import mpmath
import sympy as sp

mpmath.mp.dps = 40
m1, m2, u, r = sp.symbols('m1 m2 u r', positive=True)    # u = 1/r
M = m1 + m2


def bl_int(m1, m2, r):
    """Brill–Lindquist's energy less m₁ + m₂: −α₁α₂/r, α from m_a = α_a(1 + α_b/2r)."""
    x = 1/(2*r)
    return -((1 + x*(m1 + m2)) - sp.sqrt((1 + x*(m1 + m2))**2 - 4*x**2*m1*m2))/x


def res_int(m1, m2, r):
    """The resummed form's static energy less m₁ + m₂."""
    E = 0
    for ma, mb in ((m1, m2), (m2, m1)):
        P = mb/r
        E += ma*(1 - P/2)/(1 + P/2) - ma + ma*P/2
    return E


order = 5
ser = {}
for name, f in (('Brill–Lindquist', bl_int), ('resummed', res_int)):
    s = sp.series(f(m1, m2, 1/u), u, 0, order).removeO()
    ser[name] = sp.Poly(sp.expand(s), u)
    print(f'{name}:')
    for k in range(1, order):
        print(f'  1/r^{k}: {sp.factor(ser[name].coeff_monomial(u**k))}')
print('ADM, 2PN at p = 0:  1/r³: ' + str(sp.factor(-m1*m2*(M**2 + 3*m1*m2)/4)))
d = sp.Poly(ser['resummed'].as_expr() - ser['Brill–Lindquist'].as_expr(), u)
print('resummed − Brill–Lindquist:', ', '.join(f'1/r^{k}: {sp.factor(d.coeff_monomial(u**k))}' for k in range(1, order)))

# The test limit: to first order in m₂ the two agree at every r (both are the isotropic Schwarzschild test body).
t = sp.simplify(sp.diff(res_int(m1, m2, r) - bl_int(m1, m2, r), m2).subs(m2, 0))
print('∂(resummed − BL)/∂m₂ at m₂ = 0:', t, ' (both −m₁m₂/(r + m₁/2) to first order)')

# How far apart, at separations a pair reaches. Holes capture at the sum of their isotropic photon spheres,
# r = 1.866M, M/r = 0.536; both energies as fractions of Newton's −m₁m₂/r.
fb = sp.lambdify((m1, m2, r), bl_int(m1, m2, r), 'mpmath')
fr = sp.lambdify((m1, m2, r), res_int(m1, m2, r), 'mpmath')
print('\nM/r     q = m₂/m₁   BL/Newton   resummed/Newton   (resummed − BL)/|BL|')
for q in (mpmath.mpf(1), mpmath.mpf('0.1')):
    a, b = 1/(1 + q), q/(1 + q)
    for Mr in ('0.05', '0.1', '0.2', '0.3', '0.4', str(2/(2 + mpmath.sqrt(3)))):
        rr = 1/mpmath.mpf(Mr)
        N = -a*b/rr
        eb, er = fb(a, b, rr), fr(a, b, rr)
        print(f'{float(Mr):.3f}   {float(q):<10}  {float(eb/N):.4f}      {float(er/N):.4f}            {float((er - eb)/abs(eb)):+.4f}')

# What matching it would do to the circular-orbit c₂ (gauge-invariant; binding.py's method). A static term
# δH = −kμM³/r³ moves c₂ by −2k at this order, so adding Brill–Lindquist's static difference, k = ¾ν, moves it by −(3/2)ν.
r1, r2, w = sp.symbols('rho1 rho2 omega', positive=True)
dot = lambda x, y: (x.T*y)[0]
X = [sp.Matrix([r1, 0]), sp.Matrix([-r2, 0])]
V = [sp.Matrix([0, w*r1]), sp.Matrix([0, -w*r2])]
rs = r1 + r2; n = sp.Matrix([1, 0])
pair = m1*m2/rs*(-sp.Rational(7, 2)*dot(V[0], V[1]) - sp.Rational(1, 2)*dot(n, V[0])*dot(n, V[1]))
L_res = pair
for k_, (ma, mb) in enumerate(((m1, m2), (m2, m1))):
    v2 = dot(V[k_], V[k_]); P = mb/rs
    A = ((1 - P/2)/(1 + P/2))**2; B = (1 + P/2)**4
    L_res += -ma*sp.sqrt(A - B*v2) - ma*P/2
L_bl = L_res + res_int(m1, m2, rs) - bl_int(m1, m2, rs)        # the static sector made Brill–Lindquist's exactly
print()
for q in (sp.Rational(1, 10000), sp.Rational(1, 10), 1):
    mm1, mm2 = 1/(1 + q), q/(1 + q)
    nu = mm1*mm2
    c1 = -(sp.Rational(3, 4) + nu/12); c2 = -(sp.Rational(27, 8) - sp.Rational(19, 8)*nu + nu**2/24)
    out = [f'q = {float(q)}: ν = {float(nu):.5f}, GR c₂ = {float(c2):+.4f}']
    cs = []
    for name, L in (('resummed', L_res), ('with BL statics', L_bl)):
        Ls = L.subs({m1: mm1, m2: mm2})
        g1 = sp.lambdify((r1, r2, w), sp.diff(Ls, r1), 'mpmath'); g2 = sp.lambdify((r1, r2, w), sp.diff(Ls, r2), 'mpmath')
        Ef = sp.lambdify((r1, r2, w), w*sp.diff(Ls, w) - Ls, 'mpmath')
        ys = []
        for x in (mpmath.mpf('5e-4'), mpmath.mpf('1e-3'), mpmath.mpf('2e-3')):
            om = x**mpmath.mpf(1.5)
            a0 = om**(-mpmath.mpf(2)/3)
            sol = mpmath.findroot(lambda p, s: [g1(p, s, om), g2(p, s, om)], (a0*mm2, a0*mm1))
            E = (Ef(sol[0], sol[1], om) - 1)/nu
            ys.append((E/(-x/2) - 1 - c1*x)/x**2)
        cs.append((8*ys[0] - 6*ys[1] + ys[2])/3)
        out.append(f'{name} c₂ ≈ {float(cs[-1]):+.4f}')
    out.append(f'shift {float(cs[1] - cs[0]):+.4f} (−1.5ν = {float(-1.5*nu):+.4f})')
    print('; '.join(out))
