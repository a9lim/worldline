# DERIVATIONS.md §4. Circular-orbit energy of a binary as a function of x = (Mω)^{2/3}, which is gauge-invariant,
# for (i) EIH with exact kinetics and (ii) the resummed Lagrangian, against GR's 2PN
# E/μ = −(x/2)[1 + c₁x + c₂x² + …], c₁ = −(3/4 + ν/12), c₂ = −(27/8 − 19ν/8 + ν²/24).
# Bodies at +ρ₁ and −ρ₂ on a line turning at ω; a circular orbit needs ∂L/∂ρ₁ = ∂L/∂ρ₂ = 0.
import mpmath
import sympy as sp

mpmath.mp.dps = 60
r1, r2, w, m1, m2 = sp.symbols('rho1 rho2 omega m1 m2', positive=True)
dot = lambda x, y: (x.T*y)[0]
X = [sp.Matrix([r1, 0]), sp.Matrix([-r2, 0])]
V = [sp.Matrix([0, w*r1]), sp.Matrix([0, -w*r2])]
M_ = [m1, m2]
r = r1 + r2; n = sp.Matrix([1, 0])
pair = m1*m2/r*(-sp.Rational(7, 2)*dot(V[0], V[1]) - sp.Rational(1, 2)*dot(n, V[0])*dot(n, V[1]))
L_eih = pair + m1*m2/r - m1*m2*(m1 + m2)/(2*r**2)
L_res = pair
for a in range(2):
    v2 = dot(V[a], V[a]); P = M_[1-a]/r
    L_eih += -M_[a]*sp.sqrt(1 - v2) + sp.Rational(3, 2)*M_[a]*P*v2
    A = ((1 - P/2)/(1 + P/2))**2; B = (1 + P/2)**4
    L_res += -M_[a]*sp.sqrt(A - B*v2) - M_[a]*P/2
for q in (sp.Rational(1, 10000), sp.Rational(1, 10), 1):     # mass ratio m2/m1
    mm1, mm2 = 1/(1 + q), q/(1 + q)                          # M = 1
    nu = mm1*mm2
    c1 = -(sp.Rational(3, 4) + nu/12); c2 = -(sp.Rational(27, 8) - sp.Rational(19, 8)*nu + nu**2/24)
    out = [f'q = {float(q)}: ν = {float(nu):.5f}, GR c₂ = {float(c2):+.4f}']
    for name, L in (('EIH', L_eih), ('resummed', L_res)):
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
        out.append(f'{name} c₂ ≈ {float((8*ys[0] - 6*ys[1] + ys[2])/3):+.4f}')
    print('; '.join(out))
