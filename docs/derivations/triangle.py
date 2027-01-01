# DERIVATIONS.md §10. Equal masses on a rigidly rotating equilateral triangle (circumradius ρ, side a = √3ρ,
# angular velocity ω), and the equal-mass binary as a check of the method. By symmetric criticality a rigid
# rotation needs ∂L/∂ρ = 0 at fixed ω. Prints ω²a³/M for EIH with exact kinetics (what the sim runs), for the
# resummed Lagrangian of §4, and the 1PN coefficient c in ω² = (M/a³)(1 + c·M/a).
import math
import mpmath
import sympy as sp

m, rho, w, a, eps = sp.symbols('m rho omega a epsilon', positive=True)
c = sp.Symbol('c')
dot = lambda x, y: (x.T*y)[0]


def ring(n):
    pos = [sp.Matrix([rho*sp.cos(2*sp.pi*k/n), rho*sp.sin(2*sp.pi*k/n)]) for k in range(n)]
    vel = [sp.Matrix([-w*rho*sp.sin(2*sp.pi*k/n), w*rho*sp.cos(2*sp.pi*k/n)]) for k in range(n)]
    return pos, vel


def eih(n, exact_kinetics):
    pos, vel = ring(n)
    L = 0
    for i in range(n):
        v2 = dot(vel[i], vel[i])
        L += -m*sp.sqrt(1 - v2) if exact_kinetics else -m + m*v2/2 + m*v2**2/8
        for j in range(n):
            if j == i: continue
            d = pos[i] - pos[j]; r = sp.sqrt(dot(d, d)); nn = d/r
            L += m*m/(2*r) + sp.Rational(3, 2)*m*m*v2/r
            L -= m*m/(4*r)*(7*dot(vel[i], vel[j]) + dot(vel[i], nn)*dot(vel[j], nn))
            for k in range(n):
                if k == i: continue
                d2 = pos[i] - pos[k]
                L -= m**3/(2*r*sp.sqrt(dot(d2, d2)))
    return L


def resummed(n):
    pos, vel = ring(n)
    L = 0
    for i in range(n):
        Phi = sum(m/sp.sqrt(dot(pos[i]-pos[j], pos[i]-pos[j])) for j in range(n) if j != i)
        A = ((1 - Phi/2)/(1 + Phi/2))**2; B = (1 + Phi/2)**4
        L += -m*sp.sqrt(A - B*dot(vel[i], vel[i])) - m*Phi/2
        for j in range(i + 1, n):
            d = pos[i] - pos[j]; r = sp.sqrt(dot(d, d)); nn = d/r
            L += m*m/r*(-sp.Rational(7, 2)*dot(vel[i], vel[j]) - sp.Rational(1, 2)*dot(vel[i], nn)*dot(vel[j], nn))
    return L


def coefficient(n, side):
    """c in ω² = (M/a³)(1 + c·M/a), M = n·m, from the 1PN-truncated Lagrangian."""
    M = n*m
    cond = sp.diff(eih(n, False), rho).subs(rho, side)
    wsq = M/a**3*(1 + c*M/a)
    expr = sp.expand(sp.series(cond.subs(w, sp.sqrt(wsq)).subs(m, eps**2*m), eps, 0, 9).removeO())
    return sp.solve(expr.coeff(eps, 6), c)


print('binary: c =', coefficient(2, a/2), ' (harmonic gauge: −(3 − ν) = −11/4)')
print('triangle: c =', coefficient(3, a/sp.sqrt(3)))
for name, L in (('EIH, exact kinetics', eih(3, True)), ('resummed', resummed(3))):
    f = sp.lambdify((w, a, m), sp.diff(L, rho).subs(rho, a/sp.sqrt(3)), 'mpmath')
    for x in (0.005, 0.01, 0.05):
        sol = mpmath.findroot(lambda ww: f(ww, 1.0, x), math.sqrt(3*x))
        print(f'{name}: m/a = {x}: ω²a³/M = {float(sol**2/(3*x)):.8f}  (1PN-truncated: {1 - 73/8*x:.8f})')
