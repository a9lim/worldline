# 1PN Einstein–Maxwell, G = c = 1: numeric checks of the symbolic derivatives at random points.
import sympy as sp, random, math
random.seed(7)
def vec(name): return sp.Matrix(sp.symbols(f'{name}x {name}y {name}z'))
dot = lambda a, b: (a.T*b)[0]
def check(label, expr, syms, trials=5):
    items = list(expr) if isinstance(expr, sp.MatrixBase) else [expr]
    f = sp.lambdify(syms, items, 'math')
    worst = 0.0
    for _ in range(trials):
        vals = []
        for s in syms:
            name = str(s)
            if name.startswith('v'): vals.append(random.uniform(-0.3, 0.3))
            elif name[0] in 'xX': vals.append(random.uniform(-3.0, 3.0))
            else: vals.append(random.uniform(0.3, 2.0))
        worst = max(worst, max(abs(float(e)) for e in f(*vals)))
    print(f'{label}: max |difference| = {worst:.2e}', 'OK' if worst < 1e-9 else 'FAIL', flush=True)

def lagrangian(N, xs, vs, ms, qs):
    L = 0
    r = lambda a, b: sp.sqrt(dot(xs[a]-xs[b], xs[a]-xs[b]))
    for a in range(N):
        for b in range(N):
            if a == b: continue
            rab = r(a, b); nab = (xs[a]-xs[b])/rab
            L += sp.Rational(1, 2)*ms[a]*ms[b]/rab
            L += sp.Rational(3, 2)*ms[a]*ms[b]*dot(vs[a], vs[a])/rab
            L -= ms[a]*ms[b]/(4*rab)*(7*dot(vs[a], vs[b]) + dot(vs[a], nab)*dot(vs[b], nab))
            L -= sp.Rational(1, 2)*qs[a]*qs[b]/rab*(1 - sp.Rational(1, 2)*(dot(vs[a], vs[b]) + dot(nab, vs[a])*dot(nab, vs[b])))
            for c in range(N):
                if c == a: continue
                rac = r(a, c)
                L -= sp.Rational(1, 2)*ms[a]*ms[b]*ms[c]/(rab*rac)
                L += (qs[a]*qs[b]*ms[c] - sp.Rational(1, 2)*ms[a]*qs[b]*qs[c])/(rab*rac)
    return L
def Dt(f, xs, vs, accs):
    return sum(sp.diff(f, x[i])*v[i] + sp.diff(f, v[i])*a[i] for x, v, a in zip(xs, vs, accs) for i in range(3))

# 1. two-body cross remainder vs the shader's Bažański force
x1, x2, v1, v2 = vec('x1'), vec('x2'), vec('v1'), vec('v2')
m1, m2, q1, q2 = sp.symbols('m1 m2 q1 q2')
xs, vs = [x1, x2], [v1, v2]
syms = list(x1)+list(x2)+list(v1)+list(v2)+[m1, m2, q1, q2]
L = lagrangian(2, xs, vs, [m1, m2], [q1, q2])
r = sp.sqrt(dot(x1-x2, x1-x2)); n = (x1-x2)/r
a1g, a2g = -m2*n/r**2, m1*n/r**2
a1c, a2c = q1*q2*n/(m1*r**2), -q1*q2*n/(m2*r**2)
pv = [sp.diff(L, v1[i]) for i in range(3)]
px = [sp.diff(L, x1[i]) for i in range(3)]
Freq = lambda accs: sp.Matrix([px[i] - Dt(pv[i], xs, vs, accs) for i in range(3)])
F_total, F_gonly = Freq([a1g+a1c, a2g+a2c]), Freq([a1g, a2g])
# Darwin's response to the source's Coulomb acceleration (LW carries it; EM-only, not cross)
LD = -q1*q2/r*(1 - sp.Rational(1, 2)*(dot(v1, v2) + dot(n, v1)*dot(n, v2)))
pvD = [sp.diff(LD, v1[i]) for i in range(3)]
darwin_a2c = -sp.Matrix([sum(sp.diff(pvD[i], v2[j])*a2c[j] for j in range(3)) for i in range(3)])
static_mixed = sp.Matrix([sp.diff((m1+m2)*q1*q2/r**2 - (m1*q2**2 + m2*q1**2)/(2*r**2), x1[i]) for i in range(3)])
# what F_gonly lacks of F_total: the cross terms of order reduction + Darwin's a2c response;
# the static mixed force is in both (it has no accelerations), so the cross remainder is:
cross = (F_total - F_gonly - darwin_a2c) + static_mixed
shader = (q1*q2*(6*m1 + 5*m2) - (q1**2*m2 + q2**2*m1))*(x2 - x1)/r**4
check('two-body cross remainder − shader Bažański', cross - shader, syms)

# 2. extremal bodies: moduli-space form
FE = sp.Rational(3, 2)*m1*m2*dot(v1-v2, v1-v2)/r
check('q = m: L_int − (3/2) m1 m2 |v1−v2|²/r', L.subs({q1: m1, q2: m2}) - FE, syms)

# 3. N = 3 static: Φ/Ψ form, MP, force as pair sum
N = 3
X = [vec(f'X{a}') for a in range(N)]
M = sp.symbols('M0:3'); Q = sp.symbols('Q0:3')
R = lambda a, b: sp.sqrt(dot(X[a]-X[b], X[a]-X[b]))
Phi = [sum(M[b]/R(a, b) for b in range(N) if b != a) for a in range(N)]
Psi = [sum(Q[b]/R(a, b) for b in range(N) if b != a) for a in range(N)]
Ltri = sum((Q[a]*Q[b]*M[c] - sp.Rational(1, 2)*M[a]*Q[b]*Q[c] - sp.Rational(1, 2)*M[a]*M[b]*M[c])/(R(a, b)*R(a, c))
           for a in range(N) for b in range(N) for c in range(N) if b != a and c != a)
Lpp = sum(-sp.Rational(1, 2)*M[a]*(Phi[a]**2 + Psi[a]**2) + Q[a]*Phi[a]*Psi[a] for a in range(N))
syms3 = [s for x in X for s in x] + list(M) + list(Q)
check('triple sums − (−½Σm(Φ²+Ψ²) + ΣqΦΨ)', Ltri - Lpp, syms3)
check('MP: L_static,1PN at q = m', Lpp.subs({Q[a]: M[a] for a in range(N)}), syms3)
Fg = sp.Matrix([sp.diff(Lpp, X[0][i]) for i in range(3)])
Fp = sp.zeros(3, 1)
for c in range(1, N):
    g = sp.Matrix([sp.diff(1/R(0, c), X[0][i]) for i in range(3)])
    coef = (-M[0]*Phi[0]*M[c] - M[0]*Psi[0]*Q[c] + Q[0]*Psi[0]*M[c] + Q[0]*Phi[0]*Q[c]
            - M[c]*Phi[c]*M[0] - M[c]*Psi[c]*Q[0] + Q[c]*Psi[c]*M[0] + Q[c]*Phi[c]*Q[0])
    Fp += coef*g
check('static force − pair sum over (m, q, mΦ, mΨ, qΦ, qΨ)', Fg - Fp, syms3)

# 4. Noether momentum and energy (two-body, exact kinetics)
Lfull = L - m1*sp.sqrt(1 - dot(v1, v1)) - m2*sp.sqrt(1 - dot(v2, v2))
g1, g2 = 1/sp.sqrt(1 - dot(v1, v1)), 1/sp.sqrt(1 - dot(v2, v2))
P = sp.Matrix([sp.diff(Lfull, v1[i]) + sp.diff(Lfull, v2[i]) for i in range(3)])
S = v1 + n*dot(n, v1) + v2 + n*dot(n, v2)
P_claim = m1*g1*v1 + m2*g2*v2 - (m1*m2/(2*r))*S + (q1*q2/(2*r))*S
check('P − [Σmγv − ½(m1m2/r)Σ(v + n n·v) + ½(q1q2/r)Σ(v + n n·v)]', P - P_claim, syms)
E = sum(dot(vv, sp.Matrix([sp.diff(Lfull, vv[i]) for i in range(3)])) for vv in (v1, v2)) - Lfull
E_claim = (m1*g1 + m2*g2 - m1*m2/r + q1*q2/r
    + (m1*m2/r)*(sp.Rational(3, 2)*(dot(v1, v1) + dot(v2, v2)) - sp.Rational(7, 2)*dot(v1, v2) - sp.Rational(1, 2)*dot(n, v1)*dot(n, v2))
    + (q1*q2/(2*r))*(dot(v1, v2) + dot(n, v1)*dot(n, v2))
    + m1*m2*(m1 + m2)/(2*r**2) - (m1 + m2)*q1*q2/r**2 + (m1*q2**2 + m2*q1**2)/(2*r**2))
check('E − claimed 1PN energy', E - E_claim, syms)
