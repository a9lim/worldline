"""§11: the delayed fields' column.

1. P_D = v_o·(∂L/∂x_o − d/dt ∂L/∂v_o) for L's pair term −qqK + ½qq[K v_o·v_s + g3 (v_o·r)(v_s·r)]
   equals the closed form pair-force.wgsl darwinPower evaluates, through the kernel's relations
   K′ = −ρ g3, g3′ = −ρ g5 (sympy on two kernels, 1/ρ and a Plummer softening, at random points
   of two arbitrary paths).
2. P_D(o←s) + P_D(s←o) = −dU/dt for Darwin's energy U = qqK + ½qq[K c + g3 a b] along any motion,
   the accelerations arbitrary (random points).
3. The exact rotating dipole (±q on a circle of radius r at speed v): the column's rate
   2(P_D − P_LW), the partner's field Liénard–Wiechert's from its delayed state, against the
   charges' own Larmor light 2·(2/3)γ⁴q²a². The ratio → 1 as v → 0 (the compact limit, where the
   two together are (2/3)|Σ q a|²) and falls as (kd)² = (2v)² grows: 0.953 at v = 0.1.
"""
import random
import sympy as sp
import mpmath as mp

t = sp.symbols('t')
xo = sp.Matrix([sp.Function('xo1')(t), sp.Function('xo2')(t)])
xs = sp.Matrix([sp.Function('xs1')(t), sp.Function('xs2')(t)])
vo, vs = xo.diff(t), xs.diff(t)
q = sp.symbols('q')                      # qq, the product of the charges
rho = sp.symbols('rho', positive=True)
# Two kernels, the bare 1/ρ and a Plummer softening, each with g3 = −K′/ρ and g5 = −g3′/ρ, the
# compact kernel's relations; what holds for both holds for any K through those relations
KERNELS = {'1/rho': 1 / rho, 'Plummer': 1 / sp.sqrt(rho**2 + sp.Rational(7, 10))}

r = xs - xo
R = sp.sqrt(r.dot(r))
a, b, c = vo.dot(r), vs.dot(r), vo.dot(vs)
A = vs.diff(t)
rd = vs - vo
e = r.dot(rd)

vsym = [sp.Symbol(f'vo{i}') for i in (1, 2)]
xsym = [sp.Symbol(f'xo{i}') for i in (1, 2)]


def at_random(expr, seed):
    """expr at a random point of the two paths: positions, velocities, accelerations, jerks."""
    rnd = random.Random(seed)
    vals = {}
    for f in (xo[0], xo[1], xs[0], xs[1]):
        for k in (3, 2, 1, 0):
            vals[f.diff(t, k) if k else f] = sp.Float(rnd.uniform(-2, 2))
    e2 = expr
    for k in (3, 2, 1, 0):
        e2 = e2.subs({key: val for key, val in vals.items() if (key.args[1][1] if isinstance(key, sp.Derivative) else 0) == k})
    return sp.N(e2.subs(q, sp.Float(0.37)))


for name, Kexpr in KERNELS.items():
    g3expr = -sp.diff(Kexpr, rho) / rho
    g5expr = -sp.diff(g3expr, rho) / rho
    K, g3, g5 = (f.subs(rho, R) for f in (Kexpr, g3expr, g5expr))
    L = -q * K + q / 2 * (K * c + g3 * a * b)
    U = q * K + q / 2 * (K * c + g3 * a * b)

    # 1. Euler–Lagrange power on the observer, v_o·(∂L/∂x_o − d/dt ∂L/∂v_o)
    subs_in = {**{vo[i]: vsym[i] for i in range(2)}}
    Lsym = L.subs(subs_in).subs({xo[i]: xsym[i] for i in range(2)})
    back = {**{xsym[i]: xo[i] for i in range(2)}, **{vsym[i]: vo[i] for i in range(2)}}
    dLdx = sp.Matrix([sp.diff(Lsym, xsym[i]) for i in range(2)]).subs(back)
    dLdv = sp.Matrix([sp.diff(Lsym, vsym[i]) for i in range(2)]).subs(back)
    PD_el = vo.dot(dLdx - dLdv.diff(t))

    # The closed form darwinPower evaluates: A the source's acceleration; the observer's own is absent
    PD_closed = (-q * g3 * a + q / 2 * (g5 * a**2 * b - g3 * vo.dot(vo) * b)
                 - q / 2 * (-g3 * e * c + K * vo.dot(A) - g5 * e * a * b + g3 * vo.dot(rd) * b
                            + g3 * a * (A.dot(r) + vs.dot(rd))))
    ok1 = max(abs(at_random(PD_el - PD_closed, s)) for s in range(5))

    # 2. the pair's two powers sum to −dU/dt
    swap = {**{xo[i]: xs[i] for i in range(2)}, **{xs[i]: xo[i] for i in range(2)}}
    PD_other = PD_closed.subs(swap, simultaneous=True)
    ok2 = max(abs(at_random(PD_closed + PD_other + U.diff(t), s)) for s in range(5))
    print(f'{name}: 1. |Euler–Lagrange − closed form| {float(ok1):.1e}; 2. |P_D + P_D′ + dU/dt| {float(ok2):.1e}')

# 3. the exact rotating dipole
mp.mp.dps = 30


def dipole(qc, rad, v):
    w, acc = v / rad, v * v / rad
    g = 1 / mp.sqrt(1 - v * v)
    def at(ph):
        return ([rad * mp.cos(ph), rad * mp.sin(ph)], [-v * mp.sin(ph), v * mp.cos(ph)], [-acc * mp.cos(ph), -acc * mp.sin(ph)])
    dot = lambda u, z: u[0] * z[0] + u[1] * z[1]
    ox, ov, _ = at(0)
    tr = mp.findroot(lambda s: s + mp.sqrt(sum((ox[i] - at(w * s + mp.pi)[0][i]) ** 2 for i in (0, 1))), -2 * rad)
    sx, sv, sa = at(w * tr + mp.pi)
    Rr = -tr
    n = [(ox[i] - sx[i]) / Rr for i in (0, 1)]
    k3 = 1 / (1 - dot(n, sv)) ** 3
    nb = [n[i] - sv[i] for i in (0, 1)]
    cz = nb[0] * sa[1] - nb[1] * sa[0]
    E = [-qc * (nb[0] * (1 - v * v) * k3 / Rr**2 + n[1] * cz * k3 / Rr),
         -qc * (nb[1] * (1 - v * v) * k3 / Rr**2 - n[0] * cz * k3 / Rr)]
    pLW = qc * dot(ov, E)
    px, pv, pa = at(mp.pi)
    rr = [px[i] - ox[i] for i in (0, 1)]
    rh = mp.sqrt(dot(rr, rr))
    Kk, G3, G5, qq = 1 / rh, 1 / rh**3, 3 / rh**5, -qc * qc
    aa, bb, cc = dot(ov, rr), dot(pv, rr), dot(ov, pv)
    rdd = [pv[i] - ov[i] for i in (0, 1)]
    ee = dot(rr, rdd)
    pD = (-qq * G3 * aa + qq / 2 * (G5 * aa**2 * bb - G3 * dot(ov, ov) * bb)
          - qq / 2 * (-G3 * ee * cc + Kk * dot(ov, pa) - G5 * ee * aa * bb + G3 * dot(ov, rdd) * bb
                      + G3 * aa * (dot(pa, rr) + dot(pv, rdd))))
    return 2 * (pD - pLW), 2 * mp.mpf(2) / 3 * qc**2 * g**4 * acc**2


print('3. the rotating dipole, q = 0.3, r = 2.25: v, column / photons')
for v in (0.005, 0.02, 0.05, 0.1, 0.2):
    col, ph = dipole(mp.mpf('0.3'), mp.mpf('2.25'), mp.mpf(v))
    print(f'   {v:<6} {mp.nstr(col / ph, 6)}')
