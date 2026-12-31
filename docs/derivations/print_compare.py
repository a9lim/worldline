# The two-body static sector against print.
# 1. Hohmann, Järv, Kuusk, Randla 2013 (arXiv:1309.0031v2; erratum PRD 89 069901), Jordan frame,
#    S = (1/2κ²)∫√−g̃ [ΨR̃ − ω(Ψ)/Ψ (∂Ψ)² − 2κ²V(Ψ)]. Our Einstein frame (G = 1):
#    (1/16π)∫√−g [R − 2(∂φ)² − 2μ²φ²], matter on g̃ = A²g with A = 1 + αφ, α² = g. The map:
#    Ψ = A^{−2}; the Einstein-frame kinetic term (2ω+3)/(2Ψ²)(∂Ψ)² = 2(∂φ)² gives ω(Ψ), and
#    −2κ²V/Ψ² = −2κ²μ²φ²/8π... i.e. V(Ψ) = Ψ²μ²φ(Ψ)²/8π (sympy below).
#    Then their test-body energy E/m = √(−g̃₀₀) at O(U²), G_eff²(β − ½), against ours,
#    ½ + g e^{−x} + g B(x) (the static H of a test mass at the 1PN order, seagull and bulk).
# 2. Diedrichs, Schmitt, Sagunski 2023 (arXiv:2311.04274) eq. (64): 8Gq₁q₂ = g m₁m₂; their
#    A-term and C-term against ours, c₃ = p = 0 here.
import sympy as sp
import mpmath as mp
from closed_forms import A, C, B
import numpy as np

print('1. Hohmann et al. mapping (sympy)')
psi, g, mu, al = sp.symbols('psi g mu alpha', positive=True)
Psi = 1 + psi
phi = (Psi**sp.Rational(-1, 2) - 1) / al                     # Ψ = (1 + αφ)^{−2}
dphi = sp.diff(phi, psi)
omega = sp.simplify((4 * Psi**2 * dphi**2 - 3) / 2)          # (2ω+3)/(2Ψ²) = 2 (dφ/dΨ)²
om0 = sp.simplify(omega.subs(psi, 0)); om1 = sp.simplify(sp.diff(omega, psi).subs(psi, 0))
V = sp.series(Psi**2 * mu**2 * phi**2 / (8 * sp.pi), psi, 0, 4).removeO()
V2 = V.coeff(psi, 2); V3 = V.coeff(psi, 3)
kap2 = 8 * sp.pi
mpsi2 = sp.simplify(4 * kap2 * V2 / (2 * om0 + 3))
sub = {al: sp.sqrt(g)}
print('   ω₀ =', sp.simplify(om0.subs(sub)), '  ω₁ =', sp.simplify(om1.subs(sub)), '  V₃/V₂ =', sp.simplify(V3 / V2),
      '  m_ψ² =', sp.simplify(mpsi2.subs(sub)))
x = sp.symbols('x', positive=True)
Geff = 1 + sp.exp(-x) / (2 * om0 + 3)
print('   G_eff =', sp.simplify(Geff.subs(sub)), '   V₃ bracket (V₃/V₂ − 1/Ψ₀ − ω₁/(2ω₀+3)) =',
      sp.simplify((V3 / V2 - 1 - om1 / (2 * om0 + 3)).subs(sub)))
w = sp.lambdify(g, (om0.subs(sub), om1.subs(sub), (V3 / V2).subs(sub)))


def theirs(xv, gv):
    """G_eff²(β − ½), their eq. (36) in full, Ψ₀ = 1, with ω₀, ω₁, V₃/V₂ from the map above."""
    o0, o1, v32 = (float(t) for t in w(gv)); k = 2 * o0 + 3
    G = 1 + mp.e**(-xv) / k
    br = 0.5 * mp.e**(-2 * xv) + (xv + mp.e**xv) * mp.ei(-2 * xv) - mp.e**(-xv) * mp.log(xv) \
        + 3 / (2 * k) * (v32 - 1 - o1 / k) * (mp.e**xv * mp.ei(-3 * xv) - mp.e**(-xv) * mp.ei(-xv))
    beta = 1 + o1 * mp.e**(-2 * xv) / (G**2 * k**3) - xv / (G**2 * k) * br
    return G**2 * (beta - 0.5)


print('   x      g     theirs − ours            (γ + ln 2) g x e^{−x}')
for gv in (1.0, 14.0, 0.01):
    for xv in (0.1, 0.5, 1.0, 2.0, 4.0):
        ours = 0.5 + gv * np.exp(-xv) + gv * B(xv)
        d = float(theirs(xv, gv)) - ours
        print(f'  {xv:4}  {gv:5}   {d:+.10e}   {-(np.euler_gamma + np.log(2)) * gv * xv * np.exp(-xv):+.10e}')

print('\n2. Diedrichs, Schmitt, Sagunski eq. (64), G = 1, q_i² = g m_i²/8 (from 8q₁q₂ = g m₁m₂)')
print('   x      A-term: −L·r²/(g Σ M_b m_c²)   A(x)        C-term: −L·r²/(g m₁m₂M)   C(x) − γ x e^{−x}')
for xv in (0.1, 0.5, 1.0, 2.0, 4.0):
    r = 1.0; ms = xv
    LA = 4 * ms * (1 / 8) / r * (mp.e**(-2 * xv) + 2 * xv * mp.ei(-2 * xv))        # per g Σ M_b m_c²
    LC = -8 * ms * (1 / 8) / r * (mp.log(2 * xv) * mp.e**(-xv) - mp.ei(-2 * xv) * mp.e**xv)
    print(f'  {xv:4}   {float(-LA * r):+.12f}   {A(xv):+.12f}     {float(-LC * r):+.12f}   {C(xv) - np.euler_gamma * xv * np.exp(-xv):+.12f}')
print('   their eq. (65): M_phys = M + m_s q²/(8π M_Pl²), M_Pl² = 1/32π  →  M + ½ g μ m²  (our cloud tail)')
