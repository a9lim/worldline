# Worldline's literature

The formulae Worldline takes from print, each as printed with its citation and what the sim uses it
for. What was derived from them here, how it was checked, and what is a choice is in
[DERIVATIONS.md](DERIVATIONS.md), whose sections cite these by number (LITERATURE §6) instead of
restating them. Sections run in the order DERIVATIONS first uses them. "(standard)" marks a
textbook result given without a source. The citations were checked against their live sources,
since an equation number or identifier recalled from memory is often wrong; an entry whose
equations were read in the source says so, as does one known from its abstract alone.

Units are G = c = 1, with r_ab = |x_a − x_b| and n_ab = (x_a − x_b)/r_ab. Sums over b leave out a,
and a pair sum Σ_{a<b} counts each pair once. Where an entry is read in the sim's variables, Φ_a =
Σ_b m_b K(r_ab) and Ψ_a = Σ_b q_b K(r_ab), with K = 1/r for point bodies and §4's kernel otherwise.

## 1. The 1PN Einstein–Maxwell Lagrangian

In harmonic and Lorenz gauge, for N bodies:

    L = Σ_a −m_a√(1 − v_a²)
      + Σ_{a<b} (m_a m_b − q_a q_b)/r_ab
      + Σ_{a<b} (m_a m_b/r_ab)[(3/2)(v_a² + v_b²) − (7/2) v_a·v_b − ½(n_ab·v_a)(n_ab·v_b)]
      + Σ_{a<b} (q_a q_b/2r_ab)[v_a·v_b + (n_ab·v_a)(n_ab·v_b)]
      + (the static 1PN sector)

The lines are exact kinetics, Newton and Coulomb, EIH's velocity terms (Landau and Lifshitz,
eq. 106.17), Darwin, and the static 1PN sector.

- **EIH's static sector** (ibid.), for N bodies: −½Σ_aΣ_bΣ_c m_a m_b m_c/(r_ab r_ac), where b and c
  range over the bodies other than a and may coincide.
- **The static sector with charges, two bodies:**

      −m₁m₂(m₁ + m₂)/2r² + (m₁ + m₂)q₁q₂/r² − (m₁q₂² + m₂q₁²)/2r².

  This is Khalil, Sennett, Steinhoff and Vines 2018 (arXiv:1809.03109, eq. 3.1, with the dilaton
  couplings α_i = β_i = 0), read in its source, and Placidi, Grilli, Orselli and Pegorin 2025
  (arXiv:2509.20432, whose L_mixed is (m₁q₁q₂ − ½m₂q₁²)/r² + (1 ↔ 2)). Placidi et al. note that
  Patil 2020's eq. 30 has the last two signs reversed, a typo its author confirmed.
- **The fields for N bodies.** Julié 2018 (arXiv:1711.10769) writes the 1PN fields as sums over any
  number of bodies in its appendix A, before specializing to two.
- **The N-body Lagrangian** is due to Bażański (Acta Phys. Polon. 15, 1956; 16, 1957) and Barker
  and O'Connell (J. Math. Phys. 18, 1818, 1977; erratum 19, 1231). Neither is open access, so the
  N-body mixed sector of DERIVATIONS §1 is derived, not copied.

**Used for** the whole 1PN theory of DERIVATIONS §1, which completes the static sector for N bodies
and checks it against the two-body form and Julié's fields; the velocity brackets are what §2
softens, and what §4's resummed form keeps as its pair terms.

## 2. Extremal bodies

- **Majumdar–Papapetrou** (standard). Static bodies with q_a = m_a, in any arrangement, are an
  exact Einstein–Maxwell solution, ds² = −U⁻²dt² + U²dx² with U = 1 + Σ_a m_a/|x − x_a|, so extremal
  bodies at rest feel no force at any separation, exactly.
- **Julié's cancellation.** Julié 2018 (§1), specialized to two bodies, shows that for extremal
  bodies everything but (3/2)(m_A m_B/R)|V_A − V_B|² cancels.
- **The moduli space.** The slow motion of extremal holes is free motion on the moduli-space metric
  of Ferrell and Eardley (PRL 59, 1617, 1987).

**Used for** the oracles of DERIVATIONS §1 (the static sector vanishing at q = m, the slow extremal
flyby), MP's survival under softening in §2 and to all orders in §4, and a test body in a
multi-centre MP field, exact under §4's form.

## 3. Active mass (standard)

In isotropic coordinates at 1PN, h_00 = 2U and h_ij = 2Uδ_ij, so a static distribution with
isotropic pressure couples to gravity through ½h_μνT^μν = U(ρ + 3p): it gravitates as ρ + 3p, not
ρ. Its integral over a bound static system is the system's Tolman mass. Two cases recur:

- a traceless stress, such as the electromagnetic field's, has p = ρ/3 and gravitates as 2ρ;
- a scalar field has ρ = ½φ̇² + ½|∇φ|² + V and isotropic pressure p = ½φ̇² − ⅙|∇φ|² − V, so
  ρ + 3p = 2φ̇² − 2V.

**Used for** the weight 2 of field energy in DERIVATIONS §1's mixed sector, the fields' gravity
in §7 (their coupling to Φ, and the walls' negative active mass), and the massive scalar's vertex
and a bound pair's Tolman mass in §9.

## 4. The cubic-spline kernel

K is the potential of GADGET's cubic-spline density (Springel, Yoshida and White 2001,
arXiv:astro-ph/0003162; Springel 2005, arXiv:astro-ph/0505010), with full support h, so it is
exactly 1/r for r ≥ h. With u = r/h:

    h·K = 14/5 − (16/3)u² + (48/5)u⁴ − (32/5)u⁵                      0 ≤ u < ½
    h·K = 16/5 − 1/(15u) − (32/3)u² + 16u³ − (48/5)u⁴ + (32/15)u⁵    ½ ≤ u < 1

**Used for** every pair law's softening, with h_ab = R_a + R_b so that softening starts at contact.
DERIVATIONS §2 applies it to the Lagrangian rather than force by force and derives the velocity
kernels from it; `two_pass.py` integrates the spline density back to both pieces.

## 5. The near zone's present position

- (standard) The field of a charge in uniform motion points from its present position, the one its
  delayed state extrapolates to at uniform velocity.
- Carlip 2000 (Aberration and the Speed of Gravity, Phys. Lett. A 267, 81; arXiv:gr-qc/9909087, the
  identifier checked against arXiv 2026-12-31): by its abstract, in general relativity aberration is
  almost exactly cancelled by velocity-dependent interactions, for an accelerating mass too, so the
  near-zone pull points nearly at the extrapolated present position.

**Used for** what a removed body acts from until its last light passes (DERIVATIONS §3): its death
state continued in uniform motion, with gravity's fuller extrapolation, which adds acceleration
terms, left at higher order.

## 6. Reissner–Nordström in isotropic coordinates (standard)

A hole of mass M and charge Q, at isotropic radius r, with Φ = M/r and Ψ = Q/r:

    ds² = −A dt² + B dx²,    A = (1 − (Φ² − Ψ²)/4)²/S²,    B = S²,    S = (1 + Φ/2)² − Ψ²/4,

and electrostatic potential Q/R = Ψ/S, where R = rS = r + M + (M² − Q²)/4r is the areal radius, so
r = [(R − M) + √((R − M)² − (M² − Q²))]/2. Q = 0 is Schwarzschild, R = r(1 + M/2r)².

- **Schwarzschild's radii**, areal: the horizon at 2M, the photon sphere at 3M, the marginally
  bound orbit at 4M, the ISCO at 6M. The unstable circular orbits span 3M < R < 6M, and light is
  captured within impact parameter 3√3M, which doesn't depend on coordinates.
- **Reissner–Nordström's radii**, areal: the photon sphere at R_ph = [3M + √(9M² − 8Q²)]/2, and the
  ISCO on the cubic MR³ − 6M²R² + 9MQ²R − 4Q⁴ = 0.

**Used for** DERIVATIONS §4: each body moves as a test body in this metric, with Φ and Ψ summed over
the other bodies, and a hole's radius is its isotropic photon sphere, at which contact becomes
capture. `resummed.py` checks the ISCO and Schwarzschild's radii against the resummed form.

## 7. Störmer–Verlet for a general Hamiltonian

For H(q, p), separable or not (Hairer, Lubich and Wanner, *Geometric Numerical Integration*), with
step Δt:

    p_{n+½} = p_n − ½Δt ∂_qH(q_n, p_{n+½})
    q_{n+1} = q_n + ½Δt [∂_pH(q_n, p_{n+½}) + ∂_pH(q_{n+1}, p_{n+½})]
    p_{n+1} = p_{n+½} − ½Δt ∂_qH(q_{n+1}, p_{n+½})

It is symplectic and second order; when H isn't separable the first two stages are implicit.

**Used for** the canonical route of DERIVATIONS §4, the reference integrations of §9 (`binary.py`,
`strong.py`) beside which the sim's explicit kick and midpoint drift are measured, and the split
behind §5's second deposit of the Higgs's source.

## 8. Binaries past 1PN

- **GR's circular-orbit energy** (standard), gauge-invariant, with x = (Mω)^{2/3} and ν = μ/M:

      E/μ = −(x/2)[1 + c₁x + c₂x² + …],    c₁ = −(3/4 + ν/12),    c₂ = −(27/8 − 19ν/8 + ν²/24),

  so c₂ = −3.375 in the test limit, −3.18 at ν = 0.083 and −2.78 at equal masses.
- **Effective one-body theory** (Buonanno and Damour 1999, arXiv:gr-qc/9811091) is the established
  symmetric map of the two-body problem onto a test body, deforming the metric by ν.
- **ADM's 2PN Hamiltonian at p = 0** (Buonanno and Damour 1999, eq. 2.6c): the static energy's 2PN
  term is −m₁m₂(m₁² + 5m₁m₂ + m₂²)/4r³, which is −(1 + 3ν)/4q³ per μ in their reduced variables.
  ADM's Hamiltonian has a transverse-traceless part from 2PN on.
- **Brill–Lindquist** (Phys. Rev. 131, 471, 1963): exact data for two holes momentarily at rest,
  conformally flat with ψ = 1 + α₁/2r₁ + α₂/2r₂. The energy is α₁ + α₂, and each hole's mass, at its
  own inner asymptotic end, is m_a = α_a(1 + α_b/2r).

**Used for** DERIVATIONS §4's measure of the resummed form past 1PN: its c₂ against GR's
(`binding.py`), and its static energy against Brill–Lindquist's and ADM's (`brill_lindquist.py`).

## 9. The pion's mass

Gell-Mann, Oakes and Renner (Phys. Rev. 175, 2195, 1968) give m_π² ∝ m_q⟨q̄q⟩.

**Used for** Yukawa's range under the Higgs (DERIVATIONS §6): the quark masses scale with the vev,
so at a fixed condensate the range follows φ.

## 10. The semiclassical Green's function

At leading WKB order the static Green's function of −∇² + μ(x)² is A·e^{−∫μ dl}, the exponent being
the line integral along the path that minimizes it. The semiclassical Green's function is in
Richardson, Bauer and Thoss 2015 (arXiv:1508.04919).

**Used for** the pair rule of DERIVATIONS §6: one range per pair, the mean of the two bodies', and
its first-order cancellation, checked there for a linear profile.

## 11. Scalar exchange at O(v²)

Chen, Tu and Wang 2021 (arXiv:2111.00211), the linear coupling:

- **The theory (standard).** The matter action is −∫(m + gφ)dτ, with φ sourced by g√(1 − v²)δ
  (their eqs. 43, 49), so the static energy is exactly pairwise, −Σ g m_a m_b K_Y, the sim's
  Newtonian Yukawa.
- **Two bodies.** The Lagrangian is their eq. (63), whose velocity terms are scalar Breit, and its
  O(1/c²) Hamiltonian eq. (65):

      H = Σ√(m_a² + p_a²) + V₀ − p₁V₀p₁/2m₁² − p₂V₀p₂/2m₂² + [p₁V₀p₂ + (p₁·r)(V₀′/r)(r·p₂)]/2m₁m₂,

  V₀ = −g m₁m₂K_Y. (The code's comments cite "eq. 59"; in the version on arXiv now that is a step of
  the field expansion, and (63) is the Lagrangian.)
- **A test body is exact to all orders in v:** L = −m(1 − Y)√(1 − v²), Y = g Σ_b m_b K_Y, so
  H = √(m²(1 − Y)² + p²). Its inertia vanishes at Y = 1 and is negative past it.

**Used for** Yukawa's velocity terms under Relativity: scalar Breit's kernel shape in DERIVATIONS
§2, order-reduced scalar Breit before §9 and still with gravity on, and §9's Hamiltonian, which
reduces to (63) at O(g v²) and to the exact test body below Y = ½.

## 12. Gravity and a scalar at 1PN

Damour and Esposito-Farèse; Khalil, Sennett, Steinhoff and Vines 2018 (arXiv:1809.03109, eq. 3.1
at q = 0, read in source):

    L ⊃ −(m₁m₂/2r²)[(1 + 2α₁α₂)(m₁ + m₂) + m₁α₁²(α₂² + β₂) + m₂α₂²(α₁² + β₁)],

with α = d ln m/dφ and β = dα/dφ. With the scalar's Newtonian term α₁α₂m₁m₂/r read as g m₁m₂K, the
cross term is −g m₁m₂(m₁ + m₂)/r², which is −Σ_a m_aΦ_aY_a for two bodies, and the pure-scalar O(g²)
term vanishes for the linear coupling (α² + β = m″/m = 0). The velocity bracket's α₁α₂ part is
scalar Breit at μ = 0.

**Used for** the seagull of DERIVATIONS §9 (With gravity), which the Hamiltonian's dressed masses
produce and `yukawa_breit.py` checks against this term for three bodies.

## 13. The massive scalar in a 1PN metric

- **The vertex (standard).** The field's action is −(1/8π)∫√−g[g^{μν}∂φ∂φ + μ²φ²]. In isotropic 1PN
  coordinates √−g g^{ij} = δ^{ij} + O(U²), so the gradient term has no 1PN vertex (as for the
  massless field), while √−g = 1 + 2U gives ΔL = −(μ²/4π)∫Uφ² d³x. Equivalently, by §3, a static
  massive field has ρ + 3p = −μ²φ²/4π, a negative active mass, the gradient part's ρ + 3p being
  zero.
- **Diedrichs, Schmitt and Sagunski 2024** (Phys. Rev. D 110, 104073; arXiv:2311.04274, read in
  source) give the two-body 1PN Lagrangian of exactly this theory by EFT diagrams in momentum space,
  eq. (64), with 8Gq₁q₂ = g m₁m₂ in this theory: the seagull, an (M₁q₂² + M₂q₁²) term and a q₁q₂M
  term. App. E shows γ_E present before eq. (66) absorbs it into q_phys, and eq. (65) gives
  M_phys = M + m_s q²/8πM_Pl², which is M + ½gμm² here. Their cubic (c₃) and quadratic (p)
  couplings are zero in this theory.
- **Hohmann, Järv, Kuusk and Randla 2013** (Phys. Rev. D 88, 084054, erratum 89, 069901;
  arXiv:1309.0031v2; read in source) give β(r) for a point mass in a general massive
  scalar-tensor theory, eq. (36), whose Jordan-frame action `print_compare.py` reads as
  S = (1/2κ²)∫√−g̃ [ΨR̃ − ω(Ψ)/Ψ (∂Ψ)² − 2κ²V(Ψ)].

**Used for** the scalar's mass term of DERIVATIONS §9, whose two-body sector it matches (A and C
against DSS, the test body against Hohmann et al. through the frame change) and whose N-body form
and resummation are derived there.

## 14. Rigid rotation at 1PN

- **The binary** (standard): in harmonic coordinates a circular pair of total mass M at separation
  r has ω² = (M/r³)[1 − (3 − ν)M/r].
- **The equilateral triangle** of equal masses, total M and side a: in harmonic coordinates
  ω² = (M/a³)[1 − (73/24)M/a], Ichita, Yamada and Asada 2011 (arXiv:1011.3886, eq. 28:
  57/12 − 41/24 = 73/24).

**Used for** part 4's triangle oracle (DERIVATIONS §10): `triangle.py` reproduces the binary's
coefficient by its own method and the triangle's at 1PN, and the oracle page launches the triangle
at this ω.

## Cited for comparison

Works DERIVATIONS compares against or records searching, without taking a formula from them:

- Tejeda and Rosswog 2013 (arXiv:1303.4068) and Witzany and Lämmerzahl 2017 (arXiv:1601.01034):
  pseudo-Newtonian potentials that keep Newtonian kinetics (DERIVATIONS §4, What it isn't).
- Faye, Jaranowski and Schäfer 2004 (Phys. Rev. D 69, 124029; arXiv:gr-qc/0311018): the skeleton
  Hamiltonian for non-spinning holes, the resummed form's nearest relative found (§4).
