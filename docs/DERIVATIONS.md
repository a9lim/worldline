# Worldline's derivations

The theory behind roadmap step 4, parts 3 to 8, worked out before the code (part 2). This document
is what was derived here: each section says what it builds on, what was derived and how it was
checked, and what is a choice or still open. What it builds on from print, each formula as printed
with its citation and what the sim uses it for, is in [LITERATURE.md](LITERATURE.md), which a
section cites by number (LITERATURE §6) rather than restating; where a check's target is a printed
value, the value stands beside the check with the same pointer. The labels mark provenance:
"derived here" and "checked" for work done here, "(synthesis)" for an argument put together here
from standard pieces, "**Choice.**" and "(speculative)" for what no derivation fixes, and "As
built" for what the code runs and where it departs. Where a search of print came up empty, the
section that made it says what was searched.

A section moves into MODEL.md when its part lands. The checks are the scripts in
`derivations/` (sympy and mpmath, with numpy, scipy and torch for §9's integrations; seconds to
a minute each). They evaluate each claim at random points,
or by how a residual scales with the expansion parameter, so what they establish is the algebra,
not whether a regime applies. Gemini checked the whole document independently on 2026-12-30,
re-deriving it with its own code and opening the sources. Its corrections are folded in: the
boost condition in §2, the Hamiltonian's momenta and signs and the charged capture radius in §4,
two more Higgs faults in §5, and the dilaton's inertial mass in §8. Its reports are not kept in the
repository.

Units are G = c = 1, with r_ab = |x_a − x_b| and n_ab = (x_a − x_b)/r_ab. Sums over b leave out a,
and a pair sum Σ_{a<b} counts each pair once. Two per-body potentials recur,

    Φ_a = Σ_b m_b K(r_ab),    Ψ_a = Σ_b q_b K(r_ab),

with K = 1/r until §2 softens it.

## 1. The 1PN Einstein–Maxwell Lagrangian for N bodies

**From print** (LITERATURE §1): exact kinetics, Newton and Coulomb, EIH's velocity terms and its
static sector for N bodies, Darwin for N bodies, and the static sector with charges for two bodies.
The N-body Lagrangian's sources aren't open access, so its mixed sector is derived here.

**Derived here, checked.** The N-body static sector is EIH's −½Σ_aΣ_bΣ_c m_a m_b m_c/(r_ab r_ac)
plus the mixed Σ_aΣ_bΣ_c (q_a q_b m_c − ½m_a q_b q_c)/(r_ab r_ac). In both, b and c range over the
bodies other than a and may coincide. With Φ and Ψ the whole Lagrangian is

    L = (LITERATURE §1's kinetic, Newton–Coulomb, EIH and Darwin lines)
      − ½ Σ_a m_a(Φ_a² + Ψ_a²) + Σ_a q_a Φ_a Ψ_a

The mixed terms come from one-graviton exchange between the stress tensors,
∝ ∫∫[T^μν T_μν − ½T T]/|x − y|. The electromagnetic stress is traceless, so its cross term with a
mass carries weight 2 against a mass's ½: field energy gravitates as ρ + 3p = 2ρ (LITERATURE §3).
Then the identity ∇φ_a·∇φ_b = ½∇²(φ_aφ_b) + 2π(q_bφ_aδ_b + q_aφ_bδ_a) turns the overlap integral of
two Coulomb fields into the star-shaped products of 1/r's. The self-energy and c = a cases were set
by regularization. It reduces to the printed two-body form (LITERATURE §1) and vanishes for
extremal bodies (below), and Gemini, substituting the N-body static fields of Julié's appendix A
(LITERATURE §1) into a third body's Lagrangian, reproduced every distinct three-body term with its
sign and coefficient. The compact form, with Φ and Ψ, is a rewriting of the triple sums
(`pn1n.py`).

**The force as a pair sum (derived, checked).** The static sector's force on a is

    Σ_c ∇_a K(r_ac) · C_ac,    C_ac = α_a m_c + β_a q_c + α_c m_a + β_c q_a,
    α_a = q_aΨ_a − m_aΦ_a,     β_a = q_aΦ_a − m_aΨ_a.

α and β vanish for an extremal body (q = m, Ψ = Φ). So it takes two passes, the first for Φ, Ψ, α
and β per body and the second a single pair sum. The whole N-body force fits the same shape,
order reduction included. Pass one also stores each body's Newtonian-plus-Coulomb acceleration
a_b, which the reduction reads. Against direct Euler–Lagrange for three charged bodies the two-pass
form agrees to 8·10⁻¹⁶ relative (`two_pass.py`).

**The shaders' two-body force (checked).** In `shared-1pn.wgsl` the mixed force is [q_o q_s(6m_o +
5m_s) − (q_o² m_s + q_s² m_o)]·r/r⁴, with o the observer, s the source and r = source − observer.
That is ∂L_mixed/∂x_o plus a cross term of EIH's order reduction, −(4m_o + 3m_s)q_o q_s n/r³ with n
= observer − source. The cross term comes from 3(m_o m_s/r)a_o and −(m_o m_s/2r)(7a_s + n(n·a_s)),
evaluated with the Coulomb parts of the accelerations. Darwin's own reduction, its response to the
source's whole acceleration (gravitational part included), is left to Liénard–Wiechert under
Relativity, since it reads the source's world line. Going to N bodies adds the three-body terms and
has the reduction read every body's combined acceleration (`pn1n.py`).

**Energy and momentum (checked for two bodies; the N-body forms are the same sums).** These are
the Noether quantities of L:

    P = Σ_a m_aγ_a v_a − ½Σ_{a<b} [(m_a m_b − q_a q_b)/r_ab] [v_a + v_b + n_ab(n_ab·(v_a + v_b))]
    E = Σ_a m_aγ_a − Σ_{a<b} (m_a m_b − q_a q_b)/r_ab + (EIH's and Darwin's velocity lines, as in L)
        + ½Σ_a m_a(Φ_a² + Ψ_a²) − Σ_a q_aΦ_aΨ_a

A term quadratic in velocities enters E with its own sign, and a static term enters with its sign
flipped. P absorbs the static pair's F₁ + F₂ = m₁m₂(m₁ − m₂)/r³, as Darwin's field momentum already
does for charges.

**Oracles.**
- *Majumdar–Papapetrou:* with q_a = m_a for every body, the static sector vanishes identically,
  −½Σm(2Φ²) + ΣmΦ² = 0, and Newton cancels Coulomb pair by pair. Any static arrangement of extremal
  bodies feels no force, three-body terms included, as in GR's Majumdar–Papapetrou solutions
  (LITERATURE §2).
- *Slow extremal motion:* at q = m the whole two-body interaction is (3/2)m₁m₂|v₁ − v₂|²/r, as Julié
  found (LITERATURE §2). In the centre-of-mass frame, L = −M + ½μv²(1 + 3M/r) + (1 − 3ν)μv⁴/8
  with ν = μ/M. That is free motion on Ferrell and Eardley's moduli-space metric (LITERATURE §2), and the
  conserved energy is E = Σm_aγ_a + (3/2)(m₁m₂/r)|v₁ − v₂|². At q = m no electric dipole radiates
  (Σq x = Σm x is the centre of mass), so under Liénard–Wiechert the reaction starts at quadrupole
  order and the oracle is clean to 1PN.

## 2. The compact kernel and the softened Lagrangian

**Choice.** K is the potential of GADGET's cubic-spline density (LITERATURE §4), with full support
h, so it is exactly 1/r for r ≥ h. A pair's h_ab is R_a + R_b, so softening starts at contact.
Integrating the spline density reproduces both of its pieces (`two_pass.py`). The kernel is applied
to the Lagrangian rather than force by force. That puts one softened theory behind every term, so
its forces conserve its energy, which separate per-force kernels wouldn't guarantee.

**Derived here, checked: the velocity kernels follow from K.** Write the O(v²) cross terms with a
second radial kernel W, so that (v_a·∇_a)(v_b·∇_b)W = −(W′/r) v_a·v_b − (W″ − W′/r)(n·v_a)(n·v_b).
Boost consistency at O(v²) fixes it:

    W′(r) = r K(r),    so (v_a·∇_a)(v_b·∇_b)W = −K v_a·v_b − rK′ (n·v_a)(n·v_b).

A pair moving together at v has to have the rest-frame interaction divided by γ, K(r′)/γ with
r′² = r² + γ²(v·r)². Expanding to O(v²) gives K − ½Kv² + ½rK′(n·v)², which matches only when
W′ = rK (`two_pass.py`, for any K), and Gemini's infinitesimal-boost check with v_a ≠ v_b gives
the same condition for EIH and Darwin alike. Per pair, the velocity sectors are

    EIH:    m_a m_b [(3/2)(v_a² + v_b²)K − (7/2) v_a·v_b K + ½ rK′ (n·v_a)(n·v_b)]
    Darwin: (q_a q_b/2)[K v_a·v_b − rK′ (n·v_a)(n·v_b)]

These reduce to LITERATURE §1's brackets where K = 1/r, so they are exactly point-like beyond
contact, with no second spline: −rK′ is K's enclosed fraction over r. Scalar Breit (LITERATURE §11)
already has this shape, since for Yukawa −rK′ = (1 + μr)K. The forces are C¹ for the spline, and the
softened momentum is §1's P with K(v_a + v_b) − rK′ n(n·(v_a + v_b)) in its pair terms.

The tempting ∇²W = 2K comes from a form factor F(k²)/(k² − ω²) fixed in the lab frame, a smeared
body that doesn't contract. It leaves a tail W = r + 3h²/(40r) beyond contact, from the spline's
second moment ⟨s²⟩ = 9h²/40. The covariant form factor F(k² − ω²)/(k² − ω²) gives W′ = rK.

**Majumdar–Papapetrou survives softening** when gravity and electromagnetism share K. The static
sector vanishes at q = m for any K, as Newton against Coulomb does. At q = m the rK′ terms of EIH
and Darwin cancel (+½ against −½), leaving (3/2)K|v_a − v_b|²: K alone softens the moduli metric.

**Liénard–Wiechert shares the kernel (proposed; checked for uniform motion only).** The field is
now softened by σ³ = R³/(R² + ε²)^{3/2} of the lab-frame delayed distance R, whose static limit
is Plummer's. The covariant choice scales it by the spline's enclosed fraction f(s) = −s²K′(s) of
the invariant s = u·R = γR(1 − n·β), the distance to the field point in the source's rest frame.
For a uniformly moving source the field of a softened charge is then the boosted rest-frame field
exactly, because the boost is linear and f is a scalar. So its near-zone limit is the Darwin
bracket above, and it is the point field beyond contact. A softening that depends on R rather than
u·R has an O(v) time-odd part, which is MODEL's known fault (a time-odd force within about 2ε).
The covariant softening removes it for smooth motion. Accelerated sources inside contact are
unchecked, and the moduli oracle measures what is left.

## 3. The near-zone sums: the gate, transients, the tree

- **The gate.** Source b acts on a at time t once light from b's creation has reached a, that is
  t − t_b,c ≥ |x_a − x_b,c|. A removed body acts until light from its removal has passed,
  t − t_b,d < |x_a − x_b,d|. On a torus the distance is the minimum image, the first light to
  arrive. An opening's bodies and loaded bodies are born at −∞.
- **What a removed body acts from:** its death state continued in uniform motion,
  x_b,d + v_b,d(t − t_b,d), with m, q and v frozen. The near-zone field is a delayed field
  re-expanded about the source's present position, and the present position that the last light
  implies is its uniform extrapolation (Carlip 2000; LITERATURE §5). Gravity's fuller
  extrapolation adds acceleration terms of higher order.
- **One-way transients.** Gates open at different times in the two directions. A body spawned among
  old ones feels them at once, since their light has always been there, but acts on each only when
  its own light arrives. Until then Newton's third law fails, as it physically does: the momentum
  is in the creation flash. A Lagrangian can't hold a one-way pair. So during the transient each
  term acts only on bodies the light has reached, and every Φ sums only the sources that have
  arrived. A pair's energy enters the ledger once its gate is open both ways. Until then the
  one-way force's work is metered as its own column, and so is the jump in the booked pair energy
  when the second gate opens (MODEL, Aims 3). The three-body terms are ambiguous during a transient
  by an amount of 1PN size, lasting at most one light crossing.
- **The tree.** A node's aggregate can't carry a gate that depends on each observer's distance. A
  body joins the tree once its creation light has crossed the domain, t − t_c ≥ D, and until then
  it is summed pairwise with its gate. D is the largest separation two bodies can have: the box
  diagonal with walls or despawning edges, half of it on a torus. A removed body's continuation
  stays pairwise until its last light has crossed the domain, and is then dropped. Hand-spawned
  bodies are few, and an opening's bodies are in the tree from the start.
- **Aggregates at monopole order (derived from the two-pass force).** EIH reads, per source, m,
  m v, m v⊗v (the full symmetric tensor, since d/dt of ∂L/∂v_a contains (n·v_b)v_b), mΦ for the G²
  terms and m a for the reduction. Charges add q and the α, β of §1. Under Relativity, charges are
  summed pairwise for Liénard–Wiechert anyway, so their mixed terms can ride that loop. The tree
  then needs only neutral sources, for which α = −mΦ and β = −mΨ: Σm, Σmv, Σmv⊗v, ΣmΦ, ΣmΨ, Σma.
- **Monopole error.** Mass has no dipole about a node's centre of mass, so Newton's error is O(θ²).
  The other aggregates have no such cancellation: Σm(x − X)⊗v carries the node's angular momentum,
  and ΣmΦ, ΣmΨ and Σma have dipoles too. Their error is O(θ) of terms already of 1PN size, so
  against Newton it is θ·(1PN) beside θ², below the Newtonian truncation while the 1PN terms are
  smaller than θ.
- **As built (2026-12-31, `near-tree.wgsl`).** The Hamiltonian of §4 needs no accelerations, so
  the list shrank: a node carries Σm, Σq, Σm u (u the velocity in the metric at the force's time;
  at the midpoint, of the kicked momenta), ΣJ, Σμ, the static weights Σλ and Σκ, the mass-weighted
  means of Φ and Ψ, its count and its largest radius. The pairs' velocity terms m_a m_c v_aᵀM v_c
  and D are linear in m_c v_c, so Σm u carries them with no tensor; what is quadratic in a source,
  scalar Breit's v_c⊗v_c and the terms quadratic in its mass (the shared well's share of its own
  background, Breit's order-reduced terms, the tidal coupling), reads the node's mean velocity and
  mean body m̄ = M/count, exact when the bodies are alike. A body joins once
  (t − t_c)·a ≥ 2(W + H), the bound past which `nearSource` already skips its gate, a little past
  the diagonal; every removed body stays pairwise, and its own gate drops it. Measured against
  pairwise among 2000 bodies: the force 2.1·10⁻⁵, 3.7·10⁻⁴ and 1.0·10⁻³ rms at θ = 0.1, 0.3, 0.5,
  and Φ 3.7·10⁻⁵, 6.3·10⁻⁴, 1.5·10⁻³, both about θ²; D 2.7·10⁻³, 1.5·10⁻², 2.9·10⁻², closer to
  linear, the dipole the monopole drops.

## 4. Holes: a resummed Lagrangian

**Derived here, checked; its accuracy for comparable masses beyond 1PN is open.** Each body moves
as a test body in the Reissner–Nordström metric, in isotropic coordinates (LITERATURE §6), set by
the potentials of the others. LITERATURE §1's pair velocity terms are kept as they are:

    L = Σ_a [−m_a√(A_a − B_a v_a²) − q_aΨ_a/S_a] − ½Σ_a m_aΦ_a + ½Σ_a q_aΨ_a + (pair velocity terms)

A, B, S and the potential Ψ/S are the metric's, read at (Φ_a, Ψ_a) in place of the single hole's
(M/r, Q/r); A = N²/S² with N = 1 − (Φ² − Ψ²)/4. The two −½, +½ sums correct the leading order,
where each pair would otherwise count twice. What `resummed.py` and `triangle.py` establish:

- **1PN for N bodies, charged:** for three bodies at random masses, charges, positions and
  velocities, L − L_§1 shrinks as ε⁸ when masses and charges scale as ε² and velocities as ε, so
  it agrees with §1 through 1PN. The single-body terms of EIH (the kinetic expansion,
  (3/2)Σm_aΦ_a v_a² and −½Σm_aΦ_a²) and the whole mixed static sector are the expansion of the
  square root and of q_aΨ_a/S_a. Only the pair velocity terms are separate.
- **A test body about one hole is exact:** a geodesic of Schwarzschild or Reissner–Nordström, with
  the Lorentz force. Its ISCO lands on the areal-radius cubic (LITERATURE §6) at Q/M = 0, 0.5, 0.9
  and 1, and Schwarzschild's radii fall where they should:

  | | isotropic r | areal R |
  |---|---|---|
  | horizon | M/2 | 2M |
  | photon sphere | (2 + √3)M/2 ≈ 1.866M | 3M |
  | marginally bound | (3 + 2√2)M/2 ≈ 2.914M | 4M |
  | ISCO | (5 + 2√6)M/2 ≈ 4.949M | 6M |

  A test body in a multi-centre Majumdar–Papapetrou field (LITERATURE §2) is exact too, since
  A = U⁻² and B = U² with U = 1 + Φ when Ψ = Φ.
- **Majumdar–Papapetrou to all orders:** with every q = m, the static L is −Σm_a identically, for
  any N and any separation, not only at 1PN.

**The Hamiltonian.** Each body's term gives a kinetic momentum p_a = m_aB_av_a/√(A_a − B_av_a²)
and an energy

    h_a = √A_a · √(m_a² + p_a²/B_a) + q_aΨ_a/S_a.

The corrections enter H with their signs flipped, +½m_aΦ_a − ½q_aΨ_a. The canonical momentum is
P_a = p_a + ∂L_pair/∂v_a, and the pair velocity terms enter H(x, P) with the sign opposite to L's at
leading order (as a function of v, the energy keeps L's sign). There are two ways to integrate it:
- **Canonical:** H(x, P) by Störmer–Verlet for general Hamiltonians (LITERATURE §7). Hamilton's
  equations then supply the pair velocity terms, the gravitomagnetic turn and the
  source-acceleration terms with no order reduction. H is not separable, so the implicit stages
  take a few fixed-point iterations.
- **Kinetic:** store p_a and keep Boris for the magnetic turns. The pair velocity terms are forces
  with order reduction, but the own-acceleration term −3m_aΦ_a a_a is already inside p_a. The turn
  uses the curved coordinate velocity v_a = (√A_a/B_a)p_a/√(m_a² + p_a²/B_a), not p_a/√(m_a² + p_a²);
  the two differ by about 3Φ near a hole.

Liénard–Wiechert is delayed, and so not Hamiltonian, so the kinetic route is the one that fits
Worldline. Either way the stored state is a momentum per mass, the proper velocity where
Φ = Ψ = 0. The static force on a has the two-pass shape again,
Σ_c ∇_aK(r_ac)·[λ_a m_c + κ_a q_c + λ_c m_a + κ_c q_a], with per-body scalars λ_a = −∂H/∂Φ_a and
κ_a = −∂H/∂Ψ_a at fixed p, the corrections included (equal to ∂L/∂Φ_a and ∂L/∂Ψ_a at fixed v).
These replace the static aggregates (Σm, Σq, ΣmΦ, ΣmΨ) with Σm, Σq, Σλ, Σκ. The pair velocity terms
still read Σmv, Σmv⊗v and Σma.

Under Relativity, Liénard–Wiechert already supplies Coulomb and Darwin. Splitting the charge term
as −q_aΨ_a/S_a + ½q_aΨ_a = −½q_aΨ_a + q_aΨ_a(1 − 1/S_a), the first part is Coulomb, left to the field,
and what runs here is the gravitational dressing, q_aΨ_a(1 − 1/S_a) in L and q_aΨ_a(1/S_a − 1) in H.

**Capture at the photon sphere.** A neutral test body that reaches the photon sphere (areal 3M)
moving inward never turns back. Every massive geodesic's turning points lie outside its effective
potential's maximum, and the unstable circular orbits span 3M < R < 6M. So capturing there loses
nothing for neutral bodies in the test limit, and the potential there is finite (Φ ≈ 0.536). A
charged hole's photon sphere (LITERATURE §6) lies at isotropic r_ph from 1.866M at Q = 0 down to M
at Q = M. The same argument holds there for neutral bodies. A like-charged body can be turned back
by repulsion arbitrarily close to the horizon (an extremal pair rests at any separation), so for
charged bodies capture at contact is a choice that cuts off real orbits. Give a hole its isotropic
photon sphere as radius and contact becomes capture, with h_ab = R_a + R_b keeping K exactly 1/r
everywhere outside it. The drawn disk changes little: 1.866M against Kerr–Newman's r₊ = 2M for
Schwarzschild, which it replaced (part 8, below). Lensing's capture disk is the impact parameter 3√3M (LITERATURE §6), which doesn't
depend on coordinates, so it stays. At capture the merged body takes the pair's canonical energy and
momentum, once.

**What it isn't.**
- For comparable masses it is exact in the test limit and at 1PN for every mass ratio, and between
  those limits it is wrong at 2PN by an amount that grows with ν. Measured on the gauge-invariant
  circular-orbit energy E/μ = −(x/2)[1 + c₁x + c₂x² + …], x = (Mω)^{2/3}, its c₂ is −3.373 at ν =
  10⁻⁴ against GR's −3.375 (LITERATURE §8), −1.86 at ν = 0.083 against −3.18, and +1.04 at equal
  masses against −2.78, roughly +16ν off (`binding.py`). EIH under exact kinetics, part 4's
  alternative, misses by more at every ν: +2.87 against −3.37 in the test limit, +2.51 at equal
  masses. So it improves on EIH everywhere and is close only for unequal masses. Effective one-body
  theory (LITERATURE §8) is the established symmetric map, deforming the metric by ν. A ν-dependent
  2PN pair term calibrated against c₂ is the obvious refinement (speculative).
- A and B are Reissner–Nordström's. Kerr in isotropic-like coordinates isn't conformally flat, so
  spin stays perturbative (gravitomagnetism, spin–orbit) and Kerr's spin-dependent ISCO is not
  reproduced. Neither are the spin-dependent photon orbits, so a spinning hole's capture radius is a
  choice.
- The square roots need S_a > 0 and A_a > B_a v_a². The first fails only at |Ψ_a| ≥ 2 + Φ_a, deep
  in a super-extremal source. The second bounds v by the local light speed √A/B, and v = ∂H/∂p
  never exceeds it. Near a horizon √A/B → 0, so bodies slow in coordinate time; capture at the
  photon sphere comes first.
- Two comparable holes capture at R_a + R_b, the sum of their photon-sphere radii. As a merger
  criterion that is speculative.
- No pseudo-Newtonian potential built for relativistic kinetics turned up in the literature
  search (2026-12-30): Tejeda and Rosswog 2013 (arXiv:1303.4068) and Witzany and Lämmerzahl 2017
  (arXiv:1601.01034) keep Newtonian kinetics. A test-body Lagrangian of this form is the geodesic
  Lagrangian itself. The N-body sum with its ½Σm_aΦ_a correction wasn't found in print, though a
  search's silence doesn't prove absence. The nearest relative found since (a9, by way of Gemini)
  is Faye, Jaranowski and Schäfer's skeleton Hamiltonian for non-spinning holes (Phys. Rev. D 69,
  124029, 2004, arXiv:gr-qc/0311018), from a conformally flat truncation of the field equations.
  By its abstract it is exact in the test limit and through 1PN, and at time symmetry it gives
  Brill–Lindquist's energy exactly; the next paragraph compares the resummed form there.

**Two holes at rest (2026-12-31).** Brill and Lindquist's data (LITERATURE §8) are exact for two
holes momentarily at rest, with energy α₁ + α₂ and masses m_a = α_a(1 + α_b/2r). The resummed form
at rest is Σ_a m_a(1 − Φ_a/2)/(1 + Φ_a/2) + ½Σ_a m_aΦ_a in the same isotropic
coordinates (the shared well's χ vanishes for two bodies, and `ledgerEnergy` equals it to 10⁻¹⁶).
Less m₁ + m₂, the two agree through 1PN, −m₁m₂/r + m₁m₂M/2r², and to first order in either mass at
every r, where both are the isotropic Schwarzschild test body, −m₁m₂/(r + m₁/2). At 2PN they part
(`brill_lindquist.py`):

    resummed          −m₁m₂(m₁² + m₂²)/4r³
    Brill–Lindquist   −m₁m₂(m₁² + 3m₁m₂ + m₂²)/4r³
    ADM at p = 0      −m₁m₂(m₁² + 5m₁m₂ + m₂²)/4r³    (Buonanno and Damour 1999, eq. 2.6c; LITERATURE §8)

The resummed energy at rest is m₁g(m₂/r) + m₂g(m₁/r), each term linear in one mass, so it has no
m₁²m₂² term, nor any mixed term past linear in one mass, at any order; Brill–Lindquist has them
from 2PN on. So the resummed form binds less by ¾m₁²m₂²/r³ at leading order: for equal masses
0.18% of the binding at M/r = 0.1, 1.5% at 0.3 and 4.3% at photon-sphere contact (M/r = 0.536),
and about a third of that at a mass ratio of 10.

Brill–Lindquist isn't ADM's 2PN point-particle energy either: it is conformally flat, while ADM's
Hamiltonian has a transverse-traceless part from 2PN on, so beyond 1PN a static energy at a
coordinate separation compares gauges as well as theories. The gauge-invariant measure is c₂ again.
A static δH = −kμM³/r³ moves c₂ by −2k, so making the static sector Brill–Lindquist's exactly
moves it by −(3/2)ν: +1.04 → +0.67 at equal masses against GR's −2.78, about a tenth of the miss.
ADM's static coefficient would move it by −(5/2)ν. In these coordinates most of the 2PN error sits
in the velocity terms. For N holes, Brill–Lindquist's masses are a coupled system of quadratics in
the α's, closed-form above for two, so a Hamiltonian that matches it for N bodies carries that
solve or an approximation to it.

**In the plan.** Its 1PN truncation is §1, so part 4's near-zone gravity runs it from the start
(a9, 2026-12-30). Part 8 becomes a capture rule rather than a new force, and Paczyński–Wiita and its
shifted radii go. It costs a square root and two per-body scalars more than EIH.

**As built (part 4, 2026-12-30; MODEL.md, Forces).** Neither route above as written. The kinetic
route's order reduction, Newton's accelerations in place of the sources', left the ledger 14% off
at a periapsis with M/r = 0.1, so the sim stores the canonical momentum per mass, w = P/m, and runs

    H = Σ_a h_a(P_a; Φ_a, Ψ_a) − Σ_{a<b} m_a m_b v_aᵀM v_b,    v_a = ∂h_a/∂P_a = (N_a/S_a³) w_a/G_a,

the Lagrangian's Legendre transform to first order in the pair terms, which is all 1PN asks; the
two differ at 2PN. Hamilton's equations then hold the energy and Σ m w without accelerations, while
Liénard–Wiechert and the spins keep their Boris turns on w. The pairs read each body's velocity
in the metric, v_a above. Reading w's flat value w/√(1 + w²) instead, equal at 1PN, failed near
a horizon: a frozen body's w grows while its v falls, so the flat reading put it near c and its
pair terms flung its partners. Since v_a depends on Φ_a and Ψ_a, the pairs add m_a(w_a·D_a)∂f/∂Φ_a
and ∂f/∂Ψ_a to the weights λ_a, κ_a. Below S, N = 0.1 both continue as 0.1·exp(x/0.1 − 1), so H
stays smooth past the isotropic horizon. `src/metric.js` is the reference, checked against finite
differences of H in `tests/metric.test.mjs`.

**The shared well (2026-12-31).** Put two bodies a, b in a background Φ̄, Ψ̄ made by everyone
else. Expanding each one's h to first order in the other's share of its potential, h_a(Φ̄ + m_bK)
≈ h_a(Φ̄) − λ̄_a m_b K, gives their interaction at rest, with Coulomb's q_a q_b K from the field,

    K·[q_a q_b − (m_b λ̄_a + q_b κ̄_a + m_a λ̄_b + q_a κ̄_b)],    λ̄, κ̄ at rest in Φ̄, Ψ̄,

which for neutral bodies is m_a m_b K[1 − 2/(1 + Φ̄/2)²]. That is Newton's −m_a m_b K in empty space
and agrees with GR through 1PN, but it weakens with depth and changes sign at Φ̄ = 2(√2 − 1) ≈ 0.83,
so bodies deep in a common well repelled and a crowd of 300 within R ≈ 19 expanded from rest. GR's
value comes from a static shell, whose interior is flat: a pair there interacts as in empty space
in proper units, and seen in the outside's coordinates, through the interior's scale S and lapse
N/S, its energy is (N/S²)(q_a q_b − m_a m_b)K, attractive all the way to the horizon (synthesis;
the shell's interior is standard). Each pair adds the difference to H as χ_ab K_ab,

    χ = m_a m_b A + q_a q_b B + (m_a q_b + q_a m_b) C,
    A = −2∂(N/S)/∂Φ − 1 − N/S²,  B = N/S² + 1 − 2/S − 2Ψ ∂(1/S)/∂Ψ,  C = −Ψ ∂(1/S)/∂Φ − ∂(N/S)/∂Ψ,

at the pair's background Φ̄ = ½[(Φ_a − m_b K) + (Φ_b − m_a K)], and Ψ̄ alike. In empty space A, B
and C vanish with their slopes (A ≈ −¾Φ̄²), so 1PN and every two-body case, the test body's
geodesic among them, are unchanged; at q = m and Φ̄ = Ψ̄ χ vanishes, so Majumdar–Papapetrou still
holds. Without Coulomb Ψ = 0 and only A acts. χ_ab depends on every body's position through Φ̄, so
the force on a has, beyond the weights' static sum, χ K's own gradient and the pair's share of its
background's, g3·r·[−χ + ½K((m_a + m_c)χ_Φ + (q_a + q_c)χ_Ψ)]; the rest of the background's gradient,
through every other pair's Φ̄, is the static sum again with λ − ξ and κ − η as the weights,
ξ_a = ½Σ_b K_ab χ_Φ,ab and η_a likewise. `wellChi` in `src/metric.js` is the reference, and
`tests/metric.test.mjs` checks the forces against finite differences of the H that includes it.

What χ isn't: the shell argument fixes a pair's interaction where its background is uniform, and
a crowd's is not; the velocity terms keep their empty-space coefficients; and for bodies that
overlap, each pair's Φ̄ holds the partner's core field ½m K, so H isn't additive there: two
coincident bodies of a frozen crowd have more energy than one of their summed mass, whatever
that mass is. Capture meets this directly.

**Capture at the floor (2026-12-31).** A body past the floor (Φ ≳ 1.9) is captured by the source
that gives most of its Φ: the merged body takes the whole P_a + P_c and the mass M′ at which H is
unchanged. Since a mass sources everyone's Φ, ΔH is global: with ΔΦ_o = M′K′_o − m_K K_oK − m_D K_oD,
each other body's own h is taken exactly at its new Φ, its pairs' terms to first order through the
pairs' share of its weights, and its pairs with the merging bodies explicitly. In empty space this
is the Killing closure (the merged mass is the pair's energy at infinity), and in a shallow field
Newton's response, λ = ½m. Deep in a shared well it isn't: a unit of mass costs its redshifted
energy N/S plus what it does to its neighbours' wells, Φ(1/S − N/S²), about 0.5 at Φ ≈ 1.9 against
0.026 for the redshift alone, so a closure priced at the body made energy at every merge until
a crowd's merges ran away. Past the floor the pair's kinetic energy is the frozen bodies' inflated
momenta, so M′ is held to [½, 1] of the rest masses; deep in a crowd the closure has no root
there (the non-additivity above, plus a spin booked flat), and the merge waits rather than make
energy. Where it has energy to spare at the rest masses, the spin takes it, and what remains is
booked as lost, as a merger radiates.

**Capture at the photon sphere, as built (part 8, 2026-12-31).** A hole's radius is the isotropic
photon sphere, `holeRadius` in `shared-kernel.wgsl` (with `src/config.js` its CPU copy): r = M·f(x),
x = |Q|/M, f(0) = (2 + √3)/2, f = 1 from x = 1 on. Its slope at fixed charge, f − x f′, is what the
pair laws' ∂V/∂m reads in contact. Every writer of a hole's radius (cacheDerived, the merges,
extremal shedding, Hawking, Schwinger, the spawn) takes it; Hawking and Schwinger keep r₊ for
their own physics. The collisions' detection finds a contact, and under Relativity with Gravity
resolveCollisions leaves the pair to `captureContact`, which runs the floor's closure with M′ up
to the pair's flat energy Σ m√(1 + w²) and puts the merged hole at the pair's centre of rest mass.

Balancing the closure against the ledger at contact, where bodies move fast, needed what frozen
bodies past the floor had hidden:
- The ledger's kinetic terms take each w synced by half its last kick, F·dt/2m, and at contact the
  pair's mutual pull makes that v·F·dt/2 of energy, 1.1% of the binding of two holes meeting from
  rest. The closure takes the synced w and P′; the merged hole stores the pair's raw momentum, and
  its slot's force becomes the pair's net force, so the ledger's sync returns P′ and Σ m w is kept
  exactly (it was off by F₃·dt/2).
- The potentials passes carry each body half a step along its velocity in the metric for the
  midpoint, but the drift adds the pairs' 𝒟. Under Yukawa's velocity coupling that is a share of
  a fast pair's speed, so the pair's Φ and Y carried on to the drift's end (2·mid − start) missed
  the ledger's at first order in the step. The pair's are summed afresh where the bodies are. The
  others' enter only through differences, where the carried values do.
- The pairs' terms are the ledger's (`pairTerms`): gravity's velocity terms on the inertias,
  Coulomb's q q K with Darwin's velocity energy (missing from the floor's closure, which saw no
  charged pairs), Yukawa's static and velocity terms, the clouds', and for the pair itself the
  dipoles'.
- Under Yukawa every body is priced dressed: inertia M = mF(Y), gravity's charge M^g, velocity
  charge ν. A merge moves each other body's Y, Yv and Z with the pair's bare masses, priced to first
  order through its weights Λ, Λv, Λ_Z; the merged body's own dressing is summed where it will be,
  with the kept body's μ. At strong coupling the merge releases most of the pair's dressing (at
  g = 14 gravity's charge goes from 0.44 to 2.28), and two first-order shortcuts mattered: the new
  pair's shared-well background has to leave the pair's dressed charges out of o's Φ, and Λ's ζ,
  o's gravity's charge priced in its neighbours' Φ by their λ, has to take the merged body's λ in
  place of the pair's (`zetaShift`). Together they took the strong-coupling residual from +0.84% to
  −0.28% of the binding.

Checked numbers (the oracle page's contact case, two holes of mass 2 and 1 falling from 12 apart
beside a third): across the capture the ledger moves 0.0087% of the binding with one charge,
0.0095% with opposite charges 0.6 and −0.4, and 0.040% under Yukawa at g = 1, μ = 0.1; Σ m w to
5·10⁻⁷; the merged hole's radius and charge exact. At g = 4 the closure holds to 0.15%; at g = 14
to 0.3% where the infall is resolved, while the default step leaves the ledger itself drifting 3%
before contact. The floor's oracle holds as it did (0.95%).

Left out: the dipoles between the pair and the others (a far 1/r³, and the merged hole's spin is
chosen after the mass); second order in the others' response, which grows with the dressing the
merge releases; spin in the radius. Ordinary merges keep the rest masses and the momentum and
close no energy.

## 5. The Higgs action

**Now.** A body's mass is baseMass·max(|φ|, f), rate-limited by `HIGGS_MASS_MAX_DELTA`. The source
(`depositHiggsSource`) is +g·baseMass/γ, which raises φ whatever its sign. The force
(`applyHiggsForces`) is +g·baseMass·sign(φ)∇φ, toward larger |φ|, without the source's 1/γ. The
field equation adds the source with a plus sign (`field-evolve.wgsl`), and the ledger books
baseMass (`compute-stats.wgsl` cancels the mass shift). In a φ = +1 domain, force and source make a
consistent attractive scalar, but the mass rule belongs to the opposite sign: two bodies
approaching raise each other's masses, with nothing to pay for it. In a φ = −1 domain the source
lowers |φ| while the force seeks larger |φ|, so bodies repel.

**From one function (derived).** Take S = ∫dt{−Σ_a m_a(φ(x_a))/γ_a + ∫dA[½φ̇² − ½(∇φ)² − V(φ)]},
with the slab's ℓ absorbed into ψ (MODEL, Scalar fields), and m(φ) = baseMass·[1 + g(|φ| − 1)],
floored at f·baseMass. With g = 1 this is baseMass·|φ|, and g stays the slope at the vacuum.
- source: φ̈ = ∇²φ − V′(φ) − Σ_a (m′(φ_a)/γ_a) δ(x − x_a), so a body lowers |φ| around itself;
- force: dp_a/dt = −(m′(φ_a)/γ_a)∇φ, toward lower |φ|;
- mass: m(φ(x_a)) at fixed p and J, which the code already does, without the rate limit. The
  limit makes m a function of history rather than of φ, and its work would need a meter;
- energy: Σ_a γ_a m_a(φ_a) + E_field. The interaction energy sits in the masses.

Both signs flip from today's. Bodies still attract through the field, since scalar exchange
attracts either way. The visible change: bodies are drawn into domain walls, where they are
lightest, instead of being pushed off them. Below the floor m′ = 0, so neither force nor source
acts there. In gravity's metric the body's dτ carries the lapse, which enters source and force
alike. For the discrete ledger to close, the force's ∇φ is the derivative of the same PQS stencil
that deposits the source, Σ_I φ_I∇w_I(x), rather than PQS-interpolated central differences.

**As built (part 6, 2026-12-31; MODEL.md, Scalar fields).** The action above, with five changes
the discrete system asked for:
- **m′/γ became m′·∂E/∂m.** With p and J held as the mass moves, the body's share of the charge is
  ∂E/∂m at fixed p and J: 1 − ½w² − (5/6)k s² Newtonian (s = angW·m^⅓, so s ∝ m^{−4/3} at fixed
  J), and under Relativity ∂h/∂m at fixed P, which is (N/S)/G, the lapse, plus ½Φ (from
  h = m(N/S)G + qΨ(1/S − 1) + ½mΦ), with k[(√(1 + s²) − 1) − (4/3)s²/√(1 + s²)] for the spin. To
  it the pair pass adds each pair's ∂V/∂m_a: gravity's −m_b K (−λ_b K under Relativity, zero from a
  removed source), Yukawa's −g m_b(K_Y − ¼μ_a e^{−μ̄ρ}), and in contact the kernel's h = R_a + R_b
  moving with R_a: −w_static·∂K/∂h·dR/dm for gravity, +q_a q_b·∂K/∂h·dR/dm for Newtonian Coulomb,
  −g m_a m_b e(1 + μ̄ρ)·∂K/∂h·dR/dm for Yukawa. dR/dm is R/3m, or a hole's horizon slope.
- **The charge is held at ∂E/∂m ≥ 0.** Below zero the field would push the body toward larger |φ|
  and the body raise φ under itself; for a binding past the rest energy that deepens without
  limit (at g = 14 a Yukawa pair's binding outweighs the rest masses in contact), and for a fast
  Newtonian body or spin it draws a coupling of order w² or s² (a cosmos crowd went to NaN). A
  ceiling m ≤ 2·baseMass was tried first: it bounded the pair but didn't close the ledger.
- **The tip is rounded.** |φ| becomes √(φ² + f²)/√(1 + f²), which equals 1 at the vacuum and
  leaves m(0) ≈ f·baseMass. The kink of max(|φ|, f) sat where a heavy body's own dip lands, and
  each crossing was an O(dt) error: a body of mass 5 at rest gained energy without limit there.
- **The source is deposited at the drift's midpoint, twice.** Both half-kicks read it, so it sits
  at x − ½v·dt (at the end it led a moving body by ½v·dt: anti-drag, an energy error ∝ v²·dt),
  and the second deposit, after the drift, takes m′ at the
  drifted φ, the Störmer–Verlet split of the field's own stiffness through m″.
- **No other floor.** The mass update's clamp at `MIN_MASS` made the mass something other than
  m(φ) for a light body, and created the difference's energy.

Measured (oracle §10, part 6): from the vacuum, a Yukawa orbit that radiates into the field (swing
0.44), an opposite-charge pass through contact (0.78) and six spinning bodies under Relativity
(2.6) hold E to 0.08%, 0.01% and 0.03% of the swing at 8 substeps a grid unit; the orbit's error
goes 4.2·10⁻⁴ → 7·10⁻⁵ from 8 to 32. A contact pass on the automatic step is first order (the
pairs' share is the substep's start): 0.026 for charges ±0.4 starting 8 apart. The
reciprocity check of §10 isn't a case of its own: the closure tests the same derivatives.

**Under Relativity with gravity (2026-12-31).** The pairs' share is ∂E/∂m_a of the booked energy
at fixed P and J_a, with R_a = R(m_a), term by term (`pairMassSlope` in `src/metric.js`, the pair
pass's `dVdm` in `accumulateNear`). Beyond −λ_c K and the contact term above:
- the shared well's mass factor, K·∂χ/∂m_a = K(m_c A + q_c C), the largest (−0.2 to −0.3 on slopes
  near 0.6 at Φ ≈ 1.3), and its background's −½K²χ_Φ: λ_c carries ξ_c, which assumes each pair's
  background moves with Φ_c, but the pair's own ½[(Φ_a − m_c K) + (Φ_c − m_a K)] doesn't move as
  m_a does (+0.05 to +0.13 there);
- the pairs' velocity terms, −(1 − 1/G_a²)u_a·D_a, from the factor m_a and from u_a moving as
  −u/(mG²) at fixed P, third order in v;
- in contact, the velocity terms' own ∂/∂h, through ∂g₃/∂h = −(3g₃ − r²g₅)/h;
- Coulomb's q_a q_c ∂K/∂h·R′ under Relativity, and Darwin's through u_a and h;
- the magnetic dipole through μ at fixed J, ∂μ/∂m = (μ/m)(−1 + (4/3)ω²R²), and h; the
  gravitomagnetic dipole through h alone;
- a removed source, only its share of the observer's Φ, −(λ_o m_s + κ_o q_s)∂K/∂h·R′, since the
  ledger books no pair with it.
Each is linear in what a near-tree node already sums, so the tree needs no new word. The κ terms
need nothing: Ψ doesn't move with the mass at fixed K, and the dressing's Φ-dependence is in λ.
Under the Higgs the ledger's Darwin and Breit read the flat velocity w/√(1 + w²) (the derived
state is recached after the mass pass), so Darwin's slope is taken there; at the metric velocity,
which moves with every other body's Φ, it missed by 10⁻⁴. If the ledger's Darwin reads another
velocity, this slope moves with it.

Measured: `tests/metric.test.mjs` takes finite differences of the booked energy in each mass
(charged spinning bodies with a pair in contact, four in a well at Φ ≈ 1.3, four fast past the
floor, each with and without Coulomb), within 6·10⁻¹⁰; the GPU's torques.y matches the CPU to
1.7·10⁻⁶ of the largest pairs' share, pairwise and through the near tree, where the old pass is
0.69 off (a body in the well read 0.612 against 0.379). No closure checks the Coulomb terms end to
end: without the Higgs, a pass through contact under Relativity already drifts 0.02, since the
delayed-state force doesn't conserve the booked qqK + Darwin there.

**Merges (2026-12-31).** A merge makes one body of the merge's mass, which m(φ) keeps only if
baseMass = m/ratio(φ) where it lands. A hole stays where its capturer was, so the capturer's own
m/baseMass is that ratio, and the hole keeps it (`collision.wgsl`, `capture.wgsl`). An ordinary
merge lands at the centre of mass, whose ratio is φ's there; the collision pass has no binding left
for the field, so the next mass pass keeps the mass and sets baseMass from φ (`FLAG_REBASE`). The
parents' mean ratio, kept before, had that pass move the merged mass by the ratios' difference:
1.5% for a 1 + 3 merge on a ramp from φ ≈ 0.54 to 0.76. Oracle: after the pass, baseMass·ratio(φ)
on the deposit's stencil is the merge's mass to 2·10⁻⁷.

## 6. Yukawa with the Higgs's range

**From print:** GMOR's m_π² ∝ m_q⟨q̄q⟩ (LITERATURE §9). The quark masses scale with the vev, so at
a fixed condensate μ_a = μ₀√max(|φ_a|, f). The floor keeps the range at most 1/√f ≈ 4.5 times its
vacuum value in the symmetric phase, and the cutoff 6/μ grows with it.

**The pair rule (derived; the amplitude result reported).** At leading WKB order the static Green's
function of −∇² + μ(x)² is A·e^{−∫μ dl} (LITERATURE §10). The path that minimizes the exponent is
the straight segment at first order in ∇μ. The amplitude's correction is second order in Δμ/μ̄,
and the first-order cancellation was checked here for a linear profile:
4π√(μ_aμ_b)∫dz/μ = 4πr(1 − δ²/24) with δ = Δμ/μ̄. The trapezoid rule for the line integral is the
arithmetic mean, μ̄_ab = (μ_a + μ_b)/2, exact on a linear profile. The geometric mean differs from
it by (√μ_a − √μ_b)²/2, second order, so both are right to first order. More strongly, −∇² + μ²
is self-adjoint, so the exact Green's function is symmetric. On a linear profile, swapping the
bodies reflects the slope, which makes the exact pair interaction even in δ, beyond WKB, and any
symmetric rule is right to first order. Neither mean sees structure between the bodies, such as a
wall crossing the segment. Sampling φ along the segment would, at a grid read per sample. The
range cutoff belongs on the pair, μ̄_ab·r < 6, so that it stays symmetric too.

**One function.** V_ab = −g_Y m_a m_b e^{−μ̄_ab r}/r. It depends on φ at both bodies, through μ̄ and
through the Higgs masses, so:
- the force on a gains −(∂V_ab/∂φ_a)∇φ(x_a) beside −∇_aV_ab at fixed φ;
- the field gains a source −Σ_b (∂V_ab/∂φ_a) δ(x − x_a) at each body. Without it the field moves
  the pair energy with nothing to pay, which is the ledger's leak;
- ∂V_ab/∂φ_a = (∂V/∂m_a)m′(φ_a) − ½rV_ab·dμ_a/dφ_a, with dμ_a/dφ = μ₀ sign(φ)/(2√|φ|), zero below
  the floor.

Scalar Breit takes μ̄ the same way, and its φ-derivatives join the source and the force, which
closes the ledger at 1PN. Breit enters L with its own sign, opposite to −V_ab, and while φ changes
in time d/dt of ∂L_Breit/∂v_a also carries φ̇ terms.

**As built (part 6, 2026-12-31).** μ_a = μ₀√(m_a/baseMass_a), which is μ₀√s under the rounded tip
of §5 and needs no floor of its own (s ≥ f/√(1 + f²)); the pair takes the arithmetic mean and the
cutoff μ̄r < 6, in `pair-force`, `forces-tree`, `compute-stats`, `heatmap.wgsl` and
`effective-potential.js`. The near tree sums Σmμ per node (word 4 of `shared-near.wgsl`), a
Newtonian tree node takes the observer's μ, and the heatmap's nodes μ₀. ∂V_ab/∂φ_a enters through
the mass alone: the range term is ∂V/∂m_a's −¼μ_a e^{−μ̄ρ}, since dμ_a/dm_a = μ_a/2m_a. Scalar
Breit's φ-derivatives aren't in, so Relativity with Yukawa and the Higgs leaves the ledger open at
1PN. The pion's mass in `radiation.wgsl` stays μ₀. Oracle: in a uniform φ₀ = 0.36 each mass and
the next substep's pair force agree with m(φ₀) and μ₀√(m/baseMass) to 3·10⁻⁴ and 5·10⁻⁵.

## 7. Field gravity

**Before.** The fields evolved in ds² = −e^{2Φ}dt² + e^{−2Φ}d𝐱² with Φ = Φ_F + Φ_P, both through the
sheet kernel G(r) = −1/√(r² + ℓ²): Φ_P from the bodies' rest mass, Φ_F from the fields' energy
density ρ = ½φ̇² + ½|∇φ|² + V. The bodies felt −m∇Φ_F. But the field's action couples it to Φ
through −∂L/∂Φ, which at Φ = 0 is 2φ̇² − 2V: with the field's isotropic pressure that is ρ + 3p,
the active mass of general relativity (LITERATURE §3), not ρ. So the field felt the bodies through
one source and pulled them through another, and no energy held both directions.

**One energy (derived).** A cell's energy in the bodies' metric, with momentum π = e^{−4Φ}φ̇, is

    h = ½e^{4Φ}π² + ½|∇φ|² + e^{−2Φ}V,

where Φ = G * ρ_m is the bodies' rest mass on the grid, and √−g g^{ij} = 1 in the isotropic
metric, so the gradient term doesn't see Φ. Its derivatives:
- the field: φ̇ = e^{4Φ}π, π̇ = ∇²φ − e^{−2Φ}V′ − (the Higgs's source), so at fixed Φ φ̈ =
  e^{4Φ}(∇²φ + source) − e^{2Φ}V′, and when the bodies move Φ, φ̇ follows at fixed π:
  φ̇ ← e^{4ΔΦ}φ̇, the equation of motion's 4Φ̇φ̇ exactly (it was a backward difference);
- the bodies: H meets x_a and m_a only through Φ, with ∂h/∂Φ at fixed π equal to
  σ = 2e^{−4Φ}φ̇² − 2e^{−2Φ}V, so F_a = −m_a∇Φ_F(x_a) and ∂H/∂m_a = Φ_F(x_a), Φ_F = G * σ. On the
  grid both go through the deposit's stencil, Σ_I Φ_F,I∇w_I(x_a) and Σ_I Φ_F,I w_I(x_a), the
  discrete energy's own derivatives;
- the Higgs: its charge m′(φ)·∂E/∂m now holds Φ_F(x_a) as well (added to the pairs' share before
  the Higgs's force pass), so its source carries the e^{4Φ} of φ̈ = e^{4Φ}π̇ and not the proper-time
  e^{5Φ} it had, whose extra lapse ∂E/∂m already counts;
- the energy: Σ h·dA, which the ledger books in place of the flat field energy.

σ is ρ + 3p in the weak field. A static kink has ½|∇φ|² = V, so ρ = 2V and σ = −2V = −ρ: walls
have negative active mass, and Φ_F reaches +0.9 near the quenched cosmos's walls, pushing bodies off them
while the Higgs draws them in. The vacuum (V = 0) gravitates not at all, and the false vacuum
before the quench repels uniformly, which the next paragraph's mean removes.

**The mean.** The FFT's convolution is circular, so it solves on the torus, where the mean density
has no potential (the Jeans swindle): Ĝ drops k = 0 on every domain, as it did under expansion.
Kept, the cosmos's false vacuum put Φ near −30 everywhere, past the metric's clamp at ±8, so the
field's restoring terms fell to e^{−16} of themselves and the Langevin bath walked φ to ±1.9. It
went unseen because a world without bodies never wrote the grid's uniforms: the cosmos ran field
gravity at Φ ≡ 0 until a body arrived.

**Left out.** The field doesn't gravitate on itself. The linear completion, the field in Φ + Φ_F′
with Φ_F′ = G * (2φ̇² − 2V), has the kinetic factor 1 − 4Φ, which turns over at Φ = ¼, and after the
quench the cosmos's |Φ_F| reaches 0.5 with the mean removed; the exact one, the field in its own
exponential metric, is an implicit equation for Φ. The bodies' Φ is their rest mass, without their
motion's share. Body–body gravity stays in the force shaders. Under expansion the slab's factors
of a are kept as they were, with no closure claimed.

**The step.** The grid's solve runs at the end of the substep, after the Higgs sets the masses, so
each state between substeps is one energy's: Φ from (x, m), φ̇ carried with it, then Φ_F for the
next substep's bodies. Solved before the field step it lagged the masses the Higgs had just set,
and the ledger booked the field against the previous Φ (a written bump that moved two masses 16%
showed as a jump of 0.034). Each side steps with the other's state at the substep's start, which is
first order and bounded; solving Φ again before the field step (Gauss–Seidel in x) changed the
closure by under 1%, so it isn't done.

Measured (oracle §10): a binary of 2 and 1.5 at r = 8 orbiting through a bump of 0.5 in φ, with the
Higgs's mass coupling off, holds E to 0.055% of the coupling's swing, Σ[½(e^{−4Φ} − 1)φ̇² +
(e^{−2Φ} − 1)V]·dA = 0.39, at 8 substeps a grid unit, and 0.03% at 32. With ρ as the source it fails
at 3.1%. With the Higgs as well, the same binary from the vacuum holds 0.084% of the Higgs's swing
(0.019% at 32: first order, from the Higgs's own split), and through the bump 0.21%.

## 8. The dilaton's action

**Derived, and adopted (a9, 2026-12-31: the exponential form).** With −¼ε(χ)F², a charge sits in
a medium of permittivity ε, and its self-energy is κq²/ε. The linear ε = 1 + gχ of the first
draft turns negative at χ = −1/g, which needed the clamp |χ| ≤ 2; the exponential ε = e^{gχ} is
positive at every χ, so the clamp goes. With κ = 1, the scale the old source g·q² implied, the
body's energy gains U(χ) = q²(e^{−gχ} − 1), zero at χ = 0, so baseMass keeps its meaning, and to
first order the old linear −g q²χ. It is rest mass, so the body's mass becomes one function of both
fields, m(φ, χ) = m_H(φ) + U(χ), held at fixed p and J as the Higgs's already is, and its
derivatives are everything else:
- force: −∂m/∂χ·∂E/∂m ∇χ = g q²e^{−gχ}·∂E/∂m ∇χ, toward larger χ, matter and antimatter alike;
- source: χ̈ = ∇²χ − V′(χ) − Σ_a ∂m_a/∂χ·∂E/∂m_a δ(x − x_a), so a charge raises χ about itself;
- energy: the ledger's m(φ, χ) − baseMass, the fields' share of the masses.

∂E/∂m is the Higgs's (§5): the body's own slope at fixed momentum and spin (its lapse under
Relativity) and the pairs' Σ∂V/∂m, so under Relativity the 1/γ comes with it. Keeping the inertial
mass fixed while the force carries 1/γ leaks energy at O(v²) and at O(U/m) (Gemini, checked in one
dimension), which is why the mass has to move with χ.

**The floor.** U is bounded below by −q², so at large χ a body with q² ≳ m would be driven through
zero. The mass is floored smoothly, m = ε[1 + ln(1 + e^{(x − ε)/ε})] of the unfloored
x = m_H + U, ε = 0.01·baseMass: never below ε, and from x by ε·e^{−(x − ε)/ε}, nothing in f32 near
the vacuum. Its slope σ = dm/dx multiplies both fields' charges, and both sources read σ·∂E/∂m
from the force pass, each with its own field's m_H′ or U′ at the field as it stands. A lepton
(q = 0.1, m = 0.01) never reaches it; a strongly super-extremal body can.

**As built.** `field-common.wgsl` `fieldMassOf` is the function, used by the force pass
(`applyFieldForces`, both fields in one), the mass pass (`fieldMass`) and, through m′, the sources
(`field-deposit.wgsl`), which sit at the drift's midpoint and are deposited twice a field step, as
the Higgs's are; the dilaton's source carries e^{4Φ} alone, like the Higgs's, in place of the
proper-time e^{5Φ}. An event that changes a body's charge (a merge, capture, discharge, a pion
or lepton, an absorbed quantum) sets FLAG_REBASE under the dilaton, so the mass pass keeps the
event's mass and takes baseMass from the fields, inverting the floor first. Building it turned
up a wiring fault: the pairs' ∂V/∂m (contact through h, Darwin's energy through v under
Relativity) was computed only under the Higgs, so a field that moves the masses without it got
half its charge. The pair passes now split that flag from the one for Yukawa's μ, which follows
the mass only under the Higgs.

**Checked** on the oracle page at g = 1 (the sim's is 0.05, whose swing sits near f32's floor):
- uniform fields set each mass to the function within 0.02%, the floored one included;
- the closure, as a fraction of what the fields moved: an orbit 0.016%; a pair through contact
  0.44% at 8 substeps a grid unit, 0.14% at 16 and 0.048% at 32; six charged, spinning bodies with
  the Higgs 0.31%; two like charges moving together at 0.5c under Relativity 0.31%, against the
  delayed fields' own 6·10⁻⁴ with the dilaton off.
Charges in relative motion under Relativity are no probe: a tight dipole's delayed field carries
its radiation reaction with Radiation off, about the Larmor power's 0.005 over the run, unbooked,
and it grows as the dilaton lightens and tightens the orbit; a crowd at 0.5c drifts 0.08 with the
dilaton off.

**Left out by decision.** The same coupling scales Coulomb between charges by e^{−gχ̄}. a9 ruled
the pair coupling out (2026-12-30), so it is a cross term for the info tip to name. Under
Relativity it would need Liénard–Wiechert in a medium. Yukawa's μ = μ₀√(m/baseMass) under the
Higgs reads the whole mass, so with the dilaton it includes the charge's field energy, an
underived combination.

## 9. Yukawa's Hamiltonian under Relativity

**Derived here, checked, and adopted for part 6's Relativity with Yukawa (a9, 2026-12-31); the
dressing past Y = ½ is a choice (speculative).** Today Yukawa's O(v²) sector under Relativity is
scalar Breit (Chen, Tu and Wang 2021; LITERATURE §11) order-reduced onto d(γv)/dt, which isn't
Hamiltonian. On the eccentric binary below the booked energy swings by 0.353% of peak |V| over an
orbit, the same at DOP853 to 10⁻¹², 8 and 32 substeps a unit, so the fault is structural, as
gravity's 3.4% was until §4. The Hamiltonian here reduces to CTW at O(g v²), is CTW's exact test
body below Y = ½, adds to §4's gravity with the 1PN gravity–scalar term of print (LITERATURE §12),
and has closed-form forces, drift and ∂H/∂m. Gemini read it (2026-12-31): it
confirmed the reading of the print and the star-shaped N-body term, found the velocity coupling's
radial failure that the gate on Yv below fixes, and sized the massive scalar's omitted term.

### From print

The theory is CTW's linear coupling, with its exactly pairwise statics, its two-body Lagrangian
(63) and Hamiltonian (65), and its test body, exact to all orders in v, whose inertia m(1 − Y)
vanishes at Y = 1 (LITERATURE §11). The 1PN gravity–scalar cross term, the seagull, is KSSV's eq.
3.1 at q = 0 (LITERATURE §12), where the pure-scalar O(g²) term vanishes for the linear coupling.

### The regime

The sim runs at g = 1 (a9, 2026-12-31), with masses from 0.05 to 5. There a unit pair (h = 2,
μ₀ = 0.15) reaches Y ≈ 0.37 at the edge of contact (K = 0.5, μρ = 0.3) and Y ≈ 1.26 fully
overlapping (K = 1.40, μρ = 0.107), past the hinge at ½; farther out Y is 0.21 at r = 3, 0.094 at 5
and 0.022 at 10. So for unit masses Y passes ½ at r ≈ 1.6, ⅔ at 1.2 and 1 at 0.7, all inside
contact, while a pair of 5 (h ≈ 3.4) reaches 0.87 at the edge of contact and passes ½ at r ≈ 4.8,
⅔ at 4.1 and 1 at 3.1.

**The strong-coupling regime** is g = 14, the coupling when this was derived and the one the oracle
page pins, where Y is large in ordinary use: for m = 1 at μ = 0.15, Y = 0.31 at r = 10, 1.3 at 5,
3.0 at 3, and 17.6 in contact (h = 2). The binary under Numbers (masses 0.1 and 0.05) stays below
Y = 0.2. Two consequences, both standard algebra:
- CTW's test-body inertia m(1 − Y) is gone by r ≈ 6 for m = 1.
- (63)'s velocity Hessian for an equal pair moving transversely is m[[1 − Y, ½Y], [½Y, 1 − Y]],
  singular at Y = ⅔ (moving along n, at Y = 1/(1 + ½μr), Gemini's), which m = 1 reaches at
  r ≈ 7.2 (7.3 along n), so inside r ≈ 7 the Lagrangian has no Legendre transform at all.

Order reduction hides this; a Hamiltonian can't. So at g = 14 the strong-coupling completion is the
main design question, not an edge case, and at g = 1 it is still met in contact, and around the
heaviest bodies a little outside it.

### The Hamiltonian (derived here)

Per body, from bare sources at each pair's mean μ̄ and within its cutoff μ̄r < 6:

    Y_a = g Σ_b m_b K_Y,ab,    Yv_a = g Σ_b m_b (1 + μ̄ρ)K_Y,ab,    M_a = m_a F(Y_a),    ν_a = m_a G(Yv_a),

and, with gravity on, §4 on the dressed masses: Φ_a = Σ_b M_b K_ab, S = (1 + Φ/2)², N = 1 − Φ²/4
(Ψ, the floor and the shared well as in §4, every m there read as M):

    h_a = (N_a/S_a)√(M_a² + P_a²/S_a²) − M_a + m_a + ½M_aΦ_a,      v_a = ∂h_a/∂P_a,
    H = Σ_a h_a − Σ_{a<b} g m_a m_b K_Y,ab − Σ_{a<b} [M_a M_b v_aᵀ𝕄_ab v_b + ½ g ν_a ν_b T_ab],
    T_ab = K_Y (v_a·v_b) + rK_Y′(n·v_a)(n·v_b) = K_Y (v_a·v_b) − g3_Y (r·v_a)(r·v_b),

𝕄 being §4's −(7/2)K·1 − ½g3 r⊗r. Without gravity, h_a = √(M_a² + P_a²) − M_a + m_a: the body's
rest mass, CTW's pairwise statics, and a kinetic energy whose inertia is dressed. The stored w is
P/m, as for gravity.

    F(Y) = 1 − Y for Y ≤ ½, ¼/Y beyond;     G(u) = 1 for u ≤ ½, 1/(1 + 4(u − ½)²)² beyond.

Both are C¹, like the metric's floor (ρ = 1/K, so (1 + μ̄ρ)K_Y = (K + μ̄)e^{−μ̄ρ}, smooth through
contact). Below Y = ½ the single-body h is √(m²(1 − Y)² + P²) exactly, CTW's test body at every
speed. Below Yv = ½ the velocity charges are bare, which is what a test body in a moving source's
field needs at first order in the source's speed: its exact L = −m(1 − Y(R))√(1 − v²), R the
source-frame distance, expanded to O(v²), differs from Breit's terms by d/dt[½g m_a m_b v_b·∇Λ]
with Λ′ = rK_Y, which is §2's boost condition, so in Breit's gauge the coefficient is ½g m_a m_b to
all orders in Y (Gemini rechecked it). The first-order Legendre form drops the ½AᵀJA its square
root would carry, O(Y²v_b²) even below the hinge: a co-moving test body at Y = 0.4 accelerates
wrong by ≈ 0.28v_b² of itself (Gemini's measurement on `yh.py`). The cross term uses rK_Y′ with the
actual r, the boost condition on the kernel; shared-breit's ρK_Y′ agrees only outside contact.

**Choices past Y = ½ (speculative).** Nothing in print fixes the O(g²v²) terms, and the linear
theory itself fails at Y = 1, so F and G are chosen for behaviour:
- F > 0 keeps the inertia positive; ¼/Y is the hinge's C¹ continuation, falling like the
  self-consistent exponential coupling's W(Y)/Y ~ ln Y/Y up to the logarithm.
- G bounds the velocity coupling. At first order the drift is v_a − J_a𝒟_a, J = ∂v/∂P. With bare
  charges a light body beside a heavy one gets a drag up to ½Y_a/F_a·|v_b|, which with the hinge's F
  is 2Y²|v_b| (at Y = 25 it passes c once v_b ≈ 0.001). The coupling's coefficient is K_Y across n
  and K_Y − r²g3_Y = −μrK_Y along it (outside contact), and |K_Y − r²g3_Y| ≤ (1 + μ̄ρ)K_Y
  everywhere, since −rK′ ≤ K for the spline. So G reads Yv, not Y, and F(Y) ≥ F(Yv) bounds every
  pair in both directions: the drag stays below max ½uG/F = 0.73|v_b|, under the 4/(3√3) ≈ 0.77 at
  which ẋ = v + (1 − v²)^{3/2}β can pass c, and the pair's Hessian in P below max ½uG²/F = 0.62 of
  its diagonal, so H stays convex. Gating on Y alone was Gemini's catch: at g = 14 an equal pair of
  5 at r ≈ 14 (μr ≈ 2, Y ≈ 0.6) had a negative eigenvalue (bodies drifting against their momenta),
  and a body of 0.05 beside a 5 moving at 0.9 reached |ẋ| = 1.45 (`convexity.py`).
- What it costs: past Yv = ½ the cross term is suppressed, a second departure from boost invariance
  at O(Y²v²) beside the one above; through O(g v²) it holds.

**Considered and set aside** (the numbers at g = 14). Each, with its reason:
- *Self-consistent exponential coupling* (m(φ) = m e^{−φ}, stationary at s = M/γ). E > 0,
  monotone, ∂E/∂m = e^{−Φ} > 0, but without self-fields the point-particle problem has several
  stationary branches once Φ ≳ 1. For an equal pair at x = 17.6 the symmetric (E = 0.46) and a
  one-screened branch (E ≈ 1) both solve it, and nothing selects one.
- *Its variational trial s = m W(x)/x.* Exact for equal pairs, symmetric crowds and test bodies,
  error falling as g^4.5–5 at weak coupling, but for unequal masses at strong coupling
  ∂E/∂m_light turns negative where the exact theory's is positive (pair 1 : 0.2 at r = 4: −0.22 against +0.03).
- *§4's form with a dressed rest energy, h = √(M² + p²) + ½mY, M = mF.* Any positive F turns an
  equal pair repulsive by Y = 2 (by ln 2 for e^{−Y}); for e^{−Y} an equal pair at r = 0.28 sits
  24Σm above the same two bodies apart.
- *F = 1/(1 + Y).* Smooth and positive, but it moves the test body's periapsis advance from
  −16.6° to −1.1° an orbit on the binary's orbit: precession reads F at O(Y²). 1/(1 + Y + Y²)
  still gives −13.0°.
- *e^{−Y}.* Inertia e^{−17.6} in contact; ẋ becomes a step in P, and f32 underflows past Y ≈ 87.
- *Minimal coupling* √(M² + (P − A)²). It removes the first-order drag but leaves a second-order
  one, ¼Y_aY_b(1 + Y_a)(1 + Y_b): about 50 for 5 and 0.05 in contact.
- *A gauge without cross terms*, from the generator ¼g m_a m_b(v_a − v_b)·∇Λ. It brings a static
  ¼g²m_am_b(m_a + m_b)rKK′ term, repulsive at strong coupling.

### With gravity

Gravity reads the dressed mass as source and as test mass. Expanding h_a to O(gG) at rest, −½Σ
M_aΦ_a = −½Σ m_am_bK(1 − Y_a − Y_b) gives the seagull +Σ m_aΦ_aY_a in H, the printed cross term
(LITERATURE §12). `yukawa_breit.py` checks the whole Lagrangian against EIH + scalar Breit + seagull
for three bodies. Two alternatives fail:
- **Bare sources, M as test mass, ½MΦ correction** (cheapest). Half the seagull is missing (ε⁶ in
  the check), and the pair force −½(M_am_b + M_bm_a)∇K breaks universal free fall: a far test
  body falls toward a screened source at half strength.
- **Bare sources with §4's ½mΦ correction.** Each pair's energy is (m_am_b − M_am_b − M_bm_a)K, so
  gravity repels once both bodies are screened below half their mass.

The N-body seagull is star-shaped around each body (synthesis). Static gravity couples to a
massless scalar's field energy through √−g g^{ij}, which is δ^{ij} + O(U²) in isotropic
coordinates, so the only gravity–scalar vertex at 1PN is the bodies' own (Gemini checked this,
and that the cubic static vertex vanishes too). For a massive scalar √−g·½μ²φ² gravitates too,
at the seagull's order; the next subsection derives it and puts it in the passes' form.

### The scalar's mass term

**The two-body static sector is in print (LITERATURE §13); the N-body form is derived here and
checked; the bond's exponent, gravity's charge past W = ½ and the clouds' spread are choices.** At
O(Gg) the massive field's own energy gravitates. Without it a bound Yukawa pair pulls a distant body
as if it were heavier by μr|V|, which breaks the equivalence principle at 1PN; the seagull alone is
the massless theory's sector. With μ₀ = 0.15 it is 0.2 of the seagull for a pair of 1 at the edge of
contact, 1.0 at r = 5 and 2.9 at r = 10, and in crowds about half the seagull, mostly three-body.
Against the Yukawa bond itself it is μ̄(M_a + M_b)(γ + ln 2μ̄r) far out, of order one for bodies of
2–3 at μ̄ = 0.15 though the field is weak there, so the bond takes it as an exponent.

#### What it is

- **One vertex** (standard; LITERATURE §13): the mass term's √−g = 1 + 2U gives
  ΔL = −(μ²/4π)∫Uφ² d³x, and the gradient term has none at 1PN. A static massive field's active
  mass is negative, so "gravity attracts the field's positive energy" has the sign wrong: the
  active mass is ρ + 3p, not ρ (LITERATURE §3).
- **First order is the vertex on the flat-space fields** (Fokker stationarity): with αφ = −Y,
  ΔH = +(μ²/4πg)∫U Y² d³x > 0, the seagull's sign. The source's √(−g₀₀) in its own action is the
  seagull, and the field equation's change near the masses enters only at second order. There is
  no other vertex at this order.
- **What it does.** The field's range is set in proper distance: it decays as exp(−μ∫(1 + U)dl),
  so the space gravity stretches between two bodies weakens their Yukawa bond. That is the
  two-body part's leading μr ln 2μr. A distant body sees the pair's cloud as a negative mass,
  μr|V| far out, which is the virial piece of the pair's Tolman mass: for a circular pair
  2T = −(1 + μr)V_Y, and 3T + 2V_grav + (2 + μr)V_Y = E, the seagull supplying the 2.

#### Against print

The two-body sector is in print twice (LITERATURE §13), and both match:

- **Diedrichs, Schmitt and Sagunski's eq. (64):** their (M₁q₂² + M₂q₁²) term is A below, and their
  q₁q₂M term is C below without its γ, which their App. E shows present before eq. (66) absorbs it
  into q_phys; eq. (65)'s M_phys = M + ½gμm² is the cloud's tail below. `print_compare.py` matches
  A and C to 12 digits.
- **Hohmann et al.'s eq. (36),** mapped through the frame change (ω₀ = (1 − 3g)/2g, ω₁ = −1/2g,
  V₃/V₂ = ½, m_ψ = μ), gives the test-body energy's U² term as ours with ln μr in place of γ + ln
  2μr. The difference, (γ + ln 2)g x e^{−x}U², is a homogeneous e^{−μr}/r piece in their ψ⁽⁴⁾, a
  point source −8πμ(γ + ln 2)δ³ that their antiderivative picks up without the condition at r = 0
  (Gemini, by sympy on their eqs. (31)–(32); the 1/r pole is visible in (32)). It equals a finite
  shift of the source's scalar charge, the convention DSS make explicit. Two routes here take the
  regular solution and agree with γ + ln 2x: the field solve's c = b case at x = 2 gives 0.996 of
  it, where ln x would read 0.41, and the heavy body's exact field below matches it to seven digits.
- The seagull is KSSV's (LITERATURE §12). The three-centre integral, the N-body form and a bound
  system's Tolman mass under a Yukawa force weren't found in print (a search by Gemini, and the two
  papers above, which treat binaries and a point source).

#### The integrals (derived here)

ΔH = gμ²Σ_{c,b,b'} m_c m_b m_b' T(c; b, b'), b and b' ordered, 4πT = ∫e^{−μ(s_b + s_b')}/(s_c s_b s_b') d³x.

- **Three centres.** In prolate spheroidal coordinates with foci b and b', e^{−μ(s_b+s_b')}/(s_b s_b')
  d³x = (R/2)e^{−μRξ} dξ dη dφ, uniform in η and φ: each confocal spheroid carries the charge
  density of a conducting one, whose potential outside is uniform on spheroids. So T depends on c
  only through σ = r_cb + r_cb':

      T(σ, R) = [e^{−μR} ln((σ+R)/(σ−R)) + e^{μR}E1(μ(σ+R)) − e^{−μR}E1(μ(σ−R))] / 2μR.

  Its first term is the potential of the cloud's charge (2π/μ)e^{−μR} spread uniformly on the
  segment; the E1 terms are the near zone, decaying as e^{−μ(σ−R)}. On the segment (σ = R) it is
  [e^{−μR}(γ + ln 2μR) + e^{μR}E1(2μR)]/2μR. Past the near zone the three-body energy is
  |V_bb'| μ∫_seg U_c dl.
- **Self pieces.** b = b' is a shell theorem: T_self(r) = (1 − e^{−2μr})/2μr + E1(2μr). Its tail
  1/2μr, with the self-seagull at K_Y(0) → −μ, is −½gμm_b²Φ_b = −E_self·Φ_b for E_self = ½gμm²,
  the field's self-energy gravitating as it should: absorbed into m with the self-energy the sim
  already drops. c = b = b' is a position-independent constant (log-divergent), absorbed the same
  way. Under the Higgs, μ_a ∝ √m_a makes both depend on m, which a renormalized m(φ) carries; the
  sim's m is read as that mass, so neither term appears.
- **Two bodies** (renormalized), x = μr:

      ΔH₂ = g m₁m₂(m₁ + m₂) B(x)/r²,   B = A + C,
      A(x) = x²E1(2x) − (x/2)e^{−2x}         (each body's cloud less its tail, in the other's U)
      C(x) = x[e^{−x}(γ + ln 2x) + e^x E1(2x)]   (c at either end of the pair's cloud)

  B/e^{−x}, the ratio to the seagull, is −0.004, 0.094, 0.53, 1.58, 4.32, 11.1, 18.8 at
  x = 0.05, 0.2, 0.5, 1, 2, 4, 6; B ≈ −x/2 for small x and changes sign at x = 0.067, where the
  bodies sit inside each other's clouds.
- **A heavy body's field, exactly.** With √−g g^{ij} = δ and √−g = 1 + 2M/r, a body's own field is
  q Γ(1 + k) W_{−k,1/2}(2μr)/r (Whittaker), k = μM, normalised so rφ → q. Its first order in k is
  −kC(x)/x to seven digits, a third route to C with γ + ln 2x; far out it is e^{−μr}(2μr)^{−k}, the
  proper-distance log to all orders.

#### For the passes

The three-body sum is N³, but its far part factors per body: summing μR|V|·½(Φ_b + Φ_b'), the
trapezoid of ∫_seg U_c dl, over pairs gives ½Σ_a m_aZ_a Φ_a, with

    Z_a = g Σ_b m_b μ̄ e^{−μ̄ρ_ab}

beside Y in the same sum. Since Y enters gravity through M = m(1 − Y + …), the term folds into
gravity's charge:

- **Gravity's charge** is M^g = m F(Y + ½Z), source and test mass, with Φ_a = Σ_b M^g_b K_ab; the
  inertia stays M = m F(Y). In h_a, (N/S)√(M² + P²/S²) − M + m + (M^g − M)(N/S − 1) + ½M^gΦ. At
  O(Gg) this is the seagull and ½Σ m_aZ_aΦ_a; a test body's free fall stays universal, since
  M^g/M depends only on where it is.
- **The pair remainder**, the two-body part the trapezoid doesn't hold:
  g(m_a²M^g_b + m_b²M^g_a) K²A(μ̄ρ), and C taken into the bond as an exponent,

      −g m_am_b K_Y (e^{−ε} − 1 + ε_Z),   ε = (M^g_a + M^g_b) K C(μ̄ρ) e^{μ̄ρ},
      ε_Z = (M^g_a + M^g_b)(μ̄/2)(1 − e^{−κμ̄ρ}),

  ε_Z being the share of C that M^g's ½Z (and the spread) already carry, so that at O(Gg) the pair
  holds C̃ = C − (x/2)e^{−x}(1 − e^{−κx}). Kept linear, the C part is |V|μ̄(M_a + M_b)(γ + ln 2μ̄r)
  far out and passes the bond itself once that reaches one: at μ̄ = 0.15 the total pair force turns
  repulsive for 3 and 3 and for 5 and 0.01 at g = 14 (over r ≈ 12–34), and for 5 and 5 at g = 1,
  where the field is weak (Gemini found it; `pair_force.py`). The exponent is the proper-distance
  reading carried to all orders, and against the heavy body's exact field it is within 1.3, 6, 12
  and 27% at k = 0.15, 0.3, 0.45 and 0.75 (bodies of 1, 2, 3 and 5), its large-r ratio to the exact
  bond being Γ(1 + k)e^{γk}; the linear form goes negative past k ≈ 0.4, and an exponent of C̃ alone
  with the far share left linear goes negative at k = 0.75. With it the pair force stays
  attractive in every case above (least 0.05 of the adopted H's, 5 and 5 at g = 14).
- **The clouds' spread.** The trapezoid puts each pair's cloud at its ends, so a third body
  within ~1/μ of an end sees 1/r where the cloud gives a finite value: +6…+14% on the three-body
  energy at the sim's densities, and 42–45% RMS on its force. Spreading the clouds' cross terms,
  Σ_{a<b}(δ_aM_b + M_aδ_b)K_ab e^{−κμ̄ρ} with δ = M^g − M ∈ [−M, 0], which at O(Gg) turns each
  1/r_ac into (1 − e^{−κμ̄r})/r, brings that to +1…+2% and 4% at κ = 3 (+0.2…+0.8% at μ = 0.4,
  ±0.2% at μ = 1). δ is bounded by M, so the term stays below gravity's own scale in contact at
  any g (at most 0.017 in the contact clusters below), where its O(Gg) form −½Σ m_aZ_aΨ_a,
  Ψ_a = Σ_c m_c e^{−κμ̄ρ}K, taken literally passes the rest mass even at g = 1 (−8.9 against
  Σm = 7.9 for six bodies) and reaches −200 at g = 14.
- **On the compact kernel** every r is ρ = 1/K: B(μρ)K² is finite and smooth through contact
  (ρ ≥ h/2.8, dρ/dr = 0 at r = 0), and z = μ̄e^{−μ̄ρ} needs no K.
- **Order.** Y, Yv and Z in one sum ahead of the main pass (which §9 needs for gravity anyway),
  then M, ν and M^g; Φ from M^g; the weights pass adds to ∂H/∂M^g the remainder's
  gΣ_b[m_b²u_A + m_am_b(K²C e^{−ε} − u_Z)] (u_Z = K²(x/2)e^{−x}(1 − e^{−κx})) and the spread's
  Σ_b M_bq_ab, and to ∂H/∂M the spread's
  Σ_b(M^g_b − 2M_b)q_ab; then Λ = m[F′(Y)H_M + F′(W)H_{Mg}] and Λ_Z = ½mF′(W)H_{Mg}, W = Y + ½Z.
  The pair pass adds the remainder and the spread at fixed masses, and Z's chain
  g(Λ_Z,a m_b + Λ_Z,b m_a)∇z. A node of the near tree then needs Σm², Σm M^g, ΣM^g and ΣΛ_Z
  (and ΣM, if it lacks it) beside what it sums now.
- **The mass slope** adds, per pair, the remainder's explicit masses, the Z chain's g z Λ_Z of
  the other body, and the derivatives of z, u_A, the bond's exponent and q through μ̄ (∂μ̄/∂m_a = μ_a/4m_a under
  the Higgs) and through the support (R′ = R/3m). `yh_grav.py` has all of it in closed form;
  `check_grav.py` checks force, velocity and ∂H/∂m against finite differences of H.
- `capture.wgsl` prices H, so a merge needs these terms in its closure, as with the rest of §9.

#### Numbers (μ₀ = 0.15; every ratio here is free of g, since all of it is O(Gg))

| pair of 1, h = 2 | r = 0 | 1 | 2 | 3 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|---|---|
| μρ | 0.107 | 0.161 | 0.30 | 0.45 | 0.75 | 1.5 | 3.0 | 6.0 |
| two-body / seagull | 0.018 | 0.057 | 0.21 | 0.44 | 1.0 | 2.9 | 7.5 | 18.8 |
| far three-body / its seagull share (μρ/2) | 0.054 | 0.080 | 0.15 | 0.23 | 0.38 | 0.75 | 1.5 | 3.0 |

- Crowds of 10–60 bodies of 0.3–2, spacing ≥ 2, in disks of radius 8–25: the term is 0.42–0.59
  of the seagull, 64–90% of it three-body.
- A circular pair of 0.005 at μr = 0.9, g = 14, pulling a body 300 away: the adopted H
  over-gravitates by 0.9985 μr|V|; with the term, −0.003 μr|V|.
- Contact clusters (3–12 bodies, Y to 64): m(F(Y) − ½Z) goes negative at g = 14 and in two of
  three clusters at g = 1; ΣM^g is 0.80–0.92 of ΣM.
- Through contact at g = 14 with gravity (the strong-coupling cases of `strong.py`) the closure is
  second order in the step as before (3.5×10⁻⁴ → 2.2×10⁻⁵ of peak |V|), drift stays below 0.99c.

#### Choices

- **The bond's exponent.** O(Gg) fixes only its first order; the exponential is the WKB form
  of the range in proper distance, checked against one exact case (a heavy body and a test
  charge). Its error grows as Γ(1 + k)e^{γk} − 1, about 0.82k², which a pair-local form can't
  carry without a guess at the N-body generalisation.
- **M^g = m F(Y + ½Z)** resums gravity's charge past W = ½ with the inertia's hinge. The O(Gg)
  term is linear; taken literally it makes a screened cluster's charge negative. Splitting M^g
  from M is the cost: a body's gravitating and inertial masses differ by the cloud it sits in.
- **κ = 3** is fitted to crowds at μ = 0.15–1. It has an anchor: setting the spread form at c on
  b equal to T(R, R) gives κ = 5.2, 3.7, 3.1, 2.4, 1.7, 1.1 at μR = 0.1, 0.3, 0.5, 1, 2, 4 (Gemini),
  so 3 matches near μR ≈ 0.5. Closer crowds than the sim's do worse (−2.6% at spacing 0.075/μ,
  against the trapezoid's +40%), and so does c at the end of a long pair (×1.5 at μR = 2, ×2.1 at
  4, against ×5.1 and ×7.7), where the pair is already e^{−μR} down. κ = ∞ (`kappa=None`) is the
  bare trapezoid.
- **μ̄ in every pair factor** (Z, A, C̃, the spread), as §6 does for K_Y: first order in the
  Higgs's gradient across the pair.
- **Bare cloud charges, dressed gravitating masses.** The difference is beyond this order; the
  clouds are sourced by g m, gravity reads M^g, which is the adopted pattern. At Y ≫ 1 this makes
  the remainder ∝ 1/Y while gravity's own energy goes as 1/Y², so in contact at g = 14 it is
  50–275 times the screened gravity (Gemini). It is a small fraction ε of the Yukawa bond, which
  H keeps bare, and that comparison is the one that moves the bodies; dressing the cloud
  charges (m → M) would scale it with gravity instead.
- **γ stays in C.** The action's charge g m makes charge exactly proportional to mass; DSS's
  q_phys would shift each body's charge by γμm-relative amounts.

#### What it isn't

- Static only, which is all of O(Gg) at 1PN; its O(Gg v²) terms are 2PN.
- At strong coupling, Y ≫ 1, nothing at 1PN controls it: the resummation keeps the charge
  positive and bounded, not right.
- The cutoff μ̄r < 6 jumps the resummed bond, g m_am_b K_Y e^{−ε}, smaller than today's jump by
  e^{−ε}; linear, the remainder alone would have jumped by ≈ 19(m_a + m_b)/r of it.
- `field_solve.py` holds U fixed, so it checks the field's response and the source's redshift
  but not the metric's response to the field's stress; that side rests on DSS's diagrams and
  Hohmann's coupled solution, both of which it matches.

### Forces, drift and the mass slope

All at fixed P. With 𝒟_a = M_aD^G_a + ν_aD^Y_a, D^G_a = Σ_b M_b𝕄_ab v_b and
D^Y_a = ½g Σ_b ν_b[K_Y v_b − g3_Y r(r·v_b)] (r = x_a − x_b):

- **Drift:** ẋ_a = v_a − J_a𝒟_a, J = ∂v/∂P = (N/S³)[1/ε − PPᵀ/(S²ε³)], ε = √(M² + P²/S²).
- **Weights:** λ_a = −∂H/∂Φ_a = −(∂h_a/∂Φ_a − ∂_Φv_a·𝒟_a), §4's with M, its velocity channel taking
  the Yukawa terms too (v_a depends on Φ_a). Then
  H_M,a = (N/S)M_a/ε_a − 1 + ½Φ_a − ∂_Mv_a·𝒟_a − v_a·D^G_a − ζ_a, with ζ_a = Σ_b λ_bK_ab and
  ∂_Mv_a = −(N/S³)P_aM_a/ε_a³; H_ν,a = −v_a·D^Y_a; and Λ_a = ∂H/∂Y_a = m_a(F′H_M,a + G′H_ν,a).
  Λ is positive at rest with gravity (a deeper Y lowers M and with it the gravitational binding)
  and where the kinetic term dominates (a lower M costs kinetic energy at fixed P); it vanishes at
  rest without gravity. With the gate, ν reads Yv, so its share moves to Λv_a = ∂H/∂Yv_a =
  m_aG′(Yv_a)H_ν,a and Λ_a = m_aF′H_M,a.
- **Force on c:** Σ_b r_cb{−g3_Y·g(m_cm_b − Λ_bm_c − Λ_cm_b) − g3(λ_bM_c + λ_cM_b)}, plus the pair
  terms' gradient at fixed v: ½gν_cν_b∇T + M_cM_b∇(v_c𝕄v_b), with
  ∇T = −g3_Y r(v_c·v_b) + g5_Y r(r·v_c)(r·v_b) − g3_Y[v_c(r·v_b) + v_b(r·v_c)].
  The gate adds Σ_b r_cb·g(Λv_bm_c + Λv_cm_b)e(1 + μρ + μ²ρ²)g3, the gradient of
  q = (1 + μρ)K_Y = (K + μ)e^{−μρ}, with dq/dK = e(1 + μρ + μ²ρ²). The Yukawa statics stay one
  coefficient per pair, Ξ_cb = g(m_cm_b − Λ_bm_c − Λ_cm_b).
- **Mass slope** (the Higgs's charge is m′(φ) times this):

      ∂H/∂m_c = 1 + F_cH_M,c + G_cH_ν,c + Σ_b { gK_Y(Λ_b − m_b) − (∂K_Y/∂m_c)Ξ_cb
                 − ½gν_cν_b[(∂K_Y/∂m_c)(v_c·v_b) − (∂g3_Y/∂m_c)(r·v_c)(r·v_b)]
                 + gqΛv_b + g(∂q/∂m_c)(Λv_cm_b + Λv_bm_c)
                 − (λ_cM_b + λ_bM_c)(∂K/∂h)R_c′ − M_cM_b v_cᵀ(∂𝕄/∂h)v_b R_c′ },

  through μ̄ (∂μ̄/∂m_c = μ_c/4m_c) and the support (R′ = R/3m):
  ∂K_Y/∂m = −e·∂μ̄ + e(1 + μρ)∂K/∂h·R′, ∂g3_Y/∂m = −g3μρ²e·∂μ̄ + [(1 + μρ)e ∂g3/∂h + g3μ²ρ³e ∂K/∂h]R′,
  ∂q/∂m = −μρe·∂μ̄ + e(1 + μρ + μ²ρ²)∂K/∂h·R′,
  e = e^{−μρ}, ρ = 1/K, ∂K/∂h and ∂g3/∂h from `kernelDh`. The radius is the bare mass's, so the
  support terms carry the bare R′ while the dressing enters through M. At rest the Yukawa part is
  today's Newtonian ∂V/∂m. Because this is ∂H/∂m of the one H, φ̇ terms need no separate
  treatment, and §6's open ledger under Relativity closes.

`yh.py` implements all of it and `check_yh.py` checks it against central differences of H, for
two to five bodies, deep overlaps among them, at Y up to 113, with and without gravity and the
Higgs: velocity 4·10⁻⁸, force 3·10⁻⁶ (finite-difference noise on forces near zero), ∂H/∂m 10⁻⁹.

### Passes and the tree

- **Yukawa alone:** potentials (Y and Yv, one exp for both → M, ν), weights (D^Y → H_ν, H_M, Λ
  and Λv, all local now), force;
  at the midpoint Y and D^Y again. That is §4's count, run for Yukawa where today it runs inside
  the force pass alone, so Relativity with Yukawa and no gravity gains up to four pair passes a
  substep (fewer where those passes already run).
- **With gravity:** Y comes first, since Φ is sourced by M. The weights pass sums D^G, D^Y and λ,
  then a new pass sums ζ = Σλ_bK_ab for Λ, then the force. At the midpoint it is Y, Φ, D. So
  gravity's passes gain two at the force and one at the midpoint. ζ can't fold into the force
  pass, because x_c → Y_a → M_a → Φ_b is a two-hop chain.
- **Node aggregates,** all linear in the sources: Σm (Y, Yv, Ξ), ΣM (Φ), Σν v (D^Y), ΣM v (D^G),
  ΣΛ, ΣΛv and Σλ, Σmμ as now. Nothing is quadratic in a source, so scalar Breit's Mbar (`wellM`) and
  the order-reduced term H go. The scalar's mass term adds ΣM^g (Φ's source now), Σm² (the
  remainder's m_b², exact) and ΣΛ_Z; its bond's Σ = M^g_a + M^g_b reads the node's mean body,
  ΣM^g/count, as the shared well does.
- **Cost per pair,** beyond today's: one more exp(−μρ) in each pass that reads Y or D^Y. The force
  needs g5_Y, which `kernelYukawa` already returns.

### Numbers

An eccentric binary (g = 14, masses 0.1 and 0.05, μ = 0.02, apoapsis 24, Kepler e = 0.5 for
g(m₁ + m₂), periapsis ≈ 9 at a relative speed near 0.6), over 2.2 orbits (`binary.py`). Swing is
(max − min)/peak |V|:

| Dynamics | DOP853 | 8 / unit | 32 / unit | Advance / orbit |
|---|---|---|---|---|
| today, order-reduced Breit (leapfrog) | 0.353% | 0.354% | 0.353% | −12.0° |
| this H, Störmer–Verlet | 3·10⁻⁹ % | 2.6·10⁻⁴ % | 1.6·10⁻⁵ % | −15.1° |
| this H, explicit kick + midpoint drift (the sim's shape) | | 3.3·10⁻⁴ % | 2.1·10⁻⁵ % | −15.1° |
| CTW (65) with exact kinetics | 3·10⁻⁹ % | | | −12.6° |

- **Second order:** the swing falls by 16 from 8 to 32 substeps a unit, in both integrators.
- **The orbits differ at 2PN,** as they should at v ≈ 0.6: −15.1° against today's −12.0° and
  CTW's −12.6°.
- **Which is nearer,** on the test body's evidence (`testbody.py`, a light body about a fixed 0.15
  on the same orbit): the exact answer is −16.6°, this H's single-body limit gives the same, and
  CTW's (65) −18.6°, its p²/2m dressing truncated at v ≈ 0.55. So this H is nearer the linear
  theory where that is known.
- **Variants on the binary:** F = 1/(1 + Y) with ν = mF² gives −5.8°; the hinge with ν = mF²,
  −10.6°; bare ν, −15.1°, the same as G here, since Yv < ½ throughout.

Strong coupling (g = 14, μ₀ = 0.15, the sim's defaults until 2026-12-31 and still the oracle
page's g), Störmer–Verlet (`strong.py`):

| Case | swing at 1/32, 1/128 of peak \|V\| | 1 − max \|ẋ\| | max Y | min F | ∂H/∂m at the deepest point |
|---|---|---|---|---|---|
| m = 1, 1 released 20 apart, through contact | 4.6·10⁻⁴, 2.9·10⁻⁵ | 1.3·10⁻⁶ | 17.6 | 0.014 | −13.4, −13.4 |
| 0.05 thrown at 0.3 through 5 | 3.2·10⁻⁴, 2.1·10⁻⁵ | 1.6·10⁻⁹ | 84 | 0.003 | +0.22, −63.7 |
| 1, 0.6, 0.3 with gravity | 3.4·10⁻⁴, 2.2·10⁻⁵ | 0.015 | 26.5 | 0.009 | −9.6, −12.2, −22.5 |
| 5, 5 released 18 apart, through r ≈ 14 (μr ≈ 2) and contact | 1.7·10⁻⁴, 1.1·10⁻⁵ | 2.4·10⁻⁸ | 47.7 | 0.005 | −37.3, −37.3 |
| the same with gravity | 1.6·10⁻⁴, 9.7·10⁻⁶ | 0.042 | 47.7 | 0.005 | −37.4, −37.4 |
| 5 at 0.6 past 0.05 at −0.5, offset 2 | 3.2·10⁻⁴, 1.8·10⁻⁵ | 2.8·10⁻⁹ | 84 | 0.003 | +0.14, −58.3 |

- **Every step's fixed point converged,** so H stayed convex in P, through the radial window that
  broke the ungated version.
- **Gravity barely acts in contact** between screened bodies: two of 5 at Y ≈ 48 weigh 0.026 each
  to gravity.
- **Bodies stay below c,** but bindings many times the rest masses make the infall
  ultra-relativistic, as they must with exact kinetics. The light body reaches γ ~ 10⁴ on an
  inertia of 0.003 of its mass.

### What it isn't

- Beyond O(g v²) it is CTW only where that is known: a test body in a static source's field below
  Y = ½, at every speed. The O(g²v²) two-body terms are unknown; the first-order Legendre form
  misses ½AᵀJA; past the hinges F and G are choices. Boost invariance holds through O(g v²).
- The massive scalar's gravitating μ²φ² is in the pair-local form above; its three-body part
  carries a fitted spread (κ = 3), and the bond's exponent and gravity's charge are resummations,
  all choices past O(Gg).
- At rest ∂E/∂m is Newtonian Yukawa's, so it is negative past Y ≈ 1 (−13 for the equal pair in
  contact at g = 14), and the Higgs there pushes masses up as it does without Relativity. Making it
  positive needs a nonlinear static sector, whose point-particle form has no unique state at g = 14
  (above).
- The cutoff μ̄r < 6 still jumps the energy by g m_am_b e^{−6}K at each crossing. That is today's
  fault, unchanged.
- The shared well's χ on dressed masses is §4's formula with m → M, not rederived for a
  Yukawa-dressed shell.
- `capture.wgsl` prices H, so a merge with Yukawa on needs these terms in its closure, or the
  capture makes or loses their energy.
- A spawn's w from a requested velocity needs ẋ(P) inverted, as for gravity (MODEL.md, Known
  faults).

### As built (2026-12-31)

Without gravity it runs as written. `src/yukawa.js` is the CPU copy of the shaders' terms, and
`tests/yukawa.test.mjs` checks it against finite differences of H, past both hinges and in
contact, with and without the Higgs's μ. `potentials.wgsl`'s main pass sums Y and Yv with Φ and
dresses the velocity it writes; its weights pass, which now runs under Yukawa as well as gravity,
sums D^Y and writes Λ, Λv and the dressing's share of ∂h/∂m; the midpoint sums Y, Yv and D^Y for
the drift's 𝒟/m = G·D^Y at F(Y_mid). `pair-force.wgsl` applies Ξ, the gate's term and ½gν_oν_s∇T,
reading ν v rather than ν and v apart, so a node of the near tree is Σm, ΣΛ, ΣΛv and Σν v at its
centre, and adds the pairs' ∂H/∂m for the Higgs. The ledger books m w²/(G_F + F) and the
velocity charges' pair term at Y now.

With gravity it runs in two layers. The first has gravity read M: `potentials.wgsl` gains a dress
pass ahead of the main one (Y and Yv, so Φ can be sourced by M), its midpoint twin, the ledger's,
and a ζ pass after the weights; every one of §4's terms takes M, the near tree sums ΣM beside Σm,
and the Higgs's own slope is 1 + F·H_M + G·H_ν on every path. `src/near.js` is the CPU copy of the
whole near zone under Relativity, gravity on Yukawa's masses, checked against finite differences of
H in `tests/yukawa.test.mjs` and `tests/metric.test.mjs`. The second adds the scalar's mass term as
its "For the passes" has it: Z summed with Y in the dress pass (`yukZ`, `yukZMid`), M^g = m F(Y + ½Z)
as Φ's source and the static terms' and the well's mass, δ = M^g − M in each body's h and weights
(`metricEnergy` and `metricWeights`' last argument), the clouds' shares of ∂H/∂M^g and ∂H/∂M in
the weights pass, Λ_Z beside Λ (`yukLamZ`), and the remainder, spread and Z's chain in the pair
pass, whose force rides in the PN slot. The bond's A and C need E₁: the shaders take the series
below 1, with γ + ln y + e^yE₁(y) formed without the logarithm's cancellation, and Abramowitz and
Stegun's rational 5.1.56 above (relative error 2·10⁻⁸ against scipy; the polynomial 5.1.53 was
2·10⁻⁷ absolute); `src/yukawa.js` uses a continued fraction above 1. Capture returns early under
Yukawa, since it can't price the dressing or the clouds, and field gravity's grid stays on the bare
mass (MODEL.md, Known faults).

On the oracle page (g = 14): the GPU's force, λ, Λ, Λv and Λ_Z, drift and ∂H/∂m match `src/near.js`
to 2·10⁻⁶–2·10⁻⁵ with gravity, the Higgs and the clouds on, past the floor (Φ ≈ 2.06); the binary
with gravity holds H to 0.0145% of its peak |V| at 8 substeps a unit and 0.0044% at 16; a test body
about a fixed source advances −16.58° an orbit, the exact −16.6°; through the near tree against
pairwise, the force is within 0.04%, λ 0.2%, Z 0.3% and the weights 0.5%; the Higgs's closure with
gravity 0.084%. The Tolman case, a circular pair of 0.005 at μr = 0.9 pulling a body 300 away,
gives M_grav − E = −0.003 μr|V_Y| (`tolman.py` −0.0031; the dressed masses alone, +0.9985). The
clouds cost 8–20% of a substep at 1800 neutral bodies on the near tree.

## 10. Oracles by part

- **3, the compact kernel:** the force is −K′; a softened two-body orbit through contact conserves
  its energy; K is exactly 1/r beyond h; and once Liénard–Wiechert shares K, MP holds at rest at
  every separation, overlap included.
- **4, near-zone gravity:**
  - MP for N ≥ 3 at rest, which tests the three-body terms.
  - The equal-mass rotating triangle, which tests them in motion. In harmonic coordinates ω² =
    (M/a³)[1 − (73/24)M/a], from `triangle.py`, whose method reproduces the binary's −(3 − ν)M/r. It
    agrees with Ichita, Yamada and Asada 2011's eq. 28 (LITERATURE §14, with the binary's), as
    Gemini found. Under exact kinetics the 2PN remainder at m/a = 0.005 is 0.13% of ω², against the
    1PN shift of 4.6%. Launched at that ω the triangle stays rigid; launched at Newton's it
    breathes.
  - The q = m flyby of §1, where E and J are conserved and Newton cancels Coulomb.
  - The eccentric binary's booked energy and the momentum P, with the static unequal pair's net
    force absorbed by P.
- **5, the tree under Relativity:** tree against pairwise, with the 1PN terms' relative error
  within θ and Newton's within θ².
- **6, the Higgs:** two bodies at rest in a relaxed field feel equal and opposite field forces,
  which holds only when force and source come from one m(φ). Outside a quench the ledger
  closes, and through one the ledger plus what its ramp and bath took. In uniform φ, Yukawa's range is 1/(μ₀√φ).
- **9, Yukawa's Hamiltonian:** the GPU's force, Λ and Λv, drift and ∂H/∂m against `src/yukawa.js`
  past the hinges and in contact, pairwise and through the near tree; 1500 dressed bodies through
  the tree against pairwise; the eccentric binary of `binary.py`, whose swing quarters as the
  step halves, read through the ledger's lagged sync (MODEL.md, Known faults). With gravity, the
  same against `src/near.js` with Λ_Z and Z, past the floor; the binary with gravity; a test
  body's advance, −16.6° an orbit; and the Tolman case, a bound pair's pull on a far body equal
  to its energy's.
- **Field gravity:** a binary orbiting through a bump in φ, the Higgs's mass coupling off, keeps
  one energy with the field, measured against the coupling's own swing; with the Higgs, the
  closure's gravity run. The grid's Φ is the direct sheet convolution less its mean.
- **7, the dilaton:** the same reciprocity and closure. In a static gradient, a charge at rest
  accelerates at g q²∇χ/[(m + U(χ))(1 + gχ)²].
- **8, holes:** a test body's ISCO at isotropic (5 + 2√6)M/2, and Schwarzschild's periapsis
  advance; Reissner–Nordström's ISCO from the cubic; capture at the photon sphere; MP to all
  orders for extremal holes at rest; the merged hole's four-momentum equal to the pair's. As
  built (the oracle page's contact case): every radius the photon sphere of `src/config.js`
  holeRadius, and across a capture, with one charge, two and under Yukawa, the ledger unmoved
  and Σ m w kept (§4, Capture at the photon sphere, as built).

## 11. The delayed fields' column

Under Relativity the bodies move in Liénard–Wiechert's fields, while the ledger books a pair of
charges as Darwin's energy, U = qqK + ½qq[K v_a·v_b + g3 (v_a·r)(v_b·r)] (the energy function of
L's pair term −qqK + ½qq[K v_a·v_b + g3 (v_a·r)(v_b·r)], which is bilinear in the velocities, so
Σ v·∂L/∂v − L adds it with a plus sign). The column is the running energy of what Darwin leaves out:
its rate is Σ_a (P_D,a − P_LW,a), with P_LW the delayed field's power on a, and the ledger's energy
plus the column holds whatever the fields do.

- **The identity** (synthesis). For any Lagrangian, E = Σ p·v − L changes along any path at
  Σ v·(ṗ − ∂L/∂x). Split into the bodies' own part and the pair term, the pair term's share is
  −Σ_a v_a·F_D,a with F_D,a = ∂L/∂x_a − d/dt ∂L/∂v_a evaluated on the actual path, its
  accelerations included. So Σ_a v_a·F_D,a = −dU/dt whatever moves the bodies, and the column's
  rate is exactly the fields' power beyond Darwin's.
- **Derived here:** each ordered pair's P_D = v_o·F_D(o←s) in closed form, with r = x_s − x_o,
  a = v_o·r, b = v_s·r, c = v_o·v_s, ṙ = v_s − v_o, e = r·ṙ, A the source's acceleration and the
  kernel's K′ = −ρg3, g3′ = −ρg5:

      P_D = −qq g3 a + ½qq[g5 a² b − g3 v_o² b]
            − ½qq[−g3 e c + K v_o·A − g5 e a b + g3 (v_o·ṙ) b + g3 a (A·r + v_s·ṙ)]

  The observer's own acceleration drops out (v_o·∂/∂v_o of a term linear in v_o is the term).
  Checked: `dipole_column.py` evaluates v_o·(∂L/∂x_o − d/dt ∂L/∂v_o) symbolically on two kernels
  at random points of two arbitrary paths and matches the closed form, and the pair's two powers
  sum to −dU/dt, both to 10⁻¹⁶.
- **What the column carries** (standard, then checked here). The delayed field expanded in the
  delay is Darwin's to O(v²), and its next term is (2/3)Σ q ȧ, the same at every body: a charge's
  own share is its radiation reaction, which the Larmor pass takes and emits as photons, and the
  partners' shares do the work the column books. Over an orbit that work averages
  −(2/3)·2q_a q_b⟨a_a·a_b⟩, the interference of the charges' light, so photons and column together
  radiate (2/3)|Σ q a|² in the compact limit. Checked on the exact rotating dipole (±q at radius r,
  speed v, the partner's field Liénard–Wiechert's from its delayed state, in 30-digit arithmetic):
  the column over the photons is 0.9999 at v = 0.005, 0.988 at 0.05, 0.953 at 0.1 and 0.828 at 0.2,
  the fall being the pair's size against its wave, (kd)² = (2v)².
- **As built:** `pair-force.wgsl` `darwinPower`, with A the source's dv/dt from the kick's dw/dt
  (its `Potentials.accel`) and the velocities the ones the ledger reads. A removed source has left
  the ledger, so its field's whole work goes to the column. The oracle (the rotating dipole at
  v = 0.1 over an orbit on a step of 1/64) finds the photons within 0.8% and the column within 2%
  of the exact dipole; the column's error is first order in the step (0.5% at 1/256, about 6% at the
  automatic step of that slow orbit), cause not isolated.
- **Since step 7** (a9, 2026-12-31: §12's choice (b), for the charges too) the column is no
  separate account: each observer's P_D − P_LW goes into its own light accumulator
  (`quanta-ledger.wgsl` `addDelayedWork`), so the photons carry the coherent total, within 1.4% on
  the same oracle. For two bodies the shares are q_a m_a|a_a|²(x_a − x_b) and its partner's, with
  x = q/m (up to (2/3) and the partners' recoil m_a a_a = −m_b a_b), so like charges of different q/m
  split the pair's emission into a positive and a negative share: at x = 0.3 and 0.1 the one
  is +0.06, the other −0.02 and the pair 0.04. Left where it is, a debt never emits while its
  creditor emits its whole share, and the pool would hold 1.5 times the pair's light. So a body
  owing more than half a photon hands the debt to the nearest body in credit (`settleFind`,
  `settleApply`, in slot order).

## 12. Yukawa's delayed field and its column

Under Relativity Yukawa acts at equal times through §9's Hamiltonian, and each body emits pions
at the massless scalar's rate, (1/3)g|F′|², from its Yukawa force alone. That rate has no gap and
no coherence (MODEL.md, Known faults: the pions radiate body by body). This section works out
what the delayed field does instead, for a build along §11's lines. The forces stay H's, and the
partners' delayed fields add what H leaves out. Each body's own reaction, gapped, is what its
pions carry. Step 7 built it with choice (b) below (a9, 2026-12-31), which the charges took too
(§11); As built, at the section's end, says where the build departs from the plan. The field is LITERATURE §11's linear scalar:
L = −m(1 + ϕ)√(1 − v²) and (∂t² − ∇² + μ²)ϕ = −4πg Σ m√(1 − v²)δ³, so a body's scalar charge is
its mass, and the sim runs g = 1 with μ₀ = 0.15. Four-vectors take the signature (−, +, +, +),
so a·a > 0 for the four-acceleration, while σ² below is positive inside the cone. Gemini read the
section on 2026-12-31 and caught the renormalization's factor of two, the eccentric orbits'
coherence, the ring's endpoint error and the build's three traps; all are folded in.

- **The field** (standard, checked here). The delayed Green's function is
  G = δ(t − R)/R − μθ(t − R)J₁(μσ)/σ with σ² = t² − R², so a world line's field has two parts.
  The light-cone part is −g m√(1 − v²)/(κR) at the delayed point, the massless scalar's
  Liénard–Wiechert potential. The tail, g m μ∫dτ′ F(σ²) with F(z) = J₁(μ√z)/√z, runs over the
  source's whole past inside the cone, and F is entire in σ² and equals μ/2 on the cone.
  Checked:
  - A static source's tail turns 1/R into e^{−μR}/R (10⁻¹⁶, by oscillatory quadrature).
  - Over a uniform world line the light cone and the tail give the boosted Yukawa
    −g m e^{−μr′}/r′ (10⁻⁹). Since γκR is the rest-frame distance, this is the static case in
    the source's frame.
  - G's transform is e^{ikR}/R with k = √(ω² − μ²). The field's dissipative part, sin(kR)/R,
    exists only above the gap; below it e^{−√(μ² − ω²)R}/R is even in ω, so no order of the
    near-zone expansion radiates there.
- **Its derivatives** (derived here, checked). The light cone's come in closed form from
  ∇t_r = −n/κ, ∂t t_r = 1/κ, ∇(κR) = n(1 − v² + R·a)/κ − v and
  ∂t(κR) = (v² − n·v − R·a)/κ. The tail's are the integral of ∂F, where
  F′(σ²) = −μJ₂(μσ)/(2σ²) is finite on the cone (−μ³/16), plus the cone's boundary term
  √(1 − v²)F(0)∇t_r. Both check against finite differences on a circular world line to
  4·10⁻¹⁰.
  - For a bound source the gradient's far past falls as σ^{−5/2}, because it needs the source's
    displacement.
  - ϕ and ∂tϕ fall as σ^{−3/2}, the part that doesn't depend on where the observer is.
  - So on a finite history the gradient is the accurate form: on the same 4000 units of history
    below the gap, the gradient holds a body's own rate to 4·10⁻⁷ and ∂t to 10⁻².
- **A body's own field** (derived here, checked). At the body the tail is finite. Its
  derivatives take the boundary term averaged over directions in the body's rest frame, where
  ⟨∂_α τ_r⟩ = −u_α:

      ∇ϕ_R = g m μ[∫∂F − μγv/2],    ∂tϕ_R = g m μ[∫∂F + μγ/2]

  - In uniform motion ϕ_R = g m μ exactly, at any speed, and both derivatives vanish (10⁻⁹).
  - ϕ_R is not the self-energy, though. The field's own energy holds back half of mϕ_R, so
    the self-energy is ½g m²μ, and the mass renormalizes to m + ½g m²μ, which is DSS's (65)
    (LITERATURE §13).
  - The dynamics say the same. At low frequency the tail's force is inertial,
    −(m/γ)∇ϕ_R = +½g m²μ d(γv)/dt (0.4995 to 0.4999 of it on slow circles at v = 0.001 to 0.6),
    while the momentum m(1 + ϕ_R)γv carries g m²μ γv. The net inertia is ½g m²μ.
  - The sim's masses are the physical ones, so the own force is

        F_own = F_local − (m/γ)∇ϕ_R − d[m(ϕ_R − ½g m μ)γv]/dt

    F_local is the massless local reaction, (1/3)g m²(ȧ^α − a²u^α) (standard: the scalar
    counterpart of Abraham–Lorentz–Dirac), whose power averages to −(1/3)g m² a·a.
  - Checked on an adiabatic boost from rest to 0.5 over a ramp of 100 ≫ 1/μ, which radiates
    nothing. The own force's work is 5·10⁻⁷ of ½g m²μ(γ − 1), while the local term alone does
    0.037 of it, which the tail cancels. Subtracting g m μ instead, as this section first had
    it, does exactly ½g m²μ(γ − 1) of work and leaves an inertia of m − ½g m²μ. That is
    negative for a unit mass at g = 14.
- **The column's force** (synthesis, checked). The bodies keep H's forces. To them the
  partners' fields add δF, from Δϕ = ϕ_delayed − ϕ_near, the part of the linear delayed field
  that H doesn't already have. Here ϕ_near = −g m[√(1 − v²)e^{−μr}/r − ∂t²(e^{−μr}/(2μ))] at
  equal time, ∂t taken at fixed x. It is the field expanded in the delay to O(v²), whose force
  is CTW's O(v²) pair term up to a total derivative (standard; Gemini finds the difference
  −d/dt[½g m₁m₂K_Y(r·v₂)]), which is H's first order in g (`yukawa_breit.py`).
  - The true momentum is m(1 + ϕ)γv and the sim's carries only H's share, so
    δF = −(m/γ)∇Δϕ − d(mΔϕγv)/dt.
  - Its power is v·δF = −m d(γΔϕ)/dt + (m/γ)∂tΔϕ, identically (sympy): a boundary term, the
    energy mγΔϕ that H doesn't hold, less the field's work (m/γ)∂tΔϕ.
  - In §9's dynamics the ledger moves at ẋ·δF with ẋ = ∂H/∂P, which isn't v beside a dressed
    body, so the booking takes ẋ (Gemini), as §11's takes the velocities the ledger reads.
  - Δϕ begins with the delayed field's reaction (the R² term of G, below). It also carries the
    field's conservative terms past H's order. In uniform motion Δϕ = −(1/8)g m v⁴e^{−μb}/b
    across the motion and (1/8)g m μ(1 − μR)v⁴e^{−μR} along it (checked, to O(v⁶)), so the
    transverse term goes as v⁴/b at contact. δF fades there the way the charges' fields are
    softened.
- **What the delayed field carries** (checked here, against the exact balance). For bodies on
  periodic paths, the field's average take is exact in the frequency domain,
  −2g Σₙ ωₙ ∫∫Re[ρₙ*(x)ρₙ(x′)] sin(kₙ|x − x′|)/|x − x′| over the harmonics above the gap (Gemini
  re-derived it by Parseval), and it splits into pairs of bodies. A body's own term is what its
  own reaction does, and a pair's cross terms are what the partners' delayed fields do.
  - Checked on a binary of masses 1 and 0.6 about its centre of mass: circular at v = 0.05 and
    0.2 with Ω = 0.5, 0.2 and 0.1 (μ = 0.15), and on a non-circular path whose speed varies
    nearly threefold, with its fundamental above and below the gap. Each body's own reaction,
    the local term plus its own tail, matches its own term, and the partners' fields (light cone
    plus tail) match the cross terms, to 4·10⁻⁷ or better.
  - The partners' whole delayed field enters these checks, since H's near-zone share does no
    work over a period; Δϕ itself is checked only in uniform motion (above).
  - On the non-circular path the work is the whole force's, −(m/γ)∇ϕ − d(mϕγv)/dt, whose average
    is ⟨−(m/γ)v·∇ϕ⟩ + ⟨mϕγ v·a⟩. Over a period any constant in ϕ drops out of that average,
    which is why it couldn't catch the renormalization; the boost above does.
- **Coherence** (checked). With the charge proportional to the mass, the first harmonic, the
  dipole, cancels. On the circles:
  - the first harmonic's coherent total is 0.000 of the bodies' own at v = 0.05 and 0.001 at
    0.2, what remains going as v⁴;
  - the second, pure quadrupole on a circle, adds in phase: 1.88 to 1.91;
  - the third comes to 0.33 to 0.36.

  So a circular binary above the gap radiates 3% of what its bodies would alone at v = 0.05,
  Ω = 0.5 (6.5% at Ω = 0.2, nearer the gap), and 39% at v = 0.2. One whose fundamental is below
  the gap (Ω = 0.1) radiates 1.8 times its bodies' own, since alone they radiate only the second
  harmonic, which adds.

  That last holds only for circles. A path with a 2Ω term in its positions puts dipole into the
  second harmonic, which cancels. The non-circular binary radiates 7.5% of its bodies' own above
  the gap (second harmonic 0.063) and 0.36% below it (Gemini: 0.034 for a Keplerian e = 0.5
  binary at Ω = 0.16).
- **The gap in a body's own reaction** (derived here, checked). The R² coefficient of G is
  C₂(t) = −δ‴/6 − (μ²/4)δ′ − (μ²/2)θ(t)J₂(μt)/t², whose transform is −ik³/6, real below the gap
  (checked). At dipole order, then, the own force is

      F = (g m²/3)ȧ + (g m²μ²/2)v − g m²μ² ∫₀^∞ J₂(μτ)/τ² [z(t) − z(t − τ)] dτ

  - At low frequency it is +½g m²μ a, the renormalization above:
    2g m²[C̃₂(0) − C̃₂(ω)] = (g m²/3)[(μ² − ω²)^{3/2} − μ³].
  - On a slow circle its power is −(1/3)g m²a²(1 − μ²/Ω²)^{3/2} above the gap and zero below
    (to 4·10⁻¹⁰; the exact n = 1 term at v = 10⁻³ agrees to 10⁻⁶).
  - The gap needs no frequency: the tail over the body's own past cancels the local term below
    μ and thins it above, whatever accelerates the body, gravity and the charges' fields
    included.
  - On a circle at v = 0.05 the own rate over the massless one is 0.87 at Ω = 0.5, 0.29 at 0.2,
    0.046 at 0.16, and 0.001 at 0.1, where only the second harmonic radiates.
- **Scale** (checked, for orientation). Take an equal pair of unit masses, circular under
  Yukawa's static force at g = 1.
  - At separation 2 (v = 0.49, Ω = 0.49) the massless rate that runs today, the gapped own rate
    and the coherent one radiate the pair's kinetic energy in 0.34, 0.37 and 0.47 orbits.
  - At separation 5 the fundamental, Ω = 0.115, is below the gap, and the three take 1.9, 25
    and 17 orbits.
  - At 10 (Ω = 0.033) only harmonics past the fifth propagate: 7 orbits today, nearly 10⁹ with
    the gap.

  So for Yukawa's own orbits the gap is the large correction, and coherence moves the rate by
  tens of percent. The 3% above belongs to tight, slow pairs held by something else.
- **On a finite history** (checked). The tail needs the past back a few periods of the gap,
  2π/μ ≈ 42. A sharp end rings, so the history is tapered over its older half and sampled every
  h, as a ring would hold it.
  - The trapezoid's leading error sits at the cone, and its endpoint correction is closed form:
    (h²/12)f′(0) with f′(0) = −2√(1 − v²)F′(0)v for the gradient's integrand (Gemini). ϕ's
    integrand has zero slope there.
  - With it, a body's own rate misses by at most 5·10⁻⁴ of the massless rate with 256 units at
    h = 1, at every Ω on circles and on the non-circular path. That figure is near the gap,
    where it is limited by the history's length; elsewhere it is 10⁻⁴.
  - With 512 units at h = 1 it misses by 3·10⁻⁴. With 128, the present ring's reach, the leak
    is 1.1% of the massless rate below the gap and 0.7% near it.
  - Fast orbits need nothing finer: at ω ≫ μ the tail is a correction of order μ²/ω², and at
    Ω = 2 the ring misses by 3·10⁻⁷.
- **The build** (the plan; As built, below, says what changed). Under Relativity only, like the
  charges' fields:
  - **A coarse history** beside the world-line ring: 256 samples at 1 per slot (256 units),
    each a position, √(1 − v²) and the body's driven acceleration, the acceleration less the
    Yukawa reaction's.
  - **Each body's own reaction**, F_own above, with its work into a signed pion accumulator:
    - **Reduced order.** The reaction's time is τ = g m/3, a third of a unit for a unit mass,
      as long as Larmor's, so the local term needs reduced order. Its jerk comes from the
      driven acceleration along the same history the tail reads. Below the gap the tail cancels
      the local term to 10⁻³ or better, and a jerk from another route breaks that. The pair
      forces' static jerk, which Larmor uses, misses the fields' gradients along the path
      (Gemini).
    - **The momentum terms** d[m(ϕ_R − ½g m μ)γv]/dt and, for the column, d(mΔϕγv)/dt come from
      differencing the stored offset across a substep, not from ∂tϕ. ∂tϕ_near needs the
      partner's jerk, and ∂t of the tail is the inaccurate form on a finite ring: Gemini finds
      +400% of the massless rate on the non-circular path below the gap.
    - **The accumulator** is booked in the ledger like the other per-body accumulators. It is
      signed because the own power swings as the near field trades energy, a pion leaves when
      it passes a pion's rest energy, and the pion takes its energy from the accumulator, not
      from the body again.
    - This replaces (1/3)g|F′|². The gap comes from the tail, and the acceleration is the
      body's whole, so a charge gyrating faster than μ radiates pions, and so does a binary
      bound by gravity, whose dipole its partners' fields cancel.
    - Its cost is N × 256 per substep.
  - **The partners' fields:** each pair within a coherence range takes Δϕ's force.
    - The partner's light cone comes from its delayed state, the crossing the charges' fields
      already find, now for neutral bodies too, and its tail from the partner's coarse history.
      The near field's force is subtracted, and δF fades inside contact.
    - The range is a few 2π/μ. Beyond it a pair's interference is at most its bodies' own rate
      over kR, and dropping it leaves each body's own emission right.
    - Its cost is pairs in range × 256.
  - **Choice** (a9's, who took (b) on 2026-12-31): where the partners' work goes.
    - (a) As §11 does for charges, a column of its own. The ledger closes, but the pool holds
      the bodies' own pions, 33 times the coherent rate for the slow tight binary, while the
      column runs at −97%. Those pions decay, lens and are absorbed elsewhere like real ones
      (Gemini).
    - (b) Into each body's accumulator beside its own reaction, with no column. At dipole order
      the own and partners' forces on body a sum to −2g m_a ΔC₂ ⊛ Σ_b m_b z_b (synthesis),
      where ΔC₂ is C₂ less its static and O(ω²) parts, the near zone's. So for an isolated
      system they cancel at every instant, and each body emits its share of the coherent rate.
      On the circular binaries every body's share has its own sign: 2.5% and 3.5% of its own
      rate at v = 0.05, 33% and 44% at v = 0.2, and 2.6 and 1.6 times below the gap. A body
      whose share runs negative carries a booked debt.
    - (b) is the better fit: the pool then holds what the field radiates. It departs from §11's
      shape, and the charges could follow it.
  - **Order:** the own reaction alone fixes the gap and the acceleration's source, and
    coherence needs the partners' fields.
  - **Pions through bodies:** under Relativity a charge lets Larmor light pass, since it has
    already felt the emitter's field (`quanta-absorb.wgsl`). A pion would pass through bodies in
    its emitter's range for the same reason.
  - Open:
    - The field is linear in g, so in a well deeper than Y = ½ it uses the bare charges, not
      the dressed ones.
    - The Higgs moves μ locally, while the flat G wants one μ.
    - A massive field isn't conformally invariant, so under expansion the flat G in conformal
      time, with μ·a(η), holds only while H ≪ μ.
- **As built** (`yukawa-react.wgsl`, under Relativity with Yukawa and Radiation; without
  Relativity each body still emits (1/3)g|F|² from its kinetic energy):
  - **The history** holds 256 samples a slot, one a unit of the world-line clock: the time, the
    displacement since the previous sample and s = m/γ. It stores displacements, not positions,
    because f32 positions carried the drift's rounding, a systematic δv of 3·10⁻⁵ that the tail read
    as motion. The stretch since the newest sample is v(t − t₀) − Q, where Q takes each change of
    velocity at the time it happened: a free body's at its kick, before the drift; a prescribed
    body's at the substep's midpoint, since its curve turns through the substep. Counted at the
    start, a curve's history ran half a substep out of phase with its velocity, and the cloud's
    inertial force, along the acceleration, did 3.7·10⁻³ of the massless rate's work below the gap
    at 1/32. The rebase shifts the samples' times and a seam's mirror turns their displacements.
  - **Each tail sum is taken less the same quadrature over uniform motion** at the present
    velocity, whose values are known exactly (ϕ_R = g m μ, ∇ϕ_R = 0, the partners' integral v/2).
    Uniform motion then feels nothing, whatever the ring holds, and the trapezoid's error at the
    cone, which depends on v alone, cancels with it, so no endpoint correction is needed. Before
    the ring fills, the past is uniform motion at its oldest interval's velocity.
  - **The driven acceleration is the kick's, read on the flat trajectory** (`drivenFlat`). The
    local term and the tail must read one trajectory, the flat one the drift moves the body along.
    Under Relativity the kick moves the canonical momentum, and the drift's velocity is a map of it
    that Yukawa's dressing and the metric move with the partners, so F/m isn't the flat dw/dt: it
    read a free pair's acceleration 15% short at m = 0.5, 3 apart (Y ≈ 0.1), the local term no
    longer cancelled the tail, and the free pair radiated 0.18 of the massless rate where the same
    pair on prescribed circles radiated 0.49. So the momentum after the last pass takes the kick,
    Boris's turns included, with the reaction's share taken out exactly as the kick put it in, and
    both map through the drift's velocity at this substep's potentials against the flat w the last
    pass stored. Uniform motion reads exactly zero, and a contact or an absorbed quantum stays out,
    as it did from the force. The jerk differences this across a substep, so its rounding is of an
    ulp/dt² again, but it telescopes in the local term's integral rather than walking w. A
    prescribed body's is its curve's dw/dt, which `prescribed.wgsl` writes into its force.
  - **The kick carries the reaction.** `boris-fused.wgsl` kicks a free body with m + X, X from the
    last pass, and adds the reaction's force from that pass beside the others. Taken after the
    drift, the cloud's inertia dissipated ½Xm/(m + X)|Δw|² a substep, and a bound pair's booking
    lost 8.8% of what it radiated. Applied after the drift, the reaction broke the leapfrog's
    cancellation of its energy error over an orbit and made 4.7% from nothing. The reaction pass
    books the kick's share at the kick's midpoint, the cloud's kinetic share of Δw and the
    reaction's work, and gives whatever else changed the momentum the cloud's inertia implicitly.
    A prescribed body's reaction goes to its agent's account, as its other forces do.
  - **The partners:** each body takes its nearest four within 2/μ (`YUKAWA_FULL_PARTNERS`) by
    their full delayed fields less the near zone, Δϕ = (LC − LC_U) + (ϕ_B − ϕ_near) + gμ(T − T_U),
    with the force −(m/γ)∇(WΔϕ) − d(m WΔϕ w)/dt (`partnerField`, `yukawaCross`):
    - The light cone comes from the partner's world line at its delayed point (`delayedState`,
      neutral bodies included), the tail from its ring over the same 256 samples its own pass reads,
      each less uniform motion's at the partner's present velocity. At 3 apart the two parts are
      each about 10⁻³ and cancel to about 1.5·10⁻⁴, so the partner's present has to be its drift's:
      its flat velocity and acceleration carried from the kick's reading to the pass's time, what H
      drove extrapolated from this substep and the last (`presentOf`).
    - The weight W is the window w(R), 1 to 1/μ and 0 at 2/μ, times a contact share: 1 from H's pair
      support r_a + r_b out, 0 from half of it in, a smoothstep between (`contactShare`). Inside the
      support ϕ_near is the point form, which H's softened pair no longer holds. With the kernel's
      enclosed fraction at half the support as the blend, a pair plunging through 0.8 to 1.6 apart
      read Δϕ of −0.8 to −2.9 and was thrown apart.
    - The momentum term differences each partner's W(Δϕ − ϕ_R) against the body's memory of the
      last pass's four (`YukState.pid`, `pphi`), so a partner entering or leaving gives no impulse.
      ϕ_R is ϕ_near's share from the reaction's part of the partner's acceleration: differenced
      through 1/dt it fed the reaction back on itself, and a free pair at m = 0.5, 3 apart, ran
      away within three units.
    - What the contact share leaves, and the partners past the nearest four, act at dipole order:
      each body leaves ρ = m[ȧ/(3γ) − μa/(2γ) − μ²∫J₂(μτ)/τ²(Δx − vτ)dτ], its dipole-order reaction
      without the static and O(ω²) parts that the near zone holds, and each body takes
      g m_a Σ w(R)(1 − c)ρ_b from the last pass. Dipole order cancels an isolated system's first
      harmonic and leaves out the quadrupole's coherence: an equal pair opposite each other at
      v = 0.2, Ω = 0.25 radiates 0.1436 of one body's massless rate at dipole order, against the
      exact coherent 0.3538 and its bodies' own 1.097.
  - **Booking:** the reaction's work goes into each body's pion accumulator, signed, and a debt
    settles to the nearest creditor as the charges' do (§11). A merged body's pending energy
    (light's, Hawking's and pions', debts included) goes to the body that took it in
    (`quanta-ledger.wgsl` `inheritPending`). Flushed as a photon, a debt was dropped, and a merge
    under Relativity without Radiation lost the charges' booked delayed work outright, 0.8% and
    2.1% of the pair's kinetic energy in the merge oracle.
  - **Cost:** on an M5 Max, in a field of random bodies at one per 4 units² (about 140 within 2/μ
    of each) under Relativity with gravity, the step goes from 0.65 ms to 1.78 at 1024 bodies and
    from 12.7 to 15.1 at 4096; at dipole order it went to 1.15 and 14.3. The nearest four's full
    fields are the difference, four light-cone searches and four 256-sample tails a body.
  - **Checked** (the oracle page at 8 substeps a unit; `yukawa_build.py` runs the scheme in f64
    for prescribed bodies):
    - Prescribed circles at v = 0.05 radiate 0.869, 0.293 and 0.0016 of the massless rate at
      Ω = 0.5, 0.2 and 0.1, against the exact 0.869, 0.293 and 0.001 and the f64 scheme's 0.8687,
      0.2926 and 0.0016.
    - The equal pair above, 1.6 apart, just outside contact, radiates 0.3540 of one body's massless
      rate, against the exact coherent 0.3538 and the f64 scheme's 0.3538; at dipole order it gave
      0.1436, as in f64. An unequal pair, 0.5 and 0.3 with the heavier at v = 0.06 on Ω = 0.1,
      radiates only through its second harmonic: 0.0102 of the heavier's massless rate, against
      the exact 0.01033 and f64's 0.01027, though the bodies' own rates are 0.56 of it, because the
      partners' tails cancel the own tails' truncation; dipole order gave 0.00425.
    - The free path against the prescribed one, with free bodies booking their reaction without
      applying it so the orbit stays circular: an equal pair at m = 0.5, 3 apart, radiates 0.508 of
      the massless rate against 0.500 on the same prescribed circle, and its bodies alone 0.626
      against 0.615. The 2% left isn't isolated; the free orbit's Ω is known only from its speed.
      Reading F/m, the free pair gave 0.187 and its bodies alone 0.308. Applied, the pair spirals
      from 3 to 2.1 apart over 64 units, its rate rising from 0.50 as it tightens.
    - A light body orbiting a heavier one (Y ≈ 0.2) stores the flat dw/dt its world line records,
      to 7·10⁻⁴; F/m read it 16% short.
    - A body in uniform motion keeps its velocity to 4·10⁻⁸ over 40 units.
    - A body of mass 4 pushed to w = 0.2 over 100 units (a sin² ramp) ends within 1.4·10⁻³ of the
      impulse, with −2% of ½g m²μ(γ − 1) in its accumulator. A wrong renormalization moves either
      by order one.
    - A bound pair's energy, its pions and their quanta close to 0.2% of what it radiates over 384
      units at 1/32, on an eccentric orbit from 3 to 6 apart.
  - Open, beyond the plan's:
    - The accumulator swings with the conservative trade: the cloud's kinetic share of a change
      is parked there until the tail returns it (±1.3·10⁻³ in a pair with only the inertia acting),
      so a body's pending energy reads as its radiation only over whole periods. The ledger's
      momentum leaves out the cloud's share X·Δw in the same way.
    - The cloud's inertia is ½g m²μ against m, comparable at ½gmμ ≈ 1 (m ≈ 13 at g = 1), where the
      expansion in the reaction's time g m/3 is poor too.
    - The local term reads the flat acceleration, off the metric's by O(Φ).
    - The momentum term leaves out the change of ϕ_R, second order in the reaction, and the partners
      past the nearest four lose the quadrupole's coherence. In a dense cluster the four are a
      body's nearest, not its strongest interferers.
    - A body that dies with no heir, leaving the domain or evaporating, drops its debt.
    - Pions don't yet pass through the bodies in their emitter's range.

## The checks

| Script | Establishes |
|---|---|
| `derivations/pn1n.py` | §1: the two-body cross remainder equals the shaders' mixed force; q = m leaves (3/2)m₁m₂\|v₁ − v₂\|²/r; the triple sums equal the Φ, Ψ form; MP vanishes; the static force is the pair sum; P and E are L's Noether quantities |
| `derivations/two_pass.py` | §1–2: the two-pass force against direct Euler–Lagrange (three charged bodies); K from the spline; the lab-frame W's tail (D = 3h²/80, ⟨s²⟩ = 9h²/40); a co-moving pair fixes W′ = rK for any K |
| `derivations/resummed.py` | §4: 1PN agreement by ε⁸ scaling (three charged bodies); MP to all orders; RN's ISCO; Schwarzschild's photon sphere and marginally bound orbit |
| `derivations/binding.py` | §4: the binary's circular-orbit c₂ for the resummed form and for EIH under exact kinetics against GR's 2PN, from ν = 10⁻⁴ to ¼ |
| `derivations/brill_lindquist.py` | §4: two holes at rest against Brill–Lindquist's energy, in series and at contact; the test limit; c₂'s shift from taking its static sector |
| `derivations/yukawa_breit.py` | §9: H − CTW (65) for three bodies at g = 14, μ = 0.3 shrinks as ε⁸; with gravity, the Lagrangian against EIH + scalar Breit + seagull as ε⁸ at μ = 0 and 0.4, and the bare-source variant as ε⁶; the single-body h is CTW's exact test body |
| `derivations/yh.py` | §9: the reference implementation the others import: H, velocity, force and ∂H/∂m in closed form, with and without gravity and the Higgs's μ |
| `derivations/check_yh.py` | §9: velocity, force and ∂H/∂m against finite differences of H (Higgs μ, kernel support, overlaps, gravity) |
| `derivations/testbody.py` | §9: the test body's periapsis advance under each dressing against the exact −m(1 − Y)√(1 − v²) |
| `derivations/binary.py` | §9: the eccentric binary: today's swing, this H's second-order closure in both integrators, the orbits |
| `derivations/strong.py` | §9: closure, subluminal drift and convexity through contact at g = 14, heavy–light and with gravity |
| `derivations/convexity.py` | §9: the least eigenvalue of ∂ẋ/∂P for equal pairs to mass 5 (with and without gravity) and the fastest drift beside a moving heavy body, gated on Y and on Yv |
| `derivations/static_sector.py` | §9: the self-consistent exponential theory against the linear, bare and W trials: exact cases, the error's order in g, pairs' monotonicity and ∂E/∂m at g = 14, random clusters (8 of 240 have no state damped Newton finds) |
| `derivations/closed_forms.py` | §9: T(σ, R) against 3D Monte Carlo at five placements (within 1.3σ at 2×10⁻⁴), on the segment, the shell and its tail, B assembled from T |
| `derivations/field_solve.py` | §9: the independent route: the field solved spectrally in a weak static U with Gaussian sources, dE/dλ of the √−g μ² vertex against the closed forms, extrapolated in width: three-body 0.9993–1.0011, c = b 0.996, the shell 0.99 |
| `derivations/print_compare.py` | §9: Hohmann et al. (36) mapped through the frame change, the difference (γ + ln 2)g x e^{−x} to 10⁻¹⁰; DSS (64)'s A and C terms to 12 digits |
| `derivations/yh_grav.py` | §9: the reference implementation of the term, a subclass of `yh.py` |
| `derivations/check_grav.py` | §9: its velocity, force and ∂H/∂m against finite differences of H (g = 14 and 1, overlaps, the Higgs's μ, κ = 3 and ∞, with and without the split); its O(Gg) content → 1 as ε² |
| `derivations/tolman.py` | §9: a bound pair's pull on a distant body against its energy, without and with the term; gravity's charge in contact clusters, linear and resummed |
| `derivations/whittaker.py` | §9: a heavy body's exact field in its own 1PN metric: its first order against C (seven digits), and the linear, C̃-only and exponentiated bonds against it at k = 0.15–0.75 |
| `derivations/pair_force.py` | §9: the static pair force along r for equal and heavy–light pairs at g = 14 and 1, linear against exponentiated, its least ratio to the adopted H's |
| `derivations/dipole_column.py` | §11: Darwin's power on the observer, Euler–Lagrange against the closed form, on two kernels; the pair's powers sum to −dU/dt along arbitrary paths; the exact rotating dipole's column over its photons from v = 0.005 to 0.2 |
| `derivations/yukawa_delayed.py` | §12: the massive field's tail sums to Yukawa, static and boosted; G's transform and its gap; the light cone's and tail's derivatives against finite differences; the column force's power identity and Δϕ's v⁴ terms in uniform motion; a body's own field (g m μ in uniform motion, no force), its inertia ½g m²μ and the adiabatic boost that fixes the renormalization; each body's own reaction and its partners' fields against the exact frequency-domain balance, on circular and non-circular binaries above and below the gap, with the coherent total by harmonic and each body's share; the dipole-order own force's gapped power and C₂'s transform; the tail on a finite tapered ring with its endpoint correction; Yukawa-bound circles' radiation times at g = 1 |
| `derivations/yukawa_build.py` | §12, As built: the reaction as `yukawa-react.wgsl` runs it, in f64, on prescribed bodies: one body's pions on circles above, near and below the gap against the exact own balance; an equal opposite pair's total with its partners' full fields against the exact coherent rate, beside its bodies' own and the dipole-order total; an unequal pair below the gap, where the partners' tails cancel the own tails' truncation |
| `derivations/strong_grav.py` | §9: closure (second order in the step), drift below c and gravity's least charge through contact at g = 14 with the term, beside the adopted H |
| `derivations/sizes.py`, `s2_probe.py`, `force_probe.py` | §9: the sizes at μ₀ = 0.15; the per-body forms' energy and force errors against the exact N-body term |
| `derivations/triangle.py` | §10: the triangle's ω at 1PN, with exact kinetics and resummed; the binary as the method's check |

Run each with `python3 derivations/<script>` from `docs/`, against the shared venv.
