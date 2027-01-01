# Worldline's physics model

Each law as it runs, the approximation it makes and why, and where the model is known to be wrong.
`about.md` is the visitor's account of the same laws; the code carries the implementation.

## Scope

- Units c = G = ħ = 1. State is proper velocity w (linear) and angW (rotational), so nothing
  outruns light; v = w/γ. A body's radius is ∛m (a hole's, its photon sphere), the source of its
  moment of inertia I = `INERTIA_K`·m·R², its magnetic moment, its one canonical spin J = I·angW,
  and the half-width of the kernel its pair laws are softened by.
- **The planar convention.** The scene is a slice of a 3+1 world, and each model names its
  reduction:

| Reduction | Applies to | Exact | Approximate |
|---|---|---|---|
| Symmetry plane | point bodies with z-spins and their 3D forces; Kerr–Newman equatorial motion | planar orbits are an invariant sector of 3D dynamics under z → −z | softening; anything breaking the reflection |
| Confined slab | the Higgs and dilaton fields, grid gravity | the 3D action on a transverse profile φ = ψ(x, y, t)·Z(z) | one transverse mode; couplings rescaled; gravity's finite-thickness factor |
| FRW background | cosmology | the slab is a slice of homogeneous flat 3D FRW | perturbations live only in the slab |

- **Three lengths are kept apart:** the slab thickness ℓ (`SHEET_THICKNESS`, 8; comoving
  under expansion) for the fields and grid gravity; the comoving thickness of the cosmological
  slice; and a pair's contact distance h = R_a + R_b, the support of the compact kernel the
  particle forces are softened by.
  A dimensional label doesn't repair an equation: each reduction needs its own derivation.

## Forces

- **The compact kernel** (`shared-kernel.wgsl`, `src/kernel.js`, DERIVATIONS §2): every pair law
  replaces 1/r by K(r; h), the potential of the GADGET cubic spline (LITERATURE §4) with support
  h = R_a + R_b, so each is exactly its unsoftened law from contact outward and finite inside,
  where K(0) = 2.8/h.
  K is C³ at both joints; a force reads g3 = −K′/r (1/r³ outside), a dipole or a jerk g5 = −g3′/r
  and g7, and a Liénard–Wiechert field the enclosed fraction u³G3. It replaced Plummer's
  ε = 8 (2026-12-30), which left gravity 20% short of Newton's at r = 20.
- **Gravity** without Relativity is Newtonian on the kernel, F = m₁m₂ g3 r, and the same K in the
  potential. Under Relativity it is near-zone gravity (below).
- **Near-zone gravity** (Relativity with Gravity; DERIVATIONS §4, `shared-metric.wgsl`,
  `src/metric.js`) is the resummed Lagrangian: each body moves as a test body in isotropic
  Reissner–Nordström set by the others' potentials Φ = Σ mK and Ψ = Σ qK,
  ds² = −(N/S)²dt² + S²dx² with S = (1 + Φ/2)² − Ψ²/4 and N = 1 − (Φ² − Ψ²)/4, and each pair adds
  EIH's velocity terms on the kernel, m_a m_b v_aᵀM v_b with M = −(7/2)K·1 + ½(K′/r)·r⊗r. Its 1PN
  truncation is N-body EIH with Bažański's mixed terms; it is exact for a test body about one
  hole and for extremal bodies (q = m) at rest, and for comparable masses wrong at 2PN by roughly
  16ν in the circular-orbit energy's c₂. A charge's Coulomb part is Liénard–Wiechert's, and the
  metric carries only its gravitational dressing qΨ(1/S − 1).
- **It runs as a Hamiltonian,** the Lagrangian's Legendre transform to first order in the pairs'
  terms (they differ at 2PN): H = Σ h_a(P_a; Φ_a, Ψ_a) − Σ_pairs m_a m_c v_aᵀM v_c, with
  h = m(N/S)G + qΨ(1/S − 1) + ½mΦ and G = √(1 + w²/S²). The stored w is P/m, the canonical
  momentum per mass, so the bodies' velocities are v = ∂h/∂P = (N/S³)w/G, and the pairs read them.
  Hamilton's equations need no accelerations, so the energy and Σ m w hold as the forces act, for
  any number of bodies, and gravity has no field momentum. The force at fixed P is the two-pass
  static sum Σ_c ∇K·[λ_a m_c + κ_a q_c + λ_c m_a + κ_c q_a], its weights λ = −∂H/∂Φ and κ = −∂H/∂Ψ
  including the pairs' share (v depends on Φ and Ψ), plus the pairs' position force at fixed v; the
  drift is dx/dt = v − (∂v/∂w)·D with D = Σ_c m_c(αK v_c + β(K′/r)(r·v_c)r). The passes
  (`potentials.wgsl`): Φ and Ψ, then D and the pairs' weights, before the force; after the kick,
  Φ, Ψ and D again at the drift's midpoint, the sources' velocities read in their force-time Φ
  and Ψ, which is second order (D from momenta predicted before the kick was first order, an
  eccentric binary at M/r = 0.1 swinging 1.2% on steps of 1/16). The force reads w at its own
  time, predicted half a kick ahead by the last kick's dw/dt (`boris-fused.wgsl`); Newton's
  prediction made the step first order deep in a well, where the two differ at O(1) and so does
  the force's dependence on w (equal masses of 5 reaching Φ ≈ 1.4 gained 1.2% of their binding a
  pass on steps of 1/16, and now 0.13%).
- **Two readings it replaced.** The Lagrangian with its source accelerations order-reduced by
  Newton's left the ledger 14% off at a periapsis with M/r = 0.1. With the pairs reading each
  body's flat w/√(1 + w²), a body frozen near a horizon (v → 0 as w grows) read as moving at nearly
  c, and through the pairs' terms it flung its partner to 0.45c, the ledger 15% off through a
  plunge; read in the metric, the plunge oracle holds 3.7% through Φ ≈ 6.
- **The floor.** N reaches 0 at Φ = 2 (Ψ = 0), the horizon of isotropic coordinates, where v
  freezes as w diverges. With R = ∛m every body heavier than about 2.8 has that horizon outside its
  radius, and K(0) = 2.8/h puts Φ past 2 at the core of anything of mass 2 or more. Below 0.1, S and
  N continue as 0.1·exp(x/0.1 − 1), C¹ and positive, and the weights take the chain rule, so H stays
  exact and conserved: a body that falls that deep slows nearly to rest instead of passing a
  singularity. Above it, past Φ ≈ 1.9 and so well inside the photon sphere (Φ ≈ 0.54), the metric
  is exact. A body past it is captured (below).
- **The shared well.** h's expansion gives two bodies in a common background Φ̄ the pair
  coefficient 1 − 2/(1 + Φ̄/2)², which agrees with GR through 1PN but turns repulsive past
  Φ̄ ≈ 0.83: bodies deep in one well pushed apart, and dense crowds expanded from rest. Inside a
  static shell GR's pair is the flat one seen through the interior's lapse and scale,
  (N/S²)(q_a q_b − m_a m_b), attractive to the horizon, so each pair adds χ_ab K_ab to H, the
  difference at the pair's background Φ̄ = ½[(Φ_a − m_b K) + (Φ_b − m_a K)] and Ψ̄ alike
  (DERIVATIONS §4). χ and its slope vanish in empty space (χ ≈ −¾ m_a m_b Φ̄² for neutral bodies),
  so 1PN and every two-body case are unchanged, and χ vanishes for extremal bodies, so
  Majumdar–Papapetrou still holds. Every pair's background moves with each body's Φ, which the
  weights carry as ξ, η beside λ, κ (`shared-metric.wgsl`, `src/metric.js`). It costs 13% of a
  substep at 1000–1500 bodies.
- **Capture.** Under Relativity with Gravity a body past the floor is captured by the source that
  gives most of its Φ (`capture.wgsl`): the pair merges, the heavier keeping its slot, with the
  whole canonical momentum and the mass, at most the pair's rest masses, at which H is unchanged;
  every merge under Relativity but annihilation takes the same closure, with Gravity or without
  (gravity's terms then gated on it), holes in contact (Black holes) and bodies in contact
  (Radiation and quanta, Merges) alike.
  A new mass changes everyone's Φ, so the closure prices it over every body, each one's own h
  exactly and its other pairs to first order through its weights; deep in a shared well mass
  costs Φ(1/S − N/S²) more than its redshifted energy, about twenty times more at Φ ≈ 1.9, and a
  closure that priced it locally made energy at every merge. Where no mass closes H the merge
  waits, and the body stays frozen, which H conserves; what the merged body can't keep at its
  parents' rest masses leaves it as a flash (Merges). The merged spin takes the angular momentum as far as the energy
  allows, and a merged hole, whose mass holds its rotation, takes it free up to a = 0.69M (an
  equal-mass merger's remnant), short of extremality with its charge. A light body falling
  through one of mass 5 is captured with the energy within 1% of the binding throughout and
  Σ m w to 4·10⁻⁴.
- **Velocity- and spin-dependent forces come with Relativity:** magnetism, gravitomagnetism and
  spin–orbit have no switches of their own (2026-12-30), since they are what Coulomb and Newton
  become in motion. Without Relativity the laws are at rest-frame order, and only the external B_z
  acts magnetically.
- **Gravitomagnetism** (signs in the convention r = source − observer, F = q v × B + 4m v × Bg):
  a moving mass's pull on orbits is EIH's v₁·v₂ sector, which the pairs' terms carry, so its field
  `Bgz = +m (v × r)_z/r³` (parallel mass currents repel) acts only through its gradient, on spins.
  A spinning mass gives `Bgz = +J/(2r³)`, turned by Boris as 4m v × Bg (prograde orbits slow,
  Ω = Ω_K − J/r³), and the gravitomagnetic dipole force +3L₁L₂/r⁴ attracts. With every spin
  along z, frame dragging precesses spokes (Lense–Thirring, Clocks and spin) and changes no spin:
  the spin–spin energy −L₁L₂g3 doesn't depend on the spins' angle. The co-rotation torque that
  stood here, 2J_s(ω_s − ω_o)g3, had no action and conserved no angular momentum; it pushed a
  body's spin away from a counter-rotating neighbour's ever faster, which the compact kernel's g3
  inside contact turned into a runaway (2000 bodies in a sparse disk reached infinities by t = 8),
  and it went on 2026-12-31.
- **Electromagnetism:** a moving charge gives `Bz = −q (v × r)_z/r³` (parallel currents attract), a
  spin dipole `Bz = −μ/r³` (aligned dipoles side by side repel, −3μ₁μ₂/r⁴). Spin–orbit applies
  F = μ∇Bz and F = +2L∇Bgz from the moving sources' gradients only, since the dipole–dipole terms
  already carry spin–spin.
- **Yukawa:** V = −g·m₁m₂ K e^{−μρ} with ρ = 1/K (r outside contact), the pion mass μ its range.
  With the Higgs on, a body's μ follows its mass, μ_a = μ₀√(m_a/baseMass_a) (Gell-Mann–Oakes–Renner),
  a pair takes the mean (μ_a + μ_b)/2, symmetric and exact on a linear profile (DERIVATIONS §6),
  and the cutoff μ̄r < 6 is the pair's; a tree node carries Σmμ (near-zone) or takes the
  observer's μ (Newtonian), and the heatmap's nodes μ₀. The pion's own mass stays μ₀.
  Under Relativity it is a Hamiltonian (DERIVATIONS §9; `src/yukawa.js` the CPU copy, and
  `src/near.js` with gravity): the static energy stays the pairwise −g m m K_Y; each body's inertia is dressed by the
  potential it sits in, Y = gΣm_b K_Y, as M = m F(Y), F = 1 − Y (Chen, Tu and Wang's test body,
  exact for one) up to Y = ½ and ¼/Y past it (C¹, so M never reaches zero), h = √(M² + P²) − M + m;
  and the pairs' velocity terms −½gν_aν_b[K_Y v_a·v_b − g3_Y (r·v_a)(r·v_b)] ride on charges
  ν = m G(Yv), gated on Yv = gΣm_b(1 + μ̄ρ)K_Y, which bounds both directions of the coupling, so
  the drift stays under c and H convex in P however strong Yukawa gets (at g = 1, the sim's, a unit
  pair reaches Y ≈ 0.37 at contact and 1.3 overlapping; the oracles run at g = 14, where it passes 17). The force is −∂H/∂x: the static term weighted by the bodies' Λ = ∂H/∂Y and
  Λv = ∂H/∂Yv, which the potentials' weights pass computes, the gate's term and the velocity
  terms' gradient.
  With gravity on as well, gravity reads the dressed masses, and the massive field's own energy
  gravitates (§9, With gravity and The scalar's mass term). Each body sits in its pairs' clouds,
  Z = gΣm_b μ̄e^{−μ̄ρ}, and gravitates as M^g = m F(Y + ½Z): Φ's source, the static terms' and
  the shared well's test mass. The inertia M = m F(Y) carries the kinetics and the pairs'
  velocity terms, so a body's gravitating and inertial masses differ by the cloud it sits in. Each
  pair within μ̄r < 6 adds the clouds' remainder and their spread (`cloudPair` in
  `shared-kernel.wgsl`). So a bound pair gravitates as its energy: a far body feels
  M_grav − E = −0.003 μr|V_Y|, where the dressed masses alone give +μr|V_Y|. At 1800 neutral
  bodies on the near tree the clouds cost 8–20% of a substep, most of it in the pair pass.
- **External fields:** uniform g, E and B_z, independent of the force toggles, doing work the ledger
  doesn't book.
- **Tidal locking** is a phenomenological torque toward synchronous rotation; no conservative
  Hamiltonian gives it, and it has no orbital reaction. Its stiffness goes as R⁵g3², which inside
  a kernel's core is thousands of times what Plummer allowed, so it is applied linearly implicit,
  dω = τ·dt/(I + K·dt), which relaxes at any step; in a crowd of overlapping bodies its spin-up
  is a visible share of the ledger's drift. An equal and opposite torque on the orbit would make
  it tidal friction proper, conserving L and losing energy at K(ω − Ω)².
- **Summation** (`config.js`, `GPUPhysics._chooseForceSum`): pairwise below 1536 bodies, a tree
  above, with θ from 0.1 to 0.5 at the 4096 cap. Without Relativity one walk sums every law
  (`forces-tree.wgsl`). Under it, on open domains, the near zone's tree (`near-tree.wgsl`) sums the
  near-zone laws of the tree sources, bodies alive, neutral where Coulomb acts, and established,
  their creation's light past every point of the domain so no gate applies; each group of 32
  sorted bodies gets one list of leaves and nodes, judged once a substep, and every charge, new
  body and removed one is summed pairwise beside it from its own state. A node is one source: its
  mass, charge, Σm u, spin, μ and the static weights λ and κ summed, and for Yukawa's Hamiltonian
  ΣΛ, ΣΛv and Σν v, and with gravity ΣM, ΣM^g, Σm² and ΣΛ_Z, so every term linear in a source is
  exact up to the node's position; the dipole of what isn't mass-weighted (λ, κ, the
  spins) is dropped, O(θ) of terms already of 1PN size; the shared well's coefficients read the
  node's mean Φ and Ψ, and what depends on one source's mass otherwise (the well's share of its own
  background, the clouds' bond, the tidal torque) its mean body, exact when the
  bodies are alike. At θ = 0.5 among 2000 bodies the force is 0.1% from the pairwise sum and Φ
  0.15%, going as θ² and θ; D, the drift's correction, is 3% off, its dipole, at θ = 0.5. The
  ledger's energy stays a pairwise sum. The near tree runs 2.7× the pairwise speed at 4000 neutral
  bodies, breaks even near 1650 (12% slower at 1536), and with every body charged costs 6% for
  nothing. Periodic domains stay pairwise, as do their Newtonian walks (the threshold's comment).

## Signal delay

- With Relativity on, charges act from their delayed states, the point where a source's recorded
  world line crosses the observer's past light cone; the other laws are near-zone (below).
- **The record** is a ring of samples, one every 1/8 of the world-line clock. A free body's sample
  is centred on the substep that crosses its mark: where it was at the substep's start, the mean
  of the proper velocities it began and ended with, and their difference over the substep as
  dw/dt. So a sample's acceleration is everything the integrator did (the kick, the magnetic and
  gravitomagnetic turn, spin–orbit, radiation reaction, contact), and an impulse
  inside a substep is spread over it. A prescribed body's sample is its curve's exact state, and a
  merge is a break: two samples at one time, which no segment spans.
- **Between samples every reader takes one curve** (signal delay, the frames' slices, Seen, the
  plate's crossings, radar): its velocity the cubic through both ends' velocities and
  accelerations, its position that velocity's integral plus the constant drift that lands it on the
  far sample. Where the cubic could reach c it falls back to a linear velocity, then the chord, so a
  light cone crosses the curve once. It is built on velocities because f32 positions near 256
  round at 3·10⁻⁵, more than a slow body's Δ²a across a segment; a quintic through the positions
  put the acceleration 12% off on the radiation oracle.
- **Charges act through their Liénard–Wiechert fields**, to all orders in v:
  E = q[(n̂ − β)(1 − β²)/(κ³R²) + n̂ × ((n̂ − β) × β̇)/(κ³R)], B = n̂ × E, both scaled by the
  kernel's enclosed fraction at the rest-frame distance γκR, a Lorentz scalar, so a uniformly
  moving charge's field is its rest-frame kernel field boosted, and κ = 1 − n̂·β floored at
  `LW_KAPPA_MIN` (1/κ³ ≤ 100), which suppresses the forward field of sources above about 0.78c. At
  O(v²) the field about the present position is Darwin's, which is the energy the stats book.
- **Everything else is near-zone, at equal times** (DERIVATIONS §3): gravity, Yukawa, the dipoles,
  the Bg fields, the tidal torque and spin–orbit act from present positions, which is
  signal delay expanded rather than dropped, since in the near zone the delayed field's
  time-symmetric part is EIH and its time-odd part the 2.5PN reaction (roadmap step 5). The toy
  they replaced, the static law at the delayed position times (1 − n̂·v)⁻³, pumped energy into
  orbits at O(v): an equal-mass binary at v = 0.16 lost 80% of its binding in one orbit.
- **The gate:** a source acts on a body once light from its creation has reached it, and a
  removed source acts from its death state continued in uniform motion until light from its
  removal has passed (`nearSource`, minimum images on a torus). Gates open at different times in
  the two directions, so a new body feels the old ones at once and pulls on each only as its
  light arrives, and Newton's third law fails for that light-crossing, as it physically does.

## Clocks and spin

- With Relativity, dτ/dt = √(A − Bv²) = N/(S·G) in the others' metric, at the drift's midpoint:
  exact for a free clock, a static clock near one Reissner–Nordström mass and its circular orbits
  (√(1 − 3M/R) for Schwarzschild, R areal), and the 1PN lapse of many bodies. Field gravity is not
  in it. Without Relativity clocks run at 1.
- The spoke angle is a transported axis: θ advances at the rest-frame rate ω (Ω_H for a hole) plus
  Thomas precession (γ²/(γ + 1))(a × v) from the **non-gravitational** acceleration only (gravity's
  share is the geodetic term), geodetic −(3/2)(g × v), and Lense–Thirring Σ −J/r³.
- A body is drawn as its rest-frame disk through the Lorentz map of its centre's velocity, each point
  at its own rest-frame time, so a spinning, moving spoke bends by 2·v·v_rim across the diameter.

## Radiation and quanta

- **Larmor radiation** with Landau–Lifshitz's reduced reaction on the whole Lorentz force F, the
  Boris rotation's q v × B included: τ·jerk (static-form jerks), τ(q/m)F × B and
  −τγ²[F² − (F·v)²]v/m, so in uniform fields a charge radiates Liénard's power exactly (a gyrating
  charge to 2·10⁻⁶, with and without Relativity). Field gradients along the
  path enter only through the static-form jerk. It leaves as photons of `PHOTON_QUANTUM` (0.02) emitted in the rest frame and
  boosted with recoil. Photons stay in the plane as a labelled surrogate for 3D emission.
- **Pions** carry Yukawa radiation away. Under Relativity each body's reaction to its own delayed
  field is what they carry (DERIVATIONS §12, As built; `yukawa-react.wgsl`): the massless local
  term plus the tail over a coarse history of its own path, 256 units deep, renormalized so the
  body's mass is the physical one. So the gap needs no frequency read: below μ the tail cancels
  the local term, above it thins it, whatever accelerates the body (a body on a circle at v = 0.05
  radiates 0.87, 0.29 and 0.001 of the massless rate at Ω = 0.5, 0.2 and 0.1). Each body's nearest
  four partners within 2/μ act by their full delayed fields less the near zone H holds, the light
  cone from each one's world line and the tail from its history, and the rest at dipole order;
  their work goes into the same accumulator, so the pool holds the system's coherent emission,
  quadrupole included, a debt settling as the charges' do. The cloud's inertia rides in the kick, and the reaction's force with it.
  Without Relativity each body emits scalar Larmor's (1/3)g|F′|², F′ the Yukawa force in its rest
  frame (Yukawa's scalar charge is √g·m; the oracle page checks it to 10⁻⁷), taken from its kinetic
  energy. Pions decay on their own clocks (half-lives 32 neutral, 64 charged); **leptons** come from Schwinger discharge,
  extremal shedding, evaporation remnants and charged-pion decay. Photon → pair conversion is
  deliberately absent.
- **Merges** close the ledger (a9, 2026-12-31). Under Relativity every merge but annihilation
  takes capture's closure (Forces, Capture), and Darwin's field momentum between the pair and the
  other charges moves into the merged body; without it `collision.wgsl` closes the pair's kinetic,
  spin and bond energies, their dipoles' included, and their bonds with every other body. Either
  way an ordinary body keeps at most its parents' rest masses, its spin takes what the angular
  momentum and the energy allow, and the rest leaves as a flash: eight photons (two below eight
  quanta) on a ring isotropic in the merged body's frame, carrying the momentum the closure leaves
  (`merge-photons.wgsl`). A pair bound deeper than it moves merges lighter, with no flash. A body
  doesn't feel the delayed field of a charge it absorbed (`ParticleAux.absorber`, four merges
  deep), which the others feel until its light has passed. Across a merge the ledger holds to
  0.001–0.07% of the pair's kinetic energy in each regime. The merges' wave packets into the
  fields, which stood in for the lost energy, are gone.
- **The pools' reserves:** a product that finds its pool full waits in a reserve past the cap,
  drifting straight and ageing, until the pack admits it where the cull freed room; past the
  reserve it escapes, its energy, momentum, charge and rest mass booked, so an event always
  consumes its parents and loses nothing it makes. The per-body accumulators (Larmor, Yukawa's
  pions, Hawking) quantize emission and don't wait.
- **Absorption** adds the quantum's whole four-momentum, so the target's invariant mass changes with
  its proper velocity. Opposite pions within 2 annihilate into two photons; a cluster of quanta whose
  energy exceeds half its extent (the hoop conjecture) collapses into a body, a kugelblitz.
- Quanta lens (photons 2× Newtonian, pions 1 + v²) but don't pull the bodies: a reciprocal pull
  needs each quantum's projected impulse.
- The quadrupole sink is off until a radiation reaction replaces it. What it got wrong is what a
  replacement needs: the whole trace-free tensor, centre-of-mass-relative motion, recoil from its
  quanta, and every step, not once a frame.

## Black holes

- Gravity about a hole is near-zone gravity like any body's (Paczyński–Wiita went with part 4,
  2026-12-30), so a test body moves on its geodesic in isotropic coordinates: horizon at r = M/2,
  photon sphere (2 + √3)M/2 ≈ 1.866M, marginally bound 2.914M, ISCO 4.949M (areal 2M, 3M, 4M, 6M).
- A hole's radius is its photon sphere in these coordinates, r = [(R − M) + √((R − M)² − M² + Q²)]/2
  at areal R = [3M + √(9M² − 8Q²)]/2 (`holeRadius`), from 1.866M uncharged to M at |Q| = M, and M
  past extremality, which holes shed. A neutral body falling inward past it never turns back, so
  contact is capture. Spin is left out: Kerr isn't conformally flat and its photon orbits depend
  on their direction, so spin stays in gravitomagnetism, superradiance and Hawking (DERIVATIONS §4).
  For like charges, which repulsion can turn back closer in, capture at contact is a choice.
- **Capture at contact.** Two holes in contact merge through the floor's closure (Forces, Capture;
  `capture.wgsl captureContact`), as every merge under Relativity does: the merged hole takes the pair's canonical momentum and the mass, up to the pair's flat
  energy, at which the ledger's H is unchanged, at the pair's centre of rest mass. The closure
  prices every body as the ledger reads it: each w synced by half its last kick, the pair's
  potentials summed where the drift left them, Coulomb's and Darwin's pair terms and the pair's
  dipoles, and under Yukawa every body's dressing, the others' to first order through their
  weights. Across a capture the ledger holds to 0.009% of the binding and Σ m w to 5·10⁻⁷; under
  Yukawa at the sim's g = 1, 0.04%. Holes need Relativity and Gravity (`LAWS`), so no other
  merge reaches them.
- **Hawking:** Kerr–Newman temperature and Stefan–Boltzmann power (Schwarzschild P = 1/(15360πM²)),
  none at extremality, on the hole's clock; below `MIN_MASS` the hole ends in its rest frame, its
  charge as leptons at rest and the rest as two back-to-back photons, its four-momentum exactly.
- **Schwinger** discharge emits a same-sign lepton at a time in the hole's rest frame, and the hole
  pays its whole energy, as far as the area theorem allows: dM ≥ Φ_H dQ, Φ_H = |Q|r₊/(r₊² + a²),
  and the emission sits at the bound, which keeps the horizon's area. So the rest mass drops by
  exactly eΦ_H, the lepton takes the two-body share and the remnant recoils. (Paying the lepton's
  kinetic energy unbounded once made the discharge run away.) **Extremal censorship** sheds whole
  quanta, each lepton leaving at 1/√3 in the hole's frame and paid from its four-momentum, until
  the lightened hole holds its charge. On the oracle page both close energy, momentum and charge to
  4·10⁻⁴ of what they shed, and the discharge's mass drop is eΦ_H to 3·10⁻⁶.
- **Superradiance** runs at α² instead of the real α⁸, which is too steep to see; the hole loses
  dM = dE and dJ = dE/m_χ, so it saturates at Ω_H ≤ m_χ. A hole's mass is its whole energy, so no
  separate spin energy is booked.
- The weak thin lens has no shadow, so lensing imposes a 3√3·M capture disk.

## Scalar fields

- Two fields on 128² slab grids, stepped by one joint Störmer–Verlet step. The grid holds the
  dimensionally reduced ψ = √ℓ·φ_3D, so the slab's energy is ℓ·Σ(…)dA and ℓ is absorbed into ψ and
  the couplings.
- **The Higgs** acts through each body's mass alone (DERIVATIONS §5): m(φ) = baseMass·[1 + g(s − 1)],
  s = √(φ² + f²)/√(1 + f²), |φ| with its tip rounded at f = `HIGGS_MASS_FLOOR` = 0.05 and
  g = `HIGGS_COUPLING` = 1, so baseMass in either vacuum and 0.05·baseMass at φ = 0. Force, source
  and mass are that function's derivatives:
  - the charge c = m′(φ)·∂E/∂m, ∂E/∂m the energy's change with the mass at fixed momentum and
    spin: 1 − ½w² − (5/6)k s² Newtonian, the metric's lapse + ½Φ plus the spin's term under
    Relativity, and the pairs' Σ∂V/∂m, which the pair pass leaves in `torques.y` (gravity's
    −m_b K, under Relativity every term of the booked energy that moves with the mass, the shared
    well's included, Yukawa's strength and range, and the kernel's h moving with the radius in
    contact), and field gravity's Φ_F at the body, which `field-particle-grav.wgsl` adds there
    before the Higgs's pass;
  - the force −c∇φ, ∇φ the derivative of the deposit's own stencil, so it is the discrete
    energy's gradient: bodies are drawn toward lower |φ|, into domain walls, where they are
    lightest;
  - the source −c at the drift's midpoint, deposited twice a field step, before the first
    half-kick and after the drift, each with m′ at the field as it stands. At the drift's end
    the dip led a moving body by ½v·dt and pulled it on (an O(dt) gain); m′ frozen at the step's
    start made a heavy body's dip ring up without limit near φ = 0;
  - the mass m(φ) after the field step, at fixed p and J, with no other floor or rate limit; a
    merge's body lands at its parents' centre of mass with the merge's mass, and the next mass
    pass sets its baseMass from φ there (a hole keeps its capturer's ratio, having stayed put);
  - the ledger's share, m − baseMass, beside the field's energy.

  Where ∂E/∂m < 0 the charge would reverse. A binding past the rest energy (Newtonian gravity at
  Φ > 1, a Yukawa pair in contact) then deepens itself without limit, and a Newtonian body past
  w = √2 or a spin past s ≈ 1.7 (tidal locking spins crowds to hundreds) draws a coupling of order
  w² or s², which a cosmos crowd didn't survive; so ∂E/∂m is held at 0 and the field lets go of
  the body, while its mass still follows φ (Known faults). The Higgs field has no clamp; its
  quartic holds it. The thermal deposit (bodies heating the field toward its symmetric phase)
  went, having no action.
- **The dilaton** couples as −¼e^{gχ}F², so a charge's field energy, part of its rest mass, is
  q²e^{−gχ}, and the mass becomes one function of both fields, m(φ, χ) = m_H(φ) + q²(e^{−gχ} − 1),
  floored smoothly at 0.01·baseMass for a body whose q² rivals its mass (DERIVATIONS §8). As the
  Higgs's, the force −∂m/∂χ·∂E/∂m ∇χ, the source and the mass at fixed p and J are its
  derivatives: a charge raises χ about itself and is drawn toward larger χ, matter and
  antimatter alike, and the ledger books m − baseMass for both fields. An event that changes a
  charge keeps its mass and rebases baseMass on the fields. Its Peccei–Quinn channel (±g·m, through
  Yukawa) went with the axion's name (2026-12-30), and it doesn't scale the forces between charges
  (a9's decision; the tip names it). Yukawa's μ under the Higgs follows m/baseMass, which with the
  dilaton includes the charge's field energy, an underived combination.
- **In gravity** (DERIVATIONS §7) a cell's energy is h = ½e^{4Φ}π² + ½|∇φ|² + e^{−2Φ}V,
  π = e^{−4Φ}φ̇, in ds² = −e^{2Φ}dt² + e^{−2Φ}d𝐱², Φ the bodies' rest mass convolved with the sheet
  kernel −1/√(r² + ℓ²), less its mean (the torus has no potential for a mean density). Both
  directions are its derivatives:
  - the field moves as φ̈ = e^{4Φ}(∇²φ + source) − e^{2Φ}V′, and as the bodies move Φ its φ̇ is
    carried at fixed π, φ̇ ← e^{4ΔΦ}φ̇;
  - the bodies feel −m∇Φ_F through the deposit stencil's derivative, Φ_F = G * σ with
    σ = 2e^{−4Φ}φ̇² − 2e^{−2Φ}V, the fields' active mass (ρ + 3p): a wall's is −ρ, so walls push
    bodies away while the Higgs draws them in, and the vacuum's is zero;
  - Φ_F at a body joins the fields' ∂E/∂m, and the ledger books Σh·dA.
  The grid is solved at the end of the substep, after the Higgs sets the masses. The field doesn't
  gravitate on itself (Known faults).
- The field energy sums ½(Δφ)²/h² over cell edges, so its derivative is the evolution's 5-point
  Laplacian and it sees every mode, the checkerboard included.
- The fields are conservative: no damping and no grid viscosity (a fixed friction singles out the
  grid's frame, and the viscosity bled a body's dip at rest). The Kibble–Zurek quench is their one
  open system. Its ramp moves ε at fixed φ between substeps, booked at the field it acts on,
  ½μ²·Δε·Σe^{−2Φ}φ²·dA; while it ramps, t0 to t0 + 2τ_Q, the Higgs is in an exact
  Ornstein–Uhlenbeck bath, φ̇ ← fφ̇ + √(T(1 − f²)/dA)·ξ with f = e^{−2m_H e^Φ dt}, metered on
  either side as Σ½e^{−4Φ}φ̇²·dA (`field-ledger.wgsl` modes 3 and 4). Both go into stats word 103,
  what the quench took, which the Measure tab adds back; past 2τ_Q nothing is open. Every open
  boundary reflects.

## Expansion

- The universe is the periodic domain, a slab cut from flat 3D FRW. It needs the torus because
  Klein and RP² aren't homogeneous: there the minimum-image pull of a uniform background doesn't
  cancel.
- a(t) follows matter (the default), de Sitter, radiation or ΛCDM (Ω_m 0.3), or the Friedmann
  closure H² = (8π/3)ρ̄ + H_Λ², ρ̄ the bodies', pools' and fields' energy over the slab volume
  a³·W·H·ℓ. Between readbacks matter thins as a⁻³, radiation as a⁻⁴, and the fields as
  a^{−3(1+w)} at w = p/ρ from their pressure p = K − G/3 − V (compute-stats' word 30; the slab's
  isotropic mean, its gradients in the plate), which gives −1 for a false vacuum, −⅔ for walls
  and 0 for an oscillation; a⁻³ for all fields made H saw between readbacks (0.27 to 0.06 in a
  quench's false vacuum). The closure's H is the contents' own free-fall rate (1/H ≈ ⅔ t_ff),
  fast on the plate's clock, because G = 1 and the Higgs's v is Planckian: the false vacuum,
  V(0) = m_H²/8 per area, inflates at H = m_H√(π/3ℓ) ≈ 0.36 m_H (to the cap at a = 1000 in
  under 2 s at 16×), and after the quench the walls (ρ ∝ 1/a, measured) give H ≈ 0.05–0.09 at
  m_H = 0.75. Matter is the default because it decelerates and stays watchable.
- Bodies keep physical coordinates on a growing domain, so the forces never see a; the stretch is
  split around the substeps (Strang), which on the torus is the comoving dynamics ẋ = Hx + v,
  ẇ = f − Hw. World lines are comoving and conformal, so Liénard–Wiechert's flat formula holds in
  (η, x/a) and E_phys = E_conformal/a² (Maxwell is conformally invariant). FRW has no global boosts,
  so frames other than the lab are off once a ≠ 1.
- The fields feel Hubble friction φ̇ ← φ̇·e^{−3H dt/2} around each step, and their sources thin by 1/a.
- The energy expansion takes is metered at each operator (kinetic and photon redshift, the fields'
  friction, potentials to first order), so E + W holds; momentum drift compares a·P, which
  expansion conserves on the torus.

## Lensing and sight

- **The backdrop lens** is thin and instantaneous, viewed along z: α(x) = Σ 4M𝒟(x − xᵢ)/|x − xᵢ|²
  with 𝒟 = D_L·D_LS/D_S, so R_E = √(4M𝒟). Each lens sits at its image nearest the view's centre, a
  finite-patch approximation. The probe's magnification is inverse ray shooting over the star's
  disk, for any lens configuration.
- **Seen** is the observer's past light cone: each source at its emission event, in its aberrated
  direction cos θ′ = (cos θ + β)/(1 + β cos θ) at the distance its light travelled; each point of a
  body at its own emission time (Terrell, Penrose). Sight uses straight null lines, so with gravity
  on, light bends and sight doesn't.
- **The streak plate** stacks the observer's one-dimensional sky over its proper time. Doppler is
  D = γ_o(1 − n̂·u_o)/γ_s(1 − n̂·v_s). Sources and their light are 3+1 under the planar convention,
  so bolometric intensity goes as D⁴ and photon number as D³.
- **Radar** (Bondi; Dolby and Gull 2001): an event the observer's light reaches at τ₁ and whose light
  returns at τ₂ has time (τ₁ + τ₂)/2 and distance (τ₂ − τ₁)/2. For an inertial observer these are its
  Lorentz coordinates; for constant proper acceleration α, Rindler's, the distance
  (1/α)·arcosh[(α²(ξ² + y²) + 1)/(2αξ)] (Bini, Lusanna and Mashhoon, gr-qc/0409052), with the horizon
  infinitely far. Radar needs the observer's future, so only observers whose world line is known
  have it.
- **The k-calculus:** ticks every T from a source receding at v arrive every kT,
  k = √((1 + v)/(1 − v)); the twin's ages follow with no simultaneity at all.
- **A prescribed body** sources every law and responds to nothing; the agent that drives it pays
  W = Δ(γm) − ∫F_other·v dt (Jackson's prescribed currents), the inertial term included.

## The step

- Simulated time runs on a grid of 1/16 (`STEP_GRID`). A step's substep is STEP_GRID·2^s: one
  grid unit in 2^−s substeps where the state is stiff, one substep over 2^s units where it is
  calm, starting on a multiple of them; at most 64 substeps a unit, 16 units a step, and a 60 Hz
  frame's simulated time at the chosen speed, so slow motion stays smooth.
- s is the coarsest level with dt·rate ≤ 1. Each body's rate is the largest of √(|a|/R)/η for
  its own radius R, its gyrofrequency 2|t|/γ over η, its local dynamical frequency
  √(Σ|k|·g3/m)/η_tide, and with Radiation on τ·max(ω², |a|/R)/η for the reaction's time
  τ = 2q²/3m, reduced on the GPU (`boris-fused.wgsl`); the fields' is their grid's fastest mode,
  √(4/Δx² + 4/Δy² + m²)/η. η is 1/4 for bodies, 1/10 for the dynamical frequency and 1 for the
  fields, and prescribed bodies don't vote. The level refines at once and coarsens one level a step.
- With the Higgs on, each body's coupling votes too (`applyHiggsForces`): its source moves with φ
  through m″, a mode of the stencil at ω² = m″·∂E/∂m·Σw²/A, which near φ = 0, where m″ peaks at
  g·baseMass/f, outruns the lattice for a heavy body whose own dip reaches the tip. m″ is read at
  the nearest |φ| comes within the readback's lag at its present φ̇, over the bodies' η = 1/4.
  With the rounded tip and the second deposit, it stopped a body of mass 5 at rest on the tip
  gaining energy without limit.
- A spawn makes the rate unknown again, as a reset does: until a readback taken after it, a grid
  unit takes at least eight substeps, since a scene stepping coarsely (a field alone takes 0.25)
  ran a spawn's first frames at its old level.
- The dynamical frequency is an orbit's ω far out and a core's oscillation inside contact, where
  the force, and with it the acceleration term, falls to zero just as the speed peaks. Leapfrog's
  energy swing through a pass goes as (ω·dt)²: at η_tide = 1/10 a head-on pass through a core holds
  T + V to 1.2% of its kinetic peak and returns to within 0.05%. A dense crowd within contact of its
  neighbours asks for steps near 1/256, where Plummer let it run at 1/4.
- The bodies' rate reaches the host by readback, a frame or two late, so each pair's dynamical
  frequency is read at the separation it will have by then, r + ṙ·(2 frames of simulated time),
  either way so a pass's steps are symmetric about its closest approach; without the lookahead a
  pass closing at 1c jumped into a core in one step of 1/4 and lost a quarter of its energy. A run's
  steps still depend a little on the frame rate: an eccentric binary run to t = 240 lands within
  0.007 of itself at 30, 60 and 144 Hz, against 0.095 from a 1/1024-step reference. Until the first
  readback after a reset a grid unit takes eight substeps.
- **The kick spans the substep's half-steps.** Kick-then-drift leaves a velocity half a substep
  behind its position, so the kick is F·(dt₋ + dt)/2, half the last substep and half this one; a
  kick of F·dt moved that offset at every change of step, an O(F·Δdt) error no later step undoes,
  and changes cluster at close passes. The first substep after a reset kicks dt/2, since velocities
  given at a time are level with their positions, and the ledger adds half the last kick back
  (`compute-stats.wgsl`), without which T + V swung by F·v·dt/2 at each pass.
- A frame runs the whole steps it owes, within a budget of substeps that keeps frames near 60 Hz:
  it shrinks by a fifth when a frame comes late with the previous frame's GPU work unfinished, and
  grows by an eighth when it binds on a frame that came quickly. When it binds, simulated time
  slows rather than the step growing, and the caption gives the pace as "time X×".
- Once a step: pool culls and packing, pion decay (on dt/γ, exact for any dt), the quanta's
  interaction, dead-slot collection and the readback; expansion's Strang split too.
- The Friedmann closure's densities arrive with the ledger's readback, every eighth frame, scaled
  as a⁻³ and a⁻⁴ in between: the dynamics' one remaining frame cadence.

## The ledger

E is rest plus kinetic, spin, each force's conserved energy (T + V; with Relativity, Darwin's
+(q₁q₂/2r)[v₁·v₂ + (n̂·v₁)(n̂·v₂)] for charges; for Yukawa its Hamiltonian, the dressed bodies'
m w²/(G_F + F) as kinetic and the static and velocity-charge pair terms as potential; and with
Gravity the Hamiltonian itself: each body's h − m less Newton's −½M^gΦ as kinetic (M^g = m
without Yukawa), Newton's pair energy, the pairs' velocity terms and with Yukawa the clouds' pair
terms as potential, all at the momenta synced to the positions), the
fields' slab energy, and radiated energy (the pools and their reserves, pending accumulators, what
the pool culls remove and what escapes past a full reserve). Under Relativity each charge's light
accumulator also takes the work Liénard–Wiechert's fields do on it beyond Darwin's equal-time
force, so its photons carry its share of the charges' coherent emission, the cross terms its own
Larmor power leaves out (DERIVATIONS §11; a rotating dipole's photons come within 1.4% of the exact
dipole), and each body's pion accumulator takes its Yukawa reaction, its partners' share included
(§12). A share can run negative for good (two like charges of different q/m), and a body owing
more than half a quantum hands the debt to the nearest body in credit (`quanta-ledger.wgsl`
`settleFind`, `settleApply`), so the pool holds what the system radiated. A merged body's pending
energy, debts included, goes to the body that took it in (`inheritPending`). Momentum books Darwin's
field momentum, the quanta's and what escaped, and the charge is its own account: the bodies', the
pion pool's and what left it. What the quench's ramp and bath take is its own line. Not booked:
the external fields' work, contact friction, walls and despawns, gravity between quanta and photon lensing's recoil.
On a torus angular momentum isn't conserved (minimum-image forces aren't central), so the Measure
tab shows it only on open and walled domains.

## Known faults

- **Crowds past the floor stay frozen.** Bodies that share one deep well can't be captured: H
  isn't additive for bodies that overlap there, since each pair's background holds its partner's
  core, and a spin's energy is booked flat rather than redshifted, so every merge would make
  energy, and they wait. A frozen body's w keeps growing (to about 7000 over 300 time units for
  300 bodies of mass 0.1 within R = 45, holes alike), and the energy drifts with it, about 1 of
  20.6 by then. Before the shared well, the same bodies within R ≈ 19 (M/R ≈ 1.6) ran away, w to
  10⁵ and the ledger off by the whole binding; they now hold it to 0.01 over 60 time units. The
  captures that do happen lose a few hundredths each, which no quanta carry, and the angular
  momentum their spin can't pay for goes unbooked. A try costs two passes over the bodies, so a
  fully frozen crowd of 1000 takes 0.59 ms a substep against 0.34.
- **The step isn't time-symmetric deep in a well:** the force's w and the drift's midpoint are
  predicted explicitly from the last kick, so where Hamilton's equations don't separate the
  energy ratchets at second order rather than swinging. Equal masses of 5 reaching Φ ≈ 1.4 gain
  2.4% of their binding a pass on the automatic step, which takes steps of 1 out to r ≈ 7, each
  body at Φ ≈ 0.4 there; an implicit stage, or a step that reads the depth, would close it.
- **The gate's transients aren't booked:** each one-way pair's work enters the ledger as it
  happens, so six bodies at rest 8 from a centre drift +9.9% as their light crosses, then hold.
  DERIVATIONS §3 meters the one-way work as its own column; it doesn't run yet.
- **A spawn stores w = γv** of the velocity asked for, the flat reading, so near a mass a body
  launches slower than the drag asked, and in a Yukawa well, where its inertia is dressed to
  M = mF, faster (w/√(F² + w²)).
- **What a merge leaves open:** without Relativity the others' magnetic and gravitomagnetic dipole
  bonds with the pair aren't priced, and the merged body's derived state waits for the next
  substep (`collision.wgsl` has used its ten storage bindings), so the ledger reads a parent's spin
  for that substep. Under Relativity the delayed fields at contact move the momentum a few 10⁻⁴ of
  P a substep, which nothing books, and capture prices Yukawa's dressing of the other bodies to
  first order (0.15% of the binding at g = 4, 0.3% at g = 14, where the merge releases most of the
  pair's dressing). The tidal torque's spin-up of a grazing pair (Forces) enters as drift before
  contact.
- **Yukawa's pions under Relativity** (DERIVATIONS §12, As built):
  - Past a body's nearest four partners, and inside contact, where H's pair is softened and the
    near zone Δϕ subtracts isn't the one H holds, the partners act at dipole order, which leaves out
    the quadrupole's coherence (an equal pair at v = 0.2 gets 0.41 of its coherent rate that way).
    Beyond 2/μ they don't act, which leaves each body's own emission right and drops the pair's
    interference. The full fields cost about 0.6 ms a substep at 1024 bodies.
  - A pending accumulator swings with the near field's trade, since the cloud's kinetic share of
    a change waits there until the tail returns it; it reads as radiation over whole periods. The
    ledger's momentum leaves out the cloud's share in the same way.
  - A bound pair's ledger closes to 0.2% of what it radiates at 1/32.
  - The field is linear in g, the Higgs's local μ enters a Green's function made for one μ, and
    under expansion the flat kernel holds only while H ≪ μ. At ½gmμ ≈ 1 the cloud weighs as much
    as the body.
  - Without Relativity each body radiates alone at (1/3)g|F′|², with no gap and no coherence.
- **Yukawa's energy under expansion:** the stretch's work leaves out the dressing's ΣΛ·dY and the
  clouds' pair terms (Relativity and Yukawa).
- **A removed source's clouds** enter the live bodies' weights (their ∂H/∂M and ∂H/∂M^g) until
  its last light passes, though the ledger books no energy for them, like the rest of its one-way
  action (the gate's transients, above).
- **The ledger reads a binary's swing about 7× the step's own:** it syncs the stored momentum, half
  a kick behind, with the last substep's force, taken at the previous positions (a Yukawa binary
  at 8 substeps a unit reads 2.7·10⁻³% of its peak |V| where the step holds 3.3·10⁻⁴%, oracle
  §10). The order is right; the measurement's coefficient isn't the dynamics'.
- Without Relativity nothing caps the speed: a dense Yukawa well drove bodies to about 3c.
- Within contact the Liénard–Wiechert softening of an accelerating charge is its rest-frame
  distance at the delayed point; Plummer's σ³ of the delayed distance was time-odd at O(v), and
  the kernel's enclosed fraction at γκR is exact for uniform motion.
- An encounter that stiffens faster than its linear lookahead, a pair accelerating hard during
  the readback's lag, is integrated at the level chosen before it until the rate arrives.
- **The Higgs's ledger** closes to 0.1% of what the field moves for a Yukawa orbit, an opposite-charge
  pass through contact, a binary under gravity and spinning bodies under Relativity, at second order
  in the step away from contact and gravity. What stays open:
  - a contact pass is first order: the pairs' share of ∂E/∂m is the substep's start, while the
    source sits at the drift's midpoint, so a pass at the automatic step moves the ledger by a few
    hundredths (0.026 for charges ±0.4 starting 8 apart; extrapolating the charge to the
    midpoint made it worse);
  - where ∂E/∂m is held at 0, the body's mass still follows φ at fixed p and J with nothing to
    pay, so a Newtonian crowd fast enough to pass that point, falling into domain walls, heats
    as the old coupling's did (median w ≈ 3 a few hundred time units after 300 bodies land in the
    cosmos, on the old tree as on this one);
  - a bounce off a wall moves it by a few hundredths whatever the step: the Hertz wall's energy
    isn't booked and its radius moves with the mass;
  - a bound body's ∂H/∂m under Yukawa's Hamiltonian, which is the Higgs's charge, turns negative
    past Y ≈ 1 (gravity and the clouds included), and is held at 0 there as above;
  - a term not derived, which a combination with it leaves out: the pion's mass, which stays μ₀;
  - with gravity, the step's split between the bodies and the field is first order: each steps
    with the other's state at the substep's start, 0.08% of the Higgs's swing for a binary at
    8 substeps a grid unit.
- **The fields don't gravitate on themselves.** Their energy pulls the bodies and the bodies' mass
  bends their metric, from one energy (DERIVATIONS §7), but a field's own Φ_F doesn't enter its
  motion: the linear completion's kinetic factor 1 − 4Φ turns over at Φ = ¼, past which the
  quenched cosmos's |Φ_F| reaches 0.5, and the exact one is an implicit equation for Φ. The bodies'
  Φ on the grid is their bare rest mass, without their motion's share or, under Yukawa, the
  dressing the near zone's Φ reads (M^g); the grid's pull takes the same mass, so the energy still
  closes. Under expansion no closure is claimed.

## Aims for new work

Drafted 2026-10-27 from an audit of the code and an adversarial review; the regimes in 2 were
ratified 2026-12-30 (roadmap step 3, which records the reasons).

1. **One combined action per regime:** when force, field source, mass modulation and booked energy
   are derivatives of one function, the ledger closes by construction, and order reduction stays
   consistent by using the combined theory's leading acceleration. A combination that isn't derived
   has its missing cross terms named in its info tip and stays open to experiment; a conservative
   interaction written as a force alone leaves the ledger nothing to book.
2. **Declared regimes:** gravity, Yukawa and the dipoles become near-zone post-Newtonian
   (Bažański's Lagrangian and Yukawa's Hamiltonian at equal times, gated at creation and removal), with
   1PN, magnetism and gravitomagnetism part of Relativity rather than switches of their own, so
   the Newtonian regime is rest-frame order; electromagnetism stays Liénard–Wiechert, the
   fields a slab's Klein–Gordon (the dilaton without the axion's Peccei–Quinn channel, the Higgs setting Yukawa's range), holes
   the resummed Lagrangian of DERIVATIONS §4, which replaced Paczyński–Wiita in roadmap step 4
   part 4. A fixed metric would
   be its own regime, not blended with the many-body forces.
3. **A closed ledger, certified independently:** each non-conservative exchange is metered at the
   operator that makes it and checked against an independently predicted number; checked against
   its own meters alone, closure is a tautology.
4. **Time slows before accuracy goes:** when the step budget runs out, a frame runs less simulated
   time and the caption says so, so a scene behaves the same at any frame rate. Holds since
   roadmap step 1, up to the rate's readback latency (The step).
5. **Causality as a gate:** no source acts before light from its creation arrives, and a removed one
   acts until light from its removal has passed.
6. **Off before wired:** where the coupling behind a bug is itself wrong, a fix that wires it up
   turns a defective coupling on and makes things worse, so such couplings stay off until their
   models land (the quadrupole sink, the quanta's pull; the axion's pair scaling went with the
   axion).
