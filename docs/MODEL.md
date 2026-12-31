# Worldline's physics model

Each law as it runs, the approximation it makes and why, and where the model is known to be wrong.
`about.md` is the visitor's account of the same laws; the code carries the implementation.

## Scope

- Units c = G = ħ = 1. State is proper velocity w (linear) and angW (rotational), so nothing
  outruns light; v = w/γ. A body's radius is ∛m (a hole's, its horizon r₊), the source of its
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
  replaces 1/r by K(r; h), the potential of the GADGET cubic spline with support h = R_a + R_b, so
  each is exactly its unsoftened law from contact outward and finite inside, where K(0) = 2.8/h.
  K is C³ at both joints; a force reads g3 = −K′/r (1/r³ outside), a dipole or a jerk g5 = −g3′/r
  and g7, and a Liénard–Wiechert field the enclosed fraction u³G3. It replaced Plummer's
  ε = 8 (2026-12-30), which left gravity 20% short of Newton's at r = 20.
- **Gravity** is Newtonian on the kernel, F = m₁m₂ g3 r, and the same K in the potential and the
  lapse, so they agree.
- **Velocity- and spin-dependent forces come with Relativity:** magnetism, gravitomagnetism and
  spin–orbit have no switches of their own (2026-12-30), since they are what Coulomb and Newton
  become in motion. Without Relativity the laws are at rest-frame order, and only the external B_z
  acts magnetically.
- **Gravitomagnetism** (signs in the convention r = source − observer, F = q v × B + 4m v × Bg):
  a moving mass gives `Bgz = +m (v × r)_z/r³` (parallel mass currents repel; 4m v × Bg is exactly
  EIH's v₁·v₂ sector), a spinning mass `Bgz = +J/(2r³)` (prograde orbits slow, Ω = Ω_K − J/r³), and
  the gravitomagnetic dipole force +3L₁L₂/r⁴ attracts, and a frame-dragging torque.
- **Electromagnetism:** a moving charge gives `Bz = −q (v × r)_z/r³` (parallel currents attract), a
  spin dipole `Bz = −μ/r³` (aligned dipoles side by side repel, −3μ₁μ₂/r⁴). Spin–orbit applies
  F = μ∇Bz and F = +2L∇Bgz from the moving sources' gradients only, since the dipole–dipole terms
  already carry spin–spin.
- **Yukawa:** V = −g·m₁m₂ K e^{−μρ} with ρ = 1/K (r outside contact), the pion mass μ its range.
- **External fields:** uniform g, E and B_z, independent of the force toggles, doing work the ledger
  doesn't book.
- **Tidal locking** is a phenomenological torque toward synchronous rotation; no conservative
  Hamiltonian gives it, and it has no orbital reaction. Its stiffness goes as R⁵g3², which inside
  a kernel's core is thousands of times what Plummer allowed, so it is applied linearly implicit,
  dω = τ·dt/(I + K·dt), which relaxes at any step; in a crowd of overlapping bodies its spin-up
  is a visible share of the ledger's drift. An equal and opposite torque on the orbit would make
  it tidal friction proper, conserving L and losing energy at K(ω − Ω)².

## Signal delay

- With Relativity on, every source acts from its delayed state, the point where its recorded world
  line crosses the observer's past light cone.
- **The record** is a ring of samples, one every 1/8 of the world-line clock. A free body's sample
  is centred on the substep that crosses its mark: where it was at the substep's start, the mean
  of the proper velocities it began and ended with, and their difference over the substep as
  dw/dt. So a sample's acceleration is everything the integrator did (the kick, the magnetic and
  gravitomagnetic turn, spin–orbit, radiation reaction, 1PN's correction, contact), and an impulse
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
- **Gravity, Yukawa and the dipole forces** are their static forms at the delayed position times
  the toy aberration factor min((1 − n̂·v)⁻³, 100); the Bg fields, frame drag, tidal torque,
  spin–orbit and 1PN take the delayed state without it. This is a toy: gravity's aberration
  cancels against its velocity-dependent terms (Carlip 2000), so delay without them is wrong at
  O(v), which is why an inspiral gains energy under it.
- **1PN** (with Relativity): the harmonic-gauge two-body EIH acceleration;
  Bažański's mixed gravity–Coulomb term (Majumdar–Papapetrou balance is exactly zero); scalar
  Breit with Yukawa. The relativistic momentum update gets EIH's coordinate acceleration through
  the compensation +½v²a_N + v(v·a_N), the 1PN expansion of dw/dt = γ[a + γ²(v·a)v]. The forces are
  order-reduced Euler–Lagrange forces, so they break Newton's third law (a static pair's
  F₁ + F₂ = m₁m₂(m₁ − m₂)/r³), and the three-body G² terms are missing. EIH on top of delayed
  Newtonian gravity counts the delay twice, so 1PN's accuracy is void while gravity is delayed.

## Clocks and spin

- dτ = dt·√max(0, 1 + 2Φ_N − v²), Φ_N on the kernel like the force: the additive weak-field
  lapse. Outside contact it is Schwarzschild's static lapse √(1 − 2M/r), and on a circular orbit it gives
  Schwarzschild's √(1 − 3M/r). Field gravity and Paczyński–Wiita are not in it.
- The spoke angle is a transported axis: θ advances at the rest-frame rate ω (Ω_H for a hole) plus
  Thomas precession (γ²/(γ + 1))(a × v) from the **non-gravitational** acceleration only (gravity's
  share is the geodetic term), geodetic −(3/2)(g × v), and Lense–Thirring Σ −J/r³.
- A body is drawn as its rest-frame disk through the Lorentz map of its centre's velocity, each point
  at its own rest-frame time, so a spinning, moving spoke bends by 2·v·v_rim across the diameter.

## Radiation and quanta

- **Larmor radiation** with reaction τ·jerk (static-form jerks), not Landau–Lifshitz, and blind to
  the magnetic force. It leaves as photons of `PHOTON_QUANTUM` (0.02) emitted in the rest frame and
  boosted with recoil. Photons stay in the plane as a labelled surrogate for 3D emission.
- **Pions** carry Yukawa radiation away (energy taken from the body as it accrues) and decay on
  their own clocks (half-lives 32 neutral, 64 charged); **leptons** come from Schwinger discharge,
  extremal shedding, evaporation remnants and charged-pion decay. Photon → pair conversion is
  deliberately absent.
- **Absorption** adds the quantum's whole four-momentum, so the target's invariant mass changes with
  its proper velocity. Opposite pions within 2 annihilate into two photons; a cluster of quanta whose
  energy exceeds half its extent (the hoop conjecture) collapses into a body, a kugelblitz.
- Quanta lens (photons 2× Newtonian, pions 1 + v²) but don't pull the bodies: a reciprocal pull
  needs each quantum's projected impulse.
- The quadrupole sink is off until a radiation reaction replaces it. What it got wrong is what a
  replacement needs: the whole trace-free tensor, centre-of-mass-relative motion, recoil from its
  quanta, and every step, not once a frame.

## Black holes

- The horizon is Kerr–Newman, r₊ = M + √(M² − a² − Q²) with a = J/M; super-extremal inputs clamp to
  r₊ = M, an effective radius for stable evolution, not a naked-singularity model.
- Gravity among holes is Paczyński–Wiita, Φ = −M/(r − r₊), unsoftened: pseudo-Newtonian, not a
  geodesic solve. Under the relativistic kinetics it runs with, its marginally bound and stable
  radii are 4.732M and 7.212M, not the textbook 4M and 6M.
- **Hawking:** Kerr–Newman temperature and Stefan–Boltzmann power (Schwarzschild P = 1/(15360πM²)),
  none at extremality, on the hole's clock; below `MIN_MASS` the hole ends in two back-to-back
  photons.
- **Schwinger** discharge emits same-sign leptons in the hole's rest frame, each costing one charge
  quantum and `ELECTRON_MASS` but not the lepton's kinetic energy (paying that too made the
  discharge run away). **Extremal censorship** sheds whole quanta, with recoil, until the hole is
  under its limit.
- **Superradiance** runs at α² instead of the real α⁸, which is too steep to see; the hole loses
  dM = dE and dJ = dE/m_χ, so it saturates at Ω_H ≤ m_χ. A hole's mass is its whole energy, so no
  separate spin energy is booked.
- The weak thin lens has no shadow, so lensing imposes a 3√3·M capture disk.

## Scalar fields

- Two fields on 128² slab grids, stepped by one joint Störmer–Verlet step. The grid holds the
  dimensionally reduced ψ = √ℓ·φ_3D, so the slab's energy is ℓ·Σ(…)dA and ℓ is absorbed into ψ and
  the couplings.
- **The Higgs** sets each body's mass, baseMass·max(|φ|, `HIGGS_MASS_FLOOR`), at fixed momentum and
  spin, and bodies source it with `HIGGS_COUPLING`·baseMass. Force, source and mass don't come
  from one action, and the ledger books mass plus interaction as baseMass, hiding the field energy
  the coupling makes.
- **The dilaton** is sourced by g·q² and pushes with g·q²∇χ, matter and antimatter alike; its
  Peccei–Quinn channel (±g·m, through Yukawa) went with the axion's name (2026-12-30). It no longer
  scales the pair laws: that coupling ran opposite to its Lagrangian.
- **In gravity** the fields evolve in ds² = −e^{2Φ}dt² + e^{−2Φ}d𝐱², where Klein–Gordon is exactly
  φ̈ = e^{4Φ}∇²φ − e^{2Φ}V′ + 4Φ̇φ̇. Φ comes from both fields' energy and the bodies' rest mass,
  each convolved with the sheet kernel −1/√(r² + ℓ²). The source is ρ where the action gives ρ + 3p,
  so false vacuum attracts, and the bodies feel the fields' Φ but not reciprocally.
- The field energy sums ½(Δφ)²/h² over cell edges, so its derivative is the evolution's 5-point
  Laplacian and it sees every mode, the checkerboard included.
- The ether damping (Higgs 2m_H, dilaton g·m_χ), the Kibble–Zurek quench's ramp of the mass term and
  its Langevin bath (⟨ξ²⟩ = 2γT·dt/cellArea) do work the ledger doesn't book. Every open boundary
  reflects, and damping singles out the grid frame.

## Expansion

- The universe is the periodic domain, a slab cut from flat 3D FRW. It needs the torus because
  Klein and RP² aren't homogeneous: there the minimum-image pull of a uniform background doesn't
  cancel.
- a(t) follows de Sitter, matter, radiation or ΛCDM (Ω_m 0.3), or the Friedmann closure
  H² = (8π/3)ρ̄ + H_Λ², ρ̄ the bodies', pools' and fields' energy over the slab volume a³·W·H·ℓ.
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
+(q₁q₂/2r)[v₁·v₂ + (n̂·v₁)(n̂·v₂)]; with 1PN, the two-body EIH, Bažański and Breit energies), the
fields' slab energy, and radiated energy (the pools, pending accumulators, and what the pool culls
remove). Not booked: the external fields' work, damping, the bath and the quench, contact friction,
walls and despawns, gravity between quanta, photon lensing's recoil, and charge (there is no charge
ledger). On a torus angular momentum isn't conserved (minimum-image forces aren't central), so its
drift there means nothing.

## Known faults

- An equal-mass binary at v = 0.16 loses 80% of its binding energy per orbit, and gravity's toy
  delay makes an inspiral gain energy.
- With 1PN inside contact a planet escapes at once; a dense Yukawa well drove bodies to about 3c.
- Within contact the Liénard–Wiechert softening of an accelerating charge is its rest-frame
  distance at the delayed point; Plummer's σ³ of the delayed distance was time-odd at O(v), and
  the kernel's enclosed fraction at γκR is exact for uniform motion.
- Inside a horizon Paczyński–Wiita's gap pins and the force plateaus at about 16·m_i m_j; captures
  turn the plateau's work into mass, and that loop is the runaway in crowded black-hole scenes.
- An encounter that stiffens faster than its linear lookahead, a pair accelerating hard during
  the readback's lag, is integrated at the level chosen before it until the rate arrives.
- A pool full of live quanta drops a multi-product event's products.

## Aims for new work

Drafted 2026-10-27 from an audit of the code and an adversarial review; the regimes in 2 were
ratified 2026-12-30 (roadmap step 3, which records the reasons).

1. **One combined action per regime:** when force, field source, mass modulation and booked energy
   are derivatives of one function, the ledger closes by construction, and order reduction stays
   consistent by using the combined theory's leading acceleration. A combination that isn't derived
   has its missing cross terms named in its info tip and stays open to experiment; a conservative
   interaction written as a force alone leaves the ledger nothing to book.
2. **Declared regimes:** gravity, Yukawa and the dipoles become near-zone post-Newtonian
   (Bažański's Lagrangian and scalar Breit at equal times, gated at creation and removal), with
   1PN, magnetism and gravitomagnetism part of Relativity rather than switches of their own, so
   the Newtonian regime is rest-frame order; electromagnetism stays Liénard–Wiechert, the
   fields a slab's Klein–Gordon (the dilaton without the axion's Peccei–Quinn channel, the Higgs setting Yukawa's range), holes
   Paczyński–Wiita under relativistic kinetics with its shifted radii stated until the resummed
   Lagrangian of DERIVATIONS §4 replaces it in roadmap step 4 part 4. A fixed metric would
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
