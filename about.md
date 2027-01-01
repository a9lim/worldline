---
name: Worldline
title: Worldline — Interactive Particle Physics Simulator
description: Explore relativistic many-body dynamics, electromagnetism, light and scalar fields in two worlds, a lab and a cosmos, and tilt the plane into spacetime to see the world lines the bodies trace.
updated: 2027-01-01
---

# Worldline

Worldline is a relativistic many-body sandbox. Up to 4096 charged, spinning bodies move in a plane under gravity, electromagnetism, gravitomagnetism, a Yukawa force and two scalar fields, with black holes, radiation and pools of photons, pions and leptons. Units are c = G = ħ = 1, and the physics runs as WebGPU compute shaders.

The scene is a slice of a 3+1-dimensional world. Bodies are 3D point masses confined to a symmetry plane, spinning about its normal and interacting through their 3D force laws. The scalar fields live in a slab of thickness 8, and the expanding universe is a slab of a flat 3D Friedmann–Robertson–Walker universe. Each effect below is either a stated law or a named approximation.

## Interactions

The Laws tab sets the model. Five of its ticks are interactions:

- **Gravity** is Newtonian, or under Relativity near-zone general relativity (below), and carries a tidal-locking torque.
- **Coulomb** is electrostatics.

Every pair law is exact from contact outward, where two bodies' radii R = ∛m touch, and finite inside: 1/r becomes the potential of a cubic-spline kernel with support R₁ + R₂, so overlapping bodies pass through each other's cores with smooth, conservative forces.
- **Yukawa** is a screened attraction e^(−μr)/r, whose quanta are massive pions.
- **Higgs** and **Dilaton** are scalar fields (see below).

**Mechanics** is Newton's or relativity. Newton's is rest-frame order: no force between bodies depends on their motion, and only the external B_z acts magnetically. Relativity gives each body a momentum per unit mass w, which is γv where no field acts, turns on signal delay, and brings what motion adds to the laws, which have no ticks of their own:

- **Near-zone gravity**: each body moves as a test body in the curved spacetime the others make, the isotropic Reissner–Nordström metric of their combined potentials, and each pair adds the velocity terms of the Einstein–Infeld–Hoffmann equations. To first post-Newtonian order this is Einstein–Infeld–Hoffmann for any number of bodies, with Bažański's gravity–charge terms; it is exact for a small body orbiting one hole, and for extremal bodies (q = m) at rest, which feel no force. It runs as a Hamiltonian, so its energy and momentum hold for any number of bodies.
- **Magnetism**: each charge's Liénard–Wiechert field carries B = n̂ × E, and spinning charges are dipoles, with a dipole–dipole force.
- **Gravitomagnetism**: a moving mass's pull is in near-zone gravity; a spinning mass's field acts as F = 4m v × B_g, slowing prograde orbits, and drags frames, precessing nearby spokes.
- **Spin–orbit**: kicks on spinning bodies along field gradients (Stern–Gerlach F = μ∇B_z, Mathisson–Papapetrou F = 2L∇B_g).

Under Relativity, Yukawa is a Hamiltonian: a body's inertia shrinks in the potential it sits in, exactly as for a test body where the field is weak and smoothly where it isn't, and the pairs' velocity terms ride on charges that fade where Yukawa is strong, so no body outruns light. With gravity on as well, gravity pulls on each body's dressed mass, and the Yukawa field's own energy gravitates too, so a bound pair weighs what its energy says. Electromagnetism needs no Darwin term, because under Relativity it already acts through each charge's full field. **Radiation** and **Black holes** are described below. **Quanta interact** lets photons, pions and leptons gravitate, and lets charged pions interact electrically. A quantum cluster whose energy exceeds half its extent collapses into a body (a kugelblitz, by the hoop conjecture). **Expanding**, on the World tab and in the cosmos only, is not a force: it makes the domain an expanding universe. The World tab adds uniform gravity, electric field and B_z on top, the first two as arrows dragged to their strength and direction.

Collisions pass through, merge or bounce. A merge conserves charge and momentum and closes the energy: the merged body keeps at most its parents' rest masses, its spin takes what the angular momentum and the energy allow, and the rest leaves it as a flash of eight photons, isotropic in its frame. A pair bound deeper than it moves merges lighter, with no flash. Without Relativity the closure counts the pair's kinetic, spin and bond energies and their bonds with every other body; under it a merge takes the closure of a capture (below), which prices every body's response and hands Darwin's field momentum to the merged body. Across a merge the total holds to 0.001–0.07% of the pair's kinetic energy. Matter meeting antimatter in Merge mode annihilates into two photons.

## Integration and resolution

The integrator is a staggered Boris pusher: magnetic and gravitomagnetic forces rotate the velocity, and velocities sit half a kick from positions. The step comes from the state, not the frame: simulated time runs on a grid of 1/16, each unit split into as many as 64 substeps where some body's acceleration over its own radius, its orbit or a pass through another's core, its gyration or its radiation reaction is fast, or the fields' grid is stiff, and merged into steps of up to 16 units where nothing is. A pair's rate looks ahead along its approach by the frame or two its readback takes, and each kick spans half the substep before it and half the one after, so passes through a core keep their energy. When the GPU can't keep up, simulated time slows rather than the step growing, and the caption gives the pace. Under Relativity with gravity, w is the canonical momentum, and the potentials are summed twice a substep, before the forces and at the drift's midpoint. With Relativity off the dynamics are Newtonian and nothing caps the speed; a strong Yukawa well drives bodies past 3c.

Inside contact the forces belong to the kernel, not to the force law; the analytic checks hold from contact outward. With Relativity on, a weak-field orbit advances its perihelion by Schwarzschild's 6πM/p per revolution, of which special relativity alone supplies πM/p. Inside contact the post-Newtonian terms are far outside their range.

The metric's lapse falls to zero at the horizon of its coordinates. With radii of ∛m, every body heavier than about 2.8 has that horizon outside its radius, and a body passing through the core of one of mass 2 or more reaches it. There the metric is floored, so the body slows nearly to rest while its momentum grows, and the energy still holds. Under Relativity with gravity such a body is captured by the source that gives most of its potential: the pair merges with its momentum, at the mass that keeps the energy. Bodies sharing one deep well, a crowd dense enough to be a black hole, have no such mass, so they wait, frozen (see Energy).

## Signal delay

Every body records its world line: 1024 samples, one every 1/8 time unit, of position, velocity, acceleration, proper time, spin, mass and charge. With Relativity on, charges act from where they were when the signal left them, found on that record.

Charges act through their Liénard–Wiechert fields. A fast charge's field flattens toward its present position, and an accelerating charge radiates a field that falls off as 1/r. The field is regularized and interpolated:

- It is softened by the kernel at the source's rest-frame distance, so a charge at rest gives the kernel's Coulomb field and a uniformly moving one that field boosted.
- The beaming factor κ = 1 − n̂·β is floored at 1/κ³ ≤ 100, which suppresses the forward field of a source approaching faster than about 0.785c.
- Between samples the record is one curve: its velocity is the cubic through both ends' velocities and accelerations, its position that velocity's integral, held below c. Each sample's acceleration is the whole change the integrator made to the body's velocity over its substep, spin–orbit and radiation reaction included.
- Magnetic dipoles keep static fields.
- The work the fields do on each charge beyond Darwin's equal-time force goes into that charge's light beside its own Larmor power, so the photons carry the charges' coherent emission, their mutual radiation included: a rotating dipole's photons come within 1.4% of its exact power. A charge whose share runs into debt, as one of two like charges of different q/m does, hands it to the nearest charge in credit. A photon a charge radiated passes through the other charges, whose fields have already felt it. The fields' momentum in transit isn't booked, so the momentum drifts a little where charges touch.

Gravity, Yukawa and the dipole forces act from their sources' present positions, as near-zone laws. That is signal delay expanded rather than dropped: in general relativity a delayed pull aims at where its source is now, up to its acceleration (Carlip, 2000), and what remains is radiation. Past 1536 bodies on an open domain these laws are summed through a Barnes–Hut tree for the neutral bodies whose creation's light has crossed the domain; a charge acts from its world line, which a cell of the tree doesn't have, and a newer body only where its light has reached, so both are summed pairwise.

A body spawned by hand acts on nothing until its light arrives, while the bodies already there act on it at once. A removed body keeps acting, from its last state carried on in uniform motion, until its last light has passed. Bodies from a world's opening or a save count as having always existed.

## Proper time and the spoke

With Relativity on, every body carries a clock running at its proper rate in the other bodies' metric, dτ/dt = √(A − Bv²). Field gravity is excluded. It is exact for a free clock, a static clock beside one mass and a circular orbit about it, √(1 − 3M/R) for Schwarzschild, and the weak-field rate among many bodies. The Measure tab shows the selected body's τ and dτ/dt, and every body's outline is its clock: a heavier arc sweeps it from the top once per 16 units of the body's proper time, so a moving clock, or one deep in a well, visibly lags. Each point of the outline reads the body's own time there, so a moving clock's face is skewed by the same simultaneity that bends its spoke.

Pion decay, Hawking evaporation, Schwinger discharge and superradiance run on dt/γ: kinematic dilation only, without the gravitational lapse. So a neutral pion beam at γ = 5 travels five times as far before half of it decays, and a hole at γ = 2 takes twice the lab time to evaporate. Emission happens in the emitter's rest frame and is boosted into the lab with its recoil.

Each body is its rest-frame disk pushed through the Lorentz transformation of its velocity, so a moving body contracts by 1/γ along its motion. One spoke marks the body's orientation, turning at its rest-frame rate on its proper time; black holes turn at Ω_H. On a spinning, moving body, points across the disk are seen at different moments of its own time, so the spoke bends by 2·v·v_rim radians. For a rim at 0.9c on a wheel moving at 0.9c, that is about 93°.

The spoke is a transported axis, so it precesses even without spin:

- Thomas precession, from non-gravitational forces only, turns it back by 2π(γ − 1) per circular orbit.
- Geodetic precession turns it forward by 3πM/r per orbit, the effect Gravity Probe B measured.
- With Relativity on, a spinning mass drags it (Lense–Thirring).

Spin precession's post-Newtonian two-body companion term is not modelled.

## Radiation

With Radiation on, three kinds of radiation carry energy away:

- Accelerating charges radiate by Larmor's formula (Liénard's at speed), with Landau and Lifshitz's reaction force on the whole Lorentz force, magnetic included, so a charge gyrating in a uniform field loses exactly the synchrotron power.
- Quadrupole radiation, gravitational and electric, is withdrawn while its radiation reaction is rebuilt.
- Bodies under Yukawa emit pions. Under Relativity each body reacts to its own delayed field, read from a coarse record of its last 256 units of motion, and what the reaction takes is what its pions carry. The field is massive, so nothing slower than ω = μ propagates: below that the field's tail over the body's past cancels the reaction, and above it thins it, whatever accelerates the body, gravity and the charges' fields included. Each body's nearest four partners add their full delayed fields to its account, less the part the forces already hold, and the farther ones to dipole order, so an isolated system's dipole, its centre of mass, as for gravity, cancels, its quadrupole radiates coherently, and the pool holds the system's emission rather than each body's alone. Without Relativity each body radiates alone by the scalar analogue of Larmor's formula, (1/3)g|F′|² for the Yukawa force in its rest frame.

The energy leaves in quanta of 0.02. Photons are a surrogate. The rates are the 3D formulas, and each quantum then travels in the plane at c, in a direction drawn from the in-plane slice of the angular pattern (sin²θ about the acceleration, beamed forward at high γ). They carry the energy and beaming of 3D emission, but they are not planar electrodynamics. Gravitational quanta are drawn in madder, electromagnetic ones in ochre.

Reaction is strong at these charges. An electron of mass 0.1 and charge −1 has τ = 2q²/3m = 6.7, comparable to a pass, and can radiate more than its kinetic energy.

Neutral pions decay into two photons (rest-frame half-life 32), and charged ones into a lepton and a photon (64). Bodies absorb photons and pions with their full four-momentum, across a periodic seam too. Photons bend by twice the Newtonian deflection, pions by (1 + v²), and photons never convert into pairs. The pools hold 16384 photons and 4096 each of pions and leptons. Photons are culled at lab age 256 and leptons at 512. The cull bounds memory, is not a lifetime, and can destroy a bound structure. Culled energy is booked as escaped radiation. A product that finds its pool full waits in a reserve, drifting straight, until the cull makes room, and past the reserve it escapes with its energy, momentum and charge booked, so every event consumes its parents and loses nothing it makes.

## Black holes

Black-hole mode makes every body a Kerr–Newman hole, with horizon r₊ = M + √(M² − a² − Q²) and a = J/M, which sets its temperature, discharge and extremal limit. Its radius is its photon sphere in the isotropic coordinates the dynamics uses: r = [(R − M) + √((R − M)² − M² + Q²)]/2 at the areal R = [3M + √(9M² − 8Q²)]/2, 1.866M uncharged and down to M at |Q| = M. A neutral body falling inward past it never turns back, so contact is capture. Spin is left out of the radius, since Kerr's photon orbits depend on their direction, and for like charges, which repulsion can turn back closer in, capture at contact is a choice. Merge mode, which black-hole mode forces along with Relativity and gravity, merges two holes in contact: the merged hole sits at the pair's centre of mass with their momentum and the mass at which the total energy is unchanged, every other body's response included, so a capture neither makes nor loses energy (to 0.01% of the pair's binding, 0.04% under Yukawa). Holes carry no antimatter flag (no hair), and the equatorial ergosphere, at M + √(M² − Q²), is drawn dashed.

Gravity near a hole is near-zone gravity like any body's, so a small body orbiting one moves on its Reissner–Nordström geodesic, with the photon sphere, marginally bound orbit and innermost stable orbit where they belong. Spin enters only through gravitomagnetism, so Kerr's spin-dependent orbits are not reproduced.

- **Hawking radiation** uses the Kerr–Newman temperature T = κ/2π and the Stefan–Boltzmann power σT⁴A (σ = π²/60), with none at extremality. Photons leave isotropically in the hole's rest frame, with recoil. Below mass 0.05 a hole sheds its charge as leptons and ends in two back-to-back photons carrying its four-momentum.
- **Schwinger discharge** runs at a rate ∝ exp(−πE_c/E), with E = |Q|/(r₊² + a²) the horizon field. Each event emits one same-sign lepton, and the hole pays its whole energy as far as the area theorem allows: dM ≥ Φ_H dQ with Φ_H = |Q|r₊/(r₊² + a²), so a quantum takes at most eΦ_H. The emission sits at that bound, which keeps the horizon's area: the hole's rest mass drops by eΦ_H, the lepton takes its two-body share and the remnant recoils. (Paying the lepton's energy with no bound once made the discharge run away.)
- **Extremal shedding**: a hole charged past √(M² − a²) sheds same-sign leptons, one quantum each, at a rest-frame speed of 1/√3, paid from the hole's four-momentum, until the lightened hole holds what is left. Discharge and shedding both keep energy, momentum and charge.
- **Superradiance** (with Dilaton): while Ω_H exceeds the dilaton mass m_χ, the hole pumps energy into the field at a rate ∝ α²(Ω_H − m_χ)(1 + χ²), with α = Mm_χ. It loses dM = dE and dJ = dE/m_χ, spinning down to Ω_H = m_χ. The real rate scales as α⁸, too slow to watch, so α² is a deliberate speed-up. It runs on dt/γ, valid only for slow holes.

## Charge

Charge comes in quanta of 0.1. Charges are rounded on creation, and emission, absorption, decay, discharge and shedding each move whole quanta. Charge leaves the bodies and pools only with a removed body or a culled or escaped lepton. The Measure tab's Charge line counts what the quanta carried away with the rest, and its Change line shows the total holding.

## Scalar fields

The Higgs and dilaton fields live on 128 × 128 grids with cubic B-spline deposition and interpolation. They step together, one Störmer–Verlet kick–drift–kick per substep.

- **Higgs**: a Mexican-hat potential, coupled through each body's mass alone. A body's mass is its base mass times |φ|, rounded off at 0.05 near φ = 0, and the field's pull, the body's source and its energy are all derivatives of that one function, so bodies, their pairs and the field keep one energy. A body lowers |φ| around itself and is drawn toward lower |φ|, so bodies gather in domain walls, where they are lightest. The coupling is the mass's slope times how the body's energy changes with its mass at fixed momentum and spin: under Relativity that is its lapse, and without it 1 − ½v² less a spin term, held at zero where it would turn negative (a Newtonian body past √2 c, a binding deeper than the rest mass), where the field lets go of the body. Each body's Yukawa range follows its mass, μ = μ₀√(m/m₀), and a pair takes the mean of its two. The field resets to the positive vacuum.
- **Dilaton**: a quadratic potential, coupled as −¼e^(gχ)F², so the electromagnetic coupling is αe^(−gχ). A charge's field energy is part of its mass, which becomes m + q²(e^(−gχ) − 1), floored smoothly at a hundredth of the base mass, and added to the Higgs's share when both are on. As with the Higgs, the pull, the source and the mass are derivatives of that one function: a charge raises χ around itself and is drawn toward larger χ, matter and antimatter alike. The forces between charges don't feel χ.

Neither field is damped. Apart from a quench and, under expansion, Hubble friction, both are conservative, so a disturbance rings on and spreads as ripples rather than settling; a fixed friction would single out the grid's rest frame and take energy the ledger can't see.

With Gravity on, the fields and the bodies share one energy. The bodies' rest mass, convolved by FFT with −1/√(r² + ℓ²), ℓ = 8 (a Plummer kernel standing in for a slab, with periodic boundaries), sets a metric ds² = −e^(2Φ)dt² + e^(−2Φ)dx², in which a cell of field holds ½e^(−4Φ)φ̇² + ½|∇φ|² + e^(−2Φ)V. The field moves as φ̈ = e^(4Φ)∇²φ − e^(2Φ)V′, so oscillations near a mass slow, and the bodies feel the derivative of that energy in Φ, 2e^(−4Φ)φ̇² − 2e^(−2Φ)V, convolved the same way. In a weak field it is ρ + 3p, the active mass of general relativity: the vacuum doesn't gravitate, and a domain wall's is negative, so walls push bodies off while the Higgs draws them in. The field's own pull on itself is left out, and on the torus the mean density has no potential.

A quench ramps the Higgs mass term through the transition over a quench time τ_Q, crossing it τ_Q after the start and finishing at 2τ_Q. Until then the Higgs is in a heat bath, a friction 2m_H in each cell's proper time and the fluctuations that balance it, which lets the domains settle as they form; the Measure tab books what the ramp and the bath take, and once the ramp ends the field keeps what it holds. The cosmos opens on one at τ_Q = 120; the Higgs's quench time sets τ_Q from 10 to 1000, and releasing it runs the quench again from the symmetric phase, in either world. The field freezes into ±v domains, and a slower quench leaves fewer walls, as a power of τ_Q (Kibble, 1976; Zurek, 1985): mean-field theory predicts a wall density ∝ τ_Q^(−1/4), and a measurement when the quench was built gave an exponent near 0.22.

## Expansion

Expansion belongs to the cosmos (the lab holds it off) and requires the torus: the periodic domain is the whole universe, a slab of comoving thickness 8 cut from flat 3D FRW. The Klein bottle and RP² aren't homogeneous, so a uniform background would pull on bodies there.

- **History.** a(t) follows matter (a ∝ t^(2/3), the default), de Sitter, radiation, ΛCDM (Ω_m = 0.3), or the Friedmann equation H² = (8π/3)ρ̄ + H_Λ². In the Friedmann case, ρ̄ is measured from bodies, quanta, radiation and the fields' slab energy, scaled between measurements as a⁻³, a⁻⁴ and, for the fields, a^(−3(1+w)) at the equation of state their pressure gives. The contents are dense in these units (G = 1, and the Higgs's vacuum value sits at the Planck scale), so that universe expands about as fast as its own gravity acts, 1/H being about two-thirds of the free-fall time: a Higgs on its false vacuum inflates it at H ≈ 0.36 m_H, and after the transition the walls, thinning as 1/a, dominate. Matter is the default because it slows. a stops at 1000.
- **Dynamics.** Positions stretch and peculiar momenta and photon energies fall as 1/a. The stretch is split symmetrically around substeps that run at the midpoint a, a Strang split once a step (H·dt ≤ 0.02). Bodies at rest keep their comoving places, and a bound pair feels only the tidal term (ä/a)d.
- **Signals.** World lines are recorded in comoving coordinates and conformal time, where light cones are straight. Maxwell's equations are conformally invariant, so the flat-space field there gives the physical field over a², with radiation dimmed by 1/(1 + z). That field keeps every regularization listed under Signal delay and sees one image of each source. The other laws act from present physical positions, without FRW corrections.
- **Fields** feel Hubble friction, and their sources thin as 1/a. A dilaton field frozen while H exceeds its mass starts oscillating once H drops below it, then dilutes like cold matter (misalignment).
- **Frames.** An expanding universe has no global inertial frames, so the non-lab frames turn off once a ≠ 1, and the spacetime view becomes a conformal diagram.
- **Ledger.** The Measure tab shows a, H, c/H, the event horizon and the Friedmann density, and it books the energy expansion takes as W. The booking is exact for kinetic and photon redshift and for Hubble friction. For the potentials it is first order and lags a readback, and pending radiation isn't redshifted.

## Frames

The view can be drawn for other observers: zero momentum, the selected particle, a boost at a chosen speed and direction, a frame co-rotating at a chosen rate, a constant acceleration, or free fall (the selected particle followed without a Lorentz transformation, so uniform gravity vanishes and tides remain). Worldline cuts every recorded world line with the observer's surface of simultaneity. In a boosted frame, moving rulers contract, lab-synchronized clocks disagree across the view, and a fast wheel seen in its own rest frame is round. The observer's present lags the lab's so that everything drawn has already been computed, and the Measure tab reports the lag. The View tab chooses the observer, and the figure bar's lab · observer switches between the lab and it. Frames are only a view: spawning and selection act in the lab, arrows and the field overlays stay lab-only, and a frame that is not a boost draws no world lines.

An accelerating observer keeps a constant proper acceleration α along a chosen direction. Its world line is a hyperbola about a corner 1/α behind it, every one of its slices passes through the corner, and tilted, its two horizons are drawn as hatched null planes; from above, the corner line marks where the horizon stands. Bodies fade with the frame's lapse αξ as they near the horizon, where their clocks freeze, and stay faint beyond it.

Seen, the figure bar's third choice, draws what the observer sees instead of what it measures. Every world line is cut by the observer's past light cone, so a body appears where it was when its light left, in its aberrated direction at the distance the light travelled. Each point of a body is seen as it was when its own light left: a fast body approaching head-on looks stretched by √((1 + v)/(1 − v)), one receding looks squeezed by the inverse, and one crossing is turned (Terrell, 1959; Penrose, 1959). History older than a body's first recorded sample is not extrapolated, so a body spawned now appears once its light arrives. Under the scene, the streak plate stacks the observer's one-dimensional sky over its proper time. Each source traces its seen direction; the trace's width reads its intensity, D⁴, and it is solid while the source approaches and dashed while it recedes.

The Measure tab gives the selected body's radar time and distance, (τ₁ + τ₂)/2 and (τ₂ − τ₁)/2, where the observer's light leaves at τ₁ and comes back at τ₂ (Bondi; Dolby and Gull, 2001). Radar needs the observer's future, so only observers whose world line is known in advance have it. For an inertial observer these are its Lorentz coordinates, and for the accelerating one, Rindler's.

On a torus the lab is a preferred frame: opposite edges are identified at equal lab time. A traveller circling a torus of length L at speed v sees its own images γL apart in its own frame, with clocks γvL apart. A twin circling at 0.8c meets the stay-at-home twin every lap, younger each time, without turning around (Barrow and Levin, 2001). On the Klein bottle and RP², frames draw only the primary image.

## Lensing

With Gravity on, the rulers are a backdrop behind the plane, seen through the bodies as a thin lens along the plane's normal. Each pixel shows the backdrop at β = θ − α(θ), with α summed over the bodies as point lenses, 4M𝒟/b. The distance factor 𝒟 = D_L·D_LS/D_S is set on the Laws tab's Backdrop, and a lone mass makes an Einstein ring of radius √(4M𝒟).

A backdrop star's images appear as arcs and rings. Its magnification, counted by inverse ray shooting, traces a microlensing light curve. For a single lens the curve follows (u² + 2)/(u√(u² + 4)) (Paczyński, 1986), averaged over the star's disk.

The lens is instantaneous and weak-field: no time delays, no moving-lens corrections, no strong-field images, and lab frame only. On a periodic domain each lens sits at its image nearest the view's centre. A thin lens casts no shadow, so each black hole gets an imposed capture disk of Schwarzschild's 3√3·M, ignoring spin and charge.

## Reading the figure

Each body is drawn in the ink of its charge's sign: sienna for positive, prussian for negative, graphite for neutral, with + or − on bodies large enough to carry it. Antimatter is hollow, and a black hole is a void inside its dashed ergosphere. The one red marks the selected body, its world line and past light cone, and the lens probe's star. A photon is a short wave packet whose wavelength shortens as its energy rises. Colour always comes paired with a pattern, so the figure survives grayscale.

World lines are always drawn, and seen from above they are the trails. Alt- or Shift-drag, W or the Spacetime button tilts the plane into time, at one scale for time and space so that light runs at 45°. World lines are beaded at a fixed interval of proper time, so a fast or deeply bound clock beads sparsely. Open circles mark births, deaths, mergers and kicks, and the selected body's past light cone opens below it. Lab and observer switch between the lab's coordinates and the observer's, eased through the boost for a moving observer.

The selected body's beads are its clock's ticks, and each one sends light: a ring growing at c in the plane and, tilted, a ray to every other world line it reaches. Each tick also has two nows on every other world line: its rest frame's, dashed, and its radar time's, solid. They coincide for a body in uniform motion. For the travelling twin, the rest frame's sweep across the home line during the turn, while radar's stay continuous, carrying home's time on at between 1/k and k times the traveller's, with k = √((1 + v)/(1 − v)).

A prescribed body follows a given world line: uniform motion, a hyperbola, a circle, an oscillation, or the twin's shuttle out and back. It sources every law and responds to none, and the Measure tab books the work done by whatever drives it. Its known future is drawn dashed above the present. Pressing on a body and dragging takes hold of it: the body follows the pointer under 0.75c and is thrown on release, and a shaken charge's field lines kink in bands that run outward at c.

The Fields overlay prints fields the way a textbook figure does:

- gravity's potential as contours, ticked downhill;
- the electric field as field lines, through the delayed field when Relativity is on, so an accelerating charge's lines kink where news of the acceleration has reached;
- the out-of-plane magnetic field as ⊙ and ⊗ on a lattice whose spacing halves with each tenfold rise in strength;
- Yukawa's potential as dotted contours.

Higgs and dilaton fields are hatched one way above zero and the other below, with domain walls drawn in. A key names each mark in the scene, a scale bar gives lengths in units of c = 1, and the caption names the world and gives what is happening in it, with live values.

## Worlds

The World tab opens one of two worlds, keys 1 and 2. Each opens already running, on a minimal scene the visitor takes over; choosing the world it already is runs its opening again, and Reset empties the scene and keeps the world, its laws and its domain.

- **Lab**: flat spacetime under every law but expansion, which it holds off, on a 64 × 64 torus. It opens on eight charges of ±0.17 at 0.5c to 0.8c gyrating in B_z = 1 and drifting across an electric field of 0.15 at E/B = 0.15c, with Coulomb, magnetism, Relativity and Radiation on. In spacetime they trace helices of opposite hand, leaning the same way, and shed synchrotron light, which cools their gyration over a minute or so on screen until only the drift is left.
- **Cosmos**: gravity and the Higgs on a 128 × 128 torus. It opens on the Higgs quench with no bodies at all; the Measure tab and the caption report the ordered fraction and the wall density, as the walls formed and now. Expansion is the cosmos's to switch on; its opening leaves it off.

## Energy and what the drift means

The Measure tab sums rest mass and kinetic, spin, potential, field and radiated energy. Without Relativity each potential term is T + V. Under it, charges book the Darwin energy, Yukawa its Hamiltonian, and gravity its Hamiltonian, each body's energy in the others' metric plus the pairs' velocity terms (with Yukawa, on the dressed masses). Radiated energy counts the pools and their reserves, energy not yet emitted (under Relativity the delayed fields' work beyond the equal-time forces among it), and escaped radiation.

So the drift is not just numerical error. Newtonian gravity, Coulomb and near-zone gravity, summed pairwise, conserve energy to integrator error, apart from tidal dissipation. Otherwise the drift also carries terms that aren't booked:

- a new body's pull while its light crosses the others, which acts one way;
- a crowd frozen past the metric's floor, whose momenta keep growing at almost no cost in energy, and the captures there, which lose a little energy that no radiation carries;
- the Liénard–Wiechert softening's mismatch with the Darwin energy inside contact;
- spin energy that tidal torques add or remove, which a crowd of overlapping bodies makes large;
- a Newtonian merge's magnetic and gravitomagnetic dipole bonds with the other bodies;
- the expansion ledger's first-order, lagging terms;
- the Barnes–Hut approximation.

## Topology, scope and technical details

The domain has a fixed size, 64 × 64 in the lab and 128 × 128 in the cosmos, and the window is a camera onto it. Its edges are open, a wall, or glued into a torus, Klein bottle or RP², each drawn as its identification diagram on the World tab; Klein and RP² crossings mirror velocity, spin and spoke. Forces use minimum-image displacements.

Worldline is for seeing effects one or a few at a time. Its analytic checks run against the same GPU code, in their own regimes, in the repository's `tests/physics-validation.html`. Several gravities coexist without defining one spacetime: the bodies' near-zone metric, the fields' metric, the thin lens and FRW. Their combinations are not certified, and nothing inside contact is.

WebGPU runs and draws everything. There is no CPU fallback, and browsers without WebGPU see a notice. Forces are summed pairwise, or, once a scene on an open domain passes 1536 bodies, through a Barnes–Hut quadtree that the GPU builds every substep from sorted Morton codes, so the same positions always give the same tree. The choice is automatic and seamless: the tree's opening angle starts at 0.1, where its forces differ from the pairwise sum by about 0.01%, and grows with the count to 0.5 at 4096 bodies; it stays on until the count falls under 1152; under Relativity it sums the near zone of established neutral bodies and leaves charges and newer bodies pairwise; periodic domains always sum every pair; and the Measure tab says which method is in use. The world-line store grows with the number of bodies. Saves record the domain, each body's proper time and spoke angle, the laws and the parameters, but not fields, quanta or world lines. A lost GPU device is recreated and restored from the latest auto-save, and all state stays in the browser.

## Accessibility

Worldline has keyboard shortcuts, light and dark themes, labelled controls, and numerical readouts for conserved quantities and the selected particle. Under a reduced-motion preference the opening scene starts paused and already tilted, and anyone can pause, single-step or reset to an empty scene.
