# Worldline roadmap

What's next, in order. The physics each step aims at is in `docs/MODEL.md` (Aims for new work).
Until 2026-12-30 the spine was a list of figures, each shipped when its measured number met its
prediction. a9 then chose a sandbox (step 2.5): no figures or presets, since each is tuning and
upkeep for as long as the model changes, and the visitor's own input is the point. The figures'
predictions live on in the oracles; what they measured on screen returns with 3.0's instruments.

## Next: the model (2.5)

Steps 1, 2 and 2.5 came first and landed 2026-12-30; step 3's forks were settled the same day,
which fixes most of step 4. Steps 5 and 6 get talked through before they're built, and the site
deploys once step 6 lands (a9, 2026-12-31). The covariance meter that was step 7, two runs a boost
apart compared event by event, went the same day, a9 finding it unnecessary; step 7 became
Yukawa's delayed field, derived before it was built, and landed 2027-01-01.

1. **A step schedule from the state** landed 2026-12-30 (MODEL.md, The step): steps of STEP_GRID·2^s
   from the bodies' rates and the fields' grid, and when the budget runs out time slows and the
   caption says so. Left over: the rate reaches the host a frame or two late, and the Friedmann
   densities keep the ledger's frame cadence. Bitwise reproducibility isn't a goal (a9, 2026-10-27:
   it served replay, which was set aside).
2. **The history's reader as one timelike curve** landed 2026-12-30 (MODEL.md, Signal delay):
   samples centred on their substeps carry what the integrator did, and every reader, sight
   included, takes one curve between them, held under c. Impulses inside a substep are spread over
   it rather than breaking the line; only merges break it. An impulse with its own radiation
   model (a hard bounce's bremsstrahlung) would want a resolved duration or a break of its own.

2.5. **Two worlds, no figures** landed 2026-12-30. The list of figures, the presets and the
   caption's knobs are gone. The World tab comes first and opens with the two worlds (keys 1 and
   2), each a minimal opening already running: the **lab**, flat spacetime under every law but
   expansion, which it holds off, opening on charges gyrating in crossed fields; and the
   **cosmos**, gravity and the Higgs on a torus, opening on the field cooling through its
   transition, with expansion its own to switch on but off in the opening, having been finicky.
   The former Figure tab, now only the observer and the layers, is **View**. The caption leads
   with the world's name; the quench's τ_Q, once a knob, is a scale in the Higgs section that
   runs the quench again on release. What the figures read out (the twin's two ages, Rindler's
   ruler against radar, aberration's k, the jet's apparent speed) stays vestigial until 3.0's
   instruments; their checks stay in the oracles, and their scenes live on as the tools'
   (`tools/scenes.mjs`). No embed ever shipped; when one is wanted, it takes a save. Step 4's
   retune now costs two openings rather than nine figures.

3. **The regimes, settled 2026-12-30** (a9; MODEL.md, Aims 2):
   - **Gravity, Yukawa and the dipoles are near-zone post-Newtonian:** Bažański's Lagrangian (EIH,
     Darwin and the mixed gravity–charge terms) and scalar Breit, at equal times from present
     positions. This is signal delay expanded, not dropped: in the near zone the delayed field's
     time-symmetric part expands to EIH and its time-odd part is the 2.5PN reaction (step 5).
     Done right, delay barely shows in smooth motion, since the delayed force aims at the source's
     extrapolated present position (Carlip 2000); it shows at kinks and in the wave zone. The
     alternative was gravity's own Liénard–Wiechert field, h̄^μν = 4m u^μu^ν/(u·R): linear, so the
     G² terms stay instantaneous anyway, and summed pairwise it keeps the mutual half of the O(v³)
     cancellation and drops the self-field half, leaving a spurious 1.5PN force.
   - **Electromagnetism stays Liénard–Wiechert** in place of Bažański's Darwin sector, which it
     matches through 1PN; it is the one sector where the light cone is exact.
   - **1PN, Magnetic and Gravitomagnetic fold into Relativity** (a9, who wants as few switches as
     the model allows). Without 1PN, Relativity would be exact kinetics under instantaneous
     Newtonian gravity, consistent at no order past Newton's; magnetism and gravitomagnetism are
     what Coulomb and Newton become in motion, half of Liénard–Wiechert and of EIH (whose v₁·v₂
     sector rides on Bg), and in the Newtonian regime their velocity forces sit at an order whose
     kinetics it lacks. So the Newtonian regime is Newton, Coulomb and Yukawa at rest-frame order,
     and everything velocity-dependent comes with Relativity. The external B_z acts in both, as it
     already does without Magnetic.
   - **The causal gate covers creation and removal.** An edit as a break of its own (outside its
     cone the body acts from its pre-edit curve, as a removed body acts until its last light
     passes) waits for 3.0's acts.
   - **Underived combinations stay open to experiment,** each with an info tip naming the terms it
     lacks (the Higgs under Relativity, since EIH assumes fixed masses; the post-Newtonian terms
     near holes and inside the softening length, the last unstable), and no locks.
   - **Holes:** first look for a pseudo-potential built for relativistic kinetics; if none fits,
     keep relativistic kinetics and state the radii (4.732M, 7.212M). A lead (speculative): a test
     body's exact Lagrangian about one hole, −m√(A(r) − B(r)v²), is relativistic kinetics with
     coefficients set by position, exact for one hole and the 1PN metric where weak; how it
     superposes over several holes is the question. Answered by part 2's resummed Lagrangian
     (DERIVATIONS §4), which a9 adopted on 2026-12-30 for part 4.
   - **The axion becomes a dilaton.** In the plane E·B ≡ 0, so an axion has nothing to couple to;
     what runs is a coupling to F², sourced by q². It loses the Peccei–Quinn channel and gets no
     pair coupling; misalignment and superradiance need only a light scalar, so they stay.
   - **The Higgs sets Yukawa's range:** μ ∝ √|φ|, from Gell-Mann–Oakes–Renner (m_π² ∝ the quark
     masses ∝ the vev).
4. **Conservative gravity, the kernels and the Higgs action**, energies and momenta in the same
   change, in this order (a9, 2026-12-30), each part a commit with its oracle:
   1. **Renames and folds.** The axion becomes the dilaton, without the Peccei–Quinn channel. The
      pools' collective name, "bosons", took in the leptons, which are fermions, so they become
      **quanta** (a field's quanta, as against the bodies) in visitor text, docs and code.
      Magnetic, Gravitomagnetic and Spin–orbit fold into Relativity. 1PN's own fold waits for
      part 4: over delayed gravity it would switch EIH's double count on by default (Aims 6).
      *Landed 2026-12-30.* The three sectors are derived from the laws (`relativitySectors()` in
      `physics-contract.js`); the shaders still read their bits, and the Newtonian Biot–Savart
      branches they guard became unreachable, left for parts 3–4 to rewrite. The dilaton's
      per-body buffer is one f32 (χ² at a hole, superradiance's only reader). The magnetism and
      clock-effect oracles moved under Relativity (0.002% and 2.0%; the clock's 2% is the same
      start-up eccentricity the Newtonian case showed at −1.4%).
   2. **Research and derivation for everything after,** written into `docs/DERIVATIONS.md` (its
      printed inputs since in `docs/LITERATURE.md`), checked independently before any code, and
      moved into MODEL.md as each part lands:
      - the N-body Bažański terms from the literature, reducing to the shaders' two-body force; the
        oracle is Majumdar–Papapetrou, under which any static arrangement of extremal bodies
        (q = m) feels no force, exactly in GR and so at 1PN with every three-body term;
      - the softened Lagrangian: the compact kernel applied to the Lagrangian, so the radial and
        tensor kernels of the velocity-dependent terms follow from it rather than being chosen
        force by force;
      - the gate's rules: how a young body enters the sums (pairwise until its light has crossed
        the domain, for the tree), and what a removed body acts from until its last light passes;
      - the tree's aggregates for EIH at monopole order (Σm, Σmv, Σmvv, ΣmΦ, Σma);
      - the Higgs action: mass from φ, Yukawa's μ ∝ √|φ| with a symmetric rule for a pair (the
        geometric mean of the two bodies' μ, say), and the pair energy's ∂V/∂φ fed back to the
        field as a source, without which the ledger leaks;
      - the dilaton's action, its force g·q²∇χ, its source and its energy one function's
        derivatives;
      - the holes' pseudo-potential search (step 3);
      - each later part's oracle.

      *Written 2026-12-30*, with its check scripts in `docs/derivations/`, and checked
      independently by Gemini, whose corrections are folded in. What it changes downstream:
      - Part 3: the velocity terms take K and −rK′, since boost consistency needs W′ = rK, so they
        are point-like beyond contact with no second kernel. Liénard–Wiechert softens by the
        enclosed fraction at the invariant distance u·R, which also removes the time-odd fault for
        smooth motion.
      - Part 4: a resummed Lagrangian treats each body as a test body in isotropic
        Reissner–Nordström, set by the others' Φ and Ψ. It equals EIH and Bażański at 1PN, is
        exact for a test body about one hole and for extremal bodies at rest to all orders, and is
        closer to GR than EIH at 2PN at every mass ratio, though only near-exact for unequal
        masses. a9 chose it for part 4 (2026-12-30), so part 8 shrinks to a capture rule at the
        photon sphere. New oracle: the rotating equal-mass triangle, ω² = (M/a³)[1 − (73/24)M/a].
      - Part 6: the Higgs's force and source both flip sign, so bodies are drawn into domain walls.
        The source gains sign(φ), since bodies now repel in a φ = −1 domain, and the force gains
        1/γ. Yukawa's pair μ is the arithmetic mean, the trapezoid of the WKB exponent.
      - Part 7: the dilaton's self-energy is rest mass, so the mass becomes one function of both
        fields.
   3. **The compact kernel,** exactly 1/r beyond contact, h_ij = R_i + R_j (the GADGET cubic
      spline), with the velocity-dependent terms' kernels from part 2.
      - Landed 2026-12-30. Every pair law, the ledger, the clocks, the heatmap and the effective
        potential read one kernel (`shared-kernel.wgsl`, `src/kernel.js`), and Plummer's ε is
        gone. Contact at h ≈ 2 rather than ε = 8 exposed three faults that the soft forces had
        hidden, each fixed with the kernel: the step's acceleration term asks nothing at a core's
        centre, so the rate gains the local dynamical frequency √(Σ|k|g3/m), read ahead by the
        readback's lag; a kick of F·dt moved the velocity's half-step offset at every change of
        step, so the kick spans (dt₋ + dt)/2; and the ledger read velocities half a kick behind.
        The tidal torque, stiff in a core, became linearly implicit. Oracle: GPU = kernel.js inside
        and outside contact, and T + V through two passes on the automatic step.
      - Open: the tidal torque has no orbital reaction (MODEL.md, Forces), and acting at contact it
        pumps spin in a crowd; an equal and opposite torque on the orbit makes it tidal friction,
        conserving L and dissipating K(ω − Ω)². A dense crowd within contact now runs near 1/256
        substeps, and at 60 Hz the substep budget never grows (it grows on frames under 1/70 s).
   4. **Near-zone gravity.** Gravity, Yukawa and the dipoles from present positions, gated at
      creation and removal; the toy aberration factor goes, and with it 1PN's double count, so 1PN
      folds into Relativity here (bits, saves, strings and the LAWS row). The force is the resummed
      Lagrangian of DERIVATIONS §4 (a9, 2026-12-30), whose 1PN truncation is N-body EIH (Landau and
      Lifshitz, eq. 106.17) with Bažański's mixed terms. Each body's term carries its single-body
      sector, the G² and mixed statics included, through per-body Φ and Ψ in one extra pass. The pair
      velocity terms ride beside it, taking the combined theory's leading accelerations in their
      order reduction, and the kinetic momentum is the stored state. The ledger books the
      Lagrangian's own energy and momentum, whose 1PN momentum Σm_a v_a(1 + ½v_a² − ½Σ_b m_b/r_ab) −
      ½Σ_{a≠b}(m_a m_b/r_ab)(n_ab·v_a)n_ab absorbs the static pair's F₁ + F₂ = m₁m₂(m₁ − m₂)/r³
      exactly (checked by hand, 2026-12-30), as Darwin's field momentum already does for charges.
      The eccentric-binary oracle for the booked EIH energy returns here: it had run EIH under
      Newtonian kinetics, a path the laws never reached, and after part 1 EIH runs only over
      delayed gravity, where its energy can't hold (it measured 0.94 of T + V's swing).
      - Landed 2026-12-30, as a Hamiltonian rather than the Lagrangian with order reduction,
        which left the ledger 14% off at a periapsis with M/r = 0.1 (MODEL.md, Forces;
        DERIVATIONS §4, As built). w is the canonical momentum per mass; the pairs read each body's
        velocity in the metric; Φ, Ψ and the pairs' D are summed before the force and again at the
        drift's midpoint (`potentials.wgsl`); the ledger books H, with Σ m w the whole momentum.
        S and N have a C¹ floor past the isotropic horizon. Paczyński–Wiita, the 1PN switch, its
        velocity-Verlet correction and the toy aberration factor are gone, and the reference page's
        1PN entry became near-zone gravity under Relativity's.
      - Oracles: GPU = `src/metric.js` in the weak field and past the floor (2·10⁻⁶ in the force);
        Majumdar–Papapetrou static to 10⁻⁷; the rotating triangle rigid to 0.28% at the 1PN ω and
        breathing 10.3% at Newton's; the eccentric binary at r_a = 24 holding E to 0.023% and
        Σ m w to 10⁻⁵; a plunge to r = 0.49 holding 3.7% of the binding, where the flat reading
        lost 15%. `tests/metric.test.mjs` checks the CPU copy against finite differences of H.
      - Cost at 1400 bodies, gravity and Relativity on the M5 Max: the potentials 0.69 ms (0.32
        without the weights pass), the midpoint 0.31, the pair force 1.17, the frame's GPU span
        2.16 ms.
      - Then (2026-12-31): a9 chose capture at the floor over leaving it or saturating Φ. A
        capture closes H over every body (`capture.wgsl`), and checking it on crowds found two
        faults in part 4: bodies sharing a deep well repelled, the pair coefficient turning past
        Φ̄ ≈ 0.83, which a per-pair χ corrects to GR's shell value (DERIVATIONS §4, The shared
        well); and the force predicted w by Newton's acceleration, which made the step first order
        deep in a well, now predicted by the last kick's. Oracle: a light body falling through one
        of mass 5 is captured with E within 1% of the binding and Σ m w to 4·10⁻⁴. The compact
        crowd that ran away now holds; crowds sharing one deep well can't close a merge and stay
        frozen (MODEL.md, Known faults).
      - Open: frozen crowds; the step's asymmetry deep in a well; the gate's one-way work isn't
        metered yet; a spawn stores the flat γv as w.
   5. **Barnes–Hut for gravity under Relativity,** so only charges pay the pairwise light-cone
      cost.
      - Landed 2026-12-31 (MODEL.md, Forces: Summation; DERIVATIONS §3, As built). A tree source
        is alive, neutral where Coulomb acts and established, its creation's light past the whole
        domain, so the tree needs neither a gate nor a world line; charges, new bodies and removed
        ones sum pairwise from a list beside it. Each group of 32 sorted bodies keeps one list a
        substep, and the nodes' aggregates (mass, charge, Σm u, spin, μ, λ, κ, mean Φ and Ψ, the
        largest radius) are re-summed at each pass that reads new state. Open domains only.
      - Oracle: 1500 spinning, moving bodies under gravity, Coulomb and Yukawa, a tenth charged
        and a twenty-third new, at θ = 0.5: the force 0.023% rms from pairwise, Φ 0.12%, the split
        exact, reruns bit-identical. A sparse disk of 2000 over 120 time units drifts 0.60% of its
        binding pairwise and 0.61% through the tree.
      - Cost (M5 Max, ms a substep, gravity and Relativity, neutral): 0.65 against 0.58 pairwise
        at 1536, 0.64 against 0.71 at 1792, 0.66 against 0.86 at 2048, 0.87 against 2.34 at 4000.
        One threshold serves both trees. With every body charged the tree costs 6% for nothing.
      - Found on the way: the frame-drag torque, 2J_s(ω_s − ω_o)g3, had no action and ran away
        between counter-rotating neighbours inside contact (a sparse disk of 2000 reached
        infinities by t = 8, pairwise as through the tree). With every spin along z no
        conservative torque changes a spin, so it went; the Lense–Thirring precession of spokes
        stays (MODEL.md, Gravitomagnetism).
      - Open: periodic domains, where the walk has to open every node past half the domain.
   6. **The Higgs action,** its force the derivative of the discrete energy, with Yukawa's μ set
      from the local φ.
      - Landed 2026-12-31 (MODEL.md, Scalar fields; DERIVATIONS §5–6, As built). The charge is
        m′(φ)·∂E/∂m at fixed p and J, the body's own share (1 − ½w² − (5/6)k s², or the lapse
        + ½Φ under Relativity) plus each pair's ∂V/∂m from the pair pass; the force is −c∇φ on
        the deposit's own stencil; the source −c sits at the drift's midpoint and is deposited
        before the first half-kick and after the drift; the mass is m(φ) after the field step.
        Bodies are drawn into domain walls. Yukawa's μ follows each mass, the pair the mean. The
        rate limit, the thermal deposit, the Higgs's clamp at |φ| ≤ 2 and the `MIN_MASS` floor
        went; the mass function's tip is rounded; the fields' viscosity goes off with damping (both
        went 2027-01-01, step 8).
      - Found on the way: each of those had broken the ledger on its own (the viscosity bled a
        dip at rest; the end-of-drift source pulled a moving body on; the kink at the floor
        pumped a heavy body sitting on it; the clamp lifted light bodies for free), and a spawn
        into a coarsely stepped scene ran its first frames at the old level, so a spawn now
        makes the step's rate unknown until the next readback. Charges past ∂E/∂m < 0 are held
        at zero: allowing the body's own share to reverse took a cosmos crowd to NaN.
      - Oracles: from the vacuum, a Yukawa orbit radiating into the field, an opposite-charge pass
        through contact and six spinning bodies under Relativity hold E to 0.08%, 0.01% and 0.03%
        of the field's swing at fixed steps; a uniform φ sets each mass and Yukawa's range to
        3·10⁻⁴ and 5·10⁻⁵.
      - Cost: 300 bodies dropped into the cosmos's walls run near 1/256 substeps against 1/64
        before (bodies in walls are light and fast), at 9–16 time units a second against 15; the
        cosmos opens without bodies, so its opening is unchanged.
      - Open (MODEL.md, Known faults): a contact pass is first order; a mass that moves past
        ∂E/∂m < 0 is unpaid; scalar Breit's φ-derivatives (Yukawa with gravity under
        Relativity) and the pion's mass aren't derived.
      - The couplings it left (2026-12-31, DERIVATIONS §5 and §7):
        - Field gravity from one energy, h = ½e^{4Φ}π² + ½|∇φ|² + e^{−2Φ}V in the bodies' Φ: the
          bodies feel Φ_F = G * (2e^{−4Φ}φ̇² − 2e^{−2Φ}V), ρ + 3p where the source was ρ, so walls
          push bodies off; the field's φ̇ is carried at fixed π; Φ_F at a body joins ∂E/∂m. The
          field's self-gravity went (its linear form turns over at Φ = ¼, past the cosmos's
          0.5). Ĝ drops k = 0 everywhere, and a world without bodies writes the grid's uniforms:
          the cosmos had run its field gravity at Φ ≡ 0, and with a body at Φ ≈ −30.
        - Under Relativity with gravity, every term of the booked energy's ∂E/∂m (the shared
          well's mass factor and background, the velocity terms, Coulomb, Darwin, the dipoles,
          contact): the old slope was 15–60% off in a shared well.
        - A merge takes its baseMass from φ where it lands.
        - Oracles: field gravity closes to 0.055% of its coupling's swing (ρ fails at 3.1%); the
          Higgs closure's gravity run 0.084%; the slopes match finite differences of the booked
          energy to 6·10⁻¹⁰ on the CPU and the CPU to 1.7·10⁻⁶ on the GPU; a merge's
          baseMass·ratio(φ) is its mass to 2·10⁻⁷.
        - Yukawa under Relativity as a Hamiltonian (DERIVATIONS §9): at the old g = 14 Yukawa was
          strong in ordinary use, and scalar Breit's Lagrangian has no Legendre transform past
          Y = ⅔. a9 then dropped g to 1 (2026-12-31), where a unit pair reaches Y ≈ 1.3 overlapping. The
          static energy stays pairwise; the inertia is dressed, M = mF(Y), Chen–Tu–Wang's test
          body below Y = ½ and C¹ past it; the velocity terms ride on charges gated by Yv, so the
          drift stays under c. Without gravity it runs (`src/yukawa.js` the CPU copy; the weights
          pass gives Λ and Λv; the near tree carries ΣΛ, ΣΛv and Σν v; the Higgs's charge is its
          ∂H/∂m). Oracles: the GPU's force, Λ, drift and ∂H/∂m are the CPU's to 6·10⁻⁶, pairwise
          and through the tree; 1500 dressed bodies through the near tree within 0.05% of
          pairwise; an eccentric binary holds H to 3·10⁻³% of its peak |V| at 8 substeps a unit,
          second order (Breit's swing was 0.35% at any step).
        - With gravity, in two layers (2026-12-31, §9 As built; `src/near.js` the CPU copy).
          First, gravity reads M: Φ from M, a dress pass before it and a ζ pass after the
          weights, and scalar Breit goes. Then the massive scalar's gravitating μ²φ² (§9, The
          scalar's mass term): the clouds Z beside Y, gravity's charge M^g = mF(Y + ½Z), and each
          pair's remainder and spread, so a bound pair gravitates as its energy. Without the term
          it pulls as if μr|V| heavier; with it, −0.003 μr|V|. Its pass form carries three choices
          past O(Gg). Oracles: the GPU matches `near.js` to 2·10⁻⁵ past the floor, the binary
          with gravity is second order, a test body advances −16.6° an orbit, and the tree is
          within 0.5% of pairwise. It costs 8–20% of a substep at 1800 bodies. Capture prices the
          Yukawa binding, the dressing and the clouds since part 8; ordinary merges still don't.
   7. **The dilaton's action.** Landed 2026-12-31 on the exponential coupling −¼e^{gχ}F² (a9's
      choice): a charge's field energy q²(e^{−gχ} − 1) joins the Higgs's mass function, floored
      at 0.01·baseMass, and force, source and mass are its derivatives, as part 6's are; the clamp
      and the gradient grids went, and a charge-changing event rebases baseMass. It turned up the
      pairs' ∂V/∂m gated on the Higgs alone. Oracles: the mass in uniform fields to 0.02%, and the
      closure within 0.5% of the swing with contact, the Higgs and Relativity (DERIVATIONS §8).
   8. **Holes.** Landed 2026-12-31 on a9's choices: a hole's radius is its isotropic
      Reissner–Nordström photon sphere, 1.866M uncharged down to M at extremal charge, spin left
      to gravitomagnetism, superradiance and Hawking; under Relativity with Gravity two holes in
      contact are captured through the floor's global closure, at the pair's centre of rest mass;
      and the closure prices Yukawa (every body's dressing, first order through its Λ, Λv, Λ_Z),
      so capture runs under Yukawa too. Balancing it against the ledger at contact turned up what
      the floor's frozen bodies had hidden: the ledger's synced w, the pair's potentials where
      the drift (with its 𝒟) left them, Coulomb's q q K and Darwin's term, and under strong
      Yukawa the well's background and ζ's weights. Oracles: across a capture the ledger holds to
      0.009% of the binding with one charge or two and 0.04% under Yukawa, Σ m w to 5·10⁻⁷
      (DERIVATIONS §4, Capture at the photon sphere, as built). Open: ordinary merges keep the
      rest masses and the momentum, and close no energy (MODEL.md, Known faults).
   9. **Tips and the retune.** Landed 2026-12-31. Each law's info tip names its regime and what
      isn't derived with it (the dilaton's pair coupling, Yukawa's range reading the charge's field
      energy, the pion's mass under the Higgs, the flat forces and Yukawa's dressing under
      expansion, the delayed fields' reaction on the Coulomb ledger, gravity between quanta), and
      the reference pages lost Yukawa's g², which was g all along. The retune found the lab's
      synchrotron light never came: Larmor read only the force pass's total, and the gyration is
      the Boris rotation's. Its reaction now takes the whole Lorentz force with Landau–Lifshitz's
      uniform-field terms and γ², so a gyrating charge radiates Liénard's power (oracle, 2·10⁻⁶),
      and the lab opens at ±0.17 in B_z = 1, where the light cools the gyration over a minute on
      screen. The cosmos, a bodiless quench, needed nothing.
5. **Radiation and the ledger's columns, each certified independently** (talked through with a9
   2026-12-31), landed 2026-12-31 but for gravitational radiation, which a9 left out for now. Every
   formula taken from print is checked against its live source into LITERATURE.md.
   - **The electromagnetic self-force** landed with step 4 part 9: Landau–Lifshitz's reduced
     reaction on the whole Lorentz force, Liénard's power to 2·10⁻⁶. Field gradients along the path
     still enter only through the pair forces' static jerk.
   - **Gravitational radiation** (left out for now, a9 2026-12-31), the sink off since the
     quadrupole toy went: open between the
     2.5PN term on bound, isolated pairs (a smooth isolation weight from a third body's tidal pull
     against the pair's own, so a crowd and the rotating equilateral triple, whose quadrupole is
     constant, radiate nothing) and Burke–Thorne's potential on each compact cluster's quadrupole.
     Its work is a column of its own, certified against Peters' da/dt for a circular binary, with
     the Schott term inside an orbit. In these units two unit masses 10 apart inspiral in about
     100.
   - **The delayed fields' column** (a9, 2026-12-30 and 2026-12-31): under Relativity a photon a
     charge radiated passes through other charges (a free bit in the photon's flags marks it),
     since its emitter's 1/R field has already acted on them, and the work Liénard–Wiechert does
     beyond Darwin's equal-time force is its own column. It carries the coherent cross terms, the
     2·(2/3)q_a q_b a_a·a_b that the charges' own Larmor emission leaves out, and the ledger's gap
     for charges in fast relative motion (step 4 part 7), and is certified on a compact
     oscillating dipole: photons and column together radiate (2/3)|Σ q a|² (landed: on the exact
     rotating dipole, photons 0.8% and column 2%; DERIVATIONS §11). Neutral bodies, holes
     and every other photon (Hawking, merges, annihilation) absorb as now, and so does everything
     without Relativity, where no 1/R field acts. Pions and leptons stay as they are: nothing else
     carries Yukawa's radiation or the charge that discharge and evaporation shed.
   - **Merges close their energy** (a9, 2026-12-31): under Relativity with Gravity every merge
     takes capture's closure (`capture.wgsl`), not only holes in contact; what a merge can't keep,
     the kinetic energy a Newtonian merge loses and the spare energy capture now books as lost,
     leaves the merged body as a flash of photons. Landed with every merge under Relativity in
     capture, Gravity or not, and Newtonian merges closed in `collision.wgsl`: 0.001–0.07% of the
     pair's kinetic energy across a merge; the wave packets into the fields are gone.
   - **Discharge bounded by the area theorem:** a hole pays each lepton's whole energy, at most
     eΦ_H, so Schwinger discharge and extremal shedding stop creating the leptons' kinetic energy
     (paying it unbounded once made the discharge run away). Landed: the mass drop is eΦ_H to
     3·10⁻⁶ and both close E, P and q to 4·10⁻⁴ of what they shed.
   - The pions' power certified against (1/3)gF² (to 10⁻⁷, in the rest frame under Relativity; the
     per-body sum leaves out the coherent cancellation, MODEL.md's known faults); a charge ledger (bodies, leptons, culled
     charge); momentum drift as a vector; angular momentum shown only on open and walled domains.
6. **The pools' booked reservoir** (a9, 2026-12-31, over deferring events): a product that finds
   its pool full goes to a reservoir, booked in the ledger with its energy, momentum and charge,
   and enters the pool as room appears, advanced along its path for the time it waited (a photon
   along its light cone), so a decay or annihilation always consumes its parents and nothing it
   makes is lost. The reservoir's records are bounded too, past which it keeps totals alone. The
   per-body accumulators (Larmor, Yukawa's pions, Hawking) stay: they quantize emission rather
   than wait for room. Its oracle fills each pool with live quanta and fires every event. Landed
   2026-12-31.
7. **Yukawa's delayed field** (a9, 2026-12-31, the derivation first: DERIVATIONS §12, which Gemini
   read the same day; then its choice (b), for Yukawa and the charges both). This does for Yukawa
   what §11's fields do for charges. The forces stay H's. Each body's own reaction is what its
   pions carry: the massless local term plus the tail over its own past, renormalized by ½g m²μ,
   gapped with no frequency read and driven by whatever accelerates the body. The partners'
   delayed fields add their work to each body's accumulator rather than a column, so the pool
   holds the coherent rate, not the bodies' own (33 times it for a slow tight binary).
   - **The charges' half** landed first: the delayed fields' work beyond Darwin's goes into each
     charge's light, and debts settle to the nearest creditor.
   - **Yukawa's** landed 2027-01-01 (`yukawa-react.wgsl`, DERIVATIONS §12, As built). The own
     reaction reads a coarse history of 256 samples at 1, with each tail sum taken less uniform
     motion's. The cloud's inertia and the reaction's force ride in the kick. Each body's nearest
     four partners within 2/μ act by their full delayed fields less the near zone, the rest at
     dipole order, so a pair's quadrupole keeps its coherence. Prescribed circles radiate the exact
     own rate above, near and below the gap to 10⁻³ of the massless rate, and pairs their exact
     coherent rates (0.354 against 0.354, where dipole order gave 0.144); uniform motion feels
     nothing; a body pushed slowly keeps its inertia and radiates nothing; a bound pair closes to
     0.2% of what it radiates. The driven acceleration is read on the flat trajectory the drift
     moves, since under Yukawa's dressing the force over the mass was 15% short and halved a free
     pair's rate. A merged body's pending energy now passes to the body that took it in, which the
     charges' half needed too. The step at 1024 bodies goes from 0.65 ms to 1.78 with it.
   - **Left:** pions passing through bodies in their emitter's range, as Larmor light passes
     through charges, and the 2% a free pair's rate sits above the same pair on prescribed
     circles.
8. **The fields under expansion, and conservative** (a9, 2027-01-01, after expansion read as too
   fast). Friedmann with G = 1 and a Planckian vev runs at the contents' free-fall rate, so the
   default history became matter-dominated, a(t) from H₀ = 0.01, and the closure dilutes the
   fields by the pressure the stats measure (w from word 30), not as matter. The Damping toggle
   went with its viscosity: the fields are conservative, and the quench is open, friction and
   bath, only while it ramps, its work booked (word 103). Measured on the cosmos's quench before
   the choice, to t = 480: damping on left walls at 0.019 with E falling 1152 → 161 unbooked;
   no damping or bath let the walls annihilate within ~100 units; the bath through 2τ_Q, then
   nothing, left two walls wrapping the torus, ripples, and E constant after the ramp. The books
   close to 0.1% of what the quench takes, in a body's well where a booking without the metric
   misses by 3%.

## Then: the causal sandbox (3.0)

The live run is the experiment (a9, 2026-10-27): no record, checkpoints or replay, since provenance
distracted from the live model.

- **Picking:** any event or point on a world line, its past and future cones live, and for a pair
  the interval s², Δt and Δx in both coordinates, each line's proper time between them, labels
  (A, B, …) with a pattern beside the accent.
- **The event log:** births, deaths, merges, emissions and absorptions with the four-momentum that
  changed hands, named by (slot, generation), so the plate draws logged events instead of scanning
  samples, and the streak plate shows real light (an observer body's absorptions).
- **Every act is an event** (spawn, delete, edit, a grip's start and end), its future cone drawn
  spreading at c; near-zone gravity waits for a spawn's or a deletion's (the gate), and for an
  edit's only if edits become breaks of their own (step 3), and the key says which.
- **Acting:** editing the selection; composing an orbit, binary, ring or thermal cloud
  (Maxwell–Jüttner in the Measure tab); running backwards (Loschmidt), which retraces until chaos and
  departs at radiation order.
- **Fields in spacetime:** a ring of field snapshots so the Higgs's walls sweep out world-sheets.
- Scenes the verbs should reach: Bell's ships and the rigid ruler, the slingshot twin,
  Maxwell–Jüttner, and the four figures' readouts that went vestigial in 2.5.

## Later: other spacetimes (3.x)

- **A cosmic string:** a wedge of 8πμ removed and its faces sewn by the holonomy, test bodies and
  light straight in the cut chart, a source behind it seen twice; static first, then moving, then
  Gott's pair as a geometric path explorer (closed timelike curves admit no Cauchy evolution).
- **Black holes as a metric:** Schwarzschild, then equatorial Kerr, for test bodies, light and
  clocks, with the embedding diagram.
- **FRW, measured:** redshift of ticks' light between comoving bodies, horizons, bound against
  expanding systems.
- **Gravitational waves** read at a ring of test masses.
- **Fields carrying energy:** a prescribed charge's pulse, its flux measured over a closed surface
  and balanced against the agent's work.
- Separate projects: varying-α electromagnetism, self-consistent slab gravity, 2PN if an oracle asks.

## Questions for the sandbox to reach

What were figures to add are now questions the instruments and verbs should make reachable from a
scene the visitor builds: the kink's band fronts at c (after step 2) · synchrotron · the antenna
(two charges' coherent pattern) · Peters' da/dt beside a binary's measured decay (step 5) ·
perihelion, 6πM/p under Relativity (step 4) · near a hole · walls and matter · a fast disk, seen (Terrell)
· the Hubble flow · a cosmic string · Gott's pair. Still open: one laboratory with its laws
disclosed in stages, and how little each world's opening holds once step 4 retunes it.

## Performance

- The relativistic pair force is O(N²) and arithmetic-bound, about 2.4 ms at 4000 bodies here; past
  it lies a delayed far field from cells' moment histories.
- The heatmap with Relativity (128² cells × N light cones) is the overlay's last hitch, about 9 ms
  at 4000 bodies.
- The torus walk: find why it falls off a cliff near 4000 bodies, then let periodic domains use
  the tree.
- Tried and not worth it: a per-substep uniform ring, fusing a substep's passes (Metal serializes
  them), light-cone hints from the distance alone, observers in Morton order.

## Open questions

- The first other spacetime: a static cosmic string, or the black-hole metric.
- Whether kugelblitz collapse in dense Hawking gas, at its one-a-frame limit, is the experiment or a
  tuning question.
- Set aside: volumetric 3D, gas and a quantum layer (2026-10-24: a planar spacetime laboratory);
  runs kept for replay; apparatus objects (a9, 2026-10-27: ticks' light, radar and the readouts
  cover their uses); sound (a9's lean, 2026-10-27: the plate carries what each sound would read);
  scores (a figure's prediction is already its problem); shared universes.
