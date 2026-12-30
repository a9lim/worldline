# Worldline roadmap

What's next, in order. The physics each step aims at is in `docs/MODEL.md` (Aims for new work).
Figures have been added by acceptance since 2026-10-27 (a9's call): one ships when its measured
number meets its prediction on the model it runs under, and earns its place by putting a question
no other figure puts, variants of one question sharing a figure. Behind it is the 2026-10-24 cut to
a curated few: a figure is an experiment, not coverage. The sandbox question below reopens this.

## Next: the model (2.5)

1. **A step schedule from the state.** The substep is chosen from the state alone (encounter times,
   |v|/|a|, the gyroperiod, field stiffness, the radiation reaction's time scale) and subdivided
   below the tick where needed; when the budget runs out a frame runs less simulated time and the
   caption says so. The readbacks that make the dynamics frame-rate dependent (a_max, the Friedmann
   density) move to the GPU or to step boundaries. Bitwise reproducibility isn't a goal (a9,
   2026-10-27: it served replay, which was set aside).
2. **The history's reader as one timelike curve:** position, velocity and acceleration from one
   interpolant, with impulses as segment breaks. Sight reads through it too, so it lands early.
3. **Ratify the regimes** (MODEL.md, Aims 2) once the open questions below are settled.
4. **Conservative gravity, the kernels and the Higgs action**, energies and momenta in the same
   change:
   - gravity, Yukawa and the dipoles from present positions, gated causally, so Barnes–Hut can
     serve gravity under Relativity and only charges pay the pairwise light-cone cost;
   - N-body EIH from Landau and Lifshitz's Lagrangian (eq. 106.17), whose −½Σm_aΦ_a² term carries
     the whole G² sector in one extra pass (energy +½Σm_aΦ_a²), with the combined theory's leading
     accelerations in the order reduction;
   - a compact kernel exactly 1/r beyond contact, h_ij = R_i + R_j (the GADGET cubic spline), with
     smooth radial and tensor kernels for the velocity-dependent terms;
   - Paczyński–Wiita as one symmetric pair function with capture on a surface where V is finite,
     and energy closed at capture once;
   - the Higgs coupling from one action, its force the derivative of the discrete energy.
   Every preset is retuned, and its physics hash moves.
5. **Radiation and the ledger's columns, each certified independently:** 2.5PN reaction for
   isolated binaries (not every pair: the rotating equilateral triple loses nothing), with its
   Schott column; the electromagnetic self-force by reduced-order Abraham–Lorentz–Dirac; charge
   emission bounded by the area theorem; a charge ledger; vector momentum drift; angular momentum
   shown only on open and walled domains.
6. **The pools' transactional saturation:** a full pool defers an event or keeps a conserved
   reservoir, and a decay never consumes its parent before its products are secured.
7. **The covariance meter:** two headless runs, one boosted, compared event by event per law
   (Newtonian laws miss at O(v²), near-zone PN agrees to its order, Liénard–Wiechert agrees).

## Then: the causal sandbox (3.0)

The live run is the experiment (a9, 2026-10-27): no record, checkpoints or replay, since provenance
distracted from the live model.

- **Picking:** any event or point on a world line, its past and future cones live, and for a pair
  the interval s², Δt and Δx in both coordinates, each line's proper time between them, labels
  (A, B, … and the figure's names) with a pattern beside the accent.
- **The event log:** births, deaths, merges, emissions and absorptions with the four-momentum that
  changed hands, named by (slot, generation), so the plate draws logged events instead of scanning
  samples, and the streak plate shows real light (an observer body's absorptions).
- **Every act is an event** (spawn, delete, edit, a grip's start and end), its future cone drawn
  spreading at c; near-zone gravity doesn't wait for it, and the key says so.
- **Acting:** editing the selection; composing an orbit, binary, ring or thermal cloud
  (Maxwell–Jüttner in the Measure tab); running backwards (Loschmidt), which retraces until chaos and
  departs at radiation order.
- **Fields in spacetime:** a ring of field snapshots so the Higgs's walls sweep out world-sheets.
- New figures: Bell's ships and the rigid ruler, the slingshot twin, Maxwell–Jüttner.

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

## Under discussion: the figures as a sandbox (2026-12-30)

Held while a9 and Claude talk it through. The nine figures, in five chapters, turn on 6 of the 14
laws (Relativity, Coulomb, magnetism, radiation, gravity, the Higgs); gravitomagnetism, black
holes, spin–orbit, 1PN, Yukawa, the axion, expansion and boson interactions open in none. Most stage
an instrument the sim already has: Rindler is the `accel` observer, Aberration and Superluminal a
`particle` observer under Seen, Microlensing the lens probe, Kibble–Zurek the quench. The proposal,
after World's one coherent world: stagings become verbs on the current scene, and each figure's measured
number moves to its instrument. Open: an empty PhET-style sandbox, which a9 thinks can be rich on
its own, or a rich opening scene (the root AGENTS.md has each sim open already running, on what it
does best). The acceptance criterion above and the figures below follow from the answer.

a9's view (2026-12-30): presets as few as possible, since each is tuning and upkeep for as long as
the model changes (2.5's step 4 retunes every one), and the visitor's own input is the point. That
shifts the work toward instruments: the readouts that carry each figure's prediction (an interval
between picked events, two clocks' proper times, Peters' da/dt beside a binary's measured decay)
and 3.0's verbs. Two of 2.5's steps bear on a sandbox directly: a step chosen from the state (1)
keeps a scene the visitor built stable at any frame rate, and the ratified regimes (3) decide which
combinations of laws the UI offers, since nothing staged hides a combination that isn't derived.
Still open: one laboratory with its laws disclosed in stages, or two worlds (a flat-spacetime
laboratory and a cosmos), and how little the opening holds.

## Figures to add

The kink's band fronts at c · synchrotron · the antenna (two charges' coherent pattern) · the
binary (Peters' da/dt) · perihelion (6πM/p with 1PN) · near a hole · walls and matter · a fast disk,
seen (Terrell) · the Hubble flow · a cosmic string · Gott's pair. And `?embed&fig=N` to put a live
figure in a9's posts.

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

- The axion: its name (its coupling here is to F², not E·B), and its pair coupling (a quasistatic
  variable-coefficient solve, a labelled endpoint model, or none).
- The Peccei–Quinn term and the Higgs-modulated Yukawa range: derive or drop.
- Whether photons stay diagnostic or come to act, which needs a field-to-packet conversion.
- Relativistic kinetics near Paczyński–Wiita holes (radii 4.732M, 7.212M) or Newtonian (4M, 6M).
- The first other spacetime: a static cosmic string, or the black-hole metric.
- Whether kugelblitz collapse in dense Hawking gas, at its one-a-frame limit, is the experiment or a
  tuning question.
- Set aside: volumetric 3D, gas and a quantum layer (2026-10-24: a planar spacetime laboratory);
  runs kept for replay; apparatus objects (a9, 2026-10-27: ticks' light, radar and the readouts
  cover their uses); sound (a9's lean, 2026-10-27: the plate carries what each sound would read);
  scores (a figure's prediction is already its problem); shared universes.
