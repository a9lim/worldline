# Worldline

A relativistic many-body sandbox at a9l.im/worldline: charged, spinning bodies under gravity,
electromagnetism, gravitomagnetism, Yukawa and two scalar fields, with black holes and pools of
quanta, on a plate that tilts into spacetime. Vanilla ES modules on WebGPU (compute and instanced
rendering, no CPU fallback). A submodule of a9l.im; the root `AGENTS.md` covers the shared layer,
design system, build and deployment. `docs/MODEL.md` is the physics and its known faults,
`docs/ROADMAP.md` what's next, `about.md` the visitor's account. `docs/DERIVATIONS.md` is what was
derived here and how it was checked (its scripts in `docs/derivations/`), and `docs/LITERATURE.md`
the formulae taken from print, each with its citation; code and docs cite DERIVATIONS by section
number and heading ("§4, As built"), so its sections keep their numbers.

## Running and checking

- Preview: from the site root, `node tools/sims/serve.mjs`, then `http://localhost:8790/worldline/`
  (`window.sim` is the live `Simulation`).
- Syntax: `for f in main.js colors.js src/*.js src/gpu/*.js tests/*.mjs tools/*.mjs; do node --check "$f"; done`
- Tests: `node --test 'tests/*.test.mjs'` (Node 22+, nothing to install). The GPU oracles
  (`tests/physics-validation.html`, driven by `tests/gpu.test.mjs`) run when `CHROME` names a Chrome
  binary and skip otherwise; `WEBGPU=swiftshader` uses the software adapter (about 110 s, 40 of it
  compiling pipelines; 3 s on a real GPU). By hand: open the page and press Run, or
  `await window.__run('Liénard')`.
- The tests sit where a failure would be silent (a conservation law, an analytic oracle, a round
  trip, CPU–GPU agreement, a structural invariant), one per mechanism. A snapshot of a tuned value
  fails on every retune and catches nothing silent, so there are none. The oracle page shares one
  `GPUPhysics`, `reset()` between cases, which leaves the toggles and the modes and zeroes the
  pools' counts but not their contents: a case inherits what it doesn't set, and pool entries past
  a count are an earlier case's. `update(dt)` alone takes eight substeps a grid unit until a readback
  lands, so a case that reads one substep's result passes the count (`update(dt, 1)`).
- WGSL compiles only in the browser, and a compile error is a validation error, not a throw (the
  oracle page fails the case it lands in).
- `?perf` times every pass (`src/gpu/gpu-profiler.js`). Metal overlaps passes, so the spans are
  the frame and the sum overstates it; a light scene clocks the GPU down, so only runs back to
  back compare.
- `tools/` (Playwright from `~/Work/Exploratory` and Chrome for Testing; usage in each header):
  `scenes.mjs` the scenes they load (the worlds, and the old figures' scenes the worlds don't open
  on, which on a tree from before 2.5 load as those figures), `tour.mjs` scenarios and benchmarks
  over `bench-scenarios.json`, `bench-ab/b2b/compare.mjs` A/B
  between trees, `tree-vs-pairwise.mjs` the force walk, `shots.mjs`/`shots-diff.mjs` reproducible
  plate screenshots with physics hashes (an unchanged tree reproduces byte for byte), `cvd.mjs`
  the inks under colour-vision deficiencies, `serve.mjs` a chosen checkout (a frozen base).

## Layout

```
main.js                  Simulation: state, device lifecycle, fixed-timestep loop
src/config.js            constants, modes, the hole radius, the force-summation rule
src/physics-settings.js  the store (sim.settings) and applyConfig(), the one path the worlds and saves take
src/physics-contract.js  toggle and parameter keys shared by saves and the GPU slot map
src/ui.js                colophon, figure bar, the margin's tabs, LAWS (prerequisites), shortcuts
src/controls.js, marks.js   the margin's controls; the plate's marks as inline SVG
src/strings.js           t(key): the text JS builds; strings-reference.js, the Shift+click pages
src/input.js             spawn, select, delete by GPU hit tests; the hand; the sheet's edge
src/spacetime.js         the tilted view: orbit camera, the Lab/Observer boost display
src/caption.js, scene-key.js   the caption and the key
src/overlay.js, field-atlas.js the 2D canvas: field contours and lines, scale bar, box
src/worlds.js            the two worlds (lab, cosmos): openings as data, loadScene(), loadWorld()
src/prescribed.js        prescribed world lines (the CPU reference shared-prescribed.wgsl must match)
src/kernel.js, metric.js the compact kernel; a body in the metric (CPU copies of the WGSL)
src/yukawa.js            Yukawa's dressing and gate
src/near.js              the near zone's Hamiltonian under Relativity, gravity on Yukawa's dressed
                         masses (the CPU copy of potentials.wgsl and pair-force.wgsl's near-zone terms)
src/frames.js, frame-panel.js, streak.js, radar.js   observers, Seen's streak plate, radar
src/cosmology.js, quench.js, lens-panel.js           a(t); the Higgs quench; the backdrop and probe
src/save-load.js, stats-display.js                   saves; the Measure tab's ledger
src/gpu/gpu-physics.js   GPUPhysics: buffers, dispatch, readbacks, serialize (gpu-fields.js: the fields)
src/gpu/gpu-backend.js   step, events, render, stats, auto-save
src/gpu/gpu-pipelines.js pipelines, fetchShader, SHADER_VERSION
src/gpu/gpu-constants.js generated WGSL constants, toggle bits, STATS_LAYOUT
src/gpu/gpu-renderer.js  instanced rendering, light/dark pipeline pairs
src/gpu/shaders/         WGSL; shared-*.wgsl are prepended includes, tree-items-*.wgsl the trees' items
tests/                   the GPU oracle page and its driver; Node tests of the curves and radar
tools/                   benchmarks, screenshots, colour-vision checks
```

## Invariants

- **The GPU buffers are the only particle state.** A slot names a body only while it lives
  (`(slot, generation)` across reuse), and every readback carries the selection and state version
  it was requested for, so one in flight across a change can't set the selection or the drift
  baseline.
- **One path into the state:** a world's opening and a save go through `applyConfig()`, then
  `update()` applies `LAWS` and the locks (the lab never expands, black holes force merge, expansion
  the torus), which may turn more off. An opening is data; what it doesn't set is off or default.
  `sim.world` is state (saved; a save without it is the cosmos if it expands): the locks follow it,
  and Reset keeps it, with the domain and the laws.
- **The domain is state** (`sim.domainW/H`, saved); the window is only the camera.
- **Signs:** in the force shaders r is source − observer, so a positive radial coefficient
  attracts; the Boris parameter `(q/2m)·Bz + 2·Bgz` makes the stored fields act as
  `q v × B + 4m v × Bg`. The field conventions are in `docs/MODEL.md`; they were once reversed, and
  the oracle page checks the magnetic and gravitomagnetic ones.
- **Each substep is its own command buffer**, so its uniforms (`simTime` above all) are the ones
  its passes read: `queue.writeBuffer()` lands before any of an encoder's passes. So a value that
  differs between passes of one substep travels by a copy, `clearBuffer()` or a dynamic offset
  into a static table (the FFT's stages: a write per stage once left Φ ≡ 0).
- **The step is the state's** (MODEL.md, The step): `stepLevel()` picks each step on the grid
  from the last readback's rate (`boris-fused.wgsl` reduces it), `gpu.step()` runs the steps a
  frame owes within `sim.substepBudget`, and `_pace()` in `main.js` adapts the budget and reports
  the pace to the caption. Pion and lepton ages are lab time (f32), so a pool entry written by hand
  sets the age as a float.
- **GPU times are f32 on a rolling epoch** of the world-line clock (lab time, or conformal time
  while the universe expands), rebased past 512 so stored times keep their precision.
  Only world-line samples, creation times and `deathTime` hold absolute GPU times.
- **World lines live on the covering plane:** each slot's deck maps its wrapped position so C never
  jumps at a seam; a merge writes a break so no segment smooths the jump; the rings and light-cone
  hints grow in tiers with the bodies, and every bind group that reads them is rebuilt
  (`onStoreGrown`).
- **A sample is what its substep did:** a free body's sample is centred on the substep from the
  state `wlPrev` kept at its start (`worldline.wgsl`), which carries the slot's generation so a
  reused slot's first sample is its own. Between samples every reader, the renderer's crossings and
  radar included, takes one curve (`wlFit` in `shared-worldline.wgsl`), so sight and the forces
  agree on where a body was.
- **A source acts only once its light arrives:** before its first sample its past is uniform motion
  back to its creation, so a hand-spawned body acts late, while an opening's and loaded bodies are
  born at −∞. A removed body keeps sourcing from its death snapshot until its last light passes.
- **Trees are built from sorted Morton keys**, so the same positions give the same tree; the
  CAS-built trees they replaced lost items and summed empty roots, faults the root's totals show.
  Each node sums its own leaf range, since WGSL's relaxed atomics don't order a climb's reads after
  its children's writes. Ghosts weigh nothing (every walk takes minimum images, so a weighted ghost
  counts its pair twice) and exist only for seam contacts.
- **Force summation is automatic** (`config.js`): pairwise below 1536 bodies, Barnes–Hut above with θ
  from 0.1 to 0.5 at the 4096 cap, held to 1152. 1536 is the open-domain crossover at θ = 0.1, where
  the walk is 0.01% from pairwise. Periodic domains stay pairwise (the walk gains at most a third
  and near 4000 uniform bodies sometimes takes 5–6 ms against 0.75, cause not isolated). Under
  Relativity the near zone's tree (`near-tree.wgsl`, `shared-near.wgsl`) takes the place of the
  walk: it sums only the established neutral bodies, and every charge (which acts from its world
  line), new body (gated) and removed one goes on a pairwise list beside it, so a node never needs
  a gate or a world line. Its consumers, `potentials.wgsl` and `pair-force.wgsl`, read its mode
  from word 0 of the near buffer and run the observers in sorted order; the ledger's entry stays
  pairwise. A node's aggregates are re-summed at each pass that reads new state (the force's
  sources, the potentials, the weights, the midpoint), and the lists once a substep.
- **Prescribed curves are evaluated twice**, in `src/prescribed.js` and `shared-prescribed.wgsl`,
  which must agree (the oracle page compares them; `tests/prescribed.test.mjs` checks the JS is
  kinematics). The pass puts each body back on its curve after everything that moves it and before
  the world lines record it, and the agent's account takes what the substep did. The hand caps its
  pursuit at 0.75c, under the ~0.78c where `LW_KAPPA_MIN` suppresses the forward field. The GPU sets
  and clears `FLAG_PRESCRIBED`; the host never writes a body's flags.
- **Frames are views:** spawning, selection and hover act in the lab. The observer's slice is
  lagged into the computed past (the HUD names the lag), and Seen cuts by the past cone and never
  extrapolates, so nothing drawn is invented.
- **Determinism where it's cheap:** absorption claims in parallel and each body sums its claims in a
  fixed order (CAS float accumulators were 40× slower and order-dependent); the lens list and the
  stats partials are prefix sums in slot order. Bitwise reproducibility of the whole step isn't
  pursued.
- **The pools pack every frame** and every pass over the quanta is sized by live counts. A product
  that finds its pool full waits in the pool's reserve (`QUANTUM_WAITING`, admitted by the pack
  where the cull freed room), and past the reserve it escapes, booked in `PoolCount`'s totals
  (`shared-emit-*.wgsl`), so an event always consumes its parents and drops nothing it makes.
- **Merges close the ledger:** under Relativity every merge but annihilation goes through
  `capture.wgsl`'s closure, Gravity or not, and without it `collision.wgsl` closes the pair's
  energies and their bonds with the others (`newtonBond`); what the merged body can't keep leaves
  as a flash (`MERGE_FLASH` records, `merge-photons.wgsl`). A body skips the delayed field of a
  charge it absorbed (`ParticleAux.absorber`).
- **One render pass a frame:** on a tiled GPU each pass loads and stores the whole canvas, which
  cost more than the layers did. Light and dark are pipeline pairs over the shared inks; the accent
  marks only the selected body, its world line and cone, and the lens probe's star.
- **Fields reach the pair laws only through the bodies' masses** (the Higgs sets Yukawa's strength
  and range, from one action), and the quadrupole sink and the bodies' pull from quanta are off,
  until each has an action (`docs/MODEL.md`): a wiring fix that switches on a defective coupling
  makes things worse.
- **Both fields act through one mass**, m(φ, χ) = floor(m_H(φ) + q²(e^{−gχ} − 1))
  (`field-common.wgsl` `fieldMassOf`), and their charges are ∂m/∂φ·∂E/∂m and ∂m/∂χ·∂E/∂m
  (`field-forces.wgsl`), so every term of the energy that depends on a body's mass enters them:
  the body's own in `bodyMassSlope` (under Relativity 1 + F·∂H/∂M + F(W)·∂H/∂M^g + G·∂H/∂ν, which
  the potentials' passes sum into `massSlope`: its h, its pairs' factor M and velocity channel, the
  wells' own factor, the clouds' terms, and the others' Φ through ζ), each pair's ∂V/∂m in the pair
  pass's `torques.y` (`pair-force` and `forces-tree` alike, whenever either field is on, the
  `massOn` law; μ's share only under the Higgs, `muOn`; the contact terms through the kernel's h
  included; under Relativity the support terms, Yukawa's, the clouds' and the charges'), the two
  together `src/near.js`'s `massSlopes` term for term, and field gravity's Φ_F at the body, which
  `field-particle-grav.wgsl` adds to `torques.y` before the fields' pass. A mass-dependent term
  left out there lets the field move that energy with nothing to pay, which the closure oracles
  show as a drift (the pairs' terms, gated on the Higgs alone, gave the dilaton half its charge
  until part 7). Under the dilaton an event that changes a charge sets `FLAG_REBASE`, so the mass
  pass keeps the event's mass and takes baseMass from the fields.
- **Field gravity is one energy's** (`field-gravity.wgsl`): the fields' h in the bodies' metric Φ,
  so the bodies' pull (σ = ∂h/∂Φ, convolved) and the field's metric are its two derivatives, and
  the ledger books h. The grid is solved at the end of the substep, after the fields' mass pass:
  solved earlier, Φ lags the masses and the ledger books the field against the wrong Φ. When Φ
  changes, φ̇ is carried at fixed π (`rescaleFieldDot`); a pass that writes the metric without it
  makes the field's kinetic energy from nothing. Ĝ drops k = 0 on every domain.

## Conventions

- The site is English only. Text the page starts with is written in `index.html`; `src/strings.js`
  holds only what JS builds or rewrites.
- `SHADER_VERSION` is the shaders' only cache key (a query string on each fetch), so a WGSL edit
  without a bump serves stale shaders.
- The toggle bits are written twice in `gpu-constants.js` (WGSL and JS), tree node layouts are
  repeated in `quanta-tree` and `kugelblitz.wgsl`, and `serialize()` maps the toggle bits back by
  hand. A new toggle or parameter touches `physics-contract.js`, `physics-settings.js`, `ui.js` (and
  its markup), `src/strings.js`, `setToggles()` and `serialize()`.
- JS uniform writers follow WGSL member order (a slip reads wrong values, with no error); event
  records are mirrored between shaders and the readback parsers (`MergeResult` also in
  `MERGE_RESULT_SIZE`, `collision`, `capture` and `merge-photons`; `ParticleAux` in
  `PARTICLE_AUX_SIZE` and the host's staging arrays in `addParticle` and the deserializer); the stats
  layout is at the top of `compute-stats.wgsl`; the `Potentials` struct's size is
  `POTENTIALS_WORDS` (`gpu-constants.js`), which sizes the buffer, a new body's zeroing and the
  oracle page's reads, and a zeroed entry reads as undressed (Yukawa's Y = 0 is F = 1).
- A force-law change touches `pair-force`, `forces-tree`, `compute-stats` (its energy) and
  `heatmap.wgsl`, and `effective-potential.js`, and `collision.wgsl`'s `newtonBond` (a Newtonian
  merge closes the bond energies it reads there), and if its energy moves with a body's mass, its
  ∂V/∂m in the pair pass's D. The near zone under Relativity lives in `shared-metric.wgsl`,
  `potentials.wgsl` and `pair-force.wgsl`: Yukawa's Y and Yv, the clouds' Z, gravity's Φ on the
  masses they dress (M^g, the inertia being M), the weights λ, κ, Λ, Λv and Λ_Z, the shared
  well's χ, the pairs' terms (the clouds' in `cloudPair`, `shared-kernel.wgsl`). `src/near.js` is its
  CPU copy (with `metric.js` and `yukawa.js`): the two agree term for term, and
  `tests/yukawa.test.mjs` and `tests/metric.test.mjs` check the copy against finite differences
  of H, which is where a sign slip in a derivative shows (the GPU then agrees with a wrong
  reference). `capture.wgsl` prices every term of H to close a merge's energy, the way the ledger
  reads it (`bodyAt`, `pairTerms`), so a term added to H or the ledger without it there makes a
  capture create or lose that term's energy. A near-zone
  law also has a node form: `nodeSource` and `nodeTile` read the aggregates that `near-tree.wgsl`
  sums, so a law that reads a new property of its source needs that property summed there (and a
  word in `shared-near.wgsl`), or the tree silently feeds it zero.
- WGSL: merges guard with `mass <= EPSILON` because pairs race; NaN guards precede global writes;
  premultiplied alpha; one buffer never fills two writable bindings of a dispatch; a dispatch can't
  read its indirect size from a buffer it writes. The device asks for ten storage buffers a stage
  (`maxStorageBuffersPerShaderStage`, clamped to the adapter's), and `collision.wgsl` and
  `capture.wgsl` use all ten, so a new buffer there means folding one in (why a Newtonian merge
  leaves the merged body's derived state to the next substep).
- Saves are `version: 2` (bodies with τ, θ and any curve; no fields, quanta or world lines). The
  storage keys `geon-theme`, `nohair-quicksave` and `nohair-state.json` keep the sim's
  old names, because renaming them orphans visitors' state.
- The mechanism is "signal delay" or "finite-speed propagation", and what a source acts from is
  its delayed state, position or emission time. The textbook adjective appears nowhere, in visitor
  text, docs, comments or identifiers: the site is public and on a9's résumé, and visitors and
  prospective employers, nontechnical HR among them, would meet the word before its physics
  (a9, 2026-12-30; the naming dates from 2026-03-04). The code's names follow (`delayedState`,
  `DelayedState`).
- Margin rows show and hide with the `hidden` attribute alone (`styles.css` makes it win).
  Worldline's own files load by relative URL, which needs `/worldline/` with its trailing slash.
