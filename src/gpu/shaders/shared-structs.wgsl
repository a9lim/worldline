// ── Shared struct definitions for all compute/render shaders ──
// Prepended to shaders that need particle/force/quantum struct types.
// Do NOT add bindings, uniforms, or functions here — structs only.

// Core particle state: position, proper velocity, mass, charge, angW, baseMass, flags.
// 36 bytes = 9 × f32/u32.
struct ParticleState {
    posX: f32, posY: f32,
    velWX: f32, velWY: f32,
    mass: f32, charge: f32, angW: f32,
    baseMass: f32,
    flags: u32,
};

// Auxiliary per-particle metadata: radius, particleId, death state.
// 20 bytes = 5 × f32/u32.
struct ParticleAux {
    radius: f32,
    particleId: u32,
    deathTime: f32,
    deathMass: f32,
    deathAngVel: f32,
    absorber: u32,      // the slot + 1 of the body a merge took it into, 0 otherwise (pair-force.wgsl)
};

// Derived per-particle state computed by cache-derived (32 bytes per particle).
struct ParticleDerived {
    magMoment: f32,
    angMomentum: f32,
    invMass: f32,
    radiusSq: f32,
    velX: f32,
    velY: f32,
    angVel: f32,
    bodyRSq: f32,   // pow(mass, 2/3) — true body radius² (differs from radiusSq in BH mode)
};

// What potentials.wgsl leaves each body under Relativity, for the forces, the kick, the drift,
// the clocks and the ledger (shared-metric.wgsl; 48 bytes). A removed body keeps its last.
struct Potentials {
    phi: f32,             // Φ = Σ M K over the sources whose light has arrived (0 without gravity)
    psi: f32,             // Ψ = Σ q K (0 without gravity or Coulomb)
    lambda: f32,          // the static force's weights −∂h/∂Φ, −∂h/∂Ψ
    kappa: f32,
    accel: vec2<f32>,     // w's prediction to the force's time: the last kick's dw/dt, or Newton's
    drift: vec2<f32>,     // D, the pairs' share of the drift, at its midpoint
    phiMid: f32,          // Φ and Ψ at the drift's midpoint (the drift, world lines and clocks)
    psiMid: f32,
    lenseThirring: f32,   // Σ −J g3, the spin's frame dragging of a spoke (clocks.wgsl)
    pairsLambda: f32,     // the pairs' share of λ (pairWeights − ξ), for capture's closure
    // Yukawa's dressing under Relativity, M = m F(Y) and ν = m G(Yv) (0 without Yukawa, which is
    // undressed; src/near.js):
    yukY: f32,            // Y = g Σ m K_Y and the gate's Yv at the force's time (the ledger's: now)
    yukYv: f32,
    yukLam: f32,          // the static force's weights Λ = ∂H/∂Y and Λv = ∂H/∂Yv
    yukLamV: f32,
    yukYMid: f32,         // Y and Yv at the drift's midpoint, the drift's dressing
    massSlope: f32,       // ∂h/∂m less 1, F·∂H/∂M + F(W)·∂H/∂M^g + G·∂H/∂ν, the Higgs's (field-forces.wgsl)
    yukYvMid: f32,
    // With gravity, the scalar's mass term: gravity's charge M^g = m F(Y + ½Z) (src/near.js)
    yukZ: f32,            // Z = g Σ m μ̄e^{−μ̄ρ} at the force's time (the ledger's: now), 0 without gravity
    yukZMid: f32,         // at the drift's midpoint
    yukLamZ: f32,         // its static weight Λ_Z = ∂H/∂Z
};

// All force/torque/bField accumulators in one struct (176 bytes per particle).
struct AllForces {
    f0: vec4<f32>,          // gravity.xy, coulomb.xy
    f1: vec4<f32>,          // magnetic.xy, gravitomag.xy
    f2: vec4<f32>,          // f1pn.xy, spinCurv.xy
    f3: vec4<f32>,          // radiation.xy, yukawa.xy
    f4: vec4<f32>,          // external.xy, higgs.xy
    f5: vec4<f32>,          // dilaton.xy, torqueSuperradiance, the local dynamical ω² (the step's rate)
    torques: vec4<f32>,     // spinOrbit, free, tidal, contact
    bFields: vec4<f32>,     // Bz, Bgz, extBz, the tidal torque's stiffness −∂τ/∂ω
    bFieldGrads: vec4<f32>, // dBzdx, dBzdy, dBgzdx, dBgzdy
    totalForce: vec2<f32>,
    jerk: vec2<f32>,
    // .x: under Relativity the power Darwin's equal-time force delivers beyond Liénard–Wiechert's,
    // Σ v·(F_D − F_LW)·dt over the charges acting on the body this substep (pair-force.wgsl),
    // which quanta-ledger.wgsl addDelayedWork adds to the body's light accumulator; .yzw free
    aux: vec4<f32>,
};

// Each slot's Yukawa reaction between substeps (yukawa-react.wgsl), 96 bytes. Vectors named for the
// cover are on the slot's covering plane (worldline.wgsl), which worldline-rebase.wgsl maps with
// the deck; the others are in the domain's frame.
struct YukState {
    agent: vec4<f32>,     // a prescribed body's reaction, which its agent pays at the next
                          // prescribed pass: energy, momentum (domain), Lz about the origin
    wSEnd: vec2<f32>,     // a·w as stored (the momentum per mass), on the cover, after the last pass
    Q: vec2<f32>,         // the displacement since the ring's newest sample is u(t − t₀) − Q, u the
                          // drift's velocity: Q sums Δu (t_prev − t₀) (world-line clock, on the cover)
    wdot: vec2<f32>,      // the driven dw/dt at the last pass, on the cover
    rho: vec2<f32>,       // the partners' vector m ΔK⊛z at dipole order (domain)
    fCross: vec2<f32>,    // the partners' force this substep, g m Σ w(R) ρ (yukawaCross; domain)
    uPass: vec2<f32>,     // u at the last pass, on the cover
    fR: vec2<f32>,        // the reaction's force beyond the cloud's inertia, which the next kick
                          // applies (boris-fused.wgsl; domain)
    awPass: vec2<f32>,    // what H drove of the flat w's change over the last pass's kick, per unit
                          // time (on the cover), from which a partner's present is extrapolated
    wFlat: vec2<f32>,     // the flat w after the last pass (on the cover), the next kick's start
    X: f32,               // the cloud's inertia m(ϕ_R − ½ g m μ) at the last pass, the next kick's
    gen: u32,             // the slot's generation the state belongs to (wlMeta)
    head: u32,            // the ring's next write (low 16 bits) and YS_HAS_* (high)
    count: u32,           // samples in the ring
    pid: array<u32, YUK_FULL>,   // the partners taken by their full fields at the last pass: (generation
                          // << 13) | (slot + 1), 0 empty
    pphi: array<f32, YUK_FULL>,  // each one's weighted Δϕ then, which the momentum term differences
};

// Radiation accumulator state per particle.
// 24 bytes = 6 × f32.
struct RadiationState {
    radAccum: f32,
    hawkAccum: f32,
    yukawaRadAccum: f32,
    radDisplayX: f32, radDisplayY: f32,
    schwingerAccum: f32,
};

// A pool's count (32 bytes): the slots in use, the pool's and then its reserve's (entries past
// the cap wait there, QUANTUM_WAITING), and the totals of the products that found both full
// and escaped at once, as f32 bits added by compare-and-swap (shared-emit-*.wgsl): a photon's
// E, px, py; a pion or lepton's kinetic energy, px, py, charge and rest mass. The stats copy and
// clear the totals (gpu-physics.js) as they do cosmoAccum.
struct PoolCount {
    n: atomic<u32>,
    esc: array<atomic<u32>, 7>,
};

// Packed photon pool entry (32 bytes = 8 × f32/u32).
struct Photon {
    posX: f32, posY: f32,
    velX: f32, velY: f32,
    energy: f32,
    emitterId: u32, lifetime: f32, flags: u32,
};

// Packed pion pool entry (48 bytes = 12 × f32/u32).
struct Pion {
    posX: f32, posY: f32,
    wX: f32, wY: f32,
    mass: f32, charge: f32, energy: f32,
    emitterId: u32, age: f32, flags: u32,   // age: lab time since emission
    kind: u32, _pad1: u32,   // kind: 0=pion, 1=lepton
};

// Sim uniforms: the full uniform buffer layout shared by most shaders.
// 144 bytes = 36 × f32/u32.
struct SimUniforms {
    dt: f32,
    simTime: f32,
    domainW: f32,
    domainH: f32,
    speedScale: f32,
    rateLookahead: f32,  // how far ahead a pair's step rate looks: the rate's readback lag
    kickDt: f32,         // the kick's span, (last dt + dt)/2: a velocity sits half a substep behind
    toggles0: u32,
    toggles1: u32,
    yukawaCoupling: f32,
    yukawaMu: f32,
    higgsMass: f32,
    dilatonMass: f32,
    boundaryMode: u32,
    topologyMode: u32,
    collisionMode: u32,
    maxParticles: u32,
    aliveCount: u32,
    extGravity: f32,
    extGravityAngle: f32,
    extElectric: f32,
    extElectricAngle: f32,
    extBz: f32,
    bounceFriction: f32,
    extGx: f32,
    extGy: f32,
    extEx: f32,
    extEy: f32,
    dilatonCoupling: f32,
    higgsCoupling: f32,
    particleCount: u32,
    bhTheta: f32,
    frameCount: u32,
    scaleA: f32,        // cosmological scale factor a (1 without expansion); the domain is a × comoving
    hubble: f32,        // the frame's Hubble rate (0 without expansion)
    radiusMax: f32,     // the largest body radius (horizon in black-hole mode), copied in each
                        // substep from ghost-gen's maxRadius reduction
};
