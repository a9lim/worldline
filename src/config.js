// ─── Named Constants ───
// All physics uses natural units: c = 1, G = 1, ħ = 1.

// ── Math ──
export const PI = Math.PI;
export const TWO_PI = 2 * Math.PI;

// ── Mode Enums ──
export const COL_PASS = 0;
export const COL_MERGE = 1;
export const COL_BOUNCE = 2;
export const COL_NAMES = ['pass', 'merge', 'bounce'];
export function colFromString(s) { return s === 'merge' ? COL_MERGE : s === 'bounce' ? COL_BOUNCE : COL_PASS; }

export const BOUND_DESPAWN = 0;
export const BOUND_BOUNCE = 1;
export const BOUND_LOOP = 2;
export const BOUND_NAMES = ['despawn', 'bounce', 'loop'];
export function boundFromString(s) { return s === 'loop' ? BOUND_LOOP : s === 'bounce' ? BOUND_BOUNCE : BOUND_DESPAWN; }

export const TORUS = 0;
export const KLEIN = 1;
export const RP2   = 2;
export const TOPO_NAMES = ['torus', 'klein', 'rp2'];
export function topoFromString(s) { return s === 'klein' ? KLEIN : s === 'rp2' ? RP2 : TORUS; }

// ── Numerical Thresholds ──
export const GPU_EPSILON = 1e-6;              // f32-safe epsilon (f32 machine eps ~1.2e-7)
export const EPSILON = GPU_EPSILON * GPU_EPSILON; // 1e-12, f64 epsilon ≈ GPU_EPSILON²
export const MIN_MASS = 0.05;               // Hawking and pion emission threshold, evaporation floor
export const PHOTON_QUANTUM = 0.02;         // a body's radiated energy leaves as photons of about this
export const MAX_SPEED_RATIO = 0.999;

// ── Integrator ──
// The step is chosen from the state, never from the frame. Simulated time runs on a grid of
// STEP_GRID, and a substep is STEP_GRID·2^s for the coarsest s with dt·rate ≤ 1, the rate the
// state's (each body's, reduced in boris-fused.wgsl, and the fields' grid): one grid unit in 2^−s
// substeps where the state is stiff, one step over 2^s units where it is calm, starting on a
// multiple of them. The level refines at once and coarsens one level a step. A frame runs the
// whole steps it owes, at most its budget of substeps; past that, time slows. A step spans at most
// a 60 Hz frame's simulated time at the chosen speed (stepSpanLevel), so motion stays smooth when
// slow. ("Tick" is a clock's: the beads.)
export const STEP_GRID = 1 / 16;
export const MAX_STEP_LEVEL = 6;                // at most 64 substeps a grid unit
export const MAX_SPAN_LEVEL = 4;                // at most 16 grid units a step
/** The coarsest level a step may take at a speed: 2^s grid units within a 60 Hz frame's time. */
export function stepSpanLevel(speed) {
    return Math.max(0, Math.min(MAX_SPAN_LEVEL, Math.floor(Math.log2(speed / 60 / STEP_GRID) + 1e-9)));
}
// The rate's terms, each the inverse of a substep's allowance: √(R/|a|)·STEP_ETA_ACCEL for a body
// of radius R (the drift of one substep from the acceleration alone stays within R·η²/2), a gyration's turn of
// STEP_ETA_TURN rad, the local dynamical frequency √(Σ|k|·g3/m) to STEP_ETA_TIDE rad (passes
// through a kernel's core, where the acceleration falls to zero as the speed peaks; leapfrog's
// energy swing through a pass goes as its square), radiation reaction's damping τω² to
// STEP_ETA_DAMP, the fields' fastest mode ω_max to STEP_ETA_FIELD rad (leapfrog is stable below 2)
export const STEP_ETA_ACCEL = 0.25;
export const STEP_ETA_TURN = 0.25;
export const STEP_ETA_TIDE = 0.1;
export const STEP_ETA_DAMP = 0.25;
export const STEP_ETA_FIELD = 1;
export const SUBSTEP_BUDGET = 32;               // substeps a frame may start with
export const SUBSTEP_BUDGET_MAX = 512;
export const BUDGET_LATE = 1 / 55;              // a frame interval past which the budget may shrink
export const BUDGET_SOON = 1 / 70;              // and short of which it may grow
export const SPEED_OPTIONS = [4, 8, 16, 32, 64];
export const DEFAULT_SPEED_INDEX = 2; // 16x (displays as 1x)
export const DEFAULT_SPEED_SCALE = SPEED_OPTIONS[DEFAULT_SPEED_INDEX];
export const MAX_FRAME_DT = 1 / 16;             // frame delta cap

// ── Lengths ──
// Particle–particle forces soften by the compact kernel at a pair's contact distance
// (src/kernel.js), so they have no length of their own.
// ℓ: sheet thickness, the softening of grid gravity (field energy and particle
// mass on the field grid). Physical, so black-hole mode does not change it.
export const SHEET_THICKNESS = 8;
export const SHEET_THICKNESS_SQ = SHEET_THICKNESS * SHEET_THICKNESS;
export const QUANTUM_SOFTENING_SQ = 4;         // photon/pion gravitational lensing
export const QUANTUM_MIN_AGE = 1 / 32;         // lab time before a quantum can be absorbed

// ── Particle Properties ──
export const INERTIA_K = 0.4;                // I = (2/5)mr²
export const MAG_MOMENT_K = 0.2;             // μ = (1/5)q·ω·r²
export const TIDAL_STRENGTH = 64;

// ── Force summation ──
// Bodies' forces are summed pairwise below TREE_ON bodies and by a Barnes–Hut tree walk above
// (GPUPhysics._chooseForceSum). Once the tree is in use it stays until the count falls under
// TREE_OFF, so a scene hovering at the threshold doesn't flip every frame. The tree's opening
// angle θ ramps log-linearly with the count from THETA_MIN at TREE_ON to THETA_MAX at TREE_FULL
// (the body cap), so the error at the switch is far under what shows and grows only with the
// count. TREE_ON is where the walk at THETA_MIN costs what the pairwise loop does on an open
// domain (M5 Max). Under Relativity the near zone's tree breaks even nearer 1650 (12% slower at
// 1536, 10% faster at 1792, 2.7× at 4000), close enough that one threshold serves both.
export const TREE_ON = 1536;
export const TREE_OFF = 1152;
export const THETA_MIN = 0.1;
export const THETA_MAX = 0.5;
export const TREE_FULL = 4096;
// On a periodic domain the walk has to open every node that reaches past half a domain, which
// the pairwise loop's minimum image doesn't. It never beats the pairwise loop by more than a
// third up to the body cap, and from about 4000 bodies it sometimes takes 5–6 ms against the
// loop's 0.75: the tree is chosen there only above the cap, so never until the cap or the walk
// changes.
export const TREE_ON_PERIODIC = 8192;
export const TREE_OFF_PERIODIC = 6144;
/** The tree's opening angle for n bodies. */
export function treeTheta(n) {
    const u = Math.log(Math.max(n, 1) / TREE_ON) / Math.log(TREE_FULL / TREE_ON);
    return THETA_MIN + (THETA_MAX - THETA_MIN) * Math.min(Math.max(u, 0), 1);
}
// The quanta' own tree has no pairwise alternative, so its opening angle does not move with the
// body count: the quantum tree walks keep THETA_MAX (QUANTUM_THETA_SQ in WGSL).
export const QUANTUM_THETA_SQ = THETA_MAX * THETA_MAX;

// ── Radiation & Quanta ──
// Pool culls: photons and leptons are removed after this lab-time age.
// Non-physical (leptons are stable, photons don't expire); they bound the pools.
export const PHOTON_CULL_AGE = 256;
export const GPU_MAX_PHOTONS = 16384;
export const GPU_MAX_PIONS = 4096;
export const GPU_MAX_LEPTONS = 4096;
export const LEPTON_CULL_AGE = 512;
// Past each pool's cap, a reserve where products that found the pool full wait (quanta-compact.wgsl);
// past the reserve a product escapes at once, booked with the pool's escapes
export const GPU_PHOTON_RESERVE = 4096;
export const GPU_PION_RESERVE = 2048;
export const PION_HALF_LIFE = 32;         // pi0 rest-frame half-life (fast EM decay)
export const CHARGED_PION_HALF_LIFE = 64; // pi+/- rest-frame half-life (slower weak decay)
export const ELECTRON_MASS = 0.01;                // decay product mass for pi+/- -> e+/- + photon
export const CHARGE_QUANTUM = 0.1;                  // magnitude of pion/lepton charge (tunable)
export const MAX_REJECTION_SAMPLES = 32;     // emission-direction rejection sampling cap
export const ABERRATION_THRESHOLD = 1.001;   // min gamma for relativistic aberration

// ── Yukawa ──
export const YUKAWA_COUPLING = 1;            // g, Yukawa's coupling (fixed): Y ≈ 0.37 for a unit pair at contact
export const DEFAULT_PION_MASS = 0.15;       // mediator mass (inverse range), ~m_π/m_N

// ── Scalar Fields (Higgs & Dilaton) ──
export const FIELD_EXCITATION_SIGMA = 2;     // Gaussian width in grid cells (merge wave packets)

export const DEFAULT_HIGGS_MASS = 0.50;      // m_H (oscillation frequency), ~m_H/v_EW
export const HIGGS_COUPLING = 1;             // g in m(φ) = baseMass·[1 + g(√(φ² + f²)/√(1 + f²) − 1)] (field-common.wgsl higgsMassOf)
export const HIGGS_MASS_FLOOR = 0.05;        // f: |φ|'s rounded tip, so m ≈ 0.05·baseMass at φ = 0
export const METRIC_PHI_CLAMP = 8;           // NaN guard on the GPU metric potential; e^{±2Φ} stays finite in f32

export const DEFAULT_DILATON_MASS = 0.05;      // m_χ (oscillation frequency)
export const DILATON_COUPLING = 0.05;          // g in L = −¼e^{gχ}F²: a body's mass gains q²(e^{−gχ} − 1) (field-common.wgsl dilatonShift)
export const DILATON_MASS_FLOOR = 0.01;       // ε/baseMass of the mass's floor where the dilaton couples (field-common.wgsl massFloor)
export const HIGGS_DILATON_COUPLING = 0.01;    // λ in V_portal = ½λφ²a² (Higgs portal)

// ── Emission ──
export const SPAWN_OFFSET_MULTIPLIER = 1.5;  // emitted quanta start this many radii from the emitter
export const SPAWN_OFFSET_FLOOR = 1;

// ── Kugelblitz Collapse ──
export const MIN_KUGELBLITZ_ENERGY = 0.2;    // minimum total quantum energy for collapse (4 × MIN_MASS)
export const MIN_KUGELBLITZ_COUNT = 4;       // minimum quantum count in collapsing node

// ── World Lines and Clocks ──
// Every particle records a world-line sample every WORLDLINE_DT of lab time into a
// ring of WORLDLINE_LEN samples (128 time units), whatever the toggles. Signal delay
// solves its light cone against it.
export const WORLDLINE_LEN = 1024;            // power of 2 (ring mask)
export const WORLDLINE_DT = 1 / 8;
export const CLOCK_PERIOD = 16;              // proper time per sweep of the clock ring
// Under Relativity with Yukawa and Radiation each body also keeps a coarse history for its own
// delayed field's tail (yukawa-react.wgsl): a displacement each unit of the world-line clock, 256 deep,
// a few periods of the gap 2π/μ₀ (DERIVATIONS §12, On a finite history)
export const YUKAWA_RING_LEN = 256;
// Each body takes this many nearest partners within 2/μ by their full delayed fields (light cone and
// tail, from their world lines and histories); the rest act at dipole order (DERIVATIONS §12, As built)
export const YUKAWA_FULL_PARTNERS = 4;
// Prescribed bodies (src/prescribed.js): at most this many at once, one workgroup's worth
export const PRESCRIBED_CAP = 256;
// GPU times are f32 relative to a rolling epoch. Once GPU time passes EPOCH_SPAN, every
// stored time shifts back by EPOCH_STEP and each world line is recentred on its tile.
export const EPOCH_SPAN = 512;
export const EPOCH_STEP = 256;

// ── GPU-Specific ──
export const GPU_SCALAR_GRID = 128;            // GPU scalar field grid resolution
export const GPU_HEATMAP_GRID = 128;           // GPU heatmap overlay resolution (tunable to 128)
export const GPU_MAX_PARTICLES = 4096;         // GPU buffer pre-allocation limit

// ── Cosmological Expansion ──
export const DEFAULT_HUBBLE = 0.01;   // H₀ of the imposed schedules, H_Λ of the Friedmann closure

// ── Domain, Viewport & Camera ──
// The domain is simulation state, independent of the window: each world sets it
// (worlds.js), DEFAULT_DOMAIN square unless it says otherwise. The window is a camera onto it.
export const DEFAULT_DOMAIN = 64;
export const WORLD_SCALE = 16;               // pixels per world unit at 100% zoom
export const ZOOM_MIN = 2;
export const ZOOM_MAX = 48;
export const WHEEL_ZOOM_IN = 1.1;
export const DESPAWN_MARGIN = 64;

// ── Input ──
export const PINCH_DEBOUNCE = 300;
export const DRAG_THRESHOLD = 4;
export const SHOOT_VELOCITY_SCALE = 0.02;

// ── Display ──
export const DISPLAY_SCALE = 100;
export const STATS_THROTTLE_MASK = 7;           // stats update every 8th frame
export const PHASE_BUFFER_LEN = 512;
export const HEATMAP_INTERVAL_MASK = 3;      // heatmap update every 4th render frame (bitmask)
export const HEATMAP_SENSITIVITY = 2;
export const HEATMAP_MAX_ALPHA = 100;
export const VELOCITY_VECTOR_SCALE = 32;

// ── Helpers ──

/**
 * A hole's radius, its isotropic photon sphere (Reissner–Nordström, spin left out; the CPU copy of
 * shared-kernel.wgsl holeRadius): 1.866M uncharged, down to M at |Q| = M, and M past extremality.
 */
export function holeRadius(M, charge) {
    if (!(M > 0)) return 0;
    const x = Math.min(Math.abs(charge) / M, 1);
    const d = (3 + Math.sqrt(9 - 8 * x * x)) / 2 - 1;
    return 0.5 * M * (d + Math.sqrt(Math.max(d * d - 1 + x * x, 0)));
}
