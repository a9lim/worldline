/**
 * @fileoverview GPU constants generator — single source of truth for WGSL constants.
 *
 * buildWGSLConstants() generates a WGSL const declaration block from config.js
 * exports + _PALETTE hex→RGB conversions. Prepended to all shaders at compile time.
 *
 * paletteRGB() delegates to _parseHex() from shared-tokens.js for hex→RGB conversion.
 */

import {
    INERTIA_K, MAG_MOMENT_K, TIDAL_STRENGTH,
    DILATON_COUPLING, DILATON_MASS_FLOOR, HIGGS_DILATON_COUPLING, HIGGS_MASS_FLOOR, GPU_EPSILON,
    PI, TWO_PI,
    QUANTUM_SOFTENING_SQ, QUANTUM_MIN_AGE, STEP_ETA_ACCEL, STEP_ETA_TURN, STEP_ETA_DAMP, STEP_ETA_TIDE,
    MIN_MASS, PHOTON_QUANTUM, ELECTRON_MASS,
    PION_HALF_LIFE, CHARGED_PION_HALF_LIFE, CHARGE_QUANTUM, MIN_KUGELBLITZ_ENERGY, MIN_KUGELBLITZ_COUNT,
    QUANTUM_THETA_SQ,
    VELOCITY_VECTOR_SCALE,
    GPU_MAX_PHOTONS, GPU_MAX_PIONS, PHOTON_CULL_AGE, MAX_REJECTION_SAMPLES, GPU_MAX_LEPTONS, LEPTON_CULL_AGE,
    GPU_PHOTON_RESERVE, GPU_PION_RESERVE,
    SPAWN_OFFSET_MULTIPLIER, SPAWN_OFFSET_FLOOR, ABERRATION_THRESHOLD,
    WORLDLINE_LEN, YUKAWA_RING_LEN, YUKAWA_FULL_PARTNERS, WORLDLINE_DT, CLOCK_PERIOD, PRESCRIBED_CAP,
    FIELD_EXCITATION_SIGMA, METRIC_PHI_CLAMP, SHEET_THICKNESS_SQ,
    COL_PASS, COL_MERGE, COL_BOUNCE,
    BOUND_DESPAWN, BOUND_BOUNCE, BOUND_LOOP,
    TORUS, KLEIN, RP2,
    GPU_SCALAR_GRID,
    GPU_HEATMAP_GRID, GPU_MAX_PARTICLES, MAX_SPEED_RATIO,
    DESPAWN_MARGIN,
} from '../config.js';

const _PAL = window._PALETTE;

/**
 * Convert a hex color string (#RRGGBB) to normalized [r, g, b] floats (0–1).
 * Delegates to _parseHex() from shared-tokens.js.
 * @param {string} hex
 * @returns {[number, number, number]}
 */
export const paletteRGB = window._parseHex;

/**
 * Bodies per workgroup in the O(N²) per-body sums (pair-force.wgsl, clocks.wgsl), each with
 * 256 / this threads splitting its sources; such a pass dispatches ceil(N / this) workgroups.
 */
export const OBSERVERS_PER_GROUP = 8;

/**
 * The stats buffer (compute-stats.wgsl), in f32 words: 128 words of results, then each stats
 * pass's per-workgroup partials, which statsReduce adds in a fixed order. Bodies are 64 to a
 * workgroup, the pairs OBSERVERS_PER_GROUP rows, the field 256 cells, the ledger 64 slots of
 * the largest pool; `*Groups` are the most workgroups each pass dispatches.
 */
export const STATS_LAYOUT = (() => {
    const ledgerGroups = Math.ceil(Math.max(GPU_MAX_PHOTONS + GPU_PHOTON_RESERVE,
        GPU_MAX_PIONS + GPU_MAX_LEPTONS + GPU_PION_RESERVE, GPU_MAX_PARTICLES) / 64);
    const bodyGroups = Math.ceil(GPU_MAX_PARTICLES / 64);
    const peGroups = Math.ceil(GPU_MAX_PARTICLES / OBSERVERS_PER_GROUP);
    const fieldGroups = Math.ceil(GPU_SCALAR_GRID * GPU_SCALAR_GRID / 256);
    const ledger = 128;                          // 8 words a workgroup
    const body = ledger + ledgerGroups * 8;      // 16
    const pe = body + bodyGroups * 16;           // 8
    const field = pe + peGroups * 8;             // 8
    return { ledgerGroups, bodyGroups, peGroups, fieldGroups, ledger, body, pe, field, words: field + fieldGroups * 8 };
})();

/** f32 words of a body's Potentials (shared-structs.wgsl): the potentials buffer's stride. */
export const POTENTIALS_WORDS = 22;

/**
 * The near zone's tree buffer (near-tree.wgsl, read by potentials.wgsl and pair-force.wgsl), in
 * u32 words: a header (the mode gpu-physics.js writes, the pairwise list's length, the tree's
 * item count), then each slot's class, the pairwise list, the items in sorted order, each
 * group's list length, every internal node's aggregates (AGG f32 words) and each group's list,
 * room for every item since a list holds at most one entry per tree source. Bodies walk in
 * groups of GROUP consecutive in sorted order; the tree runs only on open domains, where the
 * items are the bodies' slots, so CAP bounds them.
 */
export const NEAR_LAYOUT = (() => {
    const cap = GPU_MAX_PARTICLES, group = 32, groups = Math.ceil(cap / group), agg = 23;
    const classAt = 4, pairAt = classAt + cap, orderAt = pairAt + cap, lenAt = orderAt + cap;
    const aggAt = lenAt + groups, listAt = aggAt + cap * agg;
    return { cap, group, groups, agg, mode: 0, classAt, pairAt, orderAt, lenAt, aggAt, listAt,
             words: listAt + groups * cap };
})();

/** Format a float for WGSL (always includes decimal point). */
function wf(v) {
    const s = String(v);
    return s.includes('.') || s.includes('e') ? s : s + '.0';
}

/** Format a vec3f from [r,g,b] array. */
function wv3(rgb) {
    return `vec3f(${wf(rgb[0])}, ${wf(rgb[1])}, ${wf(rgb[2])})`;
}

let _cached = null;

/**
 * Build WGSL constants block from config.js + _PALETTE.
 * Called once at GPU init, result is cached.
 * @returns {string} WGSL const declarations
 */
export function buildWGSLConstants() {
    if (_cached) return _cached;

    // Grid derived constants
    const GRID = GPU_SCALAR_GRID;
    const GRID_SQ = GRID * GRID;
    const GRID_LAST = GRID - 1;
    const HGRID = GPU_HEATMAP_GRID;
    const HGRID_SQ = HGRID * HGRID;

    // The shared inks, one light/dark pair each (INK_<NAME>_L / _D), and
    // graphite, the neutral data hue (the theme's textMuted)
    const inkConsts = Object.keys(_PAL.light.inks).map(k => {
        const n = k.toUpperCase();
        return `const INK_${n}_L: vec3f = ${wv3(paletteRGB(_PAL.light.inks[k]))};\n` +
               `const INK_${n}_D: vec3f = ${wv3(paletteRGB(_PAL.dark.inks[k]))};`;
    }).join('\n') + `\nconst INK_GRAPHITE_L: vec3f = ${wv3(paletteRGB(_PAL.light.textMuted))};` +
        `\nconst INK_GRAPHITE_D: vec3f = ${wv3(paletteRGB(_PAL.dark.textMuted))};`;

    // Theme colors
    const textLight = paletteRGB(_PAL.light.text);
    const textDark = paletteRGB(_PAL.dark.text);
    const lightAccent = paletteRGB(_PAL.light.accent);
    const canvasLight = paletteRGB(_PAL.light.canvas);
    const canvasDark = paletteRGB(_PAL.dark.canvas);
    const darkAccent = paletteRGB(_PAL.dark.accent);

    _cached = `// ── Auto-generated from config.js + _PALETTE ──

// Physics constants
const INERTIA_K: f32 = ${wf(INERTIA_K)};
const MAG_MOMENT_K: f32 = ${wf(MAG_MOMENT_K)};
const TIDAL_STRENGTH: f32 = ${wf(TIDAL_STRENGTH)};
const DILATON_COUPLING: f32 = ${wf(DILATON_COUPLING)};
const DILATON_MASS_FLOOR: f32 = ${wf(DILATON_MASS_FLOOR)};
const HIGGS_DILATON_COUPLING: f32 = ${wf(HIGGS_DILATON_COUPLING)};
const HIGGS_MASS_FLOOR: f32 = ${wf(HIGGS_MASS_FLOOR)};
const EPSILON: f32 = ${wf(GPU_EPSILON)};
const PI: f32 = 3.14159265358979;
const TWO_PI: f32 = 6.28318530717959;
const HALF_PI: f32 = 1.5707963268;
const LN2: f32 = 0.693147180559945;
const QUANTUM_SOFTENING_SQ: f32 = ${wf(QUANTUM_SOFTENING_SQ)};
const QUANTUM_MIN_AGE_TIME: f32 = ${wf(QUANTUM_MIN_AGE)};
const STEP_RATE_ACCEL: f32 = ${wf(1 / STEP_ETA_ACCEL)};
const STEP_RATE_TURN: f32 = ${wf(1 / STEP_ETA_TURN)};
const STEP_RATE_DAMP: f32 = ${wf(1 / STEP_ETA_DAMP)};
const STEP_RATE_TIDE: f32 = ${wf(1 / STEP_ETA_TIDE)};
const STATS_LEDGER_PART: u32 = ${STATS_LAYOUT.ledger}u;
const STATS_LEDGER_GROUPS: u32 = ${STATS_LAYOUT.ledgerGroups}u;
const STATS_BODY_PART: u32 = ${STATS_LAYOUT.body}u;
const STATS_PE_PART: u32 = ${STATS_LAYOUT.pe}u;
const STATS_FIELD_PART: u32 = ${STATS_LAYOUT.field}u;
const STATS_FIELD_GROUPS: u32 = ${STATS_LAYOUT.fieldGroups}u;
const MIN_MASS: f32 = ${wf(MIN_MASS)};
const PHOTON_QUANTUM: f32 = ${wf(PHOTON_QUANTUM)};
const SCHWINGER_E_CR: f32 = ELECTRON_MASS * ELECTRON_MASS / CHARGE_QUANTUM;  // m_e²/e
const SCHWINGER_COEFF: f32 = CHARGE_QUANTUM * CHARGE_QUANTUM / (PI * PI);     // e²/π² (rate×area baked in)
const ELECTRON_MASS: f32 = ${wf(ELECTRON_MASS)};
const CHARGE_QUANTUM: f32 = ${wf(CHARGE_QUANTUM)};
const MAX_SPEED_RATIO: f32 = ${wf(MAX_SPEED_RATIO)};
const PION_HALF_LIFE: f32 = ${wf(PION_HALF_LIFE)};
const CHARGED_PION_HALF_LIFE: f32 = ${wf(CHARGED_PION_HALF_LIFE)};
const QUANTUM_THETA_SQ: f32 = ${wf(QUANTUM_THETA_SQ)};
const VELOCITY_VECTOR_SCALE: f32 = ${wf(VELOCITY_VECTOR_SCALE)};

// Capacity constants
const MAX_PARTICLES: u32 = ${GPU_MAX_PARTICLES}u;
// The near zone's tree buffer (NEAR_LAYOUT in gpu-constants.js; shared-near.wgsl)
const NEAR_CAP: u32 = ${NEAR_LAYOUT.cap}u;
const NEAR_GROUP: u32 = ${NEAR_LAYOUT.group}u;
const NEAR_AGG: u32 = ${NEAR_LAYOUT.agg}u;
const NEAR_CLASS_AT: u32 = ${NEAR_LAYOUT.classAt}u;
const NEAR_PAIR_AT: u32 = ${NEAR_LAYOUT.pairAt}u;
const NEAR_ORDER_AT: u32 = ${NEAR_LAYOUT.orderAt}u;
const NEAR_LEN_AT: u32 = ${NEAR_LAYOUT.lenAt}u;
const NEAR_AGG_AT: u32 = ${NEAR_LAYOUT.aggAt}u;
const NEAR_LIST_AT: u32 = ${NEAR_LAYOUT.listAt}u;
const MAX_PHOTONS: u32 = ${GPU_MAX_PHOTONS}u;
const MAX_PIONS: u32 = ${GPU_MAX_PIONS}u;
const MAX_LEPTONS: u32 = ${GPU_MAX_LEPTONS}u;
const LEPTON_CULL_AGE: f32 = ${wf(LEPTON_CULL_AGE)};
const PION_POOL_CAP: u32 = ${GPU_MAX_PIONS + GPU_MAX_LEPTONS}u;
// Each pool's reserve past its cap (shared-emit-*.wgsl), and a quantum's flags: live; a charge's
// light under Relativity, which its field has already delivered to other charges (they let it
// pass); waiting in the reserve, drifting until the pack admits it
const PHOTON_RESERVE: u32 = ${GPU_PHOTON_RESERVE}u;
const PION_RESERVE: u32 = ${GPU_PION_RESERVE}u;
const QUANTUM_ALIVE: u32 = 1u;
const PHOTON_THROUGH: u32 = 2u;
const QUANTUM_WAITING: u32 = 4u;
const PHOTON_CULL_AGE: f32 = ${wf(PHOTON_CULL_AGE)};
const MAX_REJECTION_SAMPLES: u32 = ${MAX_REJECTION_SAMPLES}u;
const SPAWN_OFFSET_MUL: f32 = ${wf(SPAWN_OFFSET_MULTIPLIER)};
const SPAWN_OFFSET_FLOOR: f32 = ${wf(SPAWN_OFFSET_FLOOR)};
const ABERRATION_THRESHOLD: f32 = ${wf(ABERRATION_THRESHOLD)};
const ABERRATION_CLAMP_MIN: f32 = 0.01;
const ABERRATION_CLAMP_MAX: f32 = 100.0;
// Liénard–Wiechert beaming floor: κ = 1 − n̂·β ≥ 0.01^(1/3), so 1/κ³ ≤ 100 like the aberration clamp
const LW_KAPPA_MIN: f32 = 0.21544347;

// Grid constants
const GRID: u32 = ${GRID}u;
const GRID_SQ: u32 = ${GRID_SQ}u;
const GRID_LAST: u32 = ${GRID_LAST}u;
const FIELD_EXCITATION_SIGMA: f32 = ${wf(FIELD_EXCITATION_SIGMA)};
const METRIC_PHI_CLAMP: f32 = ${wf(METRIC_PHI_CLAMP)};
const SHEET_THICKNESS_SQ: f32 = ${wf(SHEET_THICKNESS_SQ)};
const HGRID: u32 = ${HGRID}u;
const HGRID_SQ: u32 = ${HGRID_SQ}u;

// World lines (worldline.wgsl documents the sample layout) and clocks
const WL_LEN: u32 = ${WORLDLINE_LEN}u;
const WL_MASK: u32 = ${WORLDLINE_LEN - 1}u;
const YUK_LEN: u32 = ${YUKAWA_RING_LEN}u;
const YUK_FULL: u32 = ${YUKAWA_FULL_PARTNERS}u;
const WL_DT: f32 = ${wf(WORLDLINE_DT)};
const WL_STRIDE: u32 = 12u;
// A world line's curve keeps its speed below this, squared (shared-worldline.wgsl wlFit)
const WL_VMAX_SQ: f32 = 0.999999;
// Meta: writeIdx, count, creationTime (f32 bits), generation, deck flips (bit 0 x, bit 1 y),
// deck offset x, y (f32 bits), _pad. The deck maps the wrapped position onto the covering plane.
const WL_META_STRIDE: u32 = 8u;
// Bodies per workgroup in the O(N²) per-body sums (pair-force, clocks), 256 / this threads each
const OBSERVERS_PER_GROUP: u32 = ${OBSERVERS_PER_GROUP}u;
const CLOCK_PERIOD: f32 = ${wf(CLOCK_PERIOD)};

// Boundary mode enums
const BOUND_DESPAWN: u32 = ${BOUND_DESPAWN}u;
const BOUND_BOUNCE: u32 = ${BOUND_BOUNCE}u;
const BOUND_LOOP: u32 = ${BOUND_LOOP}u;

// Topology enums (both naming conventions)
const TOPO_TORUS: u32 = ${TORUS}u;
const TOPO_KLEIN: u32 = ${KLEIN}u;
const TOPO_RP2: u32 = ${RP2}u;
const TORUS: u32 = ${TORUS}u;
const KLEIN: u32 = ${KLEIN}u;
const RP2: u32 = ${RP2}u;

// Collision mode enums
const COL_PASS: u32 = ${COL_PASS}u;
const COL_MERGE: u32 = ${COL_MERGE}u;
const COL_BOUNCE: u32 = ${COL_BOUNCE}u;

// Particle flag bits (standardized FLAG_* prefix)
const FLAG_ALIVE: u32 = 1u;
const FLAG_RETIRED: u32 = 2u;
const FLAG_ANTIMATTER: u32 = 4u;
const FLAG_BH: u32 = 8u;
const FLAG_GHOST: u32 = 16u;
const FLAG_WL_BREAK: u32 = 32u;   // a merge jumped this body: its world line records a break
const FLAG_DEATH_HIST: u32 = 64u;
const FLAG_PRESCRIBED: u32 = 128u;  // its world line is given (prescribed.wgsl): it responds to nothing
// Retired by a merge, its mass now in the survivor's: its near-zone gravity stops at once (the
// survivor carries it), while its world line's charge acts on until its last light passes
const FLAG_ABSORBED: u32 = 256u;
// A merge put it where the Higgs's mass ratio isn't known (its centre of mass): the next mass pass
// keeps its mass and sets baseMass from the fields there (field-forces.wgsl fieldMass)
const FLAG_REBASE: u32 = 512u;
const PRESCRIBED_CAP: u32 = ${PRESCRIBED_CAP}u;

// Toggle bit constants (toggles0)
const GRAVITY_BIT: u32 = 1u;
const COULOMB_BIT: u32 = 2u;
const MAGNETIC_BIT: u32 = 4u;
const GRAVITOMAG_BIT: u32 = 8u;
const RELATIVITY_BIT: u32 = 32u;
const SPIN_ORBIT_BIT: u32 = 64u;
const RADIATION_BIT: u32 = 128u;
const BLACK_HOLE_BIT: u32 = 256u;
const EXPANSION_BIT: u32 = 1024u;
const YUKAWA_BIT: u32 = 2048u;
const HIGGS_BIT: u32 = 4096u;
const DILATON_BIT: u32 = 8192u;
const QUANTA_INTER_BIT: u32 = 32768u;

// Toggle bit constants (toggles1)
const FIELD_GRAV_BIT: u32 = 1u;
const HERTZ_BOUNCE_BIT: u32 = 2u;

// Boundary
const DESPAWN_MARGIN: f32 = ${wf(DESPAWN_MARGIN)};

// Kugelblitz collapse
const MIN_KUGELBLITZ_ENERGY: f32 = ${wf(MIN_KUGELBLITZ_ENERGY)};
const MIN_KUGELBLITZ_COUNT: u32 = ${MIN_KUGELBLITZ_COUNT}u;
// A quantum tree leaf names a pion or lepton as its pool index with this bit (tree-items-quanta.wgsl)
const QUANTUM_PION_TAG: u32 = 0x40000000u;

// Palette colors
${inkConsts}

// Theme colors
const COLOR_TEXT_LIGHT: vec3f = ${wv3(textLight)};
const COLOR_TEXT_DARK: vec3f = ${wv3(textDark)};
const COLOR_ACCENT_LIGHT: vec3f = ${wv3(lightAccent)};
const COLOR_ACCENT_DARK: vec3f = ${wv3(darkAccent)};
const COLOR_CANVAS_LIGHT: vec3f = ${wv3(canvasLight)};
const COLOR_CANVAS_DARK: vec3f = ${wv3(canvasDark)};
// A horizon is the darkest thing on the page in both themes: the text ink on the light
// ground, and below the dark ground's own value on the dark one
const COLOR_VOID_DARK: vec3f = vec3f(0.016, 0.016, 0.016);

`;
    return _cached;
}

// ── JS-side toggle bit constants (must match WGSL block above) ──

// toggles0
export const GRAVITY_BIT     = 1;
export const COULOMB_BIT     = 2;
export const MAGNETIC_BIT    = 4;
export const GRAVITOMAG_BIT  = 8;
export const RELATIVITY_BIT  = 32;
export const SPIN_ORBIT_BIT  = 64;
export const RADIATION_BIT   = 128;
export const BLACK_HOLE_BIT  = 256;
export const EXPANSION_BIT   = 1024;
export const YUKAWA_BIT      = 2048;
export const HIGGS_BIT       = 4096;
export const DILATON_BIT       = 8192;
export const QUANTA_INTER_BIT = 32768;

// toggles1
export const FIELD_GRAV_BIT_T1 = 1;
export const HERTZ_BOUNCE_BIT_T1 = 2;

// Particle flags the host sets (the WGSL block above has them all)
export const FLAG_PRESCRIBED = 128;

// World-line buffer layout (must match the WGSL block above)
export const WL_STRIDE = 12;
export const WL_META_STRIDE = 8;
