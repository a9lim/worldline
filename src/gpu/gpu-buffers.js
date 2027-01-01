/**
 * @fileoverview GPU buffer allocation for particle state.
 *
 * Creates and manages all GPUBuffer instances for the particle system.
 * Buffers are fixed-capacity (MAX_PARTICLES), indexed by particle slot.
 *
 * Packed struct buffers reduce storage buffer count per shader stage:
 *   ParticleState  (36 bytes) — posX,posY,velWX,velWY,mass,charge,angW,baseMass,flags
 *   ParticleAux    (20 bytes) — radius,particleId,deathTime,deathMass,deathAngVel
 *   RadiationState (24 bytes) — accumulators, display
 *   Photon         (32 bytes) — pos,vel,energy,emitterId,lifetime,flags
 *   Pion           (48 bytes) — pos,w,mass,charge,energy,emitterId,age,flags,pad
 */

import {
    WORLDLINE_LEN, YUKAWA_RING_LEN, YUKAWA_FULL_PARTNERS, GPU_MAX_PHOTONS, GPU_MAX_PIONS,
    GPU_SCALAR_GRID, GPU_MAX_LEPTONS, GPU_MAX_PARTICLES, PRESCRIBED_CAP, YUKAWA_COUPLING,
    GPU_PHOTON_RESERVE, GPU_PION_RESERVE,
} from '../config.js';
import { WL_STRIDE, WL_META_STRIDE, STATS_LAYOUT, NEAR_LAYOUT, POTENTIALS_WORDS } from './gpu-constants.js';

// Quadtree node size in bytes (20 u32 words = 80 bytes, must match tree-build.wgsl)
const QTNODE_SIZE_BYTES = 80;

// Packed struct sizes (must match common.wgsl struct definitions)
const PARTICLE_STATE_SIZE = 36;  // 9 × 4 bytes
const PARTICLE_AUX_SIZE = 24;   // 6 × 4 bytes
const RADIATION_STATE_SIZE = 24; // 6 × 4 bytes (accumulators + display)
const PHOTON_SIZE = 32;          // 8 × 4 bytes
const PION_SIZE = 48;            // 12 × 4 bytes
const MERGE_RESULT_SIZE = 32;    // 2 × vec4: x,y,energy,type + px,py,pad,pad
const DERIVED_SIZE = 32;         // 8 × f32 (ParticleDerived)
const VEC2_SIZE = 8;             // 2 × f32
const VEC4_SIZE = 16;            // 4 × f32
const ALLFORCES_SIZE = 176;      // 11 × vec4
const POOL_COUNT_SIZE = 32;      // PoolCount: 8 words

/** Indirect dispatch records a tree's sort can need (tree-build.wgsl treePlan), with room. */
export const TREE_PLAN_RECORDS = 64;

/** A tree sort's indirect dispatch records (tree-build.wgsl treePlan). */
function createTreePlan(device, label) {
    return device.createBuffer({
        label, size: 12 * TREE_PLAN_RECORDS,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
    });
}

/** The capacities the world-line store grows through (GPUPhysics._growStore), the last the cap. */
export const STORE_TIERS = [512, 1024, 2048, 4096];

/**
 * The world lines and the per-pair light-cone hints for `capacity` slots: 48 KB a slot and
 * capacity² hints, so they grow with the slots in use while everything else is allocated at
 * the cap. A slot's ring sits at the same offset at every capacity.
 * @param {GPUDevice} device
 */
export function createWorldLineStore(device, capacity) {
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    return {
        wlData: device.createBuffer({ label: 'wlData', size: WL_STRIDE * 4 * capacity * WORLDLINE_LEN, usage }),
        // Per-pair light-cone search hints (pair-force.wgsl): the bracket's distance back from
        // the last world-line point, source-major. Any value is safe; 0 means none yet.
        wlHints: device.createBuffer({ label: 'wlHints', size: 4 * capacity * capacity, usage }),
        // Each slot's coarse history for Yukawa's own delayed field (yukawa-react.wgsl): t, x, y on
        // the cover and m√(1 − v²), YUKAWA_RING_LEN deep, 4 KB a slot
        yukRing: device.createBuffer({ label: 'yukRing', size: 16 * capacity * YUKAWA_RING_LEN, usage }),
    };
}

/** @param {GPUDevice} device */
export function createParticleBuffers(device, maxParticles, storeCapacity = maxParticles) {
    const FLOAT_SIZE = 4;
    const UINT_SIZE = 4;

    // Total SoA capacity: MAX_PARTICLES * 2 to accommodate ghost entries appended after alive particles
    const soaCapacity = maxParticles * 2;

    /**
     * Helper: create a storage buffer with COPY_SRC for readback.
     * @param {string} label
     * @param {number} elementSize - bytes per element
     * @param {number} count
     */
    function storageBuffer(label, elementSize, count) {
        return device.createBuffer({
            label,
            size: elementSize * count,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
    }

    // ── Packed particle struct buffers ──

    // ParticleState (36 bytes): posX,posY,velWX,velWY,mass,charge,angW,baseMass,flags
    // Sized for particles + ghosts
    const particleState = storageBuffer('particleState', PARTICLE_STATE_SIZE, soaCapacity);

    // ParticleAux (20 bytes): radius,particleId,deathTime,deathMass,deathAngVel
    // Sized for particles + ghosts
    const particleAux = storageBuffer('particleAux', PARTICLE_AUX_SIZE, soaCapacity);

    // Packed derived state: ParticleDerived struct (32 bytes per particle)
    // Replaces: magAngMom, invMassRadSq, vel, angVel (4 buffers → 1)
    const derived = storageBuffer('derived', DERIVED_SIZE, soaCapacity);

    // χ² at each hole, for superradiance's stimulated emission (f32 per particle)
    const dilatonSq = storageBuffer('dilatonSq', FLOAT_SIZE, soaCapacity);

    // Packed AllForces struct (160 bytes per particle)
    // Replaces: forces0-5, torques, bFields, bFieldGrads, totalForce (10 buffers → 1)
    const allForces = storageBuffer('allForces', ALLFORCES_SIZE, maxParticles);

    // Particle color (u32 per particle, not packed — only used by renderer)
    const color = storageBuffer('color', UINT_SIZE, maxParticles);

    // Proper-time clocks (clocks.wgsl): τ, clock-ring phase, spoke angle θ, lapse dτ/dt
    const clocks = storageBuffer('clocks', VEC4_SIZE, maxParticles);
    // Prescribed bodies (prescribed.wgsl): a curve a slot (shared-prescribed.wgsl's record, four
    // vec4s), the prescribed slots (a count, then up to PRESCRIBED_CAP slots), and the agent's
    // four-momentum since the last stats readback
    const curves = storageBuffer('curves', 4 * VEC4_SIZE, maxParticles);
    const prescribedList = storageBuffer('prescribedList', UINT_SIZE, PRESCRIBED_CAP + 1);
    const agentAccum = storageBuffer('agentAccum', VEC4_SIZE, 1);

    // World lines (worldline.wgsl): WL_STRIDE f32 per sample, WORLDLINE_LEN samples per
    // particle (~25 MB at 512 particles), at the store's capacity, plus WL_META_STRIDE u32 of
    // ring metadata for every slot
    const { wlData, wlHints, yukRing } = createWorldLineStore(device, storeCapacity);
    const wlMeta = storageBuffer('wlMeta', WL_META_STRIDE * 4, maxParticles);

    // ── Radiation state (packed struct) ──
    // RadiationState (24 bytes): accumulators, display
    const radiationState = storageBuffer('radiationState', RADIATION_STATE_SIZE, maxParticles);

    // ── Ghost generation ──
    // Ghost particle counter (single atomic u32)
    const ghostCounter = device.createBuffer({
        label: 'ghostCounter',
        size: 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    // The largest body radius this substep, as f32 bits (ghost-gen's maxRadius; positive
    // floats order like their bits): sizes the ghost margin, the collision search and hit tests
    const radiusMax = device.createBuffer({
        label: 'radiusMax',
        size: 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    // Ghost output struct buffers (separate from particle buffers to avoid aliasing)
    // After dispatch, ghost data is copied into the main arrays at offset aliveCount.
    const ghostState = storageBuffer('ghostState', PARTICLE_STATE_SIZE, maxParticles);
    const ghostAux = storageBuffer('ghostAux', PARTICLE_AUX_SIZE, maxParticles);
    const ghostDerived = storageBuffer('ghostDerived', DERIVED_SIZE, maxParticles);

    // Ghost original index mapping (which alive particle each ghost copies)
    const ghostOriginalIdx = storageBuffer('ghostOriginalIdx', UINT_SIZE, maxParticles);


    // ── Quadtree buffers (tree-build.wgsl) ──
    // Each node is 20 u32 words = 80 bytes. The tree holds alive and retired bodies and the
    // ghosts (up to maxParticles of each), sorted into keys of a power-of-two length: binary
    // internal node i is node i and sorted body k is node nActive − 1 + k, under 2·TREE_KEYS.
    const QT_NODE_SIZE = 80; // bytes (20 x u32)
    const TREE_KEYS = Math.max(1024, 2 ** Math.ceil(Math.log2(2 * maxParticles)));
    const QT_MAX_NODES = 2 * TREE_KEYS;

    // Node buffer: flat array of u32, written atomically while the tree is built
    const qtNodeBuffer = device.createBuffer({
        label: 'qtNodes',
        size: QT_NODE_SIZE * QT_MAX_NODES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    // The number of bodies in the tree (atomic u32), counted as their keys are made
    const qtNodeCounter = device.createBuffer({
        label: 'qtNodeCounter',
        size: 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    // Bounds: the reduction (minX, minY, maxX, maxY as fixed-point i32 atomics), then the
    // padded root box (minX, minY, width, height as f32 bits), then the sort's size
    const qtBoundsBuffer = device.createBuffer({
        label: 'qtBounds',
        size: 36,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });


    // The sort's (Morton code, slot) pairs, the binary radix tree (6 u32 per internal node), and
    // the sort's indirect dispatch records (tree-build.wgsl treePlan)
    const treeKeys = storageBuffer('treeKeys', 8, TREE_KEYS);
    const treeRadix = storageBuffer('treeRadix', 24, TREE_KEYS);
    const treePlan = createTreePlan(device, 'treePlan');
    // The near zone's tree under Relativity (near-tree.wgsl, NEAR_LAYOUT): classes, the pairwise
    // list, the nodes' aggregates and every group's list, about 2.4 MB at the cap
    const nearTree = storageBuffer('nearTree', 4, NEAR_LAYOUT.words);

    // Pool management: aliveCount + freeStack + freeTop
    // Packed into one buffer: [aliveCount: u32, freeTop: u32, freeStack: u32[maxParticles]]
    const poolMgmt = storageBuffer('poolMgmt', UINT_SIZE, maxParticles + 2);

    // Stats: 128 f32 of results (read back, double-buffered), then the stats passes'
    // per-workgroup partials (STATS_LAYOUT, compute-stats.wgsl)
    const STATS_BUFFER_SIZE = 512; // 128 f32
    const statsBuffer = device.createBuffer({
        label: 'statsBuffer',
        size: STATS_LAYOUT.words * 4,
        // COPY_DST: the stats pass copies the ledger accumulators in (gpu-physics.js requestStats)
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    const statsStagingA = device.createBuffer({
        label: 'statsStagingA',
        size: STATS_BUFFER_SIZE,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const statsStagingB = device.createBuffer({
        label: 'statsStagingB',
        size: STATS_BUFFER_SIZE,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    // ── Collision buffers (Phase 3: collision detection/resolution) ──
    const collisionPairBuffer = device.createBuffer({
        label: 'collisionPairs',
        size: 8 * maxParticles,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const collisionPairCounter = device.createBuffer({
        label: 'collisionPairCounter',
        size: 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    const mergeResultBuffer = device.createBuffer({
        label: 'mergeResults',
        size: MERGE_RESULT_SIZE * maxParticles,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    const mergeResultCounter = device.createBuffer({
        label: 'mergeResultCounter',
        size: 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    const collisionClaims = device.createBuffer({
        label: 'collisionClaims',
        size: 4 * maxParticles,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });



    // Free stack for slot reuse (managed by dead GC shader)
    const freeStack = storageBuffer('freeStack', UINT_SIZE, maxParticles);
    const freeTop = device.createBuffer({
        label: 'freeTop',
        size: 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    // Each body's potentials under Relativity (potentials.wgsl; the Potentials struct)
    const potentials = storageBuffer('potentials', POTENTIALS_WORDS * 4, maxParticles);

    // Each slot's state at the end of the last substep, which the next centres its sample on
    // (worldline.wgsl): two vec4 per slot
    const wlPrev = storageBuffer('wlPrev', 32, maxParticles);

    // Each slot's Yukawa reaction between substeps (shared-structs.wgsl YukState)
    const yukState = storageBuffer('yukState', YUK_STATE_SIZE, maxParticles);

    // The step's rate since the last readback (one f32 as u32 bits, atomicMax in boris-fused.wgsl)
    const stepRateBuffer = storageBuffer('stepRate', UINT_SIZE, 1);

    // ── Pools of quanta (Phase 4: packed photon/pion structs) ──
    // Photon pool: array<Photon> (32 bytes each), the pool then its reserve (shared-emit-photon.wgsl).
    // Each count is a PoolCount (shared-structs.wgsl): the slots in use, then the escapes' totals
    const photonPool = storageBuffer('photonPool', PHOTON_SIZE, GPU_MAX_PHOTONS + GPU_PHOTON_RESERVE);
    const phCount = device.createBuffer({
        size: POOL_COUNT_SIZE,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        label: 'phCount',
    });

    // Pion pool: shared buffer for pions + leptons (48 bytes each)
    const PION_POOL_CAP = GPU_MAX_PIONS + GPU_MAX_LEPTONS;
    const pionPool = storageBuffer('pionPool', PION_SIZE, PION_POOL_CAP + GPU_PION_RESERVE);
    const piCount = device.createBuffer({
        size: POOL_COUNT_SIZE,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        label: 'piCount',
    });

    // Pion annihilation (quanta-tree.wgsl): each pion's kept proposer, then each one's partner
    const pionClaims = device.createBuffer({
        size: 8 * PION_POOL_CAP,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        label: 'pionClaims',
    });

    // Absorption claims (quanta-absorb.wgsl): per-body claim counts, then each photon's and
    // each pion-pool entry's absorber (slot + 1, or 0). Zeroed at creation; the counts are
    // cleared as they are applied and the entries rewritten by every claim pass.
    const absorbClaims = device.createBuffer({
        size: 4 * (GPU_MAX_PARTICLES + GPU_MAX_PHOTONS + PION_POOL_CAP),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        label: 'absorbClaims',
    });

    // ── Quantum tree buffers (tree-build.wgsl over tree-items-quanta.wgsl) ──
    const QUANTUM_TREE_KEYS = Math.max(1024, 2 ** Math.ceil(Math.log2(GPU_MAX_PHOTONS + PION_POOL_CAP)));
    const MAX_QUANTUM_NODES = 2 * QUANTUM_TREE_KEYS;
    const quantumTreeKeys = storageBuffer('quantumTreeKeys', 8, QUANTUM_TREE_KEYS);
    const quantumTreeRadix = storageBuffer('quantumTreeRadix', 24, QUANTUM_TREE_KEYS);
    const quantumTreePlan = createTreePlan(device, 'quantumTreePlan');
    const quantumTreeBounds = storageBuffer('quantumTreeBounds', 4, 9);
    const quantumTreeNodes = device.createBuffer({
        size: MAX_QUANTUM_NODES * QTNODE_SIZE_BYTES,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        label: 'quantumTreeNodes'
    });
    const quantumTreeCounter = device.createBuffer({
        size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        label: 'quantumTreeCounter'
    });
    const quantumVisitorFlags = device.createBuffer({
        label: 'quantumVisitorFlags',
        size: MAX_QUANTUM_NODES * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    return {
        maxParticles,
        soaCapacity,
        // Packed particle structs
        particleState, particleAux,
        // Derived (packed struct)
        derived, dilatonSq,
        // Color (separate — renderer only)
        color,
        // Clocks and world lines
        clocks, wlData, wlMeta, wlHints, yukRing, storeCapacity,
        // Prescribed bodies
        curves, prescribedList, agentAccum,
        // Forces (packed AllForces struct)
        allForces,
        // Radiation (packed RadiationState struct)
        radiationState,
        // Pool
        poolMgmt,
        // Stats
        statsBuffer, statsStagingA, statsStagingB,
        // Adaptive substepping
        stepRateBuffer,
        // Ghost generation
        ghostCounter, ghostOriginalIdx, radiusMax,
        ghostState, ghostAux, ghostDerived,
        // Quadtree (Phase 3)
        qtNodeBuffer, qtNodeCounter, qtBoundsBuffer,
        QT_MAX_NODES, TREE_KEYS, treeKeys, treeRadix, treePlan, nearTree,
        // Collision (Phase 3)
        collisionPairBuffer, collisionPairCounter,
        mergeResultBuffer, mergeResultCounter,
        collisionClaims,
        // Free stack (Phase 3: dead particle GC)
        freeStack, freeTop,
        // The potentials (Relativity), the world lines' last state
        potentials, wlPrev, yukState,
        // Photon pool (Phase 4, packed struct)
        photonPool, phCount,
        GPU_MAX_PHOTONS,
        // Pion pool (Phase 4, packed struct)
        pionPool, piCount, pionClaims, absorbClaims,
        GPU_MAX_PIONS, PION_POOL_CAP,
        // Quantum tree (Phase 4)
        quantumTreeNodes, quantumTreeCounter, quantumVisitorFlags, MAX_QUANTUM_NODES,
        QUANTUM_TREE_KEYS, quantumTreeKeys, quantumTreeRadix, quantumTreeBounds, quantumTreePlan,

        /** Destroy all buffers */
        destroy() {
            for (const key of Object.keys(this)) {
                if (this[key] && typeof this[key].destroy === 'function') {
                    this[key].destroy();
                }
            }
        }
    };
}

// ── Scalar Field Grid Buffers ──
// Default GRID_RES = 64 (matches CPU SCALAR_GRID), configurable as power-of-2
const FIELD_GRID_RES = GPU_SCALAR_GRID;
const FIELD_GRID_SQ = FIELD_GRID_RES * FIELD_GRID_RES;
/**
 * Allocate GPU buffers for one scalar field instance.
 * @param {GPUDevice} device
 * @param {string} label - 'higgs' or 'dilaton'
 * @param {number} maxParticles
 * @returns {Object} Buffer set for one field
 */
export function createFieldBuffers(device, label, maxParticles) {
    const gridBytes = FIELD_GRID_SQ * 4; // f32
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

    return {
        field:         device.createBuffer({ label: `${label}-field`,         size: gridBytes, usage }),
        fieldDot:      device.createBuffer({ label: `${label}-fieldDot`,      size: gridBytes, usage }),
        // φ̇ as a half-kick starts (copied in the encoder): its viscosity reads neighbours here,
        // not from the buffer the kick is rewriting
        fieldDotPrev:  device.createBuffer({ label: `${label}-fieldDotPrev`,  size: gridBytes, usage }),
        source:        device.createBuffer({ label: `${label}-source`,        size: gridBytes, usage }),
        // Thermal grid (Higgs only, but allocated for both to keep layout uniform)
    };
}

/**
 * Allocate the shared gravity grid both scalar fields evolve in (field-gravity.wgsl):
 * FFT scratch and the sheet Green's function, the bodies' potential (the fields' metric) with its
 * value at the last field step, the fields' potential Φ_F the bodies feel, and the mass grid.
 * @param {GPUDevice} device
 */
export function createGravityGridBuffers(device) {
    const gridBytes = FIELD_GRID_SQ * 4;
    const complexBytes = FIELD_GRID_SQ * 2 * 4; // interleaved complex f32 (re,im pairs)
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const grid = (name) => device.createBuffer({ label: `grav-${name}`, size: gridBytes, usage });
    return {
        fftA:          device.createBuffer({ label: 'grav-fftA', size: complexBytes, usage }),
        fftB:          device.createBuffer({ label: 'grav-fftB', size: complexBytes, usage }),
        greenHat:      device.createBuffer({ label: 'grav-greenHat', size: complexBytes,
                                             usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
        phiF:          grid('phiF'),          // the fields' potential, which the bodies feel
        metricPhi:     grid('metricPhi'),     // the bodies' potential, which the fields evolve in
        metricPhiPrev: grid('metricPhiPrev'),
        massGrid:      grid('massGrid'),
    };
}

/**
 * Allocate atomic grid buffer for single-pass PQS deposition.
 * Layout: atomic<i32>[FIELD_GRID_SQ] — fixed-point accumulator, cleared by finalizeDeposit.
 * @param {GPUDevice} device
 */
export function createAtomicGridBuffer(device) {
    return device.createBuffer({
        label: 'atomic-deposit-grid',
        size: FIELD_GRID_SQ * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
}

/**
 * Allocate heatmap buffers.
 * @param {GPUDevice} device
 * @param {number} gridSize - default 64 (HEATMAP_GRID)
 */
export function createHeatmapBuffers(device, gridSize = 64) {
    const bytes = gridSize * gridSize * 4;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    return {
        gravPotential:   device.createBuffer({ label: 'heatmap-grav',   size: bytes, usage }),
        elecPotential:   device.createBuffer({ label: 'heatmap-elec',   size: bytes, usage }),
        yukawaPotential: device.createBuffer({ label: 'heatmap-yukawa', size: bytes, usage }),
        magField:        device.createBuffer({ label: 'heatmap-bz',     size: bytes, usage }),  // Bz, not a potential
        elecField:       device.createBuffer({ label: 'heatmap-e',      size: bytes * 2, usage }),  // E, vec2 per cell
        blurTemp:        device.createBuffer({ label: 'heatmap-blur',   size: bytes, usage }),
        output:          device.createBuffer({ label: 'heatmap-output', size: gridSize * gridSize * 4 * 4, usage }), // RGBA u8 packed as u32
    };
}

/**
 * Allocate kugelblitz collapse event buffers.
 * KugelblitzEvent = 48 bytes (12 × f32):
 * x, y, px, py, energy, charge, angL, count, radiatedE, radiatedPx, radiatedPy, pad.
 * Max 1 event per substep.
 */
export function createKugelblitzBuffers(device) {
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    return {
        events: device.createBuffer({ label: 'kugelblitz-events', size: 48, usage }),
        counter: device.createBuffer({ label: 'kugelblitz-counter', size: 4, usage }),
    };
}

/** Torus frames draw each body's 3×3 nearest images. */
export const FRAME_IMAGES_MAX = 9;
// YukState (shared-structs.wgsl): 104 bytes and a word of each of its two partner arrays a full
// partner, rounded up to 16 as WGSL sizes the struct
export const YUK_STATE_SIZE = Math.ceil((104 + 8 * YUKAWA_FULL_PARTNERS) / 16) * 16;
export const FRAME_PARAMS_SIZE = 96;   // FrameParams (frame-slice.wgsl)
export const FRAME_STATE_SIZE = 80;    // FrameState

/**
 * Frame buffers (frame-slice.wgsl): the observer's parameters and state, and the view
 * copies of the per-particle buffers the renderer draws in a non-lab frame, one entry per
 * (slot, image).
 */
export function createFrameBuffers(device, maxParticles) {
    const n = maxParticles * FRAME_IMAGES_MAX;
    // COPY_SRC throughout, so the oracle page can read the views back
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    return {
        frameParams: device.createBuffer({ label: 'frameParams', size: FRAME_PARAMS_SIZE,
                                           usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
        frameState:  device.createBuffer({ label: 'frameState', size: FRAME_STATE_SIZE, usage: storage }),
        viewState:   device.createBuffer({ label: 'viewState',   size: n * PARTICLE_STATE_SIZE, usage: storage }),
        viewAux:     device.createBuffer({ label: 'viewAux',     size: n * PARTICLE_AUX_SIZE, usage: storage }),
        viewDerived: device.createBuffer({ label: 'viewDerived', size: n * DERIVED_SIZE, usage: storage }),
        viewClocks:  device.createBuffer({ label: 'viewClocks',  size: n * 16, usage: storage }),
    };
}

export {
    FIELD_GRID_RES, FIELD_GRID_SQ,
    PARTICLE_STATE_SIZE, PARTICLE_AUX_SIZE, RADIATION_STATE_SIZE,
    PHOTON_SIZE, PION_SIZE, DERIVED_SIZE, VEC2_SIZE, VEC4_SIZE, ALLFORCES_SIZE, POOL_COUNT_SIZE, MERGE_RESULT_SIZE,
};

/**
 * Create the uniform buffer for simulation parameters.
 * Layout matches SimUniforms struct in common.wgsl.
 */
export function createUniformBuffer(device) {
    // 256 bytes is enough for all uniforms with padding
    return device.createBuffer({
        label: 'simUniforms',
        size: 256,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
}

/**
 * Write simulation uniforms to the GPU buffer.
 * @param {GPUDevice} device
 * @param {GPUBuffer} buffer
 * @param {Object} params - Simulation parameters
 */
// Pre-allocated uniform data buffer (avoids GC pressure from per-substep allocation)
const _uniformData = new ArrayBuffer(256);
const _uniformF32 = new Float32Array(_uniformData);
const _uniformU32 = new Uint32Array(_uniformData);

export function writeFrameUniforms(device, buffer, params) {
    // Pack into pre-allocated Float32Array matching WGSL struct layout.
    // Writes the FULL 256-byte buffer — call once per frame for slow-changing fields.
    // Substep-varying fields (dt, simTime, aliveCount, particleCount, frameCount)
    // are overwritten per substep by writeSubstepUniforms().
    const f = _uniformF32;
    const u = _uniformU32;

    f[0] = params.dt || 0;
    f[1] = params.simTime || 0;
    f[2] = params.domainW || 1;
    f[3] = params.domainH || 1;
    f[4] = params.speedScale || 1;
    f[5] = params.rateLookahead || 0;
    f[6] = params.dt || 0;           // kickDt, rewritten per substep
    u[7] = params.toggles0 || 0;     // toggle bitfield 0
    u[8] = params.toggles1 || 0;     // toggle bitfield 1
    f[9] = params.yukawaCoupling ?? YUKAWA_COUPLING;
    f[10] = params.yukawaMu || 0.15;
    f[11] = params.higgsMass || 0.5;
    f[12] = params.dilatonMass || 0.05;
    u[13] = params.boundaryMode || 0;
    u[14] = params.topologyMode || 0;
    u[15] = params.collisionMode || 0;
    u[16] = params.maxParticles || 4096;
    u[17] = params.aliveCount || 0;
    // External fields (Phase 2)
    f[18] = params.extGravity || 0;
    f[19] = params.extGravityAngle || 0;
    f[20] = params.extElectric || 0;
    f[21] = params.extElectricAngle || 0;
    f[22] = params.extBz || 0;
    f[23] = params.bounceFriction ?? 0.4;
    // Precomputed external field directions (use cached trig from setToggles)
    f[24] = params.extGx ?? ((params.extGravity || 0) * Math.cos(params.extGravityAngle || 0));
    f[25] = params.extGy ?? ((params.extGravity || 0) * Math.sin(params.extGravityAngle || 0));
    f[26] = params.extEx ?? ((params.extElectric || 0) * Math.cos(params.extElectricAngle || 0));
    f[27] = params.extEy ?? ((params.extElectric || 0) * Math.sin(params.extElectricAngle || 0));
    f[28] = params.dilatonCoupling || 0.05;
    f[29] = params.higgsCoupling || 1.0;
    u[30] = params.particleCount || 0;  // actual alive particle count for dispatch sizing
    f[31] = params.bhTheta;            // the body tree's opening angle (GPUPhysics.forceSum.theta)
    u[32] = params.frameCount || 0;    // frameCount field in SimUniforms
    f[33] = params.scaleA || 1;        // cosmological scale factor
    f[34] = params.hubble || 0;        // the frame's Hubble rate

    device.queue.writeBuffer(buffer, 0, _uniformData);
}

// Pre-allocated scratch for per-substep partial uniform writes (avoids GC)
const _substepF32 = new Float32Array(1);
const _substepU32 = new Uint32Array(1);

// Byte offsets of substep-varying fields within SimUniforms (index * 4)
export const UNIFORM_DT_OFFSET = 0;    // f[0]
const UNIFORM_SIMTIME_OFFSET = 4;      // f[1]
const UNIFORM_KICK_OFFSET = 24;        // f[6]
const UNIFORM_ALIVE_OFFSET = 68;       // u[17]
const UNIFORM_PCOUNT_OFFSET = 120;     // u[30]
const UNIFORM_FRAME_OFFSET = 128;      // u[32]
export const UNIFORM_RADIUS_MAX_OFFSET = 140;   // f[35], filled on the GPU (copyBufferToBuffer)

/**
 * Write only the 5 substep-varying fields at their byte offsets within the
 * existing SimUniforms buffer. Avoids re-uploading the full 256 bytes per substep.
 */
export function writeSubstepUniforms(device, buffer, dt, kickDt, simTime, aliveCount, particleCount, frameCount) {
    _substepF32[0] = dt;
    device.queue.writeBuffer(buffer, UNIFORM_DT_OFFSET, _substepF32);
    _substepF32[0] = kickDt;
    device.queue.writeBuffer(buffer, UNIFORM_KICK_OFFSET, _substepF32);
    _substepF32[0] = simTime;
    device.queue.writeBuffer(buffer, UNIFORM_SIMTIME_OFFSET, _substepF32);
    _substepU32[0] = aliveCount;
    device.queue.writeBuffer(buffer, UNIFORM_ALIVE_OFFSET, _substepU32);
    _substepU32[0] = particleCount;
    device.queue.writeBuffer(buffer, UNIFORM_PCOUNT_OFFSET, _substepU32);
    _substepU32[0] = frameCount;
    device.queue.writeBuffer(buffer, UNIFORM_FRAME_OFFSET, _substepU32);
}
