// ── The near zone's tree, as its passes read it (near-tree.wgsl writes it) ──
// Requires: var<storage, read_write> near: array<u32>, laid out by NEAR_LAYOUT (gpu-constants.js).
// A list entry is a tree source (NEAR_LEAF | its slot) or an internal node of the bodies' tree,
// whose aggregates sum the tree sources under it.

const NEAR_MODE: u32 = 0u;     // 1 while the tree sums the near zone (gpu-physics.js writes it)
const NEAR_PAIRS: u32 = 1u;    // the pairwise list's length
const NEAR_ITEMS: u32 = 2u;    // the tree's items, their slots in sorted order at NEAR_ORDER_AT
const NEAR_LEAF: u32 = 0x80000000u;
const NEAR_NO_SLOT: u32 = 0xFFFFFFFFu;

// A slot's class (NEAR_CLASS_AT + slot)
const NEAR_NONE: u32 = 0u;
const NEAR_TREE: u32 = 1u;      // alive, of mass, established, neutral where Coulomb acts
const NEAR_PAIRWISE: u32 = 2u;  // every other source: summed pairwise, from its own state

// An internal node's aggregates (f32 words), over its tree sources
const AG_M: u32 = 0u;     // Σm, the bare masses Yukawa's Y reads (rewritten at the midpoint)
const AG_CX: u32 = 1u;    // the centre of mass (at the midpoint, carried half the substep)
const AG_CY: u32 = 2u;
const AG_J: u32 = 3u;     // ΣJ, the spins' angular momenta
const AG_YMU: u32 = 4u;   // Σm μ, Yukawa's range mass-weighted (yukawaMuOf), so a node has its mean
const AG_N: u32 = 5u;     // how many
const AG_PX: u32 = 6u;    // ΣM u at the force's time; at the midpoint, of the kicked momenta
const AG_PY: u32 = 7u;
const AG_PHI: u32 = 8u;   // the M^g-weighted means of Φ and Ψ at the force's time
const AG_PSI: u32 = 9u;
const AG_LAM: u32 = 10u;  // Σλ, Σκ: the static force's weights
const AG_KAP: u32 = 11u;
const AG_MU: u32 = 12u;   // Σμ
const AG_Q: u32 = 13u;    // Σq
const AG_R: u32 = 14u;    // the largest radius, the kernel's half-width for the node
// Yukawa's dressing (potentials.wgsl), whose source terms are linear in these:
const AG_NUVX: u32 = 15u; // Σν v at the force's time; at the midpoint, of the kicked momenta
const AG_NUVY: u32 = 16u;
const AG_YLAM: u32 = 17u; // ΣΛ, ΣΛv: the static force's weights
const AG_YLAMV: u32 = 18u;
const AG_MD: u32 = 19u;   // ΣM, the inertias the velocity terms read (Σm without Yukawa; at the midpoint, its dressing)
const AG_MG: u32 = 20u;   // ΣM^g, gravity's charges (ΣM without gravity; Σm without Yukawa)
const AG_M2: u32 = 21u;   // Σm², the clouds' remainder (with Yukawa)
const AG_LAMZ: u32 = 22u; // ΣΛ_Z, the clouds' static weight (with gravity and Yukawa)

fn nearAgg(node: u32, w: u32) -> f32 { return bitcast<f32>(near[NEAR_AGG_AT + node * NEAR_AGG + w]); }

/** Group g's list entry e, and its length. */
fn nearEntry(g: u32, e: u32) -> u32 { return near[NEAR_LIST_AT + g * NEAR_CAP + e]; }
fn nearListLen(g: u32) -> u32 { return near[NEAR_LEN_AT + g]; }

/**
 * Source e of group g's sum: its list, then the pairwise list. Returns (slot, node), one of them
 * NEAR_NO_SLOT.
 */
fn nearSourceAt(g: u32, e: u32) -> vec2<u32> {
    let len = nearListLen(g);
    if (e >= len) { return vec2(near[NEAR_PAIR_AT + e - len], NEAR_NO_SLOT); }
    let code = nearEntry(g, e);
    if ((code & NEAR_LEAF) != 0u) { return vec2(code & ~NEAR_LEAF, NEAR_NO_SLOT); }
    return vec2(NEAR_NO_SLOT, code);
}
