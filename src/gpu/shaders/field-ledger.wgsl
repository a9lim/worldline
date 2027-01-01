// ─── The scalar fields in expansion's energy ledger ───
// A field's slab energy is a·E, E = Σ(½φ̇² + ½|∇φ|² + V)·cellArea on the comoving grid
// (cosmology.js). Expansion changes it two ways, and this pass books both into
// cosmoAccum[0] (the energy expansion took; f32 bits, compare-and-swap):
//   modes 0 and 2, every substep: around hubbleFriction (field-evolve.wgsl), +a·K before and
//                            −a·K after, so W gets exactly the kinetic energy friction removed
//   mode 1, at each stretch: cells ×r², gradients² ×1/r², thickness ×r, so the slab energy
//                            changes by a[(r³ − 1)(K + V) + (r − 1)G]
// Together these give d(ρa³) = −3HP·a³ dt for a homogeneous field. One workgroup sums the
// grid from the live state, so nothing lags a readback. (K and V here are the grid's own;
// the gradient term uses wrapped central differences, which the evolution's 5-point
// Laplacian doesn't share exactly, so G's booking is approximate.)
//
// The Higgs's quench is the fields' one open system, booked into cosmoAccum[7] (the energy the
// quench took from the field) in the ledger's own weights, a·½e^{−4Φ}φ̇² and a·e^{−2Φ}V:
//   mode 3, before the substep's field step: the ramp's step, ε moving by dEps at fixed φ,
//           takes ½μ²·dEps·Σe^{−2Φ}φ² (V's explicit dependence on ε); and, while the bath runs,
//           +a·K before it
//   mode 4, after the bath: −a·K, so the pair books exactly what friction and noise exchanged
// The kicks between ε's steps hold the energy at fixed ε, so together these close the field's
// energy through the quench.

struct LedgerUniforms {
    mode: u32,          // 0 before friction, 2 after it, 1 stretch; 3 and 4 the quench
    higgsOn: u32,
    dilatonOn: u32,
    flags: u32,         // the quench's modes: bit 0 the metric's weights (gravity), bit 1 the bath runs
    scaleA: f32,        // a when the step began
    ratio: f32,         // stretch: a_new/a_old
    dEps: f32,          // mode 3: ε's step since the last substep's
    cellArea: f32,
    invCellWSq: f32,
    invCellHSq: f32,
    higgsMass: f32,
    dilatonMass: f32,
    higgsQuench: f32,   // ε the Higgs was last stepped at: V's mass term is ε·μ²
    _pad2: f32, _pad3: f32, _pad4: f32,
};

@group(0) @binding(0) var<uniform> lu: LedgerUniforms;
@group(0) @binding(1) var<storage, read> higgsField: array<f32>;
@group(0) @binding(2) var<storage, read> higgsFieldDot: array<f32>;
@group(0) @binding(3) var<storage, read> dilatonField: array<f32>;
@group(0) @binding(4) var<storage, read> dilatonFieldDot: array<f32>;
@group(0) @binding(5) var<storage, read_write> cosmoAccum: array<atomic<u32>>;
// The bodies' potential the fields evolve in (field-gravity.wgsl), read under flags bit 0
@group(0) @binding(6) var<storage, read> metricPhi: array<f32>;

const FL_WG: u32 = 256u;
var<workgroup> shK: array<f32, FL_WG>;
var<workgroup> shG: array<f32, FL_WG>;
var<workgroup> shV: array<f32, FL_WG>;

fn wrapIdx(ix: i32, iy: i32) -> u32 {
    let g = i32(GRID);
    return u32(((iy % g) + g) % g) * GRID + u32(((ix % g) + g) % g);
}

/**
 * ½|∇φ|² over the cell's east and south edges: summed over the grid, the energy whose derivative
 * is the field step's 5-point Laplacian (periodic: expansion always runs on the torus).
 */
fn gradEnergy(ix: i32, iy: i32, isHiggs: bool) -> f32 {
    var dx: f32;
    var dy: f32;
    if (isHiggs) {
        let f0 = higgsField[wrapIdx(ix, iy)];
        dx = higgsField[wrapIdx(ix + 1, iy)] - f0;
        dy = higgsField[wrapIdx(ix, iy + 1)] - f0;
    } else {
        let f0 = dilatonField[wrapIdx(ix, iy)];
        dx = dilatonField[wrapIdx(ix + 1, iy)] - f0;
        dy = dilatonField[wrapIdx(ix, iy + 1)] - f0;
    }
    return 0.5 * (dx * dx * lu.invCellWSq + dy * dy * lu.invCellHSq);
}

/** The quench's modes: the Higgs's weighted K (mode 3 under the bath, and 4) and Σe^{−2Φ}φ². */
fn quenchSums(lid: u32) -> vec2<f32> {
    var K = 0.0;
    var S = 0.0;
    let gravOn = (lu.flags & 1u) != 0u;
    for (var idx = lid; idx < GRID * GRID; idx += FL_WG) {
        var e2 = 1.0;
        if (gravOn) { e2 = exp(-2.0 * clamp(metricPhi[idx], -METRIC_PHI_CLAMP, METRIC_PHI_CLAMP)); }
        let phi = higgsField[idx];
        let fd = higgsFieldDot[idx];
        K += 0.5 * e2 * e2 * fd * fd;
        S += e2 * phi * phi;
    }
    return vec2(K, S);
}

fn accumulate(slot: u32, work: f32) {
    if (work == 0.0 || work != work) { return; }
    var old = atomicLoad(&cosmoAccum[slot]);
    loop {
        let res = atomicCompareExchangeWeak(&cosmoAccum[slot], old, bitcast<u32>(bitcast<f32>(old) + work));
        if (res.exchanged) { break; }
        old = res.old_value;
    }
}

@compute @workgroup_size(FL_WG)
fn fieldLedger(@builtin(local_invocation_index) lid: u32) {
    if (lu.mode >= 3u) {
        let q = quenchSums(lid);
        shK[lid] = q.x;
        shG[lid] = q.y;
        workgroupBarrier();
        for (var s = FL_WG / 2u; s > 0u; s >>= 1u) {
            if (lid < s) {
                shK[lid] += shK[lid + s];
                shG[lid] += shG[lid + s];
            }
            workgroupBarrier();
        }
        // One thread books it; the return stays uniform (a lane's early return would put the
        // old modes' barriers below under non-uniform control flow)
        if (lid == 0u) {
            let aA = lu.scaleA * lu.cellArea;
            let muSqH = 0.5 * lu.higgsMass * lu.higgsMass;
            var work: f32;
            if (lu.mode == 3u) {
                work = aA * 0.5 * muSqH * lu.dEps * shG[0];
                if ((lu.flags & 2u) != 0u) { work += aA * shK[0]; }
            } else {
                work = -aA * shK[0];
            }
            accumulate(7u, work);
        }
        return;
    }
    var K = 0.0;
    var G = 0.0;
    var V = 0.0;
    let muSqH = 0.5 * lu.higgsMass * lu.higgsMass;
    let mASq = lu.dilatonMass * lu.dilatonMass;
    for (var idx = lid; idx < GRID * GRID; idx += FL_WG) {
        let ix = i32(idx % GRID);
        let iy = i32(idx / GRID);
        if (lu.higgsOn != 0u) {
            let phi = higgsField[idx];
            let fd = higgsFieldDot[idx];
            K += 0.5 * fd * fd;
            V += muSqH * (-0.5 * lu.higgsQuench * phi * phi + 0.25 * phi * phi * phi * phi) + 0.25 * muSqH;
            if (lu.mode == 1u) { G += gradEnergy(ix, iy, true); }
        }
        if (lu.dilatonOn != 0u) {
            let a = dilatonField[idx];
            let fd = dilatonFieldDot[idx];
            K += 0.5 * fd * fd;
            V += 0.5 * mASq * a * a;
            if (lu.mode == 1u) { G += gradEnergy(ix, iy, false); }
        }
        if (lu.higgsOn != 0u && lu.dilatonOn != 0u) {
            let phi = higgsField[idx];
            let a = dilatonField[idx];
            V += 0.5 * HIGGS_DILATON_COUPLING * phi * phi * a * a;
        }
    }
    shK[lid] = K;
    shG[lid] = G;
    shV[lid] = V;
    workgroupBarrier();
    for (var s = FL_WG / 2u; s > 0u; s >>= 1u) {
        if (lid < s) {
            shK[lid] += shK[lid + s];
            shG[lid] += shG[lid + s];
            shV[lid] += shV[lid + s];
        }
        workgroupBarrier();
    }
    if (lid != 0u) { return; }

    let area = lu.cellArea;
    var work: f32;
    if (lu.mode != 1u) {
        work = select(-1.0, 1.0, lu.mode == 0u) * lu.scaleA * shK[0] * area;
    } else {
        let r = lu.ratio;
        work = -lu.scaleA * area * ((r * r * r - 1.0) * (shK[0] + shV[0]) + (r - 1.0) * shG[0]);
    }
    accumulate(0u, work);
}
