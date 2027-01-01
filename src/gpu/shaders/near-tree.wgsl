// ─── Barnes–Hut for the near zone, under Relativity (DERIVATIONS §3) ───
// The near-zone laws (pair-force.wgsl accumulateNear, potentials.wgsl) take the established
// neutral bodies from the bodies' tree (tree-build.wgsl), while every other source, charged
// where Coulomb acts (its field comes from its world line, pairwise), within its creation's
// light-crossing of the domain (gated by nearSource) or removed, is summed pairwise from its own
// state as before. Each substep, after the tree build:
//   classify          one workgroup: each slot's class (shared-near.wgsl) and the pairwise list,
//                     in slot order
//   reduceForce       one workgroup per internal node that starts a cell: its tree sources' sums
//                     at the force's time (mass, centre, spins, magnetic moment, charge, radius)
//   lists             GROUP bodies consecutive in sorted order a workgroup: the walk, a node
//                     taken whole when it is far from the group's box, into the group's list
//   reduceDress       with Yukawa, after potentials.wgsl's dress entry: ΣM, the inertias M = m F(Y),
//                     ΣM^g, gravity's charges m F(Y + ½Z), and Σm² (src/near.js)
//   reducePotentials  after its main entry: ΣM u, the M^g-weighted mean Φ and Ψ, Σν u
//   reduceWeights     after its weights entry: Σλ, Σκ, ΣΛ, ΣΛv
//   reduceZeta        after its zeta entry, which finishes Λ and Λ_Z: ΣΛ, ΣΛ_Z
//   reduceMidpoint    after the kick: Σm, the centre carried half the substep, and ΣM v, Σν v, ΣM^g
//                     at the drift's midpoint, as potentials.wgsl's carried() and its midpoint read them
//   reduceMidDress    with Yukawa, after its midDress entry: ΣM, ΣM v, Σν v, ΣM^g at the midpoint's dressing
// The passes that sum (potentials.wgsl's entries but the ledger's, pair-force.wgsl)
// take the group's list and then the pairwise list as their sources, a node as one source of its
// aggregates. One list serves the substep: by the midpoint the bodies have moved half a substep
// from the boxes it was judged on. The lists, the pairwise list and every sum are filled in a fixed
// order, so they are the same every run. The tree runs only on open domains (no ghosts, no images).
//
// What a node carries exactly: every term linear in a source's mass, charge, weights, momentum or
// spin (Newton, λ and κ's terms, the velocity terms and D, linear in M u, gravitomagnetism,
// Yukawa's Y, Z, Ξ and D^Y, the clouds' remainder but its bond and their spread). At monopole
// order about the centre of mass: the dipole of all that is weighted other than by the bare mass
// (the dressed masses, λ, κ, Λ, the spins), O(θ) of terms already of 1PN size or of the
// dressing's variation across the node; the shared well's coefficients at the node's mean Φ and
// Ψ; and the terms nonlinear in one source's mass (the well's share of its own background, the
// clouds' bond, the tidal torque) from the node's mean body, M m̄ for Σm², exact when the bodies
// are alike.

const NONE: i32 = -1;
const GROUP: u32 = NEAR_GROUP;     // bodies per walk
const LANES: u32 = 8u;
const WG_SIZE: u32 = GROUP * LANES;
const JUDGE: u32 = WG_SIZE;        // nodes judged a round, at most
const RING: u32 = 2304u;           // nodes waiting to be judged (forces-tree.wgsl's ring)
const RING_RESERVE: u32 = 100u;
const R_STRIDE: u32 = 6u;          // tree-build.wgsl's binary radix nodes
const RED_WG: u32 = 64u;
const RED_WORDS: u32 = 10u;        // the last is a maximum

const AT_FORCE: u32 = 0u;
const AT_POTENTIALS: u32 = 1u;
const AT_WEIGHTS: u32 = 2u;
const AT_MIDPOINT: u32 = 3u;
const AT_DRESS: u32 = 4u;
const AT_ZETA: u32 = 5u;
const AT_MIDDRESS: u32 = 6u;

@group(0) @binding(0) var<uniform> uniforms: SimUniforms;
@group(1) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> derived: array<ParticleDerived>;
@group(1) @binding(2) var<storage, read_write> particleAux: array<ParticleAux>;
@group(1) @binding(3) var<storage, read_write> potentials: array<Potentials>;
@group(1) @binding(4) var<storage, read_write> wlMeta: array<u32>;
// The bodies' tree: its nodes, sorted keys (Morton code, slot), item count and binary radix nodes
@group(2) @binding(0) var<storage, read_write> nodes: array<u32>;
@group(2) @binding(1) var<storage, read_write> treeKeys: array<vec2<u32>>;
@group(2) @binding(2) var<storage, read_write> treeCount: array<u32>;
@group(2) @binding(3) var<storage, read_write> radix: array<u32>;
@group(2) @binding(4) var<storage, read_write> near: array<u32>;

var<workgroup> wgScan: array<u32, 512>;   // two WG_SIZE halves, read one, write the other
var<workgroup> wgRing: array<u32, RING>;
var<workgroup> wgLo: array<vec2<f32>, GROUP>;
var<workgroup> wgHi: array<vec2<f32>, GROUP>;
var<workgroup> wgHead: u32;
var<workgroup> wgTail: u32;
var<workgroup> wgLCount: u32;
var<workgroup> wgBodies: u32;
var<workgroup> wgRed: array<array<f32, RED_WORDS>, RED_WG>;
var<workgroup> wgSkip: u32;
var<workgroup> wgFirst: u32;
var<workgroup> wgLast: u32;

/** Inclusive prefix sum of v over the workgroup's WG_SIZE threads (forces-tree.wgsl's). */
fn groupScan(lid: u32, v: u32) -> u32 {
    var x = v;
    wgScan[lid] = x;
    workgroupBarrier();
    var src = 0u;
    for (var off = 1u; off < WG_SIZE; off <<= 1u) {
        if (lid >= off) { x += wgScan[src + lid - off]; }
        wgScan[(WG_SIZE - src) + lid] = x;
        workgroupBarrier();
        src = WG_SIZE - src;
    }
    return x;
}

/**
 * Slot j's class at the force's time T. A live body joins the tree once its creation's light has
 * crossed the domain (span, nearSource's bound past which it skips the gate), and stays out while
 * it is charged and Coulomb acts; every removed body is summed pairwise, the kinds there decide how.
 */
fn classOf(j: u32, T: f32, span: f32, coulOn: bool) -> u32 {
    let p = particles[j];
    if ((p.flags & FLAG_ALIVE) == 0u) {
        return select(NEAR_NONE, NEAR_PAIRWISE, (p.flags & FLAG_RETIRED) != 0u);
    }
    if ((p.flags & FLAG_GHOST) != 0u || p.mass < EPSILON) { return NEAR_NONE; }
    let born = bitcast<f32>(wlMeta[j * WL_META_STRIDE + 2u]);
    let established = (T - born) * uniforms.scaleA >= span;
    let charged = coulOn && p.charge != 0.0;
    return select(NEAR_PAIRWISE, NEAR_TREE, established && !charged);
}

@compute @workgroup_size(WG_SIZE)
fn classify(@builtin(local_invocation_id) lidv: vec3<u32>) {
    let t = lidv.x;
    let n = min(uniforms.aliveCount, NEAR_CAP);
    let per = (n + WG_SIZE - 1u) / WG_SIZE;
    let lo = min(t * per, n);
    let hi = min(lo + per, n);
    let T = uniforms.simTime - uniforms.dt / uniforms.scaleA;
    let span = 2.0 * (uniforms.domainW + uniforms.domainH);
    let coulOn = hasToggle0(COULOMB_BIT);
    var count = 0u;
    for (var j = lo; j < hi; j++) {
        let c = classOf(j, T, span, coulOn);
        near[NEAR_CLASS_AT + j] = c;
        count += select(0u, 1u, c == NEAR_PAIRWISE);
    }
    let incl = groupScan(t, count);
    var at = incl - count;
    for (var j = lo; j < hi; j++) {
        if (near[NEAR_CLASS_AT + j] == NEAR_PAIRWISE) {
            near[NEAR_PAIR_AT + at] = j;
            at += 1u;
        }
    }
    if (t == WG_SIZE - 1u) { near[NEAR_PAIRS] = incl; }
}

/** The quadtree level of binary internal node i (tree-build.wgsl's). */
fn levelOf(i: u32) -> u32 { return radix[i * R_STRIDE + 2u] / 2u; }

/** What tree source j adds to a node's sums at the pass's time. */
fn leafSums(j: u32, at: u32) -> array<f32, RED_WORDS> {
    var v: array<f32, RED_WORDS>;
    let p = particles[j];
    let m = p.mass;
    if (at == AT_FORCE) {
        let d = derived[j];
        v[0] = m;
        v[1] = m * p.posX;
        v[2] = m * p.posY;
        v[3] = d.angMomentum;
        v[4] = m * yukawaMuOf(m, p.baseMass, uniforms.yukawaMu, hasToggle0(HIGGS_BIT));
        v[5] = 1.0;
        v[6] = d.magMoment;
        v[7] = p.charge;
        v[8] = m;              // ΣM and ΣM^g undressed, which reduceDress replaces under Yukawa
        v[9] = particleAux[j].radius;
    } else if (at == AT_DRESS) {
        let pot = potentials[j];
        v[0] = m * potDressF(pot);
        v[1] = m * potGravF(pot);
        v[2] = m * m;
    } else if (at == AT_POTENTIALS) {
        let d = derived[j];
        let pot = potentials[j];
        let M = m * potDressF(pot);
        let Mg = m * potGravF(pot);
        let nu = m * yukawaDressG(pot.yukYv).x;
        v[0] = M * d.velX;
        v[1] = M * d.velY;
        v[2] = Mg * pot.phi;
        v[3] = Mg * pot.psi;
        v[4] = nu * d.velX;
        v[5] = nu * d.velY;
    } else if (at == AT_WEIGHTS) {
        let pot = potentials[j];
        v[0] = pot.lambda;
        v[1] = pot.kappa;
        v[2] = pot.yukLam;
        v[3] = pot.yukLamV;
    } else if (at == AT_ZETA) {
        v[0] = potentials[j].yukLam;
        v[1] = potentials[j].yukLamZ;
    } else {
        // potentials.wgsl's carried() and the midpoint's source velocity: the kicked w in the
        // force time's field and dressing, a prescribed body's flat; its masses at the midpoint's
        // dressing (reduceMidpoint's, before midDress writes it, are replaced by reduceMidDress)
        let pot = potentials[j];
        let w = vec2(p.velWX, p.velWY);
        let vf = metricVelF(w, metricSN(pot.phi, pot.psi), potDressF(pot));
        let pv = select(vf, flatVel(w), (p.flags & FLAG_PRESCRIBED) != 0u);
        let M = m * yukawaDressF(pot.yukYMid).x;
        let Mg = m * yukawaDressF(pot.yukYMid + 0.5 * pot.yukZMid).x;
        let nu = m * yukawaDressG(pot.yukYvMid).x;
        if (at == AT_MIDDRESS) {
            v[0] = M;
            v[1] = M * pv.x;
            v[2] = M * pv.y;
            v[3] = nu * pv.x;
            v[4] = nu * pv.y;
            v[5] = Mg;
        } else {
            let x = vec2(p.posX, p.posY) + vf * (0.5 * uniforms.dt);
            v[0] = m;
            v[1] = m * x.x;
            v[2] = m * x.y;
            v[3] = M * pv.x;
            v[4] = M * pv.y;
            v[5] = nu * pv.x;
            v[6] = nu * pv.y;
            v[7] = M;
            v[8] = Mg;
        }
    }
    return v;
}

fn stAgg(i: u32, w: u32, v: f32) { near[NEAR_AGG_AT + i * NEAR_AGG + w] = bitcast<u32>(v); }

/**
 * Binary internal node i's sums over the tree sources in its contiguous range of sorted leaves,
 * as tree-build.wgsl's reduceNodes sums every item: no node reads another's sums.
 */
fn reduceNode(i: u32, t: u32, at: u32) {
    if (t == 0u) {
        let n = treeCount[0];
        var skip = n < 2u || i >= n - 1u;
        // A binary node in its parent's cell is part of the parent's quadtree node
        if (!skip && i != 0u) { skip = levelOf(radix[i * R_STRIDE + 5u]) == levelOf(i); }
        wgSkip = select(0u, 1u, skip);
        if (!skip) {
            wgFirst = radix[i * R_STRIDE + 3u];
            wgLast = radix[i * R_STRIDE + 4u];
        }
    }
    if (workgroupUniformLoad(&wgSkip) != 0u) { return; }
    let first = wgFirst;
    let last = wgLast;

    var acc: array<f32, RED_WORDS>;
    for (var k = first + t; k <= last; k += RED_WG) {
        let j = treeKeys[k].y;
        if (j >= NEAR_CAP || near[NEAR_CLASS_AT + j] != NEAR_TREE) { continue; }
        let v = leafSums(j, at);
        for (var w = 0u; w < RED_WORDS - 1u; w++) { acc[w] += v[w]; }
        acc[RED_WORDS - 1u] = max(acc[RED_WORDS - 1u], v[RED_WORDS - 1u]);
    }
    wgRed[t] = acc;
    workgroupBarrier();
    for (var off = RED_WG / 2u; off > 0u; off >>= 1u) {
        if (t < off) {
            for (var w = 0u; w < RED_WORDS - 1u; w++) { wgRed[t][w] += wgRed[t + off][w]; }
            wgRed[t][RED_WORDS - 1u] = max(wgRed[t][RED_WORDS - 1u], wgRed[t + off][RED_WORDS - 1u]);
        }
        workgroupBarrier();
    }
    if (t != 0u) { return; }
    let r = wgRed[0];
    if (at == AT_FORCE) {
        let M = r[0];
        // A node with no tree sources weighs nothing; its centre is its cell's
        var c = 0.5 * vec2(getMinX(i) + getMaxX(i), getMinY(i) + getMaxY(i));
        if (M > 0.0) { c = vec2(r[1], r[2]) / M; }
        stAgg(i, AG_M, M);
        stAgg(i, AG_CX, c.x);
        stAgg(i, AG_CY, c.y);
        stAgg(i, AG_J, r[3]);
        stAgg(i, AG_YMU, r[4]);
        stAgg(i, AG_N, r[5]);
        stAgg(i, AG_MU, r[6]);
        stAgg(i, AG_Q, r[7]);
        stAgg(i, AG_MD, r[8]);
        stAgg(i, AG_MG, r[8]);
        stAgg(i, AG_R, r[9]);
    } else if (at == AT_DRESS) {
        stAgg(i, AG_MD, r[0]);
        stAgg(i, AG_MG, r[1]);
        stAgg(i, AG_M2, r[2]);
    } else if (at == AT_ZETA) {
        stAgg(i, AG_YLAM, r[0]);
        stAgg(i, AG_LAMZ, r[1]);
    } else if (at == AT_MIDDRESS) {
        stAgg(i, AG_MD, r[0]);
        stAgg(i, AG_PX, r[1]);
        stAgg(i, AG_PY, r[2]);
        stAgg(i, AG_NUVX, r[3]);
        stAgg(i, AG_NUVY, r[4]);
        stAgg(i, AG_MG, r[5]);
    } else if (at == AT_POTENTIALS) {
        let M = nearAgg(i, AG_MG);
        let invM = select(0.0, 1.0 / M, M > 0.0);
        stAgg(i, AG_PX, r[0]);
        stAgg(i, AG_PY, r[1]);
        stAgg(i, AG_PHI, r[2] * invM);
        stAgg(i, AG_PSI, r[3] * invM);
        stAgg(i, AG_NUVX, r[4]);
        stAgg(i, AG_NUVY, r[5]);
    } else if (at == AT_WEIGHTS) {
        stAgg(i, AG_LAM, r[0]);
        stAgg(i, AG_KAP, r[1]);
        stAgg(i, AG_YLAM, r[2]);
        stAgg(i, AG_YLAMV, r[3]);
    } else {
        let M = r[0];
        stAgg(i, AG_M, M);
        if (M > 0.0) {
            stAgg(i, AG_CX, r[1] / M);
            stAgg(i, AG_CY, r[2] / M);
        }
        stAgg(i, AG_PX, r[3]);
        stAgg(i, AG_PY, r[4]);
        stAgg(i, AG_NUVX, r[5]);
        stAgg(i, AG_NUVY, r[6]);
        stAgg(i, AG_MD, r[7]);
        stAgg(i, AG_MG, r[8]);
    }
}

@compute @workgroup_size(RED_WG)
fn reduceForce(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    reduceNode(wid.x, lid.x, AT_FORCE);
}

@compute @workgroup_size(RED_WG)
fn reducePotentials(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    reduceNode(wid.x, lid.x, AT_POTENTIALS);
}

@compute @workgroup_size(RED_WG)
fn reduceWeights(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    reduceNode(wid.x, lid.x, AT_WEIGHTS);
}

@compute @workgroup_size(RED_WG)
fn reduceMidpoint(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    reduceNode(wid.x, lid.x, AT_MIDPOINT);
}

@compute @workgroup_size(RED_WG)
fn reduceDress(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    reduceNode(wid.x, lid.x, AT_DRESS);
}

@compute @workgroup_size(RED_WG)
fn reduceZeta(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    reduceNode(wid.x, lid.x, AT_ZETA);
}

@compute @workgroup_size(RED_WG)
fn reduceMidDress(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    reduceNode(wid.x, lid.x, AT_MIDDRESS);
}

/**
 * Group g's list: forces-tree.wgsl's walk, judged on the tree sources' aggregates (a node with
 * none is passed by, a leaf is taken only if it is a tree source), written to the group's list
 * in the near buffer in the order the prefix sums place it. Also writes the group's items'
 * slots in sorted order, the order the summing passes take their bodies in.
 */
@compute @workgroup_size(WG_SIZE)
fn lists(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let member = lid % GROUP;
    let lane = lid / GROUP;
    let g = wid.x;
    let k = g * GROUP + member;
    let n = min(treeCount[0], NEAR_CAP);

    var valid = false;
    var pos = vec2(0.0);
    if (k < n) {
        let j = treeKeys[k].y;
        if (lane == 0u) { near[NEAR_ORDER_AT + k] = j; }
        let ps = particles[j];
        if ((ps.flags & FLAG_ALIVE) != 0u && (ps.flags & FLAG_GHOST) == 0u) {
            valid = true;
            pos = vec2(ps.posX, ps.posY);
        }
    }
    if (g == 0u && lid == 0u) { near[NEAR_ITEMS] = n; }
    let thetaSq = uniforms.bhTheta * uniforms.bhTheta;

    // The group's bounding box, over the bodies that take forces
    if (lane == 0u) {
        wgLo[member] = select(vec2(3.4e38), pos, valid);
        wgHi[member] = select(vec2(-3.4e38), pos, valid);
    }
    workgroupBarrier();
    for (var off = GROUP / 2u; off > 0u; off >>= 1u) {
        if (lid < off) {
            wgLo[lid] = min(wgLo[lid], wgLo[lid + off]);
            wgHi[lid] = max(wgHi[lid], wgHi[lid + off]);
        }
        workgroupBarrier();
    }
    let bodies = groupScan(lid, select(0u, 1u, valid && lane == 0u));
    if (lid == WG_SIZE - 1u) {
        wgBodies = bodies;
        wgRing[0] = 0u;
        wgHead = 0u;
        wgTail = 1u;
        wgLCount = 0u;
    }
    if (workgroupUniformLoad(&wgBodies) == 0u) {
        if (lid == 0u) { near[NEAR_LEN_AT + g] = 0u; }
        return;
    }
    let boxLo = wgLo[0];
    let boxHi = wgHi[0];
    let boxC = 0.5 * (boxLo + boxHi);
    let boxHalf = 0.5 * (boxHi - boxLo);
    let listBase = NEAR_LIST_AT + g * NEAR_CAP;

    // Each round a batch comes off the ring, a thread judging each, and prefix sums place each
    // one's list entry or its children at the back (forces-tree.wgsl's rounds)
    loop {
        let head = workgroupUniformLoad(&wgHead);
        let tail = workgroupUniformLoad(&wgTail);
        let waiting = tail - head;
        if (waiting == 0u) { break; }
        let free = RING - min(waiting + RING_RESERVE, RING);
        let deep = free < 3u;
        let batch = select(min(min(JUDGE, waiting), free / 3u), 1u, deep);
        let takeAt = select(head, tail - 1u, deep);
        let pushAt = select(tail, tail - 1u, deep);

        var node = 0u;
        var entry = 0u;
        var take = 0u;
        var open = 0u;
        if (lid < batch) {
            node = wgRing[(takeAt + lid) % RING];
            if (getNW(node) == NONE) {
                let pi = getParticleIndex(node);
                if (pi >= 0 && u32(pi) < NEAR_CAP && near[NEAR_CLASS_AT + u32(pi)] == NEAR_TREE) {
                    take = 1u;
                    entry = NEAR_LEAF | u32(pi);
                }
            } else if (nearAgg(node, AG_M) >= EPSILON) {
                let lo = vec2(getMinX(node), getMinY(node));
                let hi = vec2(getMaxX(node), getMaxY(node));
                let size = max(hi.x - lo.x, hi.y - lo.y);
                let com = vec2(nearAgg(node, AG_CX), nearAgg(node, AG_CY));
                let gap = max(abs(com - boxC) - boxHalf, vec2(0.0));
                if (size * size < thetaSq * dot(gap, gap)) {
                    take = 1u;
                    entry = node;
                } else {
                    open = select(0u, 1u, getNW(node) != NONE) + select(0u, 1u, getNE(node) != NONE)
                         + select(0u, 1u, getSW(node) != NONE) + select(0u, 1u, getSE(node) != NONE);
                }
            }
        }

        let incl = groupScan(lid, take | (open << 16u));
        let excl = incl - (take | (open << 16u));
        let total = wgScan[WG_SIZE - 1u];
        let lBase = wgLCount;
        // Every thread has read its node before any child overwrites it (from the back)
        workgroupBarrier();
        let at = lBase + (excl & 0xFFFFu);
        // A list holds at most one entry per tree source, so it never reaches the cap
        if (take == 1u && at < NEAR_CAP) { near[listBase + at] = entry; }
        if (open > 0u) {
            var r = pushAt + (excl >> 16u);
            for (var c = 0u; c < 4u; c++) {
                let child = getChild(node, c);
                if (child != NONE) { wgRing[r % RING] = u32(child); r += 1u; }
            }
        }
        workgroupBarrier();
        if (lid == 0u) {
            wgLCount = lBase + (total & 0xFFFFu);
            wgHead = select(head + batch, head, deep);
            wgTail = pushAt + (total >> 16u);
        }
        workgroupBarrier();
    }
    if (lid == 0u) { near[NEAR_LEN_AT + g] = min(wgLCount, NEAR_CAP); }
}
