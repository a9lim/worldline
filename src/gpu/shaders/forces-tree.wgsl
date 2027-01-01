// ─── Barnes-Hut Tree Walk Force Computation ───
// A group walk: each workgroup takes GROUP bodies consecutive in the tree's sorted (Morton)
// order, so close together, walks the tree once for all of them against their bounding box
// into an interaction list in workgroup memory, and then sums the list for every body, LANES
// threads a body, a tile of entries at a time. The nodes waiting to be judged sit in a ring:
// each round takes a batch from the front, breadth first, sized so its children fit above a
// reserve, and once the ring reaches the reserve it takes one node a round from the back, a
// depth-first descent the reserve always holds, so no tree, however deep or crowded,
// overflows it. A node is taken whole when it
// is far from the whole box (size < θ · distance to the box), and on a periodic domain only
// when its cell and the box lie within half a domain of each other, so every body sees all of
// it in one image. One thread walking per body left the GPU waiting on each walk's node reads
// in series. Lists and frontiers are filled in a fixed order (prefix sums, not atomics) and the
// lanes add in lane order, so the sums are the same every run.
//
// The walk runs only without Relativity: with it every force acts from the sources' world
// lines, pairwise (pair-force.wgsl), and a node's aggregate has no world line to take.
// Accumulates into the same force buffers as the pairwise path.

// Constants provided by generated wgslConstants block.
// Shader-specific constants:
const NONE: i32 = -1;
const GROUP: u32 = 32u;            // bodies per workgroup
const LANES: u32 = 8u;             // threads per body: each sums every LANES-th list entry
const WG_SIZE: u32 = GROUP * LANES;
const JUDGE: u32 = WG_SIZE;        // nodes judged a round, at most
const TILE: u32 = 32u;             // list entries loaded into workgroup memory at a time
const RING: u32 = 2304u;           // nodes waiting to be judged
// Kept free for a depth-first descent: three more waiting nodes a level, over the 31 internal
// levels a compressed quadtree of 30-bit codes and sorted positions can have
const RING_RESERVE: u32 = 100u;
const LIST_MAX: u32 = 512u;        // list entries summed at a time

// Node layout accessors from shared-tree-nodes.wgsl (prepended)

@group(0) @binding(0) var<storage, read_write> nodes: array<u32>;
@group(0) @binding(1) var<uniform> uniforms: SimUniforms;

// Group 1: packed particle structs (read_write for encoder compat), the tree's sorted keys
// (Morton code, slot) and its body count (tree-build.wgsl)
@group(1) @binding(0) var<storage, read_write> particleState: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> treeKeys: array<vec2<u32>>;
@group(1) @binding(2) var<storage, read_write> derived_in: array<ParticleDerived>;
@group(1) @binding(3) var<storage, read_write> treeCount: array<u32>;

// Group 2: force accumulators
@group(2) @binding(0) var<storage, read_write> allForces: array<AllForces>;

// Group 3: world lines (shared-worldline.wgsl)
@group(3) @binding(0) var<storage, read_write> wlData: array<f32>;
@group(3) @binding(1) var<storage, read_write> wlMeta: array<u32>;

// The pair laws the walk carries: without Relativity they are gravity, Coulomb and Yukawa at
// rest-frame order, on the compact kernel at h = the two radii (a node's radius is its total
// mass's), with their jerks for radiation reaction and the tidal torque. With the Higgs each pair
// adds its ∂V/∂m to torques.y (pair-force.wgsl has the terms), and Yukawa takes the pair's mean
// μ; a node, which carries no range of its own, takes the observer's.
fn accumulateForce(
    af: ptr<function, AllForces>,
    rx: f32, ry: f32,            // source − observer, image resolved
    pMass: f32, pCharge: f32, pAngVel: f32, pVelX: f32, pVelY: f32, pRadius: f32,
    svx: f32, svy: f32,
    sMass: f32, sCharge: f32, sRadius: f32,
    pRi5: f32,
    pMu: f32, sMu: f32, pDRdm: f32,
    jerkOut: ptr<function, vec2<f32>>,
    gravOn: bool, coulOn: bool, yukOn: bool, radOn: bool, massOn: bool, muOn: bool,
) {
    let rawRSq = rx * rx + ry * ry;
    let rLen = sqrt(rawRSq);
    let kr = kernel(rLen, pRadius + sRadius);
    let g3 = kr.y;
    let g5 = kr.z;

    // Relative velocity for jerk computation
    let vrx = svx - pVelX;
    let vry = svy - pVelY;
    let rDotVr = rx * vrx + ry * vry;

    // The step rate's g3, at the separation the pair will have when the rate's readback lands
    let rAhead = max(rLen + rDotVr / max(rLen, EPSILON) * uniforms.rateLookahead, 0.0);
    let g3Ahead = kernel(rAhead, pRadius + sRadius).y;
    let dKdh = select(0.0, kernelDh(rLen, pRadius + sRadius, kr), massOn);

    // Gravity: +m1*m2/r^2 (attractive)
    if (gravOn) {
        let k = pMass * sMass;
        let fDir = k * g3;
        (*af).f0.x += rx * fDir;
        (*af).f0.y += ry * fDir;
        (*af).totalForce.x += rx * fDir;
        (*af).totalForce.y += ry * fDir;
        (*af).f5.w += k * g3Ahead;
        if (radOn) {
            let jRadial = -k * g5 * rDotVr;
            (*jerkOut).x += vrx * fDir + rx * jRadial;
            (*jerkOut).y += vry * fDir + ry * jRadial;
        }

        // Tidal locking torque: the orbit's rate (r × v)/r² and the tide's 1/r⁶ on the kernel
        let crossRV = rx * vry - ry * vrx;
        let dw = pAngVel - crossRV * rLen * g3;
        var coupling = sMass;
        if (coulOn && pMass > EPSILON) { coupling += pCharge * sCharge / pMass; }
        let kTide = TIDAL_STRENGTH * coupling * coupling * pRi5 * g3 * g3;
        (*af).torques.z -= kTide * dw;
        (*af).bFields.w += kTide;
        if (massOn) { (*af).torques.y -= sMass * kr.x + k * dKdh * pDRdm; }
    }

    // Coulomb: -q1*q2/r^2 (like repels)
    if (coulOn) {
        let k = -(pCharge * sCharge);
        let fDir = k * g3;
        (*af).f0.z += rx * fDir;
        (*af).f0.w += ry * fDir;
        (*af).totalForce.x += rx * fDir;
        (*af).totalForce.y += ry * fDir;
        (*af).f5.w += abs(k) * g3Ahead;
        if (radOn) {
            let jRadial = -k * g5 * rDotVr;
            (*jerkOut).x += vrx * fDir + rx * jRadial;
            (*jerkOut).y += vry * fDir + ry * jRadial;
        }
        (*af).torques.y -= k * dKdh * pDRdm;
    }

    // Yukawa: −g m₁m₂ K_Y at the pair's mean μ, within the range cutoff μr < 6
    let mu = 0.5 * (pMu + sMu);
    if (yukOn && rawRSq * mu * mu < 36.0) {
        let ky = kernelYukawa(kr, mu);
        let k = uniforms.yukawaCoupling * pMass * sMass;
        let fDir = k * ky.y;
        if (massOn) {
            let e = ky.x / kr.x;
            (*af).torques.y -= uniforms.yukawaCoupling * sMass * (ky.x - 0.25 * select(0.0, pMu, muOn) * e)
                             + k * e * (1.0 + mu / kr.x) * dKdh * pDRdm;
        }
        (*af).f3.z += rx * fDir;
        (*af).f3.w += ry * fDir;
        (*af).totalForce.x += rx * fDir;
        (*af).totalForce.y += ry * fDir;
        (*af).f5.w += k * g3Ahead;
        if (radOn) {
            let jRadial = -k * ky.z * rDotVr;
            (*jerkOut).x += vrx * fDir + rx * jRadial;
            (*jerkOut).y += vry * fDir + ry * jRadial;
        }
    }
}

// Workgroup memory, 16 KB in all: the walk's ring and list share one pool, which the lanes'
// partial sums reuse once the walk is done
const RING_AT: u32 = 0u;
const LIST_AT: u32 = RING;
var<workgroup> wgPool: array<u32, 2816>;          // RING + LIST_MAX
var<workgroup> wgTile: array<TileSource, TILE>;
var<workgroup> wgScan: array<u32, 512>;           // two WG_SIZE halves, read one, write the other
var<workgroup> wgLo: array<vec2<f32>, GROUP>;
var<workgroup> wgHi: array<vec2<f32>, GROUP>;
var<workgroup> wgHead: u32;      // the ring's front and back, counted up (mod RING to index)
var<workgroup> wgTail: u32;
var<workgroup> wgLCount: u32;
var<workgroup> wgBodies: u32;

/** A list entry as a source: a body, or a far node's aggregate at its centre of mass. */
struct TileSource {
    pos: vec2<f32>,
    vel: vec2<f32>,
    mass: f32,
    charge: f32,
    radius: f32,
    yukMu: f32,         // Yukawa's μ at a body (yukawaMuOf); −1 for a node, which takes the observer's
    slot: u32,          // the body's slot, or NO_SLOT for a node (and for none)
};
const NO_SLOT: u32 = 0xFFFFFFFFu;

/** The body one thread sums forces for. */
struct Observer {
    valid: bool,
    idx: u32,
    pos: vec2<f32>,
    vel: vec2<f32>,
    mass: f32,
    charge: f32,
    angVel: f32,
    radius: f32,
    ri5: f32,
    yukMu: f32,
    dRdm: f32,
};

/** The toggles, read once. */
struct Laws {
    gravOn: bool, coulOn: bool, yukOn: bool, radOn: bool,
    massOn: bool,   // a field moves the masses: the pairs' ∂V/∂m, for its charge (field-forces.wgsl)
    muOn: bool,     // the Higgs: Yukawa's μ follows the mass (yukawaMuOf)
    periodic: bool, domW: f32, domH: f32, topo: u32,
};

/** Load list entry nodeIdx as a source. Ghosts and retired bodies never reach the list. */
fn loadSource(nodeIdx: u32) -> TileSource {
    var t: TileSource;
    if (getNW(nodeIdx) == NONE) {
        let sIdx = u32(getParticleIndex(nodeIdx));
        let sPs = particleState[sIdx];
        let sD = derived_in[sIdx];
        t.pos = vec2(sPs.posX, sPs.posY);
        t.vel = vec2(sD.velX, sD.velY);
        t.mass = sPs.mass;
        t.charge = sPs.charge;
        t.radius = sqrt(sD.radiusSq);
        t.yukMu = yukawaMuOf(sPs.mass, sPs.baseMass, uniforms.yukawaMu, (uniforms.toggles0 & HIGGS_BIT) != 0u);
        t.slot = sIdx;
        return t;
    }
    let m = getTotalMass(nodeIdx);
    t.pos = vec2(getComX(nodeIdx), getComY(nodeIdx));
    t.vel = vec2(getTotalMomX(nodeIdx), getTotalMomY(nodeIdx)) / m;
    t.mass = m;
    t.charge = getTotalCharge(nodeIdx);
    t.radius = kernelRadius(m, 0.0, 0.0, false);
    t.yukMu = -1.0;
    t.slot = NO_SLOT;
    return t;
}

/**
 * Sum the first count list entries, TILE at a time through workgroup memory: each thread
 * takes every LANES-th entry of a tile for its own body. Every thread of the workgroup calls
 * this (it has barriers).
 */
fn sumList(lid: u32, lane: u32, count: u32, o: Observer, L: Laws,
           af: ptr<function, AllForces>, jerk: ptr<function, vec2<f32>>) {
    for (var base = 0u; base < count; base += TILE) {
        if (lid < TILE && base + lid < count) { wgTile[lid] = loadSource(wgPool[LIST_AT + base + lid]); }
        workgroupBarrier();
        if (o.valid) {
            let n = min(TILE, count - base);
            for (var j = lane; j < n; j += LANES) {
                let t = wgTile[j];
                if (t.slot == o.idx) { continue; }
                var d = t.pos - o.pos;
                if (L.periodic) { d = fullMinImageP(o.pos.x, o.pos.y, t.pos.x, t.pos.y, L.domW, L.domH, L.topo); }
                accumulateForce(
                    af, d.x, d.y, o.mass, o.charge, o.angVel, o.vel.x, o.vel.y, o.radius,
                    t.vel.x, t.vel.y, t.mass, t.charge, t.radius,
                    o.ri5, o.yukMu, select(t.yukMu, o.yukMu, t.yukMu < 0.0), o.dRdm,
                    jerk, L.gravOn, L.coulOn, L.yukOn, L.radOn, L.massOn, L.muOn,
                );
            }
        }
        workgroupBarrier();
    }
}

/**
 * Inclusive prefix sum of v over the workgroup (Hillis–Steele), in thread order, each step
 * reading one half of wgScan and writing the other, so it takes one barrier a step. After the
 * eight steps the last half written is the first, so the total is wgScan[WG_SIZE − 1].
 */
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

/** The 24 accumulator words the walk touches, round r (0–2) of 8. The walk runs only without
 *  Relativity, so the magnetic, gravitomagnetic and 1PN words are zero: f1.z's carries the tidal
 *  stiffness (bFields.w), f2.y's the tide (f5.w). */
fn partial(a: AllForces, j: vec2<f32>, r: u32) -> array<f32, 8> {
    if (r == 0u) { return array<f32, 8>(a.f0.x, a.f0.y, a.f0.z, a.f0.w, a.f1.x, a.f1.y, a.bFields.w, a.f1.w); }
    if (r == 1u) { return array<f32, 8>(a.f2.x, a.f5.w, a.f3.z, a.f3.w, a.torques.y, a.torques.z, a.bFields.x, a.bFields.y); }
    return array<f32, 8>(a.bFieldGrads.x, a.bFieldGrads.y, a.bFieldGrads.z, a.bFieldGrads.w, a.totalForce.x, a.totalForce.y, j.x, j.y);
}

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lidv: vec3<u32>) {
    let lid = lidv.x;
    let member = lid % GROUP;      // the body within the group
    let lane = lid / GROUP;
    let k = wid.x * GROUP + member;
    let n = treeCount[0];

    // This thread's body: an alive, non-ghost slot of the tree in sorted order
    var o: Observer;
    o.valid = false;
    o.idx = 0u;
    if (k < n) {
        let pIdx = treeKeys[k].y;
        let ps = particleState[pIdx];
        if ((ps.flags & FLAG_ALIVE) != 0u && (ps.flags & FLAG_GHOST) == 0u) {
            o.valid = true;
            o.idx = pIdx;
            o.pos = vec2(ps.posX, ps.posY);
            o.mass = ps.mass;
            o.charge = ps.charge;
            let pDerived = derived_in[pIdx];
            o.vel = vec2(pDerived.velX, pDerived.velY);
            o.angVel = pDerived.angVel;
            o.radius = sqrt(pDerived.radiusSq);
            // Pre-hoist ri5 = mass^(5/3) for tidal locking (avoids pow() per pair in accumulateForce)
            let pBodyRadiusSq = pDerived.bodyRSq;
            o.ri5 = pBodyRadiusSq * pBodyRadiusSq * sqrt(pBodyRadiusSq);
            let higgs = (uniforms.toggles0 & HIGGS_BIT) != 0u;
            o.yukMu = yukawaMuOf(ps.mass, ps.baseMass, uniforms.yukawaMu, higgs);
            o.dRdm = kernelRadiusSlope(ps.mass, ps.charge, pDerived.angMomentum, (uniforms.toggles0 & BLACK_HOLE_BIT) != 0u);
        }
    }

    // G9: Hoist toggle reads before the tree walk loop (avoids repeated uniform reads per call)
    let t0 = uniforms.toggles0;
    var L: Laws;
    L.gravOn  = (t0 & GRAVITY_BIT)     != 0u;
    L.coulOn  = (t0 & COULOMB_BIT)     != 0u;
    L.yukOn   = (t0 & YUKAWA_BIT)      != 0u;
    L.radOn   = (t0 & RADIATION_BIT)   != 0u;
    L.massOn  = (t0 & (HIGGS_BIT | DILATON_BIT)) != 0u;
    L.muOn    = (t0 & HIGGS_BIT)       != 0u;
    L.periodic = uniforms.boundaryMode == BOUND_LOOP;
    L.domW = uniforms.domainW;
    L.domH = uniforms.domainH;
    L.topo = uniforms.topologyMode;
    let thetaSq = uniforms.bhTheta * uniforms.bhTheta;

    // The group's bounding box, over the bodies that take forces
    if (lane == 0u) {
        wgLo[member] = select(vec2(3.4e38), o.pos, o.valid);
        wgHi[member] = select(vec2(-3.4e38), o.pos, o.valid);
    }
    workgroupBarrier();
    for (var off = GROUP / 2u; off > 0u; off >>= 1u) {
        if (lid < off) {
            wgLo[lid] = min(wgLo[lid], wgLo[lid + off]);
            wgHi[lid] = max(wgHi[lid], wgHi[lid + off]);
        }
        workgroupBarrier();
    }
    let bodies = groupScan(lid, select(0u, 1u, o.valid && lane == 0u));
    if (lid == WG_SIZE - 1u) {
        wgBodies = bodies;
        wgPool[RING_AT] = 0u;
        wgHead = 0u;
        wgTail = 1u;
        wgLCount = 0u;
    }
    if (workgroupUniformLoad(&wgBodies) == 0u) { return; }
    let boxLo = wgLo[0];
    let boxHi = wgHi[0];
    let boxC = 0.5 * (boxLo + boxHi);
    let boxHalf = 0.5 * (boxHi - boxLo);

    // Lane 0 starts from the accumulators (zeroed by resetForces), the others from zero
    var localAF: AllForces;
    if (o.valid && lane == 0u) { localAF = allForces[o.idx]; }
    var localJerk = vec2<f32>(0.0, 0.0);

    // Each round a batch comes off the ring, a thread judging each, and prefix sums place each
    // one's list entry or its children at the back
    loop {
        let head = workgroupUniformLoad(&wgHead);
        let tail = workgroupUniformLoad(&wgTail);
        let waiting = tail - head;
        if (waiting == 0u) { break; }
        // A full list is summed and emptied first
        let lcount = workgroupUniformLoad(&wgLCount);
        if (lcount + JUDGE > LIST_MAX) {
            sumList(lid, lane, lcount, o, L, &localAF, &localJerk);
            if (lid == 0u) { wgLCount = 0u; }
            workgroupBarrier();
        }
        // From the front, a batch whose children fit above the reserve; within it, one node
        // from the back, whose children take its place: that deepens the ring by at most three
        // a level
        let free = RING - min(waiting + RING_RESERVE, RING);
        let deep = free < 3u;
        let batch = select(min(min(JUDGE, waiting), free / 3u), 1u, deep);
        let takeAt = select(head, tail - 1u, deep);
        let pushAt = select(tail, tail - 1u, deep);

        var node = 0u;
        var take = 0u;   // 1: into the list
        var open = 0u;   // children to push
        if (lid < batch) {
            node = wgPool[RING_AT + (takeAt + lid) % RING];
            if (getTotalMass(node) >= EPSILON) {
                if (getNW(node) == NONE) {
                    // A body; retired bodies act only with Relativity, and the walk runs without
                    let pi = getParticleIndex(node);
                    take = select(0u, 1u, pi >= 0 && (particleState[u32(pi)].flags & FLAG_ALIVE) != 0u);
                } else {
                    let lo = vec2(getMinX(node), getMinY(node));
                    let hi = vec2(getMaxX(node), getMaxY(node));
                    let size = max(hi.x - lo.x, hi.y - lo.y);
                    let com = vec2(getComX(node), getComY(node));
                    var dc = com - boxC;
                    if (L.periodic) { dc = fullMinImageP(boxC.x, boxC.y, com.x, com.y, L.domW, L.domH, L.topo); }
                    let gap = max(abs(dc) - boxHalf, vec2(0.0));
                    var far = size * size < thetaSq * dot(gap, gap);
                    if (far && L.periodic) {
                        let cc = 0.5 * (lo + hi);
                        let dcc = fullMinImageP(boxC.x, boxC.y, cc.x, cc.y, L.domW, L.domH, L.topo);
                        let reach = abs(dcc) + 0.5 * (hi - lo) + boxHalf;
                        far = reach.x < 0.5 * L.domW && reach.y < 0.5 * L.domH;
                    }
                    if (far) {
                        take = 1u;
                    } else {
                        open = select(0u, 1u, getNW(node) != NONE) + select(0u, 1u, getNE(node) != NONE)
                             + select(0u, 1u, getSW(node) != NONE) + select(0u, 1u, getSE(node) != NONE);
                    }
                }
            }
        }

        let incl = groupScan(lid, take | (open << 16u));
        let excl = incl - (take | (open << 16u));
        let total = wgScan[WG_SIZE - 1u];
        let lBase = wgLCount;
        // Every thread has read its node before any child overwrites it (from the back)
        workgroupBarrier();
        if (take == 1u) { wgPool[LIST_AT + lBase + (excl & 0xFFFFu)] = node; }
        if (open > 0u) {
            var at = pushAt + (excl >> 16u);
            for (var c = 0u; c < 4u; c++) {
                let child = getChild(node, c);
                if (child != NONE) { wgPool[RING_AT + at % RING] = u32(child); at += 1u; }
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
    sumList(lid, lane, workgroupUniformLoad(&wgLCount), o, L, &localAF, &localJerk);

    // Add the lanes' sums, in lane order, a third of the touched words per round, through the pool
    var out = localAF;
    var outJerk = localJerk;
    for (var r = 0u; r < 3u; r++) {
        let mine = partial(localAF, localJerk, r);
        for (var w = 0u; w < 8u; w++) { wgPool[lid * 8u + w] = bitcast<u32>(mine[w]); }
        workgroupBarrier();
        if (lane == 0u) {
            var sum = mine;
            for (var l = 1u; l < LANES; l++) {
                for (var w = 0u; w < 8u; w++) { sum[w] += bitcast<f32>(wgPool[(l * GROUP + member) * 8u + w]); }
            }
            if (r == 0u) {
                out.f0 = vec4(sum[0], sum[1], sum[2], sum[3]);
                out.f1 = vec4(sum[4], sum[5], 0.0, sum[7]);
                out.bFields.w = sum[6];
            } else if (r == 1u) {
                out.f2 = vec4(sum[0], 0.0, out.f2.z, out.f2.w);
                out.f5 = vec4(out.f5.x, out.f5.y, out.f5.z, sum[1]);
                out.f3 = vec4(out.f3.x, out.f3.y, sum[2], sum[3]);
                out.torques = vec4(out.torques.x, sum[4], sum[5], out.torques.w);
                out.bFields = vec4(sum[6], sum[7], out.bFields.z, out.bFields.w);
            } else {
                out.bFieldGrads = vec4(sum[0], sum[1], sum[2], sum[3]);
                out.totalForce = vec2(sum[4], sum[5]);
                outJerk = vec2(sum[6], sum[7]);
            }
        }
        workgroupBarrier();
    }
    if (!o.valid || lane != 0u) { return; }

    // Write accumulated jerk to AllForces (NaN guard)
    out.jerk += vec2(
        select(outJerk.x, 0.0, outJerk.x != outJerk.x),
        select(outJerk.y, 0.0, outJerk.y != outJerk.y)
    );

    // NaN guard on B-field accumulators — corruption propagates to Boris rotation + spin-orbit
    out.bFields = vec4(
        select(out.bFields.x, 0.0, out.bFields.x != out.bFields.x),
        select(out.bFields.y, 0.0, out.bFields.y != out.bFields.y),
        out.bFields.z, out.bFields.w);
    out.bFieldGrads = vec4(
        select(out.bFieldGrads.x, 0.0, out.bFieldGrads.x != out.bFieldGrads.x),
        select(out.bFieldGrads.y, 0.0, out.bFieldGrads.y != out.bFieldGrads.y),
        select(out.bFieldGrads.z, 0.0, out.bFieldGrads.z != out.bFieldGrads.z),
        select(out.bFieldGrads.w, 0.0, out.bFieldGrads.w != out.bFieldGrads.w));

    // The local dynamical frequency ω² the step resolves (boris-fused.wgsl)
    out.f5.w = select(out.f5.w / max(o.mass, EPSILON), 0.0, out.f5.w != out.f5.w);

    // Write accumulated forces back to global memory ONCE
    allForces[o.idx] = out;
}
