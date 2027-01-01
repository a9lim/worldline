// ─── Collision Detection & Resolution ───
// detectCollisions: tree-accelerated broadphase, writes (i,j) pairs to append buffer
// resolveCollisions: processes pairs — merge or annihilation
// detectCollisionsPairwise: O(N²) tiled broadphase (no tree required)
// resolveBouncePairwise: Hertz contact + friction impulse for bounce mode

// Constants provided by generated wgslConstants block.
// Shader-specific constants:
const NONE: i32 = -1;
const MAX_STACK: u32 = 48u;

// Merge event types (merge-photons.wgsl)
const MERGE_ANNIHILATION: u32 = 0u;
const MERGE_FLASH: u32 = 1u;

struct MergeResult {
    p0: vec4<f32>, // x, y, energy, type
    p1: vec4<f32>, // px, py, and for a flash the merged body's radius and id (bitcast)
};

// Struct definitions (ParticleState, ParticleAux, AllForces, SimUniforms) and
// fullMinImageP() provided by prepended shared includes.

// Node layout accessors from shared-tree-nodes.wgsl (prepended)

@group(0) @binding(0) var<storage, read_write> nodes: array<u32>;
@group(0) @binding(1) var<uniform> uniforms: SimUniforms;

// Group 1: packed particle structs (rw for resolve + encoder compat)
@group(1) @binding(0) var<storage, read_write> particleState: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> particleAux: array<ParticleAux>;
@group(1) @binding(2) var<storage, read_write> ghostOriginalIdx: array<u32>;

// Group 1 continued: force accumulators (for contact torque display)
@group(1) @binding(3) var<storage, read_write> allForces: array<AllForces>;
@group(1) @binding(4) var<storage, read_write> collisionClaims: array<atomic<u32>>;

// Group 2: collision pairs + counters + merge results
@group(2) @binding(0) var<storage, read_write> collisionPairs: array<u32>;
@group(2) @binding(1) var<storage, read_write> pairCounter: atomic<u32>;
@group(2) @binding(2) var<storage, read_write> mergeResults: array<MergeResult>;
@group(2) @binding(3) var<storage, read_write> mergeCounter: atomic<u32>;

// ─── detectCollisions ───
// Tree query: for each alive particle, find overlapping particles via tree walk
// Write unique pairs (i < j) to collision pair buffer

fn nodeIntersects(nodeIdx: u32, rx: f32, ry: f32, rw: f32, rh: f32) -> bool {
    return !(rx - rw > getMaxX(nodeIdx) ||
             rx + rw < getMinX(nodeIdx) ||
             ry - rh > getMaxY(nodeIdx) ||
             ry + rh < getMinY(nodeIdx));
}

@compute @workgroup_size(64)
fn detectCollisions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pIdx = gid.x;
    if (pIdx >= uniforms.aliveCount) { return; }

    let ps = particleState[pIdx];
    if ((ps.flags & FLAG_ALIVE) == 0u) { return; }
    if ((ps.flags & FLAG_GHOST) != 0u) { return; }

    let px = ps.posX;
    let py = ps.posY;
    let pAux = particleAux[pIdx];
    let p1Radius = pAux.radius;
    let p1Id = pAux.particleId;

    // Stack-based tree query (overlap search)
    var stack: array<u32, 48>;
    var stackTop: u32 = 0u;
    stack[0] = 0u;
    stackTop = 1u;

    loop {
        if (stackTop == 0u) { break; }
        stackTop -= 1u;
        let nodeIdx = stack[stackTop];

        // Each pair is found by its smaller body (ties by slot), so a body looks only for
        // partners at least its size: none under a node whose largest radius is smaller, and
        // the rest within that largest radius (a horizon in black-hole mode, which also finds
        // a small body deep inside a large hole). A grown body's own walk stays short.
        // The tree is from before this substep's drift, so its bodies have moved since by up
        // to c·dt: the search reaches that much further (the test below takes them as they are)
        let nodeR = getMaxRadius(nodeIdx);
        if (nodeR < p1Radius) { continue; }
        let searchR = p1Radius + nodeR + uniforms.dt + 1e-3;
        if (!nodeIntersects(nodeIdx, px, py, searchR, searchR)) { continue; }

        let isLeaf = getNW(nodeIdx) == NONE;
        let pi = getParticleIndex(nodeIdx);

        if (isLeaf && pi >= 0) {
            let sIdx = u32(pi);

            // Resolve ghost -> original
            var realIdx: u32 = sIdx;
            let sPs = particleState[sIdx];
            if ((sPs.flags & FLAG_GHOST) != 0u && sIdx >= uniforms.aliveCount) {
                realIdx = ghostOriginalIdx[sIdx - uniforms.aliveCount];
            }

            if (pIdx == realIdx) { continue; }
            if ((sPs.flags & FLAG_ALIVE) == 0u) { continue; }
            let realPs = particleState[realIdx];
            if (realPs.mass == 0.0) { continue; }

            // Only process pair once: the smaller body writes it, the lower slot of two alike
            let realAux = particleAux[realIdx];
            let r2 = realAux.radius;
            if (r2 < p1Radius || (r2 == p1Radius && realIdx < pIdx)) { continue; }

            let sx = sPs.posX;
            let sy = sPs.posY;
            let dx = sx - px;
            let dy = sy - py;
            let distSq = dx * dx + dy * dy;
            let minDist = p1Radius + r2;

            if (distSq < minDist * minDist) {
                let slot = atomicAdd(&pairCounter, 1u);
                if (slot < arrayLength(&collisionPairs) / 2u) {
                    collisionPairs[slot * 2u] = min(pIdx, realIdx);
                    collisionPairs[slot * 2u + 1u] = max(pIdx, realIdx);
                }
            }
        } else if (!isLeaf) {
            // G19: Guard child push — only push valid (non-NONE) children
            if (stackTop + 4u <= MAX_STACK) {
                let nw = getNW(nodeIdx);
                let ne = getNE(nodeIdx);
                let sw = getSW(nodeIdx);
                let se = getSE(nodeIdx);
                if (nw != NONE) { stack[stackTop] = u32(nw); stackTop += 1u; }
                if (ne != NONE) { stack[stackTop] = u32(ne); stackTop += 1u; }
                if (sw != NONE) { stack[stackTop] = u32(sw); stackTop += 1u; }
                if (se != NONE) { stack[stackTop] = u32(se); stackTop += 1u; }
            }
        }
    }
}

// ─── resolveCollisions ───
// One thread per detected pair: annihilation, or without Relativity a merge. Under Relativity every
// merge is capture's (capture.wgsl captureContact, after this pass), which closes the pair's energy
// in the others' field as the ledger books it there; annihilation stays here in every regime.
// Claims are atomic, so a body merges once a pass.
//
// A merge without Relativity closes the ledger's energy (compute-stats.wgsl): the rest masses, the
// kinetic and spin energies, the pair's bond with its dipoles, and the pair's static bonds with
// every other body (gravity's, Coulomb's, Yukawa's; the dipoles' with the others, a far 1/r³, aside).
// The merged body keeps the pair's momentum, at their centre of mass. What it can't keep, the kinetic
// energy the merge stops and the bond it releases, leaves it as a flash of photons with no momentum
// (merge-photons.wgsl); where the pair was bound deeper than it moved, the merged body is lighter by
// the difference, down to half the rest masses, and the spin it takes comes out of that mass, as in
// capture.wgsl.

fn particleKE(ps: ParticleState) -> f32 {
    let wSq = ps.velWX * ps.velWX + ps.velWY * ps.velWY;
    return wSq / (sqrt(1.0 + wSq) + 1.0) * ps.mass;
}

// A merge's flash: the photons' energy and momentum, and the merged body's radius and id
fn writeFlash(x: f32, y: f32, e: f32, p: vec2<f32>, radius: f32, id: u32) {
    if (!(e > 0.0) || e > 1e30) { return; }
    let slot = atomicAdd(&mergeCounter, 1u);
    if (slot >= arrayLength(&mergeResults)) { return; }
    mergeResults[slot].p0 = vec4<f32>(x, y, e, f32(MERGE_FLASH));
    mergeResults[slot].p1 = vec4<f32>(p, radius, bitcast<f32>(id));
}

/** The ledger's static bond between two bodies without Relativity (compute-stats.wgsl statsPE),
    the dipoles' aside: gravity's, Coulomb's and Yukawa's. */
fn newtonBond(ma: f32, qa: f32, mua: f32, mb: f32, qb: f32, mub: f32, r: vec2<f32>, h: f32) -> f32 {
    let t = uniforms.toggles0;
    let d = length(r);
    let kr = kernel(d, h);
    var e = 0.0;
    if ((t & GRAVITY_BIT) != 0u) { e -= ma * mb * kr.x; }
    if ((t & COULOMB_BIT) != 0u) { e += qa * qb * kr.x; }
    let mu = 0.5 * (mua + mub);
    if ((t & YUKAWA_BIT) != 0u && mu * d < 6.0) { e -= uniforms.yukawaCoupling * ma * mb * kernelYukawa(kr, mu).x; }
    return e;
}

fn bodyMu(p: ParticleState) -> f32 {
    return yukawaMuOf(p.mass, p.baseMass, uniforms.yukawaMu, (uniforms.toggles0 & HIGGS_BIT) != 0u);
}

/** The merged body's energy less the pair's, without Relativity, at mass M and angular momentum J:
    e0 the pair's kinetic, spin and bond energies, P²/2 and A, B its bond per unit mass and charge. */
fn newtonShortfall(M: f32, J: f32, rest: f32, e0: f32, pSq2: f32, A: f32, B: f32) -> f32 {
    let I = INERTIA_K * M * pow(M, 2.0 / 3.0);
    return (M - rest) + pSq2 / M + select(0.0, 0.5 * J * J / I, I > EPSILON) + M * A + B - e0;
}

/** The mass in [lo, hi] where newtonShortfall(·, J) changes sign (it does between the ends), by bisection. */
fn newtonMass(J: f32, lo: f32, hi: f32, rest: f32, e0: f32, pSq2: f32, A: f32, B: f32) -> f32 {
    var a = lo;
    var b = hi;
    let fa = newtonShortfall(a, J, rest, e0, pSq2, A, B);
    for (var it = 0; it < 32; it++) {
        let m = 0.5 * (a + b);
        if ((newtonShortfall(m, J, rest, e0, pSq2, A, B) > 0.0) == (fa > 0.0)) { a = m; } else { b = m; }
    }
    return 0.5 * (a + b);
}

@compute @workgroup_size(64)
fn resolveCollisions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pairIdx = gid.x;
    let numPairs = atomicLoad(&pairCounter);
    if (pairIdx >= numPairs) { return; }

    let idx1 = collisionPairs[pairIdx * 2u];
    let idx2 = collisionPairs[pairIdx * 2u + 1u];

    var ps1 = particleState[idx1];
    var ps2 = particleState[idx2];

    // Another pair may have consumed one (a partly consumed body reads as light)
    if ((ps1.flags & FLAG_ALIVE) == 0u || (ps2.flags & FLAG_ALIVE) == 0u) { return; }
    // Bodies pass through a prescribed one: it neither collides, merges nor is captured
    if (((ps1.flags | ps2.flags) & FLAG_PRESCRIBED) != 0u) { return; }
    if (ps1.mass <= EPSILON || ps2.mass <= EPSILON) { return; }

    let relOn = (uniforms.toggles0 & RELATIVITY_BIT) != 0u;
    let bhOn = (uniforms.toggles0 & BLACK_HOLE_BIT) != 0u;   // holes have no hair, and need Relativity
    let annihilate = !bhOn && ((ps1.flags ^ ps2.flags) & FLAG_ANTIMATTER) != 0u;
    if (relOn && !annihilate) { return; }

    let claim1 = atomicExchange(&collisionClaims[idx1], 1u);
    let claim2 = atomicExchange(&collisionClaims[idx2], 1u);
    if (claim1 != 0u || claim2 != 0u) {
        // Release any claim taken, so the body can merge next substep
        if (claim1 == 0u) { atomicStore(&collisionClaims[idx1], 0u); }
        if (claim2 == 0u) { atomicStore(&collisionClaims[idx2], 0u); }
        return;
    }

    var aux1 = particleAux[idx1];
    var aux2 = particleAux[idx2];

    // Minimum-image displacement from p1 to p2 (handles all topologies).
    var dx12 = ps2.posX - ps1.posX;
    var dy12 = ps2.posY - ps1.posY;
    if (uniforms.boundaryMode == BOUND_LOOP) {
        let mi = fullMinImageP(ps1.posX, ps1.posY, ps2.posX, ps2.posY,
                                 uniforms.domainW, uniforms.domainH, uniforms.topologyMode);
        dx12 = mi.x;
        dy12 = mi.y;
    }

    if (annihilate) {
        // Annihilation: matter + antimatter -> energy
        let annihilated = min(ps1.mass, ps2.mass);
        // Use minimum-image midpoint: p1 + dx12 * 0.5
        let cx = ps1.posX + dx12 * 0.5;
        let cy = ps1.posY + dy12 * 0.5;

        let fraction1 = annihilated / ps1.mass;
        let fraction2 = annihilated / ps2.mass;
        let keAnn = fraction1 * particleKE(ps1) + fraction2 * particleKE(ps2);
        let annPx = (ps1.velWX + ps2.velWX) * annihilated;
        let annPy = (ps1.velWY + ps2.velWY) * annihilated;

        // The event, for its photons (merge-photons.wgsl)
        let slot = atomicAdd(&mergeCounter, 1u);
        if (slot < arrayLength(&mergeResults)) {
            mergeResults[slot].p0 = vec4<f32>(cx, cy, 2.0 * annihilated + keAnn, f32(MERGE_ANNIHILATION));
            mergeResults[slot].p1 = vec4<f32>(annPx, annPy, 0.0, 0.0);
        }

        ps1.mass -= annihilated;
        ps2.mass -= annihilated;
        if (ps1.mass > EPSILON) {
            ps1.baseMass *= ps1.mass / (ps1.mass + annihilated);
        } else {
            ps1.baseMass = 0.0;
        }
        if (ps2.mass > EPSILON) {
            ps2.baseMass *= ps2.mass / (ps2.mass + annihilated);
        } else {
            ps2.baseMass = 0.0;
        }

        // Retire particles with zero mass
        // Store pre-annihilation mass and coordinate angular velocity
        if (ps1.mass <= EPSILON) {
            ps1.flags = (ps1.flags & ~FLAG_ALIVE) | FLAG_RETIRED;
            aux1.deathTime = uniforms.simTime;
            aux1.deathMass = annihilated; // full pre-annihilation mass (was all consumed)
            let sr1 = ps1.angW * pow(ps1.mass, 1.0 / 3.0);
            aux1.deathAngVel = select(ps1.angW, ps1.angW / sqrt(1.0 + sr1 * sr1), relOn);
        }
        if (ps2.mass <= EPSILON) {
            ps2.flags = (ps2.flags & ~FLAG_ALIVE) | FLAG_RETIRED;
            aux2.deathTime = uniforms.simTime;
            aux2.deathMass = annihilated; // full pre-annihilation mass (was all consumed)
            let sr2 = ps2.angW * pow(ps2.mass, 1.0 / 3.0);
            aux2.deathAngVel = select(ps2.angW, ps2.angW / sqrt(1.0 + sr2 * sr2), relOn);
        }

        particleState[idx1] = ps1;
        particleState[idx2] = ps2;
        particleAux[idx1] = aux1;
        particleAux[idx2] = aux2;
        return;
    }

    // ── A merge without Relativity (the header) ──
    // The velocities level with the positions, as the ledger takes them (half the last kick)
    let f1 = allForces[idx1].totalForce;
    let f2 = allForces[idx2].totalForce;
    let w1 = vec2(ps1.velWX, ps1.velWY);
    let w2 = vec2(ps2.velWX, ps2.velWY);
    let s1 = w1 + f1 * (0.5 * uniforms.dt / ps1.mass);
    let s2 = w2 + f2 * (0.5 * uniforms.dt / ps2.mass);
    let rest = ps1.mass + ps2.mass;
    let invRest = 1.0 / rest;
    let pSync = ps1.mass * s1 + ps2.mass * s2;
    let r12 = vec2(dx12, dy12);
    let toX = r12 * (ps2.mass * invRest);                  // the centre of mass, from body 1
    let newX = ps1.posX + toX.x;
    let newY = ps1.posY + toX.y;
    let Q = ps1.charge + ps2.charge;

    // Angular momentum about the centre of mass: the orbit and both spins
    let a1 = -toX;
    let a2 = r12 - toX;
    let bodyR1Sq = pow(ps1.mass, 2.0 / 3.0);
    let bodyR2Sq = pow(ps2.mass, 2.0 / 3.0);
    let L = a1.x * (ps1.mass * s1.y) - a1.y * (ps1.mass * s1.x)
          + a2.x * (ps2.mass * s2.y) - a2.y * (ps2.mass * s2.x)
          + INERTIA_K * ps1.mass * bodyR1Sq * ps1.angW
          + INERTIA_K * ps2.mass * bodyR2Sq * ps2.angW;

    // The pair's energies beyond their rest masses: kinetic, spin, and their bond with its dipoles
    let t = uniforms.toggles0;
    let mu1 = bodyMu(ps1);
    let mu2 = bodyMu(ps2);
    let kr12 = kernel(length(r12), aux1.radius + aux2.radius);
    var e0 = 0.5 * ps1.mass * dot(s1, s1) + 0.5 * ps2.mass * dot(s2, s2)
           + 0.5 * INERTIA_K * ps1.mass * bodyR1Sq * ps1.angW * ps1.angW
           + 0.5 * INERTIA_K * ps2.mass * bodyR2Sq * ps2.angW * ps2.angW
           + newtonBond(ps1.mass, ps1.charge, mu1, ps2.mass, ps2.charge, mu2, r12, aux1.radius + aux2.radius);
    if ((t & MAGNETIC_BIT) != 0u) {
        e0 += MAG_MOMENT_K * ps1.charge * ps1.angW * bodyR1Sq * MAG_MOMENT_K * ps2.charge * ps2.angW * bodyR2Sq * kr12.y;
    }
    if ((t & GRAVITOMAG_BIT) != 0u) {
        e0 -= INERTIA_K * ps1.mass * bodyR1Sq * ps1.angW * INERTIA_K * ps2.mass * bodyR2Sq * ps2.angW * kr12.y;
    }

    // Their bonds with every other body, against the merged body's per unit mass (A) and charge (B),
    // at its radius at the rest masses (which matters only in contact with a third)
    let keep2 = ps2.mass > ps1.mass;
    let muX = select(mu1, mu2, keep2);
    let RX = pow(rest, 1.0 / 3.0);
    var A = 0.0;
    var B = 0.0;
    for (var o = 0u; o < uniforms.aliveCount; o++) {
        if (o == idx1 || o == idx2) { continue; }
        let po = particleState[o];
        if ((po.flags & FLAG_ALIVE) == 0u || (po.flags & FLAG_GHOST) != 0u) { continue; }
        let ro = particleAux[o].radius;
        let muO = bodyMu(po);
        var r1 = vec2(po.posX - ps1.posX, po.posY - ps1.posY);
        if (uniforms.boundaryMode == BOUND_LOOP) {
            r1 = fullMinImageP(ps1.posX, ps1.posY, po.posX, po.posY, uniforms.domainW, uniforms.domainH, uniforms.topologyMode);
        }
        let r2 = r1 - r12;
        let rX = r1 - toX;
        e0 += newtonBond(ps1.mass, ps1.charge, mu1, po.mass, po.charge, muO, r1, aux1.radius + ro)
            + newtonBond(ps2.mass, ps2.charge, mu2, po.mass, po.charge, muO, r2, aux2.radius + ro);
        A += newtonBond(1.0, 0.0, muX, po.mass, 0.0, muO, rX, RX + ro);
        B += newtonBond(0.0, Q, muX, 0.0, po.charge, muO, rX, RX + ro);
    }

    // The mass and spin: at the rest masses the spin takes what the energy allows and the rest is
    // light; short of energy there, the mass pays, the spin coming out of it as far as it can
    let pSq2 = 0.5 * dot(pSync, pSync);
    let lo = 0.5 * rest;
    var M = rest;
    var J = L;
    var flash = 0.0;
    let f0 = newtonShortfall(rest, 0.0, rest, e0, pSq2, A, B);
    if (f0 <= 0.0) {
        let I = INERTIA_K * rest * pow(rest, 2.0 / 3.0);
        J = sign(L) * min(abs(L), sqrt(-2.0 * f0 * I));
        flash = -newtonShortfall(rest, J, rest, e0, pSq2, A, B);
    } else if (newtonShortfall(lo, 0.0, rest, e0, pSq2, A, B) > 0.0) {
        // Bound deeper than half the rest masses: no mass closes it, and the merge makes that energy
        M = lo;
        J = 0.0;
    } else if (newtonShortfall(lo, L, rest, e0, pSq2, A, B) <= 0.0) {
        M = newtonMass(L, lo, rest, rest, e0, pSq2, A, B);
    } else {
        M = lo;
        let I = INERTIA_K * lo * pow(lo, 2.0 / 3.0);
        J = sign(L) * sqrt(max(-2.0 * I * newtonShortfall(lo, 0.0, rest, e0, pSq2, A, B), 0.0));
    }

    // The new body takes the heavier parent's slot, so it keeps that parent's clock (τ, θ)
    let keepIdx = select(idx1, idx2, keep2);
    let dropIdx = select(idx2, idx1, keep2);
    var dropPs = ps2;
    var dropAux = aux2;
    var keepAux = aux1;
    if (keep2) { dropPs = ps1; dropAux = aux1; keepAux = aux2; }

    // Retire the lighter parent: its death snapshot first
    dropAux.deathTime = uniforms.simTime;
    dropAux.deathMass = dropPs.mass;
    dropAux.deathAngVel = dropPs.angW;
    dropAux.absorber = keepIdx + 1u;

    let newRadius = pow(M, 1.0 / 3.0);
    let newI = INERTIA_K * M * newRadius * newRadius;
    var newPs: ParticleState;
    newPs.posX = newX;
    newPs.posY = newY;
    // The pair's stored momentum, half a kick behind as theirs were: with the pair's net force
    // written below, the ledger's sync gives back the momentum the closure priced
    let pStored = ps1.mass * w1 + ps2.mass * w2;
    newPs.velWX = pStored.x / M;
    newPs.velWY = pStored.y / M;
    newPs.mass = M;
    newPs.charge = Q;
    newPs.angW = select(0.0, J / newI, newI > EPSILON);
    // Under the Higgs the merged body sits at the centre of mass, where its mass ratio m/baseMass
    // is φ's there: until the next mass pass sets it (FLAG_REBASE), the parents' mean ratio.
    // Under the dilaton its baseMass waits on the pass the same way
    let higgsOn = (uniforms.toggles0 & (HIGGS_BIT | DILATON_BIT)) != 0u;
    newPs.baseMass = (ps1.baseMass + ps2.baseMass) * M * invRest;
    // The antimatter flag is p1's (the pair's are alike); the kept slot's world line carries on
    // through the merge, FLAG_WL_BREAK having worldline.wgsl record the jump
    newPs.flags = FLAG_ALIVE | FLAG_WL_BREAK | (ps1.flags & FLAG_ANTIMATTER) | select(0u, FLAG_REBASE, higgsOn);

    // Fresh aux for new particle (unique ID, clean death state)
    keepAux.radius = newRadius;
    keepAux.particleId = 0x80000000u | (uniforms.frameCount * MAX_PARTICLES + keepIdx);
    keepAux.deathTime = 1e38; // sentinel > 1e30 threshold — alive
    keepAux.deathMass = 0.0;
    keepAux.deathAngVel = 0.0;
    keepAux.absorber = 0u;

    dropPs.mass = 0.0;
    dropPs.baseMass = 0.0;
    dropPs.flags = (dropPs.flags & ~FLAG_ALIVE) | FLAG_RETIRED | FLAG_ABSORBED;

    particleState[keepIdx] = newPs;
    particleState[dropIdx] = dropPs;
    particleAux[keepIdx] = keepAux;
    particleAux[dropIdx] = dropAux;
    allForces[keepIdx].totalForce = f1 + f2;
    allForces[dropIdx].totalForce = vec2(0.0);

    writeFlash(newX, newY, flash, vec2(0.0), newRadius, keepAux.particleId);
}

// ─── detectCollisionsPairwise ───
// O(N²) tiled broadphase — no tree required.
// One thread per particle (observer). Scans all j > i to find overlapping pairs.
// Shared TILE_SIZE tile loaded collaboratively per tile (same pattern as pair-force.wgsl).
// Works for both COL_MERGE and COL_BOUNCE.

const TILE_SIZE_COL: u32 = 64u;

struct ColTileEntry {
    posX: f32,
    posY: f32,
    radius: f32,
    valid: u32,   // 1 = alive real particle, 0 = padding
};

var<workgroup> colTile: array<ColTileEntry, TILE_SIZE_COL>;

@compute @workgroup_size(TILE_SIZE_COL)
fn detectCollisionsPairwise(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let pIdx = gid.x;
    let localIdx = lid.x;
    let N = uniforms.aliveCount;

    // Load observer (this thread's particle)
    var alive = false;
    var pPosX: f32 = 0.0;
    var pPosY: f32 = 0.0;
    var pRadius: f32 = 0.0;
    if (pIdx < N) {
        let ps = particleState[pIdx];
        if ((ps.flags & FLAG_ALIVE) != 0u && (ps.flags & FLAG_GHOST) == 0u && ps.mass > 0.0) {
            alive = true;
            pPosX = ps.posX;
            pPosY = ps.posY;
            pRadius = particleAux[pIdx].radius;
        }
    }

    let boundLoop = uniforms.boundaryMode == 2u; // BOUND_LOOP
    let hw = uniforms.domainW * 0.5;
    let hh = uniforms.domainH * 0.5;

    let numTiles = (N + TILE_SIZE_COL - 1u) / TILE_SIZE_COL;

    for (var t: u32 = 0u; t < numTiles; t++) {
        // Collaborative tile load
        let srcIdx = t * TILE_SIZE_COL + localIdx;
        if (srcIdx < N) {
            let sps = particleState[srcIdx];
            let isReal = (sps.flags & FLAG_ALIVE) != 0u
                      && (sps.flags & FLAG_GHOST) == 0u
                      && sps.mass > 0.0;
            colTile[localIdx].posX   = sps.posX;
            colTile[localIdx].posY   = sps.posY;
            colTile[localIdx].radius = particleAux[srcIdx].radius;
            colTile[localIdx].valid  = select(0u, 1u, isReal);
        } else {
            colTile[localIdx].valid = 0u;
        }

        workgroupBarrier();

        // Scan tile: only emit pair when pIdx < srcIdx (unique pairs, lower index emits)
        if (alive) {
            for (var j: u32 = 0u; j < TILE_SIZE_COL; j++) {
                let sIdx = t * TILE_SIZE_COL + j;
                if (sIdx >= N || sIdx <= pIdx) { continue; }
                if (colTile[j].valid == 0u) { continue; }

                var dx = colTile[j].posX - pPosX;
                var dy = colTile[j].posY - pPosY;
                if (boundLoop) {
                    let mi = fullMinImageP(pPosX, pPosY, colTile[j].posX, colTile[j].posY,
                                             uniforms.domainW, uniforms.domainH, uniforms.topologyMode);
                    dx = mi.x;
                    dy = mi.y;
                }

                let distSq = dx * dx + dy * dy;
                let minDist = pRadius + colTile[j].radius;

                if (distSq < minDist * minDist) {
                    let slot = atomicAdd(&pairCounter, 1u);
                    if (slot < arrayLength(&collisionPairs) / 2u) {
                        collisionPairs[slot * 2u]      = pIdx;
                        collisionPairs[slot * 2u + 1u] = sIdx;
                    }
                }
            }
        }

        workgroupBarrier();
    }
}

// ─── resolveBouncePairwise ───
// One thread per detected collision pair.
// Applies Hertz contact impulse + tangential friction to proper velocities (w) and angW.
// Matches CPU _repelPair() — F = delta^1.5, tangential friction with clamped vRel.
// NOTE: The CPU applies this as a force accumulated into the force step.  On the GPU the
// collision step runs AFTER Boris drift, so we apply the impulse directly to velW/angW
// (equivalent to a single-substep impulse p = F·dt with dt = uniforms.dt).

@compute @workgroup_size(64)
fn resolveBouncePairwise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pairIdx = gid.x;
    let numPairs = atomicLoad(&pairCounter);
    if (pairIdx >= numPairs) { return; }

    let idx1 = collisionPairs[pairIdx * 2u];
    let idx2 = collisionPairs[pairIdx * 2u + 1u];

    var ps1 = particleState[idx1];
    var ps2 = particleState[idx2];

    if ((ps1.flags & FLAG_ALIVE) == 0u || (ps2.flags & FLAG_ALIVE) == 0u) { return; }
    // Bodies pass through a prescribed one: it neither collides, merges nor is captured
    if (((ps1.flags | ps2.flags) & FLAG_PRESCRIBED) != 0u) { return; }
    if (ps1.mass <= EPSILON || ps2.mass <= EPSILON) { return; }

    // Atomic claim: prevent concurrent impulse on same particle
    let claim1 = atomicExchange(&collisionClaims[idx1], 1u);
    let claim2 = atomicExchange(&collisionClaims[idx2], 1u);
    if (claim1 != 0u || claim2 != 0u) {
        if (claim1 == 0u) { atomicStore(&collisionClaims[idx1], 0u); }
        if (claim2 == 0u) { atomicStore(&collisionClaims[idx2], 0u); }
        return;
    }

    let aux1 = particleAux[idx1];
    let aux2 = particleAux[idx2];
    let r1 = max(aux1.radius, EPSILON);
    let r2 = max(aux2.radius, EPSILON);

    let boundLoop = uniforms.boundaryMode == BOUND_LOOP;
    var dx = ps2.posX - ps1.posX;
    var dy = ps2.posY - ps1.posY;
    if (boundLoop) {
        let mi = fullMinImageP(ps1.posX, ps1.posY, ps2.posX, ps2.posY,
                                 uniforms.domainW, uniforms.domainH, uniforms.topologyMode);
        dx = mi.x;
        dy = mi.y;
    }

    let distSq = dx * dx + dy * dy;
    let minDist = r1 + r2;
    if (distSq >= minDist * minDist) { return; }

    let dist = sqrt(distSq);
    let delta = minDist - dist;
    if (delta <= 0.0) { return; }

    // Hertz normal force magnitude: F = delta^1.5
    let Fn = delta * sqrt(delta);
    let safeDist = max(dist, EPSILON);
    let nx = dx / safeDist;
    let ny = dy / safeDist;

    // Tangential direction (perpendicular to normal, y-down convention)
    let tx = -ny;
    let ty =  nx;

    let relOn = (uniforms.toggles0 & 32u) != 0u; // RELATIVITY_BIT

    // Coordinate velocities (vel = w / sqrt(1 + w²) when relativity on, else w)
    let w1Sq = ps1.velWX * ps1.velWX + ps1.velWY * ps1.velWY;
    let w2Sq = ps2.velWX * ps2.velWX + ps2.velWY * ps2.velWY;
    let inv1 = select(1.0, 1.0 / sqrt(1.0 + w1Sq), relOn);
    let inv2 = select(1.0, 1.0 / sqrt(1.0 + w2Sq), relOn);
    let v1x = ps1.velWX * inv1;
    let v1y = ps1.velWY * inv1;
    let v2x = ps2.velWX * inv2;
    let v2y = ps2.velWY * inv2;

    // Angular velocity: angVel = angW / sqrt(1 + (angW*r)²) when relativity on
    let sr1 = ps1.angW * r1;
    let sr2 = ps2.angW * r2;
    let av1 = select(ps1.angW, ps1.angW / sqrt(1.0 + sr1 * sr1), relOn);
    let av2 = select(ps2.angW, ps2.angW / sqrt(1.0 + sr2 * sr2), relOn);

    // The contact point sits mid-overlap, a1 = r1 − δ/2 from p1's centre and a2 = r2 − δ/2 from
    // p2's, so a1 + a2 = d and the contact torques cancel the orbital torque of forces applied
    // at the centres exactly (total angular momentum is kept)
    let a1 = r1 - 0.5 * delta;
    let a2 = r2 - 0.5 * delta;
    // Relative tangential velocity at the contact point (surface velocity contribution)
    // v1t = v1·t + av1·a1,  v2t = v2·t - av2·a2  (t = ẑ × n)
    let v1t = v1x * tx + v1y * ty + av1 * a1;
    let v2t = v2x * tx + v2y * ty - av2 * a2;
    let vRel = v1t - v2t;

    let friction = uniforms.bounceFriction;
    let Ft = -friction * Fn * clamp(vRel * 10.0, -1.0, 1.0);

    // Total force on p1 in world space
    let F1x = -nx * Fn + tx * Ft;
    let F1y = -ny * Fn + ty * Ft;

    // Apply as impulse: Δw ≈ F·dt / m
    // (same as CPU which accumulates into force vectors then integrates with dt)
    let dt = uniforms.dt;
    let invM1 = select(0.0, 1.0 / ps1.mass, ps1.mass > EPSILON);
    let invM2 = select(0.0, 1.0 / ps2.mass, ps2.mass > EPSILON);

    ps1.velWX += F1x * dt * invM1;
    ps1.velWY += F1y * dt * invM1;
    ps2.velWX -= F1x * dt * invM2;  // Newton's 3rd law
    ps2.velWY -= F1y * dt * invM2;

    // Angular impulse: τ = a × F_t → ΔangW ≈ τ·dt / I,  I = INERTIA_K·m·r². The torque on p2 has
    // p1's sign: its lever arm (−a2·n) and its force (−Ft·t) both reverse, so with t = ẑ × n,
    // τ1 = (a1·n) × (Ft·t) = +a1·Ft and τ2 = (−a2·n) × (−Ft·t) = +a2·Ft, summing to d·Ft, which
    // the centre forces' orbital torque −d·Ft cancels
    if (friction > 0.0) {
        let I1 = INERTIA_K * ps1.mass * r1 * r1;
        let I2 = INERTIA_K * ps2.mass * r2 * r2;
        if (I1 > EPSILON) { ps1.angW += a1 * Ft * dt / I1; }
        if (I2 > EPSILON) { ps2.angW += a2 * Ft * dt / I2; }
    }

    // Record Hertz force + contact torque in allForces for display (external force arrow)
    var af1 = allForces[idx1];
    af1.f4.x += F1x;
    af1.f4.y += F1y;
    af1.totalForce.x += F1x;
    af1.totalForce.y += F1y;
    if (friction > 0.0) { af1.torques.w += a1 * Ft; }
    allForces[idx1] = af1;

    var af2 = allForces[idx2];
    af2.f4.x -= F1x;
    af2.f4.y -= F1y;
    af2.totalForce.x -= F1x;
    af2.totalForce.y -= F1y;
    if (friction > 0.0) { af2.torques.w += a2 * Ft; }
    allForces[idx2] = af2;

    particleState[idx1] = ps1;
    particleState[idx2] = ps2;
}
