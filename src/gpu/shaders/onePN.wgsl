// ─── 1PN Force Recomputation (Velocity-Verlet Correction) ───
// Recomputes the 1PN pair forces (shared-1pn.wgsl: EIH remainder, Bažański, scalar Breit)
// at post-drift positions and velocities, then corrects the kick by half their change.
//
// Three entry points:
//   compute1PN     — recomputes 1PN forces at post-drift positions (O(N²) pairwise;
//                    OBSERVERS_PER_GROUP bodies per workgroup, their sources split over lanes)
//   compute1PNTree — recomputes 1PN forces via Barnes-Hut tree walk (O(N log N))
//   vvKick1PN      — applies VV correction kick: w += (f1pn_new - f1pn_old) * dt/(2m)
//
// Prepended with: wgslConstants + shared-structs.wgsl + shared-topology.wgsl + shared-rng.wgsl
//   + shared-relativity.wgsl + shared-tree-nodes.wgsl + shared-worldline.wgsl + shared-1pn.wgsl.
// With Relativity on, each source acts from its delayed state, without aberration (1PN is
// already O(v²/c²)). Retired particles are excluded from 1PN.

const NONE: i32 = -1;
const MAX_STACK: u32 = 48u;

// Uses SimUniforms from shared-structs.wgsl (prepended).
@group(0) @binding(0) var<uniform> u: SimUniforms;

// Group 1: particle state (read_write for encoder compat)
@group(1) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> derived: array<ParticleDerived>;

// Group 2: force outputs (particleState accessed via group 1 to avoid aliasing)
@group(2) @binding(0) var<storage, read_write> allForces: array<AllForces>;
@group(2) @binding(1) var<storage, read_write> f1pnOld: array<f32>; // rw for encoder compat

// Group 3: world lines, and the BH tree nodes (compute1PNTree only; accessor fns from
// shared-tree-nodes.wgsl reference 'nodes')
@group(3) @binding(0) var<storage, read_write> wlData: array<f32>;
@group(3) @binding(1) var<storage, read_write> wlMeta: array<u32>;
@group(3) @binding(2) var<storage, read_write> nodes: array<u32>;

struct PNObserver {
    pos: vec2<f32>,
    vel: vec2<f32>,
    mass: f32,
    charge: f32,
    radius: f32,
};

fn pnObserver(i: u32, relOn: bool) -> PNObserver {
    var o: PNObserver;
    let p = particles[i];
    o.pos = vec2(p.posX, p.posY);
    // Current (post-drift) velocity: this is the endpoint of the VV correction
    let w = vec2(p.velWX, p.velWY);
    o.vel = select(w, w * inverseSqrt(1.0 + dot(w, w)), relOn);
    o.mass = p.mass;
    o.charge = p.charge;
    o.radius = sqrt(derived[i].radiusSq);
    return o;
}

/** 1PN force on observer o from a source at r = source − observer. */
fn pnFromSource(o: PNObserver, r: vec2<f32>, sVel: vec2<f32>, sMass: f32, sCharge: f32,
                sRadius: f32, relOn: bool) -> vec2<f32> {
    let gmOn = (u.toggles0 & GRAVITOMAG_BIT) != 0u;
    let coulOn = (u.toggles0 & COULOMB_BIT) != 0u;
    // Scalar Breit within the force pass's Yukawa cutoff (μr < 6), so the recompute matches it
    let yukMu = u.yukawaMu;
    let yukIn = (u.toggles0 & YUKAWA_BIT) != 0u && yukMu > EPSILON && dot(r, r) * yukMu * yukMu < 36.0;
    let rLen = length(r);
    let kr = kernel(rLen, o.radius + sRadius);
    return pair1PN(r, rLen, kr.x, rLen * kr.y, o.vel, sVel, o.mass, sMass, o.charge, sCharge,
                   gmOn, gmOn && coulOn, yukIn, relOn,
                   u.yukawaMu, u.yukawaCoupling);
}

/**
 * 1PN force on observer o from source j: delayed with Relativity on, else instantaneous. A
 * retired source (Relativity only) acts from its world line until the light from its end has
 * passed, as in the force pass: its current state is its death snapshot, and nothing is alive.
 */
fn pnFromParticle(o: PNObserver, j: u32, relOn: bool, periodic: bool) -> vec2<f32> {
    let sp = particles[j];
    if (relOn) {
        let alive = (sp.flags & FLAG_ALIVE) != 0u;
        let ret = delayedState(j, o.pos.x, o.pos.y, u.simTime,
                                vec2(sp.posX, sp.posY), select(vec2(0.0), vec2(sp.velWX, sp.velWY), alive),
                                select(0.0, sp.angW, alive), select(0.0, sp.mass, alive), sp.charge,
                                alive, periodic, u.domainW, u.domainH, u.topologyMode, u.scaleA);
        if (!ret.valid) { return vec2(0.0); }
        // The radius as the force pass takes it (makeDelayedSource)
        let bodyRadSq = pow(max(ret.mass, EPSILON), 2.0 / 3.0);
        let J = INERTIA_K * ret.mass * ret.angw * bodyRadSq;
        let bhOn = (u.toggles0 & BLACK_HOLE_BIT) != 0u;
        return pnFromSource(o, ret.rel, ret.vel, ret.mass, ret.charge,
                            kernelRadius(ret.mass, ret.charge, J, bhOn), true);
    }
    var d = vec2(sp.posX, sp.posY) - o.pos;
    if (periodic) { d = fullMinImageP(o.pos.x, o.pos.y, sp.posX, sp.posY, u.domainW, u.domainH, u.topologyMode); }
    return pnFromSource(o, d, vec2(sp.velWX, sp.velWY), sp.mass, sp.charge, sqrt(derived[j].radiusSq), false);
}

fn write1PN(i: u32, f: vec2<f32>) {
    var afOut = allForces[i];
    afOut.f2.x = select(f.x, 0.0, f.x != f.x);
    afOut.f2.y = select(f.y, 0.0, f.y != f.y);
    allForces[i] = afOut;
}

const PN_LANES: u32 = 256u / OBSERVERS_PER_GROUP;
var<workgroup> shPN: array<vec2<f32>, 256>;

@compute @workgroup_size(256)
fn compute1PN(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
    let lane = lid.x % PN_LANES;
    let i = wg.x * OBSERVERS_PER_GROUP + lid.x / PN_LANES;
    let ok = i < u.aliveCount && (particles[min(i, u.aliveCount - 1u)].flags & FLAG_ALIVE) != 0u;

    let relOn = (u.toggles0 & RELATIVITY_BIT) != 0u;
    let periodic = u.boundaryMode == BOUND_LOOP;
    var f = vec2(0.0);
    if (ok) {
        let o = pnObserver(i, relOn);
        for (var j = lane; j < u.aliveCount; j += PN_LANES) {
            if (j == i) { continue; }
            let flags = particles[j].flags;
            let retired = relOn && (flags & FLAG_RETIRED) != 0u;
            if ((flags & FLAG_ALIVE) == 0u && !retired) { continue; }
            f += pnFromParticle(o, j, relOn, periodic);
        }
    }
    shPN[lid.x] = f;
    workgroupBarrier();
    for (var s = PN_LANES / 2u; s > 0u; s >>= 1u) {
        if (lane < s) { shPN[lid.x] += shPN[lid.x + s]; }
        workgroupBarrier();
    }
    if (ok && lane == 0u) { write1PN(i, shPN[lid.x]); }
}

@compute @workgroup_size(64)
fn compute1PNTree(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= u.aliveCount) { return; }
    if ((particles[i].flags & FLAG_ALIVE) == 0u) { return; }
    if ((particles[i].flags & FLAG_GHOST) != 0u) { return; } // Ghosts don't receive forces

    let relOn = (u.toggles0 & RELATIVITY_BIT) != 0u;
    let periodic = u.boundaryMode == BOUND_LOOP;
    let o = pnObserver(i, relOn);
    var f = vec2(0.0);

    // Stack-based BH tree walk
    var stack: array<u32, 48>;
    var stackTop: u32 = 1u;
    stack[0] = 0u; // root

    loop {
        if (stackTop == 0u) { break; }
        stackTop -= 1u;
        let nodeIdx = stack[stackTop];

        // Ghost leaves weigh nothing (tree-build.wgsl), so they end here
        let nodeMass = getTotalMass(nodeIdx);
        if (nodeMass < EPSILON) { continue; }

        let comX = getComX(nodeIdx);
        let comY = getComY(nodeIdx);
        var d = vec2(comX, comY) - o.pos;
        if (periodic) {
            d = fullMinImageP(o.pos.x, o.pos.y, comX, comY, u.domainW, u.domainH, u.topologyMode);
        }
        let dSq = dot(d, d);
        let size = getMaxX(nodeIdx) - getMinX(nodeIdx);

        let isLeaf = getNW(nodeIdx) == NONE;
        let particleIdx = getParticleIndex(nodeIdx);

        if (isLeaf && particleIdx >= 0) {
            let sIdx = u32(particleIdx);
            if (sIdx == i) { continue; }
            // Retired particles are excluded from 1PN
            if ((particles[sIdx].flags & FLAG_ALIVE) == 0u) { continue; }
            f += pnFromParticle(o, sIdx, relOn, periodic);
        } else if (!isLeaf && size * size < (u.bhTheta * u.bhTheta) * dSq &&
                   (!periodic || nodeInOneImage(nodeIdx, o.pos.x, o.pos.y, u.domainW, u.domainH, u.topologyMode))) {
            // Distant node: aggregate data at its current centre of mass
            let avgW = vec2(getTotalMomX(nodeIdx), getTotalMomY(nodeIdx)) / nodeMass;
            let avgV = select(avgW, avgW * inverseSqrt(1.0 + dot(avgW, avgW)), relOn);
            f += pnFromSource(o, d, avgV, nodeMass, getTotalCharge(nodeIdx),
                              kernelRadius(nodeMass, 0.0, 0.0, false), relOn);
        } else if (!isLeaf) {
            // Near field: push 4 children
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
    write1PN(i, f);
}

@compute @workgroup_size(64)
fn vvKick1PN(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= u.aliveCount) { return; }
    if ((particles[i].flags & FLAG_ALIVE) == 0u) { return; }

    let halfDtOverM = u.dt * 0.5 * derived[i].invMass;
    let af1pn = allForces[i].f2;
    let newF = vec2f(af1pn.x, af1pn.y);
    let oldF = vec2f(f1pnOld[i * 2u], f1pnOld[i * 2u + 1u]);
    particles[i].velWX += (newF.x - oldF.x) * halfDtOverM;
    particles[i].velWY += (newF.y - oldF.y) * halfDtOverM;

    // NaN guard
    if (particles[i].velWX != particles[i].velWX || particles[i].velWY != particles[i].velWY) {
        particles[i].velWX = 0.0; particles[i].velWY = 0.0;
    }
}
