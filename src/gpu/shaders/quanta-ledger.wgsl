// ─── The pools of quanta in the energy ledger ───
// The pools are particles too: their energy, momentum and charge count toward the totals, and
// the pool culls hand what they remove to an escaped-radiation account instead of deleting it.
// A pool's reserve (shared-emit-*.wgsl) counts as the pool does.
//
// Entry points:
//   cullQuanta      — once per step: photons past PHOTON_CULL_AGE and leptons past
//                     LEPTON_CULL_AGE leave the pools, live or waiting, into cosmoAccum (f32 bits,
//                     by compare-and-swap), which the stats readback collects and clears:
//                     [1] the culled energy that redshifts (photons, and leptons' kinetic
//                     energy, taken as relativistic) at the cull, [2–4] its comoving a·(E, px,
//                     py) with all culled momentum, so the escaped background redshifts exactly
//                     whenever it is read; [5] leptons' rest mass, which stays matter; [6] their
//                     charge
//   statsQuanta     — with the stats, STATS_LEDGER_GROUPS workgroups, a slot of each pool a
//                     thread: per-workgroup pool totals at STATS_LEDGER_PART + 8g, which
//                     compute-stats.wgsl statsReduce adds into stats[20..25] (photon E, px, py;
//                     pion and lepton E = m√(1 + w²), px, py), stats[27], the radiation the
//                     bodies have lost but not yet emitted (RadiationState accumulators), and
//                     stats[29], the pion pool's charge
//   sumDelayedWork  — each substep under Relativity with Coulomb, one workgroup: the delayed
//                     fields' power on the bodies that the pair pass left in AllForces.aux.x,
//                     summed into cosmoAccum[7], the delayed fields' column (pair-force.wgsl)

@group(0) @binding(0) var<storage, read_write> photons: array<Photon>;
@group(0) @binding(1) var<storage, read_write> pions: array<Pion>;
@group(0) @binding(2) var<storage, read_write> cosmoAccum: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> stats: array<f32>;
// The pools' counts, live once quanta-compact.wgsl has packed them; entries past them are stale
@group(0) @binding(4) var<storage, read_write> phCount: PoolCount;
@group(0) @binding(5) var<storage, read_write> piCount: PoolCount;
@group(0) @binding(6) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(7) var<storage, read_write> radState: array<RadiationState>;
// scaleA for the culls; aliveCount for statsQuanta (slots past it are stale: a reset keeps them)
struct LedgerA { scaleA: f32, aliveCount: u32, _p1: f32, _p2: f32 };
@group(0) @binding(8) var<uniform> la: LedgerA;
@group(0) @binding(9) var<storage, read_write> allForces: array<AllForces>;

const LEDGER_WG: u32 = 64u;
var<workgroup> wgSum: array<vec3<f32>, LEDGER_WG>;

fn atomicAddF32(slot: u32, v: f32) {
    if (v == 0.0) { return; }
    var old = atomicLoad(&cosmoAccum[slot]);
    loop {
        let res = atomicCompareExchangeWeak(&cosmoAccum[slot], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (res.exchanged) { break; }
        old = res.old_value;
    }
}

/** Sum v over the workgroup into wgSum[0]. Every invocation must call it. */
fn reduce3(lid: u32, v: vec3<f32>) -> vec3<f32> {
    wgSum[lid] = v;
    workgroupBarrier();
    for (var s = LEDGER_WG / 2u; s > 0u; s >>= 1u) {
        if (lid < s) { wgSum[lid] += wgSum[lid + s]; }
        workgroupBarrier();
    }
    let total = wgSum[0];
    workgroupBarrier();
    return total;
}

@compute @workgroup_size(LEDGER_WG)
fn cullQuanta(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let i = gid.x;
    var photon = vec3(0.0);   // what redshifts: E, px, py
    var restMass = 0.0;
    var charge = 0.0;
    let kept = QUANTUM_ALIVE | QUANTUM_WAITING;
    if (i < min(atomicLoad(&phCount.n), arrayLength(&photons))) {
        var ph = photons[i];
        if ((ph.flags & kept) != 0u && ph.lifetime > PHOTON_CULL_AGE) {
            ph.flags &= ~kept;
            photons[i] = ph;
            photon = ph.energy * vec3(1.0, ph.velX, ph.velY);
        }
    }
    if (i < min(atomicLoad(&piCount.n), arrayLength(&pions))) {
        var pi = pions[i];
        if ((pi.flags & kept) != 0u && pi.kind == 1u && pi.energy > LEPTON_CULL_AGE) {
            pi.flags &= ~kept;
            pions[i] = pi;
            let w = vec2(pi.wX, pi.wY);
            photon += pi.mass * vec3(sqrt(1.0 + dot(w, w)) - 1.0, w);
            restMass = pi.mass;
            charge = pi.charge;
        }
    }
    let ph = reduce3(lid, photon);
    let rest = reduce3(lid, vec3(restMass, charge, 0.0));
    if (lid == 0u) {
        atomicAddF32(1u, ph.x);
        atomicAddF32(2u, ph.x * la.scaleA);
        atomicAddF32(3u, ph.y * la.scaleA);
        atomicAddF32(4u, ph.z * la.scaleA);
        atomicAddF32(5u, rest.x);
        atomicAddF32(6u, rest.y);
    }
}

@compute @workgroup_size(LEDGER_WG)
fn statsQuanta(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u,
               @builtin(local_invocation_index) lid: u32) {
    var ph = vec3(0.0);
    var pi = vec3(0.0);
    var charge = 0.0;
    let kept = QUANTUM_ALIVE | QUANTUM_WAITING;
    let nPh = min(atomicLoad(&phCount.n), arrayLength(&photons));
    let nPi = min(atomicLoad(&piCount.n), arrayLength(&pions));
    let nBodies = min(la.aliveCount, min(arrayLength(&particles), arrayLength(&radState)));
    let stride = STATS_LEDGER_GROUPS * LEDGER_WG;
    for (var i = gid.x; i < nPh; i += stride) {
        let p = photons[i];
        if ((p.flags & kept) != 0u) { ph += p.energy * vec3(1.0, p.velX, p.velY); }
    }
    for (var i = gid.x; i < nPi; i += stride) {
        let p = pions[i];
        if ((p.flags & kept) != 0u) {
            let w = vec2(p.wX, p.wY);
            pi += p.mass * vec3(sqrt(1.0 + dot(w, w)), w);
            charge += p.charge;
        }
    }
    // Energy taken from bodies and waiting for a whole quantum: Larmor, Hawking (rest frame)
    // and pion emission
    var pending = 0.0;
    for (var i = gid.x; i < nBodies; i += stride) {
        if ((particles[i].flags & FLAG_ALIVE) == 0u) { continue; }
        let r = radState[i];
        pending += r.radAccum + r.hawkAccum + r.yukawaRadAccum;
    }
    let phTotal = reduce3(lid, ph);
    let piTotal = reduce3(lid, pi);
    let pendTotal = reduce3(lid, vec3(pending, charge, 0.0));
    if (lid == 0u) {
        let b = STATS_LEDGER_PART + wid.x * 8u;
        stats[b] = phTotal.x;
        stats[b + 1u] = phTotal.y;
        stats[b + 2u] = phTotal.z;
        stats[b + 3u] = piTotal.x;
        stats[b + 4u] = piTotal.y;
        stats[b + 5u] = piTotal.z;
        stats[b + 6u] = pendTotal.x;
        stats[b + 7u] = pendTotal.y;
    }
}

@compute @workgroup_size(LEDGER_WG)
fn sumDelayedWork(@builtin(local_invocation_index) lid: u32) {
    let n = min(la.aliveCount, min(arrayLength(&particles), arrayLength(&allForces)));
    var work = 0.0;
    for (var i = lid; i < n; i += LEDGER_WG) {
        if ((particles[i].flags & FLAG_ALIVE) == 0u) { continue; }
        let w = allForces[i].aux.x;
        if (w == w) { work += w; }
    }
    let total = reduce3(lid, vec3(work, 0.0, 0.0));
    if (lid == 0u) { atomicAddF32(7u, total.x); }
}
