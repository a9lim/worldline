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
//   addDelayedWork  — each substep under Relativity with Coulomb, a body a thread: the energy
//                     the delayed fields took from the body beyond Darwin's equal-time force,
//                     which the pair pass left in AllForces.aux.x, into its light's accumulator
//                     (pair-force.wgsl), so its photons carry its share of the charges' coherent
//                     emission
//   settleFind,     — each substep under Relativity with Radiation: a body whose light or pion
//   settleApply       accumulator owes more than half a photon's quantum hands the debt to the
//                     nearest body whose same accumulator is in credit. A body's share of its
//                     system's coherent emission can run negative for good (two like charges of
//                     different q/m: the partner's field feeds the one whose dipole it cancels),
//                     and left where it is, the debt never emits while the creditor emits its whole
//                     share, so the pool would hold more than the system radiated. settleFind names
//                     each debtor's creditor in AllForces.aux.w (slot + 1, light's in the low 16
//                     bits, pions' in the high); settleApply moves the debts, one thread in slot
//                     order, so no two debts race for one creditor
//   inheritPending  — once a frame, before the retired bodies' flush (radiation.wgsl): a body a
//                     merge took in hands what it had booked but not emitted (its light, Hawking's
//                     and its pions', a debt included) to the body that took it in
//                     (ParticleAux.absorber), following a frame's chain of merges to a live body.
//                     The ledger sums pending energy over live bodies and a flushed photon can't
//                     carry a debt, so without it a merge lost what its parents owed and, without
//                     Radiation, what they were owed. One thread in slot order, as settleApply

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
// and, for settleFind, the domain's size when it wraps (0 when open), for the nearest image
struct LedgerA { scaleA: f32, aliveCount: u32, wrapW: f32, wrapH: f32 };
@group(0) @binding(8) var<uniform> la: LedgerA;
@group(0) @binding(9) var<storage, read_write> allForces: array<AllForces>;
@group(0) @binding(10) var<storage, read> particleAux: array<ParticleAux>;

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
fn addDelayedWork(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let n = min(la.aliveCount, min(arrayLength(&particles), min(arrayLength(&allForces), arrayLength(&radState))));
    if (i >= n || (particles[i].flags & FLAG_ALIVE) == 0u) { return; }
    let w = allForces[i].aux.x;
    if (w == w) { radState[i].radAccum += w; }
}

// ─── Debts between accumulators ───

const DEBT: f32 = 0.5 * PHOTON_QUANTUM;
const DEBTS_MAX: u32 = 256u;

fn gap(a: vec2<f32>, b: vec2<f32>) -> f32 {
    var d = b - a;
    if (la.wrapW > 0.0) { d.x -= la.wrapW * round(d.x / la.wrapW); }
    if (la.wrapH > 0.0) { d.y -= la.wrapH * round(d.y / la.wrapH); }
    return dot(d, d);
}

@compute @workgroup_size(LEDGER_WG)
fn settleFind(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let n = min(la.aliveCount, min(arrayLength(&particles), min(arrayLength(&allForces), arrayLength(&radState))));
    if (i >= n || (particles[i].flags & FLAG_ALIVE) == 0u) { return; }
    let owesLight = radState[i].radAccum < -DEBT;
    let owesPions = radState[i].yukawaRadAccum < -DEBT;
    if (!owesLight && !owesPions) { return; }
    let at = vec2(particles[i].posX, particles[i].posY);
    var bestLight = 3.4e38;
    var bestPions = 3.4e38;
    var light = 0u;
    var pions = 0u;
    for (var j = 0u; j < n; j++) {
        if (j == i || (particles[j].flags & FLAG_ALIVE) == 0u) { continue; }
        let d = gap(at, vec2(particles[j].posX, particles[j].posY));
        if (owesLight && radState[j].radAccum > 0.0 && d < bestLight) { bestLight = d; light = j + 1u; }
        if (owesPions && radState[j].yukawaRadAccum > 0.0 && d < bestPions) { bestPions = d; pions = j + 1u; }
    }
    var af = allForces[i];
    af.aux.w = bitcast<f32>(light | (pions << 16u));
    allForces[i] = af;
}

var<workgroup> debtors: array<u32, DEBTS_MAX>;
var<workgroup> debtCount: atomic<u32>;

@compute @workgroup_size(LEDGER_WG)
fn settleApply(@builtin(local_invocation_index) lid: u32) {
    let n = min(la.aliveCount, min(arrayLength(&particles), min(arrayLength(&allForces), arrayLength(&radState))));
    if (lid == 0u) { atomicStore(&debtCount, 0u); }
    workgroupBarrier();
    for (var i = lid; i < n; i += LEDGER_WG) {
        if (bitcast<u32>(allForces[i].aux.w) != 0u) {
            let k = atomicAdd(&debtCount, 1u);
            if (k < DEBTS_MAX) { debtors[k] = i; }
        }
    }
    workgroupBarrier();
    if (lid != 0u) { return; }
    // In slot order, so the same debts settle the same way (the rest wait a substep)
    let count = min(atomicLoad(&debtCount), DEBTS_MAX);
    for (var k = 1u; k < count; k++) {
        let v = debtors[k];
        var m = k;
        while (m > 0u && debtors[m - 1u] > v) { debtors[m] = debtors[m - 1u]; m--; }
        debtors[m] = v;
    }
    for (var k = 0u; k < count; k++) {
        let i = debtors[k];
        let t = bitcast<u32>(allForces[i].aux.w);
        let light = t & 0xFFFFu;
        let pions = t >> 16u;
        if (light != 0u && radState[i].radAccum < 0.0) {
            radState[light - 1u].radAccum += radState[i].radAccum;
            radState[i].radAccum = 0.0;
        }
        if (pions != 0u && radState[i].yukawaRadAccum < 0.0) {
            radState[pions - 1u].yukawaRadAccum += radState[i].yukawaRadAccum;
            radState[i].yukawaRadAccum = 0.0;
        }
    }
}

var<workgroup> heirs: array<u32, DEBTS_MAX>;
var<workgroup> heirCount: atomic<u32>;

@compute @workgroup_size(LEDGER_WG)
fn inheritPending(@builtin(local_invocation_index) lid: u32) {
    let n = min(la.aliveCount, min(arrayLength(&particles), min(arrayLength(&particleAux), arrayLength(&radState))));
    if (lid == 0u) { atomicStore(&heirCount, 0u); }
    workgroupBarrier();
    for (var i = lid; i < n; i += LEDGER_WG) {
        if ((particles[i].flags & FLAG_ALIVE) != 0u || particleAux[i].absorber == 0u) { continue; }
        let rs = radState[i];
        if (rs.radAccum != 0.0 || rs.hawkAccum != 0.0 || rs.yukawaRadAccum != 0.0) {
            let k = atomicAdd(&heirCount, 1u);
            if (k < DEBTS_MAX) { heirs[k] = i; }
        }
    }
    workgroupBarrier();
    if (lid != 0u) { return; }
    let count = min(atomicLoad(&heirCount), DEBTS_MAX);
    for (var k = 1u; k < count; k++) {
        let v = heirs[k];
        var m = k;
        while (m > 0u && heirs[m - 1u] > v) { heirs[m] = heirs[m - 1u]; m--; }
        heirs[m] = v;
    }
    for (var k = 0u; k < count; k++) {
        let i = heirs[k];
        var j = particleAux[i].absorber;
        for (var hop = 0u; hop < 8u && j != 0u && j <= n && (particles[j - 1u].flags & FLAG_ALIVE) == 0u; hop++) {
            j = particleAux[j - 1u].absorber;
        }
        if (j == 0u || j > n || (particles[j - 1u].flags & FLAG_ALIVE) == 0u) { continue; }
        var rs = radState[i];
        var h = radState[j - 1u];
        h.radAccum += rs.radAccum;
        h.hawkAccum += rs.hawkAccum;
        h.yukawaRadAccum += rs.yukawaRadAccum;
        radState[j - 1u] = h;
        rs.radAccum = 0.0;
        rs.hawkAccum = 0.0;
        rs.yukawaRadAccum = 0.0;
        radState[i] = rs;
    }
}
