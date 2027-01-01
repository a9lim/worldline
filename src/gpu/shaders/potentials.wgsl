// ─── The potentials, before the forces and before the drift (Relativity only) ───
// The near zone's sums (src/near.js is their CPU copy, term for term): each body's Yukawa Y and
// Yv, with gravity the clouds' Z, gravity's Φ = Σ M^g K from the charges they make (M^g = m F(Y + ½Z),
// m without Yukawa) and Ψ = Σ q K, over the sources whose light has reached it, at equal times
// (shared-metric.wgsl's nearSource: a new body acts once the light of its creation arrives, a
// removed one from its death state until the light of its removal passes). The inertia M = m F(Y)
// carries the kinetics and the pairs' velocity terms.
//
// At the force's time:
//   `dress`, with Yukawa: Y, the gate's Yv and (with gravity) Z, from the bare masses.
//   `main`: Φ, Ψ, their gradients and the spin's Lense–Thirring sum, and from them, per body,
//     - the leading acceleration a⁽⁰⁾ = F(W)∇Φ − (q/m)∇Ψ + g + (q/m)E, from which forceTimeW
//       (shared-metric.wgsl) predicts w at the force's time;
//     - the velocity there in Φ and Ψ and the dressing, which derived.vel takes: the pairs'
//       terms read it, and the velocity-dependent laws until the drift writes the body's own;
//     - the static force's weights λ, κ at that momentum, and the body's own shares of ∂H/∂M,
//       (N/S)(F/G − 1), and of ∂H/∂M^g, N/S − 1 + ½Φ, into Yukawa's weights
//       Λ = m[F′(Y)·∂H/∂M + F′(W)·∂H/∂M^g] and Λ_Z = ½m F′(W)·∂H/∂M^g, W = Y + ½Z, and the mass's
//       slope F(Y)·∂H/∂M + F(W)·∂H/∂M^g.
//   `weights`, with gravity or Yukawa: gravity's D^G = Σ_c M_c(αK v_c + βK′/r (r·v_c) r) and
//     Yukawa's D^Y = ½g Σ ν_c[K_Y v_c − g3_Y r(r·v_c)] from those velocities; the pairs' share of
//     the weights, m(w·𝒟/m)·∂f/∂(Φ, Ψ) with 𝒟/m = F D^G + G D^Y, less the shared well's ξ and η
//     (shared-metric.wgsl wellChi), which every body's force reads; and the pairs' shares of
//     ∂H/∂M (the velocity channel, the clouds' spread), ∂H/∂M^g (the wells' own mass factor,
//     the clouds' terms) and ∂H/∂ν, into Λ, Λ_Z, Λv and the slope.
//   `zeta`, with gravity and Yukawa or the Higgs: ∂H/∂M^g through the others' Φ, −Σ_c λ_c K.
// At the drift's midpoint, after the kick, every body carried half the substep along at its
// velocity in the field: `midDress` (with Yukawa) Y, Yv and Z there; `midpoint` Φ, Ψ and 𝒟/m from
// the kicked momenta, each source's velocity read in its force-time Φ, Ψ and dressing (in its
// midpoint's, the pass would need to be two, and the step is second order either way), which
// the drift, the world lines and the clocks read. 𝒟 taken before the kick, with the sources'
// momenta predicted from a⁽⁰⁾, left the step first order: an eccentric binary at M/r = 0.1
// swung by 1.2% of its energy on steps of 1/16, against Newton's 0.01%.
// For the stats, where the bodies are now: `ledgerDress` Y, Yv and Z, then `ledger` Φ and Ψ.
// Tiled like pair-force.wgsl: OBSERVERS_PER_GROUP bodies a workgroup, their sources split over lanes.
// While the near zone's tree runs (near-tree.wgsl), every entry but the ledger's takes its bodies
// in the tree's sorted order and its sources from their group's list and then the pairwise list,
// a far node as one source of its aggregates; the ledger's, for the stats, sum every pair.

const OBSERVERS: u32 = OBSERVERS_PER_GROUP;
const LANES: u32 = 256u / OBSERVERS;
const WG_SIZE: u32 = OBSERVERS * LANES;
const TILE_SIZE: u32 = 64u;

const AT_FORCE: u32 = 0u;
const AT_LEDGER: u32 = 1u;
const AT_MIDPOINT: u32 = 2u;
const AT_WEIGHTS: u32 = 3u;
const AT_DRESS: u32 = 4u;          // Y, Yv and Z at the force's time
const AT_MIDDRESS: u32 = 5u;       // at the drift's midpoint
const AT_LEDGER_DRESS: u32 = 6u;   // now
const AT_ZETA: u32 = 7u;

const SRC_LIVE: u32 = 1u;
const SRC_REMOVED: u32 = 2u;    // acting from its death state
const SRC_NODE: u32 = 3u;       // a far node of the near zone's tree (shared-near.wgsl)

struct PotSource {
    posX: f32, posY: f32,
    velX: f32, velY: f32, // a live body's flat ũ (the gate's uniform motion back), a removed one's last v
    pvX: f32, pvY: f32,   // the velocity D reads: in the metric, a removed one's last v
    mass: f32, charge: f32,   // the bare mass, Yukawa's source (a node's Σm)
    dmass: f32,           // the inertia M = m F(Y) at the pass's time, D^G's (a node's ΣM)
    gmass: f32,           // gravity's charge M^g = m F(Y + ½Z), Φ's (a node's ΣM^g)
    m2: f32,              // m², the clouds' remainder (a node's Σm²)
    angMomentum: f32, radius: f32,
    tMark: f32,           // creation time, or a removed body's death time
    kind: u32,            // 0 none, or SRC_*
    phi: f32, psi: f32,   // its own potentials at the force's time, for the weights' shared well
    wellM: f32, wellQ: f32, // its share of a partner's potentials, per body (wellChiBar): M^g and q
    slot: u32,            // a body's, or NEAR_NO_SLOT
    yukMu: f32,           // Yukawa's μ (a node's mass-weighted mean)
    nuPvX: f32, nuPvY: f32, // ν times the velocity D reads, Yukawa's velocity charge (a node's Σν v)
    lambda: f32,          // its static weight λ, for ζ (a node's Σλ)
};

// The sums a body takes, in lane order: Φ (ζ's Σλ K), Ψ, s2, s4, Lense–Thirring, (Y, Yv), D^Y,
// the wells' own share of ∂H/∂M^g, and the clouds' shares of ∂H/∂M^g and ∂H/∂M (Z in the dress entries)
const SUM_WORDS: u32 = 14u;
const SUM_ROUND: u32 = 7u;

var<workgroup> tile: array<PotSource, TILE_SIZE>;
var<workgroup> laneSums: array<array<f32, SUM_ROUND>, WG_SIZE>;
var<workgroup> wgHeader: array<u32, 3>;   // the tree runs, the bodies, the sources this group sums

@group(0) @binding(0) var<uniform> uniforms: SimUniforms;
@group(1) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> derived: array<ParticleDerived>;
@group(1) @binding(2) var<storage, read_write> particleAux: array<ParticleAux>;
@group(1) @binding(3) var<storage, read_write> potentials: array<Potentials>;
@group(1) @binding(4) var<storage, read_write> wlMeta: array<u32>;
@group(1) @binding(5) var<storage, read_write> near: array<u32>;

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    sumPotentials(wid, nwg, lid, AT_FORCE);
}

@compute @workgroup_size(WG_SIZE)
fn dress(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
         @builtin(local_invocation_id) lid: vec3<u32>) {
    sumPotentials(wid, nwg, lid, AT_DRESS);
}

@compute @workgroup_size(WG_SIZE)
fn weights(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
           @builtin(local_invocation_id) lid: vec3<u32>) {
    sumPotentials(wid, nwg, lid, AT_WEIGHTS);
}

@compute @workgroup_size(WG_SIZE)
fn zeta(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    sumPotentials(wid, nwg, lid, AT_ZETA);
}

@compute @workgroup_size(WG_SIZE)
fn midDress(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>) {
    sumPotentials(wid, nwg, lid, AT_MIDDRESS);
}

@compute @workgroup_size(WG_SIZE)
fn midpoint(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>) {
    sumPotentials(wid, nwg, lid, AT_MIDPOINT);
}

/**
 * For the ledger (compute-stats.wgsl), after the last substep's drift, where the bodies are now,
 * so a body's energy and Newton's pair energy read the same positions: Y and Yv, then Φ and Ψ.
 * They write only those, which the next substep's passes rewrite before anything else reads them.
 */
@compute @workgroup_size(WG_SIZE)
fn ledgerDress(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
               @builtin(local_invocation_id) lid: vec3<u32>) {
    sumPotentials(wid, nwg, lid, AT_LEDGER_DRESS);
}

@compute @workgroup_size(WG_SIZE)
fn ledger(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
    sumPotentials(wid, nwg, lid, AT_LEDGER);
}

fn atMidpoint(at: u32) -> bool { return at == AT_MIDPOINT || at == AT_MIDDRESS; }
fn atLedger(at: u32) -> bool { return at == AT_LEDGER || at == AT_LEDGER_DRESS; }

/** Where a live body is at the pass's time: for the midpoint, half the substep along at its velocity in the field. */
fn carried(i: u32, at: u32) -> vec2<f32> {
    let p = particles[i];
    var x = vec2(p.posX, p.posY);
    if (atMidpoint(at)) {
        let pot = potentials[i];
        x += metricVelF(vec2(p.velWX, p.velWY), metricSN(pot.phi, pot.psi), potDressF(pot)) * (0.5 * uniforms.dt);
    }
    return x;
}

/**
 * The lanes' sums for this workgroup's observers, in lane order, half the words a round (the
 * workgroup's memory holds the tile and one round). Lane 0 of each observer gets the totals.
 */
fn sumLanes(lid: u32, localIdx: u32, lane: u32, v: array<f32, SUM_WORDS>) -> array<f32, SUM_WORDS> {
    var out = v;
    for (var round = 0u; round < SUM_WORDS / SUM_ROUND; round++) {
        for (var c = 0u; c < SUM_ROUND; c++) { laneSums[lid][c] = v[round * SUM_ROUND + c]; }
        workgroupBarrier();
        if (lane == 0u) {
            for (var c = 0u; c < SUM_ROUND; c++) {
                var t = laneSums[localIdx][c];
                for (var l = 1u; l < LANES; l++) { t += laneSums[l * OBSERVERS + localIdx][c]; }
                out[round * SUM_ROUND + c] = t;
            }
        }
        workgroupBarrier();
    }
    return out;
}

/** Body j as a source at the pass's time. */
fn bodySource(j: u32, at: u32) -> PotSource {
    var s: PotSource;
    s.kind = 0u;
    let sp = particles[j];
    let aux = particleAux[j];
    let live = (sp.flags & FLAG_ALIVE) != 0u;
    // A removed body acts on from its death state unless a merge took its mass in
    let removed = !live && (sp.flags & FLAG_RETIRED) != 0u && (sp.flags & FLAG_ABSORBED) == 0u
                  && aux.deathMass > EPSILON;
    if ((live && sp.mass >= EPSILON) || removed) {
        var x = vec2(sp.posX, sp.posY);
        let wj = vec2(sp.velWX, sp.velWY);
        var v = flatVel(wj);
        // The force time's velocity (potentials.wgsl's main), or at the midpoint
        // the kicked w's in the force time's field
        var pv = vec2(derived[j].velX, derived[j].velY);
        let pj = potentials[j];
        if (live) {
            x = carried(j, at);
            if (atMidpoint(at)) {
                pv = select(metricVelF(wj, metricSN(pj.phi, pj.psi), potDressF(pj)), v, (sp.flags & FLAG_PRESCRIBED) != 0u);
            }
        } else {
            v = pv;
        }
        s.posX = x.x;
        s.posY = x.y;
        s.velX = v.x;
        s.velY = v.y;
        s.pvX = pv.x;
        s.pvY = pv.y;
        s.mass = select(aux.deathMass, sp.mass, live);
        s.charge = sp.charge;
        s.angMomentum = select(0.0, derived[j].angMomentum, live);
        s.radius = aux.radius;
        s.tMark = select(aux.deathTime, bitcast<f32>(wlMeta[j * WL_META_STRIDE + 2u]), live);
        s.kind = select(SRC_REMOVED, SRC_LIVE, live);
        if (at == AT_WEIGHTS) {
            s.phi = pj.phi;
            s.psi = pj.psi;
        }
        // The dressing at the pass's time (a removed body keeps its slot's last)
        let mid = atMidpoint(at);
        let Y = select(pj.yukY, pj.yukYMid, mid);
        s.dmass = s.mass * yukawaDressF(Y).x;
        s.gmass = s.mass * yukawaDressF(Y + 0.5 * select(pj.yukZ, pj.yukZMid, mid)).x;
        s.m2 = s.mass * s.mass;
        s.wellM = s.gmass;
        s.wellQ = s.charge;
        s.slot = j;
        s.yukMu = yukawaMuOf(s.mass, sp.baseMass, uniforms.yukawaMu, hasToggle0(HIGGS_BIT));
        let nuPv = s.mass * yukawaDressG(select(pj.yukYv, pj.yukYvMid, mid)).x * pv;
        s.nuPvX = nuPv.x;
        s.nuPvY = nuPv.y;
        s.lambda = pj.lambda;
    }
    return s;
}

/**
 * A far node of the near zone's tree as one source: its tree sources' bare mass, inertia,
 * gravity's charge and charge at their centre of mass (carried, at the midpoint), their Σm², their
 * ΣM u over ΣM, their spins, their M^g-weighted mean Φ and Ψ, the mean body's M^g and charge for
 * the shared well's background and the clouds' bond, and Σν u and Σλ (near-tree.wgsl).
 */
fn nodeSource(node: u32) -> PotSource {
    var s: PotSource;
    s.kind = 0u;
    let m = nearAgg(node, AG_M);
    let M = nearAgg(node, AG_MD);
    if (!(m >= EPSILON) || !(M > 0.0)) { return s; }
    let count = max(nearAgg(node, AG_N), 1.0);
    let u = vec2(nearAgg(node, AG_PX), nearAgg(node, AG_PY)) / M;
    s.posX = nearAgg(node, AG_CX);
    s.posY = nearAgg(node, AG_CY);
    s.velX = u.x;
    s.velY = u.y;
    s.pvX = u.x;
    s.pvY = u.y;
    s.mass = m;
    s.dmass = M;
    s.gmass = nearAgg(node, AG_MG);
    s.m2 = nearAgg(node, AG_M2);
    s.charge = nearAgg(node, AG_Q);
    s.angMomentum = nearAgg(node, AG_J);
    s.radius = nearAgg(node, AG_R);
    s.kind = SRC_NODE;
    s.phi = nearAgg(node, AG_PHI);
    s.psi = nearAgg(node, AG_PSI);
    s.wellM = s.gmass / count;
    s.wellQ = s.charge / count;
    s.slot = NEAR_NO_SLOT;
    s.yukMu = nearAgg(node, AG_YMU) / m;
    s.nuPvX = nearAgg(node, AG_NUVX);
    s.nuPvY = nearAgg(node, AG_NUVY);
    s.lambda = nearAgg(node, AG_LAM);
    return s;
}

fn sumPotentials(wid: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>, at: u32) {
    let localIdx = lid.x % OBSERVERS;
    let lane = lid.x / OBSERVERS;
    let n = uniforms.aliveCount;
    // The near zone's tree, for every entry but the ledger's (shared-near.wgsl)
    if (lid.x == 0u) {
        wgHeader[0] = select(near[NEAR_MODE], 0u, atLedger(at));
        wgHeader[1] = select(n, near[NEAR_ITEMS], wgHeader[0] != 0u);
    }
    let tree = workgroupUniformLoad(&wgHeader[0]) != 0u;
    let bodies = workgroupUniformLoad(&wgHeader[1]);
    let gravOn = hasToggle0(GRAVITY_BIT);
    let coulOn = hasToggle0(COULOMB_BIT);
    let gmOn = hasToggle0(GRAVITOMAG_BIT);
    let yukOn = hasToggle0(YUKAWA_BIT);
    let clouds = gravOn && yukOn;   // the scalar's mass term
    let gy = uniforms.yukawaCoupling;
    let periodic = uniforms.boundaryMode == BOUND_LOOP;
    let dressing = at == AT_DRESS || at == AT_MIDDRESS || at == AT_LEDGER_DRESS;
    // On the world-line clock: before the drift one substep back, at its midpoint half, after it now
    let back = select(select(1.0, 0.5, atMidpoint(at)), 0.0, atLedger(at));
    let pairs = at == AT_MIDPOINT || at == AT_WEIGHTS;
    let T = uniforms.simTime - back * uniforms.dt / uniforms.scaleA;

    for (var groupBase = wid.x * OBSERVERS; groupBase < bodies; groupBase += nwg.x * OBSERVERS) {
        let k = groupBase + localIdx;
        let grp = groupBase / NEAR_GROUP;
        var idx = k;
        if (tree) { idx = near[NEAR_ORDER_AT + min(k, bodies - 1u)]; }
        let alive = k < bodies && (particles[min(idx, n - 1u)].flags & (FLAG_ALIVE | FLAG_GHOST)) == FLAG_ALIVE;
        if (lid.x == 0u) { wgHeader[2] = select(n, nearListLen(grp) + near[NEAR_PAIRS], tree); }
        let count = workgroupUniformLoad(&wgHeader[2]);
        var obs = vec2(0.0);
        var obsR = 0.0;
        var obsMQ = vec2(0.0);   // gravity's charge and the charge, for the shared well
        var obsMass = 0.0;
        var obsPot = vec2(0.0);
        var obsMu = 0.0;
        if (alive) {
            let op = particles[idx];
            let opot = potentials[idx];
            obs = carried(idx, at);
            obsR = particleAux[idx].radius;
            obsMass = op.mass;
            obsMQ = vec2(op.mass * potGravF(opot), op.charge);
            obsPot = vec2(opot.phi, opot.psi);
            obsMu = yukawaMuOf(op.mass, op.baseMass, uniforms.yukawaMu, hasToggle0(HIGGS_BIT));
        }
        let well = at == AT_WEIGHTS && gravOn;

        // At the force's time Φ, Ψ, ∇Φ (s2), ∇Ψ (s4) and Lense–Thirring; for the weights and at the
        // midpoint Φ, Ψ, D^G (s2), and for the weights the shared well's ξ, η (s4) and its own
        // share of ∂H/∂M^g, and the clouds' shares of ∂H/∂M^g and ∂H/∂M (cl); in the dress entries
        // Y and Yv, and Z (cl.x); in ζ's, Σλ K
        var phi = 0.0;
        var psi = 0.0;
        var s2 = vec2(0.0);
        var s4 = vec2(0.0);
        var lt = 0.0;
        var yy = vec2(0.0);
        var dy = vec2(0.0);
        var wm = 0.0;
        var cl = vec2(0.0);

        let numTiles = (count + TILE_SIZE - 1u) / TILE_SIZE;
        for (var t: u32 = 0u; t < numTiles; t++) {
            let tk = lid.x;
            let e = t * TILE_SIZE + tk;
            if (tk < TILE_SIZE) {
                var s: PotSource;
                s.kind = 0u;
                if (e < count) {
                    var src = vec2(e, NEAR_NO_SLOT);
                    if (tree) { src = nearSourceAt(grp, e); }
                    if (src.y != NEAR_NO_SLOT) { s = nodeSource(src.y); } else if (src.x < n) { s = bodySource(src.x, at); }
                }
                tile[tk] = s;
            }
            workgroupBarrier();

            if (alive) {
                for (var jj: u32 = lane; jj < TILE_SIZE; jj += LANES) {
                    let s = tile[jj];
                    if (s.kind == 0u || s.slot == idx) { continue; }
                    let sVel = vec2(s.velX, s.velY);
                    var g = vec3(vec2(s.posX, s.posY) - obs, 1.0);
                    if (s.kind != SRC_NODE) {
                        g = nearSource(obs, vec2(s.posX, s.posY), sVel, s.tMark, s.kind == SRC_REMOVED, T,
                                       periodic, uniforms.domainW, uniforms.domainH, uniforms.topologyMode, uniforms.scaleA);
                    }
                    if (g.z < 0.5) { continue; }
                    let kr = kernel(length(g.xy), obsR + s.radius);
                    // Yukawa's, at the pair's mean μ within the range cutoff μ̄r < 6
                    let mu = 0.5 * (obsMu + s.yukMu);
                    let inRange = yukOn && mu * mu * dot(g.xy, g.xy) < 36.0;
                    if (dressing) {
                        if (inRange) {
                            yy += gy * s.mass * vec2(kernelYukawa(kr, mu).x, yukawaGate(kr.x, mu).x);
                            if (clouds) { cl.x += gy * s.mass * cloudZ(kr.x, mu).x; }
                        }
                        continue;
                    }
                    if (at == AT_ZETA) {
                        // A removed body books no energy in the metric for the observer's mass to move
                        if (s.kind != SRC_REMOVED) { phi += s.lambda * kr.x; }
                        continue;
                    }
                    phi += s.gmass * kr.x;
                    psi += s.charge * kr.x;
                    if (pairs) {
                        s2 += pairD(-g.xy, vec2(s.pvX, s.pvY), s.dmass, kr);
                        if (well) {
                            let chi = wellChiMass(obsMQ.x, obsMQ.y, s.gmass, s.charge, obsPot, vec2(s.phi, s.psi), kr.x,
                                                  s.wellM, s.wellQ, coulOn);
                            s4 += 0.5 * kr.x * chi.yz;
                            // ∂(χK)/∂M^g_o at the pair's background, less this pair's part of ζ's λ_s
                            if (s.kind != SRC_REMOVED) { wm += kr.x * (chi.w - 0.5 * kr.x * chi.y); }
                            // The clouds' terms' ∂/∂M^g_o, g m_s²u_A − g m_o m_s ∂f/∂Σ + M_s q, and
                            // ∂/∂M_o, (M^g_s − 2M_s)q (a node's bond at its mean body's M^g)
                            if (clouds && inRange) {
                                let cp = cloudPair(kr.x, mu, obsMQ.x + s.wellM);
                                let q = cloudQ(kr.x, mu).x;
                                cl += vec2(gy * s.m2 * cp.uA.x - gy * obsMass * s.mass * cp.f.y + s.dmass * q,
                                           (s.gmass - 2.0 * s.dmass) * q);
                            }
                        }
                        if (inRange) {
                            let ky = kernelYukawa(kr, mu);
                            let nv = vec2(s.nuPvX, s.nuPvY);
                            dy += 0.5 * gy * (ky.x * nv - ky.y * dot(g.xy, nv) * g.xy);
                        }
                    } else {
                        s2 += s.gmass * kr.y * g.xy;
                        s4 += s.charge * kr.y * g.xy;
                        lt -= s.angMomentum * kr.y;
                    }
                }
            }
            workgroupBarrier();
        }

        let sums = sumLanes(lid.x, localIdx, lane, array<f32, SUM_WORDS>(
            phi, psi, s2.x, s2.y, s4.x, s4.y, lt, yy.x, yy.y, dy.x, dy.y, wm, cl.x, cl.y));

        if (alive && lane == 0u) {
            let p = particles[idx];
            let m = p.mass;
            let prescribed = (p.flags & FLAG_PRESCRIBED) != 0u;
            // The metric reads Φ and Ψ only where their laws act
            let sPhi = select(0.0, sums[0], gravOn);
            let sPsi = select(0.0, sums[1], gravOn && coulOn);
            if (dressing) {
                let Y = select(vec2(0.0), vec2(sums[7], sums[8]), yukOn);
                let Z = select(0.0, sums[12], clouds);
                if (Y.x == Y.x && Y.y == Y.y && Z == Z) {
                    if (at == AT_MIDDRESS) {
                        potentials[idx].yukYMid = Y.x;
                        potentials[idx].yukYvMid = Y.y;
                        potentials[idx].yukZMid = Z;
                    } else {
                        potentials[idx].yukY = Y.x;
                        potentials[idx].yukYv = Y.y;
                        potentials[idx].yukZ = Z;
                    }
                }
            } else if (at == AT_ZETA) {
                // ∂H/∂M^g through the others' Φ, which the body's gravity's charge sources
                let pot = potentials[idx];
                let fg = yukawaDressF(pot.yukY + 0.5 * pot.yukZ);
                let z = sums[0];
                let lam = pot.yukLam - m * select(0.0, fg.y, yukOn) * z;
                let lamZ = pot.yukLamZ - 0.5 * m * select(0.0, fg.y, clouds) * z;
                let slope = pot.massSlope - fg.x * z;
                if (lam == lam && lamZ == lamZ && slope == slope) {
                    potentials[idx].yukLam = lam;
                    potentials[idx].yukLamZ = lamZ;
                    potentials[idx].massSlope = slope;
                }
            } else if (at == AT_LEDGER) {
                if (sPhi == sPhi && sPsi == sPsi) {
                    potentials[idx].phi = sPhi;
                    potentials[idx].psi = sPsi;
                }
            } else if (at == AT_WEIGHTS) {
                let pot = potentials[idx];
                let w = forceTimeW(p, pot.accel, uniforms.kickDt, uniforms.dt);
                let fd = yukawaDressF(pot.yukY);
                let fg = yukawaDressF(pot.yukY + 0.5 * pot.yukZ);
                let gd = yukawaDressG(pot.yukYv);
                let DG = select(vec2(0.0), vec2(sums[2], sums[3]), gravOn);
                let DY = select(vec2(0.0), vec2(sums[9], sums[10]), yukOn);
                let Dm = fd.x * DG + gd.x * DY;
                // The pairs' share of the weights, at the force time's momentum and field, less
                // the shared well's ξ, η; a prescribed body has no canonical momentum, but its
                // ξ, η move its partners all the same
                let xe = vec2(sums[4], sums[5]);
                if (gravOn && Dm.x == Dm.x && Dm.y == Dm.y && xe.x == xe.x && xe.y == xe.y) {
                    var dlk = -xe;
                    if (!prescribed) { dlk += pairWeights(m, w, pot.phi, pot.psi, Dm, fd.x); }
                    if (dlk.x == dlk.x && dlk.y == dlk.y) {
                        potentials[idx].lambda = pot.lambda + dlk.x;
                        potentials[idx].kappa = pot.kappa + dlk.y;
                        potentials[idx].pairsLambda = dlk.x;
                    }
                }
                // The pairs' shares of ∂H/∂M: through ∂v/∂M = −vF/(mG²) at fixed P, the velocity
                // channel, −(1 − F²/G²)v·D^G + (FG/G²)v·D^Y, and the clouds' spread; of ∂H/∂M^g, the
                // wells' own mass factor and the clouds' terms; and ∂H/∂ν = −v·D^Y. A prescribed
                // body's velocity is its curve's, which no mass moves: the static shares alone
                let v = vec2(derived[idx].velX, derived[idx].velY);
                let GF = metricGF(w, metricSN(pot.phi, pot.psi), fd.x);
                let HMg = select(0.0, sums[11], gravOn) + select(0.0, sums[12], clouds);
                var HM = select(0.0, sums[13], clouds);
                var Hnu = 0.0;
                if (!prescribed) {
                    let c = fd.x / GF;
                    HM += -(1.0 - c * c) * dot(v, DG) + c * gd.x / GF * dot(v, DY);
                    Hnu = -dot(v, DY);
                }
                let lam = vec4(pot.yukLam + m * select(0.0, fd.y * HM + fg.y * HMg, yukOn), m * select(0.0, gd.y, yukOn) * Hnu,
                               pot.massSlope + fd.x * HM + fg.x * HMg + gd.x * Hnu,
                               pot.yukLamZ + 0.5 * m * select(0.0, fg.y, clouds) * HMg);
                if (lam.x == lam.x && lam.y == lam.y && lam.z == lam.z && lam.w == lam.w) {
                    potentials[idx].yukLam = lam.x;
                    potentials[idx].yukLamV = lam.y;
                    potentials[idx].massSlope = lam.z;
                    potentials[idx].yukLamZ = lam.w;
                }
            } else if (at == AT_MIDPOINT) {
                // The drift's 𝒟/m = F D^G + G D^Y at the midpoint's dressing
                let pot = potentials[idx];
                let DG = select(vec2(0.0), vec2(sums[2], sums[3]), gravOn);
                let DY = select(vec2(0.0), vec2(sums[9], sums[10]), yukOn);
                let D = yukawaDressF(pot.yukYMid).x * DG + yukawaDressG(pot.yukYvMid).x * DY;
                if (sPhi == sPhi && sPsi == sPsi && D.x == D.x && D.y == D.y) {
                    potentials[idx].phiMid = sPhi;
                    potentials[idx].psiMid = sPsi;
                    potentials[idx].drift = D;
                }
            } else {
                let mm = max(m, EPSILON);
                let last = potentials[idx];
                var out: Potentials;
                out.phi = sPhi;
                out.psi = sPsi;
                // The dressing the dress entry left (none without Yukawa), and the midpoint's
                // until the midDress entry writes it
                out.yukY = select(0.0, last.yukY, yukOn);
                out.yukYv = select(0.0, last.yukYv, yukOn);
                out.yukZ = select(0.0, last.yukZ, clouds);
                out.yukYMid = out.yukY;
                out.yukYvMid = out.yukYv;
                out.yukZMid = out.yukZ;
                let fd = yukawaDressF(out.yukY);
                let fg = yukawaDressF(out.yukY + 0.5 * out.yukZ);
                let gradPhi = select(vec2(0.0), vec2(sums[2], sums[3]), gravOn);
                let gradPsi = select(vec2(0.0), vec2(sums[4], sums[5]), coulOn);
                out.lenseThirring = select(0.0, sums[6], gmOn);
                // The force reads w at its own time, predicted half a kick ahead by the last kick's
                // dw/dt (boris-fused.wgsl). Deep in a well that differs from Newton's at O(1), and
                // so does the force's dependence on w, so predicting by Newton made each kick wrong
                // at O(dt²) and the step first order (equal masses at Φ ≈ 1.4 gained 1% of their
                // binding a pass on steps of 1/16). A new body's slot holds zero, and Newton's leads.
                let newton = fg.x * gradPhi - (p.charge / mm) * gradPsi
                           + vec2(uniforms.extGx, uniforms.extGy) + (p.charge / mm) * vec2(uniforms.extEx, uniforms.extEy);
                let kicked = (last.accel.x != 0.0 || last.accel.y != 0.0) && last.accel.x == last.accel.x && last.accel.y == last.accel.y;
                out.accel = select(newton, last.accel, kicked);
                // w at the force's time, and the velocity and weights there; the midpoint's
                // fields hold the force time's until the midpoint entry writes them
                let w = forceTimeW(p, out.accel, uniforms.kickDt, uniforms.dt);
                let sn = metricSN(out.phi, out.psi);
                var v = metricVelF(w, sn, fd.x);
                if (prescribed) { v = flatVel(w); }
                let lk = select(vec2(0.0), metricWeights(m, p.charge, w, out.phi, out.psi, coulOn, fd.x, m * (fg.x - fd.x)), gravOn);
                out.lambda = lk.x;
                out.kappa = lk.y;
                out.phiMid = out.phi;
                out.psiMid = out.psi;
                out.drift = vec2(0.0);
                out.pairsLambda = 0.0;
                // The body's own ∂H/∂M and ∂H/∂M^g, from h = (N/S)√(M² + P²/S²) − M + m
                // + (M^g − M)(N/S − 1) + ½M^gΦ: (N/S)(F/G − 1), G = √(F² + w²/S²), and N/S − 1 + ½Φ
                let GF = metricGF(w, sn, fd.x);
                let HM = -sn.y / sn.x * (dot(w, w) / (sn.x * sn.x)) / ((GF + fd.x) * GF);
                let HMg = (sn.y - sn.x) / sn.x + 0.5 * out.phi;
                out.yukLam = m * select(0.0, fd.y * HM + fg.y * HMg, yukOn);
                out.yukLamV = 0.0;
                out.yukLamZ = 0.5 * m * select(0.0, fg.y, clouds) * HMg;
                out.massSlope = fd.x * HM + fg.x * HMg;
                let bad = out.phi != out.phi || out.lambda != out.lambda || v.x != v.x || v.y != v.y
                       || out.massSlope != out.massSlope;
                if (!bad) {
                    potentials[idx] = out;
                    var d = derived[idx];
                    d.velX = v.x;
                    d.velY = v.y;
                    derived[idx] = d;
                }
            }
        }
        workgroupBarrier();
    }
}
