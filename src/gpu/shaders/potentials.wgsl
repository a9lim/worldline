// ─── The potentials, before the forces and before the drift (Relativity only) ───
// Each body's Φ = Σ m K and Ψ = Σ q K over the sources whose light has reached it, at equal
// times (shared-metric.wgsl's nearSource: a new body acts once the light of its creation
// arrives, a removed one from its death state until the light of its removal passes).
//
// `main`, before the forces, at their time, with the gradients and the spin's Lense–Thirring sum.
// From them, per body:
//   - the leading acceleration a⁽⁰⁾ = ∇Φ − (q/m)∇Ψ + g + (q/m)E, from which forceTimeW
//     (shared-metric.wgsl) predicts w at the force's time;
//   - the velocity there in Φ and Ψ, which derived.vel takes: the pairs' terms read it, and the
//     velocity-dependent laws until the drift writes the body's own;
//   - the static force's weights λ, κ at that momentum, the one-body part.
// `weights`, then, under gravity: D = Σ_c m_c(αK v_c + βK′/r (r·v_c) r) from those velocities,
// and the pairs' share of the weights, m(w·D)·∂f/∂(Φ, Ψ), less the shared well's ξ and η
// (shared-metric.wgsl wellChi), which every body's force reads.
// `midpoint`, after the kick, at the drift's midpoint: every body carried half the substep along
// at its velocity in the field, Φ and Ψ there and D from the kicked momenta, each source's
// velocity read in its force-time Φ and Ψ (in its midpoint's, the pass would need to be two, and
// the step is second order either way), which the drift, the world lines and the clocks read. D
// taken before the kick, with the sources' momenta predicted from a⁽⁰⁾, left the step first order:
// an eccentric binary at M/r = 0.1 swung by 1.2% of its energy on steps of 1/16, against Newton's
// 0.01%.
// `ledger`, for the stats, where the bodies are now.
// Yukawa's dressing (Relativity and Yukawa without gravity; docs/DERIVATIONS.md §9, src/yukawa.js
// its CPU copy) rides along: `main` sums Y and the gate's Yv, which dress the velocity it writes;
// `weights` sums D^Y = ½g Σ ν_b[K_Y v_b − g3_Y r(r·v_b)] from those velocities and turns it into
// the static force's weights Λ = ∂H/∂Y, Λv = ∂H/∂Yv and the dressing's share of ∂h/∂m; `midpoint`
// sums Y, Yv and D^Y there for the drift; `ledger` Y and Yv now.
// Tiled like pair-force.wgsl: OBSERVERS_PER_GROUP bodies a workgroup, their sources split over lanes.
// While the near zone's tree runs (near-tree.wgsl), every entry but the ledger takes its bodies
// in the tree's sorted order and its sources from their group's list and then the pairwise list,
// a far node as one source of its aggregates; the ledger, for the stats, sums every pair.

const OBSERVERS: u32 = OBSERVERS_PER_GROUP;
const LANES: u32 = 256u / OBSERVERS;
const WG_SIZE: u32 = OBSERVERS * LANES;
const TILE_SIZE: u32 = 64u;

const AT_FORCE: u32 = 0u;
const AT_LEDGER: u32 = 1u;
const AT_MIDPOINT: u32 = 2u;
const AT_WEIGHTS: u32 = 3u;

const SRC_LIVE: u32 = 1u;
const SRC_REMOVED: u32 = 2u;    // acting from its death state
const SRC_NODE: u32 = 3u;       // a far node of the near zone's tree (shared-near.wgsl)

struct PotSource {
    posX: f32, posY: f32,
    velX: f32, velY: f32, // a live body's flat ũ (the gate's uniform motion back), a removed one's last v
    pvX: f32, pvY: f32,   // the velocity the pairs' D reads: in the metric, a removed one's last v
    mass: f32, charge: f32,
    angMomentum: f32, radius: f32,
    tMark: f32,           // creation time, or a removed body's death time
    kind: u32,            // 0 none, or SRC_*
    phi: f32, psi: f32,   // its own potentials at the force's time, for the weights' shared well
    wellM: f32, wellQ: f32, // its share of a partner's potentials, per body (wellChiBar)
    slot: u32,            // a body's, or NEAR_NO_SLOT
    yukMu: f32,           // Yukawa's μ (a node's mass-weighted mean)
    nuPvX: f32, nuPvY: f32, // ν times the velocity D reads, Yukawa's velocity charge (a node's Σν v)
};

// The sums a body takes, in lane order: Φ, Ψ, s2, s4, Lense–Thirring, (Y, Yv), D^Y
const SUM_WORDS: u32 = 12u;
const SUM_ROUND: u32 = 6u;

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
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    sumPotentials(wid, nwg, lid, AT_FORCE);
}

@compute @workgroup_size(WG_SIZE)
fn weights(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    sumPotentials(wid, nwg, lid, AT_WEIGHTS);
}

@compute @workgroup_size(WG_SIZE)
fn midpoint(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    sumPotentials(wid, nwg, lid, AT_MIDPOINT);
}

/**
 * For the ledger (compute-stats.wgsl), after the last substep's drift: Φ and Ψ of the bodies where
 * they are now, so a body's energy and Newton's pair energy read the same positions. Writes only
 * those two, which the next substep's pass rewrites before anything else reads them.
 */
@compute @workgroup_size(WG_SIZE)
fn ledger(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    sumPotentials(wid, nwg, lid, AT_LEDGER);
}

/** Where a live body is at the pass's time: for the midpoint, half the substep along at its velocity in the field. */
fn carried(i: u32, at: u32) -> vec2<f32> {
    let p = particles[i];
    var x = vec2(p.posX, p.posY);
    if (at == AT_MIDPOINT) {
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
            if (at == AT_MIDPOINT) {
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
        s.wellM = s.mass;
        s.wellQ = s.charge;
        s.slot = j;
        s.yukMu = yukawaMuOf(s.mass, sp.baseMass, uniforms.yukawaMu, hasToggle0(HIGGS_BIT));
        // A removed body keeps the gate it had (its slot's last potentials)
        let nuPv = s.mass * yukawaDressG(pj.yukYv).x * pv;
        s.nuPvX = nuPv.x;
        s.nuPvY = nuPv.y;
    }
    return s;
}

/**
 * A far node of the near zone's tree as one source: its tree sources' mass and charge at their
 * centre of mass (carried, at the midpoint), their Σm u over Σm, their spins, their mean Φ and Ψ,
 * and the mean body's mass and charge for the shared well's background (near-tree.wgsl).
 */
fn nodeSource(node: u32) -> PotSource {
    var s: PotSource;
    s.kind = 0u;
    let M = nearAgg(node, AG_M);
    if (!(M >= EPSILON)) { return s; }
    let count = max(nearAgg(node, AG_N), 1.0);
    let u = vec2(nearAgg(node, AG_PX), nearAgg(node, AG_PY)) / M;
    s.posX = nearAgg(node, AG_CX);
    s.posY = nearAgg(node, AG_CY);
    s.velX = u.x;
    s.velY = u.y;
    s.pvX = u.x;
    s.pvY = u.y;
    s.mass = M;
    s.charge = nearAgg(node, AG_Q);
    s.angMomentum = nearAgg(node, AG_J);
    s.radius = nearAgg(node, AG_R);
    s.kind = SRC_NODE;
    s.phi = nearAgg(node, AG_PHI);
    s.psi = nearAgg(node, AG_PSI);
    s.wellM = M / count;
    s.wellQ = s.charge / count;
    s.slot = NEAR_NO_SLOT;
    s.yukMu = nearAgg(node, AG_YMU) / M;
    s.nuPvX = nearAgg(node, AG_NUVX);
    s.nuPvY = nearAgg(node, AG_NUVY);
    return s;
}

fn sumPotentials(wid: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>, at: u32) {
    let localIdx = lid.x % OBSERVERS;
    let lane = lid.x / OBSERVERS;
    let n = uniforms.aliveCount;
    // The near zone's tree, for every entry but the ledger's (shared-near.wgsl)
    if (lid.x == 0u) {
        wgHeader[0] = select(0u, near[NEAR_MODE], at != AT_LEDGER);
        wgHeader[1] = select(n, near[NEAR_ITEMS], wgHeader[0] != 0u);
    }
    let tree = workgroupUniformLoad(&wgHeader[0]) != 0u;
    let bodies = workgroupUniformLoad(&wgHeader[1]);
    let gravOn = hasToggle0(GRAVITY_BIT);
    let coulOn = hasToggle0(COULOMB_BIT);
    let gmOn = hasToggle0(GRAVITOMAG_BIT);
    // Yukawa's dressing; with gravity Yukawa keeps scalar Breit for now (pair-force.wgsl)
    let yukOn = hasToggle0(YUKAWA_BIT) && hasToggle0(RELATIVITY_BIT) && !gravOn;
    let gy = uniforms.yukawaCoupling;
    let periodic = uniforms.boundaryMode == BOUND_LOOP;
    // On the world-line clock: before the drift one substep back, at its midpoint half, after it now
    let back = select(select(1.0, 0.5, at == AT_MIDPOINT), 0.0, at == AT_LEDGER);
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
        var obsMQ = vec2(0.0);
        var obsPot = vec2(0.0);
        var obsMu = 0.0;
        if (alive) {
            obs = carried(idx, at);
            obsR = particleAux[idx].radius;
            obsMQ = vec2(particles[idx].mass, particles[idx].charge);
            obsPot = vec2(potentials[idx].phi, potentials[idx].psi);
            obsMu = yukawaMuOf(obsMQ.x, particles[idx].baseMass, uniforms.yukawaMu, hasToggle0(HIGGS_BIT));
        }
        let well = at == AT_WEIGHTS && gravOn;

        // At the force's time Φ, Ψ, ∇Φ (s2), ∇Ψ (s4) and Lense–Thirring; for the weights and at the
        // midpoint Φ, Ψ, D (s2), and for the weights the shared well's ξ, η (s4)
        var phi = 0.0;
        var psi = 0.0;
        var s2 = vec2(0.0);
        var s4 = vec2(0.0);
        var lt = 0.0;
        var yy = vec2(0.0);   // Y and the gate's Yv (all but the weights)
        var dy = vec2(0.0);   // D^Y (the weights and the midpoint)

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
                    phi += s.mass * kr.x;
                    psi += s.charge * kr.x;
                    if (pairs) {
                        s2 += pairD(-g.xy, vec2(s.pvX, s.pvY), s.mass, kr);
                        if (well) {
                            let chi = wellChiBar(obsMQ.x, obsMQ.y, s.mass, s.charge, obsPot, vec2(s.phi, s.psi), kr.x,
                                                 s.wellM, s.wellQ, coulOn);
                            s4 += 0.5 * kr.x * chi.yz;
                        }
                    } else {
                        s2 += s.mass * kr.y * g.xy;
                        s4 += s.charge * kr.y * g.xy;
                        lt -= s.angMomentum * kr.y;
                    }
                    // Yukawa's, at the pair's mean μ within the range cutoff μ̄r < 6
                    let mu = 0.5 * (obsMu + s.yukMu);
                    if (yukOn && mu * mu * dot(g.xy, g.xy) < 36.0) {
                        let ky = kernelYukawa(kr, mu);
                        if (at != AT_WEIGHTS) { yy += gy * s.mass * vec2(ky.x, yukawaGate(kr.x, mu).x); }
                        if (pairs) {
                            let nv = vec2(s.nuPvX, s.nuPvY);
                            dy += 0.5 * gy * (ky.x * nv - ky.y * dot(g.xy, nv) * g.xy);
                        }
                    }
                }
            }
            workgroupBarrier();
        }

        let sums = sumLanes(lid.x, localIdx, lane, array<f32, SUM_WORDS>(
            phi, psi, s2.x, s2.y, s4.x, s4.y, lt, yy.x, yy.y, dy.x, dy.y, 0.0));

        if (alive && lane == 0u) {
            // The metric reads Φ and Ψ only where their laws act
            let sPhi = select(0.0, sums[0], gravOn);
            let sPsi = select(0.0, sums[1], gravOn && coulOn);
            let Y = select(vec2(0.0), vec2(sums[7], sums[8]), yukOn);
            let DY = select(vec2(0.0), vec2(sums[9], sums[10]), yukOn);
            if (at == AT_LEDGER) {
                if (sPhi == sPhi && sPsi == sPsi && Y.x == Y.x && Y.y == Y.y) {
                    potentials[idx].phi = sPhi;
                    potentials[idx].psi = sPsi;
                    potentials[idx].yukY = Y.x;
                    potentials[idx].yukYv = Y.y;
                }
            } else if (at == AT_WEIGHTS) {
                // The pairs' share of the weights, at the force time's momentum and field, less
                // the shared well's ξ, η; a prescribed body has no canonical momentum, but its
                // ξ, η move its partners all the same
                let p = particles[idx];
                let D = vec2(sums[2], sums[3]);
                let xe = vec2(sums[4], sums[5]);
                if (gravOn && D.x == D.x && D.y == D.y && xe.x == xe.x && xe.y == xe.y) {
                    let pot = potentials[idx];
                    var dlk = -xe;
                    if ((p.flags & FLAG_PRESCRIBED) == 0u) {
                        let w = forceTimeW(p, pot.accel, uniforms.kickDt, uniforms.dt);
                        dlk += pairWeights(p.mass, w, pot.phi, pot.psi, D);
                    }
                    if (dlk.x == dlk.x && dlk.y == dlk.y) {
                        potentials[idx].lambda = pot.lambda + dlk.x;
                        potentials[idx].kappa = pot.kappa + dlk.y;
                        potentials[idx].pairsLambda = dlk.x;
                    }
                }
                if (yukOn && DY.x == DY.x && DY.y == DY.y) {
                    // Λ = m F′·∂H/∂M and Λv = m G′·∂H/∂ν at the force time's momentum, with
                    //   ∂H/∂M = F/G_F − 1 + F G (w·D^Y)/G_F³   (h's, and the velocity channel's
                    //           through ∂v/∂M = −P M/ε³),   ∂H/∂ν = −v·D^Y,   G_F = √(F² + w²);
                    // a prescribed body has no canonical momentum: its own h's share alone
                    let pot = potentials[idx];
                    let m = p.mass;
                    let w = forceTimeW(p, pot.accel, uniforms.kickDt, uniforms.dt);
                    let fd = yukawaDressF(pot.yukY);
                    let gd = yukawaDressG(pot.yukYv);
                    let GF = sqrt(fd.x * fd.x + dot(w, w));
                    var HM = fd.x / GF - 1.0;
                    var Hnu = 0.0;
                    if ((p.flags & FLAG_PRESCRIBED) == 0u) {
                        HM += fd.x * gd.x * dot(w, DY) / (GF * GF * GF);
                        Hnu = -dot(w, DY) / GF;
                    }
                    let lam = vec3(m * fd.y * HM, m * gd.y * Hnu, fd.x * HM + gd.x * Hnu);
                    if (lam.x == lam.x && lam.y == lam.y && lam.z == lam.z) {
                        potentials[idx].yukLam = lam.x;
                        potentials[idx].yukLamV = lam.y;
                        potentials[idx].yukSlope = lam.z;
                    }
                }
            } else if (at == AT_MIDPOINT) {
                // The drift's 𝒟/m: gravity's D, or Yukawa's G·D^Y at the midpoint's gate
                var D = select(vec2(0.0), vec2(sums[2], sums[3]), gravOn);
                D += yukawaDressG(Y.y).x * DY;
                if (sPhi == sPhi && sPsi == sPsi && D.x == D.x && D.y == D.y && Y.x == Y.x) {
                    potentials[idx].phiMid = sPhi;
                    potentials[idx].psiMid = sPsi;
                    potentials[idx].drift = D;
                    potentials[idx].yukYMid = Y.x;
                }
            } else {
                let p = particles[idx];
                let m = max(p.mass, EPSILON);
                var out: Potentials;
                out.phi = sPhi;
                out.psi = sPsi;
                let gradPhi = select(vec2(0.0), vec2(sums[2], sums[3]), gravOn);
                let gradPsi = select(vec2(0.0), vec2(sums[4], sums[5]), coulOn);
                out.lenseThirring = select(0.0, sums[6], gmOn);
                // The force reads w at its own time, predicted half a kick ahead by the last kick's
                // dw/dt (boris-fused.wgsl). Deep in a well that differs from Newton's at O(1), and
                // so does the force's dependence on w, so predicting by Newton made each kick wrong
                // at O(dt²) and the step first order (equal masses at Φ ≈ 1.4 gained 1% of their
                // binding a pass on steps of 1/16). A new body's slot holds zero, and Newton's leads.
                let newton = gradPhi - (p.charge / m) * gradPsi
                           + vec2(uniforms.extGx, uniforms.extGy) + (p.charge / m) * vec2(uniforms.extEx, uniforms.extEy);
                let last = potentials[idx].accel;
                let kicked = (last.x != 0.0 || last.y != 0.0) && last.x == last.x && last.y == last.y;
                out.accel = select(newton, last, kicked);
                // w at the force's time, and the velocity and weights there; the midpoint's
                // fields hold the force time's until the midpoint entry writes them
                let prescribed = (p.flags & FLAG_PRESCRIBED) != 0u;
                let w = forceTimeW(p, out.accel, uniforms.kickDt, uniforms.dt);
                let sn = metricSN(out.phi, out.psi);
                out.yukY = Y.x;
                out.yukYv = Y.y;
                out.yukYMid = Y.x;
                var v = metricVelF(w, sn, yukawaDressF(Y.x).x);
                if (prescribed) { v = flatVel(w); }
                let lk = select(vec2(0.0), metricWeights(p.mass, p.charge, w, out.phi, out.psi, coulOn), gravOn);
                out.lambda = lk.x;
                out.kappa = lk.y;
                out.phiMid = out.phi;
                out.psiMid = out.psi;
                out.drift = vec2(0.0);
                out.pairsLambda = 0.0;
                let bad = out.phi != out.phi || out.lambda != out.lambda || v.x != v.x || v.y != v.y
                       || Y.x != Y.x || Y.y != Y.y;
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
