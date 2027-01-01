// compute-stats.wgsl — The stats readback: KE, PE, momentum, angular momentum, the Darwin
// field energy and momentum, the scalar fields' energy and momentum, the particle-field
// interaction, the selected particle and the reference body.
//
// Every sum is spread over workgroups that write partials past the results (STATS_LAYOUT,
// gpu-constants.js), and statsReduce adds them in a fixed order, so the same state reads back
// the same numbers (WebGPU has no float atomics). Dispatched in order, in one encoder:
//   statsBodies (ceil(N/64) × 64): KE, momentum, mass and its first moments, angular momentum
//                about the workgroup's own centre of mass, spin, the particle-field
//                interaction (PQS), and the heaviest body other than the selection
//   statsPE     (ceil(N/OBSERVERS_PER_GROUP) × 256): the pairs j > i, OBSERVERS_PER_GROUP rows
//                a workgroup with the rest of its threads as lanes over the sources (as in
//                pair-force.wgsl), sources tiled through shared memory: PE, the velocity-
//                dependent energies, the Darwin field momentum, peScale
//   statsField  (STATS_FIELD_GROUPS × 256, with Higgs or dilaton): the fields' energy and
//                momentum, a cell a thread, in the bodies' metric under gravity (its own
//                layout: group 0's uniforms and stats, group 1 with metricPhi)
//   statsQuanta (quanta-ledger.wgsl, STATS_LEDGER_GROUPS × 64): the pools, pending radiation
//   statsReduce (1 × 256): adds the partials, moves the angular momenta to the total centre of
//                mass, copies the selected particle and the reference body
//
// Partials, f32 words from each base for workgroup g:
//   STATS_LEDGER_PART + 8g: photon E, px, py; pion and lepton E, px, py; pending radiation;
//                           the pion pool's charge
//   STATS_BODY_PART + 16g:  linearKE, spinKE, px, py; M, Σmx, Σmy, spin L; the fields' share of
//                           the masses, (0), orbital L about the workgroup's centre of mass,
//                           reference mass; reference index (f32, −1 for none), Σq
//   STATS_PE_PART + 8g:     pe, peScale, darwinE, darwinPx, darwinPy
//   STATS_FIELD_PART + 8g:  higgsE, dilatonE, fieldMomX, fieldMomY; the fields' pressure
//
// Constants from wgslConstants: INERTIA_K,
//   FLAG_ALIVE, FLAG_ANTIMATTER, GRAVITY_BIT, COULOMB_BIT, MAGNETIC_BIT,
//   GRAVITOMAG_BIT, YUKAWA_BIT, HIGGS_BIT, DILATON_BIT, BLACK_HOLE_BIT, DILATON_COUPLING,
//   OBSERVERS_PER_GROUP, STATS_*

struct StatsUniforms {
    aliveCount: u32,
    selectedIdx: i32,
    toggles0: u32,       // physics toggle bitfield
    domainW: f32,        // 16
    domainH: f32,
    yukawaMu: f32,
    higgsMass: f32,
    dilatonMass: f32,      // 32
    fieldGridRes: u32,
    boundaryMode: u32,   // BOUND_DESPAWN/BOUND_BOUNCE/BOUND_LOOP
    topologyMode: u32,   // TOPO_TORUS/TOPO_KLEIN/TOPO_RP2
    syncDt: f32,         // 48: the last substep's dt, 0 before the first
    yukawaCoupling: f32, // the forces' g (uniforms.yukawaCoupling)
    higgsQuench: f32,    // ε the Higgs was last stepped at (1 without a quench): V's mass term is ε·μ²
    _pad1: f32, _pad2: f32,
};

// Struct definitions (ParticleState, ParticleDerived, AllForces) provided by shared-structs.wgsl.

// Group 0: particle data
@group(0) @binding(0) var<uniform> params: StatsUniforms;
@group(0) @binding(1) var<storage, read> particles: array<ParticleState>;
@group(0) @binding(2) var<storage, read> derived: array<ParticleDerived>;
@group(0) @binding(3) var<storage, read> forces: array<AllForces>;
@group(0) @binding(4) var<storage, read_write> stats: array<f32>;
@group(0) @binding(5) var<storage, read> clocks: array<vec4<f32>>;   // τ, ring phase, θ, dτ/dt
// Φ and Ψ at the bodies' present positions (potentials.wgsl's ledger entry, under Relativity)
@group(0) @binding(6) var<storage, read> potentials: array<Potentials>;

// Group 1: scalar field grids (optional — bound to dummy 4-byte buffers when field inactive)
@group(1) @binding(0) var<storage, read> higgsField: array<f32>;
@group(1) @binding(1) var<storage, read> higgsFieldDot: array<f32>;
@group(1) @binding(2) var<storage, read> dilatonField: array<f32>;
@group(1) @binding(3) var<storage, read> dilatonFieldDot: array<f32>;
// The bodies' potential Φ the fields evolve in (field-gravity.wgsl), statsField's alone
@group(1) @binding(4) var<storage, read> metricPhi: array<f32>;

// Output layout (the first 128 f32, 512 bytes, which are read back):
// [0]  linearKE      [1]  spinKE       [2]  px           [3]  py
// [4]  orbAngMom     [5]  spinAngMom   [6]  comX         [7]  comY
// [8]  totalMass     [9]  aliveCount   [10] pe           [11] darwinFieldE
// [12] darwinFieldPx [13] darwinFieldPy [14] higgsFieldE [15] dilatonFieldE
//      (pe holds the pairs' velocity energies too: gravity's, Yukawa's; gravity's
//       momentum is in [2-3], w being canonical under Relativity)
// [16] the fields' share of the masses, m(φ, χ) − baseMass  [17] 0  [18] fieldMomX  [19] fieldMomY
// [20-25] pools of quanta (quanta-ledger.wgsl): photon E, px, py; pion and lepton E, px, py
// [26] peScale = dE/d(ln a) of [10] and [11] for a uniform stretch (expansion's ledger)
// [27] radiation lost by bodies but not yet emitted (quanta-ledger.wgsl)
// [28] the bodies' charge, [29] the pion pool's (its reserve included)
// [30] the fields' pressure Σ(K − G/3 − V)·dA, the slab's isotropic mean, for the closure's
//      dilution between readbacks (cosmology.js)
// [96-103] cosmoAccum since the last readback: [96] expansion work; [97] escaped energy that
//          redshifts (photons, leptons' kinetic), [98-100] its comoving a·(E, px, py) with all
//          escaped momentum; [101] escaped leptons' rest mass, [102] their charge; [103] the
//          energy the Higgs's quench took through its ramp and bath (field-ledger.wgsl)
// [104-107] the prescribed bodies' agents (prescribed.wgsl)
// [108-110] photons that found their pool and its reserve full (PoolCount.esc): E, px, py;
// [111-115] pions and leptons likewise: kinetic energy, px, py, charge, rest mass
// Selected particle [32-75]: [32] posX .. [69] dilaton force, [70-72] unused, [73-75] τ, dτ/dt, θ
// Reference body [80-91]: heaviest other alive particle (mass [84] = -1 when none)

fn toggle(bit: u32) -> bool { return (params.toggles0 & bit) != 0u; }

// ─── Workgroup reductions ───
// Tree sums in a fixed order. Every invocation of the workgroup must call them, with the
// workgroup's size; each returns the total to every invocation.

var<workgroup> red4: array<vec4<f32>, 256>;
var<workgroup> redRef: array<vec2<f32>, 256>;

fn reduce4(lid: u32, v: vec4<f32>, size: u32) -> vec4<f32> {
    red4[lid] = v;
    workgroupBarrier();
    for (var s = size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) { red4[lid] += red4[lid + s]; }
        workgroupBarrier();
    }
    let total = red4[0];
    workgroupBarrier();
    return total;
}

/** The heavier of two reference candidates (mass, index; none is (0, −1)), ties to the lower index */
fn heavier(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    if (b.y < 0.0) { return a; }
    if (a.y < 0.0 || b.x > a.x || (b.x == a.x && b.y < a.y)) { return b; }
    return a;
}

fn reduceHeaviest(lid: u32, v: vec2<f32>, size: u32) -> vec2<f32> {
    redRef[lid] = v;
    workgroupBarrier();
    for (var s = size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) { redRef[lid] = heavier(redRef[lid], redRef[lid + s]); }
        workgroupBarrier();
    }
    let best = redRef[0];
    workgroupBarrier();
    return best;
}

// Particle-field interaction energy of one body: both fields' share sits in the mass,
// m(φ, χ) − baseMass (field-forces.wgsl keeps m = m(φ, χ) at the body after each substep), so the
// kinetic terms at m and this sum to γm(φ, χ) − baseMass
fn particleFieldEnergy(p: ParticleState, higgsOn: bool, dilatonOn: bool, coulOn: bool) -> vec2<f32> {
    if (higgsOn || (dilatonOn && coulOn && p.charge != 0.0)) { return vec2(p.mass - p.baseMass, 0.0); }
    return vec2(0.0);
}

// ═══════════════════════════════════════════════════════════════════════════
// Entry 1: statsBodies — a body a thread: KE, momentum, mass moments, angular momentum about
// the workgroup's centre of mass, spin, the particle-field interaction, the reference body
// ═══════════════════════════════════════════════════════════════════════════

const BODY_WG: u32 = 64u;

@compute @workgroup_size(BODY_WG)
fn statsBodies(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n = params.aliveCount;
    let i = wid.x * BODY_WG + lid;
    let relOn = toggle(RELATIVITY_BIT);
    let holes = toggle(BLACK_HOLE_BIT);
    let higgsOn = toggle(HIGGS_BIT);
    let dilatonOn = toggle(DILATON_BIT);
    let FGRID = params.fieldGridRes;
    let pfiOn = (higgsOn || dilatonOn) && FGRID > 0u;

    var kin = vec4(0.0);     // linearKE, spinKE, px, py
    var mom = vec4(0.0);     // M, Σmx, Σmy, spin L
    var pfi = vec2(0.0);     // Higgs, dilaton
    var best = vec2(0.0, -1.0);
    var alive = false;
    var pos = vec2(0.0);
    var charge = 0.0;
    if (i < n) {
        let p = particles[i];
        if ((p.flags & FLAG_ALIVE) != 0u) {
            alive = true;
            charge = p.charge;
            let d = derived[i];
            let m = p.mass;
            // The kick precedes the drift, so a stored velocity is half a kick behind its position;
            // half of the last kick brings it level, without which T + V swings by F·v·dt/2 at
            // every close pass. A prescribed body's velocity is its curve's.
            var fSync = forces[i].totalForce;
            if ((p.flags & FLAG_PRESCRIBED) != 0u) { fSync = vec2(0.0); }
            let w = vec2(p.velWX, p.velWY) + fSync * (0.5 * params.syncDt / m);
            if (relOn) {
                // The body's energy in the others' field, h − m (shared-metric.wgsl) at the ledger's
                // Yukawa dressing, inertia M = mF and gravity's charge M^g = mF_g (m without it),
                // less the −½M^gΦ of Newton's pair energy between gravity's charges, which statsPE
                // books: what remains is the kinetic energy and the metric's terms beyond Newton
                // (½M^gΦ² at rest, the charge's dressing); statsPE also books Yukawa's static
                // −g m m K_Y, its velocity charges' and the clouds' terms
                let pot = potentials[i];
                let F = potDressF(pot);
                let Fg = potGravF(pot);
                kin.x = metricEnergy(m, p.charge, w, pot.phi, pot.psi, toggle(COULOMB_BIT), F, m * (Fg - F)) + 0.5 * m * Fg * pot.phi;
                let srSq = p.angW * p.angW * d.bodyRSq;
                let gammaRot = sqrt(1.0 + srSq);
                kin.y = INERTIA_K * m * srSq / (gammaRot + 1.0);
            } else {
                let vSq = dot(w, w);
                kin.x = 0.5 * m * vSq;
                kin.y = 0.5 * INERTIA_K * m * d.bodyRSq * d.angVel * d.angVel;
            }
            // A hole's mass is its whole energy, its rotation included (Kerr), so its spin
            // adds no kinetic energy of its own
            if (holes) { kin.y = 0.0; }
            kin.z = m * w.x;
            kin.w = m * w.y;
            mom = vec4(m, m * p.posX, m * p.posY, INERTIA_K * m * d.bodyRSq * p.angW);
            pos = vec2(p.posX, p.posY);
            if (pfiOn) {
                pfi = particleFieldEnergy(p, higgsOn, dilatonOn, toggle(COULOMB_BIT));
            }
            if (i32(i) != params.selectedIdx && m > 0.0) { best = vec2(m, f32(i)); }
        }
    }

    let kinT = reduce4(lid, kin, BODY_WG);
    let momT = reduce4(lid, mom, BODY_WG);
    // Orbital angular momentum about this workgroup's centre of mass; statsReduce moves it
    var c = vec2(momT.y, momT.z);
    if (momT.x > 0.0) { c /= momT.x; }
    var orb = 0.0;
    if (alive) { orb = (pos.x - c.x) * kin.w - (pos.y - c.y) * kin.z; }
    let restT = reduce4(lid, vec4(pfi, orb, charge), BODY_WG);
    let refT = reduceHeaviest(lid, best, BODY_WG);

    if (lid == 0u) {
        let b = STATS_BODY_PART + wid.x * 16u;
        stats[b] = kinT.x;       stats[b + 1u] = kinT.y;
        stats[b + 2u] = kinT.z;  stats[b + 3u] = kinT.w;
        stats[b + 4u] = momT.x;  stats[b + 5u] = momT.y;
        stats[b + 6u] = momT.z;  stats[b + 7u] = momT.w;
        stats[b + 8u] = restT.x; stats[b + 9u] = restT.y;
        stats[b + 10u] = restT.z;
        stats[b + 11u] = refT.x; stats[b + 12u] = refT.y;
        stats[b + 13u] = restT.w;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Entry 2: statsPE — O(N²) pairwise PE, the velocity-dependent energies, Darwin momentum
// Each workgroup takes PE_OBSERVERS rows i, PE_LANES threads to a row, over the pairs j > i;
// the sources pass through shared memory PE_TILE at a time.
// ═══════════════════════════════════════════════════════════════════════════

const PE_OBSERVERS: u32 = OBSERVERS_PER_GROUP;
const PE_LANES: u32 = 256u / PE_OBSERVERS;
const PE_WG: u32 = PE_OBSERVERS * PE_LANES;
const PE_TILE: u32 = 128u;   // at most PE_WG

struct PEBody {
    posX: f32, posY: f32, mass: f32, charge: f32,
    dmass: f32,               // the inertia m F(Y) at the ledger's Y (m without Yukawa)
    gmass: f32,               // gravity's charge m F(Y + ½Z) there
    velX: f32, velY: f32, angVel: f32, angMomentum: f32,
    magMoment: f32, radius: f32,
    uX: f32, uY: f32,         // the synced w's velocity in the metric, the gravity pairs' (shared-metric.wgsl),
                              // or dressed by Yukawa's F
    phi: f32, psi: f32,       // the ledger's potentials, for the shared well
    yukMu: f32,               // Yukawa's μ at the body (yukawaMuOf)
    nu: f32,                  // Yukawa's velocity charge m G(Yv) at the ledger's Yv
    alive: u32,
};

var<workgroup> peTile: array<PEBody, PE_TILE>;

fn loadPEBody(i: u32, n: u32) -> PEBody {
    var b: PEBody;
    if (i >= n) { return b; }
    let p = particles[i];
    if ((p.flags & FLAG_ALIVE) == 0u) { return b; }
    let d = derived[i];
    b.posX = p.posX;          b.posY = p.posY;
    b.mass = p.mass;          b.charge = p.charge;
    b.velX = d.velX;          b.velY = d.velY;
    b.angVel = d.angVel;      b.angMomentum = d.angMomentum;
    b.magMoment = d.magMoment;
    b.radius = sqrt(d.radiusSq);
    var fSync = forces[i].totalForce;
    if ((p.flags & FLAG_PRESCRIBED) != 0u) { fSync = vec2(0.0); }
    let w = vec2(p.velWX, p.velWY) + fSync * (0.5 * params.syncDt / max(p.mass, EPSILON));
    let pot = potentials[i];
    let u = select(metricVelF(w, metricSN(pot.phi, pot.psi), potDressF(pot)), flatVel(w), (p.flags & FLAG_PRESCRIBED) != 0u);
    b.uX = u.x;               b.uY = u.y;
    b.phi = pot.phi;          b.psi = pot.psi;
    b.dmass = select(p.mass, p.mass * potDressF(pot), toggle(RELATIVITY_BIT));   // the potentials run under Relativity
    b.gmass = select(p.mass, p.mass * potGravF(pot), toggle(RELATIVITY_BIT));
    b.yukMu = yukawaMuOf(p.mass, p.baseMass, params.yukawaMu, toggle(HIGGS_BIT));
    b.nu = p.mass * yukawaDressG(pot.yukYv).x;
    b.alive = 1u;
    return b;
}

@compute @workgroup_size(PE_WG)
fn statsPE(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let n = params.aliveCount;
    let gravOn = toggle(GRAVITY_BIT);
    let coulOn = toggle(COULOMB_BIT);
    let magOn = toggle(MAGNETIC_BIT);
    let gmOn = toggle(GRAVITOMAG_BIT);
    let yukOn = toggle(YUKAWA_BIT);

    let relOn = toggle(RELATIVITY_BIT);
    let darwinOn = relOn && coulOn;
    let pairsOn = relOn && gravOn;

    let lane = lid / PE_OBSERVERS;
    let i = wid.x * PE_OBSERVERS + lid % PE_OBSERVERS;
    let pi = loadPEBody(i, n);
    let rowAlive = pi.alive != 0u;

    var pe: f32 = 0.0;
    // dE/d(ln a) of the interaction energies for a uniform stretch, peculiar velocities ∝ 1/a:
    // d·∂V/∂d for a static potential, and two more powers of 1/a for each v² factor
    var peScale: f32 = 0.0;
    var darwinE: f32 = 0.0;
    var darwinPx: f32 = 0.0;
    var darwinPy: f32 = 0.0;

    // The first source any row here pairs with is the workgroup's first row + 1
    for (var t0 = (wid.x * PE_OBSERVERS + 1u) / PE_TILE * PE_TILE; t0 < n; t0 += PE_TILE) {
        if (lid < PE_TILE) { peTile[lid] = loadPEBody(t0 + lid, n); }
        workgroupBarrier();
        for (var k = lane; rowAlive && k < PE_TILE; k += PE_LANES) {
            let j = t0 + k;
            if (j <= i) { continue; }
            let pj = peTile[k];
            if (pj.alive == 0u) { continue; }

            var dx = pj.posX - pi.posX;
            var dy = pj.posY - pi.posY;
            if (params.boundaryMode == BOUND_LOOP) {
                let mi = fullMinImageP(pi.posX, pi.posY, pj.posX, pj.posY,
                                       params.domainW, params.domainH, params.topologyMode);
                dx = mi.x; dy = mi.y;
            }
            let rawRSq = dx * dx + dy * dy;
            let d = sqrt(rawRSq);
            // The compact kernel at the pair's contact distance (shared-kernel.wgsl)
            let kr = kernel(d, pi.radius + pj.radius);
            let K = kr.x;
            let d2g3 = rawRSq * kr.y;          // −dK′: 1/d outside contact
            let d4g5 = rawRSq * rawRSq * kr.z; // 3/d outside
            let invD = 1.0 / max(d, EPSILON);
            let rx = dx * invD;
            let ry = dy * invD;
            // Under a uniform stretch the potentials change by d·∂V/∂d: d·K′ = −d²g3, and
            // d·∂(d²g3)/∂d = 2d²g3 − d⁴g5 for the (n·v)(n·v) kernel −dK′

            // Gravity PE (under Relativity the bodies' energies hold what the metric adds)
            if (gravOn) {
                pe -= pi.gmass * pj.gmass * K;
                peScale += pi.gmass * pj.gmass * d2g3;
            }

            // Coulomb PE
            if (coulOn) {
                let qq = pi.charge * pj.charge;
                pe += qq * K;
                peScale -= qq * d2g3;
            }

            // Magnetic dipole PE, μ₁μ₂g3
            if (magOn) {
                let mm = pi.magMoment * pj.magMoment;
                pe += mm * kr.y;
                peScale -= mm * rawRSq * kr.z;
            }

            // GM dipole PE, −L₁L₂g3
            if (gmOn) {
                let ll = pi.angMomentum * pj.angMomentum;
                pe -= ll * kr.y;
                peScale += ll * rawRSq * kr.z;
            }

            // ─── Velocity-dependent energies ───
            // Each is the conserved energy of the force as applied, E = Σ v·∂L/∂v − L of its
            // Lagrangian: a term of degree 2 in the velocities enters as +L, a static one as −L.
            // The magnetic and gravitomagnetic Lorentz forces do no work, so without Relativity
            // the energy is T + V alone. Each takes K and −dK′ (DERIVATIONS §2: boost
            // consistency puts −rK′ where 1/r multiplies (n·v)(n·v)), and each v² factor stretches
            // as a⁻², hence the −2·e2.
            let viDotVj = pi.velX * pj.velX + pi.velY * pj.velY;
            let viDotN = pi.velX * rx + pi.velY * ry;
            let vjDotN = pj.velX * rx + pj.velY * ry;
            let nn = viDotN * vjDotN;
            let dsNN = 2.0 * d2g3 - d4g5;

            // Darwin (Relativity + Coulomb): Liénard–Wiechert's field about the present position
            // is Darwin's to O(v²), so E = T + V + L_D with
            // L_D = (q₁q₂/2)[K v₁·v₂ − dK′(n̂·v₁)(n̂·v₂)], whether or not the bodies feel B (it
            // does no work, and the induction field's source-acceleration terms cancel in dE/dt
            // identically). The field momentum q₁A₂(x₁) + q₂A₁(x₂) goes with it.
            if (darwinOn) {
                let hq = 0.5 * pi.charge * pj.charge;
                let e2 = hq * (K * viDotVj + d2g3 * nn);
                darwinE += e2;
                peScale += hq * (-d2g3 * viDotVj + dsNN * nn) - 2.0 * e2;
                let sumVx = pi.velX + pj.velX;
                let sumVy = pi.velY + pj.velY;
                let svDotN = sumVx * rx + sumVy * ry;
                darwinPx += hq * (K * sumVx + d2g3 * rx * svDotN);
                darwinPy += hq * (K * sumVy + d2g3 * ry * svDotN);
            }

            // Gravity's pair velocity terms (Relativity + Gravity, shared-metric.wgsl): the
            // Hamiltonian subtracts m₁m₂[−(7/2)K v₁·v₂ − ½(−dK′)(n̂·v₁)(n̂·v₂)], EIH's on the kernel at
            // the bodies' velocities in the metric; Σ m w, w canonical, books the momentum whole
            if (pairsOn) {
                let mm = pi.dmass * pj.dmass;
                let uu = pi.uX * pj.uX + pi.uY * pj.uY;
                let nnU = (pi.uX * rx + pi.uY * ry) * (pj.uX * rx + pj.uY * ry);
                let e2 = mm * (PAIR_ALPHA * K * uu - PAIR_BETA * d2g3 * nnU);
                pe -= e2;
                peScale -= mm * (-PAIR_ALPHA * d2g3 * uu - PAIR_BETA * dsNN * nnU) - 2.0 * e2;
                // The shared well's χK, on gravity's charges; a stretch scales K and, outside
                // contact, the background Φ̄ = ½[(Φ_a − M^g_b K) + (Φ_b − M^g_a K)] alike
                let chi = wellChi(pi.gmass, pi.charge, pj.gmass, pj.charge, vec2(pi.phi, pi.psi), vec2(pj.phi, pj.psi), K, coulOn);
                let phiBar = 0.5 * (pi.phi + pj.phi - (pi.gmass + pj.gmass) * K);
                let psiBar = select(0.0, 0.5 * (pi.psi + pj.psi - (pi.charge + pj.charge) * K), coulOn);
                pe += chi.x * K;
                peScale -= chi.x * d2g3 + K * (chi.y * phiBar + chi.z * psiBar);
            }

            // Yukawa PE, −g m₁m₂K_Y at the pair's mean μ, within the range cutoff μd < 6
            let yukMu = 0.5 * (pi.yukMu + pj.yukMu);
            if (yukOn && yukMu * d < 6.0) {
                let ky = kernelYukawa(kr, yukMu);
                let gmm = params.yukawaCoupling * pi.mass * pj.mass;
                pe -= gmm * ky.x;
                peScale += gmm * rawRSq * ky.y;
                // Yukawa's Hamiltonian under Relativity (DERIVATIONS §9): the velocity charges'
                // −½gν₁ν₂[K_Y u₁·u₂ − d²g3_Y (n̂·u₁)(n̂·u₂)] at the velocities in the metric and
                // the dressing. A stretch also moves Y, so H through the dressing, Σ Λ·dY; that
                // share is left out (expansion with Relativity and Yukawa)
                if (relOn) {
                    let d2g3y = rawRSq * ky.y;
                    let uu = pi.uX * pj.uX + pi.uY * pj.uY;
                    let nnU = (pi.uX * rx + pi.uY * ry) * (pj.uX * rx + pj.uY * ry);
                    let hn = 0.5 * params.yukawaCoupling * pi.nu * pj.nu;
                    let e2 = hn * (ky.x * uu - d2g3y * nnU);
                    pe -= e2;
                    peScale -= hn * (-d2g3y * uu - (2.0 * d2g3y - rawRSq * rawRSq * ky.z) * nnU) - 2.0 * e2;
                }
                // With gravity, the scalar's mass term (shared-kernel.wgsl cloudPair): the clouds'
                // remainder g(m_i²M^g_j + m_j²M^g_i)K²A − g m_i m_j f and their spread
                // (M^g_i M_j + M_i M^g_j − 2M_iM_j)K e^{−κμ̄ρ}; their stretch is left out with the dressing's
                if (pairsOn) {
                    let gy = params.yukawaCoupling;
                    let cp = cloudPair(K, yukMu, pi.gmass + pj.gmass);
                    pe += gy * ((pi.mass * pi.mass * pj.gmass + pj.mass * pj.mass * pi.gmass) * cp.uA.x - pi.mass * pj.mass * cp.f.x)
                        + (pi.gmass * pj.dmass + pi.dmass * pj.gmass - 2.0 * pi.dmass * pj.dmass) * cloudQ(K, yukMu).x;
                }
            }
        }
        workgroupBarrier();
    }

    let sumA = reduce4(lid, vec4(pe, peScale, darwinE, darwinPx), PE_WG);
    let sumB = reduce4(lid, vec4(darwinPy, 0.0, 0.0, 0.0), PE_WG);
    if (lid == 0u) {
        let b = STATS_PE_PART + wid.x * 8u;
        stats[b] = sumA.x;      stats[b + 1u] = sumA.y;
        stats[b + 2u] = sumA.z; stats[b + 3u] = sumA.w;
        stats[b + 4u] = sumB.x;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Entry 3: statsField — Scalar field energy + momentum, a cell a thread
// Dispatched only with Higgs or dilaton on (statsReduce reads it under the same test).
// ═══════════════════════════════════════════════════════════════════════════

const FLD_WG: u32 = 256u;

/**
 * The cell across an edge, as the field step's Laplacian takes it (field-common.wgsl nbIndex):
 * wrapped by topology on a loop, the cell itself across a bounce wall (Neumann), and −1, the
 * vacuum, past a despawn edge (Dirichlet).
 */
fn fieldNb(nx: i32, ny: i32, G: i32) -> i32 {
    var cx = nx;
    var cy = ny;
    if (params.boundaryMode == BOUND_LOOP) {
        let topo = params.topologyMode;
        if (topo == TOPO_TORUS) {
            if (cx < 0) { cx += G; } else if (cx >= G) { cx -= G; }
            if (cy < 0) { cy += G; } else if (cy >= G) { cy -= G; }
        } else if (topo == TOPO_KLEIN) {
            if (cx < 0) { cx += G; } else if (cx >= G) { cx -= G; }
            if (cy < 0) { cy += G; cx = G - 1 - cx; } else if (cy >= G) { cy -= G; cx = G - 1 - cx; }
        } else {
            if (cx < 0) { cx += G; cy = G - 1 - cy; } else if (cx >= G) { cx -= G; cy = G - 1 - cy; }
            if (cy < 0) { cy += G; cx = G - 1 - cx; } else if (cy >= G) { cy -= G; cx = G - 1 - cx; }
        }
        return cy * G + cx;
    }
    if (params.boundaryMode == BOUND_BOUNCE) { return clamp(cy, 0, G - 1) * G + clamp(cx, 0, G - 1); }
    if (cx < 0 || cx >= G || cy < 0 || cy >= G) { return -1; }
    return cy * G + cx;
}

fn fieldValue(isHiggs: bool, i: i32, vac: f32) -> f32 {
    if (i < 0) { return vac; }
    if (isHiggs) { return higgsField[u32(i)]; }
    return dilatonField[u32(i)];
}

/**
 * The cell's gradient energy density, ½|∇φ|² over its east and south edges (and, past a despawn
 * edge, its west and north ones to the vacuum): summed over the grid, the energy whose derivative
 * is the field step's 5-point Laplacian, so it sees every mode the evolution does, a
 * checkerboard's included.
 */
fn edgeGradEnergy(isHiggs: bool, ix: i32, iy: i32, G: i32, invCWsq: f32, invCHsq: f32) -> f32 {
    let vac = select(0.0, 1.0, isHiggs);
    let f0 = fieldValue(isHiggs, iy * G + ix, vac);
    let dE = fieldValue(isHiggs, fieldNb(ix + 1, iy, G), vac) - f0;
    let dS = fieldValue(isHiggs, fieldNb(ix, iy + 1, G), vac) - f0;
    var e = dE * dE * invCWsq + dS * dS * invCHsq;
    if (params.boundaryMode != BOUND_LOOP && params.boundaryMode != BOUND_BOUNCE) {
        if (ix == 0) { e += (vac - f0) * (vac - f0) * invCWsq; }
        if (iy == 0) { e += (vac - f0) * (vac - f0) * invCHsq; }
    }
    return 0.5 * e;
}

@compute @workgroup_size(FLD_WG)
fn statsField(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u,
              @builtin(local_invocation_index) lid: u32) {
    let higgsOn = toggle(HIGGS_BIT);
    let dilatonOn = toggle(DILATON_BIT);
    let FGRID = params.fieldGridRes;
    let FGRID_SQ = FGRID * FGRID;

    var localHiggsE: f32 = 0.0;
    var localDilatonE: f32 = 0.0;
    var localFmx: f32 = 0.0;
    var localFmy: f32 = 0.0;
    // The slab's mean pressure: each cell's K − G/3 − V, the gradients lying in the plate
    var localP: f32 = 0.0;

    if ((higgsOn || dilatonOn) && FGRID > 0u) {
        let cellW = params.domainW / f32(FGRID);
        let cellH = params.domainH / f32(FGRID);
        let cellArea = cellW * cellH;
        let invCellWSq = 1.0 / (cellW * cellW);
        let invCellHSq = 1.0 / (cellH * cellH);
        let mH = params.higgsMass;
        let muSqH = 0.5 * mH * mH;
        let vacOffsetH = 0.25 * muSqH;
        let mA = params.dilatonMass;
        let mASq = mA * mA;
        let scaleX = cellH * 0.5;
        let scaleY = cellW * 0.5;

        // Under gravity a cell's energy is ½e^{−4Φ}φ̇² + ½|∇φ|² + e^{−2Φ}V (field-gravity.wgsl),
        // which holds the fields' share of the gravitational energy with the bodies
        let gravOn = toggle(GRAVITY_BIT);
        // A cell a thread (strided, should the grid outgrow the dispatch)
        for (var idx = gid.x; idx < FGRID_SQ; idx += STATS_FIELD_GROUPS * FLD_WG) {
            var e2 = 1.0;
            if (gravOn) { e2 = exp(-2.0 * clamp(metricPhi[idx], -METRIC_PHI_CLAMP, METRIC_PHI_CLAMP)); }
            let ix = idx % FGRID;
            let iy = idx / FGRID;
            let ixp = min(ix + 1u, FGRID - 1u);
            let iyp = min(iy + 1u, FGRID - 1u);
            let ixm = select(ix - 1u, 0u, ix == 0u);
            let iym = select(iy - 1u, 0u, iy == 0u);

            // Higgs field energy
            if (higgsOn) {
                let phi = higgsField[idx];
                let phiDot = higgsFieldDot[idx];
                let dfx = higgsField[iyp * FGRID + ix] - higgsField[iym * FGRID + ix];
                let dfy = higgsField[iy * FGRID + ixp] - higgsField[iy * FGRID + ixm];
                let ke = 0.5 * e2 * e2 * phiDot * phiDot;
                let grad = edgeGradEnergy(true, i32(ix), i32(iy), i32(FGRID), invCellWSq, invCellHSq);
                let pot = e2 * (muSqH * (-0.5 * params.higgsQuench * phi * phi + 0.25 * phi * phi * phi * phi) + vacOffsetH);
                localHiggsE += (ke + grad + pot) * cellArea;
                localP += (ke - grad / 3.0 - pot) * cellArea;
                localFmx -= phiDot * dfy * scaleX;
                localFmy -= phiDot * dfx * scaleY;
            }

            // Dilaton field energy
            if (dilatonOn) {
                let a = dilatonField[idx];
                let aDot = dilatonFieldDot[idx];
                let dfx = dilatonField[iyp * FGRID + ix] - dilatonField[iym * FGRID + ix];
                let dfy = dilatonField[iy * FGRID + ixp] - dilatonField[iy * FGRID + ixm];
                let ke = 0.5 * e2 * e2 * aDot * aDot;
                let grad = edgeGradEnergy(false, i32(ix), i32(iy), i32(FGRID), invCellWSq, invCellHSq);
                let pot = e2 * 0.5 * mASq * a * a;
                localDilatonE += (ke + grad + pot) * cellArea;
                localP += (ke - grad / 3.0 - pot) * cellArea;
                localFmx -= aDot * dfy * scaleX;
                localFmy -= aDot * dfx * scaleY;
            }

            // Portal coupling energy: ½λφ²a² (counted in Higgs to match CPU)
            if (higgsOn && dilatonOn) {
                let phi = higgsField[idx];
                let a = dilatonField[idx];
                let portal = e2 * 0.5 * HIGGS_DILATON_COUPLING * phi * phi * a * a * cellArea;
                localHiggsE += portal;
                localP -= portal;
            }
        }
    }

    let total = reduce4(lid, vec4(localHiggsE, localDilatonE, localFmx, localFmy), FLD_WG);
    let totalP = reduce4(lid, vec4(localP, 0.0, 0.0, 0.0), FLD_WG);
    if (lid == 0u) {
        let b = STATS_FIELD_PART + wid.x * 8u;
        stats[b] = total.x;      stats[b + 1u] = total.y;
        stats[b + 2u] = total.z; stats[b + 3u] = total.w;
        stats[b + 4u] = totalP.x;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Entry 4: statsReduce — the partials in a fixed order, then the selected particle and the
// reference body. One workgroup, after every other stats pass (statsQuanta included).
// ═══════════════════════════════════════════════════════════════════════════

const RED_WG: u32 = 256u;

@compute @workgroup_size(RED_WG)
fn statsReduce(@builtin(local_invocation_index) lid: u32) {
    let n = params.aliveCount;
    let bodyGroups = (n + BODY_WG - 1u) / BODY_WG;
    let peGroups = (n + PE_OBSERVERS - 1u) / PE_OBSERVERS;
    let fieldsOn = (toggle(HIGGS_BIT) || toggle(DILATON_BIT)) && params.fieldGridRes > 0u;
    let fieldGroups = select(0u, STATS_FIELD_GROUPS, fieldsOn);

    // ─── Bodies ───
    var kin = vec4(0.0);     // linearKE, spinKE, px, py
    var mom = vec4(0.0);     // M, Σmx, Σmy, spin L
    var pfi = vec2(0.0);
    var best = vec2(0.0, -1.0);
    var charges = vec2(0.0);   // the bodies', the pion pool's
    for (var g = lid; g < bodyGroups; g += RED_WG) {
        let b = STATS_BODY_PART + g * 16u;
        kin += vec4(stats[b], stats[b + 1u], stats[b + 2u], stats[b + 3u]);
        mom += vec4(stats[b + 4u], stats[b + 5u], stats[b + 6u], stats[b + 7u]);
        pfi += vec2(stats[b + 8u], stats[b + 9u]);
        charges.x += stats[b + 13u];
        best = heavier(best, vec2(stats[b + 11u], stats[b + 12u]));
    }
    // ─── Pairs ───
    var peA = vec4(0.0);     // pe, peScale, darwinE, darwinPx
    var darwinPy = 0.0;
    for (var g = lid; g < peGroups; g += RED_WG) {
        let b = STATS_PE_PART + g * 8u;
        peA += vec4(stats[b], stats[b + 1u], stats[b + 2u], stats[b + 3u]);
        darwinPy += stats[b + 4u];
    }
    // ─── Fields ───
    var fld = vec4(0.0);     // higgsE, dilatonE, fieldMomX, fieldMomY
    var fldP = 0.0;
    for (var g = lid; g < fieldGroups; g += RED_WG) {
        let b = STATS_FIELD_PART + g * 8u;
        fld += vec4(stats[b], stats[b + 1u], stats[b + 2u], stats[b + 3u]);
        fldP += stats[b + 4u];
    }
    // ─── Quanta and pending radiation (quanta-ledger.wgsl) ───
    var ph = vec4(0.0);
    var pn = vec4(0.0);
    var pending = 0.0;
    for (var g = lid; g < STATS_LEDGER_GROUPS; g += RED_WG) {
        let b = STATS_LEDGER_PART + g * 8u;
        ph += vec4(stats[b], stats[b + 1u], stats[b + 2u], 0.0);
        pn += vec4(stats[b + 3u], stats[b + 4u], stats[b + 5u], 0.0);
        pending += stats[b + 6u];
        charges.y += stats[b + 7u];
    }

    let kinT = reduce4(lid, kin, RED_WG);
    let momT = reduce4(lid, mom, RED_WG);
    let peT = reduce4(lid, peA, RED_WG);
    let miscT = reduce4(lid, vec4(darwinPy, pfi, pending), RED_WG);
    let fldT = reduce4(lid, fld, RED_WG);
    let phT = reduce4(lid, ph, RED_WG);
    let pnT = reduce4(lid, pn, RED_WG);
    let refT = reduceHeaviest(lid, best, RED_WG);
    let chargeT = reduce4(lid, vec4(charges, fldP, 0.0), RED_WG);

    // Orbital angular momentum about the centre of mass: each workgroup's about its own, plus
    // its momentum at its centre of mass about the total's
    let tm = momT.x;
    var com = vec2(momT.y, momT.z);
    if (tm > 0.0) { com /= tm; }
    var orb = 0.0;
    for (var g = lid; g < bodyGroups; g += RED_WG) {
        let b = STATS_BODY_PART + g * 16u;
        let mg = stats[b + 4u];
        if (mg > 0.0) {
            let cg = vec2(stats[b + 5u], stats[b + 6u]) / mg;
            orb += stats[b + 10u] + (cg.x - com.x) * stats[b + 3u] - (cg.y - com.y) * stats[b + 2u];
        }
    }
    let orbT = reduce4(lid, vec4(orb, 0.0, 0.0, 0.0), RED_WG);

    if (lid != 0u) { return; }
    stats[0] = kinT.x;  stats[1] = kinT.y;
    stats[2] = kinT.z;  stats[3] = kinT.w;
    stats[4] = orbT.x;  stats[5] = momT.w;
    stats[6] = com.x;   stats[7] = com.y;
    stats[8] = tm;      stats[9] = f32(n);
    stats[10] = peT.x;  stats[26] = peT.y;
    stats[11] = peT.z;  stats[12] = peT.w;  stats[13] = miscT.x;
    stats[14] = fldT.x; stats[15] = fldT.y;
    stats[16] = miscT.y; stats[17] = miscT.z;
    stats[18] = fldT.z; stats[19] = fldT.w;
    stats[20] = phT.x;  stats[21] = phT.y;  stats[22] = phT.z;
    stats[23] = pnT.x;  stats[24] = pnT.y;  stats[25] = pnT.z;
    stats[27] = miscT.w;
    stats[28] = chargeT.x; stats[29] = chargeT.y;
    stats[30] = chargeT.z;

    // ─── Selected particle data (offset 32) ───
    let selIdx = params.selectedIdx;
    if (selIdx >= 0 && u32(selIdx) < n) {
        let si = u32(selIdx);
        let p = particles[si];
        let d = derived[si];
        let af = forces[si];
        stats[32] = p.posX;    stats[33] = p.posY;
        stats[34] = p.velWX;   stats[35] = p.velWY;
        stats[36] = p.mass;    stats[37] = p.charge;
        stats[38] = p.angW;    stats[39] = p.baseMass;
        stats[40] = bitcast<f32>(p.flags);
        stats[41] = sqrt(d.radiusSq);
        stats[42] = d.velX;    stats[43] = d.velY;
        stats[44] = d.angVel;
        stats[45] = d.magMoment;
        stats[46] = d.angMomentum;
        stats[47] = select(0.0, 1.0, (p.flags & FLAG_ANTIMATTER) != 0u);
        stats[48] = af.f0.x; stats[49] = af.f0.y;
        stats[50] = af.f0.z; stats[51] = af.f0.w;
        stats[52] = af.f1.x; stats[53] = af.f1.y;
        stats[54] = af.f1.z; stats[55] = af.f1.w;
        stats[56] = af.f2.x; stats[57] = af.f2.y;
        stats[58] = af.f2.z; stats[59] = af.f2.w;
        stats[60] = af.f3.x; stats[61] = af.f3.y;
        stats[62] = af.f3.z; stats[63] = af.f3.w;
        stats[64] = af.f4.x; stats[65] = af.f4.y;
        stats[66] = af.f4.z; stats[67] = af.f4.w;
        stats[68] = af.f5.x; stats[69] = af.f5.y;
        let clk = clocks[si];
        stats[73] = clk.x; stats[74] = clk.w; stats[75] = clk.z;   // τ, dτ/dt, θ
    } else {
        stats[36] = -1.0; // mass = -1 signals no selected particle
    }

    // ─── Reference body (offset 80): the heaviest alive particle other than the selected ───
    // one, which the phase plot and effective potential measure against; ties to the lower slot
    if (refT.y >= 0.0) {
        let ri = u32(refT.y);
        let p = particles[ri];
        let d = derived[ri];
        stats[80] = p.posX;  stats[81] = p.posY;
        stats[82] = d.velX;  stats[83] = d.velY;
        stats[84] = p.mass;  stats[85] = p.charge;
        stats[86] = d.angVel;
        stats[87] = d.magMoment;
        stats[88] = d.angMomentum;
        stats[89] = sqrt(d.radiusSq);
        stats[90] = p.baseMass;
        stats[91] = bitcast<f32>(ri);
    } else {
        stats[84] = -1.0; // no reference body
    }
}
