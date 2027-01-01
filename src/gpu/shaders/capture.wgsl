// ─── Capture: every merge under Relativity, at the metric's floor and in contact ───
// Two ways in, one merge:
//   - `main` (Relativity with Gravity): a body whose N or S falls below METRIC_FLOOR is past the
//     horizon of the others' metric (shared-metric.wgsl), where its velocity freezes while its
//     canonical momentum grows and costs almost no energy, so through the pairs' terms it drags its
//     neighbours and leaves a crowd to run away. Such a body is captured by the source that gives
//     most of its Φ.
//   - `captureContact` (Relativity, merging collisions): a pair in contact, holes at their photon
//     spheres (shared-kernel.wgsl holeRadius), inside which nothing that falls turns back
//     (docs/DERIVATIONS.md §4, "Capture at the photon sphere"), and any other pair alike but for
//     matter meeting antimatter, whose annihilation stays with the collisions. Their detection finds
//     the pairs and leaves them to this pass (collision.wgsl). Without Gravity the closure is the
//     same with Φ and Ψ zero: flat kinetic energies, Yukawa's dressing, Coulomb's and Darwin's bonds.
// The merged body takes the heavier's slot and clock, at the pair's centre of rest mass (a world
// line break marks the jump), so a hole taking a light body barely moves.
//
// The merged body takes the pair's canonical momentum P' = P_a + P_c whole, and the mass M' at
// which H is unchanged. Changing a mass changes every other body's Φ, ΔΦ_o = M'K'_o − m_K K_oK −
// m_D K_oD (K' from the merged body's place, with its radius), and so their energy: each body's own h is taken exactly at
// its new Φ and Ψ, the rest of its pairs' terms to first order through the pairs' share of its
// weights that the potentials pass stored, and its pairs with the merging bodies explicitly. In
// empty space this is the Killing closure (the heavy body gains the light one's energy at
// infinity), and through others in a shallow field it is Newton's response, λ = ½m. Deep in a
// shared well it isn't: there mass costs Φ(1/S − N/S²) more than its redshifted energy, about
// twenty times more at Φ ≈ 1.9, since adding it deepens every neighbour's well, and a closure that
// priced it locally made energy at every merge until a crowd's merges ran away. Newton's method
// finds M' in a few passes over the bodies.
//
// M' lies between half the pair's rest masses and their sum. Past the floor the pair's kinetic
// energy is the frozen bodies' inflated momenta, and deep in a crowd's well mass is cheap enough
// that spending it on mass made bodies many times heavier than the pair, far outside where the
// closure's first order holds. Two holes in contact may merge up to the pair's flat energy
// Σm√(1 + w²), heavier than their rest masses, as a remnant holds what gravitational waves would
// carry off (left out). Where no M' in that range closes H, the merge would make energy, and it
// waits: the body stays frozen at the floor, which H conserves, and tries again about one substep
// in eight, since a try that fails costs two passes over the bodies and one that merges a few (a
// contact tries every substep). Crowds that share one deep well mostly wait, because there H isn't
// additive for bodies that overlap (MODEL.md, Known faults). A merge with energy to spare at its
// largest mass, what the merged body can't keep, leaves it as a flash of photons
// (merge-photons.wgsl), isotropic in the merged body's frame: its momentum comes out of P', and
// its energy is what closes H with the body's P' so reduced, so a merge makes and loses nothing.
//
// The angular momentum about the merged body's place (the pair's orbit and both spins) goes to the
// merged spin as far as the energy allows: the ledger books a spin apart from its mass, so its
// energy comes out of M', and what it can't pay for goes unbooked rather than made. A hole's mass
// holds its rotation, so a merged hole takes it free, up to a = 0.69 M (holeSpin).
//
// One thread a body. Claims are atomic, as for collisions: a body is captured or captures once a
// substep, and a claim that loses waits for the next, so a crowd collapses over a few substeps.
// Simultaneous captures each close H with the others as they were, an error of second order.
//
// Every body is priced as the ledger reads it (CBody): under Yukawa with its dressing, inertia
// M = m F(Y), gravity's charge M^g and velocity charge ν, so Φ moves with the charges M^g and each
// other body's Y, Yv and Z with the pair's bare masses, which its weights Λ, Λv and Λ_Z (the
// potentials pass) turn into energy to first order. The merged body's own dressing is summed
// where it will be. Each pair's terms are the ledger's (pairTerms); the dipoles' between the pair
// and the others, a far 1/r³, are left out.

@group(0) @binding(0) var<uniform> uniforms: SimUniforms;

@group(1) @binding(0) var<storage, read_write> particleState: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> particleAux: array<ParticleAux>;
@group(1) @binding(2) var<storage, read> potentials: array<Potentials>;
@group(1) @binding(3) var<storage, read_write> claims: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> forces: array<AllForces>;
@group(1) @binding(5) var<storage, read_write> derived: array<ParticleDerived>;

// The collisions' pairs in contact (collision.wgsl detectCollisions), for captureContact, and
// the events' records for their photons (merge-photons.wgsl)
@group(2) @binding(0) var<storage, read> collisionPairs: array<u32>;
@group(2) @binding(1) var<storage, read> pairCount: array<u32>;
@group(2) @binding(2) var<storage, read_write> mergeResults: array<MergeResult>;
@group(2) @binding(3) var<storage, read_write> mergeCounter: atomic<u32>;

const MERGE_FLASH: u32 = 1u;

struct MergeResult {
    p0: vec4<f32>, // x, y, energy, type
    p1: vec4<f32>, // px, py, the merged body's radius and id (bitcast)
};

/** Gravity on: Φ, Ψ, the pairs' velocity terms, the clouds and the shared well are its. */
fn gravOn() -> bool {
    return (uniforms.toggles0 & GRAVITY_BIT) != 0u;
}

// The closure balances H as the ledger books it (compute-stats.wgsl): the bodies where the drift
// left them, each w brought level with its position by half the last kick. Past the floor the
// bodies are frozen and neither matters; at contact the pair's mutual pull moves each w by F·dt/2m,
// whose energy v·F·dt/2 was a few percent of a fast pair's binding.

/** A body's w level with its position, as the ledger takes it. */
fn syncedW(p: ParticleState, i: u32) -> vec2<f32> {
    var f = forces[i].totalForce;
    if ((p.flags & FLAG_PRESCRIBED) != 0u) { f = vec2(0.0); }
    return vec2(p.velWX, p.velWY) + f * (0.5 * uniforms.dt / max(p.mass, EPSILON));
}

/** A body's Φ and Ψ where it is now: the force's time's and the midpoint's, carried to the drift's
 *  end (second order in the step). */
fn potNow(pot: Potentials) -> vec2<f32> {
    return vec2(2.0 * pot.phiMid - pot.phi, 2.0 * pot.psiMid - pot.psi);
}

/** Past the floor at Φ, Ψ: the raw N or S under METRIC_FLOOR. */
fn pastFloor(phi: f32, psi: f32) -> bool {
    let a = 1.0 + 0.5 * phi;
    let S = a * a - 0.25 * psi * psi;
    let N = 1.0 - 0.25 * (phi * phi - psi * psi);
    return N < METRIC_FLOOR || S < METRIC_FLOOR;
}

/** A body's spin energy as the ledger books it under Relativity (compute-stats.wgsl); a hole's
    mass already holds its rotation (Kerr). */
fn spinEnergy(m: f32, angW: f32, holes: bool) -> f32 {
    if (holes) { return 0.0; }
    let srSq = angW * angW * pow(m, 2.0 / 3.0);
    return INERTIA_K * m * srSq / (sqrt(1.0 + srSq) + 1.0);
}

fn capturable(p: ParticleState) -> bool {
    return (p.flags & FLAG_ALIVE) != 0u && (p.flags & (FLAG_PRESCRIBED | FLAG_GHOST)) == 0u
        && p.mass > EPSILON;
}

fn separation(p0: ParticleState, p1: ParticleState) -> vec2<f32> {
    if (uniforms.boundaryMode == BOUND_LOOP) {
        return fullMinImageP(p0.posX, p0.posY, p1.posX, p1.posY, uniforms.domainW, uniforms.domainH, uniforms.topologyMode);
    }
    return vec2(p1.posX - p0.posX, p1.posY - p0.posY);
}

// A body as the closure prices it, read as the ledger reads it (compute-stats.wgsl loadPEBody):
// Yukawa's dressing, inertia M = m F(Y), gravity's charge M^g = m F(Y + ½Z) and velocity charge
// ν = m G(Yv) (all m without Yukawa), the synced w and its velocity in the metric, now
struct CBody {
    m: f32, q: f32,
    M: f32, Mg: f32, nu: f32,
    mu: f32,              // Yukawa's μ
    F: f32,               // F(Y)
    w: vec2<f32>,
    u: vec2<f32>,         // the velocity in the metric, dressed, the pairs' velocity terms'
    V: vec2<f32>,         // the derived velocity Darwin's term reads
    pot: vec2<f32>,       // Φ, Ψ
    mag: f32, J: f32,     // the dipoles'
};

fn bodyAt(p: ParticleState, i: u32) -> CBody {
    let pot = potentials[i];
    var b: CBody;
    b.m = p.mass;
    b.q = p.charge;
    b.pot = potNow(pot);
    // Y, Yv and Z carried to now as Φ is (0 without Yukawa, undressed)
    let Y = 2.0 * pot.yukYMid - pot.yukY;
    let Yv = 2.0 * pot.yukYvMid - pot.yukYv;
    let Z = 2.0 * pot.yukZMid - pot.yukZ;
    b.F = yukawaDressF(Y).x;
    b.M = p.mass * b.F;
    b.Mg = p.mass * yukawaDressF(Y + 0.5 * Z).x;
    b.nu = p.mass * yukawaDressG(Yv).x;
    b.mu = yukawaMuOf(p.mass, p.baseMass, uniforms.yukawaMu, (uniforms.toggles0 & HIGGS_BIT) != 0u);
    b.w = syncedW(p, i);
    b.u = metricVelF(b.w, metricSN(b.pot.x, b.pot.y), b.F);
    if ((p.flags & FLAG_PRESCRIBED) != 0u) { b.u = flatVel(b.w); }
    let d = derived[i];
    b.V = vec2(d.velX, d.velY);
    b.mag = d.magMoment;
    b.J = d.angMomentum;
    return b;
}

/** Body i's dressing from its Y, Yv and Z, and its velocity at its potentials. */
fn dressBody(b: CBody, y: vec3<f32>, pot: vec2<f32>) -> CBody {
    var o = b;
    o.pot = pot;
    o.F = yukawaDressF(y.x).x;
    o.M = b.m * o.F;
    o.Mg = b.m * yukawaDressF(y.x + 0.5 * y.z).x;
    o.nu = b.m * yukawaDressG(y.y).x;
    o.u = metricVelF(b.w, metricSN(pot.x, pot.y), o.F);
    return o;
}

/**
 * The pair's potentials summed afresh where the drift left them, as the ledger sums them. The
 * passes' midpoint carries each body half a step at its velocity in the metric, but the drift adds
 * the pairs' 𝒟, which under Yukawa's velocity coupling is a share of a fast pair's speed: carried
 * on to the drift's end, the pair's Y and Φ missed the ledger's by a first-order error, 3% of the
 * binding of two holes meeting at g = 14. The others' enter the closure only through differences,
 * where the carried values do. Returns i's (Y, Yv, Z) from the bare masses, over every body.
 */
fn freshDressing(i: u32, pi: ParticleState, ri: f32, mui: f32) -> vec3<f32> {
    var y = vec3(0.0);
    if ((uniforms.toggles0 & YUKAWA_BIT) == 0u) { return y; }
    let higgs = (uniforms.toggles0 & HIGGS_BIT) != 0u;
    for (var j = 0u; j < uniforms.aliveCount; j++) {
        if (j == i) { continue; }
        let pj = particleState[j];
        if ((pj.flags & FLAG_ALIVE) == 0u || (pj.flags & FLAG_GHOST) != 0u) { continue; }
        let r = separation(pi, pj);
        let muj = yukawaMuOf(pj.mass, pj.baseMass, uniforms.yukawaMu, higgs);
        y += uniforms.yukawaCoupling * pj.mass
           * yukawaKernels(mui, muj, r, kernel(length(r), ri + particleAux[j].radius));
    }
    return y;
}

/** i's Φ and Ψ over every body, the partner's gravity's charge given, the others' carried. */
fn freshPotential(i: u32, pi: ParticleState, ri: f32, partner: u32, partnerMg: f32) -> vec2<f32> {
    var s = vec2(0.0);
    if (!gravOn()) { return s; }
    for (var j = 0u; j < uniforms.aliveCount; j++) {
        if (j == i) { continue; }
        let pj = particleState[j];
        if ((pj.flags & FLAG_ALIVE) == 0u || (pj.flags & FLAG_GHOST) != 0u) { continue; }
        var mg = partnerMg;
        if (j != partner) {
            let pot = potentials[j];
            mg = pj.mass * yukawaDressF(2.0 * (pot.yukYMid + 0.5 * pot.yukZMid) - (pot.yukY + 0.5 * pot.yukZ)).x;
        }
        let k = kernel(length(separation(pi, pj)), ri + particleAux[j].radius).x;
        s += vec2(mg, pj.charge) * k;
    }
    return vec2(s.x, select(0.0, s.y, (uniforms.toggles0 & COULOMB_BIT) != 0u));
}

/** Yukawa's kernels between two bodies at their mean μ, within its range: (K_Y, the gate's, Z's). */
fn yukawaKernels(muA: f32, muB: f32, r: vec2<f32>, k: vec3<f32>) -> vec3<f32> {
    let mu = 0.5 * (muA + muB);
    if ((uniforms.toggles0 & YUKAWA_BIT) == 0u || !(mu * mu * dot(r, r) < 36.0)) { return vec3(0.0); }
    return vec3(kernelYukawa(k, mu).x, yukawaGate(k.x, mu).x, cloudZ(k.x, mu).x);
}

/**
 * A pair's terms in H beyond Newton's, which each body's h holds through Φ, and the shared well's,
 * as the ledger books them (compute-stats.wgsl statsPE): gravity's velocity terms on the inertias,
 * Coulomb's q q K with Darwin's velocity energy, Yukawa's static and velocity terms and the clouds',
 * and with `dipoles` the magnetic and gravitomagnetic dipoles'. r joins them (its sign is moot).
 */
fn pairTerms(a: CBody, b: CBody, r: vec2<f32>, k: vec3<f32>, dipoles: bool) -> f32 {
    let t = uniforms.toggles0;
    let grav = gravOn();
    var e = select(0.0, -pairVelocityLagrangian(r, a.u, b.u, a.M * b.M, k), grav);
    if ((t & COULOMB_BIT) != 0u) {
        let qq = a.q * b.q;
        e += qq * k.x + 0.5 * qq * (k.x * dot(a.V, b.V) + k.y * dot(r, a.V) * dot(r, b.V));
        if (dipoles && (t & MAGNETIC_BIT) != 0u) { e += a.mag * b.mag * k.y; }
    }
    if (dipoles && (t & GRAVITOMAG_BIT) != 0u) { e -= a.J * b.J * k.y; }
    let mu = 0.5 * (a.mu + b.mu);
    if ((t & YUKAWA_BIT) != 0u && mu * mu * dot(r, r) < 36.0) {
        let gy = uniforms.yukawaCoupling;
        let ky = kernelYukawa(k, mu);
        e -= gy * a.m * b.m * ky.x
           + 0.5 * gy * a.nu * b.nu * (ky.x * dot(a.u, b.u) - ky.y * dot(r, a.u) * dot(r, b.u));
        if (grav) {
            let cp = cloudPair(k.x, mu, a.Mg + b.Mg);
            e += gy * ((a.m * a.m * b.Mg + b.m * b.m * a.Mg) * cp.uA.x - a.m * b.m * cp.f.x)
               + (a.Mg * b.M + a.M * b.Mg - 2.0 * a.M * b.M) * cloudQ(k.x, mu).x;
        }
    }
    return e;
}

/**
 * pairTerms' slope in the merged body's mass M at fixed P' (x its charges per mass, mv ∂(Mu)/∂M),
 * Darwin's and the clouds' bond aside: Newton's method needs its direction, not every term.
 */
fn pairTermsSlope(a: CBody, x: CBody, r: vec2<f32>, k: vec3<f32>, M: f32, mv: vec2<f32>) -> f32 {
    let grav = gravOn();
    var s = select(0.0, -pairVelocityLagrangian(r, a.u, mv, a.M * cFX, k), grav);
    let mu = 0.5 * (a.mu + x.mu);
    if ((uniforms.toggles0 & YUKAWA_BIT) != 0u && mu * mu * dot(r, r) < 36.0) {
        let gy = uniforms.yukawaCoupling;
        let ky = kernelYukawa(k, mu);
        s -= gy * a.m * ky.x + 0.5 * gy * a.nu * cGX * (ky.x * dot(a.u, mv) - ky.y * dot(r, a.u) * dot(r, mv));
        if (grav) {
            let cp = cloudPair(k.x, mu, a.Mg + x.Mg);
            s += gy * ((a.m * a.m * cFgX + 2.0 * M * a.Mg) * cp.uA.x - a.m * cp.f.x)
               + (a.Mg * cFX + a.M * cFgX - 2.0 * a.M * cFX) * cloudQ(k.x, mu).x;
        }
    }
    return s;
}

// The merge being closed: one thread's own copies, read by closure()
var<private> cKi: u32;
var<private> cDi: u32;
var<private> cK: ParticleState;
var<private> cD: ParticleState;
var<private> cKb: CBody;                // the kept and dropped bodies as priced
var<private> cDb: CBody;
var<private> cRK: f32;                  // their radii
var<private> cRD: f32;
var<private> cPhiO: f32;                // the others' field at the kept body, the partner's gone (at X, first order)
var<private> cPsiO: f32;
var<private> cSnO: vec2<f32>;
var<private> cX: vec2<f32>;             // the merged body's place, from K
var<private> cQ: f32;                   // the merged charge, momentum, angular momentum (about X)
var<private> cP: vec2<f32>;
var<private> cL: f32;
var<private> cMuX: f32;                 // the merged body's Yukawa μ, and its dressing from the others
var<private> cFX: f32;                  // F(Y_X), F(Y_X + ½Z_X), G(Yv_X): 1 without Yukawa
var<private> cFgX: f32;
var<private> cGX: f32;
var<private> cLamK: f32;                // the pair's static weights λ (the potentials pass's)
var<private> cLamD: f32;
var<private> cOwn: f32;                 // the pair's own terms in H, less their rest masses
var<private> cDressed: bool;
var<private> cHoles: bool;

fn inertia(M: f32) -> f32 {
    return INERTIA_K * M * pow(M, 2.0 / 3.0);
}

/** The merged spin's energy at mass M and angular momentum J. */
fn spinAt(M: f32, J: f32) -> f32 {
    let I = inertia(M);
    return spinEnergy(M, select(0.0, J / I, I > EPSILON), cHoles);
}

/** The |J| whose spin energy at mass M is e: spinEnergy is K·M(√(1 + x) − 1), x = (ωR)². */
fn spinFor(M: f32, e: f32) -> f32 {
    let x = pow(1.0 + max(e, 0.0) / (INERTIA_K * M), 2.0) - 1.0;
    return inertia(M) * sqrt(max(x, 0.0) / pow(M, 2.0 / 3.0));
}

// A merged hole's spin: its mass holds the rotation (Kerr), but past the floor the pair's angular
// momentum is the frozen bodies' inflated momenta, which no hole can hold, so it keeps at most
// a = 0.69 M, the remnant of an equal-mass merger of holes without spin, and short of extremality
// with its charge
fn holeSpin(M: f32) -> f32 {
    let aMax = min(0.69 * M, sqrt(max(M * M - cQ * cQ, 0.0)));
    return sign(cL) * min(abs(cL), M * aMax);
}

/**
 * ΔH, the merged spin's energy aside, if the pair became one body of mass M carrying P', and its
 * slope (ΔH, ∂ΔH/∂M). The slope leaves out the kernel's radius and second-order terms, which
 * Newton's method doesn't need.
 */
fn closure(M: f32) -> vec2<f32> {
    let w = cP / M;
    let G = metricGF(w, cSnO, cFX);
    let S = cSnO.x;
    let v = metricVelF(w, cSnO, cFX);
    let R = kernelRadius(M, cQ, cHoles);
    let mvM = v * (1.0 - cFX * cFX / (G * G));       // ∂(Mv)/∂M at fixed P'
    var x: CBody;                                    // the merged body
    x.m = M;
    x.q = cQ;
    x.M = M * cFX;
    x.Mg = M * cFgX;
    x.nu = M * cGX;
    x.mu = cMuX;
    x.F = cFX;
    x.w = w;
    x.u = v;
    x.V = v;
    let yukOn = (uniforms.toggles0 & YUKAWA_BIT) != 0u;
    let grav = gravOn();
    let gy = uniforms.yukawaCoupling;
    // The merged body's static weight, its one-body part in the others' field, for ζ below
    let lamX = metricWeights(M, cQ, w, cPhiO, cPsiO, cDressed, cFX, M * (cFgX - cFX)).x;

    var g = (M - cK.mass - cD.mass) - cOwn;
    var gM = 1.0;
    var dPhiX = 0.0;                    // the others' field at X with the merged radius, less at K
    var dPsiX = 0.0;
    for (var o = 0u; o < uniforms.aliveCount; o++) {
        if (o == cKi || o == cDi) { continue; }
        let po = particleState[o];
        if ((po.flags & FLAG_ALIVE) == 0u || (po.flags & FLAG_GHOST) != 0u) { continue; }
        let pot = potentials[o];
        let ob = bodyAt(po, o);
        let ro = particleAux[o].radius;
        let rK = separation(cK, po);
        let rD = separation(cD, po);
        let rX = rK - cX;
        let kK = kernel(length(rK), ro + cRK);
        let kD = kernel(length(rD), ro + cRD);
        let kN = kernel(length(rX), ro + R);
        // (without gravity no Φ or Ψ, and h is flat)
        let dPhi = select(0.0, x.Mg * kN.x - cKb.Mg * kK.x - cDb.Mg * kD.x, grav);
        let dPsi = select(0.0, cQ * kN.x - cK.charge * kK.x - cD.charge * kD.x, cDressed && grav);
        dPhiX += select(0.0, ob.Mg * (kN.x - kK.x), grav);
        dPsiX += select(0.0, po.charge * (kN.x - kK.x), grav);
        let here = ob.pot;
        let delta = ob.Mg - ob.M;

        // Its own h, exactly; its other pairs' terms through its weights, to first order
        g += metricEnergy(ob.m, ob.q, ob.w, here.x + dPhi, here.y + dPsi, cDressed, ob.F, delta)
           - metricEnergy(ob.m, ob.q, ob.w, here.x, here.y, cDressed, ob.F, delta);
        let lamNew = metricWeights(ob.m, ob.q, ob.w, here.x + dPhi, here.y + dPsi, cDressed, ob.F, delta);
        // (the pairs' share of κ is κ less its one-body part at today's momentum, which the
        // weights took half a kick earlier: close enough where Ψ is small, as it is past the floor)
        var rest = vec2(pot.pairsLambda, 0.0);
        if (cDressed) { rest.y = pot.kappa - metricWeights(ob.m, ob.q, ob.w, pot.phi, pot.psi, true, ob.F, delta).y; }
        g -= rest.x * dPhi + rest.y * dPsi;
        if (grav) { gM -= (lamNew.x + rest.x) * cFgX * kN.x; }

        // Under Yukawa its Y, Yv and Z move with the pair's bare masses, and H with them through
        // the weights Λ = ∂H/∂Y, Λv and Λ_Z, which carry everything its dressing reaches (its own
        // h, its pairs, the others' Φ through its M^g), to first order
        if (yukOn) {
            let yX = yukawaKernels(ob.mu, cMuX, rX, kN);
            let dY = gy * (M * yX - cK.mass * yukawaKernels(ob.mu, cKb.mu, rK, kK)
                                  - cD.mass * yukawaKernels(ob.mu, cDb.mu, rD, kD));
            let lam = vec3(pot.yukLam, pot.yukLamV, pot.yukLamZ);
            g += dot(lam, dY);
            gM += gy * dot(lam, yX);
            // Λ's ζ prices o's gravity's charge in its neighbours' Φ with their weights λ, the
            // pair's among them; after the merge the neighbour is the merged body, and where the
            // merge releases the pair's dressing the two differ at first order
            if (grav) {
                let W = 2.0 * (pot.yukYMid + 0.5 * pot.yukZMid) - (pot.yukY + 0.5 * pot.yukZ);
                let zetaShift = lamX * kN.x - cLamK * kK.x - cLamD * kD.x;
                g -= ob.m * yukawaDressF(W).y * zetaShift * (dY.x + 0.5 * dY.z);
            }
        }

        // Its pairs with the merging bodies, explicitly (the dipoles' aside, a far 1/r³)
        g += pairTerms(ob, x, rX, kN, false) - pairTerms(ob, cKb, rK, kK, false) - pairTerms(ob, cDb, rD, kD, false);
        gM += pairTermsSlope(ob, x, rX, kN, M, mvM);

        // and their shared well, the new pair's background with o's potentials as they were
        // (o's own response rides on its weights)
        if (!grav) { continue; }
        let xk = wellChi(ob.Mg, ob.q, cKb.Mg, cKb.q, here, cKb.pot, kK.x, cDressed).x;
        let xd = wellChi(ob.Mg, ob.q, cDb.Mg, cDb.q, here, cDb.pot, kD.x, cDressed).x;
        // (the background is each body's field from the rest: o's without the pair, X's without o)
        let phiBar = 0.5 * (here.x - cKb.Mg * kK.x - cDb.Mg * kD.x + cPhiO - ob.Mg * kN.x);
        let psiBar = select(0.0, 0.5 * (here.y - cK.charge * kK.x - cD.charge * kD.x + cPsiO - ob.q * kN.x), cDressed);
        let wc = wellCoefficients(phiBar, psiBar, cDressed);
        let kk = vec3(ob.Mg * x.Mg, ob.q * cQ, ob.Mg * cQ + ob.q * x.Mg);
        g += dot(kk, wc.value) * kN.x - xk * kK.x - xd * kD.x;
        gM += kN.x * cFgX * (ob.Mg * wc.value.x + ob.q * wc.value.z - 0.5 * kN.x * dot(kk, wc.dPhi));
    }

    // The merged body's h in the others' field at X, its radius and dressing included; its slope
    // at fixed P', (N/S)F²/G − F + ½F_gΦ + (F_g − F)(N/S − 1)
    let phiX = cPhiO + dPhiX;
    let psiX = select(0.0, cPsiO + dPsiX, cDressed);
    g += metricEnergy(M, cQ, w, phiX, psiX, cDressed, cFX, M * (cFgX - cFX));
    let ns = cSnO.y / S;
    gM += ns * cFX * cFX / G - cFX + 0.5 * cFgX * phiX + (cFgX - cFX) * (ns - 1.0);
    return vec2(g, gM);
}

/** Darwin's field momentum between two charges, ½q_a q_b[K s + g3 r(r·s)], s = V_a + V_b, as
    the ledger books it (compute-stats.wgsl). */
fn darwinMomentum(qq: f32, r: vec2<f32>, k: vec3<f32>, s: vec2<f32>) -> vec2<f32> {
    return 0.5 * qq * (k.x * s + k.y * r * dot(r, s));
}

/**
 * The change in Darwin's field momentum if the pair became one body at X with velocity vX: the
 * pair's own, and each other charge's with it. The ledger's momentum is the bodies' Σ m w and this
 * field's, so the merged body's P' takes what the field gives up.
 */
fn darwinShift(vX: vec2<f32>) -> vec2<f32> {
    if (!cDressed) { return vec2(0.0); }
    let R = kernelRadius(cK.mass + cD.mass, cQ, cHoles);
    let ro = separation(cK, cD);
    var d = -darwinMomentum(cK.charge * cD.charge, ro, kernel(length(ro), cRK + cRD), cKb.V + cDb.V);
    for (var o = 0u; o < uniforms.aliveCount; o++) {
        if (o == cKi || o == cDi) { continue; }
        let po = particleState[o];
        if ((po.flags & FLAG_ALIVE) == 0u || (po.flags & FLAG_GHOST) != 0u || po.charge == 0.0) { continue; }
        let ro2 = particleAux[o].radius;
        let vo = vec2(derived[o].velX, derived[o].velY);
        let rK = separation(cK, po);
        let rD = separation(cD, po);
        let rX = rK - cX;
        d += darwinMomentum(po.charge * cQ, rX, kernel(length(rX), ro2 + R), vo + vX)
           - darwinMomentum(po.charge * cK.charge, rK, kernel(length(rK), ro2 + cRK), vo + cKb.V)
           - darwinMomentum(po.charge * cD.charge, rD, kernel(length(rD), ro2 + cRD), vo + cDb.V);
    }
    return d;
}

/** closure() with the merged spin's energy at angular momentum J. */
fn closureWithSpin(M: f32, J: f32) -> vec2<f32> {
    let r = closure(M);
    let dm = 1e-3 * M;
    return vec2(r.x + spinAt(M, J), r.y + (spinAt(M + dm, J) - spinAt(M - dm, J)) / (2.0 * dm));
}

/**
 * The mass in [lo, hi] whose ΔH at angular momentum J is nearest zero, from Newton's method; where
 * ΔH has a positive minimum (no mass closes it), a secant on its slope finds the minimum instead.
 * Returns (M, ΔH there).
 */
fn solveMass(J: f32, lo: f32, hi: f32, start: f32, scale: f32) -> vec2<f32> {
    var M = clamp(start, lo, hi);
    var r = closureWithSpin(M, J);
    var best = vec2(M, r.x);
    var pM = M;
    var pr = r;
    for (var it = 0; it < 5; it++) {
        if (!(abs(best.y) > 1e-6 * scale)) { break; }
        var next = M - r.x / r.y;
        if (it > 0 && r.x > 0.0 && pr.x > 0.0 && (r.y > 0.0) != (pr.y > 0.0)) {
            next = M - r.y * (M - pM) / (r.y - pr.y);
        }
        next = clamp(next, lo, hi);
        if (!(abs(next - M) > 1e-6 * scale)) { break; }
        pM = M;
        pr = r;
        M = next;
        r = closureWithSpin(M, J);
        if (abs(r.x) < abs(best.y)) { best = vec2(M, r.x); }
    }
    return best;
}

/** The regime in which captures close H: Relativity with Gravity. */
fn captureOn() -> bool {
    let need = GRAVITY_BIT | RELATIVITY_BIT;
    return (uniforms.toggles0 & need) == need;
}

/** Claim both bodies, or neither. */
fn claimPair(a: u32, c: u32) -> bool {
    let claimA = atomicExchange(&claims[a], 1u);
    let claimC = atomicExchange(&claims[c], 1u);
    if (claimA != 0u || claimC != 0u) {
        if (claimA == 0u) { atomicStore(&claims[a], 0u); }
        if (claimC == 0u) { atomicStore(&claims[c], 0u); }
        return false;
    }
    return true;
}

fn releasePair(a: u32, c: u32) {
    atomicStore(&claims[a], 0u);
    atomicStore(&claims[c], 0u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let a = gid.x;
    if (a >= uniforms.aliveCount) { return; }
    if (!captureOn()) { return; }
    let pa = particleState[a];
    if (!capturable(pa)) { return; }
    let potA = potentials[a];
    if (!pastFloor(potA.phiMid, potA.psiMid)) { return; }
    // About one substep in eight (the header), drawn for the whole workgroup: lanes that skip
    // beside one that tries cost what it does
    if ((pcgHash(wg.x ^ bitcast<u32>(uniforms.simTime)) & 7u) != 0u) { return; }

    // The source that gives most of a's Φ
    let ra = particleAux[a].radius;
    var c = a;
    var best = 0.0;
    for (var j = 0u; j < uniforms.aliveCount; j++) {
        if (j == a) { continue; }
        let pj = particleState[j];
        if (!capturable(pj)) { continue; }
        let term = pj.mass * kernel(length(separation(pa, pj)), ra + particleAux[j].radius).x;
        if (term > best) { best = term; c = j; }
    }
    if (c == a) { return; }
    if (!claimPair(a, c)) { return; }
    capturePair(a, c, false);
}

/** Pairs in contact under Relativity (the collisions' pairs): holes, each inside the other's
    photon sphere's reach, and every other merge but annihilation, which the collisions took. */
@compute @workgroup_size(64)
fn captureContact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= min(pairCount[0], arrayLength(&collisionPairs) / 2u)) { return; }
    if ((uniforms.toggles0 & RELATIVITY_BIT) == 0u) { return; }
    let a = collisionPairs[2u * i];
    let c = collisionPairs[2u * i + 1u];
    if (a == c || a >= uniforms.aliveCount || c >= uniforms.aliveCount) { return; }
    let pa = particleState[a];
    let pc = particleState[c];
    if (!capturable(pa) || !capturable(pc)) { return; }
    if ((uniforms.toggles0 & BLACK_HOLE_BIT) == 0u && ((pa.flags ^ pc.flags) & FLAG_ANTIMATTER) != 0u) { return; }
    if (!claimPair(a, c)) { return; }
    capturePair(a, c, true);
}

/**
 * Merge a and c (both claimed) into the heavier's slot, at the mass that closes H, with a flash
 * for what it can't keep, or wait. Holes in contact may reach the pair's flat energy; other merges,
 * their rest masses (the header).
 */
fn capturePair(a: u32, c: u32, contact: bool) {
    // Only a claimant writes a body, so both are as they were when claimed
    let pa = particleState[a];
    let pc = particleState[c];
    if (!capturable(pa) || !capturable(pc)) { return; }

    // The heavier keeps its slot (ties to the lower slot)
    let keepC = pc.mass > pa.mass || (pc.mass == pa.mass && c < a);
    cKi = select(a, c, keepC);
    cDi = select(c, a, keepC);
    cK = pa;
    cD = pc;
    if (keepC) { cK = pc; cD = pa; }
    var keepAux = particleAux[cKi];
    var dropAux = particleAux[cDi];
    cRK = keepAux.radius;
    cRD = dropAux.radius;

    cDressed = (uniforms.toggles0 & COULOMB_BIT) != 0u;
    cHoles = (uniforms.toggles0 & BLACK_HOLE_BIT) != 0u;
    cKb = bodyAt(cK, cKi);
    cDb = bodyAt(cD, cDi);
    cLamK = potentials[cKi].lambda;
    cLamD = potentials[cDi].lambda;
    let yK = freshDressing(cKi, cK, cRK, cKb.mu);
    let yD = freshDressing(cDi, cD, cRD, cDb.mu);
    let mgK = cK.mass * yukawaDressF(yK.x + 0.5 * yK.z).x;
    let mgD = cD.mass * yukawaDressF(yD.x + 0.5 * yD.z).x;
    cKb = dressBody(cKb, yK, freshPotential(cKi, cK, cRK, cDi, mgD));
    cDb = dressBody(cDb, yD, freshPotential(cDi, cD, cRD, cKi, mgK));
    let ro = separation(cK, cD);                       // the dropped body from the kept one
    let kr = kernel(length(ro), cRK + cRD);
    let wK = cKb.w;
    let wD = cDb.w;
    let rest = cK.mass + cD.mass;
    cX = ro * (cD.mass / rest);

    // Angular momentum about X: the pair's orbit and both spins
    let rKX = -cX;
    let rDX = ro - cX;
    cL = rKX.x * (cK.mass * wK.y) - rKX.y * (cK.mass * wK.x)
       + rDX.x * (cD.mass * wD.y) - rDX.y * (cD.mass * wD.x)
       + INERTIA_K * cK.mass * pow(cK.mass, 2.0 / 3.0) * cK.angW
       + INERTIA_K * cD.mass * pow(cD.mass, 2.0 / 3.0) * cD.angW;
    cP = cK.mass * wK + cD.mass * wD;
    cQ = cK.charge + cD.charge;
    cPhiO = select(0.0, cKb.pot.x - cDb.Mg * kr.x, gravOn());
    cPsiO = select(0.0, cKb.pot.y - cD.charge * kr.x, cDressed && gravOn());
    cSnO = metricSN(cPhiO, cPsiO);

    // The merged body's dressing, from the others where it will be (its radius at the rest masses,
    // which matters only in contact with a third): it keeps the kept body's μ, as its mass ratio
    cMuX = cKb.mu;
    var yX = vec3(0.0);
    if ((uniforms.toggles0 & YUKAWA_BIT) != 0u) {
        let R0 = kernelRadius(rest, cQ, cHoles);
        for (var o = 0u; o < uniforms.aliveCount; o++) {
            if (o == cKi || o == cDi) { continue; }
            let po = particleState[o];
            if ((po.flags & FLAG_ALIVE) == 0u || (po.flags & FLAG_GHOST) != 0u) { continue; }
            let rX = separation(cK, po) - cX;
            let muO = yukawaMuOf(po.mass, po.baseMass, uniforms.yukawaMu, (uniforms.toggles0 & HIGGS_BIT) != 0u);
            yX += uniforms.yukawaCoupling * po.mass
                * yukawaKernels(muO, cMuX, rX, kernel(length(rX), particleAux[o].radius + R0));
        }
    }
    cFX = yukawaDressF(yX.x).x;
    cFgX = yukawaDressF(yX.x + 0.5 * yX.z).x;
    cGX = yukawaDressG(yX.y).x;

    // The pair's own terms in H: their energies less rest mass, their pair's terms, their spins
    var chi = 0.0;
    if (gravOn()) { chi = wellChi(cKb.Mg, cK.charge, cDb.Mg, cD.charge, cKb.pot, cDb.pot, kr.x, cDressed).x; }
    cOwn = metricEnergy(cK.mass, cK.charge, wK, cKb.pot.x, cKb.pot.y, cDressed, cKb.F, cKb.Mg - cKb.M)
         + metricEnergy(cD.mass, cD.charge, wD, cDb.pot.x, cDb.pot.y, cDressed, cDb.F, cDb.Mg - cDb.M)
         + pairTerms(cKb, cDb, ro, kr, true) + chi * kr.x
         + spinEnergy(cK.mass, cK.angW, cHoles) + spinEnergy(cD.mass, cD.angW, cHoles);

    // M' from half the rest masses up to their sum, or for holes in contact the pair's flat energy
    let lo = 0.5 * rest;
    var hi = rest;
    if (contact && cHoles) { hi = max(rest, cK.mass * sqrt(1.0 + dot(wK, wK)) + cD.mass * sqrt(1.0 + dot(wD, wD))); }

    // ΔH grows with M (the merged body's energy) nearly everywhere, so where even the least mass
    // leaves it above zero no mass closes it, and the merge waits after one pass, not ten
    let tol = 1e-4 * rest;
    if (!(closureWithSpin(lo, 0.0).x <= tol)) {
        releasePair(a, c);
        return;
    }

    // The mass alone first; then the spin's energy comes out of it, down to where H closes. The
    // momentum is kept whole, the angular momentum as far as the energy allows.
    let m0 = solveMass(0.0, lo, hi, select(rest, 0.5 * (rest + hi), contact), rest);
    var M = m0.x;
    var J = cL;
    var residual = m0.y;
    if (cHoles) {
        J = holeSpin(M);
    } else if (abs(cL) > 0.0) {
        if (m0.y < -tol) {
            // The mass is held at its bound with energy to spare: the spin takes it
            J = sign(cL) * min(abs(cL), spinFor(M, -m0.y));
            residual = m0.y + spinAt(M, J);
        } else {
            // The spin's energy comes out of the mass
            let m1 = solveMass(cL, lo, M, M, rest);
            let keepSpin = spinAt(m1.x, cL) - max(m1.y, 0.0);
            if (keepSpin > 0.0) {
                M = m1.x;
                J = sign(cL) * min(abs(cL), spinFor(M, keepSpin));
                residual = min(m1.y, 0.0);
            } else {
                J = 0.0;
            }
        }
    }
    // A merge that would make energy waits
    if (!(residual <= tol) || !(M > EPSILON) || M > 1e15 || J != J) {
        releasePair(a, c);
        return;
    }

    // What the merged body can't keep leaves as a flash, isotropic in its frame: the flash's
    // momentum comes out of P', and so does the change in Darwin's field momentum (darwinShift),
    // and the flash's energy is what closes H at that P' (the header). Where the field's change
    // leaves the merge short of energy, the mass pays, as in the closure above.
    let vX = metricVelF(cP / M, cSnO, cFX);
    let shift = darwinShift(vX);
    var pFlash = vec2(0.0);
    if (residual < 0.0) { pFlash = -residual * vX; }
    let P0 = cP;
    cP = P0 - pFlash - shift;
    var r2 = closureWithSpin(M, J).x;
    if (r2 > tol && M > lo) {
        let m2 = solveMass(J, lo, M, M, rest);
        M = m2.x;
        r2 = m2.y;
    }
    var flashE = 0.0;
    var flashP = vec2(0.0);
    if (r2 < 0.0 && -r2 > length(pFlash) && -r2 < 1e30) {
        flashE = -r2;
        flashP = pFlash;
    } else if (r2 < 0.0) {
        cP = P0 - shift;
        flashE = max(-closureWithSpin(M, J).x, 0.0);
    }

    var keep = cK;
    var drop = cD;
    let newI = inertia(M);
    let newAngW = select(0.0, J / newI, newI > EPSILON);
    // The kept body's m/baseMass is the Higgs's mass ratio where it was, and keeping it keeps
    // the next substep's m(φ) from undoing the closure's M
    keep.baseMass = M * keep.baseMass / max(keep.mass, EPSILON);
    keep.mass = M;
    keep.charge = cQ;
    // Under the Higgs the merged body has moved, and under the dilaton the charge is in the mass:
    // the mass pass keeps M and takes baseMass from the fields (field-forces.wgsl fieldMass)
    if ((uniforms.toggles0 & (HIGGS_BIT | DILATON_BIT)) != 0u) { keep.flags |= FLAG_REBASE; }
    keep.posX += cX.x;
    keep.posY += cX.y;
    keep.flags |= FLAG_WL_BREAK;
    // It keeps the pair's stored momentum, half a kick behind as theirs were: with the pair's net
    // force written below, the ledger's sync gives back the P' the closure priced
    let pStored = cK.mass * vec2(cK.velWX, cK.velWY) + cD.mass * vec2(cD.velWX, cD.velWY) + (cP - P0);
    keep.velWX = pStored.x / M;
    keep.velWY = pStored.y / M;
    keep.angW = newAngW;
    if (cHoles) { keep.flags &= ~FLAG_ANTIMATTER; }
    keepAux.radius = kernelRadius(M, cQ, cHoles);

    // The dropped body's death snapshot; it was absorbed, so it sources nothing after
    let dropR = pow(drop.mass, 1.0 / 3.0);
    let sr = drop.angW * dropR;
    dropAux.deathTime = uniforms.simTime;
    dropAux.deathMass = drop.mass;
    dropAux.deathAngVel = drop.angW / sqrt(1.0 + sr * sr);
    dropAux.absorber = cKi + 1u;
    drop.mass = 0.0;
    drop.baseMass = 0.0;
    drop.flags = (drop.flags & ~FLAG_ALIVE) | FLAG_RETIRED | FLAG_ABSORBED;

    // The merged body's force until the next pass sums it is the pair's net force, which the
    // ledger's sync and the world line's sample read; the pair's pull on each other is gone
    forces[cKi].totalForce = forces[cKi].totalForce + forces[cDi].totalForce;
    forces[cDi].totalForce = vec2(0.0);

    // and its derived state, which the ledger reads before the next cacheDerived writes it
    var dk = derived[cKi];
    let bodyRSq = pow(M, 2.0 / 3.0);
    let angVel = newAngW / sqrt(1.0 + newAngW * newAngW * bodyRSq);
    let vM = metricVelF(cP / M, cSnO, cFX);
    dk.invMass = 1.0 / M;
    dk.radiusSq = keepAux.radius * keepAux.radius;
    dk.bodyRSq = bodyRSq;
    dk.angVel = angVel;
    dk.angMomentum = INERTIA_K * M * newAngW * bodyRSq;
    dk.magMoment = MAG_MOMENT_K * cQ * angVel * bodyRSq;
    dk.velX = vM.x;
    dk.velY = vM.y;
    derived[cKi] = dk;

    particleState[cKi] = keep;
    particleAux[cKi] = keepAux;
    particleState[cDi] = drop;
    particleAux[cDi] = dropAux;

    if (flashE > 0.0) {
        let slot = atomicAdd(&mergeCounter, 1u);
        if (slot < arrayLength(&mergeResults)) {
            mergeResults[slot].p0 = vec4(keep.posX, keep.posY, flashE, f32(MERGE_FLASH));
            mergeResults[slot].p1 = vec4(flashP, keepAux.radius, bitcast<f32>(keepAux.particleId));
        }
    }
}
