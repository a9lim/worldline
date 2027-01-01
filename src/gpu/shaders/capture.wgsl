// ─── Capture at the metric's floor (Relativity with Gravity) ───
// A body whose N or S falls below METRIC_FLOOR is past the horizon of the others' metric
// (shared-metric.wgsl), where its velocity freezes while its canonical momentum grows and costs
// almost no energy, so through the pairs' terms it drags its neighbours and leaves a crowd to run
// away. Such a body is captured by the source that gives most of its Φ: the pair merges, the
// heavier keeping its slot, position and clock, as a hole keeps its own (collision.wgsl).
//
// The merged body takes the pair's canonical momentum P' = P_a + P_c whole, and the mass M' at
// which H is unchanged. Changing a mass changes every other body's Φ, ΔΦ_o = M'K'_o − m_K K_oK −
// m_D K_oD (K' with the merged radius), and so their energy: each body's own h is taken exactly at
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
// closure's first order holds. Where no M' in that range closes H, the merge would make energy,
// and it waits: the body stays frozen at the floor, which H conserves, and tries again about one
// substep in eight, since a try that fails costs two passes over the bodies and one that merges a
// few. Crowds that share one deep well mostly wait, because there H isn't additive for bodies
// that overlap (MODEL.md, Known faults). A merge whose energy at the rest masses is below the
// pair's books the loss, as a real merger radiates; none makes energy.
//
// The angular momentum about the kept body (the dropped body's orbit and both spins) goes to the
// merged spin as far as the energy allows: the ledger books a spin apart from its mass, so its
// energy comes out of M', and what it can't pay for goes unbooked rather than made. A hole's mass
// holds its rotation, so a merged hole takes it free, up to a = 0.69 M (holeSpin).
//
// One thread a body. Claims are atomic, as for collisions: a body is captured or captures once a
// substep, and a claim that loses waits for the next, so a crowd collapses over a few substeps.
// Simultaneous captures each close H with the others as they were, an error of second order.
//
// Under Yukawa nothing is captured: gravity there reads the dressed masses M = m F(Y), and closing H
// would mean pricing every body's dressing as the merge moves each Y, which this closure doesn't.
// A body past the floor waits frozen, which H conserves (MODEL.md, Known faults). The dressing
// drains the wells that would get it there (a crowd within Yukawa's range holds Φ near μR/4).

@group(0) @binding(0) var<uniform> uniforms: SimUniforms;

@group(1) @binding(0) var<storage, read_write> particleState: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> particleAux: array<ParticleAux>;
@group(1) @binding(2) var<storage, read> potentials: array<Potentials>;
@group(1) @binding(3) var<storage, read_write> claims: array<atomic<u32>>;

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

// The merge being closed: one thread's own copies, read by closure()
var<private> cKi: u32;
var<private> cDi: u32;
var<private> cK: ParticleState;
var<private> cD: ParticleState;
var<private> cRK: f32;                  // the kept and dropped bodies' radii
var<private> cRD: f32;
var<private> cPotK: vec2<f32>;          // their potentials (Φ, Ψ) at the drift's midpoint
var<private> cPotD: vec2<f32>;
var<private> cVK: vec2<f32>;            // their coordinate velocities
var<private> cVD: vec2<f32>;
var<private> cPhiO: f32;                // the others' field at the kept body, the partner's gone
var<private> cPsiO: f32;
var<private> cSnO: vec2<f32>;
var<private> cQ: f32;                   // the merged charge, momentum, angular momentum (about K)
var<private> cP: vec2<f32>;
var<private> cL: f32;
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
// a = 0.69 M, the remnant of an equal-mass merger of holes without spin. The cap stays off
// extremality, where the horizon r+ = M + √(M² − a² − q²) turns vertical in a and the smallest
// torque swings the kernel's width, which H doesn't account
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
    let G = metricG(w, cSnO);
    let S = cSnO.x;
    let f = cSnO.y / (S * S * S * G);   // v = f·w
    let v = f * w;
    var J = 0.0;
    if (cHoles) { J = holeSpin(M); }
    let R = kernelRadius(M, cQ, J, cHoles);
    let mvM = v * (1.0 - 1.0 / (G * G));        // ∂(Mv)/∂M at fixed P'

    var g = (M - cK.mass - cD.mass) - cOwn;
    var gM = 1.0;
    var dPhiK = 0.0;                    // the merged radius's change to the others' field at K
    var dPsiK = 0.0;
    for (var o = 0u; o < uniforms.aliveCount; o++) {
        if (o == cKi || o == cDi) { continue; }
        let po = particleState[o];
        if ((po.flags & FLAG_ALIVE) == 0u || (po.flags & FLAG_GHOST) != 0u) { continue; }
        let pot = potentials[o];
        let ro = particleAux[o].radius;
        let rK = separation(cK, po);
        let rD = separation(cD, po);
        let kK = kernel(length(rK), ro + cRK);
        let kD = kernel(length(rD), ro + cRD);
        let kN = kernel(length(rK), ro + R);
        let dPhi = M * kN.x - cK.mass * kK.x - cD.mass * kD.x;
        let dPsi = select(0.0, cQ * kN.x - cK.charge * kK.x - cD.charge * kD.x, cDressed);
        dPhiK += po.mass * (kN.x - kK.x);
        dPsiK += po.charge * (kN.x - kK.x);
        let wo = vec2(po.velWX, po.velWY);
        let here = vec2(pot.phiMid, pot.psiMid);

        // Its own h, exactly; its other pairs' terms through its weights, to first order
        g += metricEnergy(po.mass, po.charge, wo, here.x + dPhi, here.y + dPsi, cDressed, 1.0, 0.0)
           - metricEnergy(po.mass, po.charge, wo, here.x, here.y, cDressed, 1.0, 0.0);
        let lamNew = metricWeights(po.mass, po.charge, wo, here.x + dPhi, here.y + dPsi, cDressed, 1.0, 0.0);
        // (the pairs' share of κ is κ less its one-body part at today's momentum, which the
        // weights took half a kick earlier: close enough where Ψ is small, as it is past the floor)
        var rest = vec2(pot.pairsLambda, 0.0);
        if (cDressed) { rest.y = pot.kappa - metricWeights(po.mass, po.charge, wo, pot.phi, pot.psi, true, 1.0, 0.0).y; }
        g -= rest.x * dPhi + rest.y * dPsi;
        gM -= (lamNew.x + rest.x) * kN.x;

        // Its pairs with the merging bodies: their velocity terms
        let vo = metricVel(wo, metricSN(here.x, here.y));
        g += pairVelocityLagrangian(rK, vo, cVK, po.mass * cK.mass, kK)
           + pairVelocityLagrangian(rD, vo, cVD, po.mass * cD.mass, kD)
           - pairVelocityLagrangian(rK, vo, v, po.mass * M, kN);
        gM -= pairVelocityLagrangian(rK, vo, mvM, po.mass, kN);

        // and their shared well, the new pair's background with o's potentials as they were
        // (o's own response rides on its weights)
        let xk = wellChi(po.mass, po.charge, cK.mass, cK.charge, here, cPotK, kK.x, cDressed).x;
        let xd = wellChi(po.mass, po.charge, cD.mass, cD.charge, here, cPotD, kD.x, cDressed).x;
        let phiBar = 0.5 * (here.x + cPhiO - (po.mass + M) * kN.x);
        let psiBar = select(0.0, 0.5 * (here.y + cPsiO - (po.charge + cQ) * kN.x), cDressed);
        let wc = wellCoefficients(phiBar, psiBar, cDressed);
        let kk = vec3(po.mass * M, po.charge * cQ, po.mass * cQ + po.charge * M);
        g += dot(kk, wc.value) * kN.x - xk * kK.x - xd * kD.x;
        gM += kN.x * (po.mass * wc.value.x + po.charge * wc.value.z - 0.5 * kN.x * dot(kk, wc.dPhi));
    }

    // The merged body's h in the others' field at K, its radius's change included
    let phiK = cPhiO + dPhiK;
    let psiK = select(0.0, cPsiO + dPsiK, cDressed);
    g += metricEnergy(M, cQ, w, phiK, psiK, cDressed, 1.0, 0.0);
    gM += cSnO.y / (S * G) - 1.0 + 0.5 * phiK;
    return vec2(g, gM);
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

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let a = gid.x;
    if (a >= uniforms.aliveCount) { return; }
    let need = GRAVITY_BIT | RELATIVITY_BIT;
    if ((uniforms.toggles0 & need) != need || (uniforms.toggles0 & YUKAWA_BIT) != 0u) { return; }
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

    let claimA = atomicExchange(&claims[a], 1u);
    let claimC = atomicExchange(&claims[c], 1u);
    if (claimA != 0u || claimC != 0u) {
        if (claimA == 0u) { atomicStore(&claims[a], 0u); }
        if (claimC == 0u) { atomicStore(&claims[c], 0u); }
        return;
    }
    // Only a claimant writes a body, so both are as they were when claimed
    let pc = particleState[c];
    if (!capturable(pc)) { return; }
    let potC = potentials[c];

    // The heavier keeps its slot (ties to the lower slot)
    let keepC = pc.mass > pa.mass || (pc.mass == pa.mass && c < a);
    cKi = select(a, c, keepC);
    cDi = select(c, a, keepC);
    cK = pa;
    cD = pc;
    var potK = potA;
    var potD = potC;
    if (keepC) { cK = pc; cD = pa; potK = potC; potD = potA; }
    var keepAux = particleAux[cKi];
    var dropAux = particleAux[cDi];
    cRK = keepAux.radius;
    cRD = dropAux.radius;

    cDressed = (uniforms.toggles0 & COULOMB_BIT) != 0u;
    cHoles = (uniforms.toggles0 & BLACK_HOLE_BIT) != 0u;
    cPotK = vec2(potK.phiMid, select(0.0, potK.psiMid, cDressed));
    cPotD = vec2(potD.phiMid, select(0.0, potD.psiMid, cDressed));
    let ro = separation(cK, cD);                       // the dropped body from the kept one
    let kr = kernel(length(ro), cRK + cRD);
    let wK = vec2(cK.velWX, cK.velWY);
    let wD = vec2(cD.velWX, cD.velWY);
    let snK = metricSN(cPotK.x, cPotK.y);
    let snD = metricSN(cPotD.x, cPotD.y);
    cVK = metricVel(wK, snK);
    cVD = metricVel(wD, snD);

    // Angular momentum about the kept body: the dropped body's orbit and both spins
    cL = ro.x * (cD.mass * wD.y) - ro.y * (cD.mass * wD.x)
       + INERTIA_K * cK.mass * pow(cK.mass, 2.0 / 3.0) * cK.angW
       + INERTIA_K * cD.mass * pow(cD.mass, 2.0 / 3.0) * cD.angW;
    cP = cK.mass * wK + cD.mass * wD;
    cQ = cK.charge + cD.charge;
    cPhiO = cPotK.x - cD.mass * kr.x;
    cPsiO = select(0.0, cPotK.y - cD.charge * kr.x, cDressed);
    cSnO = metricSN(cPhiO, cPsiO);

    // The pair's own terms in H: their energies less rest mass, their pair's terms, their spins
    let chi = wellChi(cK.mass, cK.charge, cD.mass, cD.charge, cPotK, cPotD, kr.x, cDressed);
    cOwn = metricEnergy(cK.mass, cK.charge, wK, cPotK.x, cPotK.y, cDressed, 1.0, 0.0)
         + metricEnergy(cD.mass, cD.charge, wD, cPotD.x, cPotD.y, cDressed, 1.0, 0.0)
         - pairVelocityLagrangian(ro, cVD, cVK, cK.mass * cD.mass, kr) + chi.x * kr.x
         + spinEnergy(cK.mass, cK.angW, cHoles) + spinEnergy(cD.mass, cD.angW, cHoles);

    // M' between half the rest masses and their sum (the header)
    let rest = cK.mass + cD.mass;
    let lo = 0.5 * rest;
    let hi = rest;

    // ΔH grows with M (the merged body's energy) nearly everywhere, so where even the least mass
    // leaves it above zero no mass closes it, and the merge waits after one pass, not ten
    let tol = 1e-4 * rest;
    if (!(closureWithSpin(lo, 0.0).x <= tol)) {
        atomicStore(&claims[a], 0u);
        atomicStore(&claims[c], 0u);
        return;
    }

    // The mass alone first; then the spin's energy comes out of it, down to where H closes. The
    // momentum is kept whole, the angular momentum as far as the energy allows.
    let m0 = solveMass(0.0, lo, hi, rest, rest);
    var M = m0.x;
    var J = cL;
    var residual = m0.y;
    if (cHoles) {
        J = holeSpin(M);
    } else if (abs(cL) > 0.0) {
        if (m0.y < -tol) {
            // The mass is held at the rest masses with energy to spare: the spin takes it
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
        atomicStore(&claims[a], 0u);
        atomicStore(&claims[c], 0u);
        return;
    }

    var keep = cK;
    var drop = cD;
    let newI = inertia(M);
    let newAngW = select(0.0, J / newI, newI > EPSILON);
    // The kept body stays where it was, so its m/baseMass is the Higgs's mass ratio there, and
    // keeping it keeps the next substep's m(φ) from undoing the closure's M
    keep.baseMass = M * keep.baseMass / max(keep.mass, EPSILON);
    keep.mass = M;
    keep.charge = cQ;
    // Under the dilaton the charge is in the mass: the mass pass keeps M and takes baseMass from
    // the fields (field-forces.wgsl fieldMass)
    if ((uniforms.toggles0 & DILATON_BIT) != 0u) { keep.flags |= FLAG_REBASE; }
    keep.velWX = cP.x / M;
    keep.velWY = cP.y / M;
    keep.angW = newAngW;
    if (cHoles) { keep.flags &= ~FLAG_ANTIMATTER; }
    keepAux.radius = kernelRadius(M, cQ, J, cHoles);

    // The dropped body's death snapshot; it was absorbed, so it sources nothing after
    let dropR = pow(drop.mass, 1.0 / 3.0);
    let sr = drop.angW * dropR;
    dropAux.deathTime = uniforms.simTime;
    dropAux.deathMass = drop.mass;
    dropAux.deathAngVel = drop.angW / sqrt(1.0 + sr * sr);
    drop.mass = 0.0;
    drop.baseMass = 0.0;
    drop.flags = (drop.flags & ~FLAG_ALIVE) | FLAG_RETIRED | FLAG_ABSORBED;

    particleState[cKi] = keep;
    particleAux[cKi] = keepAux;
    particleState[cDi] = drop;
    particleAux[cDi] = dropAux;
}
