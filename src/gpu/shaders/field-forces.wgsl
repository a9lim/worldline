// ─── Scalar Field → Particle Forces ───
// One thread per body. Both fields act through each body's mass, m(φ, χ) = floor(m_H(φ) + U(χ))
// (field-common.wgsl fieldMassOf; docs/MODEL.md, Scalar fields): the Higgs's m_H and the dilaton's
// U = q²(e^{−gχ} − 1), the self-energy of the charge's field in the medium e^{gχ}. So each field's
// force, its source and the mass are one function's derivatives:
//   applyFieldForces (before the kick): the body's charges c_φ = ∂m/∂φ·∂E/∂m and
//     c_χ = ∂m/∂χ·∂E/∂m, ∂E/∂m the energy's whole change with the mass at fixed momentum and spin
//     (its own kinetic and spin energy's, and the pairs' Σ∂V/∂m, which the pair pass leaves in
//     torques.y), and the forces −c∇φ and −c∇χ, each ∇ the derivative of the deposit's own
//     stencil, Σ φ_I ∇w_I(x), so the force is the discrete energy's gradient. σ·∂E/∂m, the slope at
//     the floor's argument, goes back into torques.y for the sources, which the field step
//     deposits with m_H′ and U′ at its own fields (field-deposit.wgsl);
//   fieldMass (after the field step): m = m(φ, χ) at the body, at fixed momentum p = m·w and spin
//     J = I·angW (I ∝ m^{5/3}); cacheDerived follows, so the state between substeps is always
//     m(φ, χ) at its own position.

// Struct definitions (ParticleState, Potentials, AllForces) provided by shared-structs.wgsl.

// Group 0: particleState (rw), and the potentials under Relativity (the lapse in ∂E/∂m)
@group(0) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(1) var<storage, read_write> potentials: array<Potentials>;

// The fields (read_write for encoder compat)
@group(1) @binding(0) var<storage, read_write> higgsField: array<f32>;
@group(1) @binding(1) var<storage, read_write> dilatonField: array<f32>;
@group(1) @binding(2) var<storage, read_write> higgsFieldDot: array<f32>;  // the step rate's lookahead

// Packed force accumulators + χ² at each hole, and the step's rate (boris-fused.wgsl reduces it)
@group(2) @binding(0) var<storage, read_write> allForces: array<AllForces>;
@group(2) @binding(1) var<storage, read_write> dilatonSq: array<f32>; // χ² at a hole, for superradiance
@group(2) @binding(2) var<storage, read_write> stepRate: array<atomic<u32>>;

@group(3) @binding(0) var<uniform> uniforms: FieldUniforms;

// PQS interpolation: returns field value at particle position
fn pqsInterpolate(fieldArr: ptr<storage, array<f32>, read_write>,
                  px: f32, py: f32, invCellW: f32, invCellH: f32,
                  bcMode: u32, topoMode: u32, vacValue: f32) -> f32 {
    let pqs = pqsWeights(px, py, invCellW, invCellH);
    var val: f32 = 0.0;

    if (isInterior(pqs.ix, pqs.iy)) {
        for (var jy = 0u; jy < 4u; jy++) {
            let wyj = pqs.wy[jy];
            let row = u32(pqs.iy + i32(jy) - 1) * GRID + u32(pqs.ix - 1);
            for (var jx = 0u; jx < 4u; jx++) {
                val += (*fieldArr)[row + jx] * pqs.wx[jx] * wyj;
            }
        }
    } else {
        for (var jy = 0u; jy < 4u; jy++) {
            let wyj = pqs.wy[jy];
            for (var jx = 0u; jx < 4u; jx++) {
                let idx = nbIndex(pqs.ix + i32(jx) - 1, pqs.iy + i32(jy) - 1, bcMode, topoMode);
                let fv = select(vacValue, (*fieldArr)[idx], idx >= 0);
                val += fv * pqs.wx[jx] * wyj;
            }
        }
    }
    return val;
}

/** The field's stencil value and gradient at (px, py): (φ, ∂φ/∂x, ∂φ/∂y), world units. */
fn pqsValueGrad(fieldArr: ptr<storage, array<f32>, read_write>,
                px: f32, py: f32, invCellW: f32, invCellH: f32,
                bcMode: u32, topoMode: u32, vacValue: f32) -> vec3<f32> {
    let pqs = pqsWeights(px, py, invCellW, invCellH);
    var acc = vec3<f32>(0.0);
    let interior = isInterior(pqs.ix, pqs.iy);
    for (var jy = 0u; jy < 4u; jy++) {
        for (var jx = 0u; jx < 4u; jx++) {
            var fv: f32;
            if (interior) {
                fv = (*fieldArr)[u32(pqs.iy + i32(jy) - 1) * GRID + u32(pqs.ix + i32(jx) - 1)];
            } else {
                let idx = nbIndex(pqs.ix + i32(jx) - 1, pqs.iy + i32(jy) - 1, bcMode, topoMode);
                fv = select(vacValue, (*fieldArr)[max(idx, 0)], idx >= 0);
            }
            acc += fv * vec3(pqs.wx[jx] * pqs.wy[jy], pqs.dwx[jx] * pqs.wy[jy], pqs.wx[jx] * pqs.dwy[jy]);
        }
    }
    return vec3(acc.x, acc.y * invCellW, acc.z * invCellH);
}

/**
 * ∂E/∂m of the body itself at fixed momentum and spin: under Relativity 1 + F·∂H/∂M + G·∂H/∂ν,
 * which potentials.wgsl's passes sum (the body's own h, its pairs' factor M and velocity channel,
 * the wells' own mass factor, and the others' Φ; src/near.js), 1 − ½v² without it; and the
 * spin's energy at fixed J (none for a hole, whose mass is its whole energy).
 */
fn bodyMassSlope(p: ParticleState, pot: Potentials) -> f32 {
    let w = vec2(p.velWX, p.velWY);
    let relOn = uniforms.relativityEnabled != 0u;
    var slope: f32;
    if (relOn) {
        slope = 1.0 + pot.massSlope;
    } else {
        slope = 1.0 - 0.5 * dot(w, w);
    }
    if (uniforms.blackHoleEnabled == 0u) {
        // E_spin = k m(√(1 + s²) − 1) with s = angW·R, R = m^⅓, so s ∝ m^{−4/3} at fixed J;
        // without Relativity ½k m s², whose slope is −(5/6)k s²
        let s = p.angW * pow(p.mass, 1.0 / 3.0);
        let s2 = s * s;
        if (relOn) {
            let g = sqrt(1.0 + s2);
            slope += INERTIA_K * ((g - 1.0) - (4.0 / 3.0) * s2 / g);
        } else {
            slope -= (5.0 / 6.0) * INERTIA_K * s2;
        }
    }
    return slope;
}

// ─── The fields' force, before the kick ───
@compute @workgroup_size(256)
fn applyFieldForces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }
    let p = particles[pid];
    if ((p.flags & FLAG_ALIVE) == 0u) { return; }
    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }
    let invCellW = 1.0 / cellW;
    let invCellH = 1.0 / cellH;
    let bcMode = uniforms.boundaryMode;
    let topoMode = uniforms.topologyMode;
    let higgsOn = uniforms.higgsEnabled != 0u;
    let dilatonOn = uniforms.dilatonEnabled != 0u;
    var af = allForces[pid];

    var chi = vec3(0.0);
    if (dilatonOn) {
        chi = pqsValueGrad(&dilatonField, p.posX, p.posY, invCellW, invCellH, bcMode, topoMode, 0.0);
        if (uniforms.blackHoleEnabled != 0u) { superradianceAt(p, chi.x, pid, &af); }
    }

    let bm = p.baseMass;
    let coupled = dilatonOn && uniforms.coulombEnabled != 0u && p.charge != 0.0;
    if (bm < EPSILON || !(higgsOn || coupled)) {
        allForces[pid] = af;
        return;
    }
    var phi = vec3(1.0, 0.0, 0.0);
    if (higgsOn) {
        phi = pqsValueGrad(&higgsField, p.posX, p.posY, invCellW, invCellH, bcMode, topoMode, 1.0);
    }
    let fm = fieldMassOf(bm, phi.x, chi.x, p.charge, higgsOn, coupled, uniforms);

    // ∂E/∂m, held at ≥ 0. Where it is negative the charges would reverse: a binding that
    // outweighs the rest energy (Newtonian gravity at Φ > 1, a Yukawa pair in contact) makes the
    // body raise φ under itself, which deepens the binding without limit, and a Newtonian body
    // past w = √2 or a spin past s ≈ 1.7 (tidal locking spins crowds up to hundreds) would draw a
    // coupling of order w² or s², which a crowd of them doesn't survive. Each is an approximation
    // past its validity (under Relativity the lapse keeps the motion's share positive and
    // gravity's ≥ 0 down to the horizon), so ∂E/∂m is held at 0 there and the fields let go of the
    // body; its mass still follows them, and what that changes is the ledger's to show
    var pot: Potentials;
    if (uniforms.relativityEnabled != 0u) { pot = potentials[pid]; }
    var slope = max(bodyMassSlope(p, pot) + af.torques.y, 0.0);
    if (slope != slope) { slope = 0.0; }
    let sx = slope * fm.sigma;   // ∂E/∂x at the floor's argument x = m_H + U
    let fH = -sx * fm.dmH * phi.yz;
    let fD = -sx * fm.dU * chi.yz;
    af.f4.z += fH.x;
    af.f4.w += fH.y;
    af.f5.x += fD.x;
    af.f5.y += fD.y;
    af.totalForce += fH + fD;
    af.torques.y = sx;
    allForces[pid] = af;

    // The rate the body's coupling asks of the step. A source moves with its field through m's
    // curvature, a mode of the stencil at ω² = ∂²m·∂E/∂m·Σw²/A. The Higgs's peaks near φ = 0,
    // where m_H″ reaches g·baseMass/f and outruns the lattice's own modes for a heavy body, whose
    // own dip reaches the tip; it is read a readback late, so m_H″ is taken at the nearest |φ|
    // comes within the lookahead at its present φ̇, and the allowance is the bodies' (leapfrog's
    // error through the tip goes as (ω·dt)², and ω·dt ≈ 0.5 already pumped a body sitting there).
    // The dilaton's, σU″ + σ′U′², is smooth and small but at the floor's knee
    let pqs = pqsWeights(p.posX, p.posY, invCellW, invCellH);
    var curv = 0.0;
    if (higgsOn) {
        let fdot = pqsInterpolate(&higgsFieldDot, p.posX, p.posY, invCellW, invCellH, bcMode, topoMode, 0.0);
        let f = uniforms.higgsMassFloor;
        let near = max(abs(phi.x) - abs(fdot) * uniforms.rateLookahead, 0.0);
        let r = sqrt(near * near + f * f);
        curv = fm.sigma * uniforms.higgsCoupling * bm * inverseSqrt(1.0 + f * f) * f * f / (r * r * r);
    }
    if (coupled) { curv = max(curv, fm.sigma * fm.ddU + fm.sigmaP * fm.dU * fm.dU); }
    var sw = vec2(0.0);
    for (var j = 0u; j < 4u; j++) { sw += vec2(pqs.wx[j] * pqs.wx[j], pqs.wy[j] * pqs.wy[j]); }
    let rate = sqrt(curv * slope * sw.x * sw.y / (cellW * cellH)) * STEP_RATE_ACCEL;
    if (rate == rate && rate < 1e20) { atomicMax(&stepRate[0], bitcast<u32>(rate)); }
}

// Superradiance at a hole (Ω_H > m_χ): χ² at the hole for the deposit's stimulated growth
// (field-deposit.wgsl depositSuperradiance), and the spin-down torque τ = rate/m_χ for display
fn superradianceAt(p: ParticleState, chiHere: f32, pid: u32, af: ptr<function, AllForces>) {
    let M = p.mass;
    if (M <= MIN_MASS) { return; }
    dilatonSq[pid] = chiHere * chiHere;
    let bodyRSq = pow(M, 2.0 / 3.0);
    let angw = p.angW;
    let a = INERTIA_K * bodyRSq * abs(angw);   // a = J/M
    let disc = M * M - a * a - p.charge * p.charge;
    let rPlus = select(M, M + sqrt(max(0.0, disc)), disc >= 0.0);
    let sigma = rPlus * rPlus + a * a;
    if (sigma < EPSILON) { return; }
    let omegaH = a / sigma;
    let muA = uniforms.dilatonMass;
    if (omegaH > muA) {
        let alphaG = M * muA;
        let rate = alphaG * alphaG * (omegaH - muA) * (1.0 + chiHere * chiHere);
        (*af).f5.z = -select(-1.0, 1.0, angw > 0.0) * rate / muA;
    }
}

// ─── The mass, after the field step: m(φ, χ) at fixed p and J ───
@compute @workgroup_size(256)
fn fieldMass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }
    var p = particles[pid];
    if ((p.flags & FLAG_ALIVE) == 0u) { return; }
    let bm = p.baseMass;
    if (bm < EPSILON) { return; }
    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }
    let higgsOn = uniforms.higgsEnabled != 0u;
    let coupled = uniforms.dilatonEnabled != 0u && uniforms.coulombEnabled != 0u && p.charge != 0.0;
    let rebase = (p.flags & FLAG_REBASE) != 0u;
    if (!(higgsOn || coupled || rebase)) { return; }

    var phi = 1.0;
    if (higgsOn) {
        phi = pqsInterpolate(&higgsField, p.posX, p.posY, 1.0 / cellW, 1.0 / cellH,
                             uniforms.boundaryMode, uniforms.topologyMode, 1.0);
    }
    var chi = 0.0;
    if (coupled) {
        chi = pqsInterpolate(&dilatonField, p.posX, p.posY, 1.0 / cellW, 1.0 / cellH,
                             uniforms.boundaryMode, uniforms.topologyMode, 0.0);
    }
    if (rebase) {
        // A merge's body, or one whose charge or mass an event changed (collision.wgsl,
        // capture.wgsl, the quanta's and the holes' events): its mass is what the event left, and
        // baseMass follows from the fields here. The floor's ε reads the old baseMass, which the
        // inverse needs only in the knee, where the event moved it little
        var mH = p.mass;
        if (coupled) {
            mH = massFloorInverse(p.mass, DILATON_MASS_FLOOR * bm)
               - dilatonShift(p.charge, chi, uniforms.dilatonCoupling).x;
        }
        var ratio = 1.0;
        if (higgsOn) { ratio = higgsMassOf(1.0, phi, uniforms.higgsCoupling, uniforms.higgsMassFloor).x; }
        if (ratio > 0.0 && mH > 0.0) { p.baseMass = mH / ratio; }
        p.flags &= ~FLAG_REBASE;
        particles[pid] = p;
        return;
    }
    // No clamp beyond the function's own floors: a clamp at MIN_MASS made the mass something
    // other than m(φ), and lifting a light body to it created the difference's energy
    let m = fieldMassOf(bm, phi, chi, p.charge, higgsOn, coupled, uniforms).m;
    if (!(m > 0.0) || m == p.mass) { return; }
    let ratio = p.mass / m;
    p.velWX *= ratio;
    p.velWY *= ratio;
    p.angW *= pow(ratio, 5.0 / 3.0);
    p.mass = m;
    particles[pid] = p;
}
