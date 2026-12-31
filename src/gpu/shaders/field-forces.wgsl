// ─── Scalar Field → Particle Forces ───
// One thread per body. The Higgs (docs/MODEL.md, Scalar fields) acts through each body's mass
// m(φ) (higgsMassOf), so its force, its source and the mass are one function's derivatives:
//   applyHiggsForces (before the kick): the body's Higgs charge c = m′(φ)·∂E/∂m, ∂E/∂m the
//     energy's whole change with the mass at fixed momentum and spin (its own kinetic and spin
//     energy's, and the pairs' Σ∂V/∂m, which the pair pass leaves in torques.y), and the force
//     −c∇φ, ∇φ the derivative of the deposit's own stencil, Σ φ_I ∇w_I(x), so the force is the
//     discrete energy's gradient. ∂E/∂m goes back into torques.y for the source, −c, which the
//     field step deposits with m′ at its own φ (field-deposit.wgsl depositHiggsSource);
//   higgsMass (after the field step): m = m(φ) at the body, at fixed momentum p = m·w and spin
//     J = I·angW (I ∝ m^{5/3}); cacheDerived follows, so the state between substeps is always
//     m(φ) at its own position.
// The dilaton's force reads its central-difference gradient grids (its action is part 7's).

// Struct definitions (ParticleState, Potentials, AllForces) provided by shared-structs.wgsl.

// Group 0: particleState (rw), and the potentials under Relativity (the lapse in ∂E/∂m)
@group(0) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(1) var<storage, read_write> potentials: array<Potentials>;

// The fields (read_write for encoder compat)
@group(1) @binding(0) var<storage, read_write> higgsField: array<f32>;
@group(1) @binding(1) var<storage, read_write> dilatonField: array<f32>;
@group(1) @binding(2) var<storage, read_write> dilatonGradX: array<f32>;
@group(1) @binding(3) var<storage, read_write> dilatonGradY: array<f32>;
@group(1) @binding(4) var<storage, read_write> higgsFieldDot: array<f32>;  // the step rate's lookahead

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

// PQS gradient interpolation: returns (gx, gy) in world units
fn pqsGradient(gradXArr: ptr<storage, array<f32>, read_write>,
               gradYArr: ptr<storage, array<f32>, read_write>,
               px: f32, py: f32, invCellW: f32, invCellH: f32,
               bcMode: u32, topoMode: u32) -> vec2<f32> {
    let pqs = pqsWeights(px, py, invCellW, invCellH);
    var gx: f32 = 0.0;
    var gy: f32 = 0.0;

    if (isInterior(pqs.ix, pqs.iy)) {
        for (var jy = 0u; jy < 4u; jy++) {
            let wyj = pqs.wy[jy];
            let row = u32(pqs.iy + i32(jy) - 1) * GRID + u32(pqs.ix - 1);
            for (var jx = 0u; jx < 4u; jx++) {
                let w = pqs.wx[jx] * wyj;
                gx += (*gradXArr)[row + jx] * w;
                gy += (*gradYArr)[row + jx] * w;
            }
        }
    } else {
        for (var jy = 0u; jy < 4u; jy++) {
            let wyj = pqs.wy[jy];
            for (var jx = 0u; jx < 4u; jx++) {
                let idx = nbIndex(pqs.ix + i32(jx) - 1, pqs.iy + i32(jy) - 1, bcMode, topoMode);
                if (idx >= 0) {
                    let w = pqs.wx[jx] * wyj;
                    gx += (*gradXArr)[idx] * w;
                    gy += (*gradYArr)[idx] * w;
                }
            }
        }
    }
    return vec2<f32>(gx * invCellW, gy * invCellH);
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
 * ∂E/∂m of the body itself at fixed momentum and spin: the lapse (1/γ in flat space) and ½Φ of
 * the metric's h under Relativity (shared-metric.wgsl), or with Yukawa's dressing (without
 * gravity) 1 + F·∂H/∂M + G·∂H/∂ν, which potentials.wgsl's weights hold; 1 − ½v² without it; and
 * the spin's energy at fixed J (none for a hole, whose mass is its whole energy).
 */
fn bodyMassSlope(p: ParticleState, pot: Potentials) -> f32 {
    let w = vec2(p.velWX, p.velWY);
    let relOn = uniforms.relativityEnabled != 0u;
    var slope: f32;
    if (relOn && uniforms.yukawaEnabled != 0u && uniforms.gravityEnabled == 0u) {
        slope = 1.0 + pot.yukSlope;
    } else if (relOn) {
        slope = metricLapse(w, metricSN(pot.phi, pot.psi)) + 0.5 * pot.phi;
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

// ─── The Higgs's force, before the kick ───
@compute @workgroup_size(256)
fn applyHiggsForces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }
    let p = particles[pid];
    if ((p.flags & FLAG_ALIVE) == 0u) { return; }
    let bm = p.baseMass;
    if (bm < EPSILON) { return; }
    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }

    let fg = pqsValueGrad(&higgsField, p.posX, p.posY, 1.0 / cellW, 1.0 / cellH,
                          uniforms.boundaryMode, uniforms.topologyMode, 1.0);
    let dm = higgsMassOf(bm, fg.x, uniforms.higgsCoupling, uniforms.higgsMassFloor).y;
    let pqs = pqsWeights(p.posX, p.posY, 1.0 / cellW, 1.0 / cellH);

    // c = m′·∂E/∂m. Where ∂E/∂m < 0 the charge would reverse: a binding that outweighs the
    // rest energy (Newtonian gravity at Φ > 1, a Yukawa pair in contact) makes the body raise φ
    // under itself, which deepens the binding without limit, and a Newtonian body past w = √2
    // or a spin past s ≈ 1.7 (tidal locking spins crowds up to hundreds) would draw a coupling
    // of order w² or s², which a crowd of them doesn't survive. Each is an approximation past
    // its validity (under Relativity the lapse keeps the motion's share positive and gravity's
    // ≥ 0 down to the horizon), so ∂E/∂m is held at 0 there and the field lets go of the body;
    // its mass still follows φ, and what that changes is the ledger's to show
    var af = allForces[pid];
    var pot: Potentials;
    if (uniforms.relativityEnabled != 0u) { pot = potentials[pid]; }
    var slope = max(bodyMassSlope(p, pot) + af.torques.y, 0.0);
    if (slope != slope) { slope = 0.0; }
    let force = -dm * slope * fg.yz;
    af.f4.z += force.x;
    af.f4.w += force.y;
    af.totalForce += force;
    af.torques.y = slope;
    allForces[pid] = af;

    // The rate the body's coupling asks of the step. Its source moves with φ through m″, a mode
    // of the stencil at ω² = m″·∂E/∂m·Σw²/A, and near φ = 0, where m″ peaks at g·baseMass/f,
    // that outruns the lattice's own modes for a heavy body, whose own dip reaches the tip. The
    // rate is read a readback late, so m″ is taken at the nearest |φ| comes within the lookahead
    // at its present φ̇, and the allowance is the bodies' (leapfrog's error through the tip goes
    // as (ω·dt)², and ω·dt ≈ 0.5 already pumped a body sitting there)
    let fdot = pqsInterpolate(&higgsFieldDot, p.posX, p.posY, 1.0 / cellW, 1.0 / cellH,
                              uniforms.boundaryMode, uniforms.topologyMode, 0.0);
    let f = uniforms.higgsMassFloor;
    let near = max(abs(fg.x) - abs(fdot) * uniforms.rateLookahead, 0.0);
    let r = sqrt(near * near + f * f);
    let m2 = uniforms.higgsCoupling * bm * inverseSqrt(1.0 + f * f) * f * f / (r * r * r);
    var sw = vec2(0.0);
    for (var j = 0u; j < 4u; j++) { sw += vec2(pqs.wx[j] * pqs.wx[j], pqs.wy[j] * pqs.wy[j]); }
    let rate = sqrt(m2 * slope * sw.x * sw.y / (cellW * cellH)) * STEP_RATE_ACCEL;
    if (rate == rate && rate < 1e20) { atomicMax(&stepRate[0], bitcast<u32>(rate)); }
}

// ─── The Higgs's mass, after the field step: m(φ) at fixed p and J ───
@compute @workgroup_size(256)
fn higgsMass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }
    var p = particles[pid];
    if ((p.flags & FLAG_ALIVE) == 0u) { return; }
    let bm = p.baseMass;
    if (bm < EPSILON) { return; }
    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }

    let phi = pqsInterpolate(&higgsField, p.posX, p.posY, 1.0 / cellW, 1.0 / cellH,
                             uniforms.boundaryMode, uniforms.topologyMode, 1.0);
    if ((p.flags & FLAG_REBASE) != 0u) {
        // A merge's body (collision.wgsl): its mass is the merge's, and baseMass follows from φ here
        let ratio = higgsMassOf(1.0, phi, uniforms.higgsCoupling, uniforms.higgsMassFloor).x;
        if (ratio > 0.0) { p.baseMass = p.mass / ratio; }
        p.flags &= ~FLAG_REBASE;
        particles[pid] = p;
        return;
    }
    // No clamp beyond the function's own floor: a clamp at MIN_MASS made the mass something
    // other than m(φ), and lifting a light body to it created the difference's energy
    let m = higgsMassOf(bm, phi, uniforms.higgsCoupling, uniforms.higgsMassFloor).x;
    if (!(m > 0.0) || m == p.mass) { return; }
    let ratio = p.mass / m;
    p.velWX *= ratio;
    p.velWY *= ratio;
    p.angW *= pow(ratio, 5.0 / 3.0);
    p.mass = m;
    particles[pid] = p;
}

// ─── Apply Dilaton Forces + Modulation ───
@compute @workgroup_size(256)
fn applyDilatonForces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }
    let p = particles[pid];
    let flag = p.flags;
    if ((flag & 1u) == 0u) { return; }

    let px = p.posX;
    let py = p.posY;
    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }
    let invCellW = 1.0 / cellW;
    let invCellH = 1.0 / cellH;
    let bcMode = uniforms.boundaryMode;
    let topoMode = uniforms.topologyMode;
    let g = uniforms.dilatonCoupling;

    let aLocal = pqsInterpolate(&dilatonField, px, py, invCellW, invCellH, bcMode, topoMode, 0.0);
    // Gradient force
    var coupling: f32 = 0.0;
    if (uniforms.coulombEnabled != 0u) {
        let q = p.charge;
        let qSq = q * q;
        if (qSq > EPSILON) { coupling += qSq; }
    }
    // Superradiance torque for display (τ = rate / m_χ, spin-down; m=1 mode)
    // Computed before the coupling early-return: superradiance needs BH + dilaton only,
    // not Coulomb.
    // Also stores χ² in dilatonSq for the deposit shader's stimulated amplification.
    var af = allForces[pid];
    if (uniforms.blackHoleEnabled != 0u) {
        let M = p.mass;
        if (M > MIN_MASS) {
            // Store local field amplitude squared for deposit shader
            dilatonSq[pid] = aLocal * aLocal;

            let bodyRSq = pow(M, 2.0 / 3.0);
            let angw = p.angW;
            let a_sr = INERTIA_K * bodyRSq * abs(angw);   // a = J/M
            let disc = M * M - a_sr * a_sr - p.charge * p.charge;
            let rPlus = select(M, M + sqrt(max(0.0, disc)), disc >= 0.0);
            let rPlusSq = rPlus * rPlus;
            let sigma = rPlusSq + a_sr * a_sr;
            if (sigma >= EPSILON) {
                let omegaH = a_sr / sigma;
                let muA = uniforms.dilatonMass;
                if (omegaH > muA) {
                    let alphaG = M * muA;
                    let rate = alphaG * alphaG * (omegaH - muA) * (1.0 + aLocal * aLocal);
                    let signW = select(-1.0, 1.0, angw > 0.0);
                    af.f5.z = -signW * rate / muA;
                }
            }
        }
    }

    if (abs(coupling) < EPSILON) {
        allForces[pid] = af;
        return;
    }

    let grad = pqsGradient(&dilatonGradX, &dilatonGradY, px, py, invCellW, invCellH, bcMode, topoMode);
    let fx = g * coupling * grad.x;
    let fy = g * coupling * grad.y;

    af.f5.x += fx;
    af.f5.y += fy;
    af.totalForce.x += fx;
    af.totalForce.y += fy;
    allForces[pid] = af;
}
