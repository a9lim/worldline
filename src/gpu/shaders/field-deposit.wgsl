// ─── PQS Single-Pass Atomic Deposition ───
// One thread per particle. Computes PQS weights and atomically deposits
// into the target grid using fixed-point i32 encoding (FP_SCALE = 2^20).
// Fixed-point atomic<i32>, so a source of either sign deposits.
// A separate finalize pass converts atomic i32 → f32.

// Struct definition (ParticleState) provided by shared-structs.wgsl.

@group(0) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(1) var<storage, read_write> particleAux: array<ParticleAux>;

@group(1) @binding(0) var<storage, read_write> atomicGrid: array<atomic<i32>>;  // GRID_SQ
@group(1) @binding(1) var<storage, read_write> targetGrid: array<f32>;          // GRID_SQ (f32 output)
@group(1) @binding(2) var<uniform> uniforms: FieldUniforms;

@group(2) @binding(0) var<storage, read> dilatonSq: array<f32>;  // χ² at a hole (set by field-forces)
@group(2) @binding(1) var<storage, read> allForces: array<AllForces>;  // torques.y: σ∂E/∂m (field-forces.wgsl)
@group(2) @binding(2) var<storage, read> derived: array<ParticleDerived>;  // the drift's velocity
@group(2) @binding(3) var<storage, read> ownField: array<f32>;         // this field as it stands

// Fixed-point scale: 2^20 ≈ 1M. Gives ~6 decimal digits of precision.
// Max representable value: 2^31 / 2^20 ≈ 2048 — well above any deposit sum.
const FP_SCALE: f32 = 1048576.0;  // 2^20
const INV_FP_SCALE: f32 = 1.0 / 1048576.0;

// Include field-common.wgsl utilities inline (WGSL has no #include; JS concatenates)
// PQS weights function, nbIndex, constants — assumed prepended by JS

// ─── Atomic PQS deposit helper ───
fn atomicDeposit(pqs: PQSResult, value: f32, bcMode: u32, topoMode: u32) {
    let ix = pqs.ix;
    let iy = pqs.iy;

    // Interior fast path: stencil [ix-1..ix+2]×[iy-1..iy+2] fully inside grid
    if (isInterior(ix, iy)) {
        for (var jy = 0u; jy < 4u; jy++) {
            let vwy = value * pqs.wy[jy];
            let row = u32(iy + i32(jy) - 1) * GRID + u32(ix - 1);
            for (var jx = 0u; jx < 4u; jx++) {
                let w = vwy * pqs.wx[jx];
                let fixed = i32(w * FP_SCALE);
                if (fixed != 0) {
                    atomicAdd(&atomicGrid[row + jx], fixed);
                }
            }
        }
        return;
    }

    // Border path: use nbIndex for boundary-aware wrapping
    for (var jy = 0u; jy < 4u; jy++) {
        let vwy = value * pqs.wy[jy];
        for (var jx = 0u; jx < 4u; jx++) {
            let idx = nbIndex(ix + i32(jx) - 1, iy + i32(jy) - 1, bcMode, topoMode);
            if (idx >= 0) {
                let w = vwy * pqs.wx[jx];
                let fixed = i32(w * FP_SCALE);
                if (fixed != 0) {
                    atomicAdd(&atomicGrid[idx], fixed);
                }
            }
        }
    }
}

fn pqsEnergyCoeffs(pqs: PQSResult, cellArea: f32, bcMode: u32, topoMode: u32) -> vec2<f32> {
    let ix = pqs.ix;
    let iy = pqs.iy;
    var linear: f32 = 0.0;
    var quad: f32 = 0.0;

    if (isInterior(ix, iy)) {
        for (var jy = 0u; jy < 4u; jy++) {
            let wyj = pqs.wy[jy];
            let row = u32(iy + i32(jy) - 1) * GRID + u32(ix - 1);
            for (var jx = 0u; jx < 4u; jx++) {
                let w = pqs.wx[jx] * wyj;
                let idx = row + jx;
                linear += targetGrid[idx] * w;
                quad += w * w;
            }
        }
    } else {
        for (var jy = 0u; jy < 4u; jy++) {
            let wyj = pqs.wy[jy];
            for (var jx = 0u; jx < 4u; jx++) {
                let idx = nbIndex(ix + i32(jx) - 1, iy + i32(jy) - 1, bcMode, topoMode);
                if (idx >= 0) {
                    let w = pqs.wx[jx] * wyj;
                    linear += targetGrid[idx] * w;
                    quad += w * w;
                }
            }
        }
    }

    return vec2<f32>(cellArea * linear, cellArea * quad);
}

// ─── Higgs Source Deposit ───
// −c per body, c = ∂m/∂φ·∂E/∂m = m_H′(φ)·σ∂E/∂m, the Higgs charge: the field equation's
// φ̈ = ∇²φ − V′(φ) − Σ c δ(x − x_a), from the same m(φ) as the force, so a body lowers |φ| about
// itself and is drawn to lower |φ|. σ∂E/∂m is applyFieldForces's (field-forces.wgsl, in torques.y);
// m′ is read here from the field as it stands, since the field step deposits twice, before its
// first half-kick and after its drift, and near φ = 0, where m′ turns over, a source frozen at the
// step's start made a heavy body's own dip ring up without limit. The metric's e^{5Φ} is applied
// in the kick. The source sits at the drift's midpoint, x − ½v·dt with the velocity the drift
// took, since both half-kicks read it: at the drift's end the dip led a moving body by ½v·dt and
// pulled it on, a gain ∝ v²·dt.
@compute @workgroup_size(256)
fn depositHiggsSource(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }

    let p = particles[pid];
    if ((p.flags & 1u) == 0u) { return; }
    if (p.baseMass < EPSILON) { return; }
    let slope = allForces[pid].torques.y;
    if (slope == 0.0) { return; }

    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }

    let d = derived[pid];
    let x = vec2(p.posX, p.posY) - vec2(d.velX, d.velY) * (0.5 * uniforms.dt);
    let pqs = pqsWeights(x.x, x.y, 1.0 / cellW, 1.0 / cellH);
    var phi = 0.0;
    for (var jy = 0u; jy < 4u; jy++) {
        for (var jx = 0u; jx < 4u; jx++) {
            let idx = nbIndex(pqs.ix + i32(jx) - 1, pqs.iy + i32(jy) - 1, uniforms.boundaryMode, uniforms.topologyMode);
            let v = select(1.0, ownField[max(idx, 0)], idx >= 0);
            phi += v * pqs.wx[jx] * pqs.wy[jy];
        }
    }
    let c = higgsMassOf(p.baseMass, phi, uniforms.higgsCoupling, uniforms.higgsMassFloor).y * slope;
    if (c != c || c == 0.0) { return; }
    atomicDeposit(pqs, -c, uniforms.boundaryMode, uniforms.topologyMode);
}

// ─── Dilaton Source Deposit ───
// −c per charged body, c = ∂m/∂χ·∂E/∂m = U′(χ)·σ∂E/∂m, the dilaton charge: the field equation's
// χ̈ = ∇²χ − V′(χ) − Σ c δ(x − x_a), from the same m(φ, χ) as the force (field-forces.wgsl). U′ is
// negative, so a charge raises χ about itself and is drawn to larger χ, where its field's energy
// is least. σ∂E/∂m is applyFieldForces's (in torques.y); U′ is read here at the field as it
// stands, and the source sits at the drift's midpoint and is deposited twice, as the Higgs's is.
@compute @workgroup_size(256)
fn depositDilatonSource(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }

    let p = particles[pid];
    if ((p.flags & 1u) == 0u) { return; }
    if (p.baseMass < EPSILON || p.charge == 0.0 || uniforms.coulombEnabled == 0u) { return; }
    let slope = allForces[pid].torques.y;
    if (slope == 0.0) { return; }

    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }

    let d = derived[pid];
    let x = vec2(p.posX, p.posY) - vec2(d.velX, d.velY) * (0.5 * uniforms.dt);
    let pqs = pqsWeights(x.x, x.y, 1.0 / cellW, 1.0 / cellH);
    var chi = 0.0;
    for (var jy = 0u; jy < 4u; jy++) {
        for (var jx = 0u; jx < 4u; jx++) {
            let idx = nbIndex(pqs.ix + i32(jx) - 1, pqs.iy + i32(jy) - 1, uniforms.boundaryMode, uniforms.topologyMode);
            let v = select(0.0, ownField[max(idx, 0)], idx >= 0);
            chi += v * pqs.wx[jx] * pqs.wy[jy];
        }
    }
    let c = dilatonShift(p.charge, chi, uniforms.dilatonCoupling).y * slope;
    if (c != c || c == 0.0) { return; }
    atomicDeposit(pqs, -c, uniforms.boundaryMode, uniforms.topologyMode);
}

// ─── Particle Mass Deposit (grid gravity source) ───
// Rest mass per cell, for the particles' part of the fields' metric potential.
@compute @workgroup_size(256)
fn depositMass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }

    let p = particles[pid];
    if ((p.flags & 1u) == 0u) { return; }
    if (p.mass < EPSILON) { return; }

    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }

    let pqs = pqsWeights(p.posX, p.posY, 1.0 / cellW, 1.0 / cellH);
    atomicDeposit(pqs, p.mass, uniforms.boundaryMode, uniforms.topologyMode);
}

// ─── Superradiant Instability ───
// Spinning BH pumps dilaton field. One thread per particle.
// Γ = C · (M·m_χ)² · max(Ω_H - m_χ, 0) · (1 + χ²).
// Deposits a normalized fieldDot impulse whose immediate field energy gain is dE.
// (1 + φ²) gives exponential cloud growth (stimulated) with vacuum seed (spontaneous).
// Back-reaction: BH loses mass dM = dE and angular momentum dJ = dE/m_χ.
@compute @workgroup_size(256)
fn depositSuperradiance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= uniforms.particleCount) { return; }
    if (uniforms.blackHoleEnabled == 0u) { return; }
    if (uniforms.currentFieldType != 1u) { return; } // dilaton only

    let p = particles[pid];
    if ((p.flags & 1u) == 0u) { return; }  // not alive

    let M = p.mass;
    if (M <= MIN_MASS) { return; }

    let bodyRSq = pow(M, 2.0 / 3.0);
    let angw = p.angW;
    let a = INERTIA_K * bodyRSq * abs(angw);   // a = J/M, J = I·angW
    let disc = M * M - a * a - p.charge * p.charge;
    let rPlus = select(M, M + sqrt(max(0.0, disc)), disc >= 0.0);
    let rPlusSq = rPlus * rPlus;
    let sigma = rPlusSq + a * a;
    if (sigma < EPSILON) { return; }
    let omegaH = a / sigma;

    let muA = uniforms.dilatonMass;
    if (muA <= EPSILON) { return; }
    if (omegaH <= muA) { return; }

    let alphaG = M * muA;
    // Stimulated amplification: χ² from the field-forces shader
    let phiSq = dilatonSq[pid];
    let rate = alphaG * alphaG * (omegaH - muA) * (1.0 + phiSq);

    let I_bh = INERTIA_K * bodyRSq * M;
    if (I_bh < EPSILON) { return; }
    let maxByMass = max(0.0, M - MIN_MASS);
    let maxBySpin = abs(angw) * I_bh * muA;
    // On the hole's clock (dτ = dt/γ). Ω_H > m_χ is itself frame-dependent for a
    // hole moving through the lab-grid field, so this holds for slow holes only.
    let dTau = restFrameDt(uniforms.dt, vec2<f32>(p.velWX, p.velWY), uniforms.relativityEnabled != 0u);
    let dE = min(rate * dTau, min(maxByMass, maxBySpin));
    if (dE < EPSILON) { return; }

    let cellW = uniforms.domainW / f32(GRID);
    let cellH = uniforms.domainH / f32(GRID);
    if (cellW < EPSILON || cellH < EPSILON) { return; }
    let pqs = pqsWeights(p.posX, p.posY, 1.0 / cellW, 1.0 / cellH);

    let coeff = pqsEnergyCoeffs(pqs, cellW * cellH, uniforms.boundaryMode, uniforms.topologyMode);
    let B = coeff.x;
    let C = coeff.y;
    if (C <= EPSILON) { return; }
    // Under expansion the slab's field energy is a times the grid's (field-common.wgsl)
    let amp = (-B + sqrt(max(0.0, B * B + 2.0 * C * dE * uniforms.invScaleA))) / C;
    if (amp <= EPSILON || amp != amp) { return; }

    let acceptedE = min(dE, max(0.0, B * amp + 0.5 * C * amp * amp) * uniforms.scaleA);
    if (acceptedE < EPSILON) { return; }

    atomicDeposit(pqs, amp, uniforms.boundaryMode, uniforms.topologyMode);

    // Back-reaction: BH loses mass and angular momentum
    // dJ = (m/ω)·dE ≈ dE/m_χ for the dominant m=1 mode (ω ≈ m_χ).
    // J = I·angW loses exactly dJ, with the new mass's moment of inertia
    let dJ = acceptedE / muA;
    let newM = M - acceptedE;
    let signW = select(-1.0, 1.0, angw > 0.0);
    let newI = INERTIA_K * pow(newM, 5.0 / 3.0);
    let newAngW = (angw * I_bh - signW * dJ) / newI;
    var p2 = p;
    p2.mass = newM;
    p2.baseMass = p2.baseMass * (newM / M);
    p2.angW = newAngW;
    particles[pid] = p2;

    let newBodyR = pow(newM, 1.0 / 3.0);
    let newBodyRSq = newBodyR * newBodyR;
    var activeR = newBodyR;
    if (uniforms.blackHoleEnabled != 0u) {
        let newA = INERTIA_K * newBodyRSq * abs(newAngW);
        let newDisc = newM * newM - newA * newA - p2.charge * p2.charge;
        activeR = select(newM, newM + sqrt(max(0.0, newDisc)), newDisc >= 0.0);
    }
    var aux = particleAux[pid];
    aux.radius = activeR;
    particleAux[pid] = aux;
}

// ─── Finalize: atomic i32 → f32, then clear atomic grid ───
@compute @workgroup_size(8, 8)
fn finalizeDeposit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * GRID + gid.x;
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    targetGrid[idx] = f32(atomicExchange(&atomicGrid[idx], 0)) * INV_FP_SCALE;
}

// ─── Finalize Add: atomic i32 → f32 delta, add to target, then clear atomic grid ───
@compute @workgroup_size(8, 8)
fn finalizeDepositAdd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * GRID + gid.x;
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    targetGrid[idx] += f32(atomicExchange(&atomicGrid[idx], 0)) * INV_FP_SCALE;
}
