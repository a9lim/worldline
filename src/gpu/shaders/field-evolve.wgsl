// ─── Scalar Field Evolution (Fused) ───
// KDK half-kicks compute Laplacian inline (no separate Laplacian pass).
// NaN/Inf fixup integrated into drift + kick (no separate fixup pass).

@group(0) @binding(0) var<storage, read_write> field: array<f32>;
@group(0) @binding(1) var<storage, read_write> fieldDot: array<f32>;
@group(0) @binding(2) var<storage, read> otherField: array<f32>;       // cross-field for portal coupling (was laplacian)
@group(0) @binding(3) var<storage, read_write> source: array<f32>;     // rw for encoder compat
@group(0) @binding(4) var<storage, read_write> metricPhi: array<f32>;     // rw for encoder compat
@group(0) @binding(6) var<storage, read_write> fieldGradX: array<f32>;  // field gradients (rw for computeGridGradients)
@group(0) @binding(7) var<storage, read_write> fieldGradY: array<f32>;
@group(0) @binding(8) var<uniform> uniforms: FieldUniforms;
// φ̇ as the half-kick began: neighbours are read here, so the kick never reads a cell another
// thread of the same dispatch has already kicked (the viscosity term)
@group(0) @binding(9) var<storage, read> fieldDotPrev: array<f32>;

// ─── Metric coefficients ───
// Fields evolve in ds² = −e^{2Φ}dt² + e^{−2Φ}d𝐱², Φ the bodies' potential (field-gravity.wgsl).
// A cell's energy is h = ½e^{4Φ}π² + ½|∇φ|² + e^{−2Φ}V with momentum π = e^{−4Φ}φ̇, so at fixed
// Φ the field moves as φ̈ = e^{4Φ}(∇²φ + sources) − e^{2Φ}V′, with no gradient-coupling term;
// when the bodies move, Φ changes at fixed π and rescaleFieldDot carries φ̇ with it (the 4Φ̇φ̇ of
// the equation of motion, exactly). The Higgs's source is −m′(φ)·∂E/∂m, whose ∂E/∂m already holds
// every energy the mass enters, so it carries e^{4Φ} alone. The dilaton's still couples through
// its proper time (e^{Φ}/γ dt, the 1/γ applied at deposit), e^{4Φ}·e^{Φ} = e^{5Φ}, until it has an
// action. Damping is a rate in proper time, so it picks up one lapse factor e^{Φ}. Returns
// (e^{4Φ}, e^{2Φ}, e^{Φ}).
//
// Under expansion the field is the 3D field of a slab of FRW: φ̈ + 3Hφ̇ − ∇²φ + V′ = source/a,
// with ∇² in physical coordinates (the grid is comoving, so its cells grow with a) and the
// source spread over a slab a·ℓ thick. The Hubble friction is its own operator,
// hubbleFriction (φ̇ ← φ̇·e^{−3H dt}), so field-ledger.wgsl can meter exactly what it removes.
fn metricCoeffs(idx: u32) -> vec3<f32> {
    if (uniforms.gravityEnabled == 0u) { return vec3<f32>(1.0, 1.0, 1.0); }
    let lapse = exp(clamp(metricPhi[idx], -METRIC_PHI_CLAMP, METRIC_PHI_CLAMP));
    let lapseSq = lapse * lapse;
    return vec3<f32>(lapseSq * lapseSq, lapseSq, lapse);
}

// ─── Inline Laplacian helper ───
// 5-point stencil with topology-aware border handling.
fn inlineLaplacian(ix: u32, iy: u32, idx: u32, invCWsq: f32, invCHsq: f32) -> f32 {
    let fC = field[idx];

    // Interior fast path (covers ~99.6% of cells)
    if (ix > 0u && ix < GRID_LAST && iy > 0u && iy < GRID_LAST) {
        return (field[idx - 1u] + field[idx + 1u] - 2.0 * fC) * invCWsq
             + (field[idx - GRID] + field[idx + GRID] - 2.0 * fC) * invCHsq;
    }

    // Border: topology-aware via nbIndex
    let bcMode = uniforms.boundaryMode;
    let topoMode = uniforms.topologyMode;
    let vacValue = select(0.0, 1.0, uniforms.currentFieldType == 0u);
    let iL = nbIndex(i32(ix) - 1, i32(iy), bcMode, topoMode);
    let iR = nbIndex(i32(ix) + 1, i32(iy), bcMode, topoMode);
    let iT = nbIndex(i32(ix), i32(iy) - 1, bcMode, topoMode);
    let iB = nbIndex(i32(ix), i32(iy) + 1, bcMode, topoMode);
    let fL = select(vacValue, field[max(iL, 0)], iL >= 0);
    let fR = select(vacValue, field[max(iR, 0)], iR >= 0);
    let fT = select(vacValue, field[max(iT, 0)], iT >= 0);
    let fB = select(vacValue, field[max(iB, 0)], iB >= 0);
    return (fL + fR - 2.0 * fC) * invCWsq + (fT + fB - 2.0 * fC) * invCHsq;
}

// ─── Higgs KDK Half-Kick (Fused: inline Laplacian + NaN guard) ───
// V(φ) = -½μ²φ² + ¼λφ⁴, VEV=1, λ=μ²=m_H²/2, the mass term ramped by a quench (ε·μ²)
// ddphi = e^{4Φ}(∇²φ + source/cellArea) + e^{2Φ}(εμ²·φ - μ²·φ³) - e^{Φ}·2m_H·φ̇
@compute @workgroup_size(8, 8)
fn higgsHalfKick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    if (ix >= GRID || iy >= GRID) { return; }

    let idx = iy * GRID + ix;
    // G17: Read precomputed cell dims from FieldUniforms (avoids per-thread division)
    let cellW = uniforms.cellW;
    let cellH = uniforms.cellH;
    let cellArea = cellW * cellH;
    let invCellArea = select(0.0, 1.0 / cellArea, cellArea > EPSILON);
    let invCWsq = uniforms.invCellWSq;
    let invCHsq = uniforms.invCellHSq;

    let mH = uniforms.higgsMass;
    let muSq = 0.5 * mH * mH;
    let damp = select(0.0, 2.0 * mH, uniforms.damping != 0u);
    let halfDt = uniforms.dt * 0.5;

    let phi = field[idx];
    let lapI = inlineLaplacian(ix, iy, idx, invCWsq, invCHsq);
    let muSqEff = muSq * uniforms.higgsQuench;
    let srcTerm = source[idx] * invCellArea * uniforms.invScaleA;
    let fdC = fieldDot[idx];

    // Numerical viscosity: ν·∇²(ȧ) with ν = 1/(2√(1/dx²+1/dy²)) → Q=1 at Nyquist, vanishes for physical modes
    var fdL: f32; var fdR: f32; var fdT: f32; var fdB: f32;
    if (ix > 0u && ix < GRID_LAST && iy > 0u && iy < GRID_LAST) {
        // Interior fast path: direct indexing
        fdL = fieldDotPrev[idx - 1u];
        fdR = fieldDotPrev[idx + 1u];
        fdT = fieldDotPrev[idx - GRID];
        fdB = fieldDotPrev[idx + GRID];
    } else {
        // Border: topology-aware via nbIndex
        let bcMode = uniforms.boundaryMode;
        let topoMode = uniforms.topologyMode;
        let iL = nbIndex(i32(ix) - 1, i32(iy), bcMode, topoMode);
        let iR = nbIndex(i32(ix) + 1, i32(iy), bcMode, topoMode);
        let iT = nbIndex(i32(ix), i32(iy) - 1, bcMode, topoMode);
        let iB = nbIndex(i32(ix), i32(iy) + 1, bcMode, topoMode);
        fdL = select(fdC, fieldDotPrev[iL], iL >= 0);
        fdR = select(fdC, fieldDotPrev[iR], iR >= 0);
        fdT = select(fdC, fieldDotPrev[iT], iT >= 0);
        fdB = select(fdC, fieldDotPrev[iB], iB >= 0);
    }
    let fdLap = (fdL + fdR - 2.0 * fdC) * invCWsq + (fdT + fdB - 2.0 * fdC) * invCHsq;
    // A dissipation like the damping, and under its switch: with damping off the field is the
    // action's, and the bodies, their pairs and the field keep one energy
    let viscosity = select(0.0, 0.5 * inverseSqrt(invCWsq + invCHsq) * fdLap, uniforms.damping != 0u);

    // −V′ (thermally shifted) and the Higgs–dilaton portal −λa²φ
    var force = muSqEff * phi - muSq * phi * phi * phi;
    if (uniforms.higgsEnabled != 0u && uniforms.dilatonEnabled != 0u) {
        let portalA = otherField[idx];
        force -= HIGGS_DILATON_COUPLING * portalA * portalA * phi;
    }

    let mc = metricCoeffs(idx);
    let ddphi = mc.x * (lapI + srcTerm) + mc.y * force - mc.z * damp * fdC + viscosity;

    var newFdot = fdC + ddphi * halfDt;
    // NaN/Inf guard: reset fieldDot and field to VEV (matching CPU higgs-field.js:112)
    if (newFdot != newFdot || abs(newFdot) > 1e6) {
        newFdot = 0.0;
        field[idx] = 1.0;  // Reset to VEV=1
    }
    fieldDot[idx] = newFdot;
}

// ─── Dilaton KDK Half-Kick (Fused: inline Laplacian + NaN guard) ───
// V(χ) = ½m_χ²χ², vacuum at χ=0
// χ̈ = e^{4Φ}∇²χ - e^{2Φ}·m_χ²·χ + e^{5Φ}·source/cellArea - e^{Φ}·g·m_χ·χ̇
@compute @workgroup_size(8, 8)
fn dilatonHalfKick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    if (ix >= GRID || iy >= GRID) { return; }

    let idx = iy * GRID + ix;
    // G17: Read precomputed cell dims from FieldUniforms (avoids per-thread division)
    let cellW = uniforms.cellW;
    let cellH = uniforms.cellH;
    let cellArea = cellW * cellH;
    let invCellArea = select(0.0, 1.0 / cellArea, cellArea > EPSILON);
    let invCWsq = uniforms.invCellWSq;
    let invCHsq = uniforms.invCellHSq;

    let mA = uniforms.dilatonMass;
    let mASq = mA * mA;
    let damp = select(0.0, uniforms.dilatonCoupling * mA, uniforms.damping != 0u);  // ζ=g/2, Q=1/g → damp = g*m_χ

    let aVal = field[idx];
    let lapI = inlineLaplacian(ix, iy, idx, invCWsq, invCHsq);
    let srcTerm = source[idx] * invCellArea * uniforms.invScaleA;
    let fdC = fieldDot[idx];

    // Numerical viscosity: ν·∇²(ȧ) with ν = 1/(2√(1/dx²+1/dy²)) → Q=1 at Nyquist, vanishes for physical modes
    var fdL: f32; var fdR: f32; var fdT: f32; var fdB: f32;
    if (ix > 0u && ix < GRID_LAST && iy > 0u && iy < GRID_LAST) {
        // Interior fast path: direct indexing
        fdL = fieldDotPrev[idx - 1u];
        fdR = fieldDotPrev[idx + 1u];
        fdT = fieldDotPrev[idx - GRID];
        fdB = fieldDotPrev[idx + GRID];
    } else {
        // Border: topology-aware via nbIndex
        let bcMode = uniforms.boundaryMode;
        let topoMode = uniforms.topologyMode;
        let iL = nbIndex(i32(ix) - 1, i32(iy), bcMode, topoMode);
        let iR = nbIndex(i32(ix) + 1, i32(iy), bcMode, topoMode);
        let iT = nbIndex(i32(ix), i32(iy) - 1, bcMode, topoMode);
        let iB = nbIndex(i32(ix), i32(iy) + 1, bcMode, topoMode);
        fdL = select(fdC, fieldDotPrev[iL], iL >= 0);
        fdR = select(fdC, fieldDotPrev[iR], iR >= 0);
        fdT = select(fdC, fieldDotPrev[iT], iT >= 0);
        fdB = select(fdC, fieldDotPrev[iB], iB >= 0);
    }
    let fdLap = (fdL + fdR - 2.0 * fdC) * invCWsq + (fdT + fdB - 2.0 * fdC) * invCHsq;
    // A dissipation like the damping, and under its switch: with damping off the field is the
    // action's, and the bodies, their pairs and the field keep one energy
    let viscosity = select(0.0, 0.5 * inverseSqrt(invCWsq + invCHsq) * fdLap, uniforms.damping != 0u);

    // −V′ and the Higgs–dilaton portal −λφ²a
    var force = -mASq * aVal;
    if (uniforms.higgsEnabled != 0u && uniforms.dilatonEnabled != 0u) {
        let portalPhi = otherField[idx];
        force -= HIGGS_DILATON_COUPLING * portalPhi * portalPhi * aVal;
    }

    let mc = metricCoeffs(idx);
    let ddA = mc.x * lapI + mc.y * force + mc.x * mc.z * srcTerm - mc.z * damp * fdC + viscosity;

    var newFdot = fdC + ddA * (uniforms.dt * 0.5);
    // NaN/Inf guard on fieldDot only (Dilaton vacuum is 0.0, handled by drift fixup)
    if (newFdot != newFdot || abs(newFdot) > 1e6) { newFdot = 0.0; }
    fieldDot[idx] = newFdot;
}

// ─── Hubble friction: φ̇ ← φ̇·e^{−3H dt/2}, half a step either side of the KDK (Strang),
// each bracketed by the ledger (expanding universes) ───
@compute @workgroup_size(8, 8)
fn hubbleFriction(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    let idx = gid.y * GRID + gid.x;
    fieldDot[idx] *= uniforms.frictionFactor;
}

// ─── The Higgs's Langevin bath, once per substep: φ̇ += ξ, ⟨ξ²⟩ = 2γT·dt/cellArea, the
// fluctuation partner of the damping γ = 2m_H. Counter-based draws keyed by (cell, substep) ───
@compute @workgroup_size(8, 8)
fn higgsLangevin(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    let idx = gid.y * GRID + gid.x;
    let gamma = 2.0 * uniforms.higgsMass;
    let cellArea = uniforms.cellW * uniforms.cellH;
    let h1 = pcgHash(pcgHash(idx) ^ uniforms.noiseSeed);
    let u1 = max(f32(h1) / 4294967296.0, 1e-7);
    let u2 = f32(pcgHash(h1 ^ 0x68E31DA4u)) / 4294967296.0;
    let gauss = sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
    fieldDot[idx] += gauss * sqrt(2.0 * gamma * uniforms.higgsNoise * uniforms.dt / cellArea);
}

// ─── Field Drift (with NaN/Inf fixup) ───
// field += fieldDot * dt. The dilaton is clamped to [-SCALAR_FIELD_MAX, SCALAR_FIELD_MAX]; the Higgs
// is not, since a clamp holds φ while φ̇ grows (a body pressing on it pumped φ̇ without limit), and
// its quartic holds it instead
@compute @workgroup_size(8, 8)
fn fieldDrift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * GRID + gid.x;
    if (gid.x >= GRID || gid.y >= GRID) { return; }

    var newField = field[idx] + fieldDot[idx] * uniforms.dt;

    // NaN/Inf fixup: reset to vacuum value
    if (newField != newField || abs(newField) > 1e6) {
        let vacValue = select(0.0, 1.0, uniforms.currentFieldType == 0u);
        newField = vacValue;
        fieldDot[idx] = 0.0;
    }

    if (uniforms.currentFieldType != 0u) { newField = clamp(newField, -SCALAR_FIELD_MAX, SCALAR_FIELD_MAX); }
    field[idx] = newField;
}

// ─── Grid Gradients (central differences) ───
@compute @workgroup_size(8, 8)
fn computeGridGradients(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ix = gid.x;
    let iy = gid.y;
    if (ix >= GRID || iy >= GRID) { return; }

    let idx = iy * GRID + ix;
    let bcMode = uniforms.boundaryMode;
    let topoMode = uniforms.topologyMode;
    let vacValue = select(0.0, 1.0, uniforms.currentFieldType == 0u);

    // Note: gradX/gradY are bound as read_write via separate bind group for output
    // Interior fast path
    if (ix > 0u && ix < GRID_LAST && iy > 0u && iy < GRID_LAST) {
        fieldGradX[idx] = (field[idx + 1u] - field[idx - 1u]) * 0.5;
        fieldGradY[idx] = (field[idx + GRID] - field[idx - GRID]) * 0.5;
        return;
    }

    // Border path
    let iL = nbIndex(i32(ix) - 1, i32(iy), bcMode, topoMode);
    let iR = nbIndex(i32(ix) + 1, i32(iy), bcMode, topoMode);
    let iT = nbIndex(i32(ix), i32(iy) - 1, bcMode, topoMode);
    let iB = nbIndex(i32(ix), i32(iy) + 1, bcMode, topoMode);
    let fL = select(vacValue, field[max(iL, 0)], iL >= 0);
    let fR = select(vacValue, field[max(iR, 0)], iR >= 0);
    let fT = select(vacValue, field[max(iT, 0)], iT >= 0);
    let fB = select(vacValue, field[max(iB, 0)], iB >= 0);
    fieldGradX[idx] = (fR - fL) * 0.5;
    fieldGradY[idx] = (fB - fT) * 0.5;
}
