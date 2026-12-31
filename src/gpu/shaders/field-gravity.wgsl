// ─── Grid Gravity: the fields in the bodies' metric, and the bodies pulled by the fields ───
// One gravity grid serves both fields, through one energy (docs/DERIVATIONS.md §7). A cell holds
//   h = ½e^{4Φ}π² + ½|∇φ|² + e^{−2Φ}V,  π = e^{−4Φ}φ̇,
// the field's energy in ds² = −e^{2Φ}dt² + e^{−2Φ}d𝐱², where Φ is the bodies' potential: their rest
// mass deposited on the grid (field-deposit.wgsl depositMass) and convolved with the sheet kernel
// G(r) = −1/√(r² + ℓ²) by FFT (field-fft.wgsl). Both directions are derivatives of Σ h·dA:
//   the field's motion in Φ (field-evolve.wgsl), and rescaleFieldDot when the bodies move Φ;
//   the bodies' pull, −m∇Φ_F at each body (field-particle-grav.wgsl), with Φ_F = G * σ and
//   σ = ∂h/∂Φ at fixed π = 2e^{−4Φ}φ̇² − 2e^{−2Φ}V, the field's active mass (ρ + 3p in the weak
//   field: a static wall's is −ρ, so walls push bodies away), and Φ_F at a body its share of the
//   Higgs's ∂E/∂m.
// The field doesn't gravitate on itself: in the cosmos its potential reaches ±0.5, where the
// linear coupling's kinetic factor 1 − 4Φ changes sign, and the exact one is an implicit equation.
// Body–body gravity stays in the force shaders, so Φ is never a force on a body.
//
// The convolution is circular, so it solves on the torus, where the mean density has no potential
// (the Jeans swindle): Ĝ drops k = 0. Under expansion the kernel is comoving (ℓ = a·ℓ_c), so
// G_phys = G_comoving/a: Ĝ is built for the comoving grid and the unpacks scale by 1/a, and the
// fields' source is the slab's, a times the grid's.

@group(0) @binding(0) var<uniform> uniforms: FieldUniforms;
@group(0) @binding(1) var<storage, read_write> fftComplex: array<f32>;   // interleaved re/im
@group(0) @binding(2) var<storage, read_write> phiF: array<f32>;         // the fields' pull on bodies
@group(0) @binding(3) var<storage, read_write> metricPhi: array<f32>;    // Φ, the bodies'
@group(0) @binding(4) var<storage, read_write> metricPhiPrev: array<f32>; // Φ at the last field step
@group(0) @binding(5) var<storage, read_write> massGrid: array<f32>;

// Group 1: one field's state, and the other field for the portal (packFieldSource, rescaleFieldDot)
@group(1) @binding(0) var<storage, read_write> field: array<f32>;
@group(1) @binding(1) var<storage, read_write> fieldDot: array<f32>;
@group(1) @binding(2) var<storage, read_write> otherField: array<f32>;

fn clampedPhi(v: f32) -> f32 { return clamp(v, -METRIC_PHI_CLAMP, METRIC_PHI_CLAMP); }

// ─── The fields' active mass → FFT input ───
// σ·dA into the real part, σ = 2e^{−4Φ}φ̇² − 2e^{−2Φ}V with V the kick's (the Higgs's quench
// included, shifted so V(1) = 0 once it completes) and the portal ½λφ²χ², counted with the Higgs.
// The first active field sets the buffer; the second adds to it (gravAccumulate).
@compute @workgroup_size(8, 8)
fn packFieldSource(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    let idx = gid.y * GRID + gid.x;

    let e2 = exp(-2.0 * clampedPhi(metricPhi[idx]));
    let fd = fieldDot[idx];
    let f = field[idx];
    var V: f32;
    if (uniforms.currentFieldType == 0u) {
        let muSq = 0.5 * uniforms.higgsMass * uniforms.higgsMass;
        V = muSq * (-0.5 * uniforms.higgsQuench * f * f + 0.25 * f * f * f * f) + 0.25 * muSq;
        if (uniforms.dilatonEnabled != 0u) {
            let a = otherField[idx];
            V += 0.5 * HIGGS_DILATON_COUPLING * f * f * a * a;
        }
    } else {
        V = 0.5 * uniforms.dilatonMass * uniforms.dilatonMass * f * f;
    }
    let sigma = 2.0 * e2 * (e2 * fd * fd - V);

    let val = sigma * uniforms.cellW * uniforms.cellH * uniforms.scaleA;
    if (uniforms.gravAccumulate != 0u) {
        fftComplex[2u * idx] += val;
    } else {
        fftComplex[2u * idx] = val;
    }
    fftComplex[2u * idx + 1u] = 0.0;
}

// ─── The bodies moved Φ: φ̇ = e^{4Φ}π at fixed π ───
@compute @workgroup_size(8, 8)
fn rescaleFieldDot(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    let idx = gid.y * GRID + gid.x;
    fieldDot[idx] *= exp(4.0 * (clampedPhi(metricPhi[idx]) - clampedPhi(metricPhiPrev[idx])));
}

// ─── Particle mass → FFT input ───
@compute @workgroup_size(8, 8)
fn packMass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    let idx = gid.y * GRID + gid.x;
    fftComplex[2u * idx] = massGrid[idx];
    fftComplex[2u * idx + 1u] = 0.0;
}

// ─── FFT output → Φ, the bodies' potential the fields evolve in ───
@compute @workgroup_size(8, 8)
fn unpackMetric(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    let idx = gid.y * GRID + gid.x;
    metricPhi[idx] = fftComplex[2u * idx] * uniforms.invScaleA;
}

// ─── FFT output → Φ_F, the fields' potential the bodies feel ───
@compute @workgroup_size(8, 8)
fn unpackPhiF(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= GRID || gid.y >= GRID) { return; }
    let idx = gid.y * GRID + gid.x;
    phiF[idx] = fftComplex[2u * idx] * uniforms.invScaleA;
}
