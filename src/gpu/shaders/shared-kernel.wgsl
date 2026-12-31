// ─── The compact kernel ───
// Every pair law's 1/r, softened inside contact: the potential of GADGET's cubic-spline density
// (Springel, Yoshida and White 2001, astro-ph/0003162) with full support h. A pair's h is the sum
// of the two bodies' radii, so the kernel is exactly 1/r from contact outward and finite inside
// (K(0) = 2.8/h). One kernel stands behind every term, so each force is the gradient of the
// energy the ledger books (docs/DERIVATIONS.md §2). src/kernel.js is the CPU copy; the two
// agree term for term.
//
// With u = r/h, kernel(r, h) returns
//   x: K          the potential,             1/r   outside
//   y: g3 = −K′/r a radial force's coefficient on r = source − observer, 1/r³ outside
//   z: g5 = −g3′/r its rate of change, for jerks and dipole forces,       3/r⁵ outside
// K is C³ across both joints, so the forces are C² and g5 is C¹.

fn kernel(r: f32, h: f32) -> vec3<f32> {
    if (r >= h || h <= 0.0) {
        let ir = 1.0 / max(r, 1e-30);
        let ir2 = ir * ir;
        return vec3(ir, ir * ir2, 3.0 * ir * ir2 * ir2);
    }
    let ih = 1.0 / h;
    let ih2 = ih * ih;
    let u = r * ih;
    let u2 = u * u;
    let u3 = u2 * u;
    var K: f32;
    var G3: f32;
    var G5: f32;
    if (u < 0.5) {
        K = 2.8 - (16.0 / 3.0) * u2 + u2 * u2 * (9.6 - 6.4 * u);
        G3 = 32.0 / 3.0 - 38.4 * u2 + 32.0 * u3;
        G5 = 76.8 - 96.0 * u;
    } else {
        let iu = 1.0 / u;
        let iu3 = iu * iu * iu;
        K = 3.2 - iu / 15.0 - (32.0 / 3.0) * u2 + 16.0 * u3 - 9.6 * u2 * u2 + (32.0 / 15.0) * u2 * u3;
        G3 = 64.0 / 3.0 - 48.0 * u + 38.4 * u2 - (32.0 / 3.0) * u3 - iu3 / 15.0;
        G5 = 32.0 * u - 76.8 + 48.0 * iu - 0.2 * iu3 * iu * iu;
    }
    return vec3(K * ih, G3 * ih * ih2, G5 * ih2 * ih2 * ih);
}

// −g5′/r, 15/r⁷ outside, for a dipole force's jerk. It grows as 1/r at the centre, where it
// multiplies (r·v)·r, so the jerk stays finite; r = 0 gives 0.
fn kernelG7(r: f32, h: f32) -> f32 {
    if (r >= h || h <= 0.0) {
        let ir = 1.0 / max(r, 1e-30);
        let ir2 = ir * ir;
        return 15.0 * ir * ir2 * ir2 * ir2;
    }
    let u = r / h;
    let ih2 = 1.0 / (h * h);
    let s = ih2 * ih2 * ih2 / h;
    if (u < 0.5) { return select(0.0, 96.0 / u, u > 1e-6) * s; }
    let iu = 1.0 / u;
    let iu3 = iu * iu * iu;
    return (-32.0 * iu + 48.0 * iu3 - iu3 * iu3 * iu) * s;
}

// The density's enclosed fraction −r²K′ = r³g3: 0 at the centre, 1 from contact outward. It
// softens Liénard–Wiechert, evaluated at the rest-frame distance u·R.
fn kernelEnclosed(r: f32, h: f32) -> f32 {
    if (r >= h || h <= 0.0) { return 1.0; }
    let u = r / h;
    let u3 = u * u * u;
    if (u < 0.5) { return u3 * (32.0 / 3.0 - 38.4 * u * u + 32.0 * u3); }
    return u3 * (64.0 / 3.0 - 48.0 * u + 38.4 * u * u - (32.0 / 3.0) * u3) - 1.0 / 15.0;
}

// Yukawa on the same kernel: K_Y = K·e^{−μρ} with ρ = 1/K, which is r outside contact, so it is
// e^{−μr}/r there; inside, ρ is flat at the centre, which keeps the force smooth through it.
// Returns (K_Y, g3_Y, g5_Y) from kernel()'s k.
fn kernelYukawa(k: vec3<f32>, mu: f32) -> vec3<f32> {
    let rho = 1.0 / k.x;
    let muRho = mu * rho;
    let e = select(0.0, exp(-muRho), muRho < 80.0);
    let g3 = k.y * (1.0 + muRho) * e;
    let g5 = k.z * (1.0 + muRho) * e + mu * mu * rho * rho * rho * k.y * k.y * e;
    return vec3(k.x * e, g3, g5);
}

// ── Yukawa's dressing under Relativity (docs/DERIVATIONS.md §9; src/yukawa.js, its CPU copy) ──
// A body in Y = g Σ m_b K_Y carries inertia M = m F(Y) and velocity charge ν = m G(Yv), with
// Yv = g Σ m_b (1 + μ̄ρ)K_Y ≥ Y the gate that bounds both directions of the pairs' velocity coupling.

// [F, F′]: Chen–Tu–Wang's test body 1 − Y up to Y = ½, then ¼/Y (C¹)
fn yukawaDressF(Y: f32) -> vec2<f32> {
    if (Y <= 0.5) { return vec2(1.0 - Y, -1.0); }
    return vec2(0.25 / Y, -0.25 / (Y * Y));
}

// [G, G′]: 1 up to Yv = ½, then 1/(1 + 4(Yv − ½)²)² (C¹)
fn yukawaDressG(Yv: f32) -> vec2<f32> {
    let d = max(Yv - 0.5, 0.0);
    let q = 1.0 + 4.0 * d * d;
    return vec2(1.0 / (q * q), -16.0 * d / (q * q * q));
}

// The gate's kernel (1 + μρ)K_Y = (K + μ)e^{−μρ} and its slope against K, e(1 + μρ + μ²ρ²), at ρ = 1/K
fn yukawaGate(K: f32, mu: f32) -> vec2<f32> {
    let x = mu / K;
    let e = select(0.0, exp(-x), x < 80.0);
    return vec2((K + mu) * e, e * (1.0 + x + x * x));
}

// Yukawa's range under the Higgs: m_π² ∝ the quark masses (Gell-Mann–Oakes–Renner), which scale
// as the body's mass does, so μ = μ₀√(m/baseMass); a pair takes its two bodies' mean (docs/MODEL.md,
// Scalar fields). Without the Higgs every body has μ₀.
fn yukawaMuOf(m: f32, baseMass: f32, mu0: f32, higgsOn: bool) -> f32 {
    if (!higgsOn || baseMass <= EPSILON) { return mu0; }
    return mu0 * sqrt(max(m / baseMass, 0.0));
}

// ∂K/∂h at r, from kernel(r, h)'s k: −(K − r²g3)/h, zero from contact outward. A pair's energy
// inside contact moves with the bodies' radii, so with the mass under the Higgs.
fn kernelDh(r: f32, h: f32, k: vec3<f32>) -> f32 {
    if (r >= h || h <= 0.0) { return 0.0; }
    return -(k.x - r * r * k.y) / h;
}

// ∂g3/∂h at r, −(3g3 − r²g5)/h, zero from contact outward: the dipoles' and the velocity terms'
// share of a pair's energy moving with the radii (src/kernel.js kernelDh's second)
fn kernelG3Dh(r: f32, h: f32, k: vec3<f32>) -> f32 {
    if (r >= h || h <= 0.0) { return 0.0; }
    return -(3.0 * k.y - r * r * k.z) / h;
}

// A body's half of a pair's h: its radius ∛m, or a hole's Kerr–Newman horizon (cache-derived.wgsl;
// super-extremal inputs clamp to M). A tree node takes the radius of its total mass.
fn kernelRadius(m: f32, charge: f32, angMomentum: f32, bhOn: bool) -> f32 {
    if (!bhOn) { return pow(max(m, 0.0), 1.0 / 3.0); }
    if (m <= EPSILON) { return 0.0; }
    let a = abs(angMomentum) / m;
    let disc = m * m - a * a - charge * charge;
    return select(m, m + sqrt(max(0.0, disc)), disc >= 0.0);
}

// kernelRadius's dR/dm at fixed spin and charge: R/3m for ∛m; for a horizon, a = J/m makes it
// 1 + (m + a²/m)/√disc, and 1 where it clamps to M.
fn kernelRadiusSlope(m: f32, charge: f32, angMomentum: f32, bhOn: bool) -> f32 {
    if (m <= EPSILON) { return 0.0; }
    if (!bhOn) { return pow(m, 1.0 / 3.0) / (3.0 * m); }
    let a = abs(angMomentum) / m;
    let disc = m * m - a * a - charge * charge;
    if (disc <= EPSILON) { return 1.0; }
    return 1.0 + (m + a * a / m) / sqrt(disc);
}
