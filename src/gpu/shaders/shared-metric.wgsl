// ─── Near-zone gravity under Relativity ───
// The resummed Lagrangian (docs/DERIVATIONS.md §4): each body moves as a test body in isotropic
// Reissner–Nordström set by the others' potentials Φ = Σ m K and Ψ = Σ q K, with
//   S = (1 + Φ/2)² − Ψ²/4,   N = 1 − (Φ² − Ψ²)/4,   √A = N/S,   B = S².
// A body's term is −m√(A − Bv²) + qΨ(1 − 1/S) − ½mΦ (the charge's dressing; Coulomb itself is
// Liénard–Wiechert's), and the pairs add EIH's velocity terms m_a m_b vₐᵀM v_b on the kernel,
// M = −(7/2)K·1 + ½(K′/r)·r⊗r. It is EIH with Bažański's mixed terms at 1PN, exact for a test
// body about one hole, and exact for extremal bodies at rest to all orders.
//
// The sim runs it as a Hamiltonian, the Lagrangian's Legendre transform to first order in the
// pairs' terms (the two differ at 2PN):
//   H = Σ h_a(P_a; Φ_a, Ψ_a) − Σ_pairs m_a m_c vₐᵀM v_c,
//   h = m(N/S)G + qΨ(1/S − 1) + ½mΦ,   v = ∂h/∂P = f·w,   f = N/(S³G),   G = √(1 + w²/S²),
// with w = P/m the canonical momentum per mass. Hamilton's equations need no accelerations, so
// the energy and momentum are conserved as the forces are applied; the Lagrangian's
// Euler–Lagrange equations need the sources' accelerations, and replacing them by Newton's (order
// reduction) left the ledger 14% off at a periapsis with M/r = 0.1. The pairs take each body's
// velocity in the metric, the transform's own first order; w's flat reading w/√(1 + w²), the
// other choice at 1PN, reads a body frozen near a horizon (v → 0 as w grows) as moving at nearly
// c, and through the pairs' terms it flung its partners. A body moves at
//   dx/dt = v − (∂v/∂w)·D,   D = Σ_c m_c(αK v_c + βK′/r (r·v_c) r),
// the second term the pairs' share, and since v depends on Φ and Ψ the pairs add to the static
// weights too (pairWeights); its clock runs at dτ/dt = √(A − Bv²). src/metric.js is the CPU copy,
// and tests/metric.test.mjs checks it against a finite difference of H.
//
// potentials.wgsl sums Φ and Ψ before the forces, then D there for the weights, and Φ, Ψ and D at
// the drift's midpoint after the kick, and stores what the others read (Potentials,
// shared-structs.wgsl). Without gravity Φ = Ψ = 0 and D = 0, so S = N = 1 and everything is
// special relativity; without Coulomb Ψ = 0 (a charge has no field to weigh).

// N reaches 0 at Φ = 2 (Ψ = 0), the horizon of isotropic coordinates, where w diverges as v
// freezes; with R = m^⅓ every body heavier than about 2.8 has its horizon outside its radius.
// Below METRIC_FLOOR, N and S continue as τ·exp(x/τ − 1), C¹ and positive, and the weights take
// the chain rule, so H stays exact and conserved and a body that falls that deep slows to a near
// stop instead of passing a singularity. Above it (Φ < 1.9, well inside the photon sphere at
// Φ ≈ 0.54) the metric is exact.
const METRIC_FLOOR: f32 = 0.1;

/** x above the floor, τ·exp(x/τ − 1) below it, and its slope. */
fn softFloor(x: f32) -> vec2<f32> {
    if (x >= METRIC_FLOOR) { return vec2(x, 1.0); }
    let f = METRIC_FLOOR * exp(x / METRIC_FLOOR - 1.0);
    return vec2(f, f / METRIC_FLOOR);
}

/** S, N at Φ, Ψ (floored) and their slopes against the raw values. */
fn metricSNd(phi: f32, psi: f32) -> vec4<f32> {
    let a = 1.0 + 0.5 * phi;
    let s = softFloor(a * a - 0.25 * psi * psi);
    let n = softFloor(1.0 - 0.25 * (phi * phi - psi * psi));
    return vec4(s.x, n.x, s.y, n.y);
}

/** S and N at Φ, Ψ (floored). */
fn metricSN(phi: f32, psi: f32) -> vec2<f32> {
    return metricSNd(phi, psi).xy;
}

/** G = √(1 + w²/S²), the kinetic factor. */
fn metricG(w: vec2<f32>, sn: vec2<f32>) -> f32 {
    return sqrt(1.0 + dot(w, w) / (sn.x * sn.x));
}

/** A test body's coordinate velocity from w = p/m, ∂h/∂p. */
fn metricVel(w: vec2<f32>, sn: vec2<f32>) -> vec2<f32> {
    return w * (sn.y / (sn.x * sn.x * sn.x * metricG(w, sn)));
}

/** A test body's lapse dτ/dt = √(A − Bv²) at v = metricVel(w). */
fn metricLapse(w: vec2<f32>, sn: vec2<f32>) -> f32 {
    return sn.y / (sn.x * metricG(w, sn));
}

/** The lapse √(A − Bv²) at a coordinate velocity v. */
fn lapseAt(v: vec2<f32>, sn: vec2<f32>) -> f32 {
    let a = sn.y / sn.x;
    return sqrt(max(a * a - sn.x * sn.x * dot(v, v), 0.0));
}

/**
 * w at the force's time: the stored w sits half the last substep behind (the kick spans
 * (dt₋ + dt)/2, boris-fused.wgsl), so w + a⁽⁰⁾·dt₋/2 predicts it, which keeps the velocity-
 * dependent forces second order without a second force pass. A prescribed body's w is its
 * curve's, exact now.
 */
fn forceTimeW(p: ParticleState, accel: vec2<f32>, kickDt: f32, dt: f32) -> vec2<f32> {
    let w = vec2(p.velWX, p.velWY);
    if ((p.flags & FLAG_PRESCRIBED) != 0u) { return w; }
    return w + accel * max(kickDt - 0.5 * dt, 0.0);
}

/** The flat reading of w, w/√(1 + w²): a body's velocity where no field acts. */
fn flatVel(w: vec2<f32>) -> vec2<f32> {
    return w * inverseSqrt(1.0 + dot(w, w));
}

/**
 * v = f·w with f = N/(S³G), and f's slopes at fixed w through the floor:
 * (f, ∂f/∂Φ, ∂f/∂Ψ, ∂f/∂(w²)), so ∂v/∂w = f·1 + 2(∂f/∂w²)·w⊗w.
 */
fn velocityFactor(w: vec2<f32>, phi: f32, psi: f32) -> vec4<f32> {
    let snd = metricSNd(phi, psi);
    let S = snd.x;
    let N = snd.y;
    let w2 = dot(w, w);
    let G = sqrt(1.0 + w2 / (S * S));
    let iS3G = 1.0 / (S * S * S * G);
    let f = N * iS3G;
    let fS = f * (-3.0 + w2 / (S * S * G * G)) / S;
    let fPhi = iS3G * snd.w * (-0.5 * phi) + fS * snd.z * (1.0 + 0.5 * phi);
    let fPsi = iS3G * snd.w * (0.5 * psi) - fS * snd.z * (0.5 * psi);
    return vec4(f, fPhi, fPsi, -0.5 * f / (S * S * G * G));
}

/**
 * The pairs' share of a body's static weights (λ, κ): ∂/∂Φ and ∂/∂Ψ of Σ_c m_a m_c vₐᵀM v_c at
 * fixed P, m_a(w·D)·(∂f/∂Φ, ∂f/∂Ψ).
 */
fn pairWeights(m: f32, w: vec2<f32>, phi: f32, psi: f32, D: vec2<f32>) -> vec2<f32> {
    let vf = velocityFactor(w, phi, psi);
    return m * dot(w, D) * vf.yz;
}

/**
 * dx/dt = ∂H/∂P: the velocity in the others' metric less the pairs' share (∂v/∂w)·D, held under
 * c as a guard; ∂v/∂w scales D by N/S³ or less, so the pairs' share stays small where the field
 * is strong.
 */
fn driftVel(w: vec2<f32>, phi: f32, psi: f32, D: vec2<f32>) -> vec2<f32> {
    let vf = velocityFactor(w, phi, psi);
    var v = vf.x * (w - D) - 2.0 * vf.w * dot(w, D) * w;
    let v2 = dot(v, v);
    if (v2 > 0.9998) { v *= 0.9999 * inverseSqrt(v2); }
    return v;
}

/** The drift's velocity: driftVel at its midpoint (potentials.wgsl; boris.wgsl, worldline.wgsl). */
fn driftVelocity(w: vec2<f32>, pot: Potentials) -> vec2<f32> {
    return driftVel(w, pot.phiMid, pot.psiMid, pot.drift);
}

/**
 * (λ, κ) = (−∂h/∂Φ, −∂h/∂Ψ) at fixed p: the weights of the static force
 * Σ_c g3·r·[λ_a m_c + κ_a q_c + λ_c m_a + κ_c q_a]. In empty space (½m, 0), so the sum starts as Newton.
 */
fn metricWeights(m: f32, q: f32, w: vec2<f32>, phi: f32, psi: f32, dressed: bool) -> vec2<f32> {
    let snd = metricSNd(phi, psi);
    let S = snd.x;
    let N = snd.y;
    let w2 = dot(w, w);
    let iS2 = 1.0 / (S * S);
    let G = sqrt(1.0 + w2 * iS2);
    // ∂[(N/S)G]/∂S and /∂N, through the floor
    let fS = -N * iS2 * (1.0 + 2.0 * w2 * iS2) / G * snd.z;
    let fN = G / S * snd.w;
    let fPhi = fN * (-0.5 * phi) + fS * (1.0 + 0.5 * phi);
    let fPsi = fN * (0.5 * psi) - fS * (0.5 * psi);
    var cPhi = 0.0;
    var cPsi = 0.0;
    if (dressed) {
        cPhi = -q * psi * snd.z * (1.0 + 0.5 * phi) * iS2;
        cPsi = q * (1.0 / S - 1.0) + 0.5 * q * psi * psi * snd.z * iS2;
    }
    return vec2(-(m * fPhi + cPhi + 0.5 * m), -(m * fPsi + cPsi));
}

/** A body's energy h less its rest mass. */
fn metricEnergy(m: f32, q: f32, w: vec2<f32>, phi: f32, psi: f32, dressed: bool) -> f32 {
    let sn = metricSN(phi, psi);
    let G = metricG(w, sn);
    // m(N/S)G − m, with the cancellation done by hand: (N/S)G − 1 = (N − S)/S·G + (G − 1)
    let w2s = dot(w, w) / (sn.x * sn.x);
    var e = m * ((sn.y - sn.x) / sn.x * G + w2s / (G + 1.0)) + 0.5 * m * phi;
    if (dressed) { e += q * psi * (1.0 / sn.x - 1.0); }
    return e;
}

/** The flat proper velocity v/√(1 − v²) of a coordinate velocity, as world lines store it. */
fn flatW(v: vec2<f32>) -> vec2<f32> {
    return v * inverseSqrt(max(1.0 - dot(v, v), 1e-6));
}

const PAIR_ALPHA: f32 = -3.5;   // EIH's v_a·v_b coefficient on K
const PAIR_BETA: f32 = 0.5;     // and (n·v_a)(n·v_b)'s on rK′

/**
 * The force on a from the pairs' velocity terms, ∂/∂x_a of m_a m_c vₐᵀM v_c at fixed v (the
 * Hamiltonian's −∂H/∂x): equal and opposite in each pair. ro = x_a − x_c; kr the kernel there.
 */
fn pairPositionForce(ro: vec2<f32>, ua: vec2<f32>, uc: vec2<f32>, mm: f32, kr: vec3<f32>) -> vec2<f32> {
    let P = -kr.y;      // K′/r
    let Pr = kr.z;      // (K′/r)′/r
    let rua = dot(ro, ua);
    let ruc = dot(ro, uc);
    return mm * (PAIR_ALPHA * P * dot(ua, uc) * ro + PAIR_BETA * (Pr * rua * ruc * ro + P * (ua * ruc + uc * rua)));
}

/** c's share of D_a: m_c(αK v_c + βK′/r (ro·v_c) ro), ∂/∂v_a of the pair's term per m_a. */
fn pairD(ro: vec2<f32>, uc: vec2<f32>, mc: f32, kr: vec3<f32>) -> vec2<f32> {
    return mc * (PAIR_ALPHA * kr.x * uc - PAIR_BETA * kr.y * dot(ro, uc) * ro);
}

/** The pair's velocity term m_a m_c vₐᵀM v_c, which the Hamiltonian subtracts. */
fn pairVelocityLagrangian(ro: vec2<f32>, ua: vec2<f32>, uc: vec2<f32>, mm: f32, kr: vec3<f32>) -> f32 {
    return mm * (PAIR_ALPHA * kr.x * dot(ua, uc) - PAIR_BETA * kr.y * dot(ro, ua) * dot(ro, uc));
}

/**
 * Where a near-zone source acts from at the observer's time T, and whether it acts
 * (DERIVATIONS §3): a live source once the light of its creation has reached the observer, a
 * removed one from its death state in uniform motion until the light of its removal has passed.
 * pos and vel are the source's now (a removed one's at its death), tMark its creation or death
 * time, on the world-line clock; distances are physical, light runs at 1 in comoving distance.
 * Returns (source − observer, minimum image; 1 when it acts, else 0).
 */
fn nearSource(obs: vec2<f32>, pos: vec2<f32>, vel: vec2<f32>, tMark: f32, removed: bool, T: f32,
              periodic: bool, domW: f32, domH: f32, topo: u32, scaleA: f32) -> vec3<f32> {
    let elapsed = T - tMark;
    var at = pos;
    if (removed) { at = pos + vel * (elapsed * scaleA); }
    var d = at - obs;
    if (periodic) { d = fullMinImageP(obs.x, obs.y, at.x, at.y, domW, domH, topo); }
    var acts = true;
    if (removed) {
        // The light of the removal, from where it happened
        var e = pos - obs;
        if (periodic) { e = fullMinImageP(obs.x, obs.y, pos.x, pos.y, domW, domH, topo); }
        acts = elapsed < length(e) / scaleA;
    } else if (elapsed * scaleA < 2.0 * (domW + domH)) {
        // The light of the creation, from where uniform motion back puts it
        let born = pos - vel * (elapsed * scaleA);
        var e = born - obs;
        if (periodic) { e = fullMinImageP(obs.x, obs.y, born.x, born.y, domW, domH, topo); }
        acts = elapsed >= length(e) / scaleA;
    }
    return vec3(d, select(0.0, 1.0, acts));
}
