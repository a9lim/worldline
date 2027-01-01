// ─── Near-zone gravity under Relativity ───
// The resummed Lagrangian (docs/DERIVATIONS.md §4): each body moves as a test body in isotropic
// Reissner–Nordström set by the others' potentials Φ = Σ m K and Ψ = Σ q K (with Yukawa, Φ = Σ M K
// on the masses it dresses, M = m F(Y), and F dresses the body's own inertia: src/near.js), with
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

/**
 * G = √(F² + w²/S²), the kinetic factor, F the inertia's dressing by Yukawa (M = mF,
 * yukawaDressF; 1 undressed): h's ε/m with ε = √(M² + P²/S²).
 */
fn metricGF(w: vec2<f32>, sn: vec2<f32>, F: f32) -> f32 {
    return sqrt(F * F + dot(w, w) / (sn.x * sn.x));
}

fn metricG(w: vec2<f32>, sn: vec2<f32>) -> f32 {
    return metricGF(w, sn, 1.0);
}

/** A test body's coordinate velocity from w = p/m, ∂h/∂p, its inertia dressed by F. */
fn metricVelF(w: vec2<f32>, sn: vec2<f32>, F: f32) -> vec2<f32> {
    return w * (sn.y / (sn.x * sn.x * sn.x * metricGF(w, sn, F)));
}

fn metricVel(w: vec2<f32>, sn: vec2<f32>) -> vec2<f32> {
    return metricVelF(w, sn, 1.0);
}

/** The dressing F a body's potentials hold for Yukawa at the force's time (1 without it). */
fn potDressF(pot: Potentials) -> f32 {
    return yukawaDressF(pot.yukY).x;
}

/** Gravity's charge per mass, F(Y + ½Z) (F(Y) without gravity, where Z is 0). */
fn potGravF(pot: Potentials) -> f32 {
    return yukawaDressF(pot.yukY + 0.5 * pot.yukZ).x;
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
 * v = f·w with f = N/(S³G) (G at the dressing F, metricGF), and f's slopes at fixed w through the floor:
 * (f, ∂f/∂Φ, ∂f/∂Ψ, ∂f/∂(w²)), so ∂v/∂w = f·1 + 2(∂f/∂w²)·w⊗w.
 */
fn velocityFactor(w: vec2<f32>, phi: f32, psi: f32, F: f32) -> vec4<f32> {
    let snd = metricSNd(phi, psi);
    let S = snd.x;
    let N = snd.y;
    let w2 = dot(w, w);
    let G = sqrt(F * F + w2 / (S * S));
    let iS3G = 1.0 / (S * S * S * G);
    let f = N * iS3G;
    let fS = f * (-3.0 + w2 / (S * S * G * G)) / S;
    let fPhi = iS3G * snd.w * (-0.5 * phi) + fS * snd.z * (1.0 + 0.5 * phi);
    let fPsi = iS3G * snd.w * (0.5 * psi) - fS * snd.z * (0.5 * psi);
    return vec4(f, fPhi, fPsi, -0.5 * f / (S * S * G * G));
}

/**
 * The pairs' share of a body's static weights (λ, κ): ∂/∂Φ and ∂/∂Ψ of the pairs' velocity terms
 * at fixed P, m_a(w·D)·(∂f/∂Φ, ∂f/∂Ψ), D = 𝒟/m every velocity term's (gravity's F D^G and Yukawa's
 * G D^Y), at the dressing F.
 */
fn pairWeights(m: f32, w: vec2<f32>, phi: f32, psi: f32, D: vec2<f32>, F: f32) -> vec2<f32> {
    let vf = velocityFactor(w, phi, psi, F);
    return m * dot(w, D) * vf.yz;
}

/**
 * dx/dt = ∂H/∂P: the velocity in the others' metric less the pairs' share (∂v/∂w)·D, held under
 * c as a guard; ∂v/∂w scales D by N/S³ or less, so the pairs' share stays small where the field
 * is strong. D is per unit of the body's mass (𝒟/m): gravity's, or Yukawa's G·D^Y, at the
 * dressing F.
 */
fn driftVel(w: vec2<f32>, phi: f32, psi: f32, D: vec2<f32>, F: f32) -> vec2<f32> {
    let vf = velocityFactor(w, phi, psi, F);
    var v = vf.x * (w - D) - 2.0 * vf.w * dot(w, D) * w;
    let v2 = dot(v, v);
    if (v2 > 0.9998) { v *= 0.9999 * inverseSqrt(v2); }
    return v;
}

/** The drift's velocity: driftVel at its midpoint (potentials.wgsl; boris.wgsl, worldline.wgsl). */
fn driftVelocity(w: vec2<f32>, pot: Potentials) -> vec2<f32> {
    return driftVel(w, pot.phiMid, pot.psiMid, pot.drift, yukawaDressF(pot.yukYMid).x);
}

/**
 * (λ, κ) = (−∂h/∂Φ, −∂h/∂Ψ) at fixed p, h = m[(N/S)G − F + 1 + ½FΦ] + δ(N/S − 1 + ½Φ) + qΨ(1/S − 1)
 * with G = √(F² + w²/S²) and δ = M^g − M, gravity's charge beyond the inertia: the weights of the
 * static force Σ_c g3·r·[λ_a M^g_c + κ_a q_c + λ_c M^g_a + κ_c q_a]. In empty space (½M^g, 0), so the
 * sum starts as Newton between gravity's charges.
 */
fn metricWeights(m: f32, q: f32, w: vec2<f32>, phi: f32, psi: f32, dressed: bool, F: f32, delta: f32) -> vec2<f32> {
    let snd = metricSNd(phi, psi);
    let S = snd.x;
    let N = snd.y;
    let w2 = dot(w, w);
    let iS2 = 1.0 / (S * S);
    let G = sqrt(F * F + w2 * iS2);
    // ∂[(N/S)G]/∂S and /∂N, through the floor
    let fS = -N * iS2 * (F * F + 2.0 * w2 * iS2) / G * snd.z;
    let fN = G / S * snd.w;
    let fPhi = fN * (-0.5 * phi) + fS * (1.0 + 0.5 * phi);
    let fPsi = fN * (0.5 * psi) - fS * (0.5 * psi);
    var cPhi = 0.0;
    var cPsi = 0.0;
    if (dressed) {
        cPhi = -q * psi * snd.z * (1.0 + 0.5 * phi) * iS2;
        cPsi = q * (1.0 / S - 1.0) + 0.5 * q * psi * psi * snd.z * iS2;
    }
    // δ(N/S − 1 + ½Φ)'s: d(N/S)/dΦ and /dΨ through the floor
    let rPhi = (snd.w * (-0.5 * phi) - N / S * snd.z * (1.0 + 0.5 * phi)) / S;
    let rPsi = (snd.w * (0.5 * psi) + N / S * snd.z * (0.5 * psi)) / S;
    return vec2(-(m * fPhi + cPhi + 0.5 * m * F + delta * (rPhi + 0.5)), -(m * fPsi + cPsi + delta * rPsi));
}

/** A body's energy h less its rest mass, at the dressing F and gravity's excess δ (metricWeights' h). */
fn metricEnergy(m: f32, q: f32, w: vec2<f32>, phi: f32, psi: f32, dressed: bool, F: f32, delta: f32) -> f32 {
    let sn = metricSN(phi, psi);
    let G = metricGF(w, sn, F);
    // m[(N/S)G − F], with the cancellation done by hand: (N − S)/S·G + (G − F), G − F = (w²/S²)/(G + F)
    let w2s = dot(w, w) / (sn.x * sn.x);
    var e = m * ((sn.y - sn.x) / sn.x * G + w2s / (G + F)) + 0.5 * m * F * phi
          + delta * ((sn.y - sn.x) / sn.x + 0.5 * phi);
    if (dressed) { e += q * psi * (1.0 / sn.x - 1.0); }
    return e;
}

/** softFloor's value and first two slopes. */
fn softFloor2(x: f32) -> vec3<f32> {
    if (x >= METRIC_FLOOR) { return vec3(x, 1.0, 0.0); }
    let f = METRIC_FLOOR * exp(x / METRIC_FLOOR - 1.0);
    return vec3(f, f / METRIC_FLOOR, f / (METRIC_FLOOR * METRIC_FLOOR));
}

/**
 * The shared well (src/metric.js wellCoefficients, DERIVATIONS §4). Two bodies sharing a
 * background Φ̄, Ψ̄ (everyone else's potential at the pair) interact through h's expansion with
 * coefficient q_a q_b − (m_b λ̄_a + q_b κ̄_a + m_a λ̄_b + q_a κ̄_b), which for neutral bodies is
 * 1 − 2/(1 + Φ̄/2)²: GR's through 1PN, but repulsive past Φ̄ ≈ 0.83, so bodies deep in a common
 * well pushed apart and dense crowds expanded from rest. Inside a static shell GR's pair is a
 * flat one seen through the interior's lapse and scale, (N/S²)(q_a q_b − m_a m_b), attractive to
 * the horizon, and each pair's χK closes the difference:
 *   χ = m_a m_b A + q_a q_b B + (m_a q_b + q_a m_b) C,
 * zero with zero slope in empty space (A ≈ −¾Φ̄²), so 1PN and every two-body case are unchanged,
 * and zero for extremal bodies, so Majumdar–Papapetrou still holds.
 * Returns (A, B, C) and their slopes against Φ̄ and Ψ̄, through the floor, as columns.
 */
struct WellCoefficients {
    value: vec3<f32>,
    dPhi: vec3<f32>,
    dPsi: vec3<f32>,
};

fn wellCoefficients(phi: f32, psi: f32, dressed: bool) -> WellCoefficients {
    let a = 1.0 + 0.5 * phi;
    let Sf = softFloor2(a * a - 0.25 * psi * psi);
    let Nf = softFloor2(1.0 - 0.25 * (phi * phi - psi * psi));
    let S = Sf.x;
    let N = Nf.x;
    // The raw slopes (P for Φ, Q for Ψ), then the floored ones by the chain rule
    let sP = a;
    let sQ = -0.5 * psi;
    let nP = -0.5 * phi;
    let nQ = 0.5 * psi;
    let SP = Sf.y * sP;
    let SQ = Sf.y * sQ;
    let NP = Nf.y * nP;
    let NQ = Nf.y * nQ;
    let SPP = Sf.z * sP * sP + 0.5 * Sf.y;
    let SPQ = Sf.z * sP * sQ;
    let SQQ = Sf.z * sQ * sQ - 0.5 * Sf.y;
    let NPP = Nf.z * nP * nP - 0.5 * Nf.y;
    let NPQ = Nf.z * nP * nQ;
    let NQQ = Nf.z * nQ * nQ + 0.5 * Nf.y;
    // u = N/S, s = 1/S, p = N/S²
    let s = 1.0 / S;
    let u = N * s;
    let uP = (NP - u * SP) * s;
    let uQ = (NQ - u * SQ) * s;
    let uPP = (NPP - 2.0 * uP * SP - u * SPP) * s;
    let uPQ = (NPQ - uP * SQ - uQ * SP - u * SPQ) * s;
    let uQQ = (NQQ - 2.0 * uQ * SQ - u * SQQ) * s;
    let s2 = s * s;
    let s3 = s2 * s;
    let sP1 = -s2 * SP;
    let sQ1 = -s2 * SQ;
    let sPP = -s2 * SPP + 2.0 * s3 * SP * SP;
    let sPQ = -s2 * SPQ + 2.0 * s3 * SP * SQ;
    let sQQ = -s2 * SQQ + 2.0 * s3 * SQ * SQ;
    let p = N * s2;
    let pP = NP * s2 + 2.0 * N * s * sP1;
    let pQ = NQ * s2 + 2.0 * N * s * sQ1;
    var c: WellCoefficients;
    c.value = vec3(-2.0 * uP - 1.0 - p, 0.0, 0.0);
    c.dPhi = vec3(-2.0 * uPP - pP, 0.0, 0.0);
    c.dPsi = vec3(-2.0 * uPQ - pQ, 0.0, 0.0);
    if (dressed) {
        c.value.y = p + 1.0 - 2.0 * s - 2.0 * psi * sQ1;
        c.dPhi.y = pP - 2.0 * sP1 - 2.0 * psi * sPQ;
        c.dPsi.y = pQ - 4.0 * sQ1 - 2.0 * psi * sQQ;
        c.value.z = -psi * sP1 - uQ;
        c.dPhi.z = -psi * sPP - uPQ;
        c.dPsi.z = -sP1 - psi * sPQ - uQQ;
    }
    return c;
}

/**
 * (χ, ∂χ/∂Φ̄, ∂χ/∂Ψ̄) for the pair: masses and charges (ma, qa, mb, qb), each body's potentials
 * (Φ, Ψ) and the pair's kernel K, whose background is Φ̄ = ½[(Φ_a − m_b K) + (Φ_b − m_a K)].
 */
fn wellChi(ma: f32, qa: f32, mb: f32, qb: f32, pa: vec2<f32>, pb: vec2<f32>, K: f32, dressed: bool) -> vec3<f32> {
    return wellChiBar(ma, qa, mb, qb, pa, pb, K, mb, qb, dressed);
}

/**
 * wellChi with b's share of a's potentials taken from (mbBar, qbBar) apart from its mass and
 * charge. A tree node (near-tree.wgsl) is many sources b, each of which takes only its own
 * share m_b K out of Φ_a, so a node passes its total mass and charge for χ's weights and the
 * mean body's for the background, and its sources' mass-weighted mean Φ and Ψ for pb.
 */
fn wellChiBar(ma: f32, qa: f32, mb: f32, qb: f32, pa: vec2<f32>, pb: vec2<f32>, K: f32,
              mbBar: f32, qbBar: f32, dressed: bool) -> vec3<f32> {
    return wellChiMass(ma, qa, mb, qb, pa, pb, K, mbBar, qbBar, dressed).xyz;
}

/**
 * wellChiBar and, in w, χ's own mass factor ∂χ/∂m_a = m_b A + q_b C at the background, for the
 * Higgs's ∂E/∂m (pair-force.wgsl). The background holds still as m_a moves: Φ_b − m_a K doesn't
 * depend on it. Linear in (mb, qb), so a node's totals give its sources' sum.
 */
fn wellChiMass(ma: f32, qa: f32, mb: f32, qb: f32, pa: vec2<f32>, pb: vec2<f32>, K: f32,
               mbBar: f32, qbBar: f32, dressed: bool) -> vec4<f32> {
    let phiBar = 0.5 * (pa.x + pb.x - (ma + mbBar) * K);
    let psiBar = select(0.0, 0.5 * (pa.y + pb.y - (qa + qbBar) * K), dressed);
    let c = wellCoefficients(phiBar, psiBar, dressed);
    let k = vec3(ma * mb, qa * qb, ma * qb + qa * mb);
    return vec4(dot(k, c.value), dot(k, c.dPhi), dot(k, c.dPsi), mb * c.value.x + qb * c.value.z);
}

/**
 * The shared well's force coefficient on g3·r beyond the weights: χK's own gradient and the
 * pair's share of its background's, −χ + ½K((m_a + m_c)χ_Φ + (q_a + q_c)χ_Ψ). The rest of the
 * background's gradient, through every other pair's Φ̄, rides on the weights as λ − ξ and κ − η,
 * ξ_a = ½Σ_b K_ab χ_Φ,ab and η_a = ½Σ_b K_ab χ_Ψ,ab (potentials.wgsl's weights entry). For a
 * tree node (mc, qc) are its mean body's, as in wellChiBar: Σ_c m_c χ_Φ,ac is m_a c′Σ m_c²,
 * which the node's M m̄ gives exactly when its bodies are alike.
 */
fn wellPairCoefficient(ma: f32, qa: f32, mc: f32, qc: f32, chi: vec3<f32>, K: f32) -> f32 {
    return -chi.x + 0.5 * K * ((ma + mc) * chi.y + (qa + qc) * chi.z);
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
