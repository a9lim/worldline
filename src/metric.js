// Near-zone gravity under Relativity (docs/DERIVATIONS.md §4), the CPU copy of shared-metric.wgsl
// (the two agree term for term). Each body moves as a test body in isotropic Reissner–Nordström
// set by the others' potentials Φ = Σ m K and Ψ = Σ q K:
//   S = (1 + Φ/2)² − Ψ²/4,   N = 1 − (Φ² − Ψ²)/4,   √A = N/S,   B = S².
// A body's term in the Lagrangian is −m√(A − Bv²) + qΨ(1 − 1/S) − ½mΦ: the kinetics in the
// others' field, the field's dressing of the charge (Coulomb itself is Liénard–Wiechert's), and
// the correction that keeps each pair from counting twice at Newton's order. The pairs add EIH's
// velocity terms on the kernel, m_a m_b vₐᵀM v_b with M = −(7/2)K·1 + ½(K′/r)·r⊗r. The sim runs
// it as a Hamiltonian (pairPositionForce, below), with w = P/m canonical:
//   h = m(N/S)G + qΨ(1/S − 1) + ½mΦ,   v = ∂h/∂p = (N/S³)·w/G,   G = √(1 + w²/S²),
// a test body's lapse dτ/dt = √(A − Bv²) = N/(S·G), and the pairs' terms at those v.
//
// N reaches 0 at Φ = 2 (Ψ = 0), the horizon of isotropic coordinates, where w diverges as v
// freezes; with R = m^⅓ every body heavier than about 2.8 has its horizon outside its radius.
// Below 0.1, N and S continue as 0.1·exp(x/0.1 − 1), C¹ and positive (softFloor), and the weights
// take the chain rule, so H stays exact and conserved and a body that falls that deep slows to
// a near stop instead of passing a singularity. Above it, past Φ = 1.9 and so well inside the
// photon sphere (Φ ≈ 0.54), the metric is exact.
import { kernel, kernelDh, bodyRadius } from './kernel.js';
import { INERTIA_K, MAG_MOMENT_K } from './config.js';

export const METRIC_FLOOR = 0.1;

/** x above the floor τ, τ·exp(x/τ − 1) below it: C¹ and positive. Returns [value, d/dx]. */
export function softFloor(x, tau = METRIC_FLOOR) {
    if (x >= tau) return [x, 1];
    const f = tau * Math.exp(x / tau - 1);
    return [f, f / tau];
}

/** S and N at potentials Φ, Ψ (floored), with their slopes against the raw values. */
export function bodyMetric(phi, psi) {
    const [S, dS] = softFloor((1 + phi / 2) ** 2 - psi * psi / 4);
    const [N, dN] = softFloor(1 - (phi * phi - psi * psi) / 4);
    return { S, N, dS, dN };
}

/** A test body's coordinate velocity from w = p/m, ∂h/∂p. */
export function metricVel(w, phi, psi) {
    const { S, N } = bodyMetric(phi, psi);
    const G = Math.sqrt(1 + (w[0] * w[0] + w[1] * w[1]) / (S * S));
    const f = N / (S * S * S * G);
    return [w[0] * f, w[1] * f];
}

/** w = p/m from a test body's coordinate velocity: B v/√(A − Bv²). */
export function metricW(v, phi, psi) {
    const { S, N } = bodyMetric(phi, psi);
    const A = (N / S) ** 2, B = S * S, v2 = v[0] * v[0] + v[1] * v[1];
    const f = B / Math.sqrt(A - B * v2);
    return [v[0] * f, v[1] * f];
}

/** A test body's lapse dτ/dt = N/(S·G). */
export function metricLapse(w, phi, psi) {
    const { S, N } = bodyMetric(phi, psi);
    return N / (S * Math.sqrt(1 + (w[0] * w[0] + w[1] * w[1]) / (S * S)));
}

/** A body's energy h (rest mass included); `dressed` puts in the charge's dressing (Coulomb on). */
export function bodyEnergy(m, q, w, phi, psi, dressed = true) {
    const { S, N } = bodyMetric(phi, psi);
    const G = Math.sqrt(1 + (w[0] * w[0] + w[1] * w[1]) / (S * S));
    return m * (N / S) * G + (dressed ? q * psi * (1 / S - 1) : 0) + 0.5 * m * phi;
}

/**
 * [λ, κ] = [−∂h/∂Φ, −∂h/∂Ψ] at fixed p, which equal ∂ℓ/∂Φ and ∂ℓ/∂Ψ at fixed v: the weights of
 * the body's static force, Σ_c g3·r·[λ_a m_c + κ_a q_c + λ_c m_a + κ_c q_a]. Both are ½m and 0
 * in empty space, so the sum starts as Newton.
 */
export function lambdaKappa(m, q, w, phi, psi, dressed = true) {
    const { S, N, dS, dN } = bodyMetric(phi, psi);
    const w2 = w[0] * w[0] + w[1] * w[1], G = Math.sqrt(1 + w2 / (S * S));
    const fS = -(N / (S * S)) * (1 + 2 * w2 / (S * S)) / G * dS;   // ∂[(N/S)G]/∂S, through the floor
    const fN = G / S * dN;                                          // ∂[(N/S)G]/∂N
    const fPhi = fN * (-phi / 2) + fS * (1 + phi / 2);
    const fPsi = fN * (psi / 2) + fS * (-psi / 2);
    const cPhi = dressed ? -q * psi * dS * (1 + phi / 2) / (S * S) : 0;
    const cPsi = dressed ? q * (1 / S - 1) + q * psi * psi * dS / (2 * S * S) : 0;
    return [-(m * fPhi + cPhi + 0.5 * m), -(m * fPsi + cPsi)];
}

export const PAIR_ALPHA = -3.5;   // EIH's v_a·v_b coefficient
export const PAIR_BETA = 0.5;     // and (n·v_a)(n·v_b)'s, on rK′

/** The flat reading of w, w/√(1 + w²): a body's velocity where no field acts. */
export function flatVel(w) {
    const g = Math.sqrt(1 + w[0] * w[0] + w[1] * w[1]);
    return [w[0] / g, w[1] / g];
}

/** The pair's velocity Lagrangian m_a m_c vₐᵀM v_c, with ro = x_a − x_c and support h. */
export function pairVelocityLagrangian(ro, va, vc, ma, mc, h) {
    const r = Math.hypot(ro[0], ro[1]), [K, g3] = kernel(r, h), P = -g3;
    const rva = ro[0] * va[0] + ro[1] * va[1], rvc = ro[0] * vc[0] + ro[1] * vc[1];
    return ma * mc * (PAIR_ALPHA * K * (va[0] * vc[0] + va[1] * vc[1]) + PAIR_BETA * P * rva * rvc);
}

/**
 * The Hamiltonian H = Σ h_a(P_a; Φ_a, Ψ_a) − Σ_pairs m_a m_c vₐᵀM v_c, with v_a = ∂h_a/∂P_a, the
 * resummed Lagrangian's Legendre transform to first order in the pairs' terms (the two differ at
 * 2PN), whose equations need no accelerations. Taking each pair's velocities as the one-body
 * Hamiltonian's, rather than w's flat reading, is the transform's own first order, and it keeps a
 * body near a horizon, whose v freezes as w grows, from dragging its partners at the speed of
 * light. The pairs' part moves a body three ways: a force at fixed v (here), a share of the drift
 * (driftVel) and a share of the static weights (pairWeights), since v depends on Φ and Ψ.
 *
 * The force from the pairs, ∂/∂x_a of the pair term at fixed v: equal and opposite in each pair.
 */
export function pairPositionForce(ro, va, vc, ma, mc, h) {
    const r = Math.hypot(ro[0], ro[1]), [, g3, g5] = kernel(r, h), P = -g3, Pr = g5;
    const rva = ro[0] * va[0] + ro[1] * va[1], rvc = ro[0] * vc[0] + ro[1] * vc[1];
    const vv = va[0] * vc[0] + va[1] * vc[1];
    return [0, 1].map((k) => ma * mc * (PAIR_ALPHA * P * vv * ro[k]
        + PAIR_BETA * (Pr * rva * rvc * ro[k] + P * (va[k] * rvc + vc[k] * rva))));
}

/** D_a's share from c, m_c(αK v_c + βP(ro·v_c)ro): ∂/∂v_a of the pair term, per m_a. */
export function pairD(ro, vc, mc, h) {
    const r = Math.hypot(ro[0], ro[1]), [K, g3] = kernel(r, h), P = -g3;
    const rvc = ro[0] * vc[0] + ro[1] * vc[1];
    return [0, 1].map((k) => mc * (PAIR_ALPHA * K * vc[k] + PAIR_BETA * P * rvc * ro[k]));
}

/**
 * v = f·w with f = N/(S³G), and f's slopes: [f, ∂f/∂Φ, ∂f/∂Ψ, ∂f/∂(w²)] at fixed w, through the
 * floor. ∂v/∂w = f·1 + 2(∂f/∂w²)·w⊗w.
 */
export function velocityFactor(w, phi, psi) {
    const { S, N, dS, dN } = bodyMetric(phi, psi);
    const w2 = w[0] * w[0] + w[1] * w[1], G = Math.sqrt(1 + w2 / (S * S));
    const f = N / (S * S * S * G);
    const fN = 1 / (S * S * S * G);
    const fS = -3 * N / (S ** 4 * G) + N * w2 / (S ** 6 * G ** 3);
    const fPhi = fN * dN * (-phi / 2) + fS * dS * (1 + phi / 2);
    const fPsi = fN * dN * (psi / 2) + fS * dS * (-psi / 2);
    const fW2 = -N / (2 * S ** 5 * G ** 3);
    return [f, fPhi, fPsi, fW2];
}

/**
 * [Δλ, Δκ]: the pairs' share of a body's static weights, ∂/∂Φ and ∂/∂Ψ of Σ_c m_a m_c vₐᵀM v_c at
 * fixed P, = m_a(w·D)·[∂f/∂Φ, ∂f/∂Ψ], D = Σ_c pairD.
 */
export function pairWeights(m, w, phi, psi, D) {
    const [, fPhi, fPsi] = velocityFactor(w, phi, psi), wD = w[0] * D[0] + w[1] * D[1];
    return [m * wD * fPhi, m * wD * fPsi];
}

/** dx/dt = ∂H/∂P: the body's velocity in the others' metric less the pairs' share, (∂v/∂w)·D. */
export function driftVel(w, phi, psi, D) {
    const [f, , , fW2] = velocityFactor(w, phi, psi), wD = w[0] * D[0] + w[1] * D[1];
    return [0, 1].map((k) => f * w[k] - (f * D[k] + 2 * fW2 * wD * w[k]));
}

/** softFloor's value and first two derivatives. */
function softFloor2(x, tau = METRIC_FLOOR) {
    if (x >= tau) return [x, 1, 0];
    const f = tau * Math.exp(x / tau - 1);
    return [f, f / tau, f / (tau * tau)];
}

/**
 * The shared well (DERIVATIONS §4): two bodies sharing a background Φ̄, Ψ̄ (everyone else's
 * potential at the pair) interact through h's expansion with coefficient
 *   q_a q_b − (m_b λ̄_a + q_b κ̄_a + m_a λ̄_b + q_a κ̄_b),   λ̄, κ̄ at rest in Φ̄, Ψ̄,
 * which for neutral bodies is 1 − 2/(1 + Φ̄/2)²: it agrees with GR through 1PN but turns
 * repulsive past Φ̄ ≈ 0.83, so bodies deep in a common well pushed apart and dense crowds
 * expanded from rest. Inside a static shell GR's pair is a flat one seen through the interior's
 * lapse N/S and scale S, coefficient (N/S²)(q_a q_b − m_a m_b), attractive to the horizon. The
 * correction χ_ab·K_ab added to H for each pair closes the difference,
 *   χ = m_a m_b A + q_a q_b B + (m_a q_b + q_a m_b) C,
 * A = −2∂(N/S)/∂Φ − 1 − N/S², B = N/S² + 1 − 2/S − 2Ψ∂(1/S)/∂Ψ, C = −Ψ∂(1/S)/∂Φ − ∂(N/S)/∂Ψ,
 * all zero in empty space with zero slope (A ≈ −¾Φ̄²), so 1PN and every two-body case (the test
 * body's geodesic among them) are unchanged, and zero for extremal bodies (q = m, Φ̄ = Ψ̄), so
 * Majumdar–Papapetrou still holds. Without Coulomb B = C = 0 (Ψ is 0 and charges don't meet).
 * Returns the three and their slopes against Φ̄ and Ψ̄, through the floor.
 */
export function wellCoefficients(phi, psi, dressed = true) {
    const a = 1 + phi / 2;
    const [S, S1, S2] = softFloor2(a * a - psi * psi / 4);
    const [N, N1, N2] = softFloor2(1 - (phi * phi - psi * psi) / 4);
    // The raw S and N's slopes (P for Φ, Q for Ψ), then the floored ones by the chain rule
    const sP = a, sQ = -psi / 2, nP = -phi / 2, nQ = psi / 2;
    const SP = S1 * sP, SQ = S1 * sQ, NP = N1 * nP, NQ = N1 * nQ;
    const SPP = S2 * sP * sP + S1 / 2, SPQ = S2 * sP * sQ, SQQ = S2 * sQ * sQ - S1 / 2;
    const NPP = N2 * nP * nP - N1 / 2, NPQ = N2 * nP * nQ, NQQ = N2 * nQ * nQ + N1 / 2;
    // u = N/S, s = 1/S, p = N/S²
    const u = N / S, s = 1 / S;
    const uP = (NP - u * SP) / S, uQ = (NQ - u * SQ) / S;
    const uPP = (NPP - 2 * uP * SP - u * SPP) / S;
    const uPQ = (NPQ - uP * SQ - uQ * SP - u * SPQ) / S;
    const uQQ = (NQQ - 2 * uQ * SQ - u * SQQ) / S;
    const s2 = s * s, s3 = s2 * s;
    const sP_ = -s2 * SP, sQ_ = -s2 * SQ;
    const sPP = -s2 * SPP + 2 * s3 * SP * SP, sPQ = -s2 * SPQ + 2 * s3 * SP * SQ, sQQ = -s2 * SQQ + 2 * s3 * SQ * SQ;
    const p = N * s2, pP = NP * s2 + 2 * N * s * sP_, pQ = NQ * s2 + 2 * N * s * sQ_;
    const A = [-2 * uP - 1 - p, -2 * uPP - pP, -2 * uPQ - pQ];
    if (!dressed) return { A, B: [0, 0, 0], C: [0, 0, 0] };
    const B = [p + 1 - 2 * s - 2 * psi * sQ_, pP - 2 * sP_ - 2 * psi * sPQ, pQ - 4 * sQ_ - 2 * psi * sQQ];
    const C = [-psi * sP_ - uQ, -psi * sPP - uPQ, -sP_ - psi * sPQ - uQQ];
    return { A, B, C };
}

/** [χ, ∂χ/∂Φ̄, ∂χ/∂Ψ̄] for the pair a, b in the background Φ̄, Ψ̄ (wellCoefficients). */
export function wellChi(ma, qa, mb, qb, phiBar, psiBar, dressed = true) {
    const { A, B, C } = wellCoefficients(phiBar, psiBar, dressed);
    const mm = ma * mb, qq = qa * qb, mq = ma * qb + qa * mb;
    return [0, 1, 2].map((k) => mm * A[k] + qq * B[k] + mq * C[k]);
}

/**
 * The pair's background: everyone else's potential at the pair, the mean of each body's less the
 * other's, Φ̄ = ½[(Φ_a − m_b K) + (Φ_b − m_a K)], and Ψ̄ alike.
 */
export function wellBackground(a, b, pa, pb, K) {
    return [0.5 * (pa[0] + pb[0] - (a.m + b.m) * K), 0.5 * (pa[1] + pb[1] - (a.q + b.q) * K)];
}

/**
 * The force on a from the shared well's terms with c, beyond the weights: χ·K's own gradient and
 * the pair's share of its background's, g3·rs·[−χ + ½K((m_a + m_c)χ_Φ + (q_a + q_c)χ_Ψ)]. The rest
 * of the background's gradient, through every other pair's Φ̄, takes λ − ξ and κ − η as the
 * weights, ξ_a = ½Σ_b K_ab χ_Φ,ab and η_a = ½Σ_b K_ab χ_Ψ,ab (wellWeights).
 */
export function wellPairForce(rs, h, a, c, chi) {
    const [K, g3] = kernel(Math.hypot(rs[0], rs[1]), h);
    const k = g3 * (-chi[0] + 0.5 * K * ((a.m + c.m) * chi[1] + (a.q + c.q) * chi[2]));
    return [rs[0] * k, rs[1] * k];
}

/** The static force on a from c: g3·rs·[λ_a m_c + κ_a q_c + λ_c m_a + κ_c q_a], rs = x_c − x_a. */
export function staticPairForce(rs, h, a, c) {
    const g3 = kernel(Math.hypot(rs[0], rs[1]), h)[1];
    const k = g3 * (a.lambda * c.m + a.kappa * c.q + c.lambda * a.m + c.kappa * a.q);
    return [rs[0] * k, rs[1] * k];
}

// ─── The mass's slope, for the Higgs (DERIVATIONS §5) ───
// The Higgs's charge is m′(φ)·∂E/∂m, ∂E/∂m the booked energy's change with one body's mass at fixed
// canonical momenta and spins (the mass update keeps P = m w and J). Under Relativity with gravity
// the energy is H above plus the spins' kinetic energy, Coulomb's q_a q_c K and Darwin's velocity
// energy (Liénard–Wiechert's to O(v²) about the present positions, at the bodies' velocities), and
// the dipoles' μ_a μ_c g3 and −J_a J_c g3, every pair on the kernel at h = R_a + R_c. A mass enters
// four ways: the body's own h at fixed potentials (bodyMassSlope), every other body's Φ (m_a K),
// the pair terms' own mass factors and velocities (v_a moves with w_a = P_a/m_a), and inside contact
// the kernel's h, which moves with R_a. pairMassSlope is one source's share of the rest, summed in
// the pair pass beside the forces.

/**
 * A spinning body's spin: from J and the mass, the proper rate angW = J/(k m R²), s = angW·R, the
 * coordinate rate ω = angW/√(1 + s²), the kinetic energy k m(√(1 + s²) − 1), and the magnetic
 * moment μ = (1/5)q ω R² with its slope at fixed J, ∂μ/∂m = (μ/m)(−1 + (4/3)ω²R²) (s ∝ m^{−4/3}).
 */
export function spinState(m, q, J, R = bodyRadius(m)) {
    const angW = J / (INERTIA_K * m * R * R), s = angW * R, g = Math.sqrt(1 + s * s);
    const omega = angW / g, mu = MAG_MOMENT_K * q * omega * R * R;
    return { angW, s, omega, energy: INERTIA_K * m * (g - 1), mu, dmu: (mu / m) * (-1 + (4 / 3) * (omega * R) ** 2) };
}

/**
 * ∂E/∂m of a body itself at fixed P, J and potentials (field-forces.wgsl bodyMassSlope): from
 * h = m(N/S)G + qΨ(1/S − 1) + ½mΦ, ∂h/∂m = N/(SG) + ½Φ, the lapse plus half the potential; and the
 * spin's k[(√(1 + s²) − 1) − (4/3)s²/√(1 + s²)].
 */
export function bodyMassSlope(w, phi, psi, s = 0) {
    const g = Math.sqrt(1 + s * s);
    return metricLapse(w, phi, psi) + 0.5 * phi + INERTIA_K * ((g - 1) - (4 / 3) * s * s / g);
}

/**
 * Source c's share of ∂E/∂m_a beyond the body's own (pair-force.wgsl accumulateNear's dVdm),
 * ro = x_a − x_c, h = R_a + R_c. Each body is { m, q, u, v, lambda, kappa, phi, psi, mu, J }: its
 * velocity in the metric, the flat reading of its w (Darwin's), its full weights (λ, κ with the
 * pairs' share and less ξ, η), its potentials, its magnetic moment and spin; the observer also
 * carries invG2 = 1/G², invGam2 = 1/(1 + w²), dmu = ∂μ/∂m and dRdm. A removed source (c.removed) acts only through a's own Φ, since the ledger books no pair
 * with it. The terms, with K, g3 at h and P = K′/r = −g3:
 *  - c's energy in the metric moves with the Φ_c that m_a makes, −λ_c K. λ_c holds ξ_c, which takes
 *    the background of every pair of c's to move with Φ_c, but this pair's Φ̄ = ½[(Φ_a − m_c K) +
 *    (Φ_c − m_a K)] holds still as m_a moves, so ½K²χ_Φ goes back;
 *  - the shared well's own mass factor, K·∂χ/∂m_a = K(m_c A + q_c C);
 *  - the pair's velocity term m_a m_c v_aᵀM v_c: its factor m_a and v_a, which at fixed P moves as
 *    ∂v/∂m = −v/(mG²), leave −(1 − 1/G²)·v_a·m_c(αK v_c + βP(ro·v_c)ro);
 *  - inside contact, ∂E/∂h·dR_a/dm: the static coefficient's −w·∂K/∂h (the force's w,
 *    λ_a m_c + κ_a q_c + λ_c m_a + κ_c q_a and the well's) and the velocity term's;
 *  - with Coulomb, q_a q_c K and Darwin's ½q_a q_c[K v_a·v_c − rK′(n·v_a)(n·v_c)] through v_a and h,
 *    at the flat readings w/√(1 + w²), whose slope is −v/(m(1 + w²)), as the ledger reads them with
 *    the Higgs on (cacheDerived follows its mass update), and the magnetic dipoles' μ_a μ_c g3
 *    through μ_a and h;
 *  - the gravitomagnetic dipoles' −J_a J_c g3 through h (J is held).
 */
export function pairMassSlope(ro, h, a, c, coulomb = true) {
    const r = Math.hypot(ro[0], ro[1]), k = kernel(r, h), [K, g3] = k, [dK, dG3] = kernelDh(r, h, k);
    const dot = (x, y) => x[0] * y[0] + x[1] * y[1];
    const rua = dot(ro, a.u), ruc = dot(ro, c.u), uu = dot(a.u, c.u), mm = a.m * c.m;
    if (c.removed) return -(a.lambda * c.m + a.kappa * c.q) * dK * a.dRdm;
    const [pb, qb] = wellBackground(a, c, [a.phi, a.psi], [c.phi, c.psi], K);
    const { A, B, C } = wellCoefficients(pb, coulomb ? qb : 0, coulomb);
    const kk = [mm, a.q * c.q, a.m * c.q + a.q * c.m];
    const chi = [0, 1, 2].map((j) => kk[0] * A[j] + kk[1] * B[j] + kk[2] * C[j]);
    const wStatic = a.lambda * c.m + a.kappa * c.q + c.lambda * a.m + c.kappa * a.q
                  - chi[0] + 0.5 * K * ((a.m + c.m) * chi[1] + (a.q + c.q) * chi[2]);
    const Dc = pairD(ro, c.u, c.m, h);
    let s = -c.lambda * K + K * (c.m * A[0] + c.q * C[0] - 0.5 * K * chi[1]) - (1 - a.invG2) * dot(a.u, Dc);
    s -= (wStatic * dK + mm * (PAIR_ALPHA * dK * uu - PAIR_BETA * dG3 * rua * ruc)) * a.dRdm;
    if (coulomb) {
        const hq = 0.5 * a.q * c.q, rva = dot(ro, a.v), rvc = dot(ro, c.v), vv = dot(a.v, c.v);
        s += a.q * c.q * dK * a.dRdm;
        s -= (a.invGam2 / a.m) * hq * (K * vv + g3 * rva * rvc);
        s += hq * (dK * vv + dG3 * rva * rvc) * a.dRdm;
        s += a.dmu * c.mu * g3 + a.mu * c.mu * dG3 * a.dRdm;
    }
    s -= a.J * c.J * dG3 * a.dRdm;
    return s;
}

/**
 * The booked energy under Relativity with gravity that pairMassSlope differentiates, for bodies
 * { m, q, x, P, J } with R = ∛m (compute-stats.wgsl, Yukawa aside): each body's h at w = P/m in the
 * others' potentials and its spin's kinetic energy; each pair's velocity term at the bodies'
 * velocities in the metric, its shared well, and with Coulomb its q_a q_c K, Darwin's energy at the
 * flat readings of w and the magnetic dipoles'; and the gravitomagnetic dipoles'. Rest masses included.
 */
export function ledgerEnergy(B, coulomb = true) {
    const R = B.map((b) => bodyRadius(b.m));
    const pot = B.map((a, i) => {
        let phi = 0, psi = 0;
        B.forEach((c, j) => {
            if (i === j) return;
            const K = kernel(Math.hypot(a.x[0] - c.x[0], a.x[1] - c.x[1]), R[i] + R[j])[0];
            phi += c.m * K;
            psi += c.q * K;
        });
        return [phi, coulomb ? psi : 0];
    });
    const W = B.map((b) => [b.P[0] / b.m, b.P[1] / b.m]);
    const U = W.map((w, i) => metricVel(w, pot[i][0], pot[i][1])), V = W.map(flatVel);
    const spin = B.map((b, i) => spinState(b.m, b.q, b.J ?? 0, R[i]));
    let E = 0;
    for (let a = 0; a < B.length; a++) {
        E += bodyEnergy(B[a].m, B[a].q, W[a], pot[a][0], pot[a][1], coulomb) + spin[a].energy;
        for (let c = a + 1; c < B.length; c++) {
            const ro = [B[a].x[0] - B[c].x[0], B[a].x[1] - B[c].x[1]], h = R[a] + R[c];
            const [K, g3] = kernel(Math.hypot(ro[0], ro[1]), h);
            E -= pairVelocityLagrangian(ro, U[a], U[c], B[a].m, B[c].m, h);
            const [pb, qb] = wellBackground(B[a], B[c], pot[a], pot[c], K);
            E += wellChi(B[a].m, B[a].q, B[c].m, B[c].q, pb, coulomb ? qb : 0, coulomb)[0] * K;
            if (coulomb) {
                const qq = B[a].q * B[c].q, rva = ro[0] * V[a][0] + ro[1] * V[a][1], rvc = ro[0] * V[c][0] + ro[1] * V[c][1];
                E += qq * K + 0.5 * qq * (K * (V[a][0] * V[c][0] + V[a][1] * V[c][1]) + g3 * rva * rvc);
                E += spin[a].mu * spin[c].mu * g3;
            }
            E -= (B[a].J ?? 0) * (B[c].J ?? 0) * g3;
        }
    }
    return E;
}

/**
 * What pairMassSlope and bodyMassSlope read, for bodies { m, q, x, P, J }: each body's potentials,
 * w, velocity in the metric, full weights, spin, and the slopes ∂E/∂m_a, the body's own and the
 * pairs' Σ. The reference the GPU's torques.y is checked against.
 */
export function massSlopes(B, coulomb = true) {
    const R = B.map((b) => bodyRadius(b.m));
    const pot = B.map((a, i) => {
        let phi = 0, psi = 0;
        B.forEach((c, j) => {
            if (i === j) return;
            const K = kernel(Math.hypot(a.x[0] - c.x[0], a.x[1] - c.x[1]), R[i] + R[j])[0];
            phi += c.m * K;
            psi += c.q * K;
        });
        return [phi, coulomb ? psi : 0];
    });
    const W = B.map((b) => [b.P[0] / b.m, b.P[1] / b.m]);
    const U = W.map((w, i) => metricVel(w, pot[i][0], pot[i][1]));
    const spin = B.map((b, i) => spinState(b.m, b.q, b.J ?? 0, R[i]));
    const pairK = (i, j) => kernel(Math.hypot(B[i].x[0] - B[j].x[0], B[i].x[1] - B[j].x[1]), R[i] + R[j])[0];
    const body = B.map((b, i) => {
        const D = [0, 0];
        let xi = 0, eta = 0;
        B.forEach((c, j) => {
            if (i === j) return;
            const d = pairD([b.x[0] - c.x[0], b.x[1] - c.x[1]], U[j], c.m, R[i] + R[j]);
            D[0] += d[0];
            D[1] += d[1];
            const K = pairK(i, j), [pb, qb] = wellBackground(b, c, pot[i], pot[j], K);
            const chi = wellChi(b.m, b.q, c.m, c.q, pb, coulomb ? qb : 0, coulomb);
            xi += 0.5 * K * chi[1];
            eta += 0.5 * K * chi[2];
        });
        const one = lambdaKappa(b.m, b.q, W[i], pot[i][0], pot[i][1], coulomb);
        const pair = pairWeights(b.m, W[i], pot[i][0], pot[i][1], D);
        const { S } = bodyMetric(pot[i][0], pot[i][1]);
        return {
            m: b.m, q: b.q, u: U[i], v: flatVel(W[i]), phi: pot[i][0], psi: pot[i][1],
            lambda: one[0] + pair[0] - xi, kappa: one[1] + pair[1] - eta,
            mu: spin[i].mu, dmu: spin[i].dmu, J: b.J ?? 0, dRdm: R[i] / (3 * b.m),
            invG2: 1 / (1 + (W[i][0] ** 2 + W[i][1] ** 2) / (S * S)), invGam2: 1 / (1 + W[i][0] ** 2 + W[i][1] ** 2),
            w: W[i], s: spin[i].s, D,
        };
    });
    return body.map((a, i) => {
        let pairs = 0;
        body.forEach((c, j) => {
            if (i !== j) pairs += pairMassSlope([B[i].x[0] - B[j].x[0], B[i].x[1] - B[j].x[1]], R[i] + R[j], a, c, coulomb);
        });
        return { ...a, own: bodyMassSlope(a.w, a.phi, a.psi, a.s), pairs };
    });
}

/**
 * The canonical w that launches each body at coordinate velocity v: the drift's inverse,
 * w = metricW(v + (∂v/∂w)·D), D from the others' velocities in the metric, by fixed point. Bodies
 * are { m, q, x, v, R }; the potentials are summed from them on the kernel at R_a + R_c. Where
 * bodies overlap the pairs' share can rival v, so each round takes half its step.
 */
export function canonicalW(B) {
    const pot = B.map((a, i) => {
        let phi = 0, psi = 0;
        B.forEach((c, j) => {
            if (i === j) return;
            const K = kernel(Math.hypot(a.x[0] - c.x[0], a.x[1] - c.x[1]), a.R + c.R)[0];
            phi += c.m * K;
            psi += c.q * K;
        });
        return [phi, psi];
    });
    let W = B.map((b, i) => metricW(b.v, pot[i][0], pot[i][1]));
    for (let round = 0; round < 60; round++) {
        const V = W.map((w, i) => metricVel(w, pot[i][0], pot[i][1]));
        W = B.map((a, i) => {
            const D = [0, 0];
            B.forEach((c, j) => {
                if (i === j) return;
                const d = pairD([a.x[0] - c.x[0], a.x[1] - c.x[1]], V[j], c.m, a.R + c.R);
                D[0] += d[0];
                D[1] += d[1];
            });
            const v = metricVel(W[i], pot[i][0], pot[i][1]), dv = driftVel(W[i], pot[i][0], pot[i][1], D);
            const next = metricW([a.v[0] + v[0] - dv[0], a.v[1] + v[1] - dv[1]], pot[i][0], pot[i][1]);
            return [0.5 * (W[i][0] + next[0]), 0.5 * (W[i][1] + next[1])];
        });
    }
    return W;
}
