// Yukawa's dressing under Relativity (docs/DERIVATIONS.md §9): the pieces src/near.js assembles
// into the near zone's Hamiltonian, the CPU copy of the Yukawa terms in potentials.wgsl and
// pair-force.wgsl. With P the canonical momentum (the sim stores w = P/m):
//   Y_a = g Σ_b m_b K_Y,   Yv_a = g Σ_b m_b (1 + μ̄ρ)K_Y,   at each pair's mean μ̄, within μ̄r < 6
//   M = m F(Y),  ν = m G(Yv),  h_a = √(M_a² + P_a²) − M_a + m_a  (in the metric with gravity)
//   H ⊃ −Σ_{a<b} [g m_a m_b K_Y + ½ g ν_a ν_b T_ab],  T = K_Y v_a·v_b − g3_Y (r·v_a)(r·v_b)
// The static energy is the linear theory's pairwise one, so at rest everything is Newtonian Yukawa's.
// F is Chen–Tu–Wang's test body below Y = ½ and continues C¹ past it; G gates the velocity charges
// on Yv, which bounds both directions of the pair's coupling, so the drift stays under c and H
// convex in P. docs/derivations/yh.py is the derivation's own implementation, gravity included;
// with gravity the massive field's energy gravitates too (below).
export const YUKAWA_RANGE_CUTOFF = 6;   // a pair acts while μ̄r < 6 (pair-force.wgsl)

/** The inertia's dressing [F, F′]: 1 − Y up to Y = ½, the test body of print, then ¼/Y (C¹). */
export function dressF(Y) {
    return Y <= 0.5 ? [1 - Y, -1] : [0.25 / Y, -0.25 / (Y * Y)];
}

/** The velocity charges' gate [G, G′]: 1 up to Yv = ½, then 1/(1 + 4(Yv − ½)²)² (C¹). */
export function dressG(Yv) {
    const d = Math.max(Yv - 0.5, 0), q = 1 + 4 * d * d;
    return [1 / (q * q), -16 * d / (q * q * q)];
}

/** The gate's kernel q = (1 + μρ)K_Y = (K + μ)e^{−μρ}, ρ = 1/K: [q, dq/dK, dq/dμ]. */
export function gateKernel(K, mu) {
    const rho = 1 / K, x = mu * rho, e = x < 80 ? Math.exp(-x) : 0;
    return [(K + mu) * e, e * (1 + x + x * x), -x * e];
}

/** [∂K_Y, ∂g3_Y] for a change dμ̄ of the pair's μ and dh of its support (kernel k, kd = kernelDh). */
export function yukawaDm(k, kd, mu, dmu, dh) {
    const rho = 1 / k[0], x = mu * rho, e = x < 80 ? Math.exp(-x) : 0;
    return [
        -e * dmu + e * (1 + x) * kd[0] * dh,
        -k[1] * mu * rho * rho * e * dmu + ((1 + x) * e * kd[1] + k[1] * mu * mu * rho ** 3 * e * kd[0]) * dh,
    ];
}

// ── The scalar's mass term with gravity (DERIVATIONS §9, The scalar's mass term) ──
// At O(Gg) the massive field's own energy gravitates. Per body, beside Y in the same sum,
// Z_a = g Σ_b m_b z with z = μ̄e^{−μ̄ρ}, and gravity's charge M^g = m F(Y + ½Z) apart from the
// inertia M = m F(Y); per pair the remainder the trapezoid doesn't hold, at x = μ̄ρ, ρ = 1/K:
//   + g(m_a²M^g_b + m_b²M^g_a) K²A(x) − g m_a m_b f,  f = K_Y(e^{−ε} − 1) + (M^g_a + M^g_b)u_Z,
//   ε = (M^g_a + M^g_b) K C(x) e^x,  u_Z = K²(x/2)e^{−x}(1 − e^{−κx}),
// and the clouds' charge spread, + (M^g_a M_b + M_a M^g_b − 2M_aM_b) K e^{−κx}, κ = CLOUD_SPREAD.
// docs/derivations/yh_grav.py is the derivation's implementation; these are its closed forms, the
// WGSL's (shared-kernel.wgsl) with E1 from Abramowitz and Stegun's rational fits.
export const CLOUD_SPREAD = 3;
const EULER_GAMMA = 0.5772156649015329;

/** e^y E1(y) for y > 0: the series below 1, the continued fraction above (Numerical Recipes' expint). */
export function expE1(y) {
    if (y <= 1) {
        let sum = 0, term = 1;
        for (let k = 1; k < 80; k++) {
            term *= -y / k;
            const d = term / k;
            sum += d;
            if (Math.abs(d) < 1e-17 * Math.max(Math.abs(sum), 1e-300)) break;
        }
        return Math.exp(y) * (-EULER_GAMMA - Math.log(y) - sum);
    }
    let b = y + 1, c = 1e300, d = 1 / b, h = d;
    for (let i = 1; i < 300; i++) {
        const an = -i * i;
        b += 2;
        d = 1 / (an * d + b);
        c = b + an / c;
        const del = c * d;
        h *= del;
        if (Math.abs(del - 1) < 1e-16) break;
    }
    return h;
}

/** [A, A′] at x: each body's cloud less its tail in the other's K, x²E1(2x) − (x/2)e^{−2x}. */
export function cloudA(x) {
    const e2 = Math.exp(-2 * x), s = expE1(2 * x);
    return [e2 * (x * x * s - 0.5 * x), e2 * (2 * x * s - 0.5)];
}

/**
 * [C̃, C̃′, Zs, Zs′] at x: C = x e^{−x}(γ + ln 2x + e^{2x}E1(2x)), the pair's cloud at its ends, less
 * Zs = (x/2)e^{−x}(1 − e^{−κx}), the share M^g's ½Z and the spread already carry.
 */
export function cloudC(x) {
    const e = Math.exp(-x), L = EULER_GAMMA + Math.log(2 * x), s = expE1(2 * x);
    const C = x * e * (L + s), Cp = e * ((1 - x) * L + (1 + x) * s);
    const k = Math.exp(-CLOUD_SPREAD * x), sg = 1 - k, sgp = CLOUD_SPREAD * k;
    const Z = 0.5 * x * e * sg, Zp = 0.5 * (1 - x) * e * sg + 0.5 * x * e * sgp;
    return [C - Z, Cp - Zp, Z, Zp];
}

/** u = K² f(μ/K) from [f, f′]: [u, ∂u/∂K, ∂u/∂μ]. */
function uOf(f, fp, K, mu) {
    return [K * K * f, 2 * K * f - mu * fp, K * fp];
}

/** z = μe^{−μρ}, ρ = 1/K, Z's kernel: [z, ∂z/∂K, ∂z/∂μ]. */
export function cloudZ(K, mu) {
    const rho = 1 / K, e = Math.exp(-mu * rho);
    return [mu * e, mu * mu * rho * rho * e, e * (1 - mu * rho)];
}

/** The spread's kernel q = K e^{−κμρ}: [q, ∂q/∂K, ∂q/∂μ]. */
export function cloudQ(K, mu) {
    const e = Math.exp(-CLOUD_SPREAD * mu / K);
    return [K * e, e * (1 + CLOUD_SPREAD * mu / K), -CLOUD_SPREAD * e];
}

/** The pair's cloud terms at K, μ̄: uA = K²A, and the bond's f at Σ = M^g_a + M^g_b, [f, ∂f/∂Σ, ∂f/∂K, ∂f/∂μ]. */
export function cloudPair(K, mu, Sg) {
    const x = mu / K;
    const [A, Ap] = cloudA(x), [Ct, Ctp, Zs, Zsp] = cloudC(x);
    const uA = uOf(A, Ap, K, mu), uC = uOf(Ct, Ctp, K, mu), uZ = uOf(Zs, Zsp, K, mu);
    const e = Math.exp(-x), KY = K * e, KYK = e * (1 + x), KYmu = -e;
    const w = uC[0] + uZ[0], wK = uC[1] + uZ[1], wmu = uC[2] + uZ[2];   // K²C
    const eps = Sg * w / KY, ee = Math.exp(-eps);
    const epsK = Sg * (wK * KY - w * KYK) / (KY * KY), epsmu = Sg * (wmu * KY - w * KYmu) / (KY * KY);
    const f = [KY * (ee - 1) + Sg * uZ[0], -w * ee + uZ[0],
               KYK * (ee - 1) - KY * ee * epsK + Sg * uZ[1], KYmu * (ee - 1) - KY * ee * epsmu + Sg * uZ[2]];
    return { uA, f };
}
