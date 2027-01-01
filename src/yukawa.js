// Yukawa's dressing under Relativity (docs/DERIVATIONS.md §9): the pieces src/near.js assembles
// into the near zone's Hamiltonian, the CPU copy of the Yukawa terms in potentials.wgsl and
// pair-force.wgsl. With P the canonical momentum (the sim stores w = P/m):
//   Y_a = g Σ_b m_b K_Y,   Yv_a = g Σ_b m_b (1 + μ̄ρ)K_Y,   at each pair's mean μ̄, within μ̄r < 6
//   M = m F(Y),  ν = m G(Yv),  h_a = √(M_a² + P_a²) − M_a + m_a  (in the metric with gravity)
//   H ⊃ −Σ_{a<b} [g m_a m_b K_Y + ½ g ν_a ν_b T_ab],  T = K_Y v_a·v_b − g3_Y (r·v_a)(r·v_b)
// The static energy is the linear theory's pairwise one, so at rest everything is Newtonian Yukawa's.
// F is Chen–Tu–Wang's test body below Y = ½ and continues C¹ past it; G gates the velocity charges
// on Yv, which bounds both directions of the pair's coupling, so the drift stays under c and H
// convex in P. docs/derivations/yh.py is the derivation's own implementation, gravity included.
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
