// Yukawa's Hamiltonian under Relativity (docs/DERIVATIONS.md §9), without gravity: the CPU copy of
// the Yukawa terms in potentials.wgsl and pair-force.wgsl (the two agree term for term), and the
// reference the oracle page checks the GPU against. Bodies { m, x, P, baseMass }, P the canonical
// momentum (the sim stores w = P/m):
//   Y_a = g Σ_b m_b K_Y,   Yv_a = g Σ_b m_b (1 + μ̄ρ)K_Y,   at each pair's mean μ̄, within μ̄r < 6
//   M = m F(Y),  ν = m G(Yv),  h_a = √(M_a² + P_a²) − M_a + m_a,  v_a = ∂h_a/∂P_a = P_a/ε_a
//   H = Σ h_a − Σ_{a<b} [g m_a m_b K_Y + ½ g ν_a ν_b T_ab],  T = K_Y v_a·v_b − g3_Y (r·v_a)(r·v_b)
// The static energy is the linear theory's pairwise one, so at rest everything is Newtonian Yukawa's.
// F is Chen–Tu–Wang's test body below Y = ½ and continues C¹ past it; G gates the velocity charges
// on Yv, which bounds both directions of the pair's coupling, so the drift stays under c and H
// convex in P. docs/derivations/yh.py is the derivation's own implementation, gravity included.
import { kernel, kernelDh, kernelYukawa, yukawaMuOf, bodyRadius } from './kernel.js';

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

/** A dressed body's velocity from w = P/m: w/√(F² + w²). */
export function dressedVel(w, F) {
    const iG = 1 / Math.sqrt(F * F + w[0] * w[0] + w[1] * w[1]);
    return [w[0] * iG, w[1] * iG];
}

/** [∂K_Y, ∂g3_Y] for a change dμ̄ of the pair's μ and dh of its support (kernel k, kd = kernelDh). */
function yukawaDm(k, kd, mu, dmu, dh) {
    const rho = 1 / k[0], x = mu * rho, e = x < 80 ? Math.exp(-x) : 0;
    return [
        -e * dmu + e * (1 + x) * kd[0] * dh,
        -k[1] * mu * rho * rho * e * dmu + ((1 + x) * e * kd[1] + k[1] * mu * mu * rho ** 3 * e * kd[0]) * dh,
    ];
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1];

/** Every per-body value the passes produce, in pass order, for bodies B (opts: g, mu0, higgs). */
export function yukawaState(B, { g, mu0, higgs = false }) {
    const n = B.length;
    const R = B.map((b) => bodyRadius(b.m));
    const mu = B.map((b) => yukawaMuOf(b.m, b.baseMass ?? b.m, mu0, higgs));
    const pair = (a, b) => {
        const r = [B[a].x[0] - B[b].x[0], B[a].x[1] - B[b].x[1]], rl = Math.hypot(r[0], r[1]), h = R[a] + R[b];
        const mb = 0.5 * (mu[a] + mu[b]), k = kernel(rl, h);
        return { r, rl, h, mu: mb, k, ky: kernelYukawa(k, mb), on: mb * rl < YUKAWA_RANGE_CUTOFF };
    };
    const pr = B.map((_, a) => B.map((_, b) => (a === b ? null : pair(a, b))));
    const Y = [], Yv = [];
    for (let a = 0; a < n; a++) {
        let y = 0, yv = 0;
        for (let b = 0; b < n; b++) {
            const p = pr[a][b];
            if (!p?.on) continue;
            y += g * B[b].m * p.ky[0];
            yv += g * B[b].m * gateKernel(p.k[0], p.mu)[0];
        }
        Y.push(y);
        Yv.push(yv);
    }
    const Fd = Y.map(dressF), Gd = Yv.map(dressG);
    const w = B.map((b) => [b.P[0] / b.m, b.P[1] / b.m]);
    const GF = w.map((wa, a) => Math.sqrt(Fd[a][0] ** 2 + dot(wa, wa)));
    const v = w.map((wa, a) => [wa[0] / GF[a], wa[1] / GF[a]]);
    const nu = B.map((b, a) => b.m * Gd[a][0]);
    // D^Y_a = ½g Σ_b ν_b [K_Y v_b − g3_Y r(r·v_b)], −∂/∂v_a of the pairs' velocity energy per ν_a
    const DY = B.map((_, a) => {
        const d = [0, 0];
        for (let b = 0; b < n; b++) {
            const p = pr[a][b];
            if (!p?.on) continue;
            const rv = dot(p.r, v[b]), c = 0.5 * g * nu[b];
            d[0] += c * (p.ky[0] * v[b][0] - p.ky[1] * p.r[0] * rv);
            d[1] += c * (p.ky[0] * v[b][1] - p.ky[1] * p.r[1] * rv);
        }
        return d;
    });
    // ∂H/∂M (the kinetic energy and the velocity channel, −∂_M v·𝒟 with ∂_M v = −P M/ε³), ∂H/∂ν
    const HM = B.map((_, a) => {
        const F = Fd[a][0], G = Gd[a][0], g3 = GF[a] ** 3;
        return F / GF[a] - 1 + F * G * dot(w[a], DY[a]) / g3;
    });
    const Hnu = v.map((va, a) => -dot(va, DY[a]));
    const Lam = B.map((b, a) => b.m * Fd[a][1] * HM[a]);
    const LamV = B.map((b, a) => b.m * Gd[a][1] * Hnu[a]);
    const slopeOwn = B.map((_, a) => 1 + Fd[a][0] * HM[a] + Gd[a][0] * Hnu[a]);
    return { pr, R, mu, Y, Yv, Fd, Gd, w, GF, v, nu, DY, HM, Hnu, Lam, LamV, slopeOwn };
}

/** H, rest masses included. */
export function yukawaEnergy(B, opts) {
    const s = yukawaState(B, opts), g = opts.g;
    let E = 0;
    for (let a = 0; a < B.length; a++) {
        E += B[a].m * (s.GF[a] - s.Fd[a][0] + 1);
        for (let b = a + 1; b < B.length; b++) {
            const p = s.pr[a][b];
            if (!p.on) continue;
            const T = p.ky[0] * dot(s.v[a], s.v[b]) - p.ky[1] * dot(p.r, s.v[a]) * dot(p.r, s.v[b]);
            E -= g * B[a].m * B[b].m * p.ky[0] + 0.5 * g * s.nu[a] * s.nu[b] * T;
        }
    }
    return E;
}

/** dx/dt = ∂H/∂P = v − J·𝒟, J = ∂v/∂P, 𝒟 = ν D^Y: (G/G_F)[D − w(w·D)/G_F²] off v. */
export function yukawaVelocity(B, opts) {
    const s = yukawaState(B, opts);
    return B.map((_, a) => {
        const D = s.DY[a], w = s.w[a], c = s.Gd[a][0] / s.GF[a], wd = dot(w, D) / s.GF[a] ** 2;
        return [s.v[a][0] - c * (D[0] - w[0] * wd), s.v[a][1] - c * (D[1] - w[1] * wd)];
    });
}

/**
 * −∂H/∂x at fixed P: one static coefficient per pair, Ξ = g(m_c m_b − Λ_b m_c − Λ_c m_b), the gate's
 * through Λv, and the velocity terms' gradient at fixed v.
 */
export function yukawaForce(B, opts) {
    const s = yukawaState(B, opts), g = opts.g;
    return B.map((_, c) => {
        const f = [0, 0];
        for (let b = 0; b < B.length; b++) {
            const p = s.pr[c][b];
            if (!p?.on) continue;
            const { r, k, ky } = p;                         // r = x_c − x_b
            const Xi = g * (B[c].m * B[b].m - s.Lam[b] * B[c].m - s.Lam[c] * B[b].m);
            const gate = g * (s.LamV[b] * B[c].m + s.LamV[c] * B[b].m) * gateKernel(k[0], p.mu)[1] * k[1];
            const vc = s.v[c], vb = s.v[b], rc = dot(r, vc), rb = dot(r, vb), vv = dot(vc, vb);
            const nn = 0.5 * g * s.nu[c] * s.nu[b];
            for (const i of [0, 1]) {
                const gradT = -ky[1] * r[i] * vv + ky[2] * r[i] * rc * rb - ky[1] * (vc[i] * rb + vb[i] * rc);
                f[i] += -ky[1] * r[i] * Xi + gate * r[i] + nn * gradT;
            }
        }
        return f;
    });
}

/**
 * ∂H/∂m_c at fixed x and P, the Higgs's charge per unit m′(φ): the body's own share (slopeOwn) and
 * the pairs', through μ̄ (∂μ̄/∂m_c = μ_c/4m_c under the Higgs) and the kernel's support (R′ = R/3m).
 * [own, pairs] per body.
 */
export function yukawaMassSlopes(B, opts) {
    const s = yukawaState(B, opts), g = opts.g;
    return B.map((_, c) => {
        const dmu = opts.higgs ? s.mu[c] / (4 * B[c].m) : 0, dR = s.R[c] / (3 * B[c].m);
        let pairs = 0;
        for (let b = 0; b < B.length; b++) {
            const p = s.pr[c][b];
            if (!p?.on) continue;
            const { r, k, ky } = p, kd = kernelDh(p.rl, p.h, k), dY = yukawaDm(k, kd, p.mu, dmu, dR);
            const mc = B[c].m, mb = B[b].m;
            pairs += g * ky[0] * (s.Lam[b] - mb) + g * dY[0] * (s.Lam[c] * mb + s.Lam[b] * mc - mc * mb);
            pairs -= 0.5 * g * s.nu[c] * s.nu[b] * (dY[0] * dot(s.v[c], s.v[b]) - dY[1] * dot(r, s.v[c]) * dot(r, s.v[b]));
            const [q, dqK, dqmu] = gateKernel(k[0], p.mu);
            pairs += g * q * s.LamV[b] + g * (dqmu * dmu + dqK * kd[0] * dR) * (s.LamV[c] * mb + s.LamV[b] * mc);
        }
        return [s.slopeOwn[c], pairs];
    });
}
