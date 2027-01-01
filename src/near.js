// The near zone under Relativity: gravity's resummed Hamiltonian (docs/DERIVATIONS.md §4,
// src/metric.js) and Yukawa's (§9, src/yukawa.js), with gravity reading the masses Yukawa
// dresses. The CPU copy of potentials.wgsl's sums and pair-force.wgsl's near-zone terms (the two
// agree term for term), the booked energy compute-stats.wgsl sums, and the reference the oracle
// page checks the GPU against. Bodies { m, q, x, P, J, baseMass }, P the canonical momentum (the
// sim stores w = P/m), J the spin:
//   Y_a = g Σ_b m_b K_Y,  Yv_a = g Σ_b m_b (1 + μ̄ρ)K_Y,  Z_a = g Σ_b m_b μ̄e^{−μ̄ρ}   (bare sources)
//   M = m F(Y),  ν = m G(Yv),  M^g = m F(Y + ½Z)        (F = G = 1 without Yukawa, M^g = M without gravity)
//   Φ_a = Σ_b M^g_b K,  Ψ_a = Σ_b q_b K                  (gravity; Ψ with Coulomb)
//   h_a = m[(N/S)√(F² + w²/S²) − F + 1 + ½FΦ] + δ(N/S − 1 + ½Φ) + qΨ(1/S − 1),  δ = M^g − M
//   H = Σ h − Σ_pairs [M_a M_b vₐᵀ𝕄v_b − χ_ab K_ab + g m_a m_b K_Y + ½g ν_a ν_b T_ab] + the clouds'
// χ the shared well on gravity's charges, T Yukawa's velocity term at the velocities in the
// metric, and the clouds' terms the massive field's gravitating energy (yukawa.js cloudPair,
// cloudQ: the pair remainder and the spread; DERIVATIONS §9, The scalar's mass term). Gravity's
// charge M^g is its source and test mass; M, the inertia, carries the kinetics and the pairs'
// velocity terms. Without Yukawa it is metric.js's gravity; without gravity, yukawa.js's dressing.
//
// Yukawa moves a body through Y and Z only by way of M, M^g and ν, so its static force takes the
// weights Λ = m[F′(Y)·∂H/∂M + F′(W)·∂H/∂M^g], Λ_Z = ½m F′(W)·∂H/∂M^g (W = Y + ½Z) and
// Λv = m G′·∂H/∂ν. ∂H/∂M has the body's own kinetics, the pairs' factor M and the velocity channel
// (at fixed P, ∂v/∂M = −vF/(m G²)) and the spread's; ∂H/∂M^g the body's place in the field, the
// wells' own mass factor, the clouds' terms, and the others' Φ, which M^g sources: ζ_a = Σ_c λ_c K_ac
// less the part of each λ_c that moves this pair's background (held still, as
// Φ̄ = ½[(Φ_a − M^g_c K) + (Φ_c − M^g_a K)] doesn't move with M^g_a). ∂H/∂m, the Higgs's charge, is
// 1 + F·∂H/∂M + F(W)·∂H/∂M^g + G·∂H/∂ν and the spin's, plus what moves with m itself: Yukawa's
// pairs and the clouds' bare charges, the kernel's support through R = ∛m, and the ledger's
// Coulomb, Darwin and dipole energies.
import { kernel, kernelDh, kernelYukawa, yukawaMuOf, bodyRadius } from './kernel.js';
import { YUKAWA_COUPLING, INERTIA_K } from './config.js';
import {
    bodyMetric, metricVel, bodyEnergy, lambdaKappa, velocityFactor, driftVel, flatVel, pairD,
    pairVelocityLagrangian, pairPositionForce, wellCoefficients, spinState, bodyMassSlope, PAIR_ALPHA, PAIR_BETA,
} from './metric.js';
import { dressF, dressG, gateKernel, yukawaDm, YUKAWA_RANGE_CUTOFF, cloudZ, cloudQ, cloudPair } from './yukawa.js';

const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const UNDRESSED = [1, 0];

/**
 * Every per-body value the passes produce, in pass order. opts: gravity (true), yukawa (false),
 * coulomb (true: Ψ and the charges' terms of h and the well), g, mu0, higgs (μ follows the mass).
 */
export function nearState(B, opts = {}) {
    const { gravity = true, yukawa = false, coulomb = true, g = YUKAWA_COUPLING, mu0 = 0, higgs = false } = opts;
    const n = B.length;
    const R = B.map((b) => bodyRadius(b.m));
    const mu = B.map((b) => yukawaMuOf(b.m, b.baseMass ?? b.m, mu0, higgs));
    const pr = B.map((a, i) => B.map((b, j) => {
        if (i === j) return null;
        const r = [a.x[0] - b.x[0], a.x[1] - b.x[1]], rl = Math.hypot(r[0], r[1]), h = R[i] + R[j];
        const mb = 0.5 * (mu[i] + mu[j]), k = kernel(rl, h);
        return { r, rl, h, mu: mb, k, ky: kernelYukawa(k, mb), on: yukawa && mb * rl < YUKAWA_RANGE_CUTOFF };
    }));

    // The clouds' terms act with gravity and Yukawa both
    const clouds = gravity && yukawa;

    // The Yukawa pass: Y, the gate's Yv and the clouds' Z, from the bare masses
    const Y = [], Yv = [], Z = [];
    for (let a = 0; a < n; a++) {
        let y = 0, yv = 0, z = 0;
        for (let b = 0; b < n; b++) {
            const p = pr[a][b];
            if (!p?.on) continue;
            y += g * B[b].m * p.ky[0];
            yv += g * B[b].m * gateKernel(p.k[0], p.mu)[0];
            if (clouds) {
                p.z = cloudZ(p.k[0], p.mu);
                p.q = cloudQ(p.k[0], p.mu);
                z += g * B[b].m * p.z[0];
            }
        }
        Y.push(y);
        Yv.push(yv);
        Z.push(z);
    }
    const Fd = Y.map((y) => (yukawa ? dressF(y) : UNDRESSED));
    const Gd = Yv.map((y) => (yukawa ? dressG(y) : UNDRESSED));
    const Fg = Y.map((y, a) => (clouds ? dressF(y + 0.5 * Z[a]) : Fd[a]));
    const M = B.map((b, a) => b.m * Fd[a][0]), nu = B.map((b, a) => b.m * Gd[a][0]);
    const Mg = B.map((b, a) => b.m * Fg[a][0]);

    // The main pass: Φ from gravity's charges, Ψ from the charges, the velocity in the metric
    const phi = [], psi = [];
    for (let a = 0; a < n; a++) {
        let f = 0, q = 0;
        for (let b = 0; gravity && b < n; b++) {
            if (b === a) continue;
            f += Mg[b] * pr[a][b].k[0];
            q += B[b].q * pr[a][b].k[0];
        }
        phi.push(f);
        psi.push(coulomb ? q : 0);
    }
    const w = B.map((b) => [b.P[0] / b.m, b.P[1] / b.m]);
    const v = w.map((wa, a) => metricVel(wa, phi[a], psi[a], Fd[a][0]));

    // The weights pass: gravity's D^G = Σ M_b 𝕄 v_b and the shared well, Yukawa's D^Y, and the
    // clouds' shares of ∂H/∂M^g and ∂H/∂M
    const DG = [], DY = [], xi = [], eta = [], wellM = [], cloudMg = [], cloudM = [], chi = B.map(() => []);
    for (let a = 0; a < n; a++) {
        const dg = [0, 0], dy = [0, 0];
        let x = 0, e = 0, wm = 0, cg = 0, ci = 0;
        for (let b = 0; b < n; b++) {
            const p = pr[a][b];
            if (!p) continue;
            if (gravity) {
                const d = pairD(p.r, v[b], M[b], p.h), K = p.k[0];
                dg[0] += d[0];
                dg[1] += d[1];
                const pb = 0.5 * (phi[a] + phi[b] - (Mg[a] + Mg[b]) * K);
                const qb = coulomb ? 0.5 * (psi[a] + psi[b] - (B[a].q + B[b].q) * K) : 0;
                const c = wellCoefficients(pb, qb, coulomb);
                const kk = [Mg[a] * Mg[b], B[a].q * B[b].q, Mg[a] * B[b].q + B[a].q * Mg[b]];
                const ch = [0, 1, 2].map((j) => kk[0] * c.A[j] + kk[1] * c.B[j] + kk[2] * c.C[j]);
                chi[a][b] = ch;
                x += 0.5 * K * ch[1];
                e += 0.5 * K * ch[2];
                // ∂(χK)/∂M^g_a at the pair's background, less this pair's share of ζ's λ_b (below)
                wm += K * (Mg[b] * c.A[0] + B[b].q * c.C[0]) - 0.5 * K * K * ch[1];
            }
            if (clouds && p.on) {
                // The pair's cloud terms at its masses (the pair pass's too)
                p.cloud = cloudPair(p.k[0], p.mu, Mg[a] + Mg[b]);
                cg += g * B[b].m * B[b].m * p.cloud.uA[0] - g * B[a].m * B[b].m * p.cloud.f[1] + M[b] * p.q[0];
                ci += (Mg[b] - 2 * M[b]) * p.q[0];
            }
            if (p.on) {
                const rv = dot(p.r, v[b]), cc = 0.5 * g * nu[b];
                dy[0] += cc * (p.ky[0] * v[b][0] - p.ky[1] * p.r[0] * rv);
                dy[1] += cc * (p.ky[0] * v[b][1] - p.ky[1] * p.r[1] * rv);
            }
        }
        DG.push(dg);
        DY.push(dy);
        xi.push(x);
        eta.push(e);
        wellM.push(wm);
        cloudMg.push(cg);
        cloudM.push(ci);
    }
    // 𝒟/m = F D^G + G D^Y, −∂/∂v_a of the pairs' velocity energy per m_a
    const Dm = DG.map((d, a) => [Fd[a][0] * d[0] + Gd[a][0] * DY[a][0], Fd[a][0] * d[1] + Gd[a][0] * DY[a][1]]);
    const lambda = [], kappa = [], HM = [], HMgp = [], Hnu = [], GF = [];
    for (let a = 0; a < n; a++) {
        const F = Fd[a][0], G = Gd[a][0], delta = Mg[a] - M[a];
        const { S, N } = bodyMetric(phi[a], psi[a]);
        const gf = Math.sqrt(F * F + dot(w[a], w[a]) / (S * S));
        GF.push(gf);
        let lam = 0, kap = 0;
        if (gravity) {
            const one = lambdaKappa(B[a].m, B[a].q, w[a], phi[a], psi[a], coulomb, F, delta);
            const [, fPhi, fPsi] = velocityFactor(w[a], phi[a], psi[a], F), wD = dot(w[a], Dm[a]);
            lam = one[0] + B[a].m * wD * fPhi - xi[a];
            kap = one[1] + B[a].m * wD * fPsi - eta[a];
        }
        lambda.push(lam);
        kappa.push(kap);
        HM.push((N / S) * (F / gf - 1) - (1 - (F / gf) ** 2) * dot(v[a], DG[a])
                + (F * G / (gf * gf)) * dot(v[a], DY[a]) + cloudM[a]);
        HMgp.push(N / S - 1 + 0.5 * phi[a] + wellM[a] + cloudMg[a]);
        Hnu.push(-dot(v[a], DY[a]));
    }

    // The ζ pass: ∂H/∂M^g through the others' Φ
    const zeta = B.map((_, a) => {
        let z = 0;
        for (let c = 0; gravity && c < n; c++) if (c !== a) z += lambda[c] * pr[a][c].k[0];
        return z;
    });
    const HMg = HMgp.map((hm, a) => hm - zeta[a]);
    const Lam = B.map((b, a) => b.m * (Fd[a][1] * HM[a] + Fg[a][1] * HMg[a]));
    const LamZ = B.map((b, a) => (clouds ? 0.5 * b.m * Fg[a][1] * HMg[a] : 0));
    const LamV = B.map((b, a) => b.m * Gd[a][1] * Hnu[a]);
    const spin = B.map((b, a) => spinState(b.m, b.q, b.J ?? 0, R[a]));
    const slopeOwn = B.map((_, a) => {
        const s = spin[a].s, gs = Math.sqrt(1 + s * s);
        return 1 + Fd[a][0] * HM[a] + Fg[a][0] * HMg[a] + Gd[a][0] * Hnu[a] + INERTIA_K * ((gs - 1) - (4 / 3) * s * s / gs);
    });
    return { opts: { gravity, yukawa, coulomb, g, higgs, clouds }, pr, R, mu, Y, Yv, Z, Fd, Gd, Fg, M, nu, Mg, phi, psi,
             w, v, GF, DG, DY, Dm, chi, xi, eta, lambda, kappa, HM, HMg, Hnu, zeta, Lam, LamZ, LamV, spin, slopeOwn };
}

/** The near zone's H, rest masses included: what the passes differentiate (no Coulomb, Darwin, dipoles or spins). */
export function nearHamiltonian(B, opts = {}) {
    const s = nearState(B, opts), { gravity, coulomb, g, clouds } = s.opts;
    const { M, Mg } = s;
    let E = 0;
    for (let a = 0; a < B.length; a++) {
        E += bodyEnergy(B[a].m, B[a].q, s.w[a], s.phi[a], s.psi[a], coulomb, s.Fd[a][0], Mg[a] - M[a]);
        for (let b = a + 1; b < B.length; b++) {
            const p = s.pr[a][b];
            if (gravity) {
                E -= pairVelocityLagrangian(p.r, s.v[a], s.v[b], M[a], M[b], p.h);
                E += s.chi[a][b][0] * p.k[0];
            }
            if (p.on) {
                const T = p.ky[0] * dot(s.v[a], s.v[b]) - p.ky[1] * dot(p.r, s.v[a]) * dot(p.r, s.v[b]);
                E -= g * B[a].m * B[b].m * p.ky[0] + 0.5 * g * s.nu[a] * s.nu[b] * T;
                if (clouds) {
                    const ma = B[a].m, mb = B[b].m;
                    E += g * (ma * ma * Mg[b] + mb * mb * Mg[a]) * p.cloud.uA[0] - g * ma * mb * p.cloud.f[0]
                       + (Mg[a] * M[b] + M[a] * Mg[b] - 2 * M[a] * M[b]) * p.q[0];
                }
            }
        }
    }
    return E;
}

/**
 * The booked energy (compute-stats.wgsl): the near zone's H, the spins' kinetic energy, and with
 * Coulomb its q_a q_c K, Darwin's velocity energy at the flat readings of w and the magnetic
 * dipoles' μ_a μ_c g3, and the gravitomagnetic dipoles' −J_a J_c g3, every pair on the kernel at
 * h = R_a + R_c.
 */
export function ledgerEnergy(B, opts = {}) {
    const s = nearState(B, opts), { coulomb } = s.opts;
    const V = s.w.map(flatVel);
    let E = nearHamiltonian(B, opts);
    for (let a = 0; a < B.length; a++) {
        E += s.spin[a].energy;
        for (let c = a + 1; c < B.length; c++) {
            const p = s.pr[a][c], [K, g3] = p.k;
            if (coulomb) {
                const qq = B[a].q * B[c].q;
                E += qq * K + 0.5 * qq * (K * dot(V[a], V[c]) + g3 * dot(p.r, V[a]) * dot(p.r, V[c]));
                E += s.spin[a].mu * s.spin[c].mu * g3;
            }
            E -= (B[a].J ?? 0) * (B[c].J ?? 0) * g3;
        }
    }
    return E;
}

/** dx/dt = ∂H/∂P = v − (∂v/∂w)·𝒟/m. */
export function nearVelocity(B, opts = {}) {
    const s = nearState(B, opts);
    return B.map((_, a) => driftVel(s.w[a], s.phi[a], s.psi[a], s.Dm[a], s.Fd[a][0]));
}

/**
 * −∂H/∂x at fixed P. Gravity's static force weighted by λ, κ on the dressed masses, each pair's
 * shared-well term and velocity terms at fixed v; Yukawa's static coefficient
 * Ξ = g(m_a m_c − Λ_c m_a − Λ_a m_c), the gate's through Λv, and its velocity terms at fixed v.
 */
export function nearForce(B, opts = {}) {
    const s = nearState(B, opts), { gravity, g, clouds } = s.opts;
    const { M, Mg } = s;
    return B.map((_, a) => {
        const f = [0, 0];
        for (let c = 0; c < B.length; c++) {
            if (c === a) continue;
            const p = s.pr[a][c], { r, k, ky } = p;               // r = x_a − x_c
            if (gravity) {
                const ch = s.chi[a][c], K = k[0];
                const st = s.lambda[a] * Mg[c] + s.kappa[a] * B[c].q + s.lambda[c] * Mg[a] + s.kappa[c] * B[a].q;
                const well = -ch[0] + 0.5 * K * ((Mg[a] + Mg[c]) * ch[1] + (B[a].q + B[c].q) * ch[2]);
                const fp = pairPositionForce(r, s.v[a], s.v[c], M[a], M[c], p.h);
                for (const i of [0, 1]) f[i] += -r[i] * k[1] * (st + well) + fp[i];
            }
            if (p.on && clouds) {
                // Z through W, −Λ_Z ∂Z/∂x; the remainder and the spread at fixed masses, −∂/∂K·∂K/∂x = ·g3 r
                const ma = B[a].m, mc = B[c].m, { uA, f: fc } = p.cloud;
                const cz = g * (s.LamZ[a] * mc + s.LamZ[c] * ma) * p.z[1]
                         + g * (ma * ma * Mg[c] + mc * mc * Mg[a]) * uA[1] - g * ma * mc * fc[2]
                         + (Mg[a] * M[c] + M[a] * Mg[c] - 2 * M[a] * M[c]) * p.q[1];
                for (const i of [0, 1]) f[i] += cz * k[1] * r[i];
            }
            if (p.on) {
                const Xi = g * (B[a].m * B[c].m - s.Lam[c] * B[a].m - s.Lam[a] * B[c].m);
                const gate = g * (s.LamV[c] * B[a].m + s.LamV[a] * B[c].m) * gateKernel(k[0], p.mu)[1] * k[1];
                const va = s.v[a], vc = s.v[c], ra = dot(r, va), rc = dot(r, vc), vv = dot(va, vc);
                const nn = 0.5 * g * s.nu[a] * s.nu[c];
                for (const i of [0, 1]) {
                    const gradT = -ky[1] * r[i] * vv + ky[2] * r[i] * ra * rc - ky[1] * (va[i] * rc + vc[i] * ra);
                    f[i] += -ky[1] * r[i] * Xi + gate * r[i] + nn * gradT;
                }
            }
        }
        return f;
    });
}

/**
 * ∂E/∂m of the booked energy (ledgerEnergy) at fixed x, P and J, the Higgs's charge per unit
 * m′(φ): `own` the body's (1 + F·∂H/∂M + G·∂H/∂ν and the spin's, the potentials' passes), `pairs`
 * its pairs' shares (the pair pass's): Yukawa's through Y, Yv, μ̄ (μ_a/4m_a under the Higgs) and
 * the pair's energy; the kernel's support h = R_a + R_c through R′ = R/3m, in every pair term;
 * Coulomb's and Darwin's through v's flat reading (−v/(m(1 + w²)) at fixed P) and the magnetic
 * moment. `body` is the body alone at fixed potentials (metric.js bodyMassSlope), for a scale.
 */
export function massSlopes(B, opts = {}) {
    const s = nearState(B, opts), { gravity, coulomb, g, higgs, clouds } = s.opts;
    const { M, Mg } = s;
    const V = s.w.map(flatVel);
    return B.map((b, a) => {
        const dR = s.R[a] / (3 * b.m), dmu = higgs ? s.mu[a] / (4 * b.m) : 0;
        const invGam2 = 1 / (1 + dot(s.w[a], s.w[a]));
        let pairs = 0;
        for (let c = 0; c < B.length; c++) {
            if (c === a) continue;
            const p = s.pr[a][c], { r, k, ky } = p, [K, g3] = k, kd = kernelDh(p.rl, p.h, k);
            const mc = B[c].m, qc = B[c].q;
            if (gravity) {
                const ch = s.chi[a][c];
                const st = s.lambda[a] * Mg[c] + s.kappa[a] * qc + s.lambda[c] * Mg[a] + s.kappa[c] * b.q
                         - ch[0] + 0.5 * K * ((Mg[a] + Mg[c]) * ch[1] + (b.q + qc) * ch[2]);
                const uu = dot(s.v[a], s.v[c]), rua = dot(r, s.v[a]), ruc = dot(r, s.v[c]);
                pairs -= (st * kd[0] + M[a] * M[c] * (PAIR_ALPHA * kd[0] * uu - PAIR_BETA * kd[1] * rua * ruc)) * dR;
            }
            if (p.on && clouds) {
                // Z's source g m_a z and its kernel; the clouds' bare charges; every kernel through μ̄ and h
                const dK = kd[0] * dR, { uA, f: fc } = p.cloud, [z, zK, zmu] = p.z, [, qK, qmu] = p.q;
                pairs += g * z * s.LamZ[c] + g * (zmu * dmu + zK * dK) * (s.LamZ[a] * mc + s.LamZ[c] * b.m);
                pairs += 2 * g * b.m * Mg[c] * uA[0] - g * mc * fc[0];
                pairs += g * (b.m * b.m * Mg[c] + mc * mc * Mg[a]) * (uA[2] * dmu + uA[1] * dK) - g * b.m * mc * (fc[2] * dK + fc[3] * dmu);
                pairs += (Mg[a] * M[c] + M[a] * Mg[c] - 2 * M[a] * M[c]) * (qmu * dmu + qK * dK);
            }
            if (p.on) {
                const dY = yukawaDm(k, kd, p.mu, dmu, dR);
                pairs += g * ky[0] * (s.Lam[c] - mc) + g * dY[0] * (s.Lam[a] * mc + s.Lam[c] * b.m - b.m * mc);
                pairs -= 0.5 * g * s.nu[a] * s.nu[c] * (dY[0] * dot(s.v[a], s.v[c]) - dY[1] * dot(r, s.v[a]) * dot(r, s.v[c]));
                const [q, dqK, dqmu] = gateKernel(K, p.mu);
                pairs += g * q * s.LamV[c] + g * (dqmu * dmu + dqK * kd[0] * dR) * (s.LamV[a] * mc + s.LamV[c] * b.m);
            }
            if (coulomb) {
                const hq = 0.5 * b.q * qc, rva = dot(r, V[a]), rvc = dot(r, V[c]), vv = dot(V[a], V[c]);
                pairs += b.q * qc * kd[0] * dR;
                pairs -= (invGam2 / b.m) * hq * (K * vv + g3 * rva * rvc);
                pairs += hq * (kd[0] * vv + kd[1] * rva * rvc) * dR;
                pairs += s.spin[a].dmu * s.spin[c].mu * g3 + s.spin[a].mu * s.spin[c].mu * kd[1] * dR;
            }
            pairs -= (b.J ?? 0) * (B[c].J ?? 0) * kd[1] * dR;
        }
        return {
            own: s.slopeOwn[a], pairs, body: bodyMassSlope(s.w[a], s.phi[a], s.psi[a], s.spin[a].s),
            m: b.m, q: b.q, w: s.w[a], v: s.v[a], phi: s.phi[a], psi: s.psi[a], lambda: s.lambda[a], kappa: s.kappa[a],
        };
    });
}
