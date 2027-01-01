// Near-zone gravity (src/metric.js, the CPU copy of shared-metric.wgsl): the body's weights and
// velocity are its energy's derivatives, and the motion as implemented is exactly Hamilton's
// equations for the resummed Hamiltonian, which a finite difference of the Hamiltonian itself
// checks independently of the closed forms.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { kernel, bodyRadius } from '../src/kernel.js';
import {
    bodyMetric, metricVel, metricW, metricLapse, bodyEnergy, lambdaKappa,
    pairVelocityLagrangian, pairPositionForce, pairD, pairWeights, driftVel, staticPairForce, canonicalW,
    wellCoefficients, wellChi, wellBackground, wellPairForce,
} from '../src/metric.js';
import { ledgerEnergy, massSlopes } from '../src/near.js';

// Relative to the scale given (or |b|), so a small quantity is held to its own size
const close = (a, b, tol, what, scale = Math.abs(b)) => assert.ok(Math.abs(a - b) <= tol * scale, `${what}: ${a} vs ${b}`);

test('λ, κ, v and the lapse are the energy’s derivatives, under the floor too', () => {
    const e = 1e-6;
    // The last two sit under the floor: N past the horizon at Φ = 2.4, S where Ψ dominates
    for (const [m, q, w, phi, psi] of [[1, 0.3, [0.4, -0.2], 0.1, 0.05], [2.5, -1, [1.3, 0.7], 0.4, -0.3], [0.2, 0, [0, 0], 0.02, 0],
                                       [1.5, 0, [3, -2], 2.4, 0], [0.8, 1, [0.5, 0.1], 0.3, 2.25]]) {
        const [lam, kap] = lambdaKappa(m, q, w, phi, psi);
        close(lam, -(bodyEnergy(m, q, w, phi + e, psi) - bodyEnergy(m, q, w, phi - e, psi)) / (2 * e), 1e-7, 'λ', Math.max(m, Math.abs(lam)));
        close(kap, -(bodyEnergy(m, q, w, phi, psi + e) - bodyEnergy(m, q, w, phi, psi - e)) / (2 * e), 1e-7, 'κ', Math.max(m, Math.abs(kap)));
        const v = metricVel(w, phi, psi);
        for (const k of [0, 1]) {
            const wp = [...w], wm = [...w];
            wp[k] += e; wm[k] -= e;
            close(v[k], (bodyEnergy(m, q, wp, phi, psi) - bodyEnergy(m, q, wm, phi, psi)) / (2 * e * m), 1e-7, 'v', 1);
        }
        const back = metricW(v, phi, psi);
        close(back[0], w[0], 1e-9, 'w round trip', Math.max(1, Math.abs(w[0])));
        const { S, N } = bodyMetric(phi, psi);
        close(metricLapse(w, phi, psi), Math.sqrt((N / S) ** 2 - S * S * (v[0] ** 2 + v[1] ** 2)), 1e-12, 'lapse', 1);
    }
    // Empty space: Newton's half weight, no charge weight
    assert.deepEqual(lambdaKappa(3, 2, [0, 0], 0, 0), [1.5, -0]);
});

// Each body's potentials Φ, Ψ from the others, on the kernel at h = R_a + R_c
function potentials(B) {
    return B.map((a, i) => {
        let phi = 0, psi = 0;
        B.forEach((c, j) => {
            if (i === j) return;
            const K = kernel(Math.hypot(a.x[0] - c.x[0], a.x[1] - c.x[1]), a.R + c.R)[0];
            phi += c.m * K;
            psi += c.q * K;
        });
        return [phi, psi];
    });
}

// The resummed Hamiltonian without Coulomb (Liénard–Wiechert's): each body's energy in the
// others' potentials, less the pairs' velocity terms at the bodies' velocities in the metric,
// plus each pair's shared-well term χK. B[a].w is P_a/m_a.
function hamiltonian(B) {
    const pot = potentials(B), V = B.map((b, a) => metricVel(b.w, pot[a][0], pot[a][1]));
    let H = 0;
    for (let a = 0; a < B.length; a++) {
        H += bodyEnergy(B[a].m, B[a].q, B[a].w, pot[a][0], pot[a][1]);
        for (let c = a + 1; c < B.length; c++) {
            const ro = [B[a].x[0] - B[c].x[0], B[a].x[1] - B[c].x[1]], h = B[a].R + B[c].R;
            H -= pairVelocityLagrangian(ro, V[a], V[c], B[a].m, B[c].m, h);
            const K = kernel(Math.hypot(...ro), h)[0], [pb, qb] = wellBackground(B[a], B[c], pot[a], pot[c], K);
            H += wellChi(B[a].m, B[a].q, B[c].m, B[c].q, pb, qb)[0] * K;
        }
    }
    return H;
}

test('the implemented motion is Hamilton’s equations for the resummed Hamiltonian', () => {
    // Three charged bodies, one pair inside contact, strong enough fields that every term counts;
    // then four sharing a well near Φ ≈ 1.3, where the shared well's terms outweigh the rest of the
    // static force and turn it
    const sets = [[
        { m: 0.3, q: 0.12, x: [0, 0], w: [0.05, 0.12] },
        { m: 0.15, q: -0.07, x: [0.8, 0.4], w: [-0.25, 0.04] },
        { m: 0.08, q: 0.04, x: [-2, 2.5], w: [0.1, -0.35] },
    ], [
        { m: 1.2, q: 0.3, x: [0, 0], w: [0.1, -0.2] },
        { m: 0.9, q: -0.2, x: [1.7, 0.6], w: [-0.3, 0.15] },
        { m: 1.0, q: 0.1, x: [-0.8, 1.9], w: [0.2, 0.25] },
        { m: 0.6, q: 0, x: [0.9, -1.6], w: [0, -0.4] },
    ]];
    for (const set of sets) {
        const B = set.map((b) => ({ ...b, R: bodyRadius(b.m) }));
        const pot = potentials(B);
        const U = B.map((b, a) => metricVel(b.w, pot[a][0], pot[a][1]));
        const pairK = (a, c) => kernel(Math.hypot(B[a].x[0] - B[c].x[0], B[a].x[1] - B[c].x[1]), B[a].R + B[c].R)[0];
        const chiOf = (a, c) => {
            const K = pairK(a, c), [pb, qb] = wellBackground(B[a], B[c], pot[a], pot[c], K);
            return wellChi(B[a].m, B[a].q, B[c].m, B[c].q, pb, qb);
        };
        // Each body's D, then its weights: the one-body part, the pairs' share, less the well's ξ, η
        const Ds = B.map((b, a) => {
            const D = [0, 0];
            B.forEach((c, j) => {
                if (j === a) return;
                const d = pairD([b.x[0] - c.x[0], b.x[1] - c.x[1]], U[j], c.m, b.R + c.R);
                D[0] += d[0];
                D[1] += d[1];
            });
            return D;
        });
        const LK = B.map((b, a) => {
            const one = lambdaKappa(b.m, b.q, b.w, pot[a][0], pot[a][1]), pair = pairWeights(b.m, b.w, pot[a][0], pot[a][1], Ds[a]);
            let xi = 0, eta = 0;
            B.forEach((c, j) => {
                if (j === a) return;
                const K = pairK(a, j), chi = chiOf(a, j);
                xi += 0.5 * K * chi[1];
                eta += 0.5 * K * chi[2];
            });
            return [one[0] + pair[0] - xi, one[1] + pair[1] - eta];
        });
        const e = 1e-6;
        for (let a = 0; a < B.length; a++) {
            // Implemented: the weighted static sum, the pairs' position force and the well's own;
            // the drift velocity
            const F = [0, 0];
            let scale = 0;
            for (let c = 0; c < B.length; c++) {
                if (c === a) continue;
                const h = B[a].R + B[c].R;
                const rs = [B[c].x[0] - B[a].x[0], B[c].x[1] - B[a].x[1]], ro = [-rs[0], -rs[1]];
                const fs = staticPairForce(rs, h, { m: B[a].m, q: B[a].q, lambda: LK[a][0], kappa: LK[a][1] },
                                           { m: B[c].m, q: B[c].q, lambda: LK[c][0], kappa: LK[c][1] });
                const fp = pairPositionForce(ro, U[a], U[c], B[a].m, B[c].m, h);
                const fw = wellPairForce(rs, h, B[a], B[c], chiOf(a, c));
                for (const k of [0, 1]) F[k] += fs[k] + fp[k] + fw[k];
                scale = Math.max(scale, Math.hypot(...fs));
            }
            const V = driftVel(B[a].w, pot[a][0], pot[a][1], Ds[a]);
            for (let k = 0; k < 2; k++) {
                const at = (dx, dw) => hamiltonian(B.map((b, i) => (i === a
                    ? { ...b, x: b.x.map((x, j) => x + (j === k ? dx : 0)), w: b.w.map((w, j) => w + (j === k ? dw : 0)) } : b)));
                const dHdx = (at(e, 0) - at(-e, 0)) / (2 * e);
                const dHdP = (at(0, e) - at(0, -e)) / (2 * e * B[a].m);
                close(F[k], -dHdx, 1e-6, `force on body ${a} of ${B.length}, axis ${k}`, scale);
                close(V[k], dHdP, 1e-6, `velocity of body ${a} of ${B.length}, axis ${k}`, 1);
            }
        }
    }
});

// The Higgs's charge is m′(φ)·∂E/∂m (DERIVATIONS §5): the body's own slope and the pairs' shares,
// against a finite difference of the booked energy in one body's mass at fixed momenta P = m w and
// spins J, its radius ∛m moving with it. Three charged, spinning bodies with one pair in contact;
// four sharing a well near Φ ≈ 1.3, where the well's own terms are most of the slope; four fast
// ones past the floor; with Coulomb and without
test('the mass’s slope is the booked energy’s ∂E/∂m at fixed momenta and spins', () => {
    const sets = [[
        { m: 0.3, q: 0.12, x: [0, 0], P: [0.015, 0.036], J: 0.02 },
        { m: 0.15, q: -0.07, x: [0.8, 0.4], P: [-0.0375, 0.006], J: -0.01 },
        { m: 0.08, q: 0.04, x: [-2, 2.5], P: [0.008, -0.028], J: 0.005 },
    ], [
        { m: 1.2, q: 0.3, x: [0, 0], P: [0.12, -0.24], J: 0.3 },
        { m: 0.9, q: -0.2, x: [1.7, 0.6], P: [-0.27, 0.135], J: -0.2 },
        { m: 1.0, q: 0.1, x: [-0.8, 1.9], P: [0.2, 0.25], J: 0.1 },
        { m: 0.6, q: 0, x: [0.9, -1.6], P: [0, -0.24], J: 0.4 },
    ], [
        { m: 1.5, q: 0.4, x: [0, 0], P: [0.9, -0.6], J: 0.5 },
        { m: 1.1, q: -0.5, x: [1.2, 0.5], P: [-1.2, 0.8], J: -0.4 },
        { m: 0.7, q: 0.2, x: [-0.6, 1.3], P: [0.5, 0.9], J: 0.2 },
        { m: 0.9, q: 0, x: [0.4, -1.1], P: [-0.3, -1.0], J: 0.6 },
    ]];
    for (const [n, B] of sets.entries()) {
        for (const coulomb of [true, false]) {
            const S = massSlopes(B, { coulomb });
            B.forEach((b, a) => {
                const e = 1e-6 * b.m;
                const at = (dm) => ledgerEnergy(B.map((c, i) => (i === a ? { ...c, m: c.m + dm } : c)), { coulomb });
                const want = (at(e) - at(-e)) / (2 * e);
                close(S[a].own + S[a].pairs, want, 1e-8, `∂E/∂m of body ${a} of set ${n}${coulomb ? '' : ' without Coulomb'}`, 1);
            });
        }
    }
});

test('the shared well: the coefficients’ slopes, GR’s shell pair, and zero for extremal bodies', () => {
    const e = 1e-6;
    // Slopes against a finite difference, the last two under the floor
    for (const [phi, psi] of [[0.2, 0.1], [1.1, -0.4], [0.7, 0], [2.3, 0.2], [0.3, 2.2]]) {
        const W = wellCoefficients(phi, psi), Wp = wellCoefficients(phi + e, psi), Wm = wellCoefficients(phi - e, psi);
        const Wq = wellCoefficients(phi, psi + e), Wn = wellCoefficients(phi, psi - e);
        for (const c of ['A', 'B', 'C']) {
            const sc = Math.max(1, Math.abs(W[c][1]), Math.abs(W[c][2]));
            close(W[c][1], (Wp[c][0] - Wm[c][0]) / (2 * e), 1e-6, `∂${c}/∂Φ at ${phi}, ${psi}`, sc);
            close(W[c][2], (Wq[c][0] - Wn[c][0]) / (2 * e), 1e-6, `∂${c}/∂Ψ at ${phi}, ${psi}`, sc);
        }
    }
    // A pair at rest in a background Φ₀, Ψ₀ (the inside of a static shell): the linear term in
    // their kernel K of h_a + h_b + q_a q_b K (Coulomb) + χK is GR's (N₀/S₀²)(q_a q_b − m_a m_b)
    for (const [phi0, psi0, ma, qa, mb, qb] of [[0.3, 0, 1, 0, 0.5, 0], [1.4, 0, 0.7, 0, 0.3, 0], [1.85, 0, 1, 0, 1, 0],
                                                [0.6, 0.4, 0.8, 0.5, 0.4, -0.3], [1.2, -0.7, 0.5, -0.2, 0.9, 0.6]]) {
        const E = (K) => {
            const pa = [phi0 + mb * K, psi0 + qb * K], pb = [phi0 + ma * K, psi0 + qa * K];
            const [bp, bq] = wellBackground({ m: ma, q: qa }, { m: mb, q: qb }, pa, pb, K);
            return bodyEnergy(ma, qa, [0, 0], pa[0], pa[1]) + bodyEnergy(mb, qb, [0, 0], pb[0], pb[1])
                 + qa * qb * K + wellChi(ma, qa, mb, qb, bp, bq)[0] * K;
        };
        const { S, N } = bodyMetric(phi0, psi0);
        const k = 1e-5, got = (E(k) - E(-k)) / (2 * k), want = (N / (S * S)) * (qa * qb - ma * mb);
        close(got, want, 1e-6, `shell pair at Φ₀ = ${phi0}, Ψ₀ = ${psi0}`, Math.abs(ma * mb));
    }
    // Empty space and extremal backgrounds carry no correction
    for (const c of Object.values(wellCoefficients(0, 0))) assert.deepEqual(c.map(Math.abs), [0, 0, 0]);
    for (const phi of [0.3, 1, 1.8]) {
        const chi = wellChi(0.7, 0.7, 0.4, 0.4, phi, phi);
        close(chi[0], 0, 1e-12, `extremal χ at Φ̄ = Ψ̄ = ${phi}`, 1);
    }
});

test('one body about a mass: the circular orbit’s lapse is Schwarzschild’s √(1 − 3M/R)', () => {
    // A test body m about M at rest: the static force (λ_test·M + λ_M·m)·g3·r holds the circular
    // geodesic of isotropic Schwarzschild, |dp/dt| = |p|·Ω, and the pairs’ terms vanish (v_M = 0)
    const M = 1, m = 1e-6;
    for (const r of [6, 20, 200]) {
        const phi = M / r, { S, N } = bodyMetric(phi, 0);
        // Circular geodesic in isotropic coordinates: A′ = (B r²)′ Ω²
        const A = (rr) => ((1 - M / (2 * rr)) / (1 + M / (2 * rr))) ** 2, Bf = (rr) => (1 + M / (2 * rr)) ** 4;
        const d = 1e-5, Ap = (A(r + d) - A(r - d)) / (2 * d), Br2p = (Bf(r + d) * (r + d) ** 2 - Bf(r - d) * (r - d) ** 2) / (2 * d);
        const om = Math.sqrt(Ap / Br2p), v = [0, r * om], w = metricW(v, phi, 0);
        const lamT = lambdaKappa(m, 0, w, phi, 0)[0], lamM = lambdaKappa(M, 0, [0, 0], m / r, 0)[0];
        const F = (lamT * M + lamM * m) * kernel(r, 0)[1] * r;
        const pTurn = m * Math.hypot(w[0], w[1]) * om;
        close(F, pTurn, 1e-5, `circular force at r = ${r}`);
        const R = r * (1 + M / (2 * r)) ** 2;
        close(metricLapse(w, phi, 0), Math.sqrt(1 - 3 * M / R), 1e-7, `lapse at r = ${r}`);
        assert.ok(S > 0 && N > 0);
    }
});

test('canonicalW launches each body at the velocity asked', () => {
    const B = [
        { m: 0.3, q: 0.1, x: [0, 0], v: [0.05, 0.3] },
        { m: 0.2, q: 0, x: [1.5, 0.4], v: [-0.2, -0.25] },
        { m: 0.1, q: -0.1, x: [-2, 2], v: [0.1, -0.1] },
    ].map((b) => ({ ...b, R: bodyRadius(b.m) }));
    const W = canonicalW(B), pot = potentials(B), U = W.map((w, i) => metricVel(w, pot[i][0], pot[i][1]));
    B.forEach((a, i) => {
        const D = [0, 0];
        B.forEach((c, j) => {
            if (i === j) return;
            const d = pairD([a.x[0] - c.x[0], a.x[1] - c.x[1]], U[j], c.m, a.R + c.R);
            D[0] += d[0];
            D[1] += d[1];
        });
        const v = driftVel(W[i], pot[i][0], pot[i][1], D);
        close(v[0], a.v[0], 1e-12, `body ${i} vx`, 1);
        close(v[1], a.v[1], 1e-12, `body ${i} vy`, 1);
    });
});
