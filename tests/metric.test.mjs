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
} from '../src/metric.js';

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
// others' potentials, less the pairs' velocity terms at the bodies' velocities in the metric.
// B[a].w is P_a/m_a.
function hamiltonian(B) {
    const pot = potentials(B), V = B.map((b, a) => metricVel(b.w, pot[a][0], pot[a][1]));
    let H = 0;
    for (let a = 0; a < B.length; a++) {
        H += bodyEnergy(B[a].m, B[a].q, B[a].w, pot[a][0], pot[a][1]);
        for (let c = a + 1; c < B.length; c++) {
            const ro = [B[a].x[0] - B[c].x[0], B[a].x[1] - B[c].x[1]];
            H -= pairVelocityLagrangian(ro, V[a], V[c], B[a].m, B[c].m, B[a].R + B[c].R);
        }
    }
    return H;
}

test('the implemented motion is Hamilton’s equations for the resummed Hamiltonian', () => {
    // Three charged bodies, one pair inside contact; strong enough fields that every term counts
    const B = [
        { m: 0.3, q: 0.12, x: [0, 0], w: [0.05, 0.12] },
        { m: 0.15, q: -0.07, x: [0.8, 0.4], w: [-0.25, 0.04] },
        { m: 0.08, q: 0.04, x: [-2, 2.5], w: [0.1, -0.35] },
    ].map((b) => ({ ...b, R: bodyRadius(b.m) }));
    const pot = potentials(B);
    const U = B.map((b, a) => metricVel(b.w, pot[a][0], pot[a][1]));
    // Each body's D, then its weights: the one-body part and the pairs' share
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
        return [one[0] + pair[0], one[1] + pair[1]];
    });
    const e = 1e-6;
    for (let a = 0; a < B.length; a++) {
        // Implemented: the weighted static sum and the pairs' position force; the drift velocity
        const F = [0, 0];
        let scale = 0;
        for (let c = 0; c < B.length; c++) {
            if (c === a) continue;
            const h = B[a].R + B[c].R;
            const rs = [B[c].x[0] - B[a].x[0], B[c].x[1] - B[a].x[1]], ro = [-rs[0], -rs[1]];
            const fs = staticPairForce(rs, h, { m: B[a].m, q: B[a].q, lambda: LK[a][0], kappa: LK[a][1] },
                                       { m: B[c].m, q: B[c].q, lambda: LK[c][0], kappa: LK[c][1] });
            const fp = pairPositionForce(ro, U[a], U[c], B[a].m, B[c].m, h);
            for (const k of [0, 1]) F[k] += fs[k] + fp[k];
            scale = Math.max(scale, Math.hypot(...fs));
        }
        const V = driftVel(B[a].w, pot[a][0], pot[a][1], Ds[a]);
        for (let k = 0; k < 2; k++) {
            const at = (dx, dw) => hamiltonian(B.map((b, i) => (i === a
                ? { ...b, x: b.x.map((x, j) => x + (j === k ? dx : 0)), w: b.w.map((w, j) => w + (j === k ? dw : 0)) } : b)));
            const dHdx = (at(e, 0) - at(-e, 0)) / (2 * e);
            const dHdP = (at(0, e) - at(0, -e)) / (2 * e * B[a].m);
            close(F[k], -dHdx, 1e-6, `force on body ${a}, axis ${k}`, scale);
            close(V[k], dHdP, 1e-6, `velocity of body ${a}, axis ${k}`, 1);
        }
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
