// Yukawa's Hamiltonian under Relativity (src/yukawa.js, the CPU copy of the Yukawa terms in
// potentials.wgsl and pair-force.wgsl): the velocity, force and mass slope as implemented are
// H's derivatives, which a finite difference of H checks independently of the closed forms. The
// bodies sit where the dressing is past its hinges (Y and Yv over ½), in contact and within range.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { yukawaEnergy, yukawaVelocity, yukawaForce, yukawaMassSlopes, yukawaState, dressF, dressG } from '../src/yukawa.js';

const close = (a, b, tol, what, scale = Math.abs(b)) => assert.ok(Math.abs(a - b) <= tol * Math.max(scale, 1e-12), `${what}: ${a} vs ${b}`);

const SCENES = [
    // two in contact, a light one beside a heavy one, and a loose one past the cutoff of one pair
    [{ m: 1, x: [0, 0], P: [0.3, -0.1] }, { m: 0.8, x: [1.4, 0.3], P: [-0.2, 0.5] }],
    [{ m: 5, x: [0, 0], P: [0.4, 0] }, { m: 0.3, x: [3.1, 0.6], P: [-0.05, 0.4] }, { m: 1.2, x: [-2, 2.5], P: [0.6, -0.9] }],
    [{ m: 0.6, x: [0, 0], P: [0, 0.2] }, { m: 0.6, x: [5, -1], P: [0.1, 0] }, { m: 2, x: [45, 3], P: [0.5, 0.5] }],
];

test('the dressing is C¹ at its hinges', () => {
    for (const [f, y] of [[dressF, 0.5], [dressG, 0.5]]) {
        const [a, da] = f(y - 1e-9), [b, db] = f(y + 1e-9);
        close(a, b, 1e-8, 'value', 1);
        close(da, db, 1e-6, 'slope', 1);
    }
});

test('v, the force and ∂H/∂m are H’s derivatives', () => {
    const e = 1e-6;
    for (const higgs of [false, true]) {
        const opts = { g: 14, mu0: 0.15, higgs };
        for (const B of SCENES) {
            const s = yukawaState(B, opts);
            assert.ok(Math.max(...s.Y) > 0.5 && Math.max(...s.Yv) > 0.5, 'past the hinges');
            const H = (bs) => yukawaEnergy(bs, opts);
            const vel = yukawaVelocity(B, opts), f = yukawaForce(B, opts), slopes = yukawaMassSlopes(B, opts);
            const bump = (a, key, k, d) => B.map((b, i) => {
                if (i !== a) return b;
                const out = { ...b, x: [...b.x], P: [...b.P] };
                if (key === 'm') { out.m += d; out.baseMass = b.baseMass ?? b.m; } else out[key][k] += d;
                return out;
            });
            for (let a = 0; a < B.length; a++) {
                for (const k of [0, 1]) {
                    const dP = (H(bump(a, 'P', k, e)) - H(bump(a, 'P', k, -e))) / (2 * e);
                    close(vel[a][k], dP, 1e-6, `ẋ[${a}][${k}]`, 1);
                    const dx = (H(bump(a, 'x', k, e)) - H(bump(a, 'x', k, -e))) / (2 * e);
                    close(f[a][k], -dx, 1e-5, `f[${a}][${k}]`, Math.max(1, Math.abs(dx)));
                }
                const dm = (H(bump(a, 'm', 0, e)) - H(bump(a, 'm', 0, -e))) / (2 * e);
                close(slopes[a][0] + slopes[a][1], dm, 1e-5, `∂H/∂m[${a}]`, Math.max(1, Math.abs(dm)));
            }
        }
    }
});

test('the drift stays under c however strong the coupling', () => {
    for (const g of [14, 60]) {
        const B = [{ m: 4, x: [0, 0], P: [3, 1] }, { m: 4, x: [1.2, 0.2], P: [-3, 0.5] }, { m: 0.5, x: [0.5, 1], P: [0, -2] }];
        for (const v of yukawaVelocity(B, { g, mu0: 0.15 })) assert.ok(Math.hypot(...v) < 1, `|ẋ| = ${Math.hypot(...v)}`);
    }
});
