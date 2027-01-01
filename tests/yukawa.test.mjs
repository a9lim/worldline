// Yukawa's Hamiltonian under Relativity, alone and with gravity on the masses it dresses
// (src/near.js, the CPU copy of the near-zone terms in potentials.wgsl and pair-force.wgsl): the
// velocity, force and mass slope as implemented are H's derivatives, which a finite difference of
// H checks independently of the closed forms. The bodies sit where the dressing is past its hinges
// (Y and Yv over ½), in contact and within range; with gravity, charged, in a well deep enough
// that the floor, the shared well and the charges' terms all count.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { dressF, dressG } from '../src/yukawa.js';
import { nearState, nearHamiltonian, ledgerEnergy, nearVelocity, nearForce, massSlopes } from '../src/near.js';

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

// With gravity: the scenes above with charges, and three bodies sharing a well, two of them past
// the floor's hinge (Φ > 1.9). A strong coupling drains the well (M ≈ m/4Y past the hinge caps
// each partner's M K near e^{μ̄ρ}/4g), so the deep one takes g = 0.25 at a shorter range.
const CHARGED = [
    [{ m: 1, q: 0.4, x: [0, 0], P: [0.3, -0.1], J: 0.2 }, { m: 0.8, q: -0.3, x: [1.4, 0.3], P: [-0.2, 0.5], J: -0.1 }],
    [{ m: 5, q: 1, x: [0, 0], P: [0.4, 0], J: 0.5 }, { m: 0.3, q: 0.1, x: [3.1, 0.6], P: [-0.05, 0.4] },
     { m: 1.2, q: -0.5, x: [-2, 2.5], P: [0.6, -0.9], J: 0.3 }],
    [{ m: 2.5, q: 0.3, x: [0, 0], P: [0.2, 0.6], J: 0.4 }, { m: 3, q: 0, x: [0.9, 0.2], P: [-0.5, 0.1] },
     { m: 2.2, q: -0.6, x: [0.3, -1.0], P: [0.3, -0.4], J: -0.3 }],
];

test('v, the force and ∂H/∂m are H’s derivatives, with gravity and without', () => {
    const e = 1e-6;
    const runs = [];
    for (const higgs of [false, true]) {
        for (const B of SCENES) runs.push([B, { yukawa: true, gravity: false, coulomb: false, g: 14, mu0: 0.15, higgs }]);
        for (const [i, B] of CHARGED.entries()) {
            const [g, mu0] = i === 2 ? [0.25, 0.5] : [14, 0.15];
            for (const coulomb of [true, false]) runs.push([B, { yukawa: true, gravity: true, coulomb, g, mu0, higgs }]);
        }
    }
    for (const [B, opts] of runs) {
        const what = `${opts.gravity ? 'gravity' : 'alone'}${opts.coulomb ? ', charged' : ''}${opts.higgs ? ', Higgs' : ''}`;
        const s = nearState(B, opts);
        assert.ok(Math.max(...s.Y) > 0.5 && Math.max(...s.Yv) > 0.5, 'past the hinges');
        const H = (bs) => nearHamiltonian(bs, opts), E = (bs) => ledgerEnergy(bs, opts);
        const vel = nearVelocity(B, opts), f = nearForce(B, opts), slopes = massSlopes(B, opts);
        const bump = (a, key, k, d) => B.map((b, i) => {
            if (i !== a) return b;
            const out = { ...b, x: [...b.x], P: [...b.P] };
            if (key === 'm') { out.m += d; out.baseMass = b.baseMass ?? b.m; } else out[key][k] += d;
            return out;
        });
        for (let a = 0; a < B.length; a++) {
            for (const k of [0, 1]) {
                const dP = (H(bump(a, 'P', k, e)) - H(bump(a, 'P', k, -e))) / (2 * e);
                close(vel[a][k], dP, 1e-6, `ẋ[${a}][${k}], ${what}`, 1);
                const dx = (H(bump(a, 'x', k, e)) - H(bump(a, 'x', k, -e))) / (2 * e);
                close(f[a][k], -dx, 1e-5, `f[${a}][${k}], ${what}`, Math.max(1, Math.abs(dx)));
            }
            const dm = (E(bump(a, 'm', 0, e)) - E(bump(a, 'm', 0, -e))) / (2 * e);
            close(slopes[a].own + slopes[a].pairs, dm, 1e-5, `∂E/∂m[${a}], ${what}`, Math.max(1, Math.abs(dm)));
        }
    }
    // The deep scene reaches the floor
    const deep = nearState(CHARGED[2], { yukawa: true, gravity: true, g: 0.25, mu0: 0.5 });
    assert.ok(Math.max(...deep.phi) > 1.95, `Φ = ${Math.max(...deep.phi)}`);
});

test('without Yukawa the dressing is idle and gravity is metric.js’s', () => {
    const B = CHARGED[1], s = nearState(B, { gravity: true });
    assert.deepEqual(s.M, B.map((b) => b.m));
    for (const l of s.Lam) assert.equal(Math.abs(l), 0);
});

test('the drift stays under c however strong the coupling', () => {
    for (const g of [14, 60]) {
        const B = [{ m: 4, x: [0, 0], P: [3, 1] }, { m: 4, x: [1.2, 0.2], P: [-3, 0.5] }, { m: 0.5, x: [0.5, 1], P: [0, -2] }];
        for (const v of nearVelocity(B, { yukawa: true, gravity: false, coulomb: false, g, mu0: 0.15 })) {
            assert.ok(Math.hypot(...v) < 1, `|ẋ| = ${Math.hypot(...v)}`);
        }
    }
});
