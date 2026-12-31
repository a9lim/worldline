// The compact kernel's force terms are the derivatives of its potential: a slip in one piece's
// polynomial would leave every force off the energy the ledger books, with nothing to show it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { kernel, kernelEnclosed, kernelYukawa, kernelG7 } from '../src/kernel.js';

const h = 2.3, d = 1e-6;
const rs = Array.from({ length: 60 }, (_, i) => 0.02 + i * 0.05);   // inner, middle and outer pieces

test('g3 = −K′/r, g5 = −g3′/r, g7 = −g5′/r, the enclosed fraction r³g3, and 1/r from contact out', () => {
    for (const r of rs) {
        const [K, g3, g5] = kernel(r, h), up = kernel(r + d, h), dn = kernel(r - d, h);
        assert.ok(Math.abs(-(up[0] - dn[0]) / (2 * d) / r - g3) < 1e-6 * Math.max(1, g3), `g3 at r = ${r}`);
        assert.ok(Math.abs(-(up[1] - dn[1]) / (2 * d) / r - g5) < 1e-5 * Math.max(1, g5), `g5 at r = ${r}`);
        assert.ok(Math.abs(-(up[2] - dn[2]) / (2 * d) / r - kernelG7(r, h)) < 1e-4 * Math.max(1, kernelG7(r, h)), `g7 at r = ${r}`);
        assert.ok(Math.abs(kernelEnclosed(r, h) - r ** 3 * g3) < 1e-12, `enclosed at r = ${r}`);
        if (r >= h) assert.ok(Math.abs(K * r - 1) < 1e-15 && Math.abs(g3 * r ** 3 - 1) < 1e-14);
    }
});

test('Yukawa on the kernel: g3 and g5 are its derivatives, e^{−μr}/r from contact out', () => {
    const mu = 0.7, ky = (r) => kernelYukawa(kernel(r, h), mu);
    for (const r of rs) {
        const [KY, g3, g5] = ky(r), up = ky(r + d), dn = ky(r - d);
        assert.ok(Math.abs(-(up[0] - dn[0]) / (2 * d) / r - g3) < 1e-6 * Math.max(1, g3), `g3 at r = ${r}`);
        assert.ok(Math.abs(-(up[1] - dn[1]) / (2 * d) / r - g5) < 1e-5 * Math.max(1, g5), `g5 at r = ${r}`);
        if (r >= h) assert.ok(Math.abs(KY * r * Math.exp(mu * r) - 1) < 1e-14);
    }
});
