/**
 * The scalar fields' half of GPUPhysics: the Higgs and dilaton grids' deposition, their joint
 * Störmer–Verlet step, the forces they put on the bodies, grid gravity (the Φ convolution by
 * FFT), Hubble friction, the quench's bath and the field ledger, and the
 * scenes' handles on them (setField, setHiggsQuench, readHiggsField).
 *
 * The methods share GPUPhysics' state through `this`, and installFieldMethods() defines them on
 * its prototype, so a call reads the same either side of the file boundary.
 */
import { FIELD_GRID_RES } from './gpu-buffers.js';
import { SHEET_THICKNESS_SQ, HIGGS_MASS_FLOOR } from '../config.js';
import { fft2d } from '../fft.js';

const _fieldUniformData = new ArrayBuffer(256);
const _fieldUniformF32 = new Float32Array(_fieldUniformData);
const _fieldUniformU32 = new Uint32Array(_fieldUniformData);
const _fieldLedgerData = new ArrayBuffer(64);       // field-ledger.wgsl LedgerUniforms
const _fieldLedgerF32 = new Float32Array(_fieldLedgerData);
const _fieldLedgerU32 = new Uint32Array(_fieldLedgerData);
const FFT_PARAM_STRIDE = 256;
const _FIELD_GRID_SQ = 128 * 128; // GPU_SCALAR_GRID² (max supported)
const _vacuumFieldData = new Float32Array(_FIELD_GRID_SQ); // Higgs VEV=1 upload
const _greenHatUploadData = new Float32Array(_FIELD_GRID_SQ * 2);

const FieldMethods = {
    /**
     * Initialize field buffers to vacuum values.
     * Higgs VEV = 1.0, Dilaton vacuum = 0.0. All other arrays zeroed.
     */
    _initFieldToVacuum(which) {
        const gridSq = FIELD_GRID_RES * FIELD_GRID_RES;
        const fb = which === 'higgs' ? this._higgsBuffers : this._dilatonBuffers;
        if (!fb) return;

        // G15: Use encoder.clearBuffer() for zero-fills (8 writeBuffer calls → 1 encoder submit).
        // clearBuffer() executes within the command buffer timeline (no queue-time ordering issues).
        const enc = this.device.createCommandEncoder({ label: `${which}-field-reset` });
        enc.clearBuffer(fb.fieldDot);
        enc.clearBuffer(fb.source);
        this.device.queue.submit([enc.finish()]);
        this._resetGravityGrid();

        // Write non-zero vacuum value for the main field array (Higgs VEV=1, Dilaton=0).
        // Dilaton vacuum is zero — covered by clearBuffer above, so skip the writeBuffer.
        if (which === 'higgs') {
            _vacuumFieldData.fill(1.0, 0, gridSq);
            this.device.queue.writeBuffer(fb.field, 0, _vacuumFieldData, 0, gridSq);
        } else {
            // Dilaton field vacuum = 0 — use a second encoder clearBuffer to stay consistent
            const enc2 = this.device.createCommandEncoder({ label: 'dilaton-field-clear' });
            enc2.clearBuffer(fb.field);
            this.device.queue.submit([enc2.finish()]);
        }
    },

    /** Zero the gravity grid and forget the previous metric potential. */
    _resetGravityGrid() {
        const g = this._gravGrid;
        if (!g) return;
        const enc = this.device.createCommandEncoder({ label: 'grav-grid-reset' });
        for (const key of ['phiF', 'metricPhi', 'metricPhiPrev', 'massGrid']) {
            enc.clearBuffer(g[key]);
        }
        this.device.queue.submit([enc.finish()]);
        this._metricPrimed = false;
    },

    /**
     * Write FieldUniforms to a target buffer.
     * When fieldType >= 0, writes to per-field buffer (higgs=0, dilaton=1).
     * When fieldType < 0, writes to shared field uniform buffer (fieldType defaults to 0).
     * @param {number} dt
     * @param {number} [fieldType=-1] - -1=shared buffer, 0=higgs, 1=dilaton
     */
    _writeFieldUniforms(dt, fieldType = -1) {
        const buf = fieldType < 0
            ? this._fieldUniformBuffer
            : (fieldType === 0 ? this._higgsUniformBuffer : this._dilatonUniformBuffer);
        if (!buf) return;
        const f = _fieldUniformF32;
        const u = _fieldUniformU32;
        // Must match FieldUniforms struct in field-common.wgsl exactly:
        f[0] = dt;
        f[1] = this.domainW;
        f[2] = this.domainH;
        u[3] = this.boundaryMode;
        u[4] = this.topologyMode;
        f[5] = this._higgsMass;
        f[6] = this._higgsCoupling;
        f[7] = HIGGS_MASS_FLOOR;
        // How far ahead a body's coupling looks for its stiffness: the readback's lag, two steps
        f[8] = 2 * (this._stepSpan || 0);
        f[9] = this._dilatonMass;
        f[10] = this._dilatonCoupling;
        u[11] = this._higgsEnabled ? 1 : 0;
        u[12] = this._dilatonEnabled ? 1 : 0;
        u[13] = this._coulombEnabled ? 1 : 0;
        u[14] = this._yukawaEnabled ? 1 : 0;
        u[15] = this._gravityEnabled ? 1 : 0;
        u[16] = this._relativityEnabled ? 1 : 0;
        u[17] = this._blackHoleEnabled ? 1 : 0;
        u[18] = this.aliveCount;
        // gravAccumulate: the dilaton's energy adds to the Higgs's in the gravity FFT input
        u[19] = fieldType === 1 && this._higgsEnabled ? 1 : 0;
        u[20] = fieldType < 0 ? 0 : fieldType;
        // Precomputed cell dimensions (G17: avoids per-thread division in shaders)
        const cellW = this.domainW / FIELD_GRID_RES;
        const cellH = this.domainH / FIELD_GRID_RES;
        f[21] = cellW;
        f[22] = cellH;
        f[23] = 1 / (cellW * cellW);
        f[24] = 1 / (cellH * cellH);
        f[25] = this._frameH ?? 0;
        f[26] = this.scaleA;
        f[27] = 1 / this.scaleA;
        u[28] = 0;
        const q = this._higgsQuench;
        f[29] = this.higgsQuenchEpsilon;
        f[30] = q ? q.noise : 0;
        u[31] = this._noiseSeed;
        f[32] = Math.exp(-1.5 * (this._frameH ?? 0) * dt);
        this.device.queue.writeBuffer(buf, 0, _fieldUniformData);
    },

    /**
     * Ensure deposit bind groups exist for a given field.
     */
    _ensureDepositBindGroups(which) {
        if (this._fieldDepositBGs[which]) return;
        const fb = which === 'higgs' ? this._higgsBuffers : this._dilatonBuffers;
        if (!fb || !this._fieldDeposit) return;
        const b = this.buffers;
        const dep = this._fieldDeposit;

        // Group 0: packed particle state + aux metadata
        const g0 = this.device.createBindGroup({
            label: `fieldDeposit_g0_${which}`,
            layout: dep.bindGroupLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: b.particleState } },
                { binding: 1, resource: { buffer: b.particleAux } },
            ],
        });

        // Use per-field uniform buffer
        const uBuf = which === 'higgs' ? this._higgsUniformBuffer : this._dilatonUniformBuffer;

        // Group 1: atomicGrid + target grid + uniforms (for source deposition)
        const g1Source = this.device.createBindGroup({
            label: `fieldDeposit_g1_source_${which}`,
            layout: dep.bindGroupLayouts[1],
            entries: [
                { binding: 0, resource: { buffer: this._atomicGrid } },
                { binding: 1, resource: { buffer: fb.source } },
                { binding: 2, resource: { buffer: uBuf } },
            ],
        });

        // Group 1 for superradiance fieldDot impulse (dilaton only)
        const g1FieldDot = this.device.createBindGroup({
            label: `fieldDeposit_g1_fieldDot_${which}`,
            layout: dep.bindGroupLayouts[1],
            entries: [
                { binding: 0, resource: { buffer: this._atomicGrid } },
                { binding: 1, resource: { buffer: fb.fieldDot } },
                { binding: 2, resource: { buffer: uBuf } },
            ],
        });

        // Group 2: dilatonSq (superradiance's stimulated amplification), and for the Higgs's
        // source allForces (each body's ∂E/∂m), derived (the drift's velocity, for its midpoint)
        // and the field itself (m′(φ) as it stands); the dilaton's group binds its own field there
        const g2 = this.device.createBindGroup({
            label: `fieldDeposit_g2_${which}`,
            layout: dep.bindGroupLayouts[2],
            entries: [
                { binding: 0, resource: { buffer: b.dilatonSq } },
                { binding: 1, resource: { buffer: b.allForces } },
                { binding: 2, resource: { buffer: b.derived } },
                { binding: 3, resource: { buffer: fb.field } },
            ],
        });

        this._fieldDepositBGs[which] = { g0, g1Source, g1FieldDot, g2 };
    },

    /**
     * Ensure evolve bind groups exist for a given field.
     */
    _ensureEvolveBindGroups(which) {
        if (this._fieldEvolveBGs[which]) return;
        const fb = which === 'higgs' ? this._higgsBuffers : this._dilatonBuffers;
        if (!fb || !this._fieldEvolve) return;

        // Use per-field uniform buffer to avoid encoder split when both fields active
        const uBuf = which === 'higgs' ? this._higgsUniformBuffer : this._dilatonUniformBuffer;

        // Other field's buffer for portal coupling (or dummy zeros if not allocated)
        const otherFb = which === 'higgs' ? this._dilatonBuffers : this._higgsBuffers;
        const otherFieldBuf = otherFb ? otherFb.field : this._dummyFieldBuffer;

        const g = this._gravGrid;
        const entries = [
            fb.field, fb.fieldDot, otherFieldBuf, fb.source,
            g.metricPhi, null, null, null, uBuf,
        ].map((buffer, binding) => ({ binding, resource: { buffer } })).filter(e => e.resource.buffer);
        this._fieldEvolveBGs[which] = this.device.createBindGroup({
            label: `fieldEvolve_${which}`,
            layout: this._fieldEvolve.evolveBindGroupLayouts[0],
            entries,
        });
    },

    /** Gravity-grid bind groups: the full grid group, the per-field pack groups, and FFT. */
    _ensureGravityBindGroups() {
        if (this._gravBGs) return;
        const g = this._gravGrid;
        const grav = this._fieldGravity;
        const fft = this._fftPipelines;
        if (!g || !grav || !fft) return;
        const bg = (label, layout, buffers) => this.device.createBindGroup({
            label, layout,
            entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
        });

        // Each field's group carries the other for the portal (the Higgs's pass counts it)
        const fieldBG = (fb, other) => fb ? bg('grav_field', grav.fieldLayout,
            [fb.field, fb.fieldDot, other ? other.field : this._dummyFieldBuffer]) : null;
        const packBG = (label, uBuf) => this.device.createBindGroup({
            label, layout: grav.packLayout,
            entries: [[0, uBuf], [1, g.fftA], [3, g.metricPhi], [4, g.metricPhiPrev]]
                .map(([binding, buffer]) => ({ binding, resource: { buffer } })),
        });
        this._gravBGs = {
            grid: bg('grav_grid', grav.gridLayout, [
                this._fieldUniformBuffer, g.fftA, g.phiF, g.metricPhi, g.metricPhiPrev, g.massGrid,
            ]),
            packHiggs: packBG('grav_pack_higgs', this._higgsUniformBuffer),
            packDilaton: packBG('grav_pack_dilaton', this._dilatonUniformBuffer),
            higgs: fieldBG(this._higgsBuffers, this._dilatonBuffers),
            dilaton: fieldBG(this._dilatonBuffers, this._higgsBuffers),
            massDeposit: bg('grav_mass_deposit', this._fieldDeposit.bindGroupLayouts[1],
                [this._atomicGrid, g.massGrid, this._fieldUniformBuffer]),
        };

        if (!this._fftParamsBuffer) {
            // Every butterfly stage's parameters, written once. Selected per pass by
            // dynamic offset, so all stages in one encoder see their own values.
            const N = FIELD_GRID_RES;
            const logN = Math.log2(N);
            const data = new ArrayBuffer(4 * logN * FFT_PARAM_STRIDE);
            for (let inv = 0; inv < 2; inv++) {
                for (let axis = 0; axis < 2; axis++) {
                    for (let st = 0; st < logN; st++) {
                        const base = ((inv * 2 + axis) * logN + st) * FFT_PARAM_STRIDE;
                        const u32 = new Uint32Array(data, base, 8);
                        const i32 = new Int32Array(data, base, 8);
                        const f32 = new Float32Array(data, base, 8);
                        u32[0] = 1 << st;                  // stageLen
                        i32[1] = inv ? 1 : -1;             // direction
                        u32[2] = axis;
                        u32[3] = N;
                        f32[4] = 1 / N;                    // invN
                        u32[5] = inv && st === logN - 1 ? 1 : 0; // normalize on each axis's last stage
                    }
                }
            }
            this._fftParamsBuffer = this.device.createBuffer({
                label: 'fftParams', size: data.byteLength,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            this.device.queue.writeBuffer(this._fftParamsBuffer, 0, data);
        }
        const paramsBinding = { buffer: this._fftParamsBuffer, size: 32 };
        this._fftBGs = {
            g0_AB: this.device.createBindGroup({
                label: 'fft_g0_AB', layout: fft.bindGroupLayouts[0],
                entries: [
                    { binding: 0, resource: { buffer: g.fftA } },
                    { binding: 1, resource: { buffer: g.fftB } },
                    { binding: 2, resource: paramsBinding },
                ],
            }),
            g0_BA: this.device.createBindGroup({
                label: 'fft_g0_BA', layout: fft.bindGroupLayouts[0],
                entries: [
                    { binding: 0, resource: { buffer: g.fftB } },
                    { binding: 1, resource: { buffer: g.fftA } },
                    { binding: 2, resource: paramsBinding },
                ],
            }),
            g1Green: this.device.createBindGroup({
                label: 'fft_g1_green', layout: fft.bindGroupLayouts[1],
                entries: [{ binding: 0, resource: { buffer: g.greenHat } }],
            }),
        };
    },

    /**
     * Upload the sheet Green's function Ĝ for G(r) = -1/√(r² + ℓ²), once per domain. It is
     * built on the comoving grid (field-gravity.wgsl scales by 1/a), and it drops k = 0: the
     * circular convolution solves on the torus, where the mean density has no potential (on
     * the cosmos's 128-wide torus its false vacuum's put Φ near −30, past the metric's clamp).
     */
    _uploadGreenHat() {
        const key = `${this.comovingW},${this.comovingH}`;
        if (this._greenHatKey === key) return;
        this._greenHatKey = key;
        this._metricPrimed = false; // the potential's scale just changed

        const N = FIELD_GRID_RES;
        const N2 = N * N;
        const re = new Float64Array(N2);
        const im = new Float64Array(N2);
        const cellW = this.comovingW / N;
        const cellH = this.comovingH / N;

        // Wrapped indices: the circular convolution treats the grid as periodic
        for (let iy = 0; iy < N; iy++) {
            for (let ix = 0; ix < N; ix++) {
                const dx = (ix <= N / 2 ? ix : ix - N) * cellW;
                const dy = (iy <= N / 2 ? iy : iy - N) * cellH;
                re[iy * N + ix] = -1 / Math.sqrt(dx * dx + dy * dy + SHEET_THICKNESS_SQ);
            }
        }
        fft2d(re, im, N, false);
        re[0] = 0; im[0] = 0;
        for (let i = 0; i < N2; i++) {
            _greenHatUploadData[i * 2] = re[i];
            _greenHatUploadData[i * 2 + 1] = im[i];
        }
        this.device.queue.writeBuffer(this._gravGrid.greenHat, 0, _greenHatUploadData, 0, N2 * 2);
    },

    /** FFT convolution of gravGrid.fftA with Ĝ, in place (result back in fftA). */
    _dispatchFFTConvolve(encoder) {
        const fft = this._fftPipelines;
        const bgs = this._fftBGs;
        const N = FIELD_GRID_RES;
        const logN = Math.log2(N);
        const elemWG = Math.ceil(N * N / 256);
        let inA = true;
        const butterfly = (inv, axis, st) => {
            const p = encoder.beginComputePass({ label: `fft_${inv ? 'inv' : 'fwd'}_${axis}_${st}` });
            p.setPipeline(fft.fftButterfly);
            p.setBindGroup(0, inA ? bgs.g0_AB : bgs.g0_BA, [((inv * 2 + axis) * logN + st) * FFT_PARAM_STRIDE]);
            p.dispatchWorkgroups(elemWG);
            p.end();
            inA = !inA;
        };
        for (let axis = 0; axis < 2; axis++) for (let st = 0; st < logN; st++) butterfly(0, axis, st);
        {
            // 2·logN stages is even, so the spectrum is back in fftA
            const p = encoder.beginComputePass({ label: 'fft_complexMul' });
            p.setPipeline(fft.complexMultiply);
            p.setBindGroup(0, bgs.g0_AB, [0]);
            p.setBindGroup(1, bgs.g1Green);
            p.dispatchWorkgroups(elemWG);
            p.end();
        }
        for (let axis = 0; axis < 2; axis++) for (let st = 0; st < logN; st++) butterfly(1, axis, st);
    },

    _gravPass(encoder, label, pipeline, groups) {
        const gridWG = Math.ceil(FIELD_GRID_RES / 8);
        const p = encoder.beginComputePass({ label });
        p.setPipeline(pipeline);
        groups.forEach((g, i) => p.setBindGroup(i, g));
        p.dispatchWorkgroups(gridWG, gridWG);
        p.end();
    },

    /**
     * Grid gravity (field-gravity.wgsl), at the end of the substep, after the Higgs has set each
     * mass, so the state between substeps is one energy's: the bodies' mass deposited and
     * convolved into the metric Φ the fields evolve in, each field's φ̇ carried at fixed π
     * through Φ's change since the last substep, and, with bodies, the fields' active mass
     * convolved into the Φ_F they feel in the next.
     */
    _dispatchFieldGravity(encoder) {
        if (!this._gravityEnabled || !this._phase5Ready || !this._fieldDeposit) return;
        const fields = [];
        if (this._higgsEnabled && this._higgsBuffers) fields.push('higgs');
        if (this._dilatonEnabled && this._dilatonBuffers) fields.push('dilaton');
        if (fields.length === 0) return;
        this._ensureGravityBindGroups();
        this._ensureDepositBindGroups(fields[0]);
        const grav = this._fieldGravity;
        const bgs = this._gravBGs;
        const g = this._gravGrid;
        if (!bgs) return;
        this._uploadGreenHat();
        const groups = { higgs: [bgs.packHiggs, bgs.higgs], dilaton: [bgs.packDilaton, bgs.dilaton] };
        const depositG0 = this._fieldDepositBGs[fields[0]].g0;
        const gridWG = Math.ceil(FIELD_GRID_RES / 8);

        if (this.aliveCount > 0) {
            const p = encoder.beginComputePass({ label: 'depositMass' });
            p.setPipeline(this._fieldDeposit.depositMass);
            p.setBindGroup(0, depositG0);
            p.setBindGroup(1, bgs.massDeposit);
            p.dispatchWorkgroups(Math.ceil(this.aliveCount / 256));
            p.end();
        }
        {
            const p = encoder.beginComputePass({ label: 'finalizeMass' });
            p.setPipeline(this._fieldDeposit.finalizeDeposit);
            p.setBindGroup(0, depositG0);
            p.setBindGroup(1, bgs.massDeposit);
            p.dispatchWorkgroups(gridWG, gridWG);
            p.end();
        }
        this._gravPass(encoder, 'packMass', grav.packMass, [bgs.grid]);
        this._dispatchFFTConvolve(encoder);
        this._gravPass(encoder, 'unpackMetric', grav.unpackMetric, [bgs.grid]);
        // A first potential (or one on a new domain) has nothing to carry φ̇ from
        if (this._metricPrimed) {
            for (const which of fields) this._gravPass(encoder, `rescaleFieldDot_${which}`, grav.rescaleFieldDot, groups[which]);
        }
        encoder.copyBufferToBuffer(g.metricPhi, 0, g.metricPhiPrev, 0, g.metricPhi.size);
        this._metricPrimed = true;

        if (this.aliveCount === 0) return;
        for (const which of fields) this._gravPass(encoder, `packSource_${which}`, grav.packFieldSource, groups[which]);
        this._dispatchFFTConvolve(encoder);
        this._gravPass(encoder, 'unpackPhiF', grav.unpackPhiF, [bgs.grid]);
    },

    /**
     * Ensure field forces bind groups exist (shared for both Higgs and Dilaton).
     */
    _ensureFieldForcesBGs() {
        if (this._fieldForcesBGs) return;
        if (!this._fieldForces || !this._higgsBuffers || !this._dilatonBuffers) return;
        // Need both field buffers — use dummy if one missing
        const hb = this._higgsBuffers;
        const ab = this._dilatonBuffers;
        // If one field is missing, we can't create force BGs yet
        // They'll be created when both are available, or on first use with dummies
        if (!hb || !ab) return;
        const b = this.buffers;
        const ff = this._fieldForces;

        const g0 = this.device.createBindGroup({
            label: 'fieldForces_g0',
            layout: ff.bindGroupLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: b.particleState } },
                { binding: 1, resource: { buffer: b.potentials } },
            ],
        });

        const g1 = this.device.createBindGroup({
            label: 'fieldForces_g1',
            layout: ff.bindGroupLayouts[1],
            entries: [
                { binding: 0, resource: { buffer: hb.field } },
                { binding: 1, resource: { buffer: ab.field } },
                { binding: 2, resource: { buffer: hb.fieldDot } },
            ],
        });

        const g2 = this.device.createBindGroup({
            label: 'fieldForces_g2',
            layout: ff.bindGroupLayouts[2],
            entries: [
                { binding: 0, resource: { buffer: b.allForces } },
                { binding: 1, resource: { buffer: b.dilatonSq } },
                { binding: 2, resource: { buffer: b.stepRateBuffer } },
            ],
        });

        const g3 = this.device.createBindGroup({
            label: 'fieldForces_g3',
            layout: ff.bindGroupLayouts[3],
            entries: [
                { binding: 0, resource: { buffer: this._fieldUniformBuffer } },
            ],
        });

        this._fieldForcesBGs = { g0, g1, g2, g3 };
    },

    /**
     * Dispatch one substep of scalar-field evolution for every active field, as a
     * joint Störmer–Verlet KDK so the Higgs–dilaton portal and the shared metric are
     * evaluated at matching times:
     * sources → half-kick → drift → sources at the drifted fields → half-kick.
     */
    _dispatchFieldStep(encoder, dt) {
        if (!this._phase5Ready || !this._fieldDeposit || !this._fieldEvolve) return;
        const active = [];
        if (this._higgsEnabled && this._higgsBuffers) active.push('higgs');
        if (this._dilatonEnabled && this._dilatonBuffers) active.push('dilaton');
        if (active.length === 0) return;

        const dep = this._fieldDeposit;
        const evo = this._fieldEvolve;
        const gridWG = Math.ceil(FIELD_GRID_RES / 8); // 8x8 workgroup
        const particleWG = Math.ceil(this.aliveCount / 256);
        const pass = (label, pipeline, groups, x, y = 1) => {
            const p = encoder.beginComputePass({ label });
            p.setPipeline(pipeline);
            groups.forEach((g, i) => p.setBindGroup(i, g));
            p.dispatchWorkgroups(x, y);
            p.end();
        };

        // A body's source at the drift's midpoint, from its charge in torques.y (field-deposit.wgsl)
        const deposit = (which, tag) => {
            const depBGs = this._fieldDepositBGs[which];
            pass(`deposit_${which}${tag}`, which === 'higgs' ? dep.depositHiggsSource : dep.depositDilatonSource,
                [depBGs.g0, depBGs.g1Source, depBGs.g2], particleWG);
        };

        for (const which of active) {
            this._ensureDepositBindGroups(which);
            this._ensureEvolveBindGroups(which);
            const depBGs = this._fieldDepositBGs[which];

            // Atomic source deposit, then finalize (atomic i32 → f32, clears the atomic grid)
            if (this.aliveCount > 0) deposit(which, '');
            pass(`finalizeSource_${which}`, dep.finalizeDeposit, [depBGs.g0, depBGs.g1Source], gridWG, gridWG);

            // Superradiance: spinning BH deposits an energy-normalized dilaton fieldDot impulse
            if (which === 'dilaton' && this._blackHoleEnabled && this.aliveCount > 0) {
                pass('depositSuperradiance', dep.depositSuperradiance, [depBGs.g0, depBGs.g1FieldDot, depBGs.g2], particleWG);
                pass('finalizeSuperradiance', dep.finalizeDepositAdd, [depBGs.g0, depBGs.g1FieldDot], gridWG, gridWG);
            }
        }

        const kick = (which, tag) => {
            pass(`halfKick${tag}_${which}`,
                which === 'higgs' ? evo.higgsHalfKick : evo.dilatonHalfKick, [this._fieldEvolveBGs[which]], gridWG, gridWG);
        };
        for (const which of active) kick(which, 1);
        for (const which of active) pass(`fieldDrift_${which}`, evo.fieldDrift, [this._fieldEvolveBGs[which]], gridWG, gridWG);
        // Each source again, at the drifted field: its charge is ∂m/∂φ·∂E/∂m, so the second
        // half-kick takes it where the field now is (the Higgs's is stiff near φ = 0, where m′
        // turns over), the Störmer–Verlet split of the field's own stiffness through m's curvature
        if (this.aliveCount > 0) {
            for (const which of active) {
                deposit(which, '2');
                const depBGs = this._fieldDepositBGs[which];
                pass(`finalizeSource_${which}2`, dep.finalizeDeposit, [depBGs.g0, depBGs.g1Source], gridWG, gridWG);
            }
        }
        for (const which of active) kick(which, 2);
    },

    /**
     * Dispatch scalar field force application (Pass 5c): both fields' forces from each body's
     * m(φ, χ), σ∂E/∂m into torques.y for their sources, and χ² at each hole (dilatonSq) for
     * superradiance.
     */
    _dispatchFieldForces(encoder) {
        if (!this._fieldForces || this.aliveCount === 0) return;
        if (!this._higgsEnabled && !this._dilatonEnabled) return;

        // Ensure both field buffers exist for the shared bind group
        // If only one is enabled, the other's arrays are at vacuum (zero/VEV) — safe.
        if (this._higgsEnabled && !this._dilatonBuffers) {
            this._ensureFieldBuffers('dilaton');
        }
        if (this._dilatonEnabled && !this._higgsBuffers) {
            this._ensureFieldBuffers('higgs');
        }
        this._ensureFieldForcesBGs();
        if (!this._fieldForcesBGs) return;

        const workgroups = Math.ceil(this.aliveCount / 256);
        const fg = this._fieldForcesBGs;
        const ff = this._fieldForces;

        const p = encoder.beginComputePass({ label: 'applyFieldForces' });
        p.setPipeline(ff.applyFieldForces);
        [fg.g0, fg.g1, fg.g2, fg.g3].forEach((g, i) => p.setBindGroup(i, g));
        p.dispatchWorkgroups(workgroups);
        p.end();
    },

    /**
     * The mass after the field step (field-forces.wgsl fieldMass): m(φ, χ) at each body, at fixed
     * momentum and spin. The caller re-runs cacheDerived after it.
     */
    _dispatchFieldMass(encoder) {
        if (!this._fieldForces || this.aliveCount === 0) return;
        if (!this._higgsEnabled && !this._dilatonEnabled) return;
        this._ensureFieldForcesBGs();
        const fg = this._fieldForcesBGs;
        if (!fg) return;
        const p = encoder.beginComputePass({ label: 'fieldMass' });
        p.setPipeline(this._fieldForces.fieldMass);
        [fg.g0, fg.g1, fg.g2, fg.g3].forEach((g, i) => p.setBindGroup(i, g));
        p.dispatchWorkgroups(Math.ceil(this.aliveCount / 256));
        p.end();
        return true;
    },

    /**
     * The fields' pull on the bodies, −m∇Φ_F, and Φ_F into the Higgs's ∂E/∂m
     * (field-particle-grav.wgsl), from the last field step's Φ_F. Before the Higgs's force pass,
     * which reads torques.y.
     */
    _dispatchFieldParticleGrav(encoder) {
        if (!this._fieldParticleGrav || !this._gravityEnabled || this.aliveCount === 0) return;
        if (!this._higgsEnabled && !this._dilatonEnabled) return;
        const g = this._gravGrid;
        if (!g) return;
        if (!this._fieldParticleGravBG || this._fieldParticleGravGrid !== g) {
            this._fieldParticleGravBG = this.device.createBindGroup({
                label: 'fieldParticleGrav',
                layout: this._fieldParticleGrav.layout,
                entries: [this._fieldUniformBuffer, this.buffers.particleState, this.buffers.allForces, g.phiF]
                    .map((buffer, binding) => ({ binding, resource: { buffer } })),
            });
            this._fieldParticleGravGrid = g;
        }
        const p = encoder.beginComputePass({ label: 'fieldParticleGrav' });
        p.setPipeline(this._fieldParticleGrav.pipeline);
        p.setBindGroup(0, this._fieldParticleGravBG);
        p.dispatchWorkgroups(Math.ceil(this.aliveCount / 256));
        p.end();
    },

    /**
     * Book what acts on the fields from outside their action (field-ledger.wgsl): modes 0 and 2
     * bracket a substep's Hubble friction, mode 1 is the stretch by `ratio` from scale factor
     * `aOld`, with the domain as it is when the pass is encoded; modes 3 and 4 are the quench's
     * ramp step `dEps` and its bath (`bath`), in the metric's weights.
     */
    _dispatchFieldLedger(encoder, mode, ratio, dt, aOld = this.scaleA, dEps = 0, bath = false) {
        const pl = this._ledgerPipelines;
        const hb = this._higgsEnabled ? this._higgsBuffers : null;
        const ab = this._dilatonEnabled ? this._dilatonBuffers : null;
        if (!pl || !pl.field || (!hb && !ab)) return;
        // One uniform buffer and bind group per mode: modes 0 and 2 share an encoder, as do 3
        // and 4, and a queue.writeBuffer lands before the whole encoder runs
        if (!this._fieldLedgerUniforms) {
            this._fieldLedgerUniforms = [0, 1, 2, 3, 4].map(m => this.device.createBuffer({
                label: `fieldLedgerUniforms${m}`, size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            }));
            this._fieldLedgerDummy = this.device.createBuffer({ label: 'fieldLedgerDummy', size: 16, usage: GPUBufferUsage.STORAGE });
        }
        const grid = this._gravGrid || null;
        if (this._fieldLedgerBuffers !== hb || this._fieldLedgerDilaton !== ab || this._fieldLedgerGrid !== grid || !this._fieldLedgerBGs) {
            const dummy = this._fieldLedgerDummy;
            this._fieldLedgerBuffers = hb;
            this._fieldLedgerDilaton = ab;
            this._fieldLedgerGrid = grid;
            this._fieldLedgerBGs = this._fieldLedgerUniforms.map((uniform, m) => this.device.createBindGroup({
                label: `fieldLedger${m}`,
                layout: pl.fieldLayout,
                entries: [
                    { binding: 0, resource: { buffer: uniform } },
                    { binding: 1, resource: { buffer: hb ? hb.field : dummy } },
                    { binding: 2, resource: { buffer: hb ? hb.fieldDot : dummy } },
                    { binding: 3, resource: { buffer: ab ? ab.field : dummy } },
                    { binding: 4, resource: { buffer: ab ? ab.fieldDot : dummy } },
                    { binding: 5, resource: { buffer: this._cosmoAccum } },
                    { binding: 6, resource: { buffer: grid ? grid.metricPhi : dummy } },
                ],
            }));
        }
        const cellW = this.domainW / FIELD_GRID_RES, cellH = this.domainH / FIELD_GRID_RES;
        const u = _fieldLedgerU32, f = _fieldLedgerF32;
        u[0] = mode; u[1] = hb ? 1 : 0; u[2] = ab ? 1 : 0;
        u[3] = (this._gravityEnabled && grid ? 1 : 0) | (bath ? 2 : 0);
        f[4] = aOld; f[5] = ratio; f[6] = dEps;
        f[7] = cellW * cellH; f[8] = 1 / (cellW * cellW); f[9] = 1 / (cellH * cellH);
        f[10] = this._higgsMass; f[11] = this._dilatonMass;
        f[12] = this._quenchEpsSent;
        this.device.queue.writeBuffer(this._fieldLedgerUniforms[mode], 0, _fieldLedgerData);
        const p = encoder.beginComputePass({ label: 'fieldLedger' });
        p.setPipeline(pl.field);
        p.setBindGroup(0, this._fieldLedgerBGs[mode]);
        p.dispatchWorkgroups(1);
        p.end();
    },

    /**
     * φ̇ ← φ̇·e^{−3H dt/2} for each active field (field-evolve.wgsl hubbleFriction), metered by
     * the ledger on either side.
     */
    _dispatchHubbleFriction(encoder) {
        const evo = this._fieldEvolve;
        if (!evo || !evo.hubbleFriction) return;
        this._dispatchFieldLedger(encoder, 0, 1, 0);
        const gridWG = Math.ceil(FIELD_GRID_RES / 8);
        for (const which of ['higgs', 'dilaton']) {
            if (!(which === 'higgs' ? this._higgsEnabled && this._higgsBuffers : this._dilatonEnabled && this._dilatonBuffers)) continue;
            this._ensureEvolveBindGroups(which);
            const p = encoder.beginComputePass({ label: `hubbleFriction_${which}` });
            p.setPipeline(evo.hubbleFriction);
            p.setBindGroup(0, this._fieldEvolveBGs[which]);
            p.dispatchWorkgroups(gridWG, gridWG);
            p.end();
        }
        this._dispatchFieldLedger(encoder, 2, 1, 0);
    },

    /**
     * The quench at the start of a substep, before the field step: ε's step since the last
     * substep, booked at the field it acts on, and while the quench ramps its bath
     * (field-evolve.wgsl higgsBath), metered on either side (field-ledger.wgsl modes 3 and 4).
     */
    _dispatchQuenchBath(encoder) {
        const evo = this._fieldEvolve;
        if (!evo || !evo.higgsBath || !this._higgsEnabled || !this._higgsBuffers || !this._phase5Ready) return;
        const eps = this.higgsQuenchEpsilon;
        const dEps = eps - this._quenchEpsSent;
        const bath = this.quenchBathOn;
        if (dEps !== 0 || bath) this._dispatchFieldLedger(encoder, 3, 1, 0, this.scaleA, dEps, bath);
        this._quenchEpsSent = eps;
        if (!bath) return;
        this._ensureEvolveBindGroups('higgs');
        const gridWG = Math.ceil(FIELD_GRID_RES / 8);
        const p = encoder.beginComputePass({ label: 'higgsBath' });
        p.setPipeline(evo.higgsBath);
        p.setBindGroup(0, this._fieldEvolveBGs.higgs);
        p.dispatchWorkgroups(gridWG, gridWG);
        p.end();
        this._dispatchFieldLedger(encoder, 4, 1, 0, this.scaleA, 0, true);
    },

    /** Expose field buffers for renderer overlay drawing */
    getFieldBuffers(which) {
        return which === 'higgs' ? this._higgsBuffers : this._dilatonBuffers;
    },

    /**
     * Quench the Higgs through its symmetry-breaking transition (quench.js startQuench): the
     * mass term becomes ε·μ² with ε = −1 + t/τ_Q, clamped to [−1, 1], so it crosses the critical
     * point τ_Q after the call and finishes at 2τ_Q; until then the Higgs is open to a bath at
     * temperature `noise` (quenchBathOn). tau ≤ 0 ends the quench. The caller sets the field the
     * quench starts from, so the ε the field was last stepped at starts at the quench's.
     */
    setHiggsQuench(tau, noise = 0) {
        this._higgsQuench = tau > 0 ? { tau, t0: this.simTime, noise } : null;
        if (tau > 0) this._quenchEpsSent = this.higgsQuenchEpsilon;
    },

    /** Whether the Higgs is open to the quench's bath: while the quench ramps, t0 to t0 + 2τ_Q. */
    get quenchBathOn() {
        const q = this._higgsQuench;
        return !!q && this.simTime - q.t0 < 2 * q.tau;
    },

    /** The quench parameter ε now (1 without a quench). */
    get higgsQuenchEpsilon() {
        const q = this._higgsQuench;
        return q ? Math.min(1, Math.max(-1, (this.simTime - q.t0) / q.tau - 1)) : 1;
    },

    /**
     * The Higgs field φ over the FIELD_GRID_RES² grid, as it stands after the work already
     * submitted (quench.js reads it a few times a second); null without the field.
     */
    async readHiggsField() {
        if (!this._higgsBuffers) return null;
        const N = FIELD_GRID_RES;
        return new Float32Array(await this._readRanges([[this._higgsBuffers.field, 0, N * N * 4]], 'higgsField'));
    },

    /**
     * Set a field ('higgs' or 'dilaton') at rest: `value` is a number (uniform) or a function
     * (ix, iy) → φ over the FIELD_GRID_RES² grid. Scenes use it for initial conditions.
     */
    setField(which, value) {
        const fb = which === 'higgs' ? this._higgsBuffers : this._dilatonBuffers;
        if (!fb) return;
        const N = FIELD_GRID_RES;
        const data = new Float32Array(N * N);
        for (let iy = 0; iy < N; iy++) {
            for (let ix = 0; ix < N; ix++) data[iy * N + ix] = typeof value === 'function' ? value(ix, iy) : value;
        }
        this.device.queue.writeBuffer(fb.field, 0, data);
        const enc = this.device.createCommandEncoder({ label: `${which}-field-set` });
        enc.clearBuffer(fb.fieldDot);
        this.device.queue.submit([enc.finish()]);
    }
};

/** Define the field methods (getters included) on GPUPhysics.prototype. */
export function installFieldMethods(cls) {
    Object.defineProperties(cls.prototype, Object.getOwnPropertyDescriptors(FieldMethods));
}
