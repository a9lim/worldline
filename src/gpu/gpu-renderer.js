/**
 * @fileoverview GPURenderer — WebGPU instanced rendering for particles + quanta.
 *
 * Phase 1: particles. Phase 4: photon/pion quantum rendering.
 * Also: field overlays, heatmap, force arrows; world lines (plane-view trails
 * included) in the spacetime pass.
 *
 * Dual-pipeline per renderer type: light mode uses standard alpha blending,
 * dark mode uses additive blending ('lighter' equivalent, matching CPU Canvas 2D).
 * On theme change setTheme() swaps _pipeline / _photonPipeline / _pionPipeline.
 */
import { fetchShader, getSharedPrefix, createQuantumRenderPipelines, createFieldRenderPipeline, createHeatmapRenderPipeline, createArrowRenderPipeline, createTorqueRenderPipeline, createRingRenderPipeline, createGridRenderPipeline, createSpacetimeRenderPipelines } from './gpu-pipelines.js';
import { buildWGSLConstants, paletteRGB } from './gpu-constants.js';
import { HEATMAP_SENSITIVITY, HEATMAP_MAX_ALPHA, GPU_MAX_PHOTONS, GPU_MAX_PIONS, GPU_MAX_LEPTONS, WORLDLINE_LEN, WORLDLINE_DT } from '../config.js';

const FUTURE_SEGS = 96;   // the known future's segments (spacetime-render.wgsl)
const TICKS = 32;         // ticks' light: the newest ticks drawn, and the bodies that receive them
const TICK_RECEIVERS = 24;
const SIM_STRIDE = 18;    // simultaneity at the ticks: a radar trace's points and the rest frame's event

// Pre-allocated typed arrays for per-frame writeBuffer calls (eliminate GC pressure)
const _cameraData = new ArrayBuffer(256);
const _cameraF32 = new Float32Array(_cameraData);
const _gridData = new ArrayBuffer(80);   // GridParams (grid-render.wgsl)
const _gridF32 = new Float32Array(_gridData);
const _gridU32 = new Uint32Array(_gridData);
const _arrowData = new ArrayBuffer(32);
const _arrowU32 = new Uint32Array(_arrowData);
const _arrowF32 = new Float32Array(_arrowData);
const _torqueData = new ArrayBuffer(32);
const _torqueU32 = new Uint32Array(_torqueData);
const _torqueF32 = new Float32Array(_torqueData);
const _ringData = new ArrayBuffer(48); // RingParams: vec4f color, dashPx, gapPx, halfWidthPx, ringType, selected, 3 pad
const _ringF32 = new Float32Array(_ringData);
const _ringU32 = new Uint32Array(_ringData);
const _fieldRenderData = new ArrayBuffer(128);
const _fieldRenderF32 = new Float32Array(_fieldRenderData);
const _fieldRenderU32 = new Uint32Array(_fieldRenderData);
const _heatmapRenderData = new ArrayBuffer(80);
const _heatmapRenderF32 = new Float32Array(_heatmapRenderData);
const _heatmapRenderU32 = new Uint32Array(_heatmapRenderData);
const _spacetimeData = new ArrayBuffer(128);  // SpacetimeParams (spacetime-render.wgsl)
const _spacetimeF32 = new Float32Array(_spacetimeData);
const _spacetimeU32 = new Uint32Array(_spacetimeData);
const _spacetimeI32 = new Int32Array(_spacetimeData);
// The decimated world lines' layout (spacetime-render.wgsl LINE_CHUNKS, LINE_WORDS)
const LINE_CHUNKS = WORLDLINE_LEN / 32;
const LINE_WORDS = WORLDLINE_LEN / 32 + 1;
// Seen from above, the world lines are the plane view's trails (vs_line's show)
const _linesShown = (st) => Math.max(st.tilt, st.trails ? 1 : 0) >= 0.002;
// The selected body's simultaneity at its ticks: tilted, on an open domain, in a small scene
const _simulShown = (st, slots) => st.selected >= 0 && st.tilt >= 0.05 && st.topology < 0
    && slots > 1 && slots <= TICK_RECEIVERS;

// Palette-derived colors (computed once at module load from _PALETTE)
const _PAL = window._PALETTE;
const _bgLight = (() => { const [r,g,b] = paletteRGB(_PAL.light.canvas); return {r,g,b,a:1}; })();
const _bgDark = (() => { const [r,g,b] = paletteRGB(_PAL.dark.canvas); return {r,g,b,a:1}; })();
const _lightAccent = paletteRGB(_PAL.light.accent);
const _darkAccent = paletteRGB(_PAL.dark.accent);
const _textLight = paletteRGB(_PAL.light.text);
const _textDark = paletteRGB(_PAL.dark.text);
// Ink colors per theme: inks(isLight).name → [r, g, b]
const _inkRGB = (T) => Object.fromEntries(Object.entries(T.inks).map(([k, v]) => [k, paletteRGB(v)]));
const _inksLight = { ..._inkRGB(_PAL.light), graphite: paletteRGB(_PAL.light.textMuted) };
const _inksDark = { ..._inkRGB(_PAL.dark), graphite: paletteRGB(_PAL.dark.textMuted) };
const inks = (isLight) => isLight ? _inksLight : _inksDark;
const _fieldColors = (which, isLight) => {
    const k = inks(isLight);
    return which === 'higgs' ? [k.violet, k.sap] : [k.indigo, k.ochre];
};
let _forceLight, _forceDark, _torqueLight, _torqueDark;  // filled after the class

/** Standard premultiplied alpha-over blend (light mode). */
const BLEND_ALPHA = {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

/** The dark theme's blend: the same alpha-over as light. (It was additive, a glow that read no
 *  quantity; inside a scene an effect ships only if it depicts one, AGENTS.md.) */
const BLEND_ADDITIVE = {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

export default class GPURenderer {
    /**
     * @param {HTMLCanvasElement} canvas
     * @param {GPUDevice} device
     * @param {Object} particleBuffers - from gpu-buffers.js
     */
    constructor(canvas, device, particleBuffers) {
        this.canvas = canvas;
        this.device = device;
        this.buffers = particleBuffers;

        this.context = canvas.getContext('webgpu');
        this.format = navigator.gpu.getPreferredCanvasFormat();
        this.context.configure({
            device,
            format: this.format,
            alphaMode: 'premultiplied',
        });

        // Camera state (updated from shared-camera.js)
        this.cameraX = 0;
        this.cameraY = 0;
        this.zoom = 16; // WORLD_SCALE default
        // Uniform sizes are CSS px; the backing store is that times dpr (resize())
        this.dpr = 1;
        this.canvasWidth = canvas.width;
        this.canvasHeight = canvas.height;
        this.isLight = true;
        // Domain dimensions (set via setDomain() before first render)
        this._domainW = 0;
        this._domainH = 0;

        // Uniform buffer for camera
        this.cameraBuffer = device.createBuffer({
            label: 'cameraUniforms',
            size: 256, // 2 * mat4x4 + 4 floats (zoom, canvasWidth, canvasHeight, isDarkMode)
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        // Particle render: two pipelines (light=alpha, dark=additive); _pipeline is the active one.
        this._pipelineLight = null;
        this._pipelineDark = null;
        this._pipeline = null;
        this._bindGroup = null;
        this._ready = false;

        // Quantum rendering (Phase 4): two pipeline pairs, active pointers swapped on theme change.
        this._photonPipelineLight = null;
        this._photonPipelineDark = null;
        this._pionPipelineLight = null;
        this._pionPipelineDark = null;
        this._photonPipeline = null;
        this._pionPipeline = null;
        this._quantumBindGroups = null;
        this._quantumReady = false;

        // Field overlay rendering (Phase 5)
        this._fieldRenderPipeline = null;
        this._fieldRenderBindGroups = {};
        this._fieldRenderUniformBuffers = null; // per-field: { higgs, dilaton }
        this._fieldRenderReady = false;

        // Heatmap overlay rendering (Phase 5)
        this._heatmapRenderPipeline = null;
        this._heatmapRenderBindGroup = null;
        this._heatmapRenderUniformBuffer = null;
        this._heatmapRenderReady = false;

        // Arrow rendering (force/velocity vectors)
        this._arrowPipeline = null;
        // Per-type pre-allocated uniform buffers + bind groups for batched draws (G4).
        // 13 slots: types 0-10 (force components), 11 (total force), 12 (velocity).
        this._arrowUniformBufs = null;   // Array<GPUBuffer>[13]
        this._arrowBindGroups = null;    // Array<GPUBindGroup>[13]
        this._arrowReady = false;


        // Torque arc rendering (arc + arrowhead pipelines)
        this._torqueArcPipeline = null;
        this._torqueArrowPipeline = null;
        // Per-type pre-allocated uniform buffers + bind groups for batched draws (G4).
        // 5 slots: types 0-3 (torque components), 11 (total torque).
        this._torqueUniformBufs = null;  // Array<GPUBuffer>[5]
        this._torqueBindGroups = null;   // Array<GPUBindGroup>[5]
        this._torqueReady = false;

        // Ring rendering (the ergosphere's dashed hairline, the selection's solid one)
        this._ringPipeline = null;
        // Per-type ring uniform buffers + bind groups for batched draws (G4).
        // Slot 0: ergosphere, slot 1: selection.
        this._ringUniformBufs = null;   // Array<GPUBuffer>[2]
        this._ringBindGroups = null;    // Array<GPUBindGroup>[2]
        this._ringReady = false;

        // Visual toggle state (synced from sim.view and sim.settings by GPUBackend.render)
        this.showForce = false;
        this.showForceComponents = false;
        this.showVelocity = false;
        this.relativityOn = false;  // Lorentz-contracted bodies and bent spokes
        this.blackHoleOn = false;   // spokes turn at the horizon's Ω_H

        // Frames: GPUPhysics' frame buffers (set before init()). In a non-lab frame the
        // body passes draw the view buffers, frameImages copies per slot.
        this.frameBuffers = null;
        this.frameOn = false;
        this.scaleA = 1;          // the grid's rulers are comoving
        this.higgsVev = 1;        // the Higgs vacuum the overlay measures from (√ε in a quench)
        this.lensBuffers = null;  // GPUPhysics' lens map (set before init()); this.lens per frame
        this.lens = null;
        this.frameImages = 1;
        this.seen = false;          // under Seen: bodies drawn as seen, each point at its own emission time
        this.showGrid = true;
        this.periodic = false;
        this._gridReady = false;
    }

    /** Create render pipeline. Must be called after GPUPhysics.init(). */
    async init() {
        const wgslConstants = buildWGSLConstants();
        this._wgslConstants = wgslConstants; // cache for theme-change rebuilds
        // Fetch shared includes + particle shader
        const [sharedStructs, sharedTopo] = await Promise.all([
            fetchShader('shared-structs.wgsl'),
            fetchShader('shared-topology.wgsl'),
        ]);
        const prefix = wgslConstants + '\n' + sharedStructs + '\n' + sharedTopo;
        const shaderCode = await fetchShader('particle.wgsl', prefix);

        const module = this.device.createShaderModule({
            label: 'particle render',
            code: shaderCode,
        });

        // Single bind group layout shared by both pipeline variants.
        const bindGroupLayout = this.device.createBindGroupLayout({
            label: 'particle render',
            entries: [
                { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }, // particleState
                { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }, // particleAux
                { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }, // color
                { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }, // derived
                { binding: 5, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }, // clocks
            ],
        });

        const pipelineLayout = this.device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });

        const pipelineBase = {
            layout: pipelineLayout,
            vertex: { module, entryPoint: 'vs_main' },
            primitive: { topology: 'triangle-list' },
        };

        // Light mode: standard premultiplied alpha-over blend.
        this._pipelineLight = this.device.createRenderPipeline({
            ...pipelineBase,
            label: 'particle render light',
            fragment: {
                module,
                entryPoint: 'fs_main',
                targets: [{ format: this.format, blend: BLEND_ALPHA }],
            },
        });

        // Dark mode: additive blend (matches Canvas 2D 'lighter').
        this._pipelineDark = this.device.createRenderPipeline({
            ...pipelineBase,
            label: 'particle render dark',
            fragment: {
                module,
                entryPoint: 'fs_main',
                targets: [{ format: this.format, blend: BLEND_ADDITIVE }],
            },
        });

        // Select active pipeline based on current theme.
        this._pipeline = this.isLight ? this._pipelineLight : this._pipelineDark;

        this._bindGroup = this.device.createBindGroup({
            label: 'particle render',
            layout: bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.cameraBuffer } },
                { binding: 1, resource: { buffer: this.buffers.particleState } },
                { binding: 2, resource: { buffer: this.buffers.particleAux } },
                { binding: 3, resource: { buffer: this.buffers.color } },
                { binding: 4, resource: { buffer: this.buffers.derived } },
                { binding: 5, resource: { buffer: this.buffers.clocks } },
            ],
        });
        const fb = this.frameBuffers;
        this._bindGroupView = fb && this.device.createBindGroup({
            label: 'particle render (frame view)',
            layout: bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.cameraBuffer } },
                { binding: 1, resource: { buffer: fb.viewState } },
                { binding: 2, resource: { buffer: fb.viewAux } },
                { binding: 3, resource: { buffer: this.buffers.color } },
                { binding: 4, resource: { buffer: fb.viewDerived } },
                { binding: 5, resource: { buffer: fb.viewClocks } },
            ],
        });

        this._ready = true;

        // --- Background grid: lab rulers and the domain edge ---
        await this._initGridRendering();

        // --- Quantum render pipelines (Phase 4) ---
        await this._initQuantumRendering();

        // --- Arrow render pipeline (force/velocity vectors) ---
        await this._initArrowRendering();

        // --- Torque arc render pipeline ---
        await this._initTorqueRendering();

        // --- Ring render pipeline (ergosphere and selection) ---
        await this._initRingRendering();

        // --- The spacetime view: world lines, light cone, quantum world lines ---
        await this._initSpacetimeRendering();
    }

    /** The spacetime view's passes (spacetime-render.wgsl). */
    async _initSpacetimeRendering() {
        try {
            this._spacetimePipelines = await createSpacetimeRenderPipelines(this.device, this.format, this._wgslConstants || '');
            this._spacetimeUniformBuffer = this.device.createBuffer({
                label: 'spacetimeParams', size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            this._createSpacetimeGroups();
        } catch (e) {
            console.warn('[worldline] Spacetime render pipeline creation failed, skipping:', e.message);
            this._spacetime = null;
        }
    }

    /** The world-line store grew (GPUPhysics._growStore): rebuild what reads it. */
    rebindWorldLines() {
        if (this._spacetimePipelines) this._createSpacetimeGroups();
    }

    _createSpacetimeGroups() {
        {
            const p = this._spacetimePipelines;
            const b = this.buffers;
            const group = (pipeline, label, entries, uniforms = [[0, this.cameraBuffer], [1, this._spacetimeUniformBuffer]]) =>
                this.device.createBindGroup({
                    label, layout: pipeline.getBindGroupLayout(0),
                    entries: [...uniforms, ...entries].map(([binding, buffer]) => ({ binding, resource: { buffer } })),
                });
            // The decimated world lines (lineKeep, lineScan, lineWrite): each slot's bits, its count
            // (cleared every frame) and its offsets, the indirect arguments of the two draws and of
            // lineWrite, and the lists, sized for every point of every slot's window kept (the
            // events for 64 a slot), for as many slots as the world-line store holds
            const cap = b.storeCapacity;
            const buf = (label, size, usage = GPUBufferUsage.STORAGE) => this.device.createBuffer({ label, size, usage });
            if (this._lineLists) for (const l of Object.values(this._lineLists)) l.destroy();
            const lists = this._lineLists = {
                bits: buf('lineBits', cap * 5 * LINE_WORDS * 4),
                counts: buf('lineCounts', cap * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST),
                offsets: buf('lineOffsets', (cap + 1) * 2 * 4),
                args: buf('lineArgs', 48, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT),
                verts: buf('lineVerts', cap * (WORLDLINE_LEN + 1) * 32),
                events: buf('lineEvents', cap * 64 * 16),
                simul: buf('simul', TICKS * TICK_RECEIVERS * SIM_STRIDE * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC),
            };
            const fs = this.frameBuffers.frameState;
            const line = [[2, b.wlData], [3, b.wlMeta], [4, b.particleState], [10, fs]];
            this._spacetime = {
                line: p.line, cone: p.cone, quantum: p.quantum, pierce: p.pierce, event: p.event,
                keep: p.keep, scan: p.scan, write: p.write, counts: lists.counts, args: lists.args,
                lineGroup: group(p.line, 'spacetimeLines', [[5, b.color], [18, lists.verts]]),
                coneGroup: group(p.cone, 'spacetimeCone', line),
                quantumGroup: group(p.quantum, 'spacetimeQuanta', [[6, b.photonPool], [7, b.phCount], [8, b.pionPool], [9, b.piCount], [10, fs]]),
                pierceGroup: group(p.pierce, 'spacetimePierce', [...line, [5, b.color], [11, b.particleAux]]),
                future: p.future,
                futureGroup: group(p.future, 'spacetimeFuture', [[3, b.wlMeta], [4, b.particleState], [5, b.color], [10, fs], [20, b.curves], [21, b.prescribedList]]),
                seenRay: p.seenRay,
                horizon: p.horizon,
                horizonGroup: group(p.horizon, 'spacetimeHorizon', [[10, fs]]),
                seenRayGroup: group(p.seenRay, 'spacetimeSeenRay', [...line, [5, b.color]]),
                tickRing: p.tickRing, tickRay: p.tickRay, tickMark: p.tickMark,
                tickRingGroup: group(p.tickRing, 'spacetimeTickRing', line),
                tickRayGroup: group(p.tickRay, 'spacetimeTickRay', [...line, [20, b.curves]]),
                tickMarkGroup: group(p.tickMark, 'spacetimeTickMark', [...line, [20, b.curves]]),
                simulTrace: p.simulTrace, simul: p.simul,
                simulTraceGroup: group(p.simulTrace, 'simulTrace', [...line, [20, b.curves], [22, lists.simul]], [[1, this._spacetimeUniformBuffer]]),
                simulGroup: group(p.simul, 'spacetimeSimul', [[10, fs], [23, lists.simul]]),
                eventGroup: group(p.event, 'spacetimeEvents', [[5, b.color], [19, lists.events]]),
                keepGroup: group(p.keep, 'lineKeep', [...line, [12, lists.bits], [13, lists.counts]]),
                scanGroup: group(p.scan, 'lineScan', [[13, lists.counts], [14, lists.offsets], [15, lists.args], [17, lists.events]], [[1, this._spacetimeUniformBuffer]]),
                writeGroup: group(p.write, 'lineWrite', [...line, [12, lists.bits], [14, lists.offsets], [16, lists.verts], [17, lists.events]]),
            };
        }
    }

    /**
     * Write the spacetime view's uniforms and record, ahead of the scene's render pass, the
     * passes that decimate the world lines into the lists vs_line and vs_event draw: on screen
     * most samples are a fraction of a pixel apart. `st` carries the view's state: { tilt,
     * depth, beadStep, tNow, selected, topology, scaleA, obs, pierce, trails, future, prescribed }
     * (src/spacetime.js observer()).
     */
    _encodeSpacetime(encoder, st, slots) {
        const sp = this._spacetime;
        if (!sp || !st || (st.tilt < 0.002 && !st.pierce && !st.trails)) return;
        const o = st.obs;
        _spacetimeF32[0] = st.tNow;
        _spacetimeF32[1] = st.depth;
        _spacetimeF32[2] = st.tilt;
        _spacetimeF32[3] = st.beadStep;
        _spacetimeF32[4] = this._domainW || 1;
        _spacetimeF32[5] = this._domainH || 1;
        _spacetimeI32[6] = st.topology;
        _spacetimeU32[7] = st.selected >= 0 ? st.selected : 0xFFFFFFFF;
        _spacetimeF32[8] = st.scaleA || 1;
        // Slots in use: reset() leaves old slots' flags behind, so passes stop at the count
        _spacetimeU32[9] = slots;
        _spacetimeF32[10] = o.s;
        _spacetimeF32[11] = o.psi;
        _spacetimeF32[12] = o.n[0]; _spacetimeF32[13] = o.n[1];
        _spacetimeF32[14] = o.offset[0]; _spacetimeF32[15] = o.offset[1];
        _spacetimeF32[16] = o.tA;
        _spacetimeF32[17] = o.lag;
        _spacetimeF32[18] = o.xA[0]; _spacetimeF32[19] = o.xA[1];
        _spacetimeF32[20] = o.aNow[0]; _spacetimeF32[21] = o.aNow[1];
        _spacetimeU32[22] = o.active ? 1 : 0;
        _spacetimeU32[23] = o.frameOn ? 1 : 0;
        _spacetimeF32[24] = st.pierce;
        _spacetimeF32[25] = Math.atanh(Math.min(Math.hypot(o.u[0], o.u[1]), 0.999));
        _spacetimeF32[26] = st.trails ? 1 : 0;
        // Past the depth the lines have faded out (ageAlpha), so in the lab's coordinates, where
        // a sample's height is its age, only the newest depth / WORLDLINE_DT samples are drawn;
        // an observer's coordinates shift heights by the lag, so they draw the whole ring
        const window = o.active ? 0 : Math.min(WORLDLINE_LEN, Math.ceil(st.depth / WORLDLINE_DT) + 2);
        _spacetimeU32[27] = window;
        _spacetimeF32[28] = st.prescribed > 0 ? st.future : 0;
        _spacetimeF32[29] = st.seen ? 1 : 0;
        _spacetimeF32[30] = this.relativityOn ? 1 : 0;
        this.device.queue.writeBuffer(this._spacetimeUniformBuffer, 0, _spacetimeData);
        if (slots > 0 && _linesShown(st)) {
            encoder.clearBuffer(sp.counts, 0, slots * 4);
            const pass = encoder.beginComputePass({ label: 'spacetimeLines' });
            pass.setPipeline(sp.keep);
            pass.setBindGroup(0, sp.keepGroup);
            pass.dispatchWorkgroups(Math.ceil(slots * LINE_CHUNKS / 64));
            pass.setPipeline(sp.scan);
            pass.setBindGroup(0, sp.scanGroup);
            pass.dispatchWorkgroups(1);
            pass.setPipeline(sp.write);
            pass.setBindGroup(0, sp.writeGroup);
            pass.dispatchWorkgroupsIndirect(sp.args, 32);
            pass.end();
        }
        if (_simulShown(st, slots)) {
            const pass = encoder.beginComputePass({ label: 'simulTrace' });
            pass.setPipeline(sp.simulTrace);
            pass.setBindGroup(0, sp.simulTraceGroup);
            pass.dispatchWorkgroups(TICKS * TICK_RECEIVERS);
            pass.end();
        }
    }

    /**
     * Draw the spacetime view's world lines under the present plane (the lists
     * _encodeSpacetime made this frame), and the bodies' slice points on the observer's present.
     * Seen from straight above, the world lines are the plane view's trails.
     */
    _renderSpacetime(pass, st, slots) {
        const sp = this._spacetime;
        if (!sp || !st || (st.tilt < 0.002 && !st.pierce && !st.trails)) return;
        if (st.selected >= 0 || st.seen) {
            pass.setPipeline(sp.cone);
            pass.setBindGroup(0, sp.coneGroup);
            pass.draw(2 * (72 + 1), 6);   // four rings, two generators
        }
        pass.setPipeline(sp.quantum);
        pass.setBindGroup(0, sp.quantumGroup);
        pass.draw(4, GPU_MAX_PHOTONS + GPU_MAX_PIONS + GPU_MAX_LEPTONS);
        if (slots > 0 && _linesShown(st)) {
            pass.setPipeline(sp.line);
            pass.setBindGroup(0, sp.lineGroup);
            pass.drawIndirect(sp.args, 0);
            if (st.tilt > 0.05) {
                pass.setPipeline(sp.event);
                pass.setBindGroup(0, sp.eventGroup);
                pass.drawIndirect(sp.args, 16);
            }
        }
        // The selected body's ticks' light: rings at the present, and tilted, its rays and where
        // they arrive, while the scene is small enough to read them (spacetime-render.wgsl)
        if (st.selected >= 0 && slots > 0) {
            pass.setPipeline(sp.tickRing);
            pass.setBindGroup(0, sp.tickRingGroup);
            pass.draw(2 * (72 + 1), TICKS);
            if (st.tilt >= 0.05 && slots <= TICK_RECEIVERS) {
                pass.setPipeline(sp.tickRay);
                pass.setBindGroup(0, sp.tickRayGroup);
                pass.draw(4, TICKS * TICK_RECEIVERS);
                pass.setPipeline(sp.tickMark);
                pass.setBindGroup(0, sp.tickMarkGroup);
                pass.draw(4, TICKS * TICK_RECEIVERS);
            }
            // And each tick's simultaneity on the other world lines: the rest frame's, radar's
            if (_simulShown(st, slots)) {
                pass.setPipeline(sp.simul);
                pass.setBindGroup(0, sp.simulGroup);
                pass.draw(2 * (SIM_STRIDE - 1), TICKS * TICK_RECEIVERS * 2);
            }
        }
        if (st.prescribed > 0 && st.future > 0) {
            pass.setPipeline(sp.future);
            pass.setBindGroup(0, sp.futureGroup);
            pass.draw(6 * FUTURE_SEGS, st.prescribed);
        }
        if (st.horizons) {
            // Seen from above only the corner line, where the horizon stands
            pass.setPipeline(sp.horizon);
            pass.setBindGroup(0, sp.horizonGroup);
            pass.draw(4, 3);
        }
        if (st.seen && st.tilt >= 0.05 && slots > 0) {
            pass.setPipeline(sp.seenRay);
            pass.setBindGroup(0, sp.seenRayGroup);
            pass.draw(4, slots);
        }
        if (st.pierce && slots > 0) {
            pass.setPipeline(sp.pierce);
            pass.setBindGroup(0, sp.pierceGroup);
            pass.draw(4, slots);
        }
    }

    /** The background grid pass (grid-render.wgsl). */
    async _initGridRendering() {
        try {
            const { pipeline, bindGroupLayout } =
                await createGridRenderPipeline(this.device, this.format, this._wgslConstants || '');
            this._gridPipeline = pipeline;
            this._gridUniformBuffer = this.device.createBuffer({
                label: 'gridParams', size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            this._gridBindGroup = this.device.createBindGroup({
                label: 'gridRender',
                layout: bindGroupLayout,
                entries: [
                    { binding: 0, resource: { buffer: this.cameraBuffer } },
                    { binding: 1, resource: { buffer: this._gridUniformBuffer } },
                    { binding: 2, resource: { buffer: this.frameBuffers.frameState } },
                    { binding: 3, resource: { buffer: this.lensBuffers.map } },
                ],
            });
            this._gridReady = true;
        } catch (e) {
            console.warn('[worldline] Grid render pipeline creation failed, skipping:', e.message);
        }
    }

    /** Create quantum (photon + pion) render pipelines — both light and dark variants. */
    async _initQuantumRendering() {
        let lightResult, darkResult;
        try {
            // Fetch shader + create module once; share it between the light and dark pipeline pairs
            // to avoid a redundant network fetch and GPU shader compilation.
            const wgslConstants = this._wgslConstants || '';
            const prefix = await getSharedPrefix(wgslConstants);
            const quantumCode = await fetchShader('quanta-render.wgsl', prefix);
            const quantumModule = this.device.createShaderModule({ label: 'quantumRender', code: quantumCode });

            [lightResult, darkResult] = await Promise.all([
                createQuantumRenderPipelines(this.device, this.format, true,  wgslConstants, quantumModule),
                createQuantumRenderPipelines(this.device, this.format, false, wgslConstants, quantumModule),
            ]);
        } catch (e) {
            console.warn('[physsim] Quantum render pipeline creation failed, skipping:', e.message);
            return;
        }

        if (!lightResult.photonPipeline || !lightResult.pionPipeline ||
            !darkResult.photonPipeline || !darkResult.pionPipeline) {
            console.warn('[physsim] Quantum render pipelines invalid, skipping');
            return;
        }

        this._photonPipelineLight = lightResult.photonPipeline;
        this._pionPipelineLight   = lightResult.pionPipeline;
        this._photonPipelineDark  = darkResult.photonPipeline;
        this._pionPipelineDark    = darkResult.pionPipeline;

        // Active pointers for current theme.
        this._photonPipeline = this.isLight ? this._photonPipelineLight : this._photonPipelineDark;
        this._pionPipeline   = this.isLight ? this._pionPipelineLight   : this._pionPipelineDark;

        const b = this.buffers;

        // Check that quantum buffers exist (allocated lazily)
        if (!b.photonPool || !b.pionPool) {
            console.warn('[physsim] Quantum buffers not yet allocated, skipping quantum render init');
            return;
        }

        // Bind groups are theme-independent (same layouts between light and dark).
        try {
            const bindGroupLayouts = lightResult.bindGroupLayouts;

            // Group 0: camera uniforms
            const g0 = this.device.createBindGroup({
                label: 'quantumRender_g0',
                layout: bindGroupLayouts[0],
                entries: [
                    { binding: 0, resource: { buffer: this.cameraBuffer } },
                    { binding: 1, resource: { buffer: this.frameBuffers.frameState } },
                ],
            });

            // Group 1: photon pool (packed) + phCount
            const g1 = this.device.createBindGroup({
                label: 'quantumRender_g1',
                layout: bindGroupLayouts[1],
                entries: [
                    { binding: 0, resource: { buffer: b.photonPool } },
                    { binding: 1, resource: { buffer: b.phCount } },
                ],
            });

            // Group 2: pion pool (packed) + piCount
            const g2 = this.device.createBindGroup({
                label: 'quantumRender_g2',
                layout: bindGroupLayouts[2],
                entries: [
                    { binding: 0, resource: { buffer: b.pionPool } },
                    { binding: 1, resource: { buffer: b.piCount } },
                ],
            });

            this._quantumBindGroups = [g0, g1, g2];
            this._quantumReady = true;
        } catch (e) {
            console.warn('[physsim] Quantum bind group creation failed:', e.message);
        }
    }

    /** Create arrow render pipeline for force/velocity vectors. */
    async _initArrowRendering() {
        try {
            const { pipeline, bindGroupLayout } =
                await createArrowRenderPipeline(this.device, this.format, this.isLight, this._wgslConstants || '');
            this._arrowPipeline = pipeline;

            const b = this.buffers;

            // Pre-allocate per-type uniform buffers + bind groups (G4 batching).
            // 13 slots: types 0-10 (force components), 11 (total force), 12 (velocity).
            // This allows all arrow types to be drawn in one encoder with one submit.
            const ARROW_SLOT_COUNT = 13;
            this._arrowUniformBufs = [];
            this._arrowBindGroups = [];
            for (let i = 0; i < ARROW_SLOT_COUNT; i++) {
                const buf = this.device.createBuffer({
                    label: `arrowUniforms_${i}`,
                    size: 32, // ArrowUniforms: forceType(u32) + colorR/G/B + arrowScale + minMag + pad*2 = 32B
                    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                });
                this._arrowUniformBufs.push(buf);
                this._arrowBindGroups.push(this.device.createBindGroup({
                    label: `arrowRender_${i}`,
                    layout: bindGroupLayout,
                    entries: [
                        { binding: 0, resource: { buffer: this.cameraBuffer } },
                        { binding: 1, resource: { buffer: buf } },
                        { binding: 2, resource: { buffer: b.particleState } },
                        { binding: 3, resource: { buffer: b.particleAux } },
                        { binding: 4, resource: { buffer: b.allForces } },
                        { binding: 5, resource: { buffer: b.derived } },
                    ],
                }));
            }

            this._arrowReady = true;
        } catch (e) {
            console.warn('[physsim] Arrow render pipeline creation failed, skipping:', e.message);
        }
    }

    /** Create torque arc render pipelines (arc ribbon + arrowhead triangles). */
    async _initTorqueRendering() {
        try {
            const { arcPipeline, arrowPipeline, bindGroupLayout } =
                await createTorqueRenderPipeline(this.device, this.format, this.isLight, this._wgslConstants || '');
            this._torqueArcPipeline = arcPipeline;
            this._torqueArrowPipeline = arrowPipeline;

            const b = this.buffers;

            // Pre-allocate per-type uniform buffers + bind groups (G4 batching).
            // 5 slots: types 0-3 (torque components), slot 4 used for type 11 (total torque).
            const TORQUE_SLOT_COUNT = 6;
            this._torqueUniformBufs = [];
            this._torqueBindGroups = [];
            for (let i = 0; i < TORQUE_SLOT_COUNT; i++) {
                const buf = this.device.createBuffer({
                    label: `torqueUniforms_${i}`,
                    size: 32,
                    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                });
                this._torqueUniformBufs.push(buf);
                this._torqueBindGroups.push(this.device.createBindGroup({
                    label: `torqueRender_${i}`,
                    layout: bindGroupLayout,
                    entries: [
                        { binding: 0, resource: { buffer: this.cameraBuffer } },
                        { binding: 1, resource: { buffer: buf } },
                        { binding: 2, resource: { buffer: b.particleState } },
                        { binding: 3, resource: { buffer: b.particleAux } },
                        { binding: 4, resource: { buffer: b.allForces } },
                    ],
                }));
            }

            this._torqueReady = true;
        } catch (e) {
            console.warn('[physsim] Torque render pipeline creation failed, skipping:', e.message);
        }
    }

    /** Create ring render pipeline (ergosphere and selection). */
    async _initRingRendering() {
        try {
            const { pipeline, bindGroupLayout } =
                await createRingRenderPipeline(this.device, this.format, this.isLight, this._wgslConstants || '');
            this._ringPipeline = pipeline;

            const b = this.buffers;

            // Pre-allocate per-type ring uniform buffers + bind groups (G4 batching).
            // Slot 0: ergosphere, slot 1: selection.
            const RING_SLOT_COUNT = 2;
            this._ringUniformBufs = [];
            this._ringBindGroups = [];
            for (let i = 0; i < RING_SLOT_COUNT; i++) {
                const buf = this.device.createBuffer({
                    label: `ringUniforms_${i}`,
                    size: 48, // RingParams struct
                    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
                });
                this._ringUniformBufs.push(buf);
                this._ringBindGroups.push(this.device.createBindGroup({
                    label: `ringRender_${i}`,
                    layout: bindGroupLayout,
                    entries: [
                        { binding: 0, resource: { buffer: this.cameraBuffer } },
                        { binding: 1, resource: { buffer: b.particleState } },
                        { binding: 2, resource: { buffer: b.particleAux } },
                        { binding: 3, resource: { buffer: b.derived } },
                        { binding: 4, resource: { buffer: buf } },
                    ],
                }));
            }
            const fb = this.frameBuffers;
            this._ringBindGroupsView = fb && this._ringUniformBufs.map((buf, i) => this.device.createBindGroup({
                label: `ringRender_${i} (frame view)`,
                layout: bindGroupLayout,
                entries: [
                    { binding: 0, resource: { buffer: this.cameraBuffer } },
                    { binding: 1, resource: { buffer: fb.viewState } },
                    { binding: 2, resource: { buffer: fb.viewAux } },
                    { binding: 3, resource: { buffer: fb.viewDerived } },
                    { binding: 4, resource: { buffer: buf } },
                ],
            }));

            this._ringReady = true;
        } catch (e) {
            console.warn('[physsim] Ring render pipeline creation failed, skipping:', e.message);
        }
    }

    /**
     * Update camera uniform buffer. Call before render(). With a spacetime view
     * (src/spacetime.js) the matrices come from it: the plane tilted into time.
     */
    updateCamera(camera, view = null) {
        this.cameraX = camera.x;
        this.cameraY = camera.y;
        this.zoom = camera.zoom;
        // Build 2D view matrix (world -> clip)
        // clip.x = (worldX - cameraX) * zoom * 2 / canvasWidth
        // clip.y = -(worldY - cameraY) * zoom * 2 / canvasHeight  (y-flip for clip space)
        const sx = this.zoom * 2 / this.canvasWidth;
        const sy = -this.zoom * 2 / this.canvasHeight;
        const tx = -this.cameraX * sx;
        const ty = -this.cameraY * sy;

        // mat4x4 column-major — write directly into pre-allocated buffer
        const f = _cameraF32;
        if (view) {
            view.writeMatrices(f);
        } else {
        // View matrix
        f[0] = sx; f[1] = 0;  f[2] = 0; f[3] = 0;
        f[4] = 0;  f[5] = sy; f[6] = 0; f[7] = 0;
        f[8] = 0;  f[9] = 0;  f[10] = 0; f[11] = 0;   // h, a world line's time before now, flattens
        f[12] = tx; f[13] = ty; f[14] = 0; f[15] = 1;
        // Inverse view matrix
        const isx = 1 / sx;
        const isy = 1 / sy;
        f[16] = isx; f[17] = 0;   f[18] = 0; f[19] = 0;
        f[20] = 0;   f[21] = isy; f[22] = 0; f[23] = 0;
        f[24] = 0;   f[25] = 0;   f[26] = 1; f[27] = 0;
        f[28] = -tx * isx; f[29] = -ty * isy; f[30] = 0; f[31] = 1;
        }
        // Extra uniforms
        f[32] = this.zoom;
        f[33] = this.canvasWidth;
        f[34] = this.canvasHeight;
        f[35] = this.isLight ? 0.0 : 1.0;
        f[36] = this.relativityOn ? 1.0 : 0.0;
        f[37] = this.blackHoleOn ? 1.0 : 0.0;
        f[38] = this.frameOn && this.seen ? 1.0 : 0.0;
        f[39] = this.frameOn ? 1.0 : 0.0;
        f[40] = this.frameImages;
        f[41] = this.dpr;

        this.device.queue.writeBuffer(this.cameraBuffer, 0, _cameraData);
    }

    /**
     * Render one frame, every layer in order into one render pass: on a tiled GPU each pass
     * loads and stores the whole canvas, so a pass per layer cost more than the layers did.
     * Uniforms are written per layer (and per slot for the rings, arrows and torques) before
     * the submit, so each draw reads its own. The caller (main.js loop) only calls render()
     * when _dirty is true.
     */
    render(aliveCount, opts = {}) {
        if (!this._ready) return;

        const textureView = this.context.getCurrentTexture().createView();
        const encoder = this.device.createCommandEncoder({ label: 'render' });
        // The world lines are decimated by compute passes before the scene's one render pass
        if (opts.spacetime) this._encodeSpacetime(encoder, opts.spacetime, aliveCount);
        const pass = encoder.beginRenderPass({
            label: 'scene',
            colorAttachments: [{
                view: textureView,
                clearValue: this.isLight ? _bgLight : _bgDark,
                loadOp: 'clear',
                storeOp: 'store',
            }],
        });
        try { this._drawLayers(pass, aliveCount, opts); }
        finally {
            pass.end();
            this.device.queue.submit([encoder.finish()]);
        }
    }

    _drawLayers(pass, aliveCount, opts) {
        // In a non-lab frame the body passes draw the view buffers, frameImages per slot;
        // vectors, torques and the field and potential overlays are lab-only
        const frame = this.frameOn && !!this._bindGroupView;
        const instances = frame ? aliveCount * this.frameImages : aliveCount;

        // The background grid (lab rulers and the domain edge) on the cleared canvas
        {
            if (this._gridReady) {
                _gridF32[0] = this._domainW || 1;
                _gridF32[1] = this._domainH || 1;
                _gridU32[2] = this.periodic ? 1 : 0;
                _gridU32[3] = this.showGrid ? 1 : 0;
                _gridF32[4] = this.scaleA || 1;
                // The lens map's rectangle and the probe's star (GPUBackend sets this.lens)
                const lens = this.lens;
                _gridU32[5] = lens ? 1 : 0;
                _gridU32[6] = lens ? lens.res : 1;
                _gridU32[7] = lens && lens.star ? 1 : 0;
                _gridF32[8] = lens ? lens.left : 0;
                _gridF32[9] = lens ? lens.top : 0;
                _gridF32[10] = lens ? lens.width / lens.res : 1;
                _gridF32[11] = lens ? lens.height / lens.res : 1;
                _gridF32[12] = lens && lens.star ? lens.star.x : 0;
                _gridF32[13] = lens && lens.star ? lens.star.y : 0;
                _gridF32[14] = lens && lens.star ? lens.star.r : 1;
                _gridF32[15] = opts.spacetime ? opts.spacetime.tilt : 0;
                _gridF32[16] = opts.boxOrigin ? opts.boxOrigin[0] : 0;
                _gridF32[17] = opts.boxOrigin ? opts.boxOrigin[1] : 0;
                this.device.queue.writeBuffer(this._gridUniformBuffer, 0, _gridData);
                pass.setPipeline(this._gridPipeline);
                pass.setBindGroup(0, this._gridBindGroup);
                pass.draw(3);
            }
        }

        // The world lines, hanging below the present plane, or seen from straight above as
        // the plane view's trails
        if (opts.spacetime) this._renderSpacetime(pass, opts.spacetime, aliveCount);
        // While the lab boosts toward an observer, the bodies show where their world lines
        // pierce its present (vs_pierce) instead of where they are now
        const boosting = opts.spacetime && opts.spacetime.pierce === 2;

        // The bodies
        if (aliveCount > 0 && !boosting) {
            pass.setPipeline(this._pipeline);
            pass.setBindGroup(0, frame ? this._bindGroupView : this._bindGroup);
            // 6 vertices per quad (2 triangles), one instance per body (and image)
            pass.draw(6, instances);
        }

        // The scalar fields' hatching and the Fields overlay's Bz glyphs (lab only)
        if (!frame) {
            if (this._fieldRenderReady) {
                if (opts.higgsField) this.drawFieldOverlay(pass, 'higgs', opts.higgsField);
                if (opts.dilatonField) this.drawFieldOverlay(pass, 'dilaton', opts.dilatonField);
            }
            if (this._heatmapRenderReady && opts.heatmapBuffers) {
                this.drawHeatmapOverlay(pass, opts.heatmapBuffers, opts.heatmapOpts || {});
            }
        }

        // Photons, pions and leptons
        if (this._quantumReady) {
            const bgs = this._quantumBindGroups;
            pass.setPipeline(this._photonPipeline);
            pass.setBindGroup(0, bgs[0]);
            pass.setBindGroup(1, bgs[1]);
            pass.setBindGroup(2, bgs[2]);
            pass.draw(4, GPU_MAX_PHOTONS);
            pass.setPipeline(this._pionPipeline);
            pass.draw(4, GPU_MAX_PIONS + GPU_MAX_LEPTONS);
        }

        // Ring overlays (the ergosphere, the selection), each slot its own uniform buffer
        // (slot 0 = ergosphere, slot 1 = selection)
        if (this._ringReady && aliveCount > 0 && !boosting) {
            try {
                const ringDrawSlots = [];
                // Ergosphere: a dashed hairline in the text ink, only in black-hole mode
                if (opts.blackHoleEnabled) {
                    const [er, eg, eb] = this.isLight ? _textLight : _textDark;
                    _ringF32[0] = er; _ringF32[1] = eg; _ringF32[2] = eb; _ringF32[3] = this.isLight ? 0.55 : 0.6;
                    _ringF32[4] = 3; _ringF32[5] = 3; _ringF32[6] = 0.5;
                    _ringU32[7] = 0; _ringU32[8] = 0xFFFFFFFF;
                    this.device.queue.writeBuffer(this._ringUniformBufs[0], 0, _ringData);
                    ringDrawSlots.push(0);
                }
                // Selection: a solid accent hairline, the one red the scene spends on a body
                if (opts.selected >= 0) {
                    const [ar, ag, ab] = this.isLight ? _lightAccent : _darkAccent;
                    _ringF32[0] = ar; _ringF32[1] = ag; _ringF32[2] = ab; _ringF32[3] = 1;
                    _ringF32[4] = 0; _ringF32[5] = 0; _ringF32[6] = 0.625;
                    _ringU32[7] = 1; _ringU32[8] = opts.selected;
                    this.device.queue.writeBuffer(this._ringUniformBufs[1], 0, _ringData);
                    ringDrawSlots.push(1);
                }

                // (RING_SEGMENTS + 1) * 2 vertices close the strip; the selection draws only the
                // selected body's instances (its images in a frame), not one per body
                const images = frame ? this.frameImages : 1;
                for (const slot of ringDrawSlots) {
                    pass.setPipeline(this._ringPipeline);
                    pass.setBindGroup(0, frame ? this._ringBindGroupsView[slot] : this._ringBindGroups[slot]);
                    if (slot === 0) pass.draw(130, instances);
                    else if (opts.selected < aliveCount) pass.draw(130, images, 0, opts.selected * images);
                }
            } catch (e) {
                console.warn('[physsim] Ring render failed, disabling:', e.message);
                this._ringReady = false;
            }
        }

        // Force and velocity arrows: each type its own pre-allocated uniform buffer (slot =
        // draw index), so the writes all land before the submit yet each draw reads its own
        const wantsArrows = !frame && !boosting && this._arrowReady && aliveCount > 0 &&
            (this.showForce || this.showForceComponents || this.showVelocity);
        if (wantsArrows) {
            try {
                const enabledForces = opts.enabledForces || {};
                const zoom = this.zoom || 16;
                const invZoom = 1 / zoom;
                const arrowScale = 256.0;
                const minMag = 0.5 * invZoom;

                // Build list of (slot, forceType, color, scale, minMag) draws
                const arrowDraws = [];
                if (this.showForceComponents) {
                    const pairs = [
                        [0, enabledForces.gravity],
                        [1, enabledForces.coulomb],
                        [2, enabledForces.magnetic],
                        [3, enabledForces.gravitomag],
                        [4, enabledForces.nearZone],
                        [5, enabledForces.spinOrbit],
                        [6, enabledForces.radiation],
                        [7, enabledForces.yukawa],
                        [8, enabledForces.external],
                        [9, enabledForces.higgs],
                        [10, enabledForces.dilaton],
                    ];
                    for (const [ft, enabled] of pairs) {
                        if (enabled) {
                            arrowDraws.push({ slot: arrowDraws.length, ft, color: GPURenderer.forceColors(this.isLight)[ft] || [1, 1, 1], scale: arrowScale, minMag });
                        }
                    }
                } else if (this.showForce) {
                    // The total in the text ink: the one red is the selection's
                    arrowDraws.push({ slot: 0, ft: 11, color: this.isLight ? _textLight : _textDark, scale: arrowScale, minMag });
                }
                if (this.showVelocity) {
                    // Graphite and lighter, so it reads apart from the total force's text ink
                    const muted = inks(this.isLight).graphite;
                    arrowDraws.push({ slot: arrowDraws.length, ft: 12, color: muted, scale: 1.0, minMag: 1.0 * invZoom });
                }

                if (arrowDraws.length > 0) {
                    // Write all uniform buffers up front (queue-level, before encoder starts)
                    for (const { slot, ft, color, scale, minMag: mm } of arrowDraws) {
                        const buf = this._arrowUniformBufs[slot];
                        // Re-use the pre-allocated _arrowData ArrayBuffer for temp staging
                        _arrowU32[0] = ft;
                        _arrowF32[1] = color[0];
                        _arrowF32[2] = color[1];
                        _arrowF32[3] = color[2];
                        _arrowF32[4] = scale;
                        _arrowF32[5] = mm;
                        _arrowF32[6] = 0;
                        _arrowF32[7] = 0;
                        this.device.queue.writeBuffer(buf, 0, _arrowData);
                    }
                    for (const { slot } of arrowDraws) {
                        pass.setPipeline(this._arrowPipeline);
                        pass.setBindGroup(0, this._arrowBindGroups[slot]);
                        pass.draw(9, aliveCount);
                    }
                }
            } catch (e) {
                console.warn('[physsim] Arrow render failed, disabling:', e.message);
                this._arrowReady = false;
            }
        }

        // Torque arcs and their arrowheads, each type its own pre-allocated uniform buffer
        const wantsTorques = !frame && !boosting && this._torqueReady && aliveCount > 0 &&
            (this.showForce || this.showForceComponents);
        if (wantsTorques) {
            try {
                const torqueScale = 640.0; // FORCE_VECTOR_SCALE / INERTIA_K = 256 / 0.4
                const enabledForces = opts.enabledForces || {};

                // Build list of (slot, torqueType, color) draws
                const torqueDraws = [];
                if (this.showForceComponents) {
                    // spinOrbit: type 0, slot 0, purple
                    if (enabledForces.spinOrbit) torqueDraws.push({ slot: 0, type: 0, color: GPURenderer.torqueColors(this.isLight)[0] });
                    // frameDrag: type 1, slot 1, rose
                    if (enabledForces.gravitomag) torqueDraws.push({ slot: 1, type: 1, color: GPURenderer.torqueColors(this.isLight)[1] });
                    // tidal: type 2, slot 2, red
                    if (enabledForces.gravity) torqueDraws.push({ slot: 2, type: 2, color: GPURenderer.torqueColors(this.isLight)[2] });
                    // contact: type 3, slot 3, brown (always active with bounce)
                    torqueDraws.push({ slot: 3, type: 3, color: GPURenderer.torqueColors(this.isLight)[3] });
                    // superradiance: type 4, slot 5, indigo (requires dilaton + BH)
                    if (enabledForces.dilaton && opts.blackHoleEnabled) torqueDraws.push({ slot: 5, type: 4, color: GPURenderer.torqueColors(this.isLight)[4] });
                } else if (this.showForce) {
                    torqueDraws.push({ slot: 4, type: 11, color: this.isLight ? _textLight : _textDark });
                }

                if (torqueDraws.length > 0) {
                    // Write all uniform buffers up front
                    for (const { slot, type, color } of torqueDraws) {
                        const buf = this._torqueUniformBufs[slot];
                        _torqueU32[0] = type;
                        _torqueF32[1] = color[0];
                        _torqueF32[2] = color[1];
                        _torqueF32[3] = color[2];
                        _torqueF32[4] = torqueScale;
                        _torqueF32[5] = 0;
                        _torqueF32[6] = 0;
                        _torqueF32[7] = 0;
                        this.device.queue.writeBuffer(buf, 0, _torqueData);
                    }
                    for (const { slot } of torqueDraws) {
                        const bg = this._torqueBindGroups[slot];
                        // Arc ribbon (triangle-strip, ARC_SEGMENTS * 2 = 64 vertices), then
                        // the arrowhead (triangle-list, 3 vertices)
                        pass.setPipeline(this._torqueArcPipeline);
                        pass.setBindGroup(0, bg);
                        pass.draw(64, aliveCount);
                        pass.setPipeline(this._torqueArrowPipeline);
                        pass.draw(3, aliveCount);
                    }
                }
            } catch (e) {
                console.warn('[physsim] Torque render failed, disabling:', e.message);
                this._torqueReady = false;
            }
        }
    }

    /**
     * Force type colors matching CPU renderer (from renderer.js).
     * Index matches getForceVector() in arrow-render.wgsl.
     */
    static forceColors(isLight) { return isLight ? _forceLight : _forceDark; }

    static _buildForceColors(isLight) {
        const k = inks(isLight);
        return [
            k.umber,       // 0: gravity
            k.prussian,    // 1: coulomb
            k.verdigris,   // 2: magnetic
            k.madder,      // 3: gravitomag
            k.mulberry,    // 4: near-zone gravity beyond Newton (sienna is positive charge)
            k.violet,      // 5: spinCurv
            k.ochre,       // 6: radiation
            k.viridian,    // 7: yukawa
            k.graphite,    // 8: external
            k.sap,         // 9: higgs
            k.indigo,      // 10: dilaton
        ];
    }

    /**
     * Torque type colors matching CPU renderer.
     * 0: spinOrbit (violet), 1: frameDrag (madder), 2: tidal (umber), 3: contact (graphite).
     */
    static torqueColors(isLight) { return isLight ? _torqueLight : _torqueDark; }

    static _buildTorqueColors(isLight) {
        const k = inks(isLight);
        return [
            k.violet,      // 0: spinOrbit
            k.madder,      // 1: frameDrag
            k.umber,       // 2: tidal
            k.graphite,    // 3: contact
            k.indigo,      // 4: superradiance
        ];
    }

    /** Initialize field overlay render pipeline. Call after GPUPhysics has field buffers. */
    async initFieldOverlay() {
        if (this._fieldRenderReady) return;

        const { pipeline, bindGroupLayouts } =
            await createFieldRenderPipeline(this.device, this.format, this.isLight, this._wgslConstants || '');
        this._fieldRenderPipeline = pipeline;
        this._fieldRenderLayouts = bindGroupLayouts;

        // Separate uniform buffers per field to avoid writeBuffer race condition
        // when both Higgs and Dilaton draw in the same render pass
        this._fieldRenderUniformBuffers = {
            higgs: this.device.createBuffer({
                label: 'fieldRenderUniforms_higgs',
                size: 128,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            }),
            dilaton: this.device.createBuffer({
                label: 'fieldRenderUniforms_dilaton',
                size: 128,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            }),
        };

        this._fieldRenderReady = true;
    }

    /** Initialize heatmap overlay render pipeline. */
    async initHeatmapOverlay() {
        if (this._heatmapRenderReady) return;

        const { pipeline, bindGroupLayouts } =
            await createHeatmapRenderPipeline(this.device, this.format, this.isLight, this._wgslConstants || '');
        this._heatmapRenderPipeline = pipeline;
        this._heatmapRenderLayouts = bindGroupLayouts;

        this._heatmapRenderUniformBuffer = this.device.createBuffer({
            label: 'heatmapRenderUniforms',
            size: 80, // HeatmapRenderUniforms struct
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this._heatmapRenderReady = true;
    }

    /**
     * Ensure field render bind group exists for a given field.
     * @param {'higgs'|'dilaton'} which
     * @param {GPUBuffer} fieldBuffer - the field array buffer from GPUPhysics
     */
    _ensureFieldRenderBG(which, fieldBuffer) {
        if (this._fieldRenderBindGroups[which]) return;
        this._fieldRenderBindGroups[which] = this.device.createBindGroup({
            label: `fieldRender_${which}`,
            layout: this._fieldRenderLayouts[0],
            entries: [
                { binding: 0, resource: { buffer: fieldBuffer } },
                { binding: 1, resource: { buffer: this._fieldRenderUniformBuffers[which] } },
                { binding: 2, resource: { buffer: this.cameraBuffer } },
            ],
        });
    }

    /**
     * Draw field overlay for one field type.
     * @param {GPURenderPassEncoder} pass
     * @param {'higgs'|'dilaton'} which
     * @param {GPUBuffer} fieldBuffer
     */
    drawFieldOverlay(pass, which, fieldBuffer) {
        if (!this._fieldRenderReady || !fieldBuffer) return;
        this._ensureFieldRenderBG(which, fieldBuffer);

        // Write FieldRenderUniforms (pre-allocated buffer)
        const f = _fieldRenderF32;
        const u = _fieldRenderU32;
        f[0] = this.cameraX;
        f[1] = this.cameraY;
        f[2] = this.zoom;
        f[3] = this.canvasWidth;
        f[4] = this.canvasHeight;
        f[5] = this._domainW || 1;
        f[6] = this._domainH || 1;
        u[7] = this.isLight ? 1 : 0;
        u[8] = which === 'higgs' ? 0 : 1;
        f[9] = this.higgsVev ?? 1; f[10] = 0; f[11] = 0;
        const [c0, c1] = _fieldColors(which, this.isLight);
        f[12] = c0[0]; f[13] = c0[1]; f[14] = c0[2]; f[15] = 1.0;
        f[16] = c1[0]; f[17] = c1[1]; f[18] = c1[2]; f[19] = 1.0;
        this.device.queue.writeBuffer(this._fieldRenderUniformBuffers[which], 0, _fieldRenderData);

        pass.setPipeline(this._fieldRenderPipeline);
        pass.setBindGroup(0, this._fieldRenderBindGroups[which]);
        pass.draw(3); // fullscreen triangle
    }

    /**
     * Draw heatmap overlay.
     * @param {GPURenderPassEncoder} pass
     * @param {Object} heatmapBuffers - from GPUPhysics.getHeatmapBuffers()
     * @param {Object} opts - { viewLeft, viewTop, cellW, cellH, doGravity, doCoulomb, doYukawa }
     */
    drawHeatmapOverlay(pass, heatmapBuffers, opts) {
        if (!this._heatmapRenderReady || !heatmapBuffers) return;

        if (!this._heatmapRenderBindGroup) {
            this._heatmapRenderBindGroup = this.device.createBindGroup({
                label: 'heatmapRender_g0',
                layout: this._heatmapRenderLayouts[0],
                entries: [
                    { binding: 0, resource: { buffer: heatmapBuffers.gravPotential } },
                    { binding: 1, resource: { buffer: heatmapBuffers.elecPotential } },
                    { binding: 2, resource: { buffer: heatmapBuffers.yukawaPotential } },
                    { binding: 3, resource: { buffer: this._heatmapRenderUniformBuffer } },
                    { binding: 4, resource: { buffer: this.cameraBuffer } },
                    { binding: 5, resource: { buffer: heatmapBuffers.magField } },
                ],
            });
        }

        // Write HeatmapRenderUniforms (pre-allocated buffer)
        _heatmapRenderF32[0] = this.cameraX;
        _heatmapRenderF32[1] = this.cameraY;
        _heatmapRenderF32[2] = this.zoom;
        _heatmapRenderF32[3] = this.canvasWidth;
        _heatmapRenderF32[4] = this.canvasHeight;
        _heatmapRenderF32[5] = opts.viewLeft || 0;
        _heatmapRenderF32[6] = opts.viewTop || 0;
        _heatmapRenderF32[7] = opts.cellW || 1;
        _heatmapRenderF32[8] = opts.cellH || 1;
        _heatmapRenderF32[9] = HEATMAP_SENSITIVITY;
        _heatmapRenderF32[10] = HEATMAP_MAX_ALPHA / 255;
        _heatmapRenderU32[11] = this.isLight ? 1 : 0;
        _heatmapRenderU32[12] = opts.doGravity ? 1 : 0;
        _heatmapRenderU32[13] = opts.doCoulomb ? 1 : 0;
        _heatmapRenderU32[14] = opts.doYukawa ? 1 : 0;
        _heatmapRenderF32[15] = opts.tilt || 0;
        _heatmapRenderF32[16] = this._domainW || 1;
        _heatmapRenderF32[17] = this._domainH || 1;
        _heatmapRenderU32[18] = opts.doMagnetic ? 1 : 0;
        _heatmapRenderF32[19] = opts.glyphPx || this.zoom;
        this.device.queue.writeBuffer(this._heatmapRenderUniformBuffer, 0, _heatmapRenderData);

        pass.setPipeline(this._heatmapRenderPipeline);
        pass.setBindGroup(0, this._heatmapRenderBindGroup);
        pass.draw(3); // fullscreen triangle
    }

    /** Set domain dimensions for field rendering */
    setDomain(domainW, domainH) {
        this._domainW = domainW;
        this._domainH = domainH;
    }

    /**
     * Update theme. Swaps active pipeline pointers to additive (dark) or alpha (light).
     * The camera uniform buffer is NOT re-written here — the isDarkMode field is written
     * fresh each frame by updateCamera(), so the next frame will have the correct value.
     */
    setTheme(isLight) {
        this.isLight = isLight;

        // Swap particle pipeline.
        if (this._pipelineLight && this._pipelineDark) {
            this._pipeline = isLight ? this._pipelineLight : this._pipelineDark;
        }

        // Swap quantum pipelines.
        if (this._photonPipelineLight && this._photonPipelineDark) {
            this._photonPipeline = isLight ? this._photonPipelineLight : this._photonPipelineDark;
            this._pionPipeline   = isLight ? this._pionPipelineLight   : this._pionPipelineDark;
        }

        // Rebuild arrow pipeline (blend mode depends on theme).
        if (this._arrowReady) {
            this._arrowReady = false;
            this._initArrowRendering();
        }

        // Rebuild torque pipeline (blend mode depends on theme).
        if (this._torqueReady) {
            this._torqueReady = false;
            this._initTorqueRendering();
        }

        // Rebuild ring pipeline (blend mode depends on theme).
        if (this._ringReady) {
            this._ringReady = false;
            this._initRingRendering();
        }
    }

    /** Size in CSS px; the backing store is drawn at the device's pixel ratio (up to 2). */
    resize(width, height, dpr = 1) {
        this.dpr = dpr;
        this.canvas.width = Math.round(width * dpr);
        this.canvas.height = Math.round(height * dpr);
        this.canvasWidth = width;
        this.canvasHeight = height;
    }

    destroy() {
        const _d = b => { if (b) b.destroy(); };
        this.cameraBuffer.destroy();
        for (const b of this._arrowUniformBufs || []) b.destroy();
        for (const b of this._torqueUniformBufs || []) b.destroy();
        for (const b of this._ringUniformBufs || []) b.destroy();
        if (this._fieldRenderUniformBuffers) {
            this._fieldRenderUniformBuffers.higgs.destroy();
            this._fieldRenderUniformBuffers.dilaton.destroy();
        }
        _d(this._heatmapRenderUniformBuffer);
        this._arrowUniformBufs = this._torqueUniformBufs = this._ringUniformBufs = null;
        this._heatmapRenderUniformBuffer = null;
    }
}

// fetchShader imported from gpu-pipelines.js (single source of truth)

_forceLight = GPURenderer._buildForceColors(true);
_forceDark = GPURenderer._buildForceColors(false);
_torqueLight = GPURenderer._buildTorqueColors(true);
_torqueDark = GPURenderer._buildTorqueColors(false);
