// ─── Effective Potential Plot ───
// V_eff(r) = V(r) + L²/(2μr²) for the selected particle vs the most massive other body. Under
// Relativity the reduced body moves in the reference's metric (src/metric.js), so gravity and the
// barrier are one term, μ[(N/S)√(1 + (L/μrS)²) − 1] with the charge's dressing: the exact
// effective potential of a test body in isotropic Reissner–Nordström, on the kernel.
// Fed from the GPU stats readback; draws curve + current-position marker on a sidebar canvas.

import { TWO_PI, YUKAWA_COUPLING, BOUND_LOOP } from './config.js';
import { kernel, kernelYukawa, bodyRadius, yukawaMuOf } from './kernel.js';
import { bodyMetric, metricW } from './metric.js';
import { minImage } from './topology.js';
import { drawPlotLabels } from './plot-labels.js';
import { relativitySectors } from './physics-contract.js';

const _PAL = window._PALETTE;
const N_SAMPLES = 200;
const _miOut = { x: 0, y: 0 };
const MARGIN = 28;

export default class EffectivePotentialPlot {
    constructor() {
        this.enabled = true;
        this.canvas = document.createElement('canvas');
        this.ctx = this.canvas.getContext('2d');
        this._vBuf = new Float64Array(N_SAMPLES);
        this._rBuf = new Float64Array(N_SAMPLES);
        this.currentR = 0;
        this.currentV = 0;
        this._valid = false;
        // R11: Cached CSS width (avoids reflow from clientWidth reads in draw loop)
        this._cachedWidth = 180;
        // R12: Dirty flag — skip 200-sample recomputation when key inputs unchanged
        this._lastSelId = -1;
        this._lastRefId = -1;
        this._lastR10 = -1; // r rounded to 1 decimal
        this._lastToggleKey = '';
    }

    /** R11: Call on resize to refresh cached CSS width. */
    cacheSize() {
        this._cachedWidth = this.canvas.clientWidth || 180;
    }

    reset() {
        this._valid = false;
        this._lastSelId = -1;
        this._lastRefId = -1;
    }

    /**
     * @param {Object} sel - selected body from the stats readback (index, posX, posY,
     *   velX, velY, mass, charge, angVel, magMoment, angMomentum)
     * @param {Object|null} ref - reference body (index, the same kinematics, radius)
     * @param {Object} settings - physics toggles and parameters
     * @param {Object} geom - domainW, domainH, boundaryMode, topology
     */
    update(sel, ref, settings, geom) {
        if (!this.enabled || !sel || !ref) { this._valid = false; return; }
        const physics = settings;

        // R12: Build toggle key and check if curve needs recomputation
        const toggleKey = `${physics.gravityEnabled}${physics.coulombEnabled}${physics.relativityEnabled}${physics.yukawaEnabled}${physics.higgsEnabled}${physics.blackHoleEnabled}${Math.round(ref.mass * 100)}${Math.round(ref.charge * 100)}${Math.round(ref.angVel * 100)}`;

        // Relative state (minimum-image for periodic boundaries)
        let dx, dy;
        if (geom.boundaryMode === BOUND_LOOP) {
            minImage(ref.posX, ref.posY, sel.posX, sel.posY,
                     geom.topology, geom.domainW, geom.domainH,
                     geom.domainW * 0.5, geom.domainH * 0.5, _miOut);
            dx = _miOut.x; dy = _miOut.y;
        } else {
            dx = sel.posX - ref.posX;
            dy = sel.posY - ref.posY;
        }
        const r = Math.sqrt(dx * dx + dy * dy) || 1;

        // R12: Skip full curve recomputation when key inputs haven't changed
        const r10 = Math.round(r * 10);
        if (sel.index === this._lastSelId && ref.index === this._lastRefId &&
            r10 === this._lastR10 && toggleKey === this._lastToggleKey && this._valid) {
            // Only update marker position (cheap)
            this.currentR = r;
            return;
        }
        this._lastSelId = sel.index;
        this._lastRefId = ref.index;
        this._lastR10 = r10;
        this._lastToggleKey = toggleKey;

        const dvx = sel.velX - ref.velX;
        const dvy = sel.velY - ref.velY;

        // Toggle state
        const grav = physics.gravityEnabled;
        const coul = physics.coulombEnabled;
        const rel = physics.relativityEnabled;
        const { magnetic: mag, gravitomag: gm } = relativitySectors(physics);
        const yuk = physics.yukawaEnabled;
        // The forces' compact kernel at the pair's contact distance
        const h = (sel.radius ?? bodyRadius(sel.mass)) + (ref.radius ?? bodyRadius(ref.mass));

        // Angular momentum (scalar in 2D): L = μ (r × v), or μ (r × w) in the reference's metric
        const mu = (sel.mass * ref.mass) / (sel.mass + ref.mass); // reduced mass
        let wRel = [dvx, dvy];
        if (rel) {
            const K = kernel(r, h)[0];
            wRel = metricW(wRel, grav ? ref.mass * K : 0, grav && coul ? ref.charge * K : 0);
        }
        const Lz = mu * (dx * wRel[1] - dy * wRel[0]);

        // Magnetic/GM moments (cached per-substep in computeAllForces)
        const selMu = sel.magMoment;
        const refMu = ref.magMoment;
        const selL = sel.angMomentum;
        const refL = ref.angMomentum;

        // Sample range: 0.5 to 4× current separation (clamped)
        const rMin = Math.max(h * 0.25, r * 0.1);
        const rMax = Math.max(r * 4, rMin * 10);

        for (let i = 0; i < N_SAMPLES; i++) {
            const t = i / (N_SAMPLES - 1);
            const ri = rMin + t * (rMax - rMin);
            this._rBuf[i] = ri;
            this._vBuf[i] = this._vEff(ri, sel, ref, mu, Lz, grav, coul, mag, gm, yuk,
                h, selMu, refMu, selL, refL, physics);
        }

        // Current position on curve
        this.currentR = r;
        this.currentV = this._vEff(r, sel, ref, mu, Lz, grav, coul, mag, gm, yuk,
            h, selMu, refMu, selL, refL, physics);
        this._valid = true;
        this._rMin = rMin;
        this._rMax = rMax;
    }

    _vEff(r, sel, ref, mu, Lz, grav, coul, mag, gm, yuk, h, selMu, refMu, selL, refL, physics) {
        const k = kernel(r, h);
        const invR = k[0];
        const invR3 = k[1];

        let v = 0;

        if (physics.relativityEnabled) {
            // The reduced body in the reference's metric: gravity and the barrier together
            const phi = grav ? ref.mass * invR : 0;
            const psi = grav && coul ? ref.charge * invR : 0;
            const { S, N } = bodyMetric(phi, psi);
            const l = mu > 0 ? Lz / (mu * r * S) : 0;
            v += mu * ((N / S) * Math.sqrt(1 + l * l) - 1);
            if (coul) v += sel.charge * psi * (1 / S - 1);
        } else {
            // Centrifugal barrier L²/(2μr²), Newton's gravity
            if (mu > 0) v += (Lz * Lz) / (2 * mu * r * r);
            if (grav) v -= sel.mass * ref.mass * invR;
        }

        // Coulomb: +q₁q₂/r
        if (coul) v += sel.charge * ref.charge * invR;

        // Magnetic dipole: +μ₁μ₂/r³ (the kernel's g3)
        if (mag) v += selMu * refMu * invR3;

        // GM dipole: -L₁L₂/r³
        if (gm) v -= selL * refL * invR3;

        // Yukawa: -g m₁m₂ e^{−μr}/r on the kernel, as the force is
        if (yuk) {
            const higgs = physics.higgsEnabled;
            const yMu = 0.5 * (yukawaMuOf(sel.mass, sel.baseMass, physics.yukawaMu, higgs)
                + yukawaMuOf(ref.mass, ref.baseMass, physics.yukawaMu, higgs));
            v -= YUKAWA_COUPLING * sel.mass * ref.mass * kernelYukawa(k, yMu)[0];
        }

        return v;
    }

    draw(isLight) {
        if (!this.enabled || !this._valid) return;

        const ps = this._cachedWidth;
        const dpr = window.devicePixelRatio || 1;
        const px = Math.round(ps * dpr);
        if (this.canvas.width !== px || this.canvas.height !== px) {
            this.canvas.width = px;
            this.canvas.height = px;
        }
        const c = this.ctx;
        c.setTransform(dpr, 0, 0, dpr, 0, 0);

        // Auto-scale V axis
        let vMin = Infinity, vMax = -Infinity;
        for (let i = 0; i < N_SAMPLES; i++) {
            const v = this._vBuf[i];
            if (isFinite(v)) {
                if (v < vMin) vMin = v;
                if (v > vMax) vMax = v;
            }
        }

        // Clip extreme values to keep the plot readable
        const vRange = vMax - vMin;
        if (vRange === 0 || !isFinite(vRange)) return;
        const vPad = vRange * 0.1;
        vMin -= vPad;
        vMax += vPad;
        const vSpan = vMax - vMin;

        const plotW = ps - MARGIN - 4;
        const plotH = ps - MARGIN - 4;

        c.clearRect(0, 0, ps, ps);
        c.fillStyle = isLight ? _PAL.light.panelSolid + '44' : _PAL.dark.canvas + '88';
        c.fillRect(0, 0, ps, ps);

        // Axes
        c.strokeStyle = isLight ? _PAL.light.text + '33' : _PAL.dark.text + '33';
        c.lineWidth = 0.5;
        c.beginPath();
        c.moveTo(MARGIN, 0); c.lineTo(MARGIN, ps);
        c.moveTo(0, ps - MARGIN); c.lineTo(ps, ps - MARGIN);
        c.stroke();

        // Zero line (if visible)
        if (vMin < 0 && vMax > 0) {
            const y0 = (ps - MARGIN) - ((-vMin) / vSpan) * plotH;
            c.strokeStyle = isLight ? _PAL.light.text + '18' : _PAL.dark.text + '18';
            c.setLineDash([4, 4]);
            c.beginPath();
            c.moveTo(MARGIN, y0);
            c.lineTo(ps, y0);
            c.stroke();
            c.setLineDash([]);
        }

        // Labels
        drawPlotLabels(c, ps, MARGIN, 'V', 'eff', isLight);

        // Draw curve
        c.beginPath();
        c.lineWidth = 1.5;
        let started = false;
        for (let i = 0; i < N_SAMPLES; i++) {
            const v = this._vBuf[i];
            if (!isFinite(v)) continue;
            const x = MARGIN + (i / (N_SAMPLES - 1)) * plotW;
            const y = (ps - MARGIN) - ((v - vMin) / vSpan) * plotH;
            if (!started) { c.moveTo(x, y); started = true; }
            else c.lineTo(x, y);
        }
        c.strokeStyle = (isLight ? _PAL.light : _PAL.dark).inks.prussian + 'CC';
        c.stroke();

        // Current position marker
        const rNorm = (this.currentR - this._rMin) / (this._rMax - this._rMin);
        if (rNorm >= 0 && rNorm <= 1 && isFinite(this.currentV)) {
            const cx = MARGIN + rNorm * plotW;
            const cy = (ps - MARGIN) - ((this.currentV - vMin) / vSpan) * plotH;
            c.fillStyle = isLight ? _PAL.light.accent : _PAL.dark.accent;
            c.beginPath();
            c.arc(cx, cy, 4, 0, TWO_PI);
            c.fill();
        }
    }
}
