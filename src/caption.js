// ─── The caption ───
// One live italic line under the scene: the world's name, then what is happening in it (the
// bodies, or the Higgs's quench while one runs), the observer's values, the selected body's,
// and the pace when time runs slow, · between them. Rebuilt a few times a second and written
// only on change.
import { getLang, t } from './i18n.js';

const fmt = (x, d = 2) => (Math.abs(x) >= 1000 ? Math.round(x).toLocaleString('en-US') : x.toFixed(d));

const TEXT = {
    en: {
        title: (name) => `${name}.`,
        sep: ' · ',
        bodies: (n) => (n ? `${n} ${n === 1 ? 'body' : 'bodies'}` : 'no bodies'),
        observer: (g, lag) => `γ ${g}` + (lag ? ` · now = lab − ${lag}` : ''),
        selected: (v, tau) => `red body ${v}c · τ ${tau}`,
        pace: (x) => `time ${x}×`,
        quenchBefore: (T) => `transition in ${T}`,
        quenchOrdering: (T, pct) => `${T} past transition · ordered ${pct}%`,
        quenchAfter: (T, pct, n0, n) => `${T} past transition · ordered ${pct}% · walls ${n0} → ${n}`,
    },
    ja: {
        title: (name) => name,
        sep: '・',
        bodies: (n) => (n ? `物体${n}個` : '物体なし'),
        observer: (g, lag) => `γ ${g}` + (lag ? `・今 = 実験室 − ${lag}` : ''),
        selected: (v, tau) => `赤い物体 ${v}c・τ ${tau}`,
        pace: (x) => `時間 ${x}×`,
        quenchBefore: (T) => `転移まで${T}`,
        quenchOrdering: (T, pct) => `転移から${T}・秩序化 ${pct}%`,
        quenchAfter: (T, pct, n0, n) => `転移から${T}・秩序化 ${pct}%・壁 ${n0} → ${n}`,
    },
};

export default class Caption {
    constructor(sim) {
        this.sim = sim;
        this.titleEl = document.getElementById('caption-title');
        this.el = document.getElementById('caption-text');
        this._force = true;
        this._at = -Infinity;
    }

    /** Rewrite on the next update, without waiting out the throttle. */
    refresh() { this._force = true; }

    /** The Higgs's quench while one runs (quench.js): the time to the transition, then what the field measures. */
    _quenchText(L) {
        const sim = this.sim, gp = sim._gpuPhysics;
        const q = gp && sim.settings.higgsEnabled ? gp._higgsQuench : null;
        if (!q) return '';
        const left = q.tau - (gp.simTime - q.t0);
        if (left > 0) return L.quenchBefore(fmt(left, 0));
        const m = sim.quench && sim.quench.summary;
        const pct = m ? Math.round(100 * m.ordered) : 0;
        if (!m || !m.formed || m.ordered < 0.5) return L.quenchOrdering(fmt(-left, 0), pct);
        return L.quenchAfter(fmt(-left, 0), pct, m.formed.walls.toPrecision(2), m.walls.toPrecision(2));
    }

    update() {
        const sim = this.sim;
        const L = TEXT[getLang()] || TEXT.en;
        const title = L.title(t('world.' + sim.world, sim.world));
        if (this.titleEl.textContent !== title) this.titleEl.textContent = title;

        const now = performance.now();
        if (!this._force && now - this._at < 250) return;
        this._at = now;
        this._force = false;

        const parts = [];
        const f = sim.frames;
        if (f.active) {
            const st = f.state;
            const v = st && st.valid ? Math.hypot(st.ux, st.uy) : f.boostSpeed;
            const g = 1 / Math.sqrt(1 - Math.min(v * v, 0.9999));
            parts.push(L.observer(fmt(g), st && st.valid && st.lag > 0.05 ? fmt(st.lag, 1) : ''));
        } else {
            const n = sim.gpu ? sim.gpu.physics.aliveCount : 0;
            const quench = this._quenchText(L);
            if (n || !quench) parts.push(L.bodies(n));
            if (quench) parts.push(quench);
        }
        const sel = sim.selectedIdx >= 0 ? sim.stats.selected : null;
        if (sel) parts.push(L.selected(fmt(sel.speed), fmt(sel.tau, 1)));
        // Time running slower than the speed asks, the step's budget having bound (main.js
        // _pace), in the speed control's units; shown below 90% of it and until back past 97%
        this._slow = sim.pace < (this._slow ? 0.97 : 0.9);
        if (this._slow) parts.push(L.pace(fmt(sim.speedScale / 16 * sim.pace)));
        const text = parts.filter(Boolean).join(L.sep);
        if (this.el.textContent !== text) this.el.textContent = text;
    }
}
