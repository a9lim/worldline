// ─── The two worlds ───
// Each world is a minimal opening, already running, that the visitor takes over from its first
// frame. The lab is flat spacetime under every law but expansion, opening on charges of both
// signs gyrating in crossed fields. The cosmos is gravity and the Higgs, opening on the field
// cooling through its symmetry-breaking transition; expansion is the cosmos's to switch on (the
// World tab's Universe), and its opening leaves it off, since expansion with the quench was
// finicky (a9, 2026-12-30). The lab holds expansion off for as long as it is the world (ui.js
// update()), which is what makes the two different places rather than two openings.
//
// An opening is a scene, data that loadScene() takes through applyConfig(), the path a save
// takes too: `toggles` are the laws it turns on (every other is off), `settings` the store
// values it changes from their defaults, `modes`, `speed`, `domain` ([w, h], DEFAULT_DOMAIN
// square by default) and `view`; then spawn(sim) places its bodies as initial conditions, born
// at −∞ (Simulation.addParticle). tools/scenes.mjs builds the benchmarks' and screenshots'
// scenes on the same loader.
import { DEFAULT_DOMAIN, DEFAULT_SPEED_SCALE, PI } from './config.js';
import { TOGGLE_KEYS } from './physics-contract.js';
import { createPhysicsSettings, applyConfig } from './physics-settings.js';
import { startQuench } from './quench.js';

// The view a scene starts from: what it doesn't turn on is off (the rulers and key are the
// visitor's own choice and stay as they are)
const SCENE_VIEW = {
    showVelocity: false, showForce: false, showForceComponents: false,
    fields: false, lensDistance: 1, depth: 0,
};

export const WORLDS = {
    lab: {
        toggles: ['coulombEnabled', 'relativityEnabled', 'radiationEnabled'],
        settings: { extBz: 1, extElectric: 0.15, extElectricAngle: PI / 2 },
        modes: { collision: 'pass', boundary: 'loop', topology: 'torus' },
        speed: 16,
        spawn(sim) {
            // Gyration radius r = w m/(|q|B) and angular rate qB/(γm): at |q| = 0.17 and B = 1, a
            // body at 0.5c turns on a radius 3.4 every 43, one at 0.8c on 7.8 every 62. The drift
            // E×B/B² = 0.15c is the same for either sign. Synchrotron power (2/3)(q⁴B²/m²)w²
            // drains the gyration with an e-folding of 540–670 in kinetic energy, half a minute
            // or more on screen at this speed, in photons of 0.02, beamed forward at speed.
            const W = sim.domainW, H = sim.domainH;
            const spots = [[0.2, 0.25], [0.45, 0.2], [0.75, 0.3], [0.3, 0.55], [0.6, 0.5], [0.85, 0.62], [0.2, 0.8], [0.55, 0.82]];
            spots.forEach(([fx, fy], i) => {
                const q = i % 2 ? -0.17 : 0.17;
                const v = 0.5 + 0.3 * ((i * 37) % 7) / 6;
                const a = i * 2.1;
                sim.addParticle(fx * W, fy * H, v * Math.cos(a), v * Math.sin(a), { mass: 1, charge: q, spin: 0 });
            });
        },
    },

    cosmos: {
        domain: [128, 128],
        toggles: ['gravityEnabled', 'higgsEnabled'],
        settings: { higgsMass: 0.75, quenchTime: 120 },
        modes: { collision: 'pass', boundary: 'loop', topology: 'torus' },
        speed: 16,
        spawn(sim) {
            // The symmetric phase, φ ≈ 0 under a Langevin bath, its mass term crossing the
            // transition τ_Q in (quench.js); the Higgs section's quench time runs it again
            startQuench(sim);
        },
    },
};
export const WORLD_KEYS = Object.keys(WORLDS);

/** A scene's configuration for applyConfig(): what it sets, and the defaults for the rest. */
export function sceneConfig(scene) {
    const settings = createPhysicsSettings();
    for (const k of TOGGLE_KEYS) settings[k] = (scene.toggles || []).includes(k);
    Object.assign(settings, scene.settings);
    return {
        settings,
        modes: { topology: 'torus', ...scene.modes },
        speed: scene.speed ?? DEFAULT_SPEED_SCALE,
        view: { ...SCENE_VIEW, ...scene.view },
    };
}

/**
 * Load a scene: leave any observer for the lab (before the domain sets the lab's camera), clear,
 * set the domain and the configuration, so the GPU has the scene's settings before anything
 * spawns, then spawn its bodies.
 */
export function loadScene(sim, scene) {
    sim.observe?.('lab');
    sim.reset();
    const [domainW, domainH] = scene.domain ?? [DEFAULT_DOMAIN, DEFAULT_DOMAIN];
    sim.setDomain(domainW, domainH);
    applyConfig(sim, sceneConfig(scene));
    sim._spawningInitial = true;
    try { scene.spawn?.(sim); } finally { sim._spawningInitial = false; }
    sim.stats.resetBaseline();
}

/** Open world `key`: it becomes the world (its locks apply from here on), and its opening runs. */
export function loadWorld(sim, key) {
    const world = WORLDS[key];
    if (!world) return;
    sim.world = key;
    loadScene(sim, world);
}
