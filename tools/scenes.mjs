// The tools' scenes: the two worlds, and the scenes the benchmarks and screenshots exercise that
// the worlds don't open on (prescribed bodies, frames, Seen and the streak plate, the lens, a
// beam). The page has had no figures since 2.5, so these are the figures' scenes kept as data for
// the tools, built on the page's own loader (src/worlds.js loadScene), with their knobs at the
// figures' defaults.
//
// installScenes runs in the page (page.evaluate serialises it, so it closes over nothing) and
// publishes:
//   window.__scene(name)  load a scene (async)
//   window.__sceneTick    what keeps the scene going (the beam's electrons, the jet's blobs, the
//                         Rindler scene's re-run), called once a frame by a requestAnimationFrame
//                         loop unless window.__sceneManual is set (shots.mjs steps by hand and
//                         calls it after each step, as the loop once called presetTick)
//   window.__sceneFit     the camera a scene's own observer wants, or null (sim.fitCamera())
// On a tree from before 2.5 (no sim.loadWorld), a scene loads as the figure it was
// (LEGACY), so tour, bench-ab and bench-b2b compare trees across the change; the cosmos there is
// the Kibble–Zurek figure with gravity switched on.
export const SCENE_NAMES = ['lab', 'cosmos', 'twin', 'wheel', 'rindler', 'seen', 'jet', 'brems', 'lens'];

export function installScenes() {
  if (window.__scene) return;
  const sim = window.sim;
  const PI = Math.PI, DEG = PI / 180;
  const LEGACY = { lab: 'cyclotron', cosmos: 'kibbleZurek', twin: 'twinBounce', wheel: 'wheel', rindler: 'accelerated',
    seen: 'seenSky', jet: 'superluminal', brems: 'bremsstrahlung', lens: 'microlensing' };
  const now = () => sim._gpuPhysics.simTime;
  // The camera on the observer: `cx` ahead of it, fitting half-extents (hw, hh) in world units
  const fitTo = (hw, hh, cx = 0) => () => {
    if (!sim.frames.active) { sim.fitCamera(); return; }
    sim.camera.reset(cx, 0, 0.92 * Math.min(sim.width / (2 * hw), sim.height / (2 * hh)));
  };

  // Each factory returns a scene for loadScene, with after(sim) (the observer, once spawned) and
  // tick(sim); `run` is the one load's state
  const FACTORIES = {
    twin: (lib, run, v = 0.8) => ({
      toggles: ['relativityEnabled'],
      modes: { collision: 'pass', boundary: 'despawn' },
      speed: 16, domain: [40, 32], view: { depth: Infinity },
      spawn(sim) {
        // Home at rest by the near wall, the traveller beside it on a shuttle at v turning at
        // proper acceleration 0.5 by the far wall, selected so its ticks send light
        const y = sim.domainH / 2, x = 3, alpha = 0.5;
        const g = 1 / Math.sqrt(1 - v * v), turn = (g - 1) / alpha;
        const coast = (sim.domainW - 2 * x - 2 * turn) / v;
        sim.addPrescribed({ kind: 'uniform', t0: 0, x, y: y - 3, wx: 0, wy: 0 }, { mass: 1 });
        const trav = sim.addPrescribed({ kind: 'shuttle', t0: 0, x, y: y + 3, nx: 1, ny: 0, v, alpha, coast }, { mass: 1 });
        if (trav >= 0) sim.select(trav);
      },
    }),

    wheel: (lib, run, v = 0.9) => ({
      toggles: ['relativityEnabled'],
      modes: { collision: 'pass', boundary: 'loop', topology: 'torus' },
      speed: 16,
      spawn(sim) {
        // The same wheel twice, rim speed 0.9: at rest, and crossing the torus at v
        const cx = sim.domainW / 2, cy = sim.domainH / 2;
        sim.addParticle(cx, cy - 12, 0, 0, { mass: 40, charge: 0, spin: 0.9 });
        sim.addParticle(cx, cy + 12, v, 0, { mass: 40, charge: 0, spin: 0.9 });
      },
    }),

    rindler: (lib, run, a = 0.08) => ({
      toggles: ['relativityEnabled'],
      modes: { collision: 'pass', boundary: 'despawn' },
      speed: 16, domain: [128, 48],
      spawn(sim) {
        // A Born-rigid lattice at rest in the frame of an observer accelerating at α along x,
        // its corner 1/α behind it; two bodies at rest in the lab dropped from its rest. The
        // run lasts while the history reaches back to the corner, then runs again
        const L = 1 / a, y = sim.domainH / 2, t = now(), xc = 6;
        Object.assign(run, { alpha: a, tc: t, xo: xc + L, yo: y, until: t + Math.min(110, 4.5 * L) });
        const lattice = [[0.25, 0], [0.5, 0], [1.5, 0], [2, 0],
          [0.5, -0.6], [1, -0.6], [1.5, -0.6], [0.5, 0.6], [1, 0.6], [1.5, 0.6]];
        let pick = -1;
        for (const [f, g] of lattice) {
          const xi = f * L;
          const idx = sim.addPrescribed({ kind: 'hyperbola', t0: t, x: xc + xi, y: y + g * L, nx: 1, ny: 0, alpha: 1 / xi }, { mass: 0.4 });
          if (f === 0.5 && g === 0) pick = idx;
        }
        for (const g of [-0.3, 0.3]) sim.addPrescribed({ kind: 'uniform', t0: t, x: xc + 0.75 * L, y: y + g * L, wx: 0, wy: 0 }, { mass: 1 });
        if (pick >= 0) sim.select(pick);
      },
      after(sim) {
        const f = sim.frames;
        f.alpha = run.alpha;
        f.direction = 0;
        sim.observe?.('accel');
        if (!f.active || lib.FRAME_KEYS[f.kind] !== 'accel') return;
        f.origin = [run.xo, run.yo];
        f.refT = run.tc;
        f.state = null;
        sim.framePanel?.syncAlpha?.();
        return fitTo(1.5 / run.alpha, 1 / run.alpha);
      },
      tick() { if (now() >= run.until) window.__scene('rindler'); },
    }),

    seen: (lib, run, v = 0.8) => ({
      toggles: ['relativityEnabled'],
      modes: { collision: 'pass', boundary: 'despawn' },
      speed: 16,
      spawn(sim) {
        // A ring of 24 lamps at rest and an eye shuttling through its centre at v, turning
        // inside the ring; seen from the eye, opening on a coast through the centre
        const cx = sim.domainW / 2, cy = sim.domainH / 2, R = 24, N = 24, t = now();
        for (let k = 0; k < N; k++) {
          const th = k * 2 * PI / N;
          sim.addPrescribed({ kind: 'uniform', t0: t, x: cx + R * Math.cos(th), y: cy + R * Math.sin(th), wx: 0, wy: 0 }, { mass: 2 });
        }
        const alpha = 0.5, g = 1 / Math.sqrt(1 - v * v), reach = 20;
        const c = { kind: 'shuttle', t0: 0, x: cx - reach, y: cy, nx: 1, ny: 0, v, alpha, coast: 2 * (reach - (g - 1) / alpha) / v };
        const sh = lib.shuttleShape(c);
        c.t0 = t - (sh.Ta + sh.Tc / 2);
        Object.assign(run, { R, k: Math.sqrt((1 + v) / (1 - v)) });
        const eye = sim.addPrescribed(c, { mass: 1 });
        if (eye >= 0) sim.select(eye);
      },
      after(sim) {
        sim.observe?.('particle', { seen: true });
        return fitTo(run.R * Math.min(run.k, 3) + 6, run.R + 6);
      },
    }),

    jet: (lib, run, theta = 18, v = 0.95) => {
      // An eye at rest and a core D away that ejects a blob every EVERY at v, θ off the line of
      // sight toward the eye; blobs ejected before now are born then, with their past
      const D = 80, EVERY = 10;
      const eject = (sim, t) => {
        const th = theta * DEG, g = 1 / Math.sqrt(1 - v * v);
        const ux = -v * Math.cos(th), uy = -v * Math.sin(th), age = now() - t;
        if (run.core[0] + ux * age < 0 || run.core[1] + uy * age < 0) return;
        sim.addPrescribed({ kind: 'uniform', t0: t, x: run.core[0], y: run.core[1], wx: g * ux, wy: g * uy }, { mass: 1, bornAt: t });
      };
      return {
        toggles: ['relativityEnabled'],
        modes: { collision: 'pass', boundary: 'despawn' },
        speed: 4, domain: [104, 64],
        spawn(sim) {
          const y = sim.domainH / 2, t = now(), x = 12;
          run.core = [x + D, y];
          const eye = sim.addPrescribed({ kind: 'uniform', t0: t, x, y, wx: 0, wy: 0 }, { mass: 1 });
          if (eye >= 0) sim.select(eye);
          sim.addPrescribed({ kind: 'uniform', t0: t, x: x + D, y, wx: 0, wy: 0 }, { mass: 3 });
          for (let k = 9; k >= 1; k--) eject(sim, t - k * EVERY);
          run.next = t;
        },
        after(sim) {
          sim.observe?.('particle', { seen: true });
          return fitTo(D / 2 + 8, 34, D / 2);
        },
        tick(sim) {
          const t = now();
          if (t >= run.next) { eject(sim, t); run.next = t + EVERY; }
        },
      };
    },

    brems: (lib, run, v = 0.95) => {
      // A nucleus of charge 6 and a beam of electrons at v, one every 24 from alternate edges
      // at the next impact parameter, so the momentum they hand the nucleus cancels
      const fire = (sim, x) => {
        const k = run.k++, dir = k % 2 ? -1 : 1;
        const b = [2, -4, 6, -3, 5, -7][k % 6];
        const x0 = x ?? (dir > 0 ? 1 : sim.domainW - 1);
        sim.addParticle(x0, sim.domainH / 2 + b, v * dir, 0, { mass: 0.3, charge: -1, spin: 0 });
        run.next = now() + 24;
      };
      return {
        toggles: ['coulombEnabled', 'magneticEnabled', 'relativityEnabled', 'radiationEnabled'],
        modes: { collision: 'pass', boundary: 'despawn' },
        speed: 32,
        spawn(sim) {
          const cx = sim.domainW / 2, cy = sim.domainH / 2;
          sim.addParticle(cx, cy, 0, 0, { mass: 60, charge: 6, spin: 0 });
          run.k = 0;
          fire(sim, cx - 18);
        },
        tick(sim) { if (now() >= run.next) fire(sim); },
      };
    },

    lens: (lib, run, M = 20) => ({
      toggles: ['gravityEnabled'],
      modes: { collision: 'pass', boundary: 'loop', topology: 'torus' },
      speed: 16, domain: [96, 96], view: { lensDistance: 1 },
      spawn(sim) {
        // A mass passing 0.3 Einstein radii from the probe's backdrop star: μ peaks near 3.4
        const cx = sim.domainW / 2, cy = sim.domainH / 2, thetaE = Math.sqrt(4 * M);
        sim.addParticle(cx - 36, cy + 0.3 * thetaE, 0.3, 0, { mass: M, charge: 0, spin: 0 });
        sim.lensPanel.setProbe(true, { x: cx, y: cy, r: 1.2 });
      },
    }),
  };

  const legacy = (name) => {
    const fig = LEGACY[name];
    if (sim.loadFigure) sim.loadFigure(fig);
    else { const s = document.getElementById('preset-select'); s.value = fig; s.dispatchEvent(new Event('change')); }
    if (name === 'cosmos') { sim.settings.gravityEnabled = true; sim.syncControls?.(); }
  };

  window.__sceneTick = null;
  window.__sceneFit = null;
  window.__scene = async (name) => {
    if (!(name in LEGACY)) throw new Error(`unknown scene ${name}; have ${Object.keys(LEGACY).join(', ')}`);
    window.__sceneTick = null;
    window.__sceneFit = null;
    if (!sim.loadWorld) { legacy(name); return; }
    const [W, F, P] = await Promise.all([import('./src/worlds.js'), import('./src/frames.js'), import('./src/prescribed.js')]);
    if (W.WORLDS[name]) { W.loadWorld(sim, name); return; }
    const run = {};
    const scene = FACTORIES[name]({ FRAME_KEYS: F.FRAME_KEYS, shuttleShape: P.shuttleShape }, run);
    W.loadScene(sim, scene);
    const fit = scene.after?.(sim) || null;
    if (fit) { window.__sceneFit = fit; fit(); }
    if (scene.tick) window.__sceneTick = () => scene.tick(sim);
  };

  // A cleared scene stops its tick and its camera
  const reset = sim.reset.bind(sim);
  sim.reset = () => { window.__sceneTick = null; window.__sceneFit = null; return reset(); };
  const loop = () => {
    if (!window.__sceneManual && window.__sceneTick) window.__sceneTick();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
