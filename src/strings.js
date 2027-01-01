// ─── Strings ───
// The text JavaScript builds or rewrites, by key: `t(key)`. Text that sits in the markup is
// written there (index.html). The Shift+click reference pages are in strings-reference.js.

import { REFERENCE_STRINGS } from './strings-reference.js';

const UI_STRINGS = {
    // ── The colophon and scene tools ──
    'topbar.modeNormalTitle': 'Normal mode (X)',
    'topbar.modeAntimatterTitle': 'Antimatter mode (X)',
    'topbar.speedTitle': 'Speed',

    // ── The observer and the backdrop ──
    'frame.nowLagged': 'lab − {lag}',
    'frame.nowLab': 'lab',
    'frame.radarValue': 'τ {t} · {d} away',
    'frame.beyondFuture': 'past the horizon',
    'frame.beyondPast': 'out of reach',
    'frame.needSelection': "Select a body first",
    'info.lensing.title': 'Gravitational lensing',
    'info.lensing.body': 'The grid becomes a backdrop seen through the bodies as a thin lens: a pixel at $\\theta$ shows the backdrop at $\\beta = \\theta - \\alpha(\\theta)$, with $\\alpha = \\sum 4MD\\,(\\theta - \\theta_i)/|\\theta - \\theta_i|^2$. A lone mass makes an Einstein ring of radius $\\sqrt{4MD}$. The backdrop star’s magnification traces a microlensing light curve.',
    'frame.expanding': 'No observers in an expanding universe',
    'info.frames.title': 'Frames',
    'info.frames.body': 'Redraws the world as another observer sees it: every world line is cut by the observer’s “now”, tilted by relativity of simultaneity, and drawn in the observer’s coordinates. The view lags the lab so that everything shown has already happened.',

    // ── The worlds (worlds.js) ──
    'world.lab': "Lab",
    'world.cosmos': "Cosmos",

    // ── Expansion ──
    'sim.hubble': "H₀",
    'sim.hubbleVacuum': "vacuum H_Λ",
    'cosmo.hubbleRadiusShort': 'c/H',
    'cosmo.eventHorizonShort': 'event horizon',
    'cosmo.capped': 'Expansion stopped at a = 1000',

    // ── GPU / system ──
    'gpu.lostRestored': 'GPU device lost — restored from auto-save',
    'gpu.lostReset': 'GPU device lost — restarted empty',
    'webgpu.title': 'Worldline needs WebGPU',
    'webgpu.browsers': 'WebGPU is on by default in Chrome and Edge, in Safari 26 on macOS 26 and iOS 26, and in Firefox on Windows and on Apple Silicon Macs running macOS 26. On Linux it depends on the GPU driver.',
    'webgpu.close': 'Close',

    // ── Save / Load toasts ──
    'toast.cleared': 'Simulation cleared',
    'toast.stateLoaded': 'State loaded',
    'toast.invalidState': 'Invalid state file',
    'toast.parseFailed': 'Failed to parse state file',
    'toast.quickSaved': 'Quick saved',
    'toast.noQuickSave': 'No quick save found',
    'toast.quickLoaded': 'Quick loaded',
    'toast.quickLoadFailed': 'Failed to load quick save',

    // ── About panel ──
    'about.title': 'Worldline',
    'about.description': "Spawn bodies and watch them interact through gravity, electromagnetism and stranger forces, then tilt the plane into spacetime to see the world lines they trace. Open a lab or a cosmos, fling matter into orbit, follow a moving observer, and choose the laws the bodies obey.",
    'about.controls.addParticle': 'Add particle',
    'about.controls.addParticleVal': 'Click on canvas',
    'about.controls.fling': 'Fling particle',
    'about.controls.flingVal': 'Click + drag + release',
    'about.controls.spawnAntimatter': 'Spawn antimatter',
    'about.controls.spawnAntimatterVal': 'Right-click on canvas',
    'about.controls.pan': 'Pan',
    'about.controls.panVal': 'Middle-click + drag',
    'about.controls.zoom': 'Zoom',
    'about.controls.zoomVal': 'Scroll wheel / pinch',
    'about.controls.select': 'Select particle',
    'about.controls.selectVal': 'Click on particle',
    'about.controls.orbit': 'Tilt into spacetime',
    'about.controls.orbitVal': 'Alt or Shift + drag',

    // ── Keyboard shortcuts ──
    'shortcut.help.title': 'Keyboard shortcuts',
    'shortcut.group.view': 'View',
    'shortcut.group.worlds': "Worlds",
    'shortcut.group.simulation': 'Simulation',
    'shortcut.group.saveload': 'Save / load',
    'shortcut.pausePlay': 'Pause / play',
    'shortcut.resetSim': 'Reset simulation',
    'shortcut.speedUp': 'Speed up',
    'shortcut.slowDown': 'Slow down',
    'shortcut.stepForward': 'Step forward',
    'shortcut.toggleVel': "Velocity arrows",
    'shortcut.toggleAccel': "Acceleration arrows",
    'shortcut.toggleAccelComp': "Arrows by force",
    'shortcut.toggleGrid': "Rulers and key",
    'shortcut.toggleSpacetime': 'Plane or spacetime',
    'shortcut.toggleCoords': 'Lab or observer coordinates',
    'shortcut.cycleFrame': "Next observer",
    'shortcut.labFrame': "Back to the lab",
    'shortcut.toggleTheme': 'Toggle theme',
    'shortcut.toggleSidebar': "Toggle margin",
    'shortcut.closePanel': "Close margin",
    'shortcut.prevTab': 'Previous tab',
    'shortcut.nextTab': 'Next tab',
    'shortcut.zoomIn': 'Zoom in',
    'shortcut.zoomOut': 'Zoom out',
    'shortcut.zoomReset': 'Reset zoom',
    'shortcut.toggleAntimatter': 'Toggle antimatter mode',
    'shortcut.quickSave': 'Quick save',
    'shortcut.quickLoad': 'Quick load',
    'shortcut.downloadState': 'Download state',
    'shortcut.uploadState': 'Upload state',

    // ── Info popovers (short tooltip body) ──
    'info.energy.title': 'Energy',
    'info.energy.body': 'Sum of kinetic, potential, field, and radiated energy. "Drift" tracks cumulative numerical error as a percentage of initial energy.',
    'info.conserved.title': 'Conserved quantities',
    'info.conserved.body': 'Total momentum and angular momentum, including particle, field, and radiated contributions. Conserved to rounding with Newtonian gravity and Coulomb alone, summed pairwise.',
    'info.gravity.title': 'Gravity',
    'info.gravity.body': 'Attractive $1/r^2$ force between all masses ($F = m_1 m_2/r^2$, $G=1$).',
    'info.coulomb.title': 'Coulomb',
    'info.coulomb.body': 'Electrostatic $1/r^2$ force ($F = q_1 q_2/r^2$). Like charges repel, opposites attract.',
    'info.relativity.title': 'Relativity',
    'info.relativity.body': 'Enforces $|v| < c$ via proper velocity $\\mathbf{w} = \\gamma\\mathbf{v}$, and brings what motion adds to the laws: magnetism ($q\\mathbf{v}\\times\\mathbf{B}$, and dipoles from spinning charges), gravitomagnetism ($4m\\mathbf{v}\\times\\mathbf{B}_g$ of spinning masses, which drag frames) and spin–orbit kicks along field gradients (Stern–Gerlach, Mathisson–Papapetrou). With Gravity, each body moves in the metric the others make, near-zone post-Newtonian gravity exact for a test body about a hole. Enables signal delay: charges act through their Liénard–Wiechert fields from where they were when their signal left, softened and interpolated from the recorded world lines; the other laws act from present positions once the light of a source has arrived.',
    'info.radiation.title': 'Radiation',
    'info.radiation.body': 'Accelerating charges emit photons (Larmor); Yukawa interactions emit pions (scalar Larmor); black holes emit Hawking radiation. Causes orbital decay. Quadrupole radiation is withdrawn while its reaction is rebuilt.',
    'info.barneshut.title': 'Barnes–Hut',
    'info.barneshut.body': "Chosen by the count, not a switch: every pair is summed below 1536 bodies, and above that a Barnes–Hut quadtree, its opening angle growing from $\\theta = 0.1$ (forces within 0.01% of the pairwise sum) to 0.5 at 4096 bodies. Periodic domains and Relativity always sum every pair.",
    'info.collision.title': 'Collisions',
    'info.collision.body': '<b>Pass</b> — no contact. <b>Bounce</b> — Hertz elastic repulsion with friction. <b>Merge</b> — inelastic coalescence conserving mass, charge, and momentum.',
    'info.topology.title': 'Topology',
    'info.topology.body': '<b>Torus</b> — normal wrapping. <b>Klein bottle</b> — y-wrap mirrors x (non-orientable). <b>RP²</b> — both axes flip (non-orientable).',
    'info.blackhole.title': 'Black hole',
    'info.blackhole.body': 'Every body is a charged, spinning hole at its photon sphere ($1.866M$ uncharged, down to $M$ at $|Q| = M$), where contact is capture at the mass that keeps the energy. Its Kerr–Newman horizon sets Hawking radiation, Schwinger discharge and extremal shedding. No hair: antimatter distinction is erased. Requires Relativity + Gravity.',
    'info.yukawa.title': 'Yukawa',
    'info.yukawa.body': 'Screened $e^{-\\mu r}/r$ potential — gravity-like at short range, vanishes exponentially beyond $1/\\mu$. Models massive-mediator forces.',
    'info.dilaton.title': 'Dilaton field',
    'info.dilaton.body': 'A scalar that sets the electromagnetic coupling where it stands: $\\mathcal{L} = -\\tfrac14 e^{g\\chi}F^2$, with $V=\\frac{1}{2}m_\\chi^2 \\chi^2$. A charge\'s field energy is part of its mass, which becomes $m + q^2(e^{-g\\chi} - 1)$: charges raise $\\chi$ around themselves and are drawn toward larger $\\chi$, matter and antimatter alike. The forces between charges don\'t feel $\\chi$. Spinning BHs amplify it via superradiance when $\\Omega_H > m_\\chi$. Requires Coulomb (the coupling) or Black Hole (superradiance).',
    'info.expansion.title': 'Expansion',
    'info.expansion.body': 'The periodic domain (a torus) expands as a slice of an FRW universe: bodies at rest keep their comoving places, peculiar momenta and photon energies fall as $1/a$, fields feel Hubble friction, and bound systems keep their size. Choose the history, or let the contents set $H$.',
    'info.higgs.title': 'Higgs field',
    'info.higgs.body': 'Scalar field with a Mexican-hat potential. A body\'s mass follows the field where it sits, $m \\approx m_0|\\phi|$ down to $0.05\\,m_0$; it lowers $|\\phi|$ around itself and is drawn toward lower $|\\phi|$, into domain walls. Force, source and mass come from one function, so the energy closes. Each body\'s Yukawa range follows its mass.',
    'info.external.title': 'External fields',
    'info.external.body': '<b>Gravity</b> — uniform $\\mathbf{F}=m\\mathbf{g}$. <b>Electric</b> — uniform $\\mathbf{F}=q\\mathbf{E}$. <b>Magnetic $B_z$</b> — cyclotron motion via Boris rotation.',
    'info.fieldExcitation.title': 'Scalar field dynamics',
    'info.fieldExcitation.body': 'Merge collisions deposit Gaussian wave packets into active scalar fields. When gravity is on, field energy density gravitates particles and curves its own wave equation (weak-field GR).',
    'info.quantainter.title': 'Quanta interact',
    'info.quantainter.body': 'Gravity between quanta and pion↔pion Coulomb via Barnes–Hut tree walks. Requires Gravity or Coulomb. Includes π⁺π⁻ annihilation into photon pairs.',

    // ── Readouts ──
    'ext.none': "none",
    'ext.at': "{m} at {a}°",
    'stats.pairwise': "pairwise",
    'stats.byTree': "by tree, θ {t}",
};

const STRINGS = { ...UI_STRINGS, ...REFERENCE_STRINGS };

/** The string under `key`, or the key itself where there is none. */
export const t = (key) => STRINGS[key] ?? key;
