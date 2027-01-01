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
    'info.gravity.body': 'Attraction between all masses, $F = m_1 m_2/r^2$ ($G = 1$), exactly Newton\'s from contact outward and softened inside it. Without Relativity it is Newtonian. Under Relativity it is near-zone gravity from present positions: each body moves in the metric the others make, exact for a test body about a hole, Einstein–Infeld–Hoffmann at first post-Newtonian order, and closest to general relativity for unequal masses. Gravitational waves and their reaction are absent for now.',
    'info.coulomb.title': 'Coulomb',
    'info.coulomb.body': 'Electrostatic $F = q_1 q_2/r^2$, exact from contact outward and softened inside it. Like charges repel, opposites attract. Under Relativity charges act through their Liénard–Wiechert fields from where they were when their signal left, and the ledger books their equal-time (Darwin) energy; what the delayed fields do beyond it goes into the charges\' light. With Gravity, charge also enters the metric as Reissner–Nordström\'s.',
    'info.relativity.title': 'Relativity',
    'info.relativity.body': 'Enforces $|v| < c$ via proper velocity $\\mathbf{w} = \\gamma\\mathbf{v}$, and brings what motion adds to the laws: magnetism ($q\\mathbf{v}\\times\\mathbf{B}$, and dipoles from spinning charges), gravitomagnetism ($4m\\mathbf{v}\\times\\mathbf{B}_g$ of spinning masses, which drag frames) and spin–orbit kicks along field gradients (Stern–Gerlach, Mathisson–Papapetrou). With Gravity, each body moves in the metric the others make, near-zone post-Newtonian gravity exact for a test body about a hole. Enables signal delay: charges act through their Liénard–Wiechert fields from where they were when their signal left, softened and interpolated from the recorded world lines; the other laws act from present positions once the light of a source has arrived.',
    'info.radiation.title': 'Radiation',
    'info.radiation.body': 'Accelerating charges emit photons (Liénard–Larmor, with Landau and Lifshitz\'s reaction on the whole Lorentz force); bodies Yukawa accelerates emit pions ($P = \\tfrac13 g F^2$); black holes emit Hawking radiation. Each takes its energy from the emitter as it goes, rather than from one action with the forces: under Relativity a charge\'s photons overlap its Liénard–Wiechert field, which has already acted on the charges they reach. Gravitational radiation is withdrawn while its reaction is rebuilt.',
    'info.barneshut.title': 'Barnes–Hut',
    'info.barneshut.body': "Chosen by the count, not a switch: every pair is summed below 1536 bodies, and above that a Barnes–Hut quadtree, its opening angle growing from $\\theta = 0.1$ (forces within 0.01% of the pairwise sum) to 0.5 at 4096 bodies. Periodic domains and Relativity always sum every pair.",
    'info.collision.title': 'Collisions',
    'info.collision.body': '<b>Pass</b> — no contact. <b>Bounce</b> — Hertz elastic repulsion with friction. <b>Merge</b> — the pair becomes one body with their rest masses, charge, momentum and angular momentum; the kinetic energy it loses goes into the scalar fields, and the pair\'s binding leaves the ledger. Holes under Relativity with Gravity are captured instead, at the mass that keeps the energy.',
    'info.topology.title': 'Topology',
    'info.topology.body': '<b>Torus</b> — normal wrapping. <b>Klein bottle</b> — y-wrap mirrors x (non-orientable). <b>RP²</b> — both axes flip (non-orientable).',
    'info.blackhole.title': 'Black hole',
    'info.blackhole.body': 'Every body is a charged, spinning hole at its photon sphere ($1.866M$ uncharged, down to $M$ at $|Q| = M$), where contact is capture at the mass that keeps the energy. Spin is left out of the radius and the orbits, acting through gravitomagnetism; its Kerr–Newman horizon sets Hawking radiation, Schwinger discharge and extremal shedding. No hair: antimatter distinction is erased. Requires Relativity + Gravity.',
    'info.yukawa.title': 'Yukawa',
    'info.yukawa.body': 'A screened potential between masses, $V = -g\\,m_1 m_2\\,e^{-\\mu r}/r$: gravity-like within $1/\\mu$, vanishing beyond; $\\mu$ is the pion\'s mass. Under Relativity it is one Hamiltonian, in which each body\'s inertia is dressed by the potential it sits in (exact for a test body) and the pairs carry the massive exchange\'s velocity terms; with Gravity as well, the cross terms are derived too, so a bound pair gravitates as its energy. Not derived with it: the pions it radiates, and under expansion the dressing\'s share of the stretch\'s work.',
    'info.dilaton.title': 'Dilaton field',
    'info.dilaton.body': 'A scalar that sets the electromagnetic coupling where it stands: $\\mathcal{L} = -\\tfrac14 e^{g\\chi}F^2$, with $V=\\frac{1}{2}m_\\chi^2 \\chi^2$. A charge\'s field energy is part of its mass, which becomes $m + q^2(e^{-g\\chi} - 1)$: charges raise $\\chi$ around themselves and are drawn toward larger $\\chi$, matter and antimatter alike. Left out: the same coupling would scale the forces between charges by $e^{-g\\chi}$, and they don\'t feel $\\chi$; under the Higgs, Yukawa\'s range reads the whole mass, the charge\'s field energy included. Spinning holes amplify it by superradiance when $\\Omega_H > m_\\chi$. Requires Coulomb (the coupling) or Black holes (superradiance).',
    'info.expansion.title': 'Expansion',
    'info.expansion.body': 'The periodic domain (a torus) expands as a slice of an FRW universe: bodies at rest keep their comoving places, peculiar momenta and photon energies fall as $1/a$, fields feel Hubble friction, and bound systems keep their size. Choose the history, or let the contents set $H$. Not derived with it: the forces act on each slice as in flat space, Yukawa\'s dressing is left out of the stretch\'s work, and the fields\' gravity claims no closure.',
    'info.higgs.title': 'Higgs field',
    'info.higgs.body': 'Scalar field with a Mexican-hat potential. A body\'s mass follows the field where it sits, $m \\approx m_0|\\phi|$ down to $0.05\\,m_0$; it lowers $|\\phi|$ around itself and is drawn toward lower $|\\phi|$, into domain walls. Force, source and mass come from one function, so the energy closes, and each body\'s Yukawa range follows its mass. Left out: the pion\'s own mass stays $\\mu_0$, and where a body\'s energy would fall as its mass grows the field lets go of it.',
    'info.external.title': 'External fields',
    'info.external.body': '<b>Gravity</b> — uniform $\\mathbf{F}=m\\mathbf{g}$. <b>Electric</b> — uniform $\\mathbf{F}=q\\mathbf{E}$. <b>Magnetic $B_z$</b> — cyclotron motion via Boris rotation.',
    'info.fieldExcitation.title': 'Scalar field dynamics',
    'info.fieldExcitation.body': 'The fields are waves on a grid, and their ripples are the Higgs\'s and dilaton\'s analog particles; with both on, a portal coupling $\\tfrac12\\lambda\\phi^2\\chi^2$ passes energy between them. With Gravity the fields\' energy pulls the bodies and the bodies\' mass bends the fields\' metric, from one energy; a field\'s own gravity doesn\'t enter its motion.',
    'info.fieldDamping.title': 'Field damping',
    'info.fieldDamping.body': 'A friction on the fields\' motion, $-\\gamma\\dot\\phi$: $\\gamma = 2m_H$ damps the Higgs critically, so a disturbance settles without ringing, and $g\\,m_\\chi$ lets the dilaton ring about once. A viscosity on the grid\'s shortest waves comes with it, and so does the quench\'s heat bath, its partner. Not booked: it singles out the grid\'s rest frame, and the ledger doesn\'t count what it takes. Hubble friction acts either way.',
    'info.quantainter.title': 'Quanta interact',
    'info.quantainter.body': 'Gravity between quanta and Coulomb between pions, by Barnes–Hut tree walks, with π⁺π⁻ annihilation into photon pairs. Requires Gravity or Coulomb. Not booked: gravity between quanta has no energy in the ledger, and quanta don\'t pull the bodies.',

    // ── Readouts ──
    'ext.none': "none",
    'ext.at': "{m} at {a}°",
    'stats.pairwise': "pairwise",
    'stats.byTree': "by tree, θ {t}",
};

const STRINGS = { ...UI_STRINGS, ...REFERENCE_STRINGS };

/** The string under `key`, or the key itself where there is none. */
export const t = (key) => STRINGS[key] ?? key;
