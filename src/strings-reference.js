// ─── Reference pages ───
// Long-form physics content for the Shift+click overlay (reference.js): each concept is
// `ref.<concept>.title` and `ref.<concept>.body`. Bodies are trusted HTML with LaTeX,
// which KaTeX renders.

export const REFERENCE_STRINGS = {
    'ref.gravity.title': 'Newtonian gravity',
    'ref.gravity.body': `
<p>Every massive particle attracts every other massive particle. In natural units ($G = c = 1$), gravity is the simplest long-range force — and the architect of all large-scale structure in the universe.</p>

<h3>Lagrangian</h3>
<p>$$\\mathcal{L} = \\frac{1}{2}m v^2 + \\frac{m_1 m_2}{r}$$</p>
<p>The positive sign on the potential term means gravity lowers the total energy as particles approach — the system naturally tends toward collapse.</p>

<h3>Force</h3>
<p>$$\\mathbf{F} = +\\frac{m_1 m_2}{r^2}\\,\\hat{r}$$</p>
<p>Always attractive, with $1/r^2$ falloff — a geometric consequence of flux spreading over spherical surfaces. Plummer softening ($r \\to \\sqrt{r^2 + \\epsilon^2}$, $\\epsilon^2 = 64$) prevents divergence at close approach.</p>

<h3>Potential energy</h3>
<p>$$V(r) = -\\frac{m_1 m_2}{r}$$</p>
<p>Negative and unbounded below. Total energy $E = \\text{KE} + V$ determines the orbit type:</p>
<ul>
<li>$E < 0$: bound orbit (ellipse)</li>
<li>$E = 0$: parabolic escape</li>
<li>$E > 0$: hyperbolic flyby</li>
</ul>

<h3>Kepler orbits</h3>
<p>A test particle orbiting mass $M$ follows a conic section. For circular orbits:</p>
<p>$$v_{\\text{circ}} = \\sqrt{\\frac{M}{r}}, \\qquad T = 2\\pi\\sqrt{\\frac{r^3}{M}}$$</p>
<p>This is Kepler's third law: the orbital period squared is proportional to the semi-major axis cubed. The "Orbit" spawn mode uses this formula to give new particles exactly circular velocity.</p>

<h3>Escape velocity</h3>
<p>$$v_{\\text{esc}} = \\sqrt{\\frac{2M}{r}} = \\sqrt{2}\\,v_{\\text{circ}}$$</p>
<p>A particle launched at exactly this speed has zero total energy and will coast to infinity, never returning.</p>

<h3>Two-body reduction</h3>
<p>Any two gravitating bodies can be reduced to an equivalent one-body problem using the reduced mass $\\mu = m_1 m_2/(m_1+m_2)$. The relative separation traces a Kepler ellipse. In pairwise mode with gravity only, this simulation conserves energy and angular momentum to machine precision.</p>

<h3>Tidal locking</h3>
<p>Tidal locking synchronizes a body's rotation with its orbital period, so it always shows the same face to its companion. The Moon is tidally locked to Earth.</p>
<p>$$\\tau = -\\text{TIDAL\\_STRENGTH}\\cdot\\frac{C^2\\,R^5}{r^6}\\,(\\omega_{\\text{spin}}-\\omega_{\\text{orbit}})$$</p>
<p>where the coupling $C = m_{\\text{other}} + q_1 q_2/m$ combines gravitational and electrostatic tidal fields. The $r^{-6}$ dependence makes tidal torque extremely sensitive to distance — halving the separation increases it 64-fold.</p>
<p>A non-synchronous body develops a displaced tidal bulge whose gravitational pull creates a torque transferring angular momentum between spin and orbit:</p>
<ul>
<li>If $\\omega_{\\text{spin}} > \\omega_{\\text{orbit}}$: the body spins down, pushing the companion outward</li>
<li>If $\\omega_{\\text{spin}} < \\omega_{\\text{orbit}}$: the body spins up, pulling the companion inward</li>
</ul>
<p>Equilibrium is $\\omega_{\\text{spin}} = \\omega_{\\text{orbit}}$: tidal lock. The $C^2$ factor includes gravity-gravity, gravity-EM, EM-gravity, and EM-EM cross-terms. Always active when gravity is on (no separate toggle).</p>
`,

    'ref.coulomb.title': 'Coulomb force',
    'ref.coulomb.body': `
<p>The electrostatic interaction between charged particles — the force that governs chemistry, electricity, and the structure of every atom.</p>

<h3>Lagrangian</h3>
<p>$$\\mathcal{L} = \\frac{1}{2}m v^2 - \\frac{q_1 q_2}{r}$$</p>

<h3>Force</h3>
<p>$$\\mathbf{F} = -\\frac{q_1 q_2}{r^2}\\,\\hat{r}$$</p>
<p>Like charges ($q_1 q_2 > 0$) repel; opposite charges ($q_1 q_2 < 0$) attract. Same $1/r^2$ falloff as gravity, but with two crucial differences: charge comes in two signs, and the coupling can be far stronger.</p>

<h3>Potential energy</h3>
<p>$$V(r) = +\\frac{q_1 q_2}{r}$$</p>
<p>Positive for like charges (repulsive barrier), negative for opposite charges (attractive well). An electron-proton system has $V < 0$ at all distances, forming hydrogen-like bound orbits.</p>

<h3>Classical bound states</h3>
<p>With both gravity and Coulomb active, a massive positive nucleus can bind lighter negative charges in stable orbits. The effective potential has a minimum where gravitational + Coulomb attraction balances centrifugal repulsion. These are not quantum atoms, but they capture the essential orbital mechanics.</p>

<h3>Screening &amp; neutrality</h3>
<p>Unlike gravity (which only attracts), opposite charges cancel. A system with equal positive and negative charges appears neutral from far away. This is why electromagnetism doesn't dominate at cosmic scales — gravity does, because mass has only one sign.</p>
`,

    'ref.magnetic.title': 'Magnetic interactions',
    'ref.magnetic.body': `
<p>Magnetism comes from charges in motion. Worldline models two sources: translating charges, whose field acts on other moving charges through the Lorentz force, and spinning charges, which are magnetic dipoles.</p>

<h3>Lorentz force</h3>
<p>$$\\mathbf{F} = q\\,\\mathbf{v}\\times\\mathbf{B}$$</p>
<p>Always perpendicular to the velocity, so it does no work. In a uniform field a charge circles at radius $r_L = mv_\\perp/(qB)$. The Boris integrator applies this rotation exactly.</p>

<h3>Field of a moving charge</h3>
<p>$$\\mathbf{B} = \\frac{q\\,\\mathbf{v}\\times\\hat{\\mathbf{R}}}{R^2}$$</p>
<p>with $\\hat{\\mathbf{R}}$ pointing from the charge to the field point (Biot–Savart, the low-speed limit). Parallel currents attract: two like charges moving side by side repel less than at rest, because their magnetic attraction cancels a fraction $v^2$ of the Coulomb repulsion. Worldline uses the full Liénard–Wiechert field $\\mathbf{B} = \\hat{\\mathbf{n}}\\times\\mathbf{E}$ from the charge's delayed state, of which this is the leading term.</p>

<h3>Magnetic dipoles</h3>
<p>A spinning charged body is a magnetic dipole with moment $\\mu = q r^2\\omega/5$ (a uniformly charged sphere), perpendicular to the plane. Its field in the plane is $B_z = -\\mu/r^3$, and two dipoles side by side push apart with</p>
<p>$$F = \\frac{3\\mu_1\\mu_2}{r^4}$$</p>
<p>so aligned dipoles repel and opposed dipoles attract, like two bar magnets laid side by side. The force falls off as $1/r^4$ and matters only at close range.</p>
`,

    'ref.gravitomag.title': 'Gravitomagnetism',
    'ref.gravitomag.body': `
<p>General relativity predicts that mass currents produce a gravitational analogue of the magnetic field. Moving masses source a gravitomagnetic field $\\mathbf{B}_g$, and spinning masses drag the space around them (frame dragging).</p>

<h3>Gravitomagnetic Lorentz force</h3>
<p>$$\\mathbf{F} = 4m\\,\\mathbf{v}\\times\\mathbf{B}_g$$</p>
<p>The factor 4 comes from the linearized Einstein equations. Like the magnetic force it bends paths without doing work, and the Boris integrator applies it as a rotation.</p>

<h3>Field of a moving mass</h3>
<p>$$\\mathbf{B}_g = -\\frac{m\\,\\mathbf{v}\\times\\hat{\\mathbf{R}}}{R^2}$$</p>
<p>The magnetic form with the opposite sign, because like masses attract where like charges repel. Parallel mass currents therefore repel gravitomagnetically, the reverse of electric currents. With the Lorentz force above it is the $\\mathbf{v}_1\\cdot\\mathbf{v}_2$ part of the Einstein–Infeld–Hoffmann equations, which near-zone gravity's pair terms already carry; so a moving mass pulls on orbits through those, and this field acts only through its gradient, on spins (spin–orbit).</p>

<h3>Field of a spinning mass</h3>
<p>$$B_{g,z} = \\frac{J}{2r^3}$$</p>
<p>in the plane, for angular momentum $J$ perpendicular to it. It slows prograde orbits and speeds retrograde ones, $\\Omega \\approx \\Omega_K \\mp J/r^3$, so a prograde circular orbit takes longer than a retrograde one by $4\\pi J/M$: the gravitomagnetic clock effect (Cohen and Mashhoon, 1993).</p>

<h3>Spin–spin force</h3>
<p>$$F = \\frac{3L_1 L_2}{r^4}\\ \\text{(attractive)}$$</p>
<p>with $L = 2mr^2\\omega/5$ for a uniform sphere. Aligned spins side by side attract, the reverse of magnetic dipoles.</p>

<h3>The analogy</h3>
<table style="width:100%;border-collapse:collapse;margin:12px 0">
<tr><th style="text-align:left;padding:4px 8px">Electromagnetism</th><th style="text-align:left;padding:4px 8px">Gravitoelectromagnetism</th></tr>
<tr><td style="padding:4px 8px">Charge $q$</td><td style="padding:4px 8px">Mass $m$</td></tr>
<tr><td style="padding:4px 8px">Parallel currents attract</td><td style="padding:4px 8px">Parallel mass currents repel</td></tr>
<tr><td style="padding:4px 8px">Moment $\\mu = qr^2\\omega/5$; aligned dipoles repel</td><td style="padding:4px 8px">Spin $L = 2mr^2\\omega/5$; aligned spins attract</td></tr>
<tr><td style="padding:4px 8px">$\\mathbf{F} = q\\mathbf{v}\\times\\mathbf{B}$</td><td style="padding:4px 8px">$\\mathbf{F} = 4m\\mathbf{v}\\times\\mathbf{B}_g$</td></tr>
</table>

<p>Frame dragging also turns gyroscopes: a spinning mass precesses each nearby body's spoke (Lense–Thirring precession), the effect Gravity Probe B measured around the Earth.</p>
`,

    'ref.relativity.title': 'Relativity',
    'ref.relativity.body': `
<p>When particles move at appreciable fractions of $c$, Newtonian mechanics breaks down. Worldline integrates proper velocity, so no body ever reaches the speed of light.</p>

<h3>Proper velocity</h3>
<p>$$\\mathbf{w} = \\gamma\\mathbf{v}, \\qquad \\gamma = \\frac{1}{\\sqrt{1-v^2}}$$</p>
<p>Unlike ordinary velocity $\\mathbf{v}$ (bounded by $c$), proper velocity $\\mathbf{w}$ is unbounded. It is the state variable the simulation stores. With Gravity on, what is stored is the canonical momentum per unit mass in the others' metric (near-zone gravity, below), which equals $\\gamma\\mathbf{v}$ where no field acts.</p>

<h3>Conversion</h3>
<p>$$\\mathbf{v} = \\frac{\\mathbf{w}}{\\sqrt{1+w^2}}, \\qquad \\gamma = \\sqrt{1+w^2}$$</p>
<p>This guarantees $|\\mathbf{v}| < 1$ for any $\\mathbf{w}$: a body can be arbitrarily energetic but never reaches light speed.</p>

<h3>Relativistic energy</h3>
<p>$$E = \\gamma m, \\qquad \\text{KE} = (\\gamma - 1)m$$</p>
<p>At low speeds $\\text{KE} \\approx \\frac{1}{2}mv^2$. As $v \\to c$, $\\text{KE} \\to \\infty$, which is why no finite force accelerates a body to light speed. Energy totals include rest mass.</p>

<h3>Proper time</h3>
<p>$$\\frac{d\\tau}{dt} = \\sqrt{A - Bv^2} = \\frac{N}{S}\\sqrt{1 - \\frac{S^4}{N^2}\\,v^2}$$</p>
<p>Every body carries a clock that runs slow with speed and in the others' gravitational field, at its rate in their metric (near-zone gravity, below); without gravity it is $1/\\gamma$. It is exact for a free particle, for a clock held at rest near one mass and on a circular orbit about it, and the weak-field rate among many bodies. The spoke and the outline's clock run on it; decay, evaporation and discharge run on $dt/\\gamma$.</p>

<h3>Signal delay</h3>
<p>With Relativity on, forces travel at the speed of light. Every body's world line is recorded, and a body at time $t$ feels each source from the event on the source's world line where $|\\mathbf{x}(t) - \\mathbf{x}_s(t')| = t - t'$, on its past light cone.</p>
<p>Charges act through the Liénard–Wiechert fields, the exact fields of a point charge in arbitrary motion:</p>
<p>$$\\mathbf{E} = q\\left[\\frac{(\\hat{\\mathbf{n}}-\\boldsymbol{\\beta})(1-\\beta^2)}{\\kappa^3R^2} + \\frac{\\hat{\\mathbf{n}}\\times\\big((\\hat{\\mathbf{n}}-\\boldsymbol{\\beta})\\times\\dot{\\boldsymbol{\\beta}}\\big)}{\\kappa^3R}\\right], \\qquad \\mathbf{B} = \\hat{\\mathbf{n}}\\times\\mathbf{E}$$</p>
<p>Here $\\hat{\\mathbf{n}}$ and $R$ are the direction and distance from the delayed position, $\\boldsymbol{\\beta}$ and $\\dot{\\boldsymbol{\\beta}}$ the source's velocity and acceleration at that moment, and $\\kappa = 1 - \\hat{\\mathbf{n}}\\cdot\\boldsymbol{\\beta}$. The first term is the velocity field: for a charge in uniform motion it points from the charge's present position and flattens into a pancake around it. The second is the radiation field, which falls off only as $1/R$. Worldline softens both at short range and caps $1/\\kappa^3$ at 100.</p>
<p>Gravity, the Yukawa force and the dipole interactions act from their sources' present positions, as near-zone laws. That is signal delay expanded rather than dropped: in the near zone a delayed pull aims at where its source is now, up to its acceleration (Carlip, 2000), and what remains is radiation.</p>
<p>A body spawned by hand exerts no force anywhere until its light arrives, while the bodies already there act on it at once. A removed body acts from its last state, carried on in uniform motion, until its last light has passed. Bodies from a world's opening or loaded from a save have always existed.</p>
`,

    'ref.frames.title': 'Frames',
    'ref.frames.body': `
<p>The view can be drawn for an observer other than the lab. Worldline records every body's world line and redraws the scene on the observer's surface of simultaneity. Frames are a view: spawning and selecting still act in the lab.</p>

<h3>Slicing world lines</h3>
<p>An inertial observer moving at velocity $\\mathbf{u}$ calls simultaneous the events on the hyperplane</p>
<p>$$t - \\mathbf{u}\\cdot\\mathbf{x} = t_A - \\mathbf{u}\\cdot\\mathbf{X}_A$$</p>
<p>through its anchor event $(t_A, \\mathbf{X}_A)$. Each body is drawn where its world line crosses that plane, in the observer's coordinates. A lab separation $\\Delta$ along $\\mathbf{u}$ becomes $\\Delta/\\gamma$, velocities compose relativistically,</p>
<p>$$\\mathbf{v}' = \\frac{\\mathbf{v}_\\parallel - \\mathbf{u} + \\mathbf{v}_\\perp/\\gamma}{1 - \\mathbf{u}\\cdot\\mathbf{v}},$$</p>
<p>and each clock shows the proper time it had at the crossing. Clocks synchronized in the lab a distance $L$ apart along $\\mathbf{u}$ read $uL$ apart on the observer's slice: the relativity of simultaneity.</p>

<h3>The lagged view</h3>
<p>Ahead of the observer the slice reaches into the lab's future, which hasn't been computed. Worldline sets the observer's present far enough back, $t_A = t_{\\text{now}} - |\\mathbf{u}|\\gamma\\max x'_\\parallel$ over the visible area, that everything drawn has already happened. The Measure tab shows the lag, and says when part of the slice lies outside the recorded history (128 time units), where bodies are extrapolated at constant velocity.</p>

<h3>The frames</h3>
<ul>
<li><b>Zero momentum</b> moves with the system's total momentum, $\\mathbf{u} = \\mathbf{P}/E$.</li>
<li><b>Selected particle</b> is the body's instantaneous rest frame, re-tilted as it accelerates. Under constant proper acceleration $a$ its slices pivot about a line $1/a$ behind it, the Rindler horizon.</li>
<li><b>Boost</b> moves at a chosen speed and direction.</li>
<li><b>Co-rotating</b> turns at a chosen rate $\\Omega$ about the point at the centre of the view. It is not inertial and keeps the lab's slices.</li>
<li><b>Free fall</b> follows the selected particle with the lab's slices, accelerating with it: a uniform gravitational field vanishes and only tides remain, Einstein's equivalence principle as a button.</li>
</ul>
<p>With Relativity off every frame keeps the lab's slices (Galilean frames). A background grid of rulers at rest in the lab shows the lab lattice as the observer sees it, and the spacetime diagram plots nearby world lines in the observer's coordinates.</p>

<h3>The twin paradox on a torus</h3>
<p>A torus identifies opposite edges at equal lab time, which singles out the lab as a preferred frame. A traveller circling a torus of length $L$ at speed $v$ sees its own images, in its own frame, spaced $\\gamma L$ apart with clocks $\\gamma vL$ apart, and it meets the stay-at-home twin every lap, younger each time, without ever turning around (Barrow and Levin, 2001).</p>

<h3>Limits</h3>
<p>Trails, force arrows, the heatmap and the field overlays are lab-only. Quanta are drawn along straight paths back to their emission. On the Klein bottle and the projective plane only each body's primary image is drawn.</p>
`,

    'ref.lensing.title': 'Gravitational lensing',
    'ref.lensing.body': `
<p>Mass bends light. With lensing on, the background grid becomes a backdrop: a sheet far behind the plane, seen through the bodies' masses as a thin gravitational lens, looking along the axis perpendicular to the plane.</p>

<h3>The lens equation</h3>
<p>A ray that reaches the eye at angle $\\boldsymbol\\theta$ left the backdrop at</p>
<p>$$\\boldsymbol\\beta = \\boldsymbol\\theta - \\boldsymbol\\alpha(\\boldsymbol\\theta), \\qquad \\boldsymbol\\alpha(\\boldsymbol\\theta) = \\sum_i 4M_iD\\,\\frac{\\boldsymbol\\theta - \\boldsymbol\\theta_i}{|\\boldsymbol\\theta - \\boldsymbol\\theta_i|^2},$$</p>
<p>the gradient of a two-dimensional logarithmic potential, twice what Newtonian gravity would give a fast particle. Worldline works in lens-plane distances rather than angles, so the Backdrop distance slider sets $D = D_L D_{LS}/D_S$ in the simulation's length units. Each pixel draws the grid at $\\boldsymbol\\beta$, so the rulers bend around every mass. A tiny core, $10^{-4}$ of each lens's $4MD$, keeps a ray through a body finite.</p>

<h3>Einstein rings</h3>
<p>A backdrop point directly behind a lone mass is seen on a ring of radius</p>
<p>$$\\theta_E = \\sqrt{4MD}.$$</p>
<p>Off-axis it splits into two images, one outside the ring and one inside.</p>

<h3>Microlensing</h3>
<p>The backdrop star is a small disk in the backdrop. Lensing magnifies it by the total area of its images over its own area, $\\mu = \\sum_{\\text{images}} |\\det \\partial\\boldsymbol\\beta/\\partial\\boldsymbol\\theta|^{-1}$. For one point lens at separation $u$ (in Einstein radii),</p>
<p>$$\\mu(u) = \\frac{u^2 + 2}{u\\sqrt{u^2 + 4}},$$</p>
<p>so a lens drifting past the star brightens it along a symmetric light curve, the signature astronomers use to find dark objects and planets. Worldline measures $\\mu$ by shooting a ray through every cell of the view and counting those that land on the star, which works for any arrangement of lenses.</p>

<h3>Limits</h3>
<p>This is the weak, thin-lens approximation for lenses at rest at their current positions: no moving-lens corrections, time delays, or spin and charge effects. It has no black-hole shadow: around black holes Worldline masks the Schwarzschild capture impact parameter $3\\sqrt3\\,M$, an imposed overlay rather than a computed one. On a periodic domain each lens is taken once, at its image nearest the centre of the view. The photons moving in the plane are deflected separately, by twice the Newtonian pull. Lensing is drawn in the lab frame only.</p>
`,

    'ref.radiation.title': 'Radiation',
    'ref.radiation.body': `
<p>Accelerating charges radiate electromagnetic waves, carrying energy and momentum out of the system and causing orbits to decay. Larmor radiation, pion emission under Yukawa and Hawking radiation from black holes are modeled; quadrupole radiation, gravitational and electric, is withdrawn while its radiation reaction is rebuilt.</p>

<h3>Larmor dipole radiation</h3>
<p>Requires Coulomb. An accelerating charge radiates Liénard's power, Larmor's $\\tfrac23 q^2 a^2$ at low speed:</p>
<p>$$P = \\frac{2q^2}{3}\\,\\gamma^6\\left[a^2 - (\\mathbf{v}\\times\\mathbf{a})^2\\right]$$</p>
<p>The reaction on the emitter is Landau and Lifshitz's reduced form of the Abraham–Lorentz–Dirac force, which has no runaway solutions. With $\\mathbf{F}$ the whole Lorentz force, the magnetic $q\\,\\mathbf{v}\\times\\mathbf{B}$ included, and $\\tau = 2q^2/(3m)$:</p>
<p>$$\\mathbf{F}_{\\text{rad}} = \\tau\\left[\\frac{\\dot{\\mathbf{F}}}{\\gamma^3} + \\frac{q}{m}\\,\\mathbf{F}\\times\\mathbf{B} - \\frac{\\gamma^2}{m}\\left(F^2 - (\\mathbf{F}\\cdot\\mathbf{v})^2\\right)\\mathbf{v}\\right]$$</p>
<p>In uniform fields the last two terms are exact, and a charge gyrating in $B$ radiates $\\tfrac23 (q^4B^2/m^2)\\,\\gamma^2v^2$, synchrotron radiation. $\\dot{\\mathbf{F}}$ is the rate of change of the pair forces as they stand, not of the fields along the path. Emitted photons follow a dipole angular distribution with relativistic aberration beaming.</p>
<p>Under Relativity the other charges have already felt a photon's field, its emitter's $1/R$ field acting on them as it passed, so the photon passes through them. The work the delayed fields do on each charge beyond Darwin's equal-time force goes into that charge's light, beside its own Larmor power, so the photons carry the charges' coherent emission: the cross terms $\\tfrac43 q_a q_b\\,\\mathbf{a}_a\\cdot\\mathbf{a}_b$ that each charge's own power leaves out. A charge's share can run negative, as for two like charges of different $q/m$, where the partner's field feeds the one whose dipole it cancels; a charge owing more than half a photon hands the debt to the nearest charge whose light is in credit, so the pool holds what the pair radiated.</p>

<h3>Why no gravitational dipole?</h3>
<p>The gravitational dipole moment $\\sum m_i\\mathbf{x}_i$ is the center of mass, which moves at constant velocity by momentum conservation. No time-varying dipole means no dipole radiation — gravitational waves require at least the quadrupole, making them intrinsically weaker than electromagnetic waves.</p>

<h3>Energy extraction</h3>
<p>Radiated energy is extracted from the emitter's kinetic energy by scaling the tangential velocity. Emitted photons carry both energy and momentum, tracked by the simulation for conservation accounting.</p>
`,

    'ref.nearzone.title': 'Near-zone gravity',
    'ref.nearzone.body': `
<p>With Gravity on, Relativity moves each body as a test body in the metric the others make: isotropic Reissner–Nordström, set by their potentials $\\Phi = \\sum mK$ and $\\Psi = \\sum qK$ on the compact kernel,</p>
<p>$$ds^2 = -\\Big(\\frac{N}{S}\\Big)^2 dt^2 + S^2\\,d\\mathbf{x}^2, \\qquad S = \\big(1+\\tfrac{\\Phi}{2}\\big)^2 - \\tfrac{\\Psi^2}{4}, \\quad N = 1 - \\tfrac{\\Phi^2 - \\Psi^2}{4},$$</p>
<p>and each pair adds the velocity terms of the Einstein–Infeld–Hoffmann Lagrangian on the kernel, beyond contact $m_a m_b K\\big[-\\tfrac{7}{2}\\,\\mathbf{v}_a\\cdot\\mathbf{v}_b - \\tfrac{1}{2}(\\hat{\\mathbf{n}}\\cdot\\mathbf{v}_a)(\\hat{\\mathbf{n}}\\cdot\\mathbf{v}_b)\\big]$.</p>
<p>To first order this is the N-body Einstein–Infeld–Hoffmann Lagrangian with Bažański's mixed terms in mass and charge, so an orbit precesses by $6\\pi M/a(1-e^2)$ a turn and an equal-mass triangle turns rigidly at $\\omega^2 = (M/a^3)[1 - \\tfrac{73}{24}M/a]$. To every order it is exact for a test body about a hole, and for extremal bodies ($q = m$) at rest, which feel no force however they overlap.</p>
<p>Worldline runs it as a Hamiltonian, each pair's velocities read as the bodies' velocities in the metric, so the equations need no accelerations: the ledger's energy and the momentum $\\sum m\\mathbf{w}$ hold as the forces act, for any number of bodies. The forces are summed from present positions. A new body acts once the light of its creation reaches a body, and a removed one until the light of its removal has passed.</p>

<h3>Near a horizon</h3>
<p>The lapse $N/S$ falls to zero at $\\Phi = 2$, the horizon of isotropic coordinates. In these units a mass of 1 has a Schwarzschild radius twice its own, so a body passing through the core of one that heavy reaches it. There the metric is floored: the body slows nearly to rest while its momentum grows, and the energy still holds. Such a body is captured by the source that gives most of its potential: the pair merges with its whole momentum, at the mass that leaves the energy unchanged. Adding mass deepens every neighbour's well, so that mass is priced over all the bodies, not just the pair.</p>
<p>Bodies that share one deep well, a crowd that would collapse into a hole in any theory, have no such mass: where bodies overlap that deep, the energy isn't additive, and any merger would make energy. They wait at the floor instead, frozen.</p>
<h3>The shared well</h3>
<p>Two bodies inside a common well, expanded as the metric runs, would attract less and less with depth and repel past $\\Phi \\approx 0.83$. Inside a static shell, general relativity has them interact as in empty space, seen through the lapse and scale of the interior, $(N/S^2)(q_a q_b - m_a m_b)K$. Each pair carries the difference as a term of its own, which vanishes in empty space and for extremal bodies, so every two-body result above stands.</p>
`,

    'ref.blackhole.title': 'Black hole mode',
    'ref.blackhole.body': `
<p>When enabled, every particle is treated as a Kerr–Newman black hole — a rotating, charged singularity surrounded by an event horizon. This is the most general stationary black hole solution in general relativity.</p>

<h3>The no-hair theorem</h3>
<p>A black hole is completely characterized by just three numbers: mass $M$, angular momentum $J$, and charge $Q$. All other information about the matter that formed it is lost behind the horizon. This theorem is the namesake of this simulation.</p>

<h3>Kerr–Newman horizon</h3>
<p>The outer event horizon radius, which sets the temperature, the discharge and the extremal limit below:</p>
<p>$$r_+ = M + \\sqrt{M^2 - a^2 - Q^2}$$</p>
<p>where $a = J/M$ is the spin parameter. The horizon exists only when $M^2 \\geq a^2 + Q^2$. In Worldline's toy dynamics, over-extremal inputs shed same-sign leptons in charge quanta until they fit the bound.</p>

<h3>Radius: the photon sphere</h3>
<p>A hole is drawn, and touched, at its photon sphere in the isotropic coordinates the dynamics uses. Its areal radius is $R = \\tfrac12\\left(3M + \\sqrt{9M^2 - 8Q^2}\\right)$, and in isotropic coordinates</p>
<p>$$r = \\tfrac12\\left[(R - M) + \\sqrt{(R - M)^2 - M^2 + Q^2}\\right],$$</p>
<p>$1.866M$ uncharged and down to $M$ at $|Q| = M$. A neutral body falling inward past it never turns back, so contact there is capture. Spin is left out: Kerr's photon orbits depend on their direction, and its metric isn't conformally flat, so spin acts through gravitomagnetism, superradiance and Hawking radiation instead.</p>

<h3>Orbits and capture</h3>
<p>Under Relativity, gravity near a hole is near-zone gravity like any body's, so a small body orbiting one follows its Reissner–Nordström geodesic, and the photon sphere, the marginally bound orbit and the innermost stable orbit fall where they belong (Kerr's spin-dependent orbits do not: spin acts only through gravitomagnetism). When two holes touch, they merge into one at the pair's centre of mass, with their momentum, charge and angular momentum, and the mass $M'$ at which the total energy $H$ is unchanged:</p>
<p>$$H(\\ldots, M', \\mathbf P_a + \\mathbf P_b, \\ldots) = H(\\ldots, m_a, \\mathbf P_a, m_b, \\mathbf P_b, \\ldots).$$</p>
<p>A mass sources every body's potential, so the closure prices every other body's response too. What the pair's binding cost becomes the merged hole's mass defect; a merger that would leave energy over gives it to the spin as far as the angular momentum allows, and the rest leaves as a flash of photons, as a real merger radiates.</p>

<h3>Ergosphere</h3>
<p>The region between the horizon $r_+$ and the static limit:</p>
<p>$$r_{\\text{ergo}} = M + \\sqrt{M^2 - a^2}$$</p>
<p>Inside the ergosphere, spacetime is dragged so strongly that nothing can remain stationary — everything must co-rotate with the black hole. The Penrose process can extract rotational energy by exploiting this region, converting spin energy to kinetic energy of escaping particles.</p>

<h3>Hawking radiation</h3>
<p>Quantum effects near the horizon cause black holes to radiate thermally. The temperature depends on the surface gravity:</p>
<p>$$\\kappa = \\frac{\\sqrt{M^2 - a^2 - Q^2}}{2M\\,r_+}, \\qquad T = \\frac{\\kappa}{2\\pi}$$</p>
<p>Radiated power follows the Stefan-Boltzmann law:</p>
<p>$$P = \\sigma T^4 A, \\qquad \\sigma = \\frac{\\pi^2}{60}, \\qquad A = 4\\pi(r_+^2+a^2)$$</p>
<p>Smaller black holes are hotter and radiate faster, creating a runaway: mass decreases $\\to$ temperature rises $\\to$ radiation intensifies $\\to$ evaporation. The final instant produces a burst of photons.</p>

<h3>Extremal limit</h3>
<p>When $M^2 = a^2 + Q^2$, the inner and outer horizons merge, surface gravity vanishes, and the temperature drops to zero — the black hole stops radiating. Extremal black holes are the most compact objects possible for their mass and charge, saturating the cosmic censorship bound. If a state crosses the bound, the hole sheds same-sign leptons, one charge quantum $e$ each, leaving at $1/\\sqrt{3}$ in its frame and paid from its four-momentum, until the lightened hole can hold what is left.</p>

<h3>Schwinger discharge</h3>
<p>A sufficiently charged black hole generates an electric field strong enough to rip electron-positron pairs from the vacuum — the <b>Schwinger effect</b>. The rate per unit time for a Kerr-Newman black hole:</p>
<p>$$\\Gamma = \\frac{e^2 Q^2}{\\pi^2 \\Sigma}\\,\\exp\\!\\left(-\\frac{\\pi\\, E_{\\text{cr}}\\,\\Sigma}{|Q|}\\right), \\qquad \\Sigma = r_+^2 + a^2$$</p>
<p>where $e$ is the elementary charge, $E_{\\text{cr}} = m_e^2/e$ is the critical Schwinger field, and $\\Sigma$ is the Kerr-Newman horizon area factor that encodes spin corrections. The exponential suppression means the rate is negligible until $E \\approx E_{\\text{cr}}$ (threshold at $0.5\\,E_{\\text{cr}}$).</p>
<p>The hole pays the escaping lepton's whole energy, and the area theorem bounds it: $dM \\ge \\Phi_H\\,dQ$, so a quantum takes at most</p>
<p>$$x = e\\,\\Phi_H, \\qquad \\Phi_H = \\frac{|Q|\\,r_+}{r_+^2 + a^2},$$</p>
<p>the horizon's electrostatic potential. The emission sits at the bound, which keeps the horizon's area: the rest mass drops by exactly $x$, the lepton takes the two-body share $E = x - (x^2 - m_e^2)/2M$ in the hole's frame, and the remnant recoils, so energy, momentum and charge close. The same-sign lepton escapes; the opposite-sign partner falls back in. Over many events, this drives a charged black hole toward neutrality. This rate-based discharge is separate from the extremal-bound shedding above, which only activates for already overcharged toy states.</p>
`,

    'ref.kugelblitz.title': 'Kugelblitz collapse',
    'ref.kugelblitz.body': `
<p>A <b>kugelblitz</b> is a concentration of radiation energy so dense that it undergoes gravitational collapse — forming a massive object from pure energy. This is a direct consequence of mass-energy equivalence: photons gravitate, and enough photons in a small enough region can trap themselves.</p>

<h3>Hoop conjecture</h3>
<p>The threshold for collapse follows Thorne's hoop conjecture. In natural units ($G = c = 1$), a region of characteristic size $r$ containing total energy $E$ collapses when:</p>
<p>$$E > \\frac{r}{2}$$</p>
<p>The simulation detects this by walking the quanta's Barnes–Hut tree after aggregation. Each tree node stores the total source energy and bounding box size of the quanta under it. The smallest (deepest) node satisfying the threshold collapses first, preventing the entire quantum population from collapsing when only a dense core qualifies.</p>

<h3>Collapse resolution</h3>
<p>All photons, pions, and leptons within the collapsing tree node are consumed and replaced by a single massive particle at the energy-weighted center of mass. The spawned particle inherits:</p>
<ul>
<li><b>Mass</b> = the quanta's total energy (photon energy + relativistic $\\gamma m$ for massive quanta)</li>
<li><b>Momentum</b> = vector sum of the consumed quanta's momenta</li>
<li><b>Charge</b> = sum of pion/lepton charges (photons contribute zero)</li>
<li><b>Angular momentum</b> = orbital $L$ of the cloud of quanta about its center of mass</li>
</ul>
<p>The resulting particle follows normal physics — it becomes a black hole only if black hole mode is independently enabled. A minimum of 4 quanta and total energy $\\geq 0.2$ is required to prevent trivial collapses.</p>

<h3>Activation</h3>
<p>Kugelblitz collapse is active whenever both <b>Gravity</b> and <b>Quanta interact</b> are enabled. It requires no separate toggle.</p>
`,

    'ref.spinorbit.title': 'Spin-orbit coupling',
    'ref.spinorbit.body': `
<p>Spin-orbit coupling transfers energy and momentum between a particle's translational motion and its intrinsic rotation. This occurs whenever a spinning particle moves through a non-uniform field.</p>

<h3>Stern-Gerlach force (electromagnetic)</h3>
<p>A magnetic dipole in a non-uniform magnetic field feels a gradient force:</p>
<p>$$\\mathbf{F} = \\mu\\,\\nabla B_z$$</p>
<p>In the original 1922 experiment, Stern and Gerlach sent silver atoms through an inhomogeneous magnetic field and observed the beam split into discrete components — the first direct evidence of quantized angular momentum. This simulation shows the classical analog: spinning charged particles deflect toward or away from field concentrations depending on the sign of their spin.</p>

<h3>Mathisson-Papapetrou force (gravitational)</h3>
<p>$$\\mathbf{F} = -L\\,\\nabla B_{gz}$$</p>
<p>The opposite sign (the GEM sign flip) means spinning masses are deflected in the opposite direction from spinning charges in equivalent field geometries. This force produces subtle orbital corrections for spinning bodies around massive objects, such as the geodetic precession of pulsars.</p>

<h3>Spin-orbit energy transfer</h3>
<p>Moving through a field gradient transfers energy between orbital kinetic energy and spin:</p>
<p>$$\\frac{dE}{dt} = -\\mu(\\mathbf{v}\\cdot\\nabla B_z) \\quad \\text{(EM)}, \\qquad \\frac{dE}{dt} = -L(\\mathbf{v}\\cdot\\nabla B_{gz}) \\quad \\text{(GM)}$$</p>
<p>This can speed up or slow down a particle's spin while adjusting its orbital energy to compensate, conserving total energy.</p>

<h3>Astrophysical significance</h3>
<p>Spin-orbit coupling is crucial in binary pulsar systems, where rapidly spinning neutron stars precess due to gravitational spin-orbit effects (geodetic precession). Hulse-Taylor binary pulsar measurements of these effects provided some of the strongest early confirmations of general relativity.</p>
`,

    'ref.yukawa.title': 'Yukawa potential',
    'ref.yukawa.body': `
<p>Proposed by Hideki Yukawa in 1935 to explain the strong nuclear force binding protons and neutrons inside atomic nuclei. His key insight: if the force is mediated by a massive particle, the potential must have an exponential cutoff.</p>

<h3>Lagrangian</h3>
<p>$$\\mathcal{L} = \\frac{1}{2}mv^2 + \\frac{g\\,m_1 m_2\\,e^{-\\mu r}}{r}$$</p>

<h3>Potential</h3>
<p>$$V(r) = -\\frac{g\\,m_1 m_2\\,e^{-\\mu r}}{r}$$</p>
<p>A screened Coulomb (or gravity) potential. The coupling $g$ (the product of two scalar charges per unit mass, $\\sqrt g$ each) sets the strength, 1 by default, as strong as gravity at short range; the mediator mass $\\mu$ sets the range $\\lambda = 1/\\mu$.</p>

<h3>Force</h3>
<p>$$\\mathbf{F} = -g\\, m_1 m_2\\,\\frac{e^{-\\mu r}}{r^2}(1+\\mu r)\\,\\hat{r}$$</p>
<p>The $(1+\\mu r)$ factor comes from differentiating $e^{-\\mu r}/r$. At short range ($r \\ll 1/\\mu$), the exponential is approximately 1 and the force looks like gravity. At long range ($r \\gg 1/\\mu$), it vanishes exponentially.</p>

<h3>Physical interpretation</h3>
<p>In quantum field theory, every force is mediated by a virtual particle. The mediator's mass $m$ determines the range through the uncertainty principle: a virtual particle can exist for time $\\Delta t \\sim \\hbar/(mc^2)$, traveling at most $c\\Delta t \\sim \\hbar/(mc) = 1/m$ (in natural units). This is the Compton wavelength.</p>
<ul>
<li><b>Massless mediator</b> ($\\mu = 0$): infinite range $\\to$ recovers $1/r$ potential (gravity, Coulomb)</li>
<li><b>Massive mediator</b> ($\\mu > 0$): range $\\sim 1/\\mu$ $\\to$ nuclear force (~1 fm for pions)</li>
</ul>
<p>The pion, with mass $\\sim 140$ MeV/$c^2$, gives a range of $\\sim 1.4$ fm, matching the observed range of nuclear binding. Yukawa predicted the pion's existence this way — it was discovered experimentally in 1947, earning him the Nobel Prize.</p>

<h3>Under Relativity</h3>
<p>With Relativity on, Yukawa runs as one Hamiltonian, so the energy and momentum hold. The static energy stays the pairwise $-g\\,m_a m_b\\,e^{-\\mu r}/r$. What relativity adds is that a body's inertia depends on the potential it sits in, $Y = g\\sum_b m_b\\,e^{-\\mu r}/r$: its mass is dressed to $M = m\\,F(Y)$, with $F = 1 - Y$ up to $Y = \\tfrac12$, exact for a test body (Chen, Tu and Wang, 2021), and $1/(4Y)$ beyond, where the weak-field expansion says nothing. Each body's energy is $\\sqrt{M^2 + p^2} - M + m$, and the pairs' velocity terms</p>
<p>$$-\\tfrac{1}{2}\\,g\\,\\nu_a\\nu_b\\,\\frac{e^{-\\mu r}}{r}\\big[\\mathbf{v}_a\\cdot\\mathbf{v}_b - \\alpha\\,(\\hat{\\mathbf{n}}\\cdot\\mathbf{v}_a)(\\hat{\\mathbf{n}}\\cdot\\mathbf{v}_b)\\big], \\qquad \\alpha = 1 + \\mu r$$</p>
<p>ride on charges $\\nu = m\\,G$ that fade where Yukawa is strong, which keeps every body slower than light. Scalar (spin-0) exchange has no magnetic-type field, so these terms act directly; the $(1+\\mu r)$ comes from the massive propagator. With gravity on as well, the two are one Hamiltonian: gravity acts on the dressed masses, and the scalar's own field energy, a cloud about each body, gravitates, so a bound pair pulls on a far body as its whole energy does.</p>

<h3>Beyond nuclear physics</h3>
<p>The Yukawa form appears throughout physics: Debye screening in plasmas, screened Coulomb potentials in metals, and hypothetical fifth forces in modified gravity theories. Any massive scalar or vector boson exchange produces this characteristic exponential envelope.</p>
`,

    'ref.dilaton.title': 'Dilaton',
    'ref.dilaton.body': `
<p>A dilaton is a scalar field that sets the strength of a force where it stands. String theory has one, and any light one would make the fine-structure constant vary in space and time, which atomic-clock comparisons and the Oklo natural reactor bound tightly.</p>

<h3>The field</h3>
<p>The field $\\chi(\\mathbf{x},t)$ lives on a 128×128 grid and obeys the Klein–Gordon equation with a quadratic potential:</p>
<p>$$\\frac{\\partial^2 \\chi}{\\partial t^2} = \\nabla^2 \\chi - m_\\chi^2\\,\\chi - \\gamma\\dot{\\chi} + \\text{source}$$</p>
<p>The potential $V(\\chi) = \\frac{1}{2}m_\\chi^2 \\chi^2$ has its minimum at $\\chi=0$, so unlike the Higgs there is no symmetry breaking, and the field oscillates about zero at frequency $m_\\chi$. Damping $g\\,m_\\chi\\dot{\\chi}$ gives $Q = 1/g$, so resonant buildup compensates the coupling ($g \\cdot Q = 1$); in an expanding universe Hubble friction $3H\\dot{\\chi}$ adds to it.</p>

<h3>Coupling to electromagnetism</h3>
<p>The field multiplies the electromagnetic Lagrangian:</p>
<p>$$\\mathcal{L}_{\\text{int}} = -\\tfrac{1}{4}\\,e^{g\\chi}\\,F_{\\mu\\nu}F^{\\mu\\nu}$$</p>
<p>Rescaled to a canonical field, a charge $e$ couples as $e\\,e^{-g\\chi/2}$, so the fine-structure constant depends on position and weakens where $\\chi$ is large:</p>
<p>$$\\alpha_{\\text{eff}}(\\mathbf{x}) = \\alpha\\,e^{-g\\chi(\\mathbf{x})}$$</p>
<p>The exponential keeps the coupling positive at every $\\chi$. In nature every electromagnetic force would then depend on where it acts; Worldline leaves the forces between charges as they are, and the field acts on each charge through the energy of the charge's own field.</p>

<h3>A charge's mass</h3>
<p>A charge's field holds energy, and in a medium where the coupling is weaker it holds less. That energy is part of the body's rest mass, so the mass becomes a function of the field where the body stands:</p>
<p>$$m(\\chi) = m_0 + q^2\\bigl(e^{-g\\chi} - 1\\bigr)$$</p>
<p>with the Higgs's share in $m_0$ when it is on, and a smooth floor at a hundredth of the body's base mass for a charge whose $q^2$ rivals its mass. The force, the source and the mass are all derivatives of that one function: a body is drawn toward larger $\\chi$, where its mass is least, with the force $-\\partial m/\\partial\\chi\\,\\nabla\\chi$ times how the body's energy changes with its mass; it raises $\\chi$ around itself by the same amount; and its mass follows $\\chi$ at fixed momentum. So the bodies and the field keep one energy, and the ledger books the field's share of the masses. Matter and antimatter couple alike, since $q^2$ doesn't see the sign. Apart from a spinning black hole (below), a neutral body neither sources the field nor feels it. The coupling $g = 0.05$ offsets the field's quality factor ($Q = 1/g = 20$).</p>

<h3>Superradiance</h3>
<p>A spinning black hole whose horizon turns faster than the field oscillates, $\\Omega_H > m_\\chi$, amplifies the field around it and spins down. The rate grows with the local amplitude, so an existing excitation is amplified faster.</p>

<h3>Field visualization</h3>
<p>The overlay shows $\\chi > 0$ in indigo and $\\chi < 0$ in yellow, with opacity proportional to the amplitude. Charges source excitations that spread outward and oscillate at $m_\\chi$, and are pushed along the field's gradient.</p>
`,

    'ref.higgs.title': 'Higgs scalar field',
    'ref.higgs.body': `
<p>The Higgs mechanism is how elementary particles acquire mass. It is the only fundamental scalar field in the Standard Model, confirmed by the discovery of the Higgs boson at CERN in 2012 (mass 125 GeV/$c^2$).</p>

<h3>Mexican hat potential</h3>
<p>$$V(\\phi) = -\\frac{1}{2}\\mu^2\\phi^2 + \\frac{1}{4}\\lambda\\phi^4$$</p>
<p>This potential has a local maximum at $\\phi = 0$ and a ring of degenerate minima at the vacuum expectation value (VEV):</p>
<p>$$v = \\frac{\\mu}{\\sqrt{\\lambda}}$$</p>
<p>The field spontaneously "rolls" to $\\phi = v$, breaking the symmetry. In this simulation, $v = 1$.</p>

<h3>Lagrangian</h3>
<p>The Klein-Gordon Lagrangian with the Mexican hat potential:</p>
<p>$$\\mathcal{L} = \\frac{1}{2}\\dot{\\phi}^2 - \\frac{1}{2}|\\nabla\\phi|^2 + \\frac{1}{2}\\mu^2\\phi^2 - \\frac{1}{4}\\lambda\\phi^4$$</p>
<p>Small excitations around the VEV ($\\phi = v + h$) propagate as the Higgs boson, with mass $m_H = \\mu\\sqrt{2}$.</p>

<h3>Mass generation</h3>
<p>A body couples to the field through its mass alone. Its mass is its base mass $m_0$ times $|\\phi|$ where it sits, with the tip rounded off at $f = 0.05$:</p>
<p>$$m(\\phi) = m_0\\,\\frac{\\sqrt{\\phi^2 + f^2}}{\\sqrt{1 + f^2}}$$</p>
<p>so a body has its full mass in either vacuum, $\\phi = \\pm 1$, and about $0.05\\,m_0$ where the symmetry is restored. The mass follows the field at fixed momentum and spin, so a body that lightens speeds up.</p>

<h3>One action</h3>
<p>The body's action is $-\\int m(\\phi)\\,d\\tau$, so the field's pull, the body's source and its energy are all derivatives of $m(\\phi)$. Each body carries a charge</p>
<p>$$c = m'(\\phi)\\,\\frac{\\partial E}{\\partial m}$$</p>
<p>where $\\partial E/\\partial m$ is how the body's energy changes with its mass at fixed momentum and spin: $1 - \\tfrac{1}{2}v^2$ less a spin term without Relativity, the lapse under it, plus each pair's $\\partial V/\\partial m$ (gravity and Yukawa both scale with the masses). The force is $\\mathbf{F} = -c\\,\\nabla\\phi$: bodies are drawn toward lower $|\\phi|$, into domain walls, where they are lightest. Two bodies attract through the field, as scalar exchange always does. Where $\\partial E/\\partial m$ would turn negative (a Newtonian body past $\\sqrt{2}\\,c$, a binding deeper than the rest mass) it is held at zero, and the field lets go of the body.</p>

<h3>Field equation</h3>
<p>$$\\ddot{\\phi} = \\nabla^2\\phi + \\mu^2\\phi - \\lambda\\phi^3 - \\sum_a c_a\\,\\delta(\\mathbf{x} - \\mathbf{x}_a) - 2m_H\\dot{\\phi}$$</p>
<p>Each body lowers $|\\phi|$ around itself. The source is deposited with the same cubic B-spline the force reads, so the force is the gradient of the discrete energy, and the damping term $2m_H\\dot{\\phi}$, on by default, is the only work the ledger doesn't book. The field is evolved via Störmer–Verlet (kick–drift–kick).</p>

<h3>Yukawa's range</h3>
<p>The pion's mass squared goes as the quark masses (Gell-Mann, Oakes and Renner, 1968), which go as the body's, so each body's Yukawa range follows its mass, $\\mu = \\mu_0\\sqrt{m/m_0}$, and a pair takes the mean of its two. A body in a wall reaches about four and a half times as far.</p>

<h3>The quench</h3>
<p>The quench ramps the mass term through zero, $\\mu^2 \\to \\varepsilon\\mu^2$ with $\\varepsilon$ rising from $-1$, under a Langevin heat bath. Above the transition the only equilibrium is $\\phi = 0$ and bodies are light; as it passes, the field falls into $+v$ and $-v$ domains with walls between them, fewer the slower the quench (Kibble, 1976; Zurek, 1985).</p>

<h3>Field energy</h3>
<p>$$E = \\int\\!\\left(\\frac{1}{2}\\dot{\\phi}^2 + \\frac{1}{2}|\\nabla\\phi|^2 + V(\\phi) - V(v)\\right)dA$$</p>
<p>The vacuum energy $V(v)$ is subtracted so the ground state carries zero field energy.</p>

<h3>The mass slider</h3>
<p>Controls $m_H$ (range 0.25–0.75). Smaller $m_H$ means a shallower potential well, longer interaction range ($\\sim 1/m_H$), and weaker restoring force — easier to displace from the VEV and trigger phase transitions.</p>
`,

    'ref.expansion.title': 'Cosmological expansion',
    'ref.expansion.body': `
<p>The universe is the periodic domain, a slab cut from a flat, homogeneous, expanding 3D universe (Friedmann–Robertson–Walker). Expansion needs a torus: an expanding universe with an edge would have a centre, and the Klein bottle and projective plane aren't homogeneous, so a uniform background would pull on bodies there.</p>

<h3>The scale factor</h3>
<p>Distances between bodies at rest grow with the scale factor $a(t)$ at the rate $H = \\dot a/a$. Choose the history: matter ($a \\propto t^{2/3}$, the default), de Sitter ($H$ constant), radiation ($a \\propto t^{1/2}$), ΛCDM, or Friedmann, where the universe's own contents set the rate:</p>
<p>$$H^2 = \\frac{8\\pi}{3}\\bar\\rho + H_\\Lambda^2$$</p>
<p>with $\\bar\\rho$ the mean density of matter, radiation and fields over the slab, and $H_\\Lambda$ a vacuum term. Matter dilutes as $a^{-3}$, radiation as $a^{-4}$, and a field as $a^{-3(1+w)}$ at the equation of state $w = p/\\rho$ its pressure gives: a false vacuum ($w = -1$) holds, walls ($w = -\\tfrac23$) thin as $a^{-1}$, and an oscillating field ($w \\approx 0$) dilutes like matter.</p>
<p>The contents are dense in the simulation's units: $G = 1$, and the Higgs's vacuum value sits at the Planck scale. So a universe that follows them expands about as fast as its own gravity acts, $1/H$ being about two-thirds of the free-fall time at the same density. A Higgs field on its false vacuum, before or during a quench, holds $V(0) = m_H^2/8$ per unit area of the plate, a cosmological constant that inflates the universe at $H \\approx 0.36\\,m_H$; after the transition its domain walls dominate, and a universe of walls accelerates. Matter is the default because it slows.</p>

<h3>What expansion does</h3>
<ul>
<li>Bodies at rest stay at fixed comoving coordinates while the space between them grows. The domain itself grows; the grid's rulers are comoving and stretch with it.</li>
<li>Peculiar momentum, motion relative to the comoving grid, decays as $1/a$ at any speed.</li>
<li>Photons redshift: their energy falls as $1/a$.</li>
<li>Bound systems keep their size. Expansion acts on a binary only through the tidal term $(\\ddot a/a)\\,d$, tiny beside its own gravity.</li>
<li>Scalar fields feel Hubble friction: $\\ddot\\phi + 3H\\dot\\phi - \\nabla^2\\phi + V'(\\phi) = 0$. A field frozen while $H$ exceeds its mass starts oscillating once $H$ falls below it, and then dilutes like matter: dilaton misalignment.</li>
</ul>

<h3>Light in an expanding universe</h3>
<p>Signals travel on light cones that are straight in comoving coordinates and conformal time $\\eta$ ($d\\eta = dt/a$). Maxwell's equations are conformally invariant, so a charge's Liénard–Wiechert field is exact here too: its Coulomb part falls with the distance now, and its radiation is dimmed by $1/(1+z)$.</p>

<h3>Horizons</h3>
<p>The Hubble radius $c/H$ is where the recession of comoving bodies reaches the speed of light. Beyond it they recede faster, which relativity allows, since nothing moves through space that fast. The event horizon bounds the events whose light will ever reach you; it is finite only when a vacuum term keeps $H$ from falling to zero (de Sitter gives $c/H$).</p>

<h3>Energy</h3>
<p>An expanding universe has no conserved global energy. The Measure tab books what the expansion takes or gives (redshifted kinetic energy and photons, stretched potentials, the fields' friction and dilution) as a separate line, so the drift measures numerical error alone.</p>
`,

    'ref.barneshut.title': 'Barnes–Hut algorithm',
    'ref.barneshut.body': `
<p>Summing every pair's force directly scales as $O(N^2)$: doubling the bodies quadruples the work. The Barnes–Hut algorithm reduces it to $O(N\\log N)$ by grouping distant bodies in a spatial tree.</p>

<h3>The tree</h3>
<p>Every substep the GPU sorts the bodies by a 30-bit Morton code, builds a binary radix tree over the sorted keys (Karras, 2012), and compresses it into a quadtree: a cell exists where its bodies split among two or more quadrants. Each cell holds its total mass, charge, centre of mass, magnetic moment and angular momentum. The same positions always give the same tree.</p>

<h3>Opening angle</h3>
<p>The walk takes a cell whole when its size $s$ over its distance $d$ is small enough,</p>
<p>$$\\frac{s}{d} < \\theta,$$</p>
<p>and opens it otherwise. Worldline walks in groups: 32 neighbouring bodies judge each cell against their shared bounding box.</p>

<h3>Chosen by the count</h3>
<p>Worldline picks the method itself, so there is no line to cross. Below 1536 bodies every pair is summed. Above that the tree takes over at $\\theta = 0.1$, where its forces differ from the pairwise sum by about 0.01% rms, and $\\theta$ grows log-linearly with the count to 0.5 at 4096 bodies, about 0.7%. Once on, the tree stays until the count falls under 1152, so a scene near the threshold doesn't flicker between methods. On a periodic domain every cell reaching past half the domain must be opened, so the walk gains little and periodic scenes stay pairwise. With Relativity on, the tree sums near-zone gravity, Yukawa and the dipoles of the neutral bodies whose creation's light has crossed the domain, each cell acting as one source of its mass, momentum, spin and potentials; at $\\theta = 0.5$ the potentials differ from the pairwise sum by about 0.1%. A charge acts from its world line, which a cell's aggregate doesn't have, and a newer body only where its light has reached, so both are summed pairwise.</p>

<h3>Accuracy</h3>
<p>Summed pairwise, Newton's third law holds pair by pair, so with Newtonian gravity and Coulomb alone momentum is conserved to rounding. The tree's forces are not reciprocal, so a small momentum drift comes with it. The Measure tab says which method is in use.</p>
`,

    'ref.collision.title': 'Collision modes',
    'ref.collision.body': `
<h3>Pass</h3>
<p>Particles move through each other freely — no collision detection. Useful for studying pure force dynamics without contact effects, or for maximizing performance with many particles.</p>

<h3>Bounce (Hertz contact)</h3>
<p>Overlapping particles feel a repulsive contact force modeled by Hertz contact mechanics:</p>
<p>$$F = K\\,\\delta^{3/2}$$</p>
<p>where $\\delta$ is the overlap depth and $K$ is the stiffness. The 3/2 exponent comes from the elastic deformation of spheres — it produces a stiffer response at deeper overlaps, preventing excessive penetration. Tangential friction transfers angular momentum between spinning particles during contact.</p>

<h3>Merge (inelastic collision)</h3>
<p>Overlapping particles combine into a single particle, conserving charge and momentum and closing the energy:</p>
<ul>
<li><b>Mass</b>: at most the parents' rest masses, $m \\le m_1 + m_2$, and less for a pair bound deeper than it moves</li>
<li><b>Spin</b>: the pair's angular momentum about its centre, as far as the energy allows</li>
<li><b>Flash</b>: what the merged body can't keep leaves it as eight photons on a ring, isotropic in its frame</li>
</ul>
<p>Without Relativity the closure counts the pair's kinetic, spin and bond energies and their bonds with every other body. Under it a merge takes the closure of a capture (black-hole mode): the total energy $H$ is unchanged with every other body's response priced in, and the Darwin field momentum between the pair and the other charges moves into the merged body.</p>

<h3>Antimatter annihilation</h3>
<p>When a matter and antimatter particle merge, the lesser mass is annihilated from both, converting rest mass energy $E = 2m_{\\text{annihilated}}$ into a burst of photons.</p>
`,

    'ref.boundary.title': 'Boundary modes',
    'ref.boundary.body': `
<h3>Despawn</h3>
<p>Particles are removed when they leave the viewport. Models an open system where particles can escape to infinity. Required when cosmological expansion is active.</p>

<h3>Loop (periodic boundaries)</h3>
<p>Particles exiting one side re-enter from the opposite side, creating a topologically closed space. Forces use the <em>minimum image convention</em>: each particle interacts with the nearest copy (real or periodic ghost) of every other particle. Three topologies are available when using loop boundaries.</p>

<h3>Bounce (elastic walls)</h3>
<p>Walls exert Hertz contact repulsion on approaching particles:</p>
<p>$$F = K\\,\\delta^{3/2}$$</p>
<p>where $\\delta$ is the depth of wall penetration. Tangential friction from wall sliding transfers torque to spinning particles, gradually slowing their rotation. Creates a bounded billiard-like domain.</p>
`,

    'ref.topology.title': 'Surface topology',
    'ref.topology.body': `
<p>When boundaries are set to "Loop," the simulation domain becomes a closed 2D surface. The choice of topology determines how the edges are identified — and whether the space is orientable.</p>

<h3>Torus ($T^2$)</h3>
<p>Both pairs of edges wrap normally: right$\\leftrightarrow$left, top$\\leftrightarrow$bottom. The familiar "Pac-Man" topology. The torus is orientable — a clockwise-spinning particle remains clockwise after wrapping. Forces use the minimum image convention.</p>

<h3>Klein bottle ($K^2$)</h3>
<p>The x-axis wraps normally, but the y-axis wraps with a reflection: exiting the top re-enters from the bottom with x-coordinate mirrored and horizontal velocity reversed. The Klein bottle is <em>non-orientable</em> — a clockwise-spinning particle becomes counterclockwise after a y-boundary crossing. This surface cannot be embedded in 3D without self-intersection.</p>

<h3>Real projective plane ($\\mathbb{RP}^2$)</h3>
<p>Both axes wrap with a perpendicular flip — each crossing reverses the perpendicular velocity component and reflects the perpendicular coordinate. $\\mathbb{RP}^2$ is the most exotic topology: non-orientable, and the only closed 2D surface where <em>every non-contractible</em> loop is orientation-reversing. Force computation requires checking 4 minimum-image candidates.</p>
`,

    'ref.external.title': 'External background fields',
    'ref.external.body': `
<p>Uniform fields that pervade the entire domain, acting on every particle independently of the particle-particle force toggles.</p>

<h3>Uniform gravitational field</h3>
<p>$$\\mathbf{F} = m\\mathbf{g}$$</p>
<p>All particles experience the same acceleration $\\mathbf{g}$ regardless of mass — the equivalence principle in action. Direction is set in degrees (0$^\\circ$ = right, 90$^\\circ$ = down). Models surface gravity, projectile motion, or any uniform gravitational environment.</p>

<h3>Uniform electric field</h3>
<p>$$\\mathbf{F} = q\\mathbf{E}$$</p>
<p>Accelerates particles proportional to their charge. Opposite charges deflect in opposite directions, enabling beam separation and drift velocity experiments. Neutral particles are unaffected.</p>

<h3>Uniform magnetic field ($B_z$)</h3>
<p>An out-of-plane magnetic field produces cyclotron motion:</p>
<p>$$\\omega_c = \\frac{qB}{m}, \\qquad r_L = \\frac{mv_\\perp}{qB}$$</p>
<p>The Larmor radius $r_L$ grows with mass and speed; heavier or faster particles orbit in larger circles. The Boris integrator handles the rotation exactly, preserving kinetic energy through every gyration.</p>

<h3>$\\mathbf{E}\\times\\mathbf{B}$ drift</h3>
<p>Combining electric and magnetic fields produces a drift perpendicular to both: all particles drift at speed $E/B$ regardless of charge or mass. This is a fundamental result of plasma physics, responsible for particle confinement in tokamaks and the dynamics of the magnetosphere.</p>
`,

    'ref.spin.title': 'Particle spin',
    'ref.spin.body': `
<p>Each particle rotates as a uniform-density solid sphere with moment of inertia:</p>
<p>$$I = \\frac{2}{5}mr^2$$</p>
<p>The spin slider sets the angular celerity $W$ (range $-0.99$ to $+0.99$). Positive values mean clockwise rotation.</p>

<h3>Relativistic spin</h3>
<p>Angular celerity maps to angular velocity:</p>
<p>$$\\omega = \\frac{W}{\\sqrt{1+W^2 r^2}}$$</p>
<p>This guarantees $|\\omega|r < c$, preventing unphysical surface speeds even at extreme spin values. At low spin, $\\omega \\approx W$.</p>

<h3>Derived quantities</h3>
<p>Spin determines two important physical properties:</p>
<ul>
<li><b>Magnetic moment</b>: $\\mu = q\\omega r^2/5$ — the source of magnetic dipole interactions</li>
<li><b>Angular momentum</b>: $L = 2m\\omega r^2/5$ — the source of gravitomagnetic dipole interactions</li>
</ul>
<p>Spin evolves under the tidal-locking torque and spin–orbit energy transfer. Every spin points along one axis, so frame dragging precesses the spokes but never changes a spin.</p>
`,

    'ref.charge.title': 'Charge & quantization',
    'ref.charge.body': `
<p>The charge slider sets the electric charge of newly placed particles. Charge determines the strength of Coulomb and magnetic interactions, and is one of the three quantities (mass, charge, spin) that fully characterize a black hole.</p>

<h3>Quantization</h3>
<p>All charges are quantized in units of the <b>charge quantum</b> $e$ (default 0.1). Particle charges are rounded to the nearest multiple of $e$ on creation. Every charge-transfer process — pion emission, Schwinger discharge, extremal black-hole shedding — conserves charge in discrete $\\pm e$ increments.</p>

<h3>Consequences</h3>
<p>Quantization means a black hole cannot shed an arbitrary fraction of its charge. Schwinger discharge removes exactly $e$ per event, so a BH with charge $Q$ requires $|Q|/e$ discharge events to reach neutrality. Extremal censorship sheds enough same-sign lepton quanta to restore $M^2 \\geq a^2 + Q^2$, each paid from the hole's four-momentum. Pion emission similarly transfers $\\pm e$ or $0$ (neutral pion). This discreteness prevents continuous charge drift and makes conservation exact up to floating-point precision.</p>

<h3>Annihilation</h3>
<p>Opposite-charge pions ($\\pi^+\\pi^-$) annihilate into photon pairs when they collide. Neutral pions are identified by $|q| < \\epsilon$ rather than exact zero, accommodating floating-point rounding.</p>
`,

    'ref.energy.title': 'Energy conservation',
    'ref.energy.body': `
<p>The total is the sum of the Measure tab's energy lines:</p>
<ul>
<li><b>Mass (mc²)</b>: $\\sum_i m_i$, the rest mass</li>
<li><b>Linear KE</b>: $\\sum_i(\\gamma_i-1)m_i$ with Relativity on, with Gravity too each body's energy in the others' metric beyond its rest mass and Newton's share; $\\sum_i\\frac{1}{2}m_iv_i^2$ without</li>
<li><b>Angular KE</b>: the bodies' rotational kinetic energy</li>
<li><b>Potential</b>: the gravitational, Coulomb, magnetic and gravitomagnetic dipole, and Yukawa potentials; with Relativity, also the pairs' velocity terms of gravity and Yukawa</li>
<li><b>Field</b>: the scalar fields' energy and, with Relativity and Coulomb on, the Darwin interaction energy $\\frac{q_1q_2}{2r}\\big[\\mathbf{v}_1\\cdot\\mathbf{v}_2 + (\\hat{\\mathbf{n}}\\cdot\\mathbf{v}_1)(\\hat{\\mathbf{n}}\\cdot\\mathbf{v}_2)\\big]$</li>
<li><b>Radiated</b>: the photon, pion and lepton pools and their reserves, radiation the bodies have lost but not yet emitted (with Relativity, the delayed fields' work beyond the equal-time forces among it), and radiation that has left the pools or escaped past a full reserve</li>
</ul>

<h3>What is conserved</h3>
<p>Each term is the conserved energy of its force as applied: for a Lagrangian $L$, $E = \\sum_i \\mathbf{v}_i\\cdot\\partial L/\\partial\\mathbf{v}_i - L$. A term of second order in the velocities enters with the sign it has in $L$, a static one with the opposite sign.</p>
<ul>
<li><b>Without Relativity</b>: only the external $B_z$ acts magnetically, and it does no work, so kinetic plus potential energy is conserved up to the integrator's error.</li>
<li><b>Liénard–Wiechert</b> (Relativity on): the field reduces to Darwin's at $O(v^2)$, so the Darwin energy keeps the total. At $O(v^3)$ a pair of charges loses $\\frac{4}{3}q_1q_2\\,\\mathbf{a}_1\\cdot\\mathbf{a}_2$ per unit time to its mutual radiation, which goes into the charges' light.</li>
<li><b>Near-zone gravity</b> (Relativity and Gravity): the energy is the Hamiltonian's, which holds for any number of bodies up to the integrator's error, a larger one past a horizon's floor.</li>
<li><b>Signal delay</b>: charges act from their delayed states; gravity, Yukawa and the dipole forces from present positions once a source's light has arrived, so a new body's pull, and its energy, enter as its light passes.</li>
<li><b>Radiation</b>: energy leaves the bodies for the Radiated line</li>
<li><b>Barnes-Hut</b>: approximate force evaluation breaks exact symmetry — small drift</li>
<li><b>Merges</b>: the merged body keeps what its mass and spin can hold and the rest leaves as a flash, so a merge keeps the total</li>
<li><b>Scalar fields</b>: the Higgs and the dilaton are in the total; their damping, the grid's viscosity, the bath and the quench are not</li>
<li><b>Expansion</b>: the energy the expansion takes is the Redshift and expansion work line, which the drift includes</li>
</ul>
<p>The Drift line is the change in the total, expansion work included, as a percentage of the run's energy scale.</p>
`,

    'ref.pion.title': 'Pion exchange (Yukawa force carriers)',
    'ref.pion.body': `
<p>The Yukawa potential was proposed in 1935 by Hideki Yukawa, who predicted that the short-range nuclear force must be mediated by a massive particle — the <b>pion</b>. In this simulation, pions are emitted automatically during Yukawa interactions as massive force carriers, analogous to how photons mediate electromagnetic radiation.</p>

<h3>Emission: scalar Larmor radiation</h3>
<p>Without Relativity a particle accelerating under the Yukawa force radiates pions with power:</p>
<p>$$P = \\frac{1}{3}\\,g\\, m^2 a^2 = \\frac{1}{3}\\,g\\, F_{\\text{Yuk}}^2$$</p>
<p>The scalar charge is $Q = \\sqrt{g}\\,m$ (since the Yukawa coupling is proportional to mass), so $Q^2 a^2 = g\\, m^2 (F/m)^2 = g\\, F^2$. The factor of $\\frac{1}{3}$ comes from integrating the $\\cos^2\\theta$ angular pattern of spin-0 radiation over the sphere — compared to $\\frac{2}{3}$ for the $\\sin^2\\theta$ dipole pattern of spin-1 (EM) Larmor radiation. The ratio $1:2$ reflects the single polarization state of a scalar vs. two for a photon.</p>
<p>There each body radiates alone, with no gap: the per-body sum overstates what a system emits, and a slow orbit radiates as a fast one would.</p>

<h3>Emission under Relativity: the delayed field</h3>
<p>Under Relativity the pions carry each body's reaction to its own delayed field. The massive field's Green's function has a light-cone part and a tail inside the cone,</p>
<p>$$G = \\frac{\\delta(t - R)}{R} - \\mu\\,\\theta(t - R)\\,\\frac{J_1(\\mu\\sigma)}{\\sigma}, \\qquad \\sigma^2 = t^2 - R^2,$$</p>
<p>so a body's own field acts on it as the massless local reaction, $\\tfrac13 g m^2(\\dot a^\\alpha - a^2 u^\\alpha)$, plus the tail over its own past, which the sim reads from a record of its last 256 units of motion. The tail renormalizes the mass by $\\tfrac12 g m^2\\mu$, which the sim's masses already include, and it opens the gap: nothing slower than $\\omega = \\mu$ propagates, so below it the tail cancels the local term, and above it the tail thins it. On a slow circle of angular frequency $\\omega$ the power is</p>
<p>$$P = \\frac{1}{3}\\,g\\,m^2 a^2\\left(1 - \\frac{\\mu^2}{\\omega^2}\\right)^{3/2}$$</p>
<p>The gap needs no frequency read, so it holds whatever accelerates the body, gravity and the charges' fields included. With the charge proportional to the mass, an isolated system's scalar dipole $\\sum_i \\sqrt{g}\\,m_i\\mathbf{x}_i$ is its centre of mass, as for gravity (see Radiation), so its coherent emission starts at the quadrupole. Each body's nearest four partners within $2/\\mu$ add their full delayed fields to its account, less the near zone the forces already hold, and the rest to dipole order, which cancels the dipole and keeps the quadrupole's coherence, so the pool holds the system's emission rather than each body's alone. A body whose share runs negative hands the debt to the nearest body in credit.</p>

<h3>Pion mass</h3>
<p>The pion rest mass equals the Yukawa range parameter $\\mu$:</p>
<p>$$m_\\pi = \\mu, \\qquad V(r) = -g\\, m_1 m_2 \\frac{e^{-\\mu r}}{r}$$</p>
<p>This is Yukawa's key insight: the range of the force ($\\sim 1/\\mu$) is inversely proportional to the mediator mass. Heavier pions mean shorter-range forces.</p>

<h3>Kinematics</h3>
<p>Unlike massless photons ($|v| = c$), pions travel at $v < c$ using proper velocity:</p>
<p>$$\\mathbf{v} = \\frac{\\mathbf{w}}{\\sqrt{1 + w^2}}$$</p>
<p>Gravitational deflection uses the massive-particle geodesic factor $(1 + v^2)$, which correctly reduces to $2\\times$ (null geodesic) as $v \\to c$ and $1\\times$ (Newtonian) as $v \\to 0$.</p>

<h3>Decay</h3>
<p>Pions decay after a finite lifetime. Neutral pions decay faster than charged pions (half-life 32 vs 64), reflecting the electromagnetic vs weak decay channels:</p>
<ul>
<li>$\\pi^0 \\to 2\\gamma$ — two photons emitted back-to-back in the rest frame, Lorentz-boosted to the lab</li>
<li>$\\pi^+ \\to e^+ + \\gamma$ — positron + photon (simplified from $\\mu^+\\nu_\\mu$)</li>
<li>$\\pi^- \\to e^- + \\gamma$ — electron + photon (simplified from $\\mu^-\\bar{\\nu}_\\mu$)</li>
</ul>
<p>Charged pion decay uses exact two-body kinematics: in the rest frame, the electron/positron and photon share the pion rest energy with back-to-back momenta, then both are Lorentz-boosted to the lab frame.</p>

<h3>Radiation reaction</h3>
<p>The energy the reaction takes accrues in the body's account, and a pion leaves once it holds a pion's energy, carrying that energy rather than taking it from the body again. The Yukawa force is already computed directly between particles, so the pions carry the radiation channel only.</p>
`,

    'ref.fieldDamping.title': 'Field damping',
    'ref.fieldDamping.body': `
<p>With damping on, each field loses its motion to a friction, $\\ddot\\phi = \\nabla^2\\phi - V'(\\phi) - \\gamma\\dot\\phi$; in a body's well the rate picks up a lapse factor $e^{\\Phi}$, since it is a rate in proper time. Each rate is set against its field's mass. $\\gamma = 2m_H$ damps the Higgs critically: a disturbance sinks back to the vacuum in about $1/m_H$ without overshooting. $\\gamma = g\\,m_\\chi$ gives the dilaton a quality factor $1/g$, so at $g = 1$ it rings about once. A numerical viscosity comes with it, a dissipation of the grid's shortest waves, and goes off with it.</p>

<h3>The quench's bath</h3>
<p>A quench runs with a Langevin heat bath: random kicks whose strength the damping sets, $\\langle\\xi^2\\rangle = 2\\gamma T\\,dt/A_{\\text{cell}}$, fluctuation and dissipation as a pair, so the field cools through its transition in contact with a reservoir. With damping off there is no bath. Walls then grow from the symmetric phase's starting noise alone, and the energy the transition releases stays in the field as waves.</p>

<h3>What it costs</h3>
<ul>
<li>It is a friction relative to the grid's rest frame, the one place the fields single out a frame.</li>
<li>The ledger doesn't book what it removes, so with damping on the fields' energy drains into the drift; with it off, the fields conserve their energy.</li>
<li>The fields' waves, the analog particles, die within about a cycle, and self-bound lumps dissolve.</li>
</ul>
<p>Hubble friction, $3H\\dot\\phi$ under expansion, is a separate term and acts either way.</p>
`,

    'ref.fieldExcitation.title': 'Scalar field dynamics',
    'ref.fieldExcitation.body': `
<p>The Higgs and dilaton fields are waves on a grid, and their excitations propagate as wave packets, the simulation's analog of <b>Higgs bosons</b> and <b>dilaton particles</b>. The bodies source them through their masses, which both fields set, so a moving or merging body, or the quench, sets them ringing.</p>

<h3>Higgs boson analog</h3>
<p>When the Higgs field is active, its excitations oscillate about the vacuum expectation value $\\langle\\phi\\rangle = 1$. These ripples are the 2D analog of the Higgs boson — excitations of the field that gives particles their mass. The Mexican hat potential:</p>
<p>$$V(\\phi) = -\\frac{1}{2}\\mu^2\\phi^2 + \\frac{1}{4}\\lambda\\phi^4$$</p>
<p>determines the oscillation frequency: $\\omega = m_H = \\mu\\sqrt{2}$.</p>

<h3>Dilaton particle analog</h3>
<p>When the Dilaton field is active, its excitations oscillate about the vacuum $\\langle \\chi \\rangle = 0$. These propagating wave packets are the simulation's analog of dilaton particles, the quanta of the dilaton field. The quadratic potential:</p>
<p>$$V(\\chi) = \\frac{1}{2}m_\\chi^2 \\chi^2$$</p>
<p>gives simple harmonic oscillation at frequency $\\omega = m_\\chi$.</p>

<h3>Physical motivation</h3>
<p>In quantum field theory, particles <em>are</em> field excitations. The Higgs boson discovered at the LHC in 2012 is a quantum of the Higgs field; dilatons (if they exist) would be quanta of a dilaton field. This simulation captures the classical wave analog: localized disturbances that propagate, disperse, and interact with particles through the same coupling that governs the background field.</p>

<h3>Higgs portal coupling</h3>
<p>When both the Higgs and Dilaton fields are active, they interact through a <b>portal coupling</b>:</p>
<p>$$V_{\\text{portal}} = \\tfrac{1}{2}\\lambda\\,\\phi^2 \\chi^2$$</p>
<p>This gauge-invariant quartic interaction is one of the most natural ways for a light scalar to couple to the Standard Model Higgs. It produces two effects:</p>
<ul>
<li><b>Dilaton effective mass shift</b>: The Higgs VEV contributes to the dilaton mass — $m_{\\chi,\\text{eff}}^2 = m_\\chi^2 + \\lambda\\langle\\phi\\rangle^2$. During a Higgs phase transition ($\\langle\\phi\\rangle \\to 0$), the dilaton becomes lighter.</li>
<li><b>Energy transfer</b>: Oscillations in one field can pump energy into the other, visible as correlated wave patterns in both field overlays.</li>
</ul>
<p>The coupling constant $\\lambda = 0.01$ is fixed. The portal energy contributes to total energy conservation.</p>

<h3>Field gravity</h3>
<p>With gravity on, the fields and the bodies share one energy. The bodies' rest mass, convolved with the sheet kernel $G(r) = -1/\\sqrt{r^2 + \\ell^2}$ by FFT, sets a metric $ds^2 = -e^{2\\Phi}dt^2 + e^{-2\\Phi}d\\mathbf{x}^2$, and each cell of field holds</p>
<p>$$h = \\tfrac{1}{2}e^{4\\Phi}\\pi^2 + \\tfrac{1}{2}|\\nabla\\phi|^2 + e^{-2\\Phi}V(\\phi), \\qquad \\pi = e^{-4\\Phi}\\dot{\\phi}.$$</p>
<p>Both directions of the coupling are derivatives of $h$:</p>
<ul>
<li><b>The field in the bodies' metric</b>: $\\ddot{\\phi} = e^{4\\Phi}\\nabla^2\\phi - e^{2\\Phi}V'(\\phi)$. Waves slow and the restoring force redshifts in a well; as the bodies move, $\\dot{\\phi}$ is carried at fixed $\\pi$.</li>
<li><b>The bodies in the fields' pull</b>: $\\mathbf{F} = -m\\nabla\\Phi_F$, with $\\Phi_F = G * \\sigma$ and $\\sigma = \\partial h/\\partial\\Phi = 2e^{-4\\Phi}\\dot{\\phi}^2 - 2e^{-2\\Phi}V$.</li>
</ul>
<p>In a weak field $\\sigma$ is $\\rho + 3p$, the active mass of general relativity, rather than the energy density $\\rho$. A static domain wall has $\\sigma = -\\rho$, so walls push bodies away, the vacuum doesn't gravitate, and a false vacuum repels. On the torus the mean density has no potential, so the convolution drops it. The field's own pull on itself is left out.</p>
`,

    'ref.conserved.title': 'Conserved quantities',
    'ref.conserved.body': `
<h3>Linear momentum</h3>
<p>$$\\mathbf{P} = \\sum_i m_i\\mathbf{w}_i + \\mathbf{P}_{\\text{field}} + \\mathbf{P}_{\\text{radiated}}$$</p>
<p>Conserved by Noether's theorem from translational symmetry of space. Particle momentum uses proper velocity $\\mathbf{w}$ (which reduces to $m\\mathbf{v}$ when relativity is off). The field's share is Darwin's, the momentum the charges' fields hold at $O(v^2)$ under Relativity, and the radiated share is the quanta's and what has escaped.</p>

<h3>Angular momentum</h3>
<p>$$J = \\underbrace{\\sum_i\\mathbf{r}_i \\times m_i\\mathbf{w}_i}_{\\text{orbital}} + \\underbrace{\\sum_i I_i W_i}_{\\text{spin}}$$</p>
<p>Conserved from rotational symmetry of space. Computed about the center of mass. Tidal locking and spin–orbit coupling change the spins. The tidal torque has no orbital reaction yet, so while tides act the total drifts. On a torus the forces take minimum images and aren't central, so angular momentum isn't conserved there, and the Measure tab shows it only on open and walled domains.</p>

<h3>When conservation breaks</h3>
<p>The Darwin field momentum holds the charges' share at $O(v^2)$. Beyond it, under Relativity, the delayed fields' momentum in transit isn't booked (a few parts in $10^4$ of the total a substep where charges touch), Barnes–Hut's approximate forces aren't exactly reciprocal, and the tidal torque has no orbital reaction. The drift lines show what these leave.</p>
`,
};
