// O(N^2) tiled pairwise force computation.
// Each workgroup serves OBSERVERS observers with LANES threads apiece: it loads TILE_SIZE
// source particles into shared memory at a time, each lane accumulates the forces from every
// LANES-th source onto its observer, and the lanes' sums are added at the end. One thread
// per observer left most of the GPU idle (ceil(N/64) workgroups), with each thread's
// world-line reads in series.
//
// Without Relativity the laws are Newton, Coulomb and Yukawa at rest-frame order, from present
// positions. With it they split by regime (MODEL.md, Aims 2):
//   - near zone, at equal times (src/near.js is its CPU copy): gravity as the resummed
//     Hamiltonian (shared-metric.wgsl), its static force between gravity's charges
//     M^g = m F(Y + ½Z) weighted by the bodies' λ and κ (potentials.wgsl, the pairs' share and the
//     shared well's in), each pair's shared-well term, and its velocity terms between the
//     inertias M = m F(Y) at the velocities in the metric; Yukawa as its Hamiltonian
//     (docs/DERIVATIONS.md §9: the static force weighted by the bodies' Λ and Λv, potentials.wgsl,
//     and the velocity charges' terms) and, with gravity, the scalar's mass term (Z through Λ_Z,
//     the clouds' remainder and spread); the spin dipoles. A source acts once the light
//     of its creation has reached the observer, and a removed one from its death state until
//     the light of its removal has passed (nearSource);
//   - charges through their Liénard–Wiechert fields, from their delayed states on their world
//     lines (shared-worldline.wgsl), removed ones until the light of their world line's end
//     has passed. This is the only law that searches a world line.
// The gravity slot holds Newton's part, the PN slot everything gravity adds beyond it, so the
// force readout and the arrows separate the two.
//
// While the near zone's tree runs (near-tree.wgsl), the observers come in the tree's sorted order
// and the sources from their group's list and then the pairwise list: a far node is one source of
// its tree sources' aggregates, near-zone laws only (a tree source is neutral where Coulomb acts,
// so it has no field to search for).
//
// Uses packed ParticleState + ParticleDerived + ParticleAux structs. Jerk written to AllForces.
// Requires shared-worldline.wgsl prepended.

const OBSERVERS: u32 = OBSERVERS_PER_GROUP;   // observers per workgroup (gpu-constants.js)
const LANES: u32 = 256u / OBSERVERS;           // threads per observer
const WG_SIZE: u32 = OBSERVERS * LANES;
const TILE_SIZE: u32 = 64u;            // sources per tile, at most WG_SIZE

// Source particle data loaded into shared memory per tile
struct TileParticle {
    posX: f32, posY: f32,     // now (a removed body's death position)
    velX: f32, velY: f32,     // the velocity in the metric at the force's time (a removed body's last
                              // v, a node's Σm u/Σm): the near-zone laws' and the pairs' terms'
    flatX: f32, flatY: f32,   // w's flat reading there, Darwin's velocity in the ledger (with the Higgs)
    mass: f32,                // the bare mass, Yukawa's source (a node's Σm)
    dmass: f32,               // the inertia m F(Y), the velocity terms' (m without Yukawa; a node's ΣM)
    gmass: f32,               // gravity's charge m F(Y + ½Z), the static terms' (a node's ΣM^g)
    m2: f32,                  // m², the clouds' remainder (a node's Σm²)
    charge: f32,
    lambda: f32,              // the static force's weights (potentials.wgsl)
    kappa: f32,
    phi: f32,                 // its potentials at the force's time, for the shared well
    psi: f32,
    angW: f32,
    magMoment: f32,
    angMomentum: f32,
    radius: f32,              // the kernel's half-width: the body's radius, a hole's horizon
    tMark: f32,               // creation time, or a removed body's death time
    srcIdx: u32,              // global index for the world-line search (NEAR_NO_SLOT for a node)
    kind: u32,
    wellM: f32,               // its share of a partner's potentials, per body (wellChiBar): M^g and q
    wellQ: f32,
    yukMu: f32,               // Yukawa's μ at the source (yukawaMuOf; a node's mass-weighted mean)
    nuVX: f32, nuVY: f32,     // Yukawa's velocity charge times the velocity, ν v (a node's Σν v)
    yLam: f32,                // Yukawa's static weights Λ, Λv, Λ_Z (potentials.wgsl; a node's sums)
    yLamV: f32,
    yLamZ: f32,
};
const SRC_NONE: u32 = 0u;
const SRC_ALIVE: u32 = 1u;
const SRC_REMOVED: u32 = 2u;    // acts from its death state, and as a charge from its world line
const SRC_ABSORBED: u32 = 3u;   // a merge took its mass in: only its world line's charge acts on
const SRC_NODE: u32 = 4u;       // a far node of the near zone's tree

var<workgroup> tile: array<TileParticle, TILE_SIZE>;
// The lanes' partial sums, a third of ForceAccum at a time (8 KB)
var<workgroup> laneSums: array<array<f32, 8>, WG_SIZE>;
var<workgroup> wgHeader: array<u32, 3>;   // the tree runs, the bodies, the sources this group sums

// Bind group 0: uniforms
@group(0) @binding(0) var<uniform> uniforms: SimUniforms;

// Bind group 1: particle state (read_write for encoder compat)
@group(1) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> derived: array<ParticleDerived>;
@group(1) @binding(2) var<storage, read_write> particleAux: array<ParticleAux>;

// Bind group 2: force accumulators, and the potentials pass's per-body values
@group(2) @binding(0) var<storage, read_write> allForces: array<AllForces>;
@group(2) @binding(1) var<storage, read_write> potentials: array<Potentials>;
@group(2) @binding(2) var<storage, read_write> near: array<u32>;

// Bind group 3: world lines (shared-worldline.wgsl) and the per-pair light-cone hints, each
// pair's bracket kept for its next call (in a crowded scene the paths curve too much over a
// light-crossing time for any guess from now to match it), source-major
// (wlHints[src * capacity + observer]) so a workgroup's reads coalesce; the table grows with
// the world lines (gpu-physics.js _growStore), so its stride is a uniform
@group(3) @binding(0) var<storage, read_write> wlData: array<f32>;
@group(3) @binding(1) var<storage, read_write> wlMeta: array<u32>;
@group(3) @binding(2) var<storage, read_write> wlHints: array<u32>;

struct Observer {
    pos: vec2<f32>,
    vel: vec2<f32>,
    u: vec2<f32>,      // the velocity in the metric at the force's time
    flat: vec2<f32>,   // w's flat reading w/√(1 + w²) there (Darwin's, in the ledger)
    mass: f32,
    dmass: f32,        // the inertia m F(Y)
    gmass: f32,        // gravity's charge m F(Y + ½Z)
    charge: f32,
    angVel: f32,
    magMoment: f32,
    angMomentum: f32,
    ri5: f32,          // the tidal torque's R⁵
    radius: f32,
    lambda: f32,
    kappa: f32,
    phi: f32,
    psi: f32,
    yukMu: f32,
    dRdm: f32,         // its radius's slope against its mass (kernelRadiusSlope), for ∂V/∂m in contact
    invGam2: f32,      // 1/(1 + w²): the flat velocity's slope at fixed P, −v/(m(1 + w²)) (with the Higgs)
    dmu: f32,          // ∂μ/∂m at fixed J (with the Higgs)
    nu: f32,           // Yukawa's velocity charge m G(Yv), and its static weights Λ, Λv, Λ_Z
    yLam: f32,
    yLamV: f32,
    yLamZ: f32,
};

struct Laws {
    gravOn: bool, coulOn: bool, magOn: bool, gmOn: bool,
    relOn: bool, yukawaOn: bool, radOn: bool,
    massOn: bool,      // a field moves the masses: the pairs' ∂V/∂m, for its charge (field-forces.wgsl)
    muOn: bool,        // the Higgs: Yukawa's μ follows the mass (yukawaMuOf)
    yukH: bool,        // Yukawa's Hamiltonian (under Relativity; src/near.js)
    clouds: bool,      // and with gravity, the scalar's mass term
};

// A near-zone source, at equal time
struct NearSource {
    r: vec2<f32>,      // source − observer, image resolved
    vel: vec2<f32>,
    u: vec2<f32>,      // the velocity in the metric at the force's time
    flat: vec2<f32>,   // w's flat reading there (a body's, with the Higgs and Coulomb)
    mass: f32,
    dmass: f32,
    gmass: f32,
    m2: f32,
    charge: f32,
    lambda: f32,
    kappa: f32,
    phi: f32,
    psi: f32,
    magMoment: f32,
    angMomentum: f32,
    radius: f32,
    wellM: f32,        // a body's M^g and charge, a node's mean body's (wellChiBar)
    wellQ: f32,
    yukMu: f32,
    nuV: vec2<f32>,    // ν v, and Λ, Λv, Λ_Z (Yukawa's Hamiltonian; a removed body's weights are 0)
    yLam: f32,
    yLamV: f32,
    yLamZ: f32,
    spin: bool,        // its spin acts (a live source, a node)
    removed: bool,     // a removed body, acting from its death state
};

// ── Force accumulator struct (passed by pointer to helper) ──
struct ForceAccum {
    gravX: f32, gravY: f32,
    coulX: f32, coulY: f32,
    magX: f32, magY: f32,
    gmX: f32, gmY: f32,
    pnX: f32, pnY: f32,
    yukX: f32, yukY: f32,
    tide: f32,                 // Σ|k|·g3 (and its dipole kin) over the pairs: m·ω² of the local dynamics
    tidalK: f32,               // the tidal torque's stiffness, −∂τ/∂ω (apply-torques.wgsl)
    jerkX: f32, jerkY: f32,
    bz: f32, bgz: f32,
    dbzdx: f32, dbzdy: f32,
    dbgzdx: f32, dbgzdy: f32,
    dVdm: f32,                 // Σ ∂V/∂m over the pairs, the mass's share through them (with the Higgs)
    tidal: f32,
    delayed: f32,              // the energy the delayed fields take beyond Darwin's: P_D − P_LW
};

/** The step rate's g3, at the separation the pair will have when the rate's readback lands
 *  (closing or opening alike, so a pass's steps are symmetric about its closest approach). */
fn g3Ahead(rLen: f32, rDotVr: f32, h: f32) -> f32 {
    return kernel(max(rLen + rDotVr / max(rLen, EPSILON) * uniforms.rateLookahead, 0.0), h).y;
}

// ── A near-zone source's laws on the observer ──
// Every law reads the compact kernel (shared-kernel.wgsl) at the pair's contact distance
// h = o.radius + s.radius, so each is exact from contact outward.
fn accumulateNear(o: Observer, s: NearSource, L: Laws, accum: ptr<function, ForceAccum>) {
    let r = s.r;
    let rSq = dot(r, r);
    let rLen = sqrt(rSq);
    let h = o.radius + s.radius;
    let kr = kernel(rLen, h);          // K, g3 = −K′/r, g5 = −g3′/r
    let g3 = kr.y;
    let g5 = kr.z;
    let vr = s.vel - o.vel;
    let rDotVr = dot(r, vr);
    let ahead = g3Ahead(rLen, rDotVr, h);

    // ∂K/∂h and ∂g3/∂h inside contact, where a pair's energy moves with the radii (with a field)
    let dKdh = select(0.0, kernelDh(rLen, h, kr), L.massOn);
    let dG3dh = select(0.0, kernelG3Dh(rLen, h, kr), L.massOn);

    // -- Gravity: Newton, and under Relativity the resummed Lagrangian's excess over it, the
    //    static terms between gravity's charges and the velocity terms between the inertias --
    if (L.gravOn) {
        let mmG = o.gmass * s.gmass;
        let mm = o.dmass * s.dmass;
        let fDir = mmG * g3;
        (*accum).gravX += r.x * fDir;
        (*accum).gravY += r.y * fDir;
        (*accum).tide += mmG * ahead;
        var wStatic = mmG;   // the static pair energy's −w·K
        if (L.relOn) {
            let chi = wellChiBar(o.gmass, o.charge, s.gmass, s.charge, vec2(o.phi, o.psi), vec2(s.phi, s.psi), kr.x,
                                 s.wellM, s.wellQ, L.coulOn);
            let w = o.lambda * s.gmass + o.kappa * s.charge + s.lambda * o.gmass + s.kappa * o.charge
                  + wellPairCoefficient(o.gmass, o.charge, s.wellM, s.wellQ, chi, kr.x);
            let pv = pairPositionForce(-r, o.u, s.u, mm, kr);
            (*accum).pnX += r.x * g3 * (w - mmG) + pv.x;
            (*accum).pnY += r.y * g3 * (w - mmG) + pv.y;
            wStatic = w;
        }
        if (L.massOn) {
            // ∂V/∂m_o at fixed momenta and spins. Without Relativity, Newton's −m_s K; under it,
            // what moves with M_o and M^g_o (the source's energy in the Φ it makes, the wells' own
            // factor, the velocity channel) is ∂H/∂M's and ∂H/∂M^g's, which the potentials' passes sum into the body's
            // own slope (field-forces.wgsl, src/near.js). Here, in contact, the pair's energy
            // through the radius, −w·∂K/∂h and the velocity term's own ∂/∂h; a removed source
            // books no pair, only its share of the observer's own Φ.
            var dV = -s.mass * kr.x;
            var dEdh = wStatic * dKdh;
            if (L.relOn) {
                dV = 0.0;
                if (s.removed) {
                    dEdh = (o.lambda * s.gmass + o.kappa * s.charge) * dKdh;
                } else {
                    let ro = -r;
                    dEdh += mm * (PAIR_ALPHA * dKdh * dot(o.u, s.u) - PAIR_BETA * dG3dh * dot(ro, o.u) * dot(ro, s.u));
                }
            }
            (*accum).dVdm += dV - dEdh * o.dRdm;
        }
        if (L.radOn) {
            let jRadial = -mm * g5 * rDotVr;
            (*accum).jerkX += vr.x * fDir + r.x * jRadial;
            (*accum).jerkY += vr.y * fDir + r.y * jRadial;
        }
        // Tidal locking torque: the orbit's rate (r × v)/r² and the tide's 1/r⁶ on the kernel,
        // quadratic in the source's coupling (a node's Σ of its square from its mean body)
        let wOrbit = (r.x * vr.y - r.y * vr.x) * rLen * g3;
        let dw = o.angVel - wOrbit;
        var coupling = s.gmass;
        var couplingBar = s.wellM;
        if (L.coulOn && o.mass > EPSILON) {
            coupling += o.charge * s.charge / o.mass;
            couplingBar += o.charge * s.wellQ / o.mass;
        }
        let kTide = TIDAL_STRENGTH * coupling * couplingBar * o.ri5 * g3 * g3;
        (*accum).tidal -= kTide * dw;
        (*accum).tidalK += kTide;
    }

    // -- Coulomb at rest-frame order (with Relativity, Liénard–Wiechert's) --
    if (L.coulOn && !L.relOn) {
        let kq = -(o.charge * s.charge);
        let fDir = kq * g3;
        (*accum).coulX += r.x * fDir;
        (*accum).coulY += r.y * fDir;
        (*accum).tide += abs(kq) * ahead;
        (*accum).dVdm -= kq * dKdh * o.dRdm;
        if (L.radOn) {
            let jRadial = -kq * g5 * rDotVr;
            (*accum).jerkX += vr.x * fDir + r.x * jRadial;
            (*accum).jerkY += vr.y * fDir + r.y * jRadial;
        }
    }

    // -- Coulomb's booked energy under Relativity, for the fields: the force is Liénard–Wiechert's
    //    (accumulateLW), but the ledger books q_o q_s K and Darwin's ½q_o q_s[K v·v − rK′(n·v)(n·v)]
    //    at equal times, at the flat readings of w; their ∂/∂m_o through v_o (−v/(m(1 + w²)) at
    //    fixed P) and, in contact, h. A node is neutral where Coulomb acts. --
    if (L.coulOn && L.relOn && L.massOn && !s.removed && s.charge != 0.0) {
        let hq = 0.5 * o.charge * s.charge;
        let ro = -r;
        let vv = dot(o.flat, s.flat);
        let nn = dot(ro, o.flat) * dot(ro, s.flat);
        (*accum).dVdm += (2.0 * hq * dKdh + hq * (dKdh * vv + dG3dh * nn)) * o.dRdm
                       - o.invGam2 / max(o.mass, EPSILON) * hq * (kr.x * vv + g3 * nn);
    }

    // -- Yukawa: −g m₁m₂ K_Y, e^{−μr}/r outside contact, at the pair's mean μ and within its
    //    range cutoff μr < 6; under Relativity its Hamiltonian --
    let mu = 0.5 * (o.yukMu + s.yukMu);
    if (L.yukawaOn && mu * mu * rSq < 36.0) {
        let ky = kernelYukawa(kr, mu);
        let gy = uniforms.yukawaCoupling;
        let k = gy * o.mass * s.mass;
        let fDir = k * ky.y;
        var f = r * fDir;
        if (L.yukH) {
            // −∂H/∂x_o (src/near.js nearForce): the static term weighted by the dressing,
            // Ξ = g(m_o m_s − Λ_s m_o − Λ_o m_s); the gate's, through ∂Yv/∂K; and −½gν_oν_s T's
            // gradient at fixed velocities, T = K_Y v_o·v_s − g3_Y (r·v_o)(r·v_s)
            let xi = gy * (o.mass * s.mass - s.yLam * o.mass - o.yLam * s.mass);
            let q = yukawaGate(kr.x, mu);
            let gate = gy * (s.yLamV * o.mass + o.yLamV * s.mass) * q.y * g3;
            let rU = dot(r, o.u);
            let rN = dot(r, s.nuV);
            let uN = dot(o.u, s.nuV);
            let gradT = ky.y * (r * uN + o.u * rN + s.nuV * rU) - ky.z * rU * rN * r;
            f = r * (ky.y * xi - gate) + 0.5 * gy * o.nu * gradT;
        }
        if (L.massOn && L.yukH) {
            // ∂H/∂m_o through the pairs (src/near.js massSlopes): Y_s and Yv_s move with
            // m_o, the pair's energy with its masses, and μ̄ (μ_o/4m_o) and, in contact, h move K_Y,
            // g3_Y and the gate's kernel
            let e = select(0.0, exp(-mu / kr.x), mu < 80.0 * kr.x);
            let x = mu / kr.x;
            let dmu = select(0.0, 0.25 * o.yukMu / max(o.mass, EPSILON), L.muOn);
            let dKy = -e * dmu + e * (1.0 + x) * dKdh * o.dRdm;
            let dG3y = -g3 * x / kr.x * e * dmu + ((1.0 + x) * e * dG3dh + g3 * x * x / kr.x * e * dKdh) * o.dRdm;
            let q = yukawaGate(kr.x, mu);
            let dq = -x * e * dmu + q.y * dKdh * o.dRdm;
            var dV = gy * ky.x * (s.yLam - s.mass) + gy * dKy * (o.yLam * s.mass + s.yLam * o.mass - o.mass * s.mass);
            dV -= 0.5 * gy * o.nu * (dKy * dot(o.u, s.nuV) - dG3y * dot(r, o.u) * dot(r, s.nuV));
            dV += gy * q.x * s.yLamV + gy * dq * (o.yLamV * s.mass + s.yLamV * o.mass);
            (*accum).dVdm += dV;
        } else if (L.massOn) {
            // ∂V/∂m_o through the mass and, under the Higgs, through μ_o = μ₀√(m_o/baseMass_o):
            // ∂K_Y/∂μ = −e^{−μρ} and ∂μ̄/∂m_o = μ_o/4m_o; inside contact also the radius's,
            // ∂K_Y/∂K = e^{−μρ}(1 + μρ)
            let e = ky.x * (1.0 / kr.x);
            let dKy = e * (1.0 + mu / kr.x);
            (*accum).dVdm -= uniforms.yukawaCoupling * s.mass * (ky.x - 0.25 * select(0.0, o.yukMu, L.muOn) * e)
                           + k * dKy * dKdh * o.dRdm;
        }
        if (L.clouds) {
            // The scalar's mass term (src/near.js nearForce), gravity's and so in the PN slot: Z
            // through gravity's charge, −Λ·∂Z/∂x with Λ_Z; the remainder and the spread at fixed
            // masses; all on K, so each is −∂/∂K·∂K/∂x_o = ∂/∂K·g3·(x_o − x_s). A node's bond is its
            // mean body's
            let cz = cloudZ(kr.x, mu);
            let cq = cloudQ(kr.x, mu);
            let cp = cloudPair(kr.x, mu, o.gmass + s.wellM);
            let rem = o.mass * o.mass * s.gmass + s.m2 * o.gmass;
            let spread = o.gmass * s.dmass + o.dmass * s.gmass - 2.0 * o.dmass * s.dmass;
            let lamZ = o.yLamZ * s.mass + s.yLamZ * o.mass;
            let c = gy * (lamZ * cz.y + rem * cp.uA.y - o.mass * s.mass * cp.f.z) + spread * cq.y;
            (*accum).pnX -= r.x * g3 * c;
            (*accum).pnY -= r.y * g3 * c;
            if (L.massOn) {
                // ∂H/∂m_o through the pair (src/near.js massSlopes): Z_s moves with m_o, the
                // clouds' bare masses, and μ̄ (under the Higgs) and, in contact, h move every kernel
                let dK = dKdh * o.dRdm;
                let dmuY = select(0.0, 0.25 * o.yukMu / max(o.mass, EPSILON), L.muOn);
                var dV = gy * (cz.x * s.yLamZ + (cz.z * dmuY + cz.y * dK) * lamZ);
                dV += gy * (2.0 * o.mass * s.gmass * cp.uA.x - s.mass * cp.f.x);
                dV += gy * (rem * (cp.uA.z * dmuY + cp.uA.y * dK) - o.mass * s.mass * (cp.f.z * dK + cp.f.w * dmuY));
                dV += spread * (cq.z * dmuY + cq.y * dK);
                (*accum).dVdm += dV;
            }
        }
        (*accum).yukX += f.x;
        (*accum).yukY += f.y;
        (*accum).tide += k * ahead;
        if (L.radOn) {
            let jRadial = -k * ky.z * rDotVr;
            (*accum).jerkX += vr.x * fDir + r.x * jRadial;
            (*accum).jerkY += vr.y * fDir + r.y * jRadial;
        }
    }

    // -- Magnetic dipoles (with Relativity): their force, and the dipole's in-plane field --
    if (L.magOn && s.spin) {
        // U = μ₁μ₂g3 (μ₁μ₂/r³ outside: aligned dipoles side by side repel)
        let mm = o.magMoment * s.magMoment;
        let fDir = -mm * g5;
        (*accum).magX += r.x * fDir;
        (*accum).magY += r.y * fDir;
        (*accum).tide += abs(fDir);
        // ∂/∂m_o of μ_o μ_s g3: the moment at fixed J, and in contact h
        (*accum).dVdm += o.dmu * s.magMoment * g3 + mm * dG3dh * o.dRdm;
        if (L.radOn) {
            let jRadial = mm * kernelG7(rLen, h) * rDotVr;
            (*accum).jerkX += vr.x * fDir + r.x * jRadial;
            (*accum).jerkY += vr.y * fDir + r.y * jRadial;
        }
        // −μ/r³ in the plane; dipole–dipole forces are the direct term above, so the dipole
        // field adds no gradient for spin–orbit
        (*accum).bz -= s.magMoment * g3;
    }

    // -- Gravitomagnetism (with Relativity): spins, and the moving mass's field for spin–orbit.
    //    The moving mass's pull on the orbit is in the pairs' velocity terms above. --
    if (L.gmOn) {
        // The moving mass's Bg = +M_s (v_s × r)_z g3, whose gradient spin–orbit reads
        let crossSV = s.vel.x * r.y - s.vel.y * r.x;
        (*accum).dbgzdx += s.dmass * (s.vel.y * g3 + crossSV * g5 * r.x);
        (*accum).dbgzdy += s.dmass * (-s.vel.x * g3 + crossSV * g5 * r.y);
        if (s.spin) {
            // U = −L₁L₂g3: aligned spins side by side attract
            let ll = o.angMomentum * s.angMomentum;
            let fDir = ll * g5;
            (*accum).gmX += r.x * fDir;
            (*accum).gmY += r.y * fDir;
            (*accum).tide += abs(fDir);
            // ∂/∂m_o of −J_o J_s g3 at fixed J: h alone, in contact
            (*accum).dVdm -= ll * dG3dh * o.dRdm;
            if (L.radOn) {
                let jRadial = -ll * kernelG7(rLen, h) * rDotVr;
                (*accum).jerkX += vr.x * fDir + r.x * jRadial;
                (*accum).jerkY += vr.y * fDir + r.y * jRadial;
            }
            // +J/(2r³) in the plane (prograde orbits feel the repulsion that gives
            // Ω_pro = Ω_K − J/r³), the Boris rotation's 4m v × Bg; no gradient, as for the EM dipole
            (*accum).bgz += 0.5 * s.angMomentum * g3;
        }
    }
}

// ── A charge's Liénard–Wiechert field from its delayed state ──
fn accumulateLW(o: Observer, ret: DelayedState, L: Laws, accum: ptr<function, ForceAccum>) {
    let r = ret.rel;
    let R = length(r);
    if (R <= EPSILON) { return; }
    // The source's radius at its delayed state, as cache-derived.wgsl gives it now
    let h = o.radius + kernelRadius(ret.mass, ret.charge, hasToggle0(BLACK_HOLE_BIT));
    let kr = kernel(R, h);
    let vr = ret.vel - o.vel;
    let rDotVr = dot(r, vr);

    // E = q[(n̂ − β)(1 − β²)/(κ³R²) + n̂ × ((n̂ − β) × β̇)/(κ³R)], B = n̂ × E, with R and n̂
    // from the delayed position to the observer, both terms scaled by the kernel's
    // enclosed fraction at the rest-frame distance u·R = γRκ: a Lorentz scalar, so a
    // uniformly moving softened charge's field is its rest-frame field boosted.
    let n = -r / R;
    let b = ret.vel;
    let bd = ret.acc;
    let kappaRaw = 1.0 - dot(n, b);
    let kappa = max(kappaRaw, LW_KAPPA_MIN);
    let k3 = 1.0 / (kappa * kappa * kappa);
    let restDist = R * kappaRaw * inverseSqrt(max(1.0 - dot(b, b), 1e-6));
    let enc = kernelEnclosed(restDist, h);
    let nb = n - b;
    let eVel = nb * ((1.0 - dot(b, b)) * k3 / (R * R));
    let cz = nb.x * bd.y - nb.y * bd.x;
    let eRad = vec2(n.y, -n.x) * (cz * k3 / R);
    let E = (eVel + eRad) * (ret.charge * enc);
    let kq = -(o.charge * ret.charge);
    if (L.coulOn) {
        let f = o.charge * E;
        (*accum).coulX += f.x;
        (*accum).coulY += f.y;
        // The field's work on the body, which its light's accumulator books against Darwin's
        // (darwinPower)
        (*accum).delayed -= dot(o.vel, f);
        (*accum).tide += abs(kq) * g3Ahead(R, rDotVr, h);
        // Jerk for radiation reaction: the static form at the delayed state
        if (L.radOn) {
            let fDir = kq * kr.y;
            let jRadial = -kq * kr.z * rDotVr;
            (*accum).jerkX += vr.x * fDir + r.x * jRadial;
            (*accum).jerkY += vr.y * fDir + r.y * jRadial;
        }
    }
    if (L.magOn) {
        (*accum).bz += n.x * E.y - n.y * E.x;
        // Its gradient, for spin–orbit: Biot–Savart's static form at the delayed state,
        // Bz = −q (v_s × r)_z g3
        let cq = -ret.charge;
        let crossSV = ret.vel.x * r.y - ret.vel.y * r.x;
        (*accum).dbzdx += cq * (ret.vel.y * kr.y + crossSV * kr.z * r.x);
        (*accum).dbzdy += cq * (-ret.vel.x * kr.y + crossSV * kr.z * r.y);
    }
}

// ── What the delayed fields take beyond Darwin's ──
// The ledger books a pair of charges as Darwin's energy, U = qqK + ½qq[K v_o·v_s + g3(v_o·r)(v_s·r)]
// (compute-stats.wgsl), while the bodies move in Liénard–Wiechert's field, which carries what Darwin
// leaves out: the radiation fields, the interference of the charges' light, what is still on its
// way. Each body's share of the difference, P_D − P_LW on it, goes into its light's accumulator
// (quanta-ledger.wgsl addDelayedWork), so the ledger's energy plus the accumulators holds whatever
// the fields do, and the charges' photons carry their coherent emission: the cross terms their
// own Larmor power leaves out (DERIVATIONS §11, §12). P_D is the power of Darwin's force on the
// observer, v_o·(∂L/∂x_o − d/dt ∂L/∂v_o) with L's pair term −qqK + ½qq[K c + g3 a b], whose sum over
// the bodies is −dU/dt along any motion (DERIVATIONS §11); with r = source − observer now, a = v_o·r,
// b = v_s·r, c = v_o·v_s, ṙ = v_s − v_o, e = r·ṙ and the source's acceleration A (its dv/dt from the
// kick's dw/dt), K′ = −ρg3 and g3′ = −ρg5:
//   P_D = −qq g3 a + ½qq[g5 a²b − g3 v_o² b]
//         − ½qq[−g3 e c + K v_o·A − g5 e a b + g3 (v_o·ṙ) b + g3 a (A·r + v_s·ṙ)]
// A removed source has left the ledger, so its field's whole work goes to the accumulators.
fn darwinPower(o: Observer, r: vec2<f32>, vs: vec2<f32>, qs: f32, rs: f32, wDot: vec2<f32>) -> f32 {
    let kr = kernel(length(r), o.radius + rs);
    let K = kr.x;
    let g3 = kr.y;
    let g5 = kr.z;
    let qq = o.charge * qs;
    let hq = 0.5 * qq;
    let vo = o.vel;
    let gs = inverseSqrt(max(1.0 - dot(vs, vs), 1e-6));
    let A = (wDot - vs * dot(vs, wDot)) / gs;
    let a = dot(vo, r);
    let b = dot(vs, r);
    let c = dot(vo, vs);
    let rd = vs - vo;
    let e = dot(r, rd);
    return -qq * g3 * a + hq * (g5 * a * a * b - g3 * dot(vo, vo) * b)
         - hq * (-g3 * e * c + K * dot(vo, A) - g5 * e * a * b + g3 * dot(vo, rd) * b + g3 * a * (dot(A, r) + dot(vs, rd)));
}

/** Body j as a source (SRC_NONE if it acts on nothing). */
fn bodyTile(j: u32, relOn: bool) -> TileParticle {
    var s: TileParticle;
    s.kind = SRC_NONE;
    let sp = particles[j];
    let live = (sp.flags & FLAG_ALIVE) != 0u;
    // With Relativity a removed body acts on until its last light has passed
    let retired = relOn && !live && (sp.flags & FLAG_RETIRED) != 0u;
    if ((live && sp.mass >= EPSILON) || retired) {
        let sd = derived[j];
        let aux = particleAux[j];
        s.posX = sp.posX;
        s.posY = sp.posY;
        s.velX = sd.velX;
        s.velY = sd.velY;
        s.charge = sp.charge;
        s.radius = aux.radius;
        s.srcIdx = j;
        if (relOn) {
            let pot = potentials[j];
            s.lambda = pot.lambda;
            s.kappa = pot.kappa;
            s.phi = pot.phi;
            s.psi = pot.psi;
            // Yukawa's dressing (a removed body keeps its slot's last), its velocity charge and
            // weights (a live one's)
            let m = select(aux.deathMass, sp.mass, live);
            s.dmass = m * potDressF(pot);
            s.gmass = m * potGravF(pot);
            let nuV = m * yukawaDressG(pot.yukYv).x * vec2(sd.velX, sd.velY);
            s.nuVX = nuV.x;
            s.nuVY = nuV.y;
            s.yLam = select(0.0, pot.yukLam, live);
            s.yLamV = select(0.0, pot.yukLamV, live);
            s.yLamZ = select(0.0, pot.yukLamZ, live);
            // Darwin's velocity in the ledger, for the fields' ∂E/∂m
            if (live && sp.charge != 0.0 && (hasToggle0(HIGGS_BIT) || hasToggle0(DILATON_BIT)) && hasToggle0(COULOMB_BIT)) {
                let f = flatVel(forceTimeW(sp, pot.accel, uniforms.kickDt, uniforms.dt));
                s.flatX = f.x;
                s.flatY = f.y;
            }
        }
        if (live) {
            s.mass = sp.mass;
            s.angW = sp.angW;
            s.magMoment = sd.magMoment;
            s.angMomentum = sd.angMomentum;
            if (relOn) {
                s.tMark = bitcast<f32>(wlMeta[j * WL_META_STRIDE + 2u]);
            }
            s.kind = SRC_ALIVE;
        } else {
            s.mass = aux.deathMass;
            s.tMark = aux.deathTime;
            let acts = (sp.flags & FLAG_ABSORBED) == 0u && aux.deathMass > EPSILON;
            s.kind = select(SRC_ABSORBED, SRC_REMOVED, acts);
        }
        if (!relOn) {
            s.dmass = s.mass;
            s.gmass = s.mass;
        }
        s.m2 = s.mass * s.mass;
        s.wellM = s.gmass;
        s.wellQ = s.charge;
        s.yukMu = yukawaMuOf(s.mass, sp.baseMass, uniforms.yukawaMu, hasToggle0(HIGGS_BIT));
    }
    return s;
}

/**
 * Whether a source a merge took in is now part of body idx, through up to four merges: its charge's
 * delayed field is then the merged body's own, which a body doesn't feel (the others do, until its
 * light has passed).
 */
fn absorbedInto(s: TileParticle, idx: u32) -> bool {
    if (s.kind != SRC_ABSORBED) { return false; }
    var a = particleAux[s.srcIdx].absorber;
    for (var k = 0u; k < 4u; k++) {
        if (a == 0u || a > uniforms.maxParticles) { return false; }
        if (a - 1u == idx) { return true; }
        a = particleAux[a - 1u].absorber;
    }
    return false;
}

/** A far node of the near zone's tree as one source of its aggregates (near-tree.wgsl). */
fn nodeTile(node: u32) -> TileParticle {
    var s: TileParticle;
    s.kind = SRC_NONE;
    let m = nearAgg(node, AG_M);
    let M = nearAgg(node, AG_MD);
    if (!(m >= EPSILON) || !(M > 0.0)) { return s; }
    let count = max(nearAgg(node, AG_N), 1.0);
    let u = vec2(nearAgg(node, AG_PX), nearAgg(node, AG_PY)) / M;
    s.posX = nearAgg(node, AG_CX);
    s.posY = nearAgg(node, AG_CY);
    s.velX = u.x;
    s.velY = u.y;
    s.mass = m;
    s.dmass = M;
    s.gmass = nearAgg(node, AG_MG);
    s.m2 = nearAgg(node, AG_M2);
    s.charge = nearAgg(node, AG_Q);
    s.lambda = nearAgg(node, AG_LAM);
    s.kappa = nearAgg(node, AG_KAP);
    s.phi = nearAgg(node, AG_PHI);
    s.psi = nearAgg(node, AG_PSI);
    s.magMoment = nearAgg(node, AG_MU);
    s.angMomentum = nearAgg(node, AG_J);
    s.radius = nearAgg(node, AG_R);
    s.srcIdx = NEAR_NO_SLOT;
    s.kind = SRC_NODE;
    s.wellM = s.gmass / count;
    s.wellQ = s.charge / count;
    s.yukMu = nearAgg(node, AG_YMU) / m;
    s.nuVX = nearAgg(node, AG_NUVX);
    s.nuVY = nearAgg(node, AG_NUVY);
    s.yLam = nearAgg(node, AG_YLAM);
    s.yLamV = nearAgg(node, AG_YLAMV);
    s.yLamZ = nearAgg(node, AG_LAMZ);
    return s;
}

fn accumToArray(a: ForceAccum) -> array<f32, 32> {
    return array<f32, 32>(
        a.gravX, a.gravY, a.coulX, a.coulY, a.magX, a.magY, a.gmX, a.gmY,
        a.pnX, a.pnY, a.yukX, a.yukY, a.tide, a.tidalK, a.jerkX, a.jerkY,
        a.bz, a.bgz, a.dbzdx, a.dbzdy, a.dbgzdx, a.dbgzdy, a.dVdm, a.tidal,
        a.delayed, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
}

fn accumFromArray(v: array<f32, 32>) -> ForceAccum {
    return ForceAccum(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                      v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15],
                      v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23], v[24]);
}

@compute @workgroup_size(WG_SIZE)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let localIdx = lid.x % OBSERVERS;   // the observer within the workgroup
    let lane = lid.x / OBSERVERS;
    let N = uniforms.aliveCount;

    var laws: Laws;
    laws.gravOn = hasToggle0(GRAVITY_BIT);
    laws.coulOn = hasToggle0(COULOMB_BIT);
    laws.magOn = hasToggle0(MAGNETIC_BIT);
    laws.gmOn = hasToggle0(GRAVITOMAG_BIT);
    laws.relOn = hasToggle0(RELATIVITY_BIT);
    laws.yukawaOn = hasToggle0(YUKAWA_BIT);
    laws.radOn = hasToggle0(RADIATION_BIT);
    laws.massOn = hasToggle0(HIGGS_BIT) || hasToggle0(DILATON_BIT);
    laws.muOn = hasToggle0(HIGGS_BIT);
    laws.yukH = laws.relOn && laws.yukawaOn;
    laws.clouds = laws.yukH && laws.gravOn;
    let relOn = laws.relOn;
    let isPeriodic = uniforms.boundaryMode == BOUND_LOOP;
    let domW = uniforms.domainW;
    let domH = uniforms.domainH;
    let topo = uniforms.topologyMode;

    // Forces are computed at pre-drift positions, so the observer sits one substep back
    // on the world-line clock: dη = dt/a
    let sdTime = uniforms.simTime - uniforms.dt / uniforms.scaleA;

    // The near zone's tree (shared-near.wgsl): the observers in its sorted order
    if (lid.x == 0u) {
        wgHeader[0] = select(0u, near[NEAR_MODE], relOn);
        wgHeader[1] = select(N, near[NEAR_ITEMS], wgHeader[0] != 0u);
    }
    let tree = workgroupUniformLoad(&wgHeader[0]) != 0u;
    let bodies = workgroupUniformLoad(&wgHeader[1]);

    // Each workgroup strides over groups of OBSERVERS observers, so any dispatch size is
    // correct; ceil(N / OBSERVERS) gives each group its own workgroup
    for (var groupBase = wid.x * OBSERVERS; groupBase < bodies; groupBase += nwg.x * OBSERVERS) {
        let k = groupBase + localIdx;
        let grp = groupBase / NEAR_GROUP;
        var idx = k;
        if (tree) { idx = near[NEAR_ORDER_AT + min(k, bodies - 1u)]; }
        if (lid.x == 0u) { wgHeader[2] = select(N, nearListLen(grp) + near[NEAR_PAIRS], tree); }
        let count = workgroupUniformLoad(&wgHeader[2]);

        // Load this thread's particle (observer)
        let alive = k < bodies && (particles[min(idx, N - 1u)].flags & (FLAG_ALIVE | FLAG_GHOST)) == FLAG_ALIVE;
        var o: Observer;
        if (alive) {
            let p = particles[idx];
            let d = derived[idx];
            o.pos = vec2(p.posX, p.posY);
            o.vel = vec2(d.velX, d.velY);
            o.mass = p.mass;
            o.dmass = p.mass;
            o.gmass = p.mass;
            o.charge = p.charge;
            o.angVel = d.angVel;
            o.magMoment = d.magMoment;
            o.angMomentum = d.angMomentum;
            o.ri5 = d.bodyRSq * d.bodyRSq * sqrt(d.bodyRSq);
            o.radius = particleAux[idx].radius;
            o.yukMu = yukawaMuOf(p.mass, p.baseMass, uniforms.yukawaMu, laws.muOn);
            o.dRdm = kernelRadiusSlope(p.mass, p.charge, hasToggle0(BLACK_HOLE_BIT));
            if (relOn) {
                let pot = potentials[idx];
                o.lambda = pot.lambda;
                o.kappa = pot.kappa;
                o.phi = pot.phi;
                o.psi = pot.psi;
                o.u = o.vel;   // potentials.wgsl's, in the metric at the force's time
                o.dmass = p.mass * potDressF(pot);
                o.gmass = p.mass * potGravF(pot);
                o.nu = p.mass * yukawaDressG(pot.yukYv).x;
                o.yLam = pot.yukLam;
                o.yLamV = pot.yukLamV;
                o.yLamZ = pot.yukLamZ;
                if (laws.massOn) {
                    // w at the force's time, as potentials.wgsl took it for u
                    let w = forceTimeW(p, pot.accel, uniforms.kickDt, uniforms.dt);
                    o.invGam2 = 1.0 / (1.0 + dot(w, w));
                    o.flat = flatVel(w);
                    // μ = (1/5)q ω R² with s = angW·R ∝ m^{−4/3} at fixed J: ∂ln μ/∂ln m = −1 + (4/3)ω²R²
                    o.dmu = d.magMoment / max(p.mass, EPSILON) * (-1.0 + (4.0 / 3.0) * d.angVel * d.angVel * d.bodyRSq);
                }
            }
        }

        // Per-thread force accumulator (zero-initialized)
        var accum: ForceAccum;

        // Sources: every slot, or the group's list and then the pairwise list
        let numTiles = (count + TILE_SIZE - 1u) / TILE_SIZE;

        for (var t: u32 = 0u; t < numTiles; t++) {
            // Collaborative tile load: each of the first TILE_SIZE threads loads one source
            let tileIdx = lid.x;
            let e = t * TILE_SIZE + tileIdx;
            if (tileIdx < TILE_SIZE) {
                var s: TileParticle;
                s.kind = SRC_NONE;
                if (e < count) {
                    var src = vec2(e, NEAR_NO_SLOT);
                    if (tree) { src = nearSourceAt(grp, e); }
                    if (src.y != NEAR_NO_SLOT) { s = nodeTile(src.y); } else if (src.x < N) { s = bodyTile(src.x, relOn); }
                }
                tile[tileIdx] = s;
            }

            workgroupBarrier();

            // Each thread accumulates forces from all sources in this tile
            if (alive) {
                for (var j: u32 = lane; j < TILE_SIZE; j += LANES) {
                    let s = tile[j];
                    if (s.kind == SRC_NONE || s.srcIdx == idx) { continue; }
                    let sPos = vec2(s.posX, s.posY);
                    let sVel = vec2(s.velX, s.velY);
                    let node = s.kind == SRC_NODE;

                    var ns: NearSource;
                    ns.vel = sVel;
                    ns.u = sVel;
                    ns.flat = vec2(s.flatX, s.flatY);
                    ns.mass = s.mass;
                    ns.dmass = s.dmass;
                    ns.gmass = s.gmass;
                    ns.m2 = s.m2;
                    ns.charge = s.charge;
                    ns.lambda = s.lambda;
                    ns.kappa = s.kappa;
                    ns.phi = s.phi;
                    ns.psi = s.psi;
                    ns.magMoment = s.magMoment;
                    ns.angMomentum = s.angMomentum;
                    ns.radius = s.radius;
                    ns.wellM = s.wellM;
                    ns.wellQ = s.wellQ;
                    ns.yukMu = s.yukMu;
                    ns.nuV = vec2(s.nuVX, s.nuVY);
                    ns.yLam = s.yLam;
                    ns.yLamV = s.yLamV;
                    ns.yLamZ = s.yLamZ;
                    ns.spin = s.kind == SRC_ALIVE || node;
                    ns.removed = s.kind == SRC_REMOVED;

                    if (relOn) {
                        if (node) {
                            ns.r = sPos - o.pos;
                            accumulateNear(o, ns, laws, &accum);
                        } else if (s.kind == SRC_ALIVE || s.kind == SRC_REMOVED) {
                            let g = nearSource(o.pos, sPos, sVel, s.tMark, s.kind == SRC_REMOVED, sdTime,
                                               isPeriodic, domW, domH, topo, uniforms.scaleA);
                            if (g.z > 0.5) {
                                ns.r = g.xy;
                                accumulateNear(o, ns, laws, &accum);
                            }
                        }
                        if (laws.coulOn && s.charge != 0.0 && !node && !absorbedInto(s, idx)) {
                            let hIdx = s.srcIdx * uniforms.maxParticles + idx;
                            // 0: none yet (a new slot, a grown table), and the search guesses
                            let hintIn = wlHints[hIdx];
                            var hint = select(hintIn, WL_NO_HINT, hintIn == 0u);
                            let live = s.kind == SRC_ALIVE;
                            let ret = delayedStateHinted(
                                s.srcIdx, o.pos.x, o.pos.y, sdTime,
                                sPos, select(vec2(0.0), flatW(sVel), live),
                                select(0.0, s.angW, live), select(0.0, s.mass, live), s.charge,
                                live, isPeriodic, domW, domH, topo, uniforms.scaleA, &hint,
                            );
                            if (hint != hintIn) { wlHints[hIdx] = hint; }
                            if (ret.valid) { accumulateLW(o, ret, laws, &accum); }
                            // Darwin's power from a source the ledger books, on a charge
                            if (live && o.charge != 0.0) {
                                var rNow = sPos - o.pos;
                                if (isPeriodic) { rNow = fullMinImage(o.pos.x, o.pos.y, s.posX, s.posY); }
                                accum.delayed += darwinPower(o, rNow, sVel, s.charge, s.radius, potentials[s.srcIdx].accel);
                            }
                        }
                    } else if (s.kind == SRC_ALIVE) {
                        var d = sPos - o.pos;
                        if (isPeriodic) { d = fullMinImage(o.pos.x, o.pos.y, s.posX, s.posY); }
                        ns.r = d;
                        accumulateNear(o, ns, laws, &accum);
                    }
                }
            }

            workgroupBarrier();
        }

        // Add the lanes' sums, in lane order, eight words of the accumulator per round (the
        // fourth, the delayed fields' take, only where it runs)
        var sums = accumToArray(accum);
        let rounds = select(3u, 4u, relOn && laws.coulOn);
        for (var round = 0u; round < rounds; round++) {
            for (var k = 0u; k < 8u; k++) { laneSums[lid.x][k] = sums[round * 8u + k]; }
            workgroupBarrier();
            if (lane == 0u) {
                for (var k = 0u; k < 8u; k++) {
                    var total = laneSums[localIdx][k];
                    for (var l = 1u; l < LANES; l++) { total += laneSums[l * OBSERVERS + localIdx][k]; }
                    sums[round * 8u + k] = total;
                }
            }
            workgroupBarrier();
        }
        accum = accumFromArray(sums);

        // Write accumulated forces to packed AllForces struct
        if (alive && lane == 0u) {
            var af: AllForces;
            af.f0 = vec4(accum.gravX, accum.gravY, accum.coulX, accum.coulY);
            af.f1 = vec4(accum.magX, accum.magY, accum.gmX, accum.gmY);
            af.f2 = vec4(accum.pnX, accum.pnY, 0.0, 0.0);  // spinCurv filled by spin-orbit pass
            af.f3 = vec4(0.0, 0.0, accum.yukX, accum.yukY);   // radiation.xy filled by Phase 4
            af.f4 = vec4(0.0, 0.0, 0.0, 0.0);           // external/higgs filled by later passes
            // dilaton filled by later passes; .w the local dynamical frequency ω² the step resolves
            let omegaSq = accum.tide / max(o.mass, EPSILON);
            af.f5 = vec4(0.0, 0.0, 0.0, select(omegaSq, 0.0, omegaSq != omegaSq));
            // .y: the pairs' Σ∂V/∂m, which applyHiggsForces turns into the Higgs charge
            af.torques = vec4(0.0, select(accum.dVdm, 0.0, accum.dVdm != accum.dVdm), accum.tidal, 0.0);
            // NaN guard on B-field accumulators — corruption here propagates to Boris rotation + spin-orbit
            af.bFields = vec4(
                select(accum.bz, 0.0, accum.bz != accum.bz),
                select(accum.bgz, 0.0, accum.bgz != accum.bgz),
                0.0,        // extBz added by external fields pass
                select(accum.tidalK, 0.0, accum.tidalK != accum.tidalK));
            af.bFieldGrads = vec4(
                select(accum.dbzdx, 0.0, accum.dbzdx != accum.dbzdx),
                select(accum.dbzdy, 0.0, accum.dbzdy != accum.dbzdy),
                select(accum.dbgzdx, 0.0, accum.dbgzdx != accum.dbgzdx),
                select(accum.dbgzdy, 0.0, accum.dbgzdy != accum.dbgzdy));
            // NaN guard on total force and jerk — must happen BEFORE writing to global memory
            let totalX = accum.gravX + accum.coulX + accum.magX + accum.gmX + accum.pnX + accum.yukX;
            let totalY = accum.gravY + accum.coulY + accum.magY + accum.gmY + accum.pnY + accum.yukY;
            af.totalForce = vec2(select(totalX, 0.0, totalX != totalX), select(totalY, 0.0, totalY != totalY));
            af.jerk = vec2(
                select(accum.jerkX, 0.0, accum.jerkX != accum.jerkX),
                select(accum.jerkY, 0.0, accum.jerkY != accum.jerkY)
            );
            // The delayed fields' take this substep, over the kick's span (quanta-ledger.wgsl addDelayedWork)
            let col = accum.delayed * uniforms.kickDt;
            af.aux = vec4(select(col, 0.0, col != col), 0.0, 0.0, 0.0);

            allForces[idx] = af;
        }
    }
}
