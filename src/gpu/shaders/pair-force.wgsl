// O(N^2) tiled pairwise force computation.
// Each workgroup serves OBSERVERS observers with LANES threads apiece: it loads TILE_SIZE
// source particles into shared memory at a time, each lane accumulates the forces from every
// LANES-th source onto its observer, and the lanes' sums are added at the end. One thread
// per observer left most of the GPU idle (ceil(N/64) workgroups), with each thread's
// world-line reads in series.
//
// With Relativity on, every source acts from its delayed state on its world line
// (shared-worldline.wgsl): charges through their Liénard–Wiechert fields, everything else
// through the static laws at the delayed position, scaled by the toy aberration factor
// (1 − n̂·v)⁻³. Retired particles keep acting until the light from their world line's end
// has passed. With Relativity on this pass carries every force, Barnes–Hut or not: a tree
// node's aggregate has no world line to take its delayed state from.
//
// Uses packed ParticleState + ParticleDerived + ParticleAux structs. Jerk written to AllForces.
// Requires shared-worldline.wgsl and shared-1pn.wgsl prepended.

const OBSERVERS: u32 = OBSERVERS_PER_GROUP;   // observers per workgroup (gpu-constants.js)
const LANES: u32 = 256u / OBSERVERS;           // threads per observer
const WG_SIZE: u32 = OBSERVERS * LANES;
const TILE_SIZE: u32 = 64u;            // sources per tile, at most WG_SIZE

// Source particle data loaded into shared memory per tile
struct TileParticle {
    posX: f32,
    posY: f32,
    velX: f32,
    velY: f32,
    wX: f32,         // proper velocity, for the source's current world-line point
    wY: f32,
    angW: f32,
    mass: f32,
    charge: f32,
    angVel: f32,
    magMoment: f32,
    angMomentum: f32,
    radius: f32,     // the kernel's half-width: the body's radius, a hole's horizon
    srcIdx: u32,     // global index for signal delay lookup
    kind: u32,       // SRC_NONE, SRC_ALIVE, or SRC_RETIRED (its world line ended at its death)
};
const SRC_NONE: u32 = 0u;
const SRC_ALIVE: u32 = 1u;
const SRC_RETIRED: u32 = 2u;

var<workgroup> tile: array<TileParticle, TILE_SIZE>;
// The lanes' partial sums, a third of ForceAccum at a time (8 KB)
var<workgroup> laneSums: array<array<f32, 8>, WG_SIZE>;

// Bind group 0: uniforms
@group(0) @binding(0) var<uniform> uniforms: SimUniforms;

// Bind group 1: particle state (read_write for encoder compat) — 4 bindings
@group(1) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> derived: array<ParticleDerived>;
@group(1) @binding(2) var<storage, read_write> particleAux: array<ParticleAux>;

// Bind group 2: force accumulators
@group(2) @binding(0) var<storage, read_write> allForces: array<AllForces>;

// Bind group 3: world lines (shared-worldline.wgsl) and the per-pair light-cone hints, each
// pair's bracket kept for its next call (in a crowded scene the paths curve too much over a
// light-crossing time for any guess from now to match it), source-major
// (wlHints[src * capacity + observer]) so a workgroup's reads coalesce; the table grows with
// the world lines (gpu-physics.js _growStore), so its stride is a uniform
@group(3) @binding(0) var<storage, read_write> wlData: array<f32>;
@group(3) @binding(1) var<storage, read_write> wlMeta: array<u32>;
@group(3) @binding(2) var<storage, read_write> wlHints: array<u32>;

// ── Source data struct for force computation (used by both tile loop and dead loop) ──
struct SourceData {
    rx: f32, ry: f32,          // source − observer, image already resolved
    velX: f32, velY: f32,      // coordinate velocity
    accX: f32, accY: f32,      // coordinate acceleration (delayed sources only)
    mass: f32, charge: f32,
    angVel: f32, magMoment: f32, angMomentum: f32,
    radius: f32,               // the kernel's half-width
    delayed: bool,             // a delayed state: Liénard–Wiechert EM, aberrated static laws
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
    frameDrag: f32, tidal: f32,
};

fn bhSourceRadius(m: f32, charge: f32, angMomentum: f32) -> f32 {
    if (m <= EPSILON) { return 0.0; }
    let a = abs(angMomentum) / m;   // the Kerr parameter a = J/M, J = I·angW
    let disc = m * m - a * a - charge * charge;
    return select(m, m + sqrt(max(0.0, disc)), disc >= 0.0);
}

fn bhInvPotential(rawRSq: f32, m: f32, charge: f32, angMomentum: f32) -> f32 {
    let rawR = sqrt(max(rawRSq, EPSILON));
    let gap = max(rawR - bhSourceRadius(m, charge, angMomentum), BH_PW_MIN_GAP);
    return 1.0 / gap;
}

// ── Accumulate pairwise forces from one source onto the observer ──
// Modifies accum in-place. All toggle/config params are module-scope or passed explicitly.
// Every law reads the compact kernel (shared-kernel.wgsl) at the pair's contact distance
// h = pRadius + src.radius, so each is exact from contact outward.
fn accumulatePairForce(
    pVelX: f32, pVelY: f32,
    pMass: f32, pCharge: f32, pAngVel: f32,
    pMagMom: f32, pAngMom: f32,
    pRi5: f32, pRadius: f32,
    src: SourceData,
    yukMu: f32, yukCutoffSq: f32,
    gravOn: bool, coulOn: bool, magOn: bool, gmOn: bool,
    onePNOn: bool, yukawaOn: bool, radOn: bool, bhOn: bool,
    relOn: bool,
    accum: ptr<function, ForceAccum>,
) {
    let rx = src.rx;
    let ry = src.ry;

    let rawRSq = rx * rx + ry * ry;
    let rLen = sqrt(rawRSq);
    let h = pRadius + src.radius;
    let kr = kernel(rLen, h);          // K, g3 = −K′/r, g5 = −g3′/r
    let g3 = kr.y;
    let g5 = kr.z;

    // Toy signal-delay aberration for the static laws (not EM, which is Liénard–Wiechert)
    var aberr: f32 = 1.0;
    if (src.delayed) {
        let nDotV = -(rx * src.velX + ry * src.velY) / max(rLen, EPSILON);
        let denom = max(1.0 - nDotV, ABERRATION_CLAMP_MIN);
        aberr = min(1.0 / (denom * denom * denom), ABERRATION_CLAMP_MAX);
    }
    let g3a = g3 * aberr;
    let g5a = g5 * aberr;

    // Relative velocity for jerk computation
    let vrx = src.velX - pVelX;
    let vry = src.velY - pVelY;
    let rDotVr = rx * vrx + ry * vry;

    // (v_s × r)_z for the moving-source fields
    let crossSV = src.velX * ry - src.velY * rx;

    // The step rate's g3, at the separation the pair will have when the rate's readback lands
    // (closing or opening alike, so a pass's steps are symmetric about its closest approach)
    let rAhead = max(rLen + rDotVr / max(rLen, EPSILON) * uniforms.rateLookahead, 0.0);
    let g3Ahead = kernel(rAhead, h).y;

    // -- Gravity --
    if (gravOn) {
        let k = pMass * src.mass;
        var fDir = k * g3a;
        var jRadial = -k * g5a * rDotVr;
        if (bhOn) {
            // Paczyński–Wiita among holes, unsoftened
            let invRawR = 1.0 / max(rLen, EPSILON);
            let invGap = bhInvPotential(rawRSq, src.mass, src.charge, src.angMomentum);
            let pwForceScale = invRawR * invGap * invGap;
            fDir = k * pwForceScale * aberr;
            jRadial = -k * rDotVr * pwForceScale * (invRawR * invRawR + 2.0 * invRawR * invGap) * aberr;
        }
        (*accum).gravX += rx * fDir;
        (*accum).gravY += ry * fDir;
        (*accum).tide += select(k * g3Ahead, abs(fDir), bhOn);

        if (radOn) {
            (*accum).jerkX += vrx * fDir + rx * jRadial;
            (*accum).jerkY += vry * fDir + ry * jRadial;
        }

        // Tidal locking torque: the orbit's rate (r × v)/r² and the tide's 1/r⁶ on the kernel
        let crossRV = rx * (src.velY - pVelY) - ry * (src.velX - pVelX);
        let wOrbit = crossRV * rLen * g3;
        let dw = pAngVel - wOrbit;
        var coupling = src.mass;
        if (coulOn && pMass > EPSILON) {
            coupling += pCharge * src.charge / pMass;
        }
        let kTide = TIDAL_STRENGTH * coupling * coupling * pRi5 * g3 * g3;
        (*accum).tidal -= kTide * dw;
        (*accum).tidalK += kTide;
    }

    // -- Charges: Liénard–Wiechert from a delayed state, else Coulomb and Biot–Savart --
    if (coulOn || magOn) {
        let kq = -(pCharge * src.charge);
        if (src.delayed) {
            // E = q[(n̂ − β)(1 − β²)/(κ³R²) + n̂ × ((n̂ − β) × β̇)/(κ³R)], B = n̂ × E, with R and n̂
            // from the delayed position to the observer, both terms scaled by the kernel's
            // enclosed fraction at the rest-frame distance u·R = γRκ: a Lorentz scalar, so a
            // uniformly moving softened charge's field is its rest-frame field boosted.
            let R = rLen;
            if (R > EPSILON) {
                let n = vec2(-rx, -ry) / R;
                let b = vec2(src.velX, src.velY);
                let bd = vec2(src.accX, src.accY);
                let kappaRaw = 1.0 - dot(n, b);
                let kappa = max(kappaRaw, LW_KAPPA_MIN);
                let k3 = 1.0 / (kappa * kappa * kappa);
                let restDist = R * kappaRaw * inverseSqrt(max(1.0 - dot(b, b), 1e-6));
                let enc = kernelEnclosed(restDist, h);
                let nb = n - b;
                let eVel = nb * ((1.0 - dot(b, b)) * k3 / (R * R));
                let cz = nb.x * bd.y - nb.y * bd.x;
                let eRad = vec2(n.y, -n.x) * (cz * k3 / R);
                let E = (eVel + eRad) * (src.charge * enc);
                if (coulOn) {
                    let f = pCharge * E;
                    (*accum).coulX += f.x;
                    (*accum).coulY += f.y;
                    (*accum).tide += abs(kq) * g3Ahead;
                    // Jerk for radiation reaction: the static form at the delayed state
                    if (radOn) {
                        let fDir = kq * g3;
                        let jRadial = -kq * g5 * rDotVr;
                        (*accum).jerkX += vrx * fDir + rx * jRadial;
                        (*accum).jerkY += vry * fDir + ry * jRadial;
                    }
                }
                if (magOn) {
                    (*accum).bz += n.x * E.y - n.y * E.x;
                }
            }
        } else if (coulOn) {
            let fDir = kq * g3;
            (*accum).coulX += rx * fDir;
            (*accum).coulY += ry * fDir;
            (*accum).tide += abs(kq) * g3Ahead;

            if (radOn) {
                let jRadial = -kq * g5 * rDotVr;
                (*accum).jerkX += vrx * fDir + rx * jRadial;
                (*accum).jerkY += vry * fDir + ry * jRadial;
            }
        }
    }

    // -- 1PN: EIH remainder, Bažański, scalar Breit (shared-1pn.wgsl) --
    if (onePNOn) {
        let f = pair1PN(vec2(rx, ry), rLen, kr.x, rLen * g3,
                        vec2(pVelX, pVelY), vec2(src.velX, src.velY),
                        pMass, src.mass, pCharge, src.charge,
                        gmOn, gmOn && coulOn, yukawaOn && rawRSq < yukCutoffSq, relOn,
                        yukMu, uniforms.yukawaCoupling);
        (*accum).pnX += f.x;
        (*accum).pnY += f.y;
    }

    // -- Magnetic: dipole-dipole force, and Bz from the dipole and (without delay) the moving charge --
    if (magOn) {
        // U = μ₁μ₂g3 (μ₁μ₂/r³ outside: aligned dipoles side by side repel)
        let mm = pMagMom * src.magMoment;
        let fDir = -mm * g5a;
        (*accum).magX += rx * fDir;
        (*accum).magY += ry * fDir;
        (*accum).tide += abs(fDir);

        if (radOn) {
            let jRadial = mm * kernelG7(rLen, h) * rDotVr * aberr;
            (*accum).jerkX += vrx * fDir + rx * jRadial;
            (*accum).jerkY += vry * fDir + ry * jRadial;
        }

        // Biot–Savart, B = q v_s × R̂/R² with R̂ from source to observer: Bz = −q (v_s × r)_z/r³
        let cq = -src.charge;
        let BzMoving = cq * crossSV * g3;
        if (!src.delayed) { (*accum).bz += BzMoving; }

        // Its gradient, for spin-orbit (the static form at the delayed state when delayed)
        (*accum).dbzdx += cq * (src.velY * g3 + crossSV * g5 * rx);
        (*accum).dbzdy += cq * (-src.velX * g3 + crossSV * g5 * ry);

        // In-plane field of the dipole, −μ/r³. Dipole–dipole forces are the direct term
        // above, so the dipole field adds no gradient for spin-orbit.
        (*accum).bz -= src.magMoment * g3;
    }

    // -- Gravitomagnetic (F = 4m v × Bg; parallel mass currents repel) --
    if (gmOn) {
        // U = −L₁L₂g3: aligned spins side by side attract
        let ll = pAngMom * src.angMomentum;
        let fDir = ll * g5a;
        (*accum).gmX += rx * fDir;
        (*accum).gmY += ry * fDir;
        (*accum).tide += abs(fDir);

        if (radOn) {
            let jRadial = -ll * kernelG7(rLen, h) * rDotVr * aberr;
            (*accum).jerkX += vrx * fDir + rx * jRadial;
            (*accum).jerkY += vry * fDir + ry * jRadial;
        }

        // Moving mass: Bg = −m_s (v_s × R)/R³ = +m_s (v_s × r)_z/r³; 4m v × Bg is EIH's v₁·v₂ sector
        let BgzMoving = src.mass * crossSV * g3;
        (*accum).bgz += BgzMoving;
        (*accum).dbgzdx += src.mass * (src.velY * g3 + crossSV * g5 * rx);
        (*accum).dbgzdy += src.mass * (-src.velX * g3 + crossSV * g5 * ry);

        // Spin: +J/(2r³) in the plane (prograde orbits feel the repulsion that gives
        // Ω_pro = Ω_K − J/r³); no gradient, as for the EM dipole
        (*accum).bgz += 0.5 * src.angMomentum * g3;

        // Frame-dragging torque: aligns spins toward co-rotation
        (*accum).frameDrag += 2.0 * src.angMomentum * (src.angVel - pAngVel) * g3;
    }

    // -- Yukawa: −g m₁m₂ K_Y, e^{−μr}/r outside contact --
    if (yukawaOn && rawRSq < yukCutoffSq) {
        let ky = kernelYukawa(kr, yukMu);
        let k = uniforms.yukawaCoupling * pMass * src.mass;
        let fDir = k * ky.y * aberr;
        (*accum).yukX += rx * fDir;
        (*accum).yukY += ry * fDir;
        (*accum).tide += k * g3Ahead;

        if (radOn) {
            let jRadial = -k * ky.z * rDotVr * aberr;
            (*accum).jerkX += vrx * fDir + rx * jRadial;
            (*accum).jerkY += vry * fDir + ry * jRadial;
        }
    }
}

// ── A SourceData from a delayed state ──
fn makeDelayedSource(ret: DelayedState, bhOn: bool) -> SourceData {
    var src: SourceData;
    src.rx = ret.rel.x;
    src.ry = ret.rel.y;
    src.velX = ret.vel.x;
    src.velY = ret.vel.y;
    src.accX = ret.acc.x;
    src.accY = ret.acc.y;
    src.mass = ret.mass;
    src.charge = ret.charge;
    // Dipole moments from the delayed angular proper velocity: the magnetic moment from the
    // rotation rate, the spin J = I·angW (the one canonical spin)
    let bodyRadSq = pow(max(ret.mass, EPSILON), 2.0 / 3.0);
    let sAngVel = ret.angw / sqrt(1.0 + ret.angw * ret.angw * bodyRadSq);
    src.angVel = sAngVel;
    src.magMoment = MAG_MOMENT_K * ret.charge * sAngVel * bodyRadSq;
    src.angMomentum = INERTIA_K * ret.mass * ret.angw * bodyRadSq;
    src.radius = kernelRadius(ret.mass, ret.charge, src.angMomentum, bhOn);
    src.delayed = true;
    return src;
}

fn accumToArray(a: ForceAccum) -> array<f32, 24> {
    return array<f32, 24>(
        a.gravX, a.gravY, a.coulX, a.coulY, a.magX, a.magY, a.gmX, a.gmY,
        a.pnX, a.pnY, a.yukX, a.yukY, a.tide, a.tidalK, a.jerkX, a.jerkY,
        a.bz, a.bgz, a.dbzdx, a.dbzdy, a.dbgzdx, a.dbgzdy, a.frameDrag, a.tidal);
}

fn accumFromArray(v: array<f32, 24>) -> ForceAccum {
    return ForceAccum(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                      v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15],
                      v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23]);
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

    // Each workgroup strides over groups of OBSERVERS observers, so any dispatch size is
    // correct; ceil(N / OBSERVERS) gives each group its own workgroup
    for (var groupBase = wid.x * OBSERVERS; groupBase < N; groupBase += nwg.x * OBSERVERS) {
        let idx = groupBase + localIdx;

        // Load this thread's particle (observer)
        let alive = idx < N && (particles[idx].flags & FLAG_ALIVE) != 0u;

        var pPosX: f32 = 0.0;
        var pPosY: f32 = 0.0;
        var pVelX: f32 = 0.0;
        var pVelY: f32 = 0.0;
        var pMass: f32 = 0.0;
        var pCharge: f32 = 0.0;
        var pAngVel: f32 = 0.0;
        var pMagMom: f32 = 0.0;
        var pAngMom: f32 = 0.0;
        // Pre-hoisted tidal locking constant: ri5 = mass^(5/3) = bodyRadiusSq^2 * bodyRadius
        var pRi5: f32 = 0.0;
        var pRadius: f32 = 0.0;

        if (alive) {
            let p = particles[idx];
            pPosX = p.posX;
            pPosY = p.posY;
            pMass = p.mass;
            pCharge = p.charge;
            let d = derived[idx];
            pVelX = d.velX;
            pVelY = d.velY;
            pAngVel = d.angVel;
            pMagMom = d.magMoment;
            pAngMom = d.angMomentum;
            let pBodyRSq = d.bodyRSq;
            pRi5 = pBodyRSq * pBodyRSq * sqrt(pBodyRSq);
            pRadius = particleAux[idx].radius;
        }

        let gravOn = hasToggle0(GRAVITY_BIT);
        let coulOn = hasToggle0(COULOMB_BIT);
        let magOn = hasToggle0(MAGNETIC_BIT);
        let gmOn = hasToggle0(GRAVITOMAG_BIT);
        let onePNOn = hasToggle0(ONE_PN_BIT);
        let relOn = hasToggle0(RELATIVITY_BIT);
        let yukawaOn = hasToggle0(YUKAWA_BIT);
        let radOn = hasToggle0(RADIATION_BIT);
        let bhOn = hasToggle0(BLACK_HOLE_BIT);
        let isPeriodic = uniforms.boundaryMode == BOUND_LOOP;
        let domW = uniforms.domainW;
        let domH = uniforms.domainH;
        let topo = uniforms.topologyMode;

        // Yukawa cutoff: exp(-mu*r) < 0.002 when mu*r > 6
        let yukMu = uniforms.yukawaMu;
        let yukCutoffSq = select(1e30, (6.0 / yukMu) * (6.0 / yukMu), yukawaOn && yukMu > EPSILON);

        // Forces are computed at pre-drift positions, so the observer sits one substep back
        // on the world-line clock: dη = dt/a
        let sdTime = uniforms.simTime - uniforms.dt / uniforms.scaleA;

        // Per-thread force accumulator
        var accum: ForceAccum;
        accum.gravX = 0.0; accum.gravY = 0.0;
        accum.coulX = 0.0; accum.coulY = 0.0;
        accum.magX = 0.0; accum.magY = 0.0;
        accum.gmX = 0.0; accum.gmY = 0.0;
        accum.pnX = 0.0; accum.pnY = 0.0;
        accum.yukX = 0.0; accum.yukY = 0.0;
        accum.tide = 0.0; accum.tidalK = 0.0;
        accum.jerkX = 0.0; accum.jerkY = 0.0;
        accum.bz = 0.0; accum.bgz = 0.0;
        accum.dbzdx = 0.0; accum.dbzdy = 0.0;
        accum.dbgzdx = 0.0; accum.dbgzdy = 0.0;
        accum.frameDrag = 0.0; accum.tidal = 0.0;

        // Number of tiles needed to cover all particles
        let numTiles = (N + TILE_SIZE - 1u) / TILE_SIZE;

        for (var t: u32 = 0u; t < numTiles; t++) {
            // Collaborative tile load: each of the first TILE_SIZE threads loads one source
            let tileIdx = lid.x;
            let tileSrcIdx = t * TILE_SIZE + tileIdx;
            var flags = 0u;
            if (tileIdx < TILE_SIZE && tileSrcIdx < N) { flags = particles[tileSrcIdx].flags; }
            // With Relativity, retired particles keep acting until the light from their world
            // line's end has passed: from their world line, through their death snapshot
            let retired = relOn && (flags & FLAG_RETIRED) != 0u && (flags & FLAG_ALIVE) == 0u;
            if (tileIdx >= TILE_SIZE) {
            } else if (retired) {
                let sp = particles[tileSrcIdx];
                tile[tileIdx].posX = sp.posX;
                tile[tileIdx].posY = sp.posY;
                tile[tileIdx].charge = sp.charge;
                tile[tileIdx].srcIdx = tileSrcIdx;
                tile[tileIdx].kind = SRC_RETIRED;
            } else if ((flags & FLAG_ALIVE) != 0u) {
                let sp = particles[tileSrcIdx];
                tile[tileIdx].posX = sp.posX;
                tile[tileIdx].posY = sp.posY;
                let sd = derived[tileSrcIdx];
                tile[tileIdx].velX = sd.velX;
                tile[tileIdx].velY = sd.velY;
                tile[tileIdx].wX = sp.velWX;
                tile[tileIdx].wY = sp.velWY;
                tile[tileIdx].angW = sp.angW;
                tile[tileIdx].mass = sp.mass;
                tile[tileIdx].charge = sp.charge;
                tile[tileIdx].angVel = sd.angVel;
                tile[tileIdx].magMoment = sd.magMoment;
                tile[tileIdx].angMomentum = sd.angMomentum;
                tile[tileIdx].radius = particleAux[tileSrcIdx].radius;
                tile[tileIdx].srcIdx = tileSrcIdx;
                tile[tileIdx].kind = select(SRC_NONE, SRC_ALIVE, sp.mass >= EPSILON);
            } else {
                tile[tileIdx].kind = SRC_NONE;
            }

            workgroupBarrier();

            // Each thread accumulates forces from all sources in this tile
            if (alive) {
                for (var j: u32 = lane; j < TILE_SIZE; j += LANES) {
                    let sIdx = t * TILE_SIZE + j;
                    if (sIdx >= N || sIdx == idx) { continue; }
                    let s = tile[j];
                    if (s.kind == SRC_NONE) { continue; }

                    var src: SourceData;
                    if (relOn) {
                        let hIdx = s.srcIdx * uniforms.maxParticles + idx;
                        // 0: none yet (a new slot, a grown table), and the search guesses
                        let hintIn = wlHints[hIdx];
                        var hint = select(hintIn, WL_NO_HINT, hintIn == 0u);
                        let alive = s.kind == SRC_ALIVE;
                        let ret = delayedStateHinted(
                            s.srcIdx, pPosX, pPosY, sdTime,
                            vec2(s.posX, s.posY), select(vec2(0.0), vec2(s.wX, s.wY), alive),
                            select(0.0, s.angW, alive), select(0.0, s.mass, alive), s.charge,
                            alive, isPeriodic, domW, domH, topo, uniforms.scaleA, &hint,
                        );
                        if (hint != hintIn) { wlHints[hIdx] = hint; }
                        if (!ret.valid) { continue; }
                        src = makeDelayedSource(ret, bhOn);
                    } else {
                        var d = vec2(s.posX - pPosX, s.posY - pPosY);
                        if (isPeriodic) { d = fullMinImage(pPosX, pPosY, s.posX, s.posY); }
                        src.rx = d.x;
                        src.ry = d.y;
                        src.velX = s.velX;
                        src.velY = s.velY;
                        src.accX = 0.0;
                        src.accY = 0.0;
                        src.mass = s.mass;
                        src.charge = s.charge;
                        src.angVel = s.angVel;
                        src.magMoment = s.magMoment;
                        src.angMomentum = s.angMomentum;
                        src.radius = s.radius;
                        src.delayed = false;
                    }

                    accumulatePairForce(
                        pVelX, pVelY,
                        pMass, pCharge, pAngVel,
                        pMagMom, pAngMom,
                        pRi5, pRadius,
                        src,
                        yukMu, yukCutoffSq,
                        gravOn, coulOn, magOn, gmOn,
                        onePNOn, yukawaOn, radOn,
                        bhOn, relOn,
                        &accum,
                    );
                }
            }

            workgroupBarrier();
        }

        // Add the lanes' sums, in lane order, a third of the accumulator per round
        var sums = accumToArray(accum);
        for (var round = 0u; round < 3u; round++) {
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
            let omegaSq = accum.tide / max(pMass, EPSILON);
            af.f5 = vec4(0.0, 0.0, 0.0, select(omegaSq, 0.0, omegaSq != omegaSq));
            af.torques = vec4(0.0, accum.frameDrag, accum.tidal, 0.0);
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

            allForces[idx] = af;
        }
    }
}
