// Fused Boris integrator: halfKick → rotation → halfKick in a single pass.
// Eliminates 2 extra compute passes + 4 redundant global memory loads/stores.
// Each thread processes its own particle with no cross-thread dependency.
//
// It also reduces the step's rate, the largest over bodies and over the substeps since the last readback of what
// each asks of the substep (config.js, Integrator): √(|a|/R) for its acceleration, its turn
// rate ω for a gyration, the local dynamical frequency for passes through a kernel's core, τω² for
// radiation reaction's damping, each over its allowance. Every
// force has been summed into totalForce by now, external and field forces included. A prescribed
// body is put back on its curve after the step, so it asks nothing.

@group(0) @binding(0) var<uniform> uniforms: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(2) var<storage, read_write> allForces: array<AllForces>;
@group(0) @binding(3) var<storage, read_write> stepRate: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> potentials: array<Potentials>;
// Yukawa's reaction under Relativity with Radiation: the inertia X its own field adds and the rest
// of the reaction's force (yukawa-react.wgsl)
@group(0) @binding(5) var<storage, read> yukState: array<YukState>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= uniforms.aliveCount) { return; }
    if ((particles[idx].flags & FLAG_ALIVE) == 0u) { return; }

    let m = particles[idx].mass;
    if (m < EPSILON) { return; }
    let invM = 1.0 / m;
    // Under Relativity with Yukawa and Radiation the body answers a force with its own field's
    // cloud, m + X, and the kick carries the rest of the reaction's force with the others (both
    // from the last reaction pass). Kicked with m alone, the body would drift a substep at a
    // velocity its momentum doesn't have, which dissipates ½Xm/(m+X)·|Δw|² a substep; an impulse
    // between the drift and the next kick breaks the leapfrog's cancellation of its energy error
    // over an orbit, leaving ½dt·F·f_R a unit of time (yukawa-react.wgsl books both shares).
    var inertia = m;
    var fReact = vec2(0.0);
    if (hasToggle0(RELATIVITY_BIT) && hasToggle0(YUKAWA_BIT) && hasToggle0(RADIATION_BIT)
        && (particles[idx].flags & FLAG_PRESCRIBED) == 0u) {
        let ys = yukState[idx];
        if (ys.X > 0.0) { inertia += ys.X; }
        if (all(ys.fR == ys.fR)) { fReact = ys.fR; }
    }
    let invI = 1.0 / inertia;
    // The kick's span, half the last substep and half this one (gpu-physics.js _dispatchSubstep)
    let dt = uniforms.kickDt;
    let halfDtOverM = dt * 0.5 * invI;

    // Load velocity once from global memory (saved: 2 extra struct loads)
    var wx = particles[idx].velWX;
    var wy = particles[idx].velWY;
    let w0 = vec2(wx, wy);

    // Load forces once (saved: 2 extra struct loads)
    let af = allForces[idx];
    let fx = af.totalForce.x + fReact.x;
    let fy = af.totalForce.y + fReact.y;

    // ── Step 1: Half-kick ──
    wx += fx * halfDtOverM;
    wy += fy * halfDtOverM;

    // ── Step 2: Boris rotation ──
    let hasMag = hasToggle0(MAGNETIC_BIT) || uniforms.extBz != 0.0;
    let hasGM = hasToggle0(GRAVITOMAG_BIT);
    let q = particles[idx].charge;
    let relOn = hasToggle0(RELATIVITY_BIT);
    // The turn rate ω = 2|t|/γ (the rotation is 2·atan(t·dt/γ)), with γ = |w|/|v|: G·S³/N in the
    // others' field (shared-metric.wgsl), √(1 + w²) in empty space
    var omega: f32 = 0.0;

    if (hasMag || hasGM) {
        let totalBz = af.bFields.x;
        let totalBgz = af.bFields.y;

        var t: f32 = 0.0;
        if (hasMag) { t += q * 0.5 * invI * totalBz; }
        if (hasGM) { t += 2.0 * totalBgz; }

        if (t != 0.0) {
            var gamma = 1.0;
            if (relOn) {
                let pot = potentials[idx];
                let sn = metricSN(pot.phi, pot.psi);
                gamma = metricGF(vec2(wx, wy), sn, potDressF(pot)) * sn.x * sn.x * sn.x / sn.y;
            }
            omega = 2.0 * abs(t) / gamma;
            t *= dt / gamma;
            let s = 2.0 * t / (1.0 + t * t);

            let wpx = wx + wy * t;
            let wpy = wy - wx * t;
            wx = wx + wpy * s;
            wy = wy - wpx * s;
        }
    }

    // ── Step 3: Second half-kick ──
    wx += fx * halfDtOverM;
    wy += fy * halfDtOverM;

    // NaN guard — single check covers all three stages
    if (wx != wx || wy != wy) { wx = 0.0; wy = 0.0; }
    // The kick's dw/dt, the next force's prediction of w (potentials.wgsl)
    if (dt > 0.0) { potentials[idx].accel = (vec2(wx, wy) - w0) / dt; }

    // Write velocity back once (saved: 2 extra struct stores)
    particles[idx].velWX = wx;
    particles[idx].velWY = wy;

    // The rate this body asks of the substep (positive floats order as their bits do)
    if ((particles[idx].flags & FLAG_PRESCRIBED) != 0u) { return; }
    // The length an acceleration is resolved over: the body's own radius, the kernel's half-width
    let accelOverSoft = sqrt(fx * fx + fy * fy) * invM / pow(m, 1.0 / 3.0);
    var rate = max(sqrt(accelOverSoft) * STEP_RATE_ACCEL, omega * STEP_RATE_TURN);
    // The local dynamical frequency, √(Σ|k|·g3/m): an orbit's ω far out, the core's oscillation
    // inside contact, where the force and so the acceleration term fall to zero at the centre
    rate = max(rate, sqrt(max(af.f5.w, 0.0)) * STEP_RATE_TIDE);
    if (hasToggle0(RADIATION_BIT) && q != 0.0) {
        let tau = 2.0 / 3.0 * q * q * invM;
        rate = max(rate, tau * max(omega * omega, accelOverSoft) * STEP_RATE_DAMP);
    }
    if (rate == rate && rate < 1e20) { atomicMax(&stepRate[0], bitcast<u32>(rate)); }
}
