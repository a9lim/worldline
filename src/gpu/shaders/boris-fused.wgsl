// Fused Boris integrator: halfKick → rotation → halfKick in a single pass.
// Eliminates 2 extra compute passes + 4 redundant global memory loads/stores.
// Each thread processes its own particle with no cross-thread dependency.
//
// It also reduces the step's rate, the largest over bodies and over the substeps since the last readback of what
// each asks of the substep (config.js, Integrator): √(|a|/ε) for its acceleration, its turn
// rate ω for a gyration, τω² for radiation reaction's damping, each over its allowance. Every
// force has been summed into totalForce by now, external and field forces included. A prescribed
// body is put back on its curve after the step, so it asks nothing.

@group(0) @binding(0) var<uniform> uniforms: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(2) var<storage, read_write> allForces: array<AllForces>;
@group(0) @binding(3) var<storage, read_write> stepRate: array<atomic<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= uniforms.aliveCount) { return; }
    if ((particles[idx].flags & FLAG_ALIVE) == 0u) { return; }

    let m = particles[idx].mass;
    if (m < EPSILON) { return; }
    let invM = 1.0 / m;
    let dt = uniforms.dt;
    let halfDtOverM = dt * 0.5 * invM;

    // Load velocity once from global memory (saved: 2 extra struct loads)
    var wx = particles[idx].velWX;
    var wy = particles[idx].velWY;

    // Load forces once (saved: 2 extra struct loads)
    let af = allForces[idx];
    let fx = af.totalForce.x;
    let fy = af.totalForce.y;

    // ── Step 1: Half-kick ──
    wx += fx * halfDtOverM;
    wy += fy * halfDtOverM;

    // ── Step 2: Boris rotation ──
    let hasMag = hasToggle0(MAGNETIC_BIT) || uniforms.extBz != 0.0;
    let hasGM = hasToggle0(GRAVITOMAG_BIT);
    let q = particles[idx].charge;
    let relOn = hasToggle0(RELATIVITY_BIT);
    // The turn rate ω = 2|t|/γ (the rotation is 2·atan(t·dt/γ))
    var omega: f32 = 0.0;

    if (hasMag || hasGM) {
        let totalBz = af.bFields.x;
        let totalBgz = af.bFields.y;

        var t: f32 = 0.0;
        if (hasMag) { t += q * 0.5 * invM * totalBz; }
        if (hasGM) { t += 2.0 * totalBgz; }

        if (t != 0.0) {
            let gamma = select(1.0, sqrt(1.0 + wx * wx + wy * wy), relOn);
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

    // Write velocity back once (saved: 2 extra struct stores)
    particles[idx].velWX = wx;
    particles[idx].velWY = wy;

    // The rate this body asks of the substep (positive floats order as their bits do)
    if ((particles[idx].flags & FLAG_PRESCRIBED) != 0u) { return; }
    let accelOverSoft = sqrt(fx * fx + fy * fy) * invM / uniforms.softening;
    var rate = max(sqrt(accelOverSoft) * STEP_RATE_ACCEL, omega * STEP_RATE_TURN);
    if (hasToggle0(RADIATION_BIT) && q != 0.0) {
        let tau = 2.0 / 3.0 * q * q * invM;
        rate = max(rate, tau * max(omega * omega, accelOverSoft) * STEP_RATE_DAMP);
    }
    if (rate == rate && rate < 1e20) { atomicMax(&stepRate[0], bitcast<u32>(rate)); }
}
