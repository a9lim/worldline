// ─── Proper-Time Clocks ───
// After the drift, a body a thread. Advances, per particle (clocks[i]):
//   x  τ, proper time
//   y  the clock ring's phase, τ mod CLOCK_PERIOD (kept separately so f32 stays exact)
//   z  θ, the spoke's orientation in the body's rest frame, in [−π, π)
//   w  dτ/dt, the lapse
//
// With Relativity dτ/dt = √(A − Bv²) = N/(S·G) in the others' field (shared-metric.wgsl), at
// the drift's midpoint as the drift reads it: exact for a free body, for a static clock near
// one Reissner–Nordström mass and on its circular orbits (√(1 − 3M/R) for Schwarzschild), and
// the 1PN lapse of many bodies. Without it, 1.
//
// θ turns with the body (ω_rest per unit τ; Ω_H for a black hole) and precesses per unit
// lab time, with Relativity on, by
//   Thomas      (γ²/(γ+1))·(a × v), a from non-gravitational forces only
//   geodetic    (3/2)·∇Φ × v       (gravity; already holds the Thomas-like half)
//   Lense–Thirring  Σ −J_j/r³      (gravitomagnetic, equatorial; potentials.wgsl sums it)
// Feeding gravity into the Thomas term would give free fall a precession it does not
// have, and a geodetic orbit would come out at 1 instead of 3/2.

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> particles: array<ParticleState>;
@group(0) @binding(2) var<storage, read> derived: array<ParticleDerived>;
@group(0) @binding(3) var<storage, read> allForces: array<AllForces>;
@group(0) @binding(4) var<storage, read_write> clocks: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> potentials: array<Potentials>;

fn cross2(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

@compute @workgroup_size(64)
fn advanceClocks(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= u.aliveCount) { return; }
    let p = particles[i];
    // A prescribed body's clock is its curve's (prescribed.wgsl)
    if ((p.flags & (FLAG_ALIVE | FLAG_PRESCRIBED)) != FLAG_ALIVE) { return; }
    let relOn = (u.toggles0 & RELATIVITY_BIT) != 0u;
    let gravOn = (u.toggles0 & GRAVITY_BIT) != 0u;
    let bhOn = (u.toggles0 & BLACK_HOLE_BIT) != 0u;

    let dt = u.dt;
    let d = derived[i];
    let v = vec2<f32>(d.velX, d.velY);

    var lapse = 1.0;
    var precession = 0.0;
    if (relOn) {
        let pot = potentials[i];
        let w = vec2<f32>(p.velWX, p.velWY);
        // √(A − Bv²) at the drift's midpoint, at the velocity the drift took (derived.vel)
        lapse = lapseAt(v, metricSN(pot.phiMid, pot.psiMid));

        let m = max(p.mass, EPSILON);
        let gamma = gammaFromW(w);
        let af = allForces[i];
        let extG = vec2<f32>(u.extGx, u.extGy);

        // Thomas: lab acceleration from everything but gravity (Newton, its post-Newtonian part,
        // the spins' gravitomagnetism, external gravity), plus the magnetic Lorentz force the
        // Boris rotation applies.
        // After the drift f1.zw also holds Boris's display gravitomagnetic Lorentz force, which
        // totalForce lacks, so subtracting f1.zw takes it out once too often; add it back.
        var fNG = af.totalForce - af.f0.xy - af.f1.zw - af.f2.xy - m * extG;
        if ((u.toggles0 & MAGNETIC_BIT) != 0u || u.extBz != 0.0) {
            fNG += p.charge * af.bFields.x * vec2<f32>(v.y, -v.x);
        }
        if ((u.toggles0 & GRAVITOMAG_BIT) != 0u) {
            fNG += 4.0 * m * af.bFields.y * vec2<f32>(v.y, -v.x);
        }
        let aNG = (fNG - v * dot(v, fNG)) / (gamma * m);
        precession += gamma * gamma / (gamma + 1.0) * cross2(aNG, v);

        if (gravOn) {
            let g = af.f0.xy / m + extG;     // ∇Φ = −g
            precession -= 1.5 * cross2(g, v);
            precession += pot.lenseThirring;
        }
    }

    // The body's own rotation rate: ω in its rest frame, or the horizon's Ω_H
    var omega = d.angVel;
    if (bhOn) {
        let M = p.mass;
        let a = abs(d.angMomentum) / max(M, EPSILON);   // a = J/M
        let disc = M * M - a * a - p.charge * p.charge;
        let rPlus = select(M, M + sqrt(max(0.0, disc)), disc >= 0.0);
        omega = sign(p.angW) * a / max(rPlus * rPlus + a * a, EPSILON);
    }

    let dTau = lapse * dt;
    var c = clocks[i];
    c.x += dTau;
    c.y += dTau;
    c.y -= CLOCK_PERIOD * floor(c.y / CLOCK_PERIOD);
    let theta = c.z + omega * dTau + precession * dt;
    c.z = theta - TWO_PI * floor((theta + PI) / TWO_PI);
    c.w = lapse;
    clocks[i] = c;
}
