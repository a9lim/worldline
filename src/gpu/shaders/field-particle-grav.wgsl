// ─── The fields' pull on the bodies ───
// The bodies' share of the grid's energy Σ h·dA (field-gravity.wgsl) is Σ σ·Φ·dA, Φ their rest
// mass's potential, so a body's force is −m∇Φ_F with Φ_F = G * σ, through the derivative of the
// deposit's own stencil, Σ Φ_F,I ∇w_I(x): the discrete energy's gradient, as the Higgs's force is.
// Φ_F at the body is that energy's ∂/∂m, so under the Higgs it joins the pairs' Σ∂V/∂m in
// torques.y, before applyHiggsForces reads it (field-forces.wgsl). Φ_F is the last field step's.

// Struct definitions (ParticleState, AllForces) provided by shared-structs.wgsl.

@group(0) @binding(0) var<uniform> uniforms: FieldUniforms;
@group(0) @binding(1) var<storage, read> particles: array<ParticleState>;
@group(0) @binding(2) var<storage, read_write> allForces: array<AllForces>;
@group(0) @binding(3) var<storage, read> phiF: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= uniforms.particleCount) { return; }
    let p = particles[idx];
    if ((p.flags & FLAG_ALIVE) == 0u) { return; }
    if (p.mass < EPSILON) { return; }
    let cellW = uniforms.cellW;
    let cellH = uniforms.cellH;
    if (cellW < EPSILON || cellH < EPSILON) { return; }

    let pqs = pqsWeights(p.posX, p.posY, 1.0 / cellW, 1.0 / cellH);
    let interior = isInterior(pqs.ix, pqs.iy);
    var acc = vec3<f32>(0.0);
    for (var jy = 0u; jy < 4u; jy++) {
        for (var jx = 0u; jx < 4u; jx++) {
            var v: f32;
            if (interior) {
                v = phiF[u32(pqs.iy + i32(jy) - 1) * GRID + u32(pqs.ix + i32(jx) - 1)];
            } else {
                // Off the grid (an open boundary) the fields' potential is the far field's, 0
                let c = nbIndex(pqs.ix + i32(jx) - 1, pqs.iy + i32(jy) - 1,
                                uniforms.boundaryMode, uniforms.topologyMode);
                v = select(0.0, phiF[max(c, 0)], c >= 0);
            }
            acc += v * vec3(pqs.wx[jx] * pqs.wy[jy], pqs.dwx[jx] * pqs.wy[jy], pqs.wx[jx] * pqs.dwy[jy]);
        }
    }
    let force = -p.mass * vec2(acc.y / cellW, acc.z / cellH);
    if (force.x != force.x || force.y != force.y) { return; }

    var af = allForces[idx];
    af.f0.x += force.x;
    af.f0.y += force.y;
    af.totalForce += force;
    if (uniforms.higgsEnabled != 0u || uniforms.dilatonEnabled != 0u) { af.torques.y += acc.x; }
    allForces[idx] = af;
}
