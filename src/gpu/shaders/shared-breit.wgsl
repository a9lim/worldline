// ─── Scalar Breit ───
// Yukawa's O(v²) terms under Relativity, from the Lagrangian of massive scalar exchange with the
// scalar sourced by m/γ (Chen, Tu and Wang 2021, arXiv:2111.00211, eq. 59), on the compact kernel:
//   L = g m₁m₂[K_Y(1 − ½v₁² − ½v₂² + ½v₁·v₂) + ½ρK_Y′(n·v₁)(n·v₂)],   ρ = 1/K,
// its acceleration terms order-reduced with the two bodies' Yukawa accelerations. Returns the
// correction to d(γv)/dt on the observer; r is source − observer, kr the kernel there, vo and vs
// the two velocities, m and M the two masses. The order-reduced terms (H) are second order in
// the coupling, so quadratic in each source's mass: Mbar is the source's mass in them, M for a
// body and the mean body's for a tree node (near-tree.wgsl), whose Σ M_b² is then M·Mbar.

fn scalarBreit(r: vec2<f32>, rLen: f32, kr: vec3<f32>, vo: vec2<f32>, vs: vec2<f32>,
               m: f32, M: f32, Mbar: f32, yukMu: f32, coupling: f32) -> vec2<f32> {
    if (m <= EPSILON || M <= EPSILON) { return vec2(0.0); }
    let invRSq = rLen * kr.y;           // −K′
    let rho = 1.0 / kr.x;
    let muR = yukMu * rho;
    let expMuR = select(0.0, exp(-muR), muR < 80.0);
    let n = r / max(rLen, EPSILON);
    let a = dot(n, vo);
    let b = dot(n, vs);
    let alpha = 1.0 + muR;
    let beta = 0.5 * coupling * m * M * expMuR * invRSq;
    let D = alpha * alpha + alpha + 1.0;
    let mb = max(Mbar, EPSILON);
    let f0 = 2.0 * alpha * beta * (mb / M);
    let H = rho * f0 * (2.0 / m + (1.0 - alpha) / mb);
    return beta * (n * (-alpha * dot(vo, vo) - D * b * b + H) + 2.0 * alpha * ((a - b) * vo + b * vs));
}
