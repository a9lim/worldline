// ─── Scalar Field Common Utilities ───
// Shared by field-deposit, field-evolve, field-forces, field-selfgrav, field-excitation
// Grid and physics constants are provided by the generated wgslConstants block.

struct FieldUniforms {
    dt: f32,
    domainW: f32,
    domainH: f32,
    boundaryMode: u32,
    topologyMode: u32,
    // Higgs params: m_H, and the mass function's slope g and floor f (higgsMassOf); the time a
    // body's step rate looks ahead (applyHiggsForces), the readback's lag
    higgsMass: f32,
    higgsCoupling: f32,
    higgsMassFloor: f32,
    rateLookahead: f32,
    // Dilaton params
    dilatonMass: f32,
    dilatonCoupling: f32,
    // Toggle bits
    higgsEnabled: u32,
    dilatonEnabled: u32,
    coulombEnabled: u32,
    yukawaEnabled: u32,
    gravityEnabled: u32,      // gravity (enables field self-gravity + particle-field gravity)
    relativityEnabled: u32,
    blackHoleEnabled: u32,
    particleCount: u32,
    gravAccumulate: u32,    // packFieldSource adds to (1) or sets (0) the gravity FFT input
    currentFieldType: u32,  // 0=higgs, 1=dilaton (set before each field's dispatch)
    // Precomputed cell dimensions (avoids per-thread division)
    cellW: f32,
    cellH: f32,
    invCellWSq: f32,
    invCellHSq: f32,
    // Expansion (cosmology.js): the grid is comoving and the slab a·ℓ thick, so fields feel
    // Hubble friction 3Hφ̇, particle sources thin by 1/a, and the slab's field energy is a
    // times the grid's
    hubble: f32,
    scaleA: f32,
    invScaleA: f32,
    damping: u32,           // 0: no ether damping (misalignment and other free-field runs)
    // A Kibble–Zurek quench (GPUPhysics.setHiggsQuench): the Higgs mass term is ε·μ², ε ramped
    // from −1 through the transition; and a Langevin bath at temperature higgsNoise on the
    // Higgs damping, so slow quenches have fluctuations to grow from
    higgsQuench: f32,
    higgsNoise: f32,
    noiseSeed: u32,         // a fresh key per substep (counter-based draws, higgsLangevin)
    frictionFactor: f32,    // e^{−3H·dt/2}: hubbleFriction runs half a step either side of the KDK
};

// ─── PQS (Cubic B-Spline, Order 3) Weight Computation ───
// 4x4 stencil centered at floor(gx), floor(gy)
// Returns base grid index (ix, iy) and weights wx[4], wy[4]

struct PQSResult {
    ix: i32,
    iy: i32,
    wx: array<f32, 4>,
    wy: array<f32, 4>,
    dwx: array<f32, 4>,   // the weights' slopes along x and y, per cell (× 1/cellW, 1/cellH for
    dwy: array<f32, 4>,   // world units): Σ φ_I ∇w_I(x) is the gradient of the deposit's own stencil
};

// ─── The Higgs's mass function (docs/MODEL.md, Scalar fields) ───
// m(φ) = baseMass·[1 + g(s − 1)], s = √(φ² + f²)/√(1 + f²): |φ| with its tip rounded at the floor
// f, so baseMass in the vacuum |φ| = 1 with slope g/(1 + f²) there, and f·baseMass at φ = 0 (with
// g = 1). A hard floor was a kink, which a heavy body, whose own dip reaches it, crossed every
// substep, each crossing an O(dt) error in the energy, and a body sat there pumping it. Returns
// (m, dm/dφ).
fn higgsMassOf(bm: f32, phi: f32, g: f32, floor: f32) -> vec2<f32> {
    let k = inverseSqrt(1.0 + floor * floor);
    let r = sqrt(phi * phi + floor * floor);
    let ratio = 1.0 + g * (r * k - 1.0);
    if (ratio <= 1e-3) { return vec2(bm * 1e-3, 0.0); }   // g > 1 only
    return vec2(bm * ratio, g * bm * k * phi / r);
}

fn pqsWeights(x: f32, y: f32, invCellW: f32, invCellH: f32) -> PQSResult {
    var result: PQSResult;

    let gx = x * invCellW - 0.5;
    let gy = y * invCellH - 0.5;
    result.ix = i32(floor(gx));
    result.iy = i32(floor(gy));

    let dx = gx - f32(result.ix);
    let tx = 1.0 - dx;
    let dx2 = dx * dx;
    let dx3 = dx2 * dx;
    result.wx[0] = tx * tx * tx / 6.0;
    result.wx[1] = (4.0 - 6.0 * dx2 + 3.0 * dx3) / 6.0;
    result.wx[2] = (1.0 + 3.0 * dx + 3.0 * dx2 - 3.0 * dx3) / 6.0;
    result.wx[3] = dx3 / 6.0;
    result.dwx[0] = -0.5 * tx * tx;
    result.dwx[1] = -2.0 * dx + 1.5 * dx2;
    result.dwx[2] = 0.5 + dx - 1.5 * dx2;
    result.dwx[3] = 0.5 * dx2;

    let dy = gy - f32(result.iy);
    let ty = 1.0 - dy;
    let dy2 = dy * dy;
    let dy3 = dy2 * dy;
    result.wy[0] = ty * ty * ty / 6.0;
    result.wy[1] = (4.0 - 6.0 * dy2 + 3.0 * dy3) / 6.0;
    result.wy[2] = (1.0 + 3.0 * dy + 3.0 * dy2 - 3.0 * dy3) / 6.0;
    result.wy[3] = dy3 / 6.0;
    result.dwy[0] = -0.5 * ty * ty;
    result.dwy[1] = -2.0 * dy + 1.5 * dy2;
    result.dwy[2] = 0.5 + dy - 1.5 * dy2;
    result.dwy[3] = 0.5 * dy2;

    return result;
}

// ─── Boundary-Aware Grid Neighbor ───
// Returns grid index for (nx, ny) with wrapping. Returns -1 for Dirichlet boundary.
fn nbIndex(nx: i32, ny: i32, bcMode: u32, topoMode: u32) -> i32 {
    var cx = nx;
    var cy = ny;
    let G = i32(GRID);

    if (bcMode == BOUND_LOOP) {
        if (topoMode == TORUS) {
            if (cx < 0) { cx += G; } else if (cx >= G) { cx -= G; }
            if (cy < 0) { cy += G; } else if (cy >= G) { cy -= G; }
        } else if (topoMode == KLEIN) {
            if (cx < 0) { cx += G; } else if (cx >= G) { cx -= G; }
            if (cy < 0) { cy += G; cx = G - 1 - cx; }
            else if (cy >= G) { cy -= G; cx = G - 1 - cx; }
        } else { // RP2
            if (cx < 0) { cx += G; cy = G - 1 - cy; }
            else if (cx >= G) { cx -= G; cy = G - 1 - cy; }
            if (cy < 0) { cy += G; cx = G - 1 - cx; }
            else if (cy >= G) { cy -= G; cx = G - 1 - cx; }
        }
        return cy * G + cx;
    }

    if (bcMode == BOUND_BOUNCE) {
        // Neumann: clamp
        cx = clamp(cx, 0, G - 1);
        cy = clamp(cy, 0, G - 1);
        return cy * G + cx;
    }

    // Despawn: Dirichlet
    if (cx < 0 || cx >= G || cy < 0 || cy >= G) { return -1; }
    return cy * G + cx;
}

// Check if stencil [ix-1..ix+2] x [iy-1..iy+2] is fully inside grid
fn isInterior(ix: i32, iy: i32) -> bool {
    return ix >= 1 && ix + 2 < i32(GRID) && iy >= 1 && iy + 2 < i32(GRID);
}
