// ─── Yukawa's delayed field: each body's own reaction, and its partners' fields ───
// Under Relativity with Yukawa and Radiation, once a substep, after the prescribed bodies are back
// on their curves and before the world lines record (DERIVATIONS §12). The bodies keep H's forces;
// these passes add what the linear delayed field does beyond them, and its work is what the pions
// carry.
//
//   yukawaCross — each body's share of its partners' delayed fields. The nearest YUK_FULL within
//                 2/μ act by their full fields less the near zone H holds (partnerField),
//                     F = −(m/γ)∇(WΔϕ) − d(m WΔϕ w)/dt,
//                 the light cone from the partner's world line and the tail from its ring, so a
//                 pair's emission keeps the quadrupole's coherence; the momentum term differences
//                 each partner's WΔϕ against this body's memory of it (YukState.pid, pphi), so a
//                 partner that enters or leaves gives no impulse. The rest, and the share of the
//                 weight W that contact takes, act at dipole order, g m Σ_b w(R) ρ_b from the vectors
//                 ρ the last substep left: ρ_b = m_b ΔK⊛z_b, the field's kernel less its near zone,
//                 so for an isolated system, whose Σ m z moves uniformly, the partners' forces
//                 cancel each body's own dipole-order reaction at every instant. w(R) is 1 out to
//                 1/μ and falls to 0 at 2/μ, since a distant pair's interference averages away.
//   yukawaReact — each body's own reaction,
//                     F_own = F_local − (m/γ)∇ϕ_R − d[X w]/dt,   X = m(ϕ_R − ½ g m μ),
//                 with F_local the massless scalar's reduced-order local term, ϕ_R the own field's
//                 tail over the body's coarse history, and X the cloud's inertia beyond the
//                 renormalized mass, taken implicitly (explicit differencing runs away past
//                 m ≈ 2/(g μ)); then the partners' force, the ring's new sample, and ρ.
//
// The cloud's inertia X answers every change of the body's momentum, and the reaction's force
// rides in the next kick with the others: boris-fused.wgsl kicks a free body with m + X and adds
// f_R (YukState.fR), so the drift moves the body at its momentum's velocity. This pass books the
// kick's share at the kick's midpoint, the cloud's X Δw·v and f_R's work; what else changed the
// momentum since the last pass (a contact, an absorbed quantum) takes the inertia here,
// implicitly. Taken after the drift, the inertia dissipated ½Xm/(m + X)|Δw|² a substep; applied
// after the drift, f_R broke the leapfrog's cancellation of its energy error over an orbit.
// Velocities that book work are the drift's, ∂H/∂p, and a bound pair's energy with its pions
// closes to the step's first order, 0.2% of what it radiates at 1/32.
//
// The local term and the tail read one trajectory, the flat one the drift moves the body along, so
// the driven acceleration is the flat dw/dt the kick gave (drivenFlat), Boris's turn included, and
// a prescribed body's its curve's (prescribed.wgsl). Under Relativity the force moves the canonical
// momentum, and the dressing sets the drift's velocity apart from it: F/m read a pair's acceleration
// 15% short at Y ≈ 0.1, and the local term then failed to cancel the tail below the gap, halving the
// pair's own rate. Reading the kick keeps the acceleration smooth where a difference of stored
// velocities would put rounding of ulp(w)/dt² into the jerk, and keeps out what the kick didn't do
// (a contact, an absorbed quantum, a seam's mirror).
//
// The tail's sums are each less the same sum over uniform motion at the present velocity, whose
// tail is known (ϕ_R = g m μ, ∇ϕ_R = 0, DERIVATIONS §12): so uniform motion feels nothing, and the
// light cone's boundary terms and the trapezoid's endpoint error cancel between the two. Each
// sample's separation from the present enters only as r = Δx − vτ, summed from the ring's
// displacements, which integrate the body's own drift velocity (the one each drift moves it by):
// recorded positions would carry the drift's f32 rounding, a few 10⁻⁵ of velocity off w at a
// coordinate of 30, which the subtraction would read as a force. The past before the ring's
// oldest sample is taken as uniform motion, so a body born or merged has a fresh history and no
// transient. The sums run 256 samples, the ring's depth, tapered to zero over the older half; a
// partner's tail runs the same 256, since its truncation cancels the own tails' only there.
//
// The work: a free body's reaction takes its energy into its pion accumulator, booked at the
// midpoint of each change, so the pending energy is what the bodies' energy lost. A prescribed
// body's reaction leaves its curve alone and its agent pays (YukState.agent, prescribed.wgsl).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleState>;
@group(0) @binding(2) var<storage, read> potentials: array<Potentials>;
@group(0) @binding(3) var<storage, read> wlMeta: array<u32>;
// t, the displacement since the sample before (on the cover, world-line clock), m√(1 − v²)
@group(0) @binding(4) var<storage, read_write> yukRing: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> yukState: array<YukState>;
@group(0) @binding(6) var<storage, read_write> radState: array<RadiationState>;
@group(0) @binding(7) var<storage, read> allForces: array<AllForces>;
// The world lines (shared-worldline.wgsl reads them): the partners' light cones
@group(0) @binding(8) var<storage, read> wlData: array<f32>;

const YS_HAS_W: u32 = 0x10000u;
const YS_HAS_WDOT: u32 = 0x20000u;
const YS_HAS_X: u32 = 0x40000u;
const YS_HAS_AW: u32 = 0x80000u;
const YS_HEAD: u32 = 0xFFFFu;

// ─── Bessel functions (Numerical Recipes' rational and asymptotic forms, checked in f32 against
// SciPy to 1.3e-6 for J₀ and 2.5e-6 for J₁; the ratios below to 3e-7 and 3e-8) ───

fn besJ0(x: f32) -> f32 {
    if (x < 8.0) {
        let y = x * x;
        let n = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * -184.9052456))));
        let d = 57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
        return n / d;
    }
    let z = 8.0 / x;
    let y = z * z;
    let xx = x - 0.785398164;
    let p = 1.0 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
    let q = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
    return sqrt(0.636619772 / x) * (cos(xx) * p - z * sin(xx) * q);
}

fn besJ1(x: f32) -> f32 {
    if (x < 8.0) {
        let y = x * x;
        let n = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * -30.16036606)))));
        let d = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))));
        return n / d;
    }
    let z = 8.0 / x;
    let y = z * z;
    let xx = x - 2.356194491;
    let p = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * -0.240337019e-6)));
    let q = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
    return sqrt(0.636619772 / x) * (cos(xx) * p - z * sin(xx) * q);
}

/** J₁(x)/x for x ≥ 0: its power series below 4, where the ratio loses nothing. */
fn j1x(x: f32) -> f32 {
    if (x < 4.0) {
        let q = 0.25 * x * x;
        return 0.5 + q * (-0.25 + q * (0.041666666666666664 + q * (-0.003472222222222222
            + q * (0.00017361111111111112 + q * (-5.787037037037037e-06 + q * (1.3778659611992944e-07
            + q * (-2.460474930713026e-09 + q * 3.417326292656981e-11)))))));
    }
    return besJ1(x) / x;
}

/** J₂(x)/x² for x ≥ 0: the series below 4, where 2J₁/x − J₀ cancels. */
fn j2x2(x: f32) -> f32 {
    if (x < 4.0) {
        let q = 0.25 * x * x;
        return 0.125 + q * (-0.041666666666666664 + q * (0.005208333333333333 + q * (-0.00034722222222222224
            + q * (1.4467592592592593e-05 + q * (-4.133597883597884e-07 + q * (8.61166225749559e-09
            + q * (-1.3669305170627923e-10 + q * 1.7086631463284903e-12)))))));
    }
    return (2.0 * besJ1(x) / x - besJ0(x)) / (x * x);
}

/** 1 to half the span, then a raised cosine to 0 at the span: a history's end without its ringing. */
fn ringTaper(age: f32, span: f32) -> f32 {
    let x = clamp((age - 0.5 * span) / (0.5 * span), 0.0, 1.0);
    return 0.5 * (1.0 + cos(PI * x));
}

// ─── The partners ───

/**
 * The full fields' share of a partner's weight against separation, and its slope in R: 1 where H's
 * pair kernel is the point form (R ≥ h, h = r_a + r_b, pair-force.wgsl's support) and 0 from h/2
 * in, a smoothstep between.
 */
fn contactShare(R: f32, h: f32) -> vec2<f32> {
    if (h <= 0.0) { return vec2(1.0, 0.0); }
    let s = clamp((R - 0.5 * h) / (0.5 * h), 0.0, 1.0);
    return vec2(s * s * (3.0 - 2.0 * s), 12.0 * s * (1.0 - s) / h);
}

/**
 * A free body's flat dw/dt over the kick's span, on its cover, as the drift's velocity reads the
 * kick: what H drove (xy) and the reaction's share (zw). Under Relativity the kick acts on the
 * canonical momentum, and the drift's velocity is a map of it (driftVelocity) whose dressing, drift
 * share and metric move with the partners, so F/m isn't the flat acceleration: 15% short for a
 * pair at m = 0.5, 3 apart, where the dressing is Y ≈ 0.1. So the momentum after the last pass
 * (YukState.wSEnd) takes the kick (potentials.accel), the reaction's share comes out exactly as the
 * kick put it in, and both map at this substep's potentials against the flat w the last pass left
 * (YukState.wFlat). What else moved the momentum (a contact, an absorbed quantum) isn't in the
 * kick, and uniform motion reads exactly zero. Only with YS_HAS_W (a pass before this one).
 */
fn drivenFlat(j: u32, A: vec2<f32>, m: f32, xK: f32) -> vec4<f32> {
    let st = yukState[j];
    let pot = potentials[j];
    let a = u.scaleA;
    let wAll = st.wSEnd / a + A * pot.accel * u.kickDt;
    var fR = vec2(0.0);
    if ((st.head & YS_HAS_X) != 0u && all(st.fR == st.fR)) { fR = A * st.fR; }
    let wH = wAll - fR * u.kickDt / (m + xK);
    let flatAll = A * flatW(driftVelocity(A * wAll, pot));
    let flatH = A * flatW(driftVelocity(A * wH, pot));
    return vec4((flatH - st.wFlat) / u.kickDt, (flatAll - flatH) / u.kickDt);
}

/**
 * Slot j at this pass's time, on its cover: its flat proper velocity and dw/dt now, the drift's
 * velocity the ring's displacements take, and the reaction's share of dw/dt. A free body's drift is
 * half a substep behind its position and its driven acceleration a whole one (the force was taken
 * at the substep's start); both are carried to now from the kick's flat reading of them
 * (drivenFlat), what H drove extrapolated from this substep and the last and the reaction's share
 * added as it stands. A prescribed body's are its curve's, exact.
 */
struct Present {
    w: vec2<f32>,
    aw: vec2<f32>,
    aR: vec2<f32>,
    vDrift: vec2<f32>,
    A: vec2<f32>,
    prescribed: bool,
};

fn presentOf(j: u32, p: ParticleState) -> Present {
    var r: Present;
    let bits = wlMeta[j * WL_META_STRIDE + 4u];
    r.A = vec2(select(1.0, -1.0, (bits & 1u) != 0u), select(1.0, -1.0, (bits & 2u) != 0u));
    r.prescribed = (p.flags & FLAG_PRESCRIBED) != 0u;
    let wS = vec2(p.velWX, p.velWY);
    let m = max(p.mass, EPSILON);
    r.aR = vec2(0.0);
    if (r.prescribed) {
        r.w = r.A * wS;
        r.vDrift = r.w / sqrt(1.0 + dot(r.w, r.w));
        // prescribed.wgsl writes the curve's m·(dw/dt)/a into the force
        r.aw = r.A * allForces[j].totalForce * u.scaleA / m;
        return r;
    }
    let wD = r.A * flatW(driftVelocity(wS, potentials[j]));
    r.vDrift = wD / sqrt(1.0 + dot(wD, wD));
    r.w = wD;
    r.aw = vec2(0.0);
    let head = yukState[j].head;
    if ((head & YS_HAS_W) != 0u) {
        let xK = select(0.0, yukState[j].X, (head & YS_HAS_X) != 0u);
        let dv = drivenFlat(j, r.A, m, xK);
        let aH = dv.xy;
        r.aR = dv.zw;
        var slope = vec2(0.0);
        if ((head & YS_HAS_AW) != 0u) { slope = aH - yukState[j].awPass; }
        r.aw = aH + slope + r.aR;
        r.w = wD + 0.5 * u.dt * (aH + 0.75 * slope + r.aR);
    }
    return r;
}

struct PartnerField {
    phi: f32,
    grad: vec2<f32>,
    phiR: f32,         // the share of phi from the reaction's part of j's acceleration (see yukawaCross)
    valid: bool,
};

/**
 * Source j's delayed field at the observer at xo, less the near zone H already holds:
 *     Δϕ = (LC − LC_U) + (ϕ_B − ϕ_near) + g μ (T − T_U),
 * the light cone's part at j's delayed point on its world line less uniform motion's, the boosted
 * Yukawa of uniform motion at j's present velocity less the near zone at its present velocity and
 * acceleration, and the tail over j's ring less uniform motion's, each sum from its own cone
 * (DERIVATIONS §12, As built). D = xo − x_j to the nearest image, L carries j's cover onto the
 * observer's orientation, mu is the pair's. Invalid where j's recorded past doesn't reach the
 * cone: its light hasn't arrived, or its history starts after the cone (a birth or a merge).
 */
fn partnerField(j: u32, xo: vec2<f32>, D: vec2<f32>, L: vec2<f32>, mu: f32) -> PartnerField {
    var out: PartnerField;
    out.valid = false;
    let count = yukState[j].count;
    if (count == 0u) { return out; }
    let p = particles[j];
    let m = p.mass;
    let pr = presentOf(j, p);
    let g = u.yukawaCoupling;
    let a = u.scaleA;
    let T = u.simTime;
    let head = yukState[j].head & YS_HEAD;
    let base = j * YUK_LEN;

    // The light cone, on the world line through j's present
    let ds = delayedState(j, xo.x, xo.y, T, vec2(p.posX, p.posY), pr.A * pr.w, p.angW, m, p.charge,
                          true, u.boundaryMode == BOUND_LOOP, u.domainW, u.domainH, u.topologyMode, a);
    if (!ds.valid) { return out; }
    let Rv = -ds.rel;
    let R = max(length(Rv), EPSILON);
    if (count < YUK_LEN && T - R / a <= yukRing[base + (head + YUK_LEN - count) % YUK_LEN].x) { return out; }
    let nR = Rv / R;
    let vr = ds.vel;
    let ar = ds.acc;
    let fr = sqrt(max(1.0 - dot(vr, vr), 1e-12));
    let kap = 1.0 - dot(nR, vr);
    let kR = kap * R;
    let lc = -g * ds.mass * fr / kR;
    let lcGrad = -g * ds.mass * (dot(vr, ar) * nR / (kap * fr * kR)
        - fr * (nR * (1.0 - dot(vr, vr) + dot(Rv, ar)) / kap - vr) / (kR * kR));

    // Uniform motion at j's present velocity, in the observer's orientation
    let wRef = L * pr.w;
    let gRef = sqrt(1.0 + dot(wRef, wRef));
    let vRef = wRef / gRef;
    let awRef = L * pr.aw;
    let aRef = (awRef - vRef * dot(vRef, awRef)) / gRef;
    let awR = L * pr.aR;
    let aR = (awR - vRef * dot(vRef, awR)) / gRef;
    let v2 = dot(vRef, vRef);
    let iv = 1.0 - v2;
    let DD = dot(D, D);
    let q = dot(D, vRef);
    let tauU = (q + sqrt(q * q + iv * DD)) / iv;
    let RvU = D + vRef * tauU;
    let nU = RvU / tauU;
    let kU = 1.0 - dot(nU, vRef);
    let fU = sqrt(iv);
    let kRU = kU * tauU;
    let lcU = -g * m * fU / kRU;
    let lcUGrad = g * m * fU * (nU * iv / kU - vRef) / (kRU * kRU);
    let rp = sqrt(DD + q * q / iv);
    let eB = exp(-mu * rp);
    let phiB = -g * m * eB / rp;
    let phiBGrad = g * m * eB * (1.0 + mu * rp) / (rp * rp * rp) * (D + (q / iv) * vRef);
    // The near zone H holds, −g m[√(1 − v²)e^{−μr}/r − ∂t²(e^{−μr}/(2μ))], with the acceleration
    let r = sqrt(DD);
    let n = D / r;
    let eN = exp(-mu * r);
    let pa = dot(D, aRef);
    let r2 = r * r;
    let r3 = r2 * r;
    let P = -fU / r + 0.5 * mu * q * q / r2 - 0.5 * v2 / r + 0.5 * q * q / r3 + 0.5 * pa / r;
    let dP = fU * n / r2 + mu * (q * vRef / r2 - q * q * n / r3) + 0.5 * v2 * n / r2
        + q * vRef / r3 - 1.5 * q * q * n / (r2 * r2) + 0.5 * (aRef / r - pa * n / r2);
    let phiN = g * m * eN * P;
    let phiNGrad = g * m * eN * (dP - mu * P * n);

    // The tail over j's ring, as j's own pass reconstructs it (yukawaReact): the displacement from
    // each sample to now, on j's cover and comoving, then in the observer's orientation
    let span = a * f32(YUK_LEN);
    let mu3 = mu * mu * mu;
    let sU = m / gRef;
    let t0 = yukRing[base + (head + YUK_LEN - 1u) % YUK_LEN].x;
    var Qj = yukState[j].Q;
    if ((yukState[j].head & YS_HAS_W) != 0u) {
        let tPrev = T - u.dt / a;
        let tTurn = select(tPrev, tPrev + 0.5 * u.dt / a, pr.prescribed);
        Qj += (pr.vDrift - yukState[j].uPass) * (tTurn - t0);
    }
    var vOld = pr.vDrift;
    if (count >= 2u) {
        let o1 = yukRing[base + (head + YUK_LEN - count + 1u) % YUK_LEN];
        let o0 = yukRing[base + (head + YUK_LEN - count) % YUK_LEN];
        vOld = o1.yz / max(o1.x - o0.x, EPSILON);
    }
    var ageC = T - t0;
    var dC = pr.vDrift * ageC - Qj;
    // Each integral opens at its cone, where σ = 0: s F(0) = s μ/2, −2F′(0) = μ³/8
    let tpR = ringTaper(R, span);
    let tpU = ringTaper(tauU, span);
    let sR = ds.mass * fr;
    var prevA = R;
    var fA0 = tpR * 0.5 * mu * sR;
    var gA0 = tpR * 0.125 * mu3 * sR * Rv;
    var prevU = tauU;
    var fU0 = tpU * 0.5 * mu * sU;
    var gU0 = tpU * 0.125 * mu3 * sU * RvU;
    var sumPhi = 0.0;
    var sumGrad = vec2(0.0);
    var sK = 0.0;
    for (var k = 0u; k < YUK_LEN; k++) {
        if (k < count) {
            let smp = yukRing[base + (head + YUK_LEN - 1u - k) % YUK_LEN];
            sK = smp.w;
            if (k > 0u) {
                let newer = yukRing[base + (head + YUK_LEN - k) % YUK_LEN];
                ageC += newer.x - smp.x;
                dC += newer.yz;
            }
        } else {
            ageC += 1.0;
            dC += vOld;
        }
        let tau = a * ageC;
        // the sample's offset from the reference line, and both integrands' σ² from the line's
        let dev = a * (L * dC) - vRef * tau;
        let DlU = D + vRef * tau;
        let sig2U = tau * tau * iv - 2.0 * tau * q - DD;
        let sig2 = sig2U - dot(2.0 * DlU + dev, dev);
        let tp = ringTaper(tau, span);
        if (tau > prevA) {
            let xs = mu * sqrt(max(sig2, 0.0));
            let fA = tp * mu * sK * j1x(xs);
            let gA = tp * mu3 * sK * j2x2(xs) * (DlU + dev);
            let hw = 0.5 * (tau - prevA);
            sumPhi += hw * (fA0 + fA);
            sumGrad += hw * (gA0 + gA);
            prevA = tau;
            fA0 = fA;
            gA0 = gA;
        }
        if (tau > prevU) {
            let xu = mu * sqrt(max(sig2U, 0.0));
            let fUk = tp * mu * sU * j1x(xu);
            let gUk = tp * mu3 * sU * j2x2(xu) * DlU;
            let hw = 0.5 * (tau - prevU);
            sumPhi -= hw * (fU0 + fUk);
            sumGrad -= hw * (gU0 + gUk);
            prevU = tau;
            fU0 = fUk;
            gU0 = gUk;
        }
    }
    // The cones' ends move with the observer: −s F(0) ∇τ, ∇τ = n/κ
    let tailGrad = sumGrad - tpR * 0.5 * mu * sR * nR / kap + tpU * 0.5 * mu * sU * nU / kU;

    out.phi = (lc - lcU) + (phiB - phiN) + g * mu * sumPhi;
    out.phiR = -0.5 * g * m * eN * dot(D, aR) / r;
    out.grad = (lcGrad - lcUGrad) + (phiBGrad - phiNGrad) + g * mu * tailGrad;
    out.valid = out.phi == out.phi && all(out.grad == out.grad);
    return out;
}

var<workgroup> tile: array<vec4<f32>, 64>;   // x, y, ρ
var<workgroup> tileOk: array<u32, 64>;       // a partner the full field can take

@compute @workgroup_size(64)
fn yukawaCross(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
    let i = gid.x;
    let n = u.aliveCount;
    var pos = vec2(0.0);
    var m = 0.0;
    var on = false;
    if (i < n) {
        let p = particles[i];
        on = (p.flags & FLAG_ALIVE) != 0u && p.mass > EPSILON;
        pos = vec2(p.posX, p.posY);
        m = p.mass;
    }
    let r1 = 1.0 / max(u.yukawaMu, EPSILON);
    let wraps = u.boundaryMode == BOUND_LOOP;
    // The nearest YUK_FULL partners within 2/μ, nearest first
    var selR2: array<f32, YUK_FULL>;
    var selIdx: array<u32, YUK_FULL>;
    var selD: array<vec4<f32>, YUK_FULL>;
    for (var k = 0u; k < YUK_FULL; k++) {
        selR2[k] = 4.0 * r1 * r1;
        selIdx[k] = 0xFFFFFFFFu;
    }
    var f = vec2(0.0);
    for (var t0 = 0u; t0 < n; t0 += 64u) {
        let j = t0 + lid;
        var e = vec4(0.0);
        var ok = 0u;
        if (j < n) {
            let q = particles[j];
            let live = (q.flags & FLAG_ALIVE) != 0u && yukState[j].gen == wlMeta[j * WL_META_STRIDE + 3u];
            e = vec4(q.posX, q.posY, select(vec2(0.0), yukState[j].rho, live));
            ok = select(0u, 1u, live && q.mass > EPSILON);
        }
        tile[lid] = e;
        tileOk[lid] = ok;
        workgroupBarrier();
        if (on) {
            let kmax = min(64u, n - t0);
            for (var k = 0u; k < kmax; k++) {
                if (t0 + k == i) { continue; }
                let s = tile[k];
                var d = vec4(s.xy - pos, 1.0, 1.0);
                // a mirrored image carries its vector mirrored
                if (wraps) { d = fullMinImageFlipsP(pos.x, pos.y, s.x, s.y, u.domainW, u.domainH, u.topologyMode); }
                let R2 = dot(d.xy, d.xy);
                f += (1.0 - smoothstep(r1, 2.0 * r1, sqrt(R2))) * d.zw * s.zw;
                if (tileOk[k] != 0u && R2 < selR2[YUK_FULL - 1u]) {
                    var at = YUK_FULL - 1u;
                    while (at > 0u && selR2[at - 1u] > R2) {
                        selR2[at] = selR2[at - 1u];
                        selIdx[at] = selIdx[at - 1u];
                        selD[at] = selD[at - 1u];
                        at--;
                    }
                    selR2[at] = R2;
                    selIdx[at] = t0 + k;
                    selD[at] = d;
                }
            }
        }
        workgroupBarrier();
    }
    if (!on) {
        if (i < n) { yukState[i].fCross = vec2(0.0); }
        return;
    }

    // The nearest partners by their full fields (partnerField), weighted by the window w(R) and by
    // the contact share (contactShare), the rest of each one's weight at dipole order. Inside H's pair
    // support the near zone Δϕ subtracts is the point form H no longer holds: a pair plunging through
    // contact read Δϕ ≈ −0.8 at half the support and was thrown apart
    let p = particles[i];
    let me = presentOf(i, p);
    let wA = me.A * me.w;
    let awA = me.A * me.aw;
    let gamA = sqrt(1.0 + dot(wA, wA));
    let higgs = (u.toggles0 & HIGGS_BIT) != 0u;
    let bhOn = (u.toggles0 & BLACK_HOLE_BIT) != 0u;
    let muA = yukawaMuOf(m, p.baseMass, u.yukawaMu, higgs);
    let rA = kernelRadius(m, p.charge, bhOn);
    let mine = yukState[i].gen == wlMeta[i * WL_META_STRIDE + 3u];
    var fFull = vec2(0.0);
    var phiSum = 0.0;
    var phiDot = 0.0;
    for (var k = 0u; k < YUK_FULL; k++) {
        let j = selIdx[k];
        var id = 0u;
        var phiW = 0.0;
        if (j != 0xFFFFFFFFu) {
            let q = particles[j];
            let d = selD[k];
            let D = -d.xy;
            let R = sqrt(selR2[k]);
            let cs = contactShare(R, rA + kernelRadius(q.mass, q.charge, bhOn));
            let c = cs.x;
            let sw = clamp((R - r1) / r1, 0.0, 1.0);
            let w = 1.0 - sw * sw * (3.0 - 2.0 * sw);
            let dw = select(0.0, -6.0 * sw * (1.0 - sw) / r1, R > r1 && R < 2.0 * r1);
            let W = w * c;
            let gradW = (dw * c + w * cs.y) * D / max(R, EPSILON);
            let mu = 0.5 * (muA + yukawaMuOf(q.mass, q.baseMass, u.yukawaMu, higgs));
            let bits = wlMeta[j * WL_META_STRIDE + 4u];
            let Aj = vec2(select(1.0, -1.0, (bits & 1u) != 0u), select(1.0, -1.0, (bits & 2u) != 0u));
            let pf = partnerField(j, pos, D, Aj * d.zw, mu);
            if (pf.valid && W > 0.0) {
                fFull -= (m / gamA) * (W * pf.grad + pf.phi * gradW);
                phiSum += W * pf.phi;
                // The momentum term differences the rest: the reaction's share of the partner's
                // acceleration, differenced, feeds the reaction back through 1/dt (a pair at m = 0.5,
                // 3 apart, ran away within three units), where the field it stands for changes as
                // slowly as the reaction does
                phiW = W * (pf.phi - pf.phiR);
                f -= w * c * d.zw * yukState[j].rho;
                id = (wlMeta[j * WL_META_STRIDE + 3u] << 13u) | (j + 1u);
                // d(m Δϕ w)/dt's Δϕ part, over the partners that were taken last time too
                if (mine) {
                    for (var l = 0u; l < YUK_FULL; l++) {
                        if (yukState[i].pid[l] == id) { phiDot += (phiW - yukState[i].pphi[l]) / u.dt; }
                    }
                }
            }
        }
        selIdx[k] = id;
        selR2[k] = phiW;
    }
    for (var k = 0u; k < YUK_FULL; k++) {
        yukState[i].pid[k] = selIdx[k];
        yukState[i].pphi[k] = selR2[k];
    }
    let fMom = -m * (phiSum * awA + phiDot * wA);
    let fc = u.yukawaCoupling * m * f + fFull + fMom;
    yukState[i].fCross = select(vec2(0.0), fc, all(fc == fc));
}

// ─── Each body's own ───

@compute @workgroup_size(64)
fn yukawaReact(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= u.aliveCount) { return; }
    var p = particles[i];
    if ((p.flags & FLAG_ALIVE) == 0u) { return; }
    let mb = i * WL_META_STRIDE;
    let gen = wlMeta[mb + 3u];
    var st = yukState[i];
    if (st.gen != gen || (p.flags & FLAG_WL_BREAK) != 0u) {
        // A new body in the slot, or a merge's jump: a fresh history, its past uniform motion; the
        // partners' force and memory are this substep's (yukawaCross)
        let fc = st.fCross;
        let pid = st.pid;
        let pphi = st.pphi;
        st = YukState();
        st.gen = gen;
        st.fCross = fc;
        st.pid = pid;
        st.pphi = pphi;
    }
    let m = p.mass;
    if (m <= EPSILON) { yukState[i] = st; return; }
    let prescribed = (p.flags & FLAG_PRESCRIBED) != 0u;
    let a = u.scaleA;
    let bits = wlMeta[mb + 4u];
    let A = vec2(select(1.0, -1.0, (bits & 1u) != 0u), select(1.0, -1.0, (bits & 2u) != 0u));
    let wS = vec2(p.velWX, p.velWY);
    // The flat reading of the velocity, as worldline.wgsl's cover takes it, which is the drift's
    var w = wS;
    if (!prescribed) { w = flatW(driftVelocity(wS, potentials[i])); }
    w = A * w;
    let gam = sqrt(1.0 + dot(w, w));
    let v = w / gam;
    let g = u.yukawaCoupling;
    let mu = yukawaMuOf(m, p.baseMass, u.yukawaMu, (u.toggles0 & HIGGS_BIT) != 0u);
    let dt = u.dt;
    let tNow = u.simTime;
    let tPrev = tNow - dt / a;

    // The driven dw/dt (see the header): the kick's, at the inertia it used, m + X from the last pass
    let hasW = (st.head & YS_HAS_W) != 0u;
    let xK = select(0.0, st.X, (st.head & YS_HAS_X) != 0u && !prescribed);
    let af = allForces[i];
    var wd = af.totalForce / m;
    var aH = vec2(0.0);
    if (!prescribed && hasW) {
        aH = drivenFlat(i, A, m, xK).xy;
        wd = aH;
    } else {
        if (!prescribed) {
            // A first pass has no kick to read: the force's, at the kick's inertia
            let vS = wS / sqrt(1.0 + dot(wS, wS));
            let rot = vec2(vS.y, -vS.x);
            var fD = af.totalForce;
            if ((u.toggles0 & MAGNETIC_BIT) != 0u || u.extBz != 0.0) { fD += p.charge * af.bFields.x * rot; }
            wd = fD / (m + xK);
            if ((u.toggles0 & GRAVITOMAG_BIT) != 0u) { wd += 4.0 * af.bFields.y * rot; }
        }
        wd = A * wd;
    }
    // On the cover, as stored: the kick's change (boris-fused.wgsl's dw/dt over its span) and the
    // rest since the last pass, which a seam's mirror doesn't touch (the cover turns with it)
    let wSc = A * wS;
    let dk = select(vec2(0.0), A * potentials[i].accel * u.kickDt, hasW && !prescribed);
    let ddO = select(vec2(0.0), wSc - st.wSEnd / a - dk, hasW && !prescribed);
    let jerk = select(vec2(0.0), (wd - st.wdot) / dt, (st.head & YS_HAS_WDOT) != 0u);
    let vw = dot(v, wd);
    let fLocal = (g * m * m / 3.0) * (vw * wd + gam * jerk - gam * gam * (dot(wd, wd) - vw * vw) * v);

    // The displacement since the ring's newest sample, v(t − t₀) − Q: Q takes each change of the
    // drift's velocity at the time it happened, so uniform motion leaves it 0. A free body's changes
    // come with the kick, before its drift; a prescribed body sits on its curve, whose velocity
    // turns through the substep, so its change counts at the midpoint. Counted at the start, its
    // history ran half a substep out of phase with its velocity, and the cloud's inertial force,
    // along the acceleration, did work: 3.7·10⁻³ of the massless rate at 1/32, below the gap
    let count = st.count;
    let head = st.head & YS_HEAD;
    let base = i * YUK_LEN;
    var t0 = tNow;
    if (count > 0u) {
        t0 = yukRing[base + (head + YUK_LEN - 1u) % YUK_LEN].x;
        let tTurn = select(tPrev, tPrev + 0.5 * dt / a, prescribed);
        if (hasW) { st.Q += (v - st.uPass) * (tTurn - t0); }
    }

    // The tail over the ring, less uniform motion's (see the header)
    let sNow = m / gam;
    var sPhi = 0.0;
    var sGrad = vec2(0.0);
    var sI = vec2(0.0);
    if (count > 0u) {
        let span = a * f32(YUK_LEN);
        // The oldest whole interval's velocity carries the past back before the ring
        var vOld = v;
        if (count >= 2u) {
            let o1 = yukRing[base + (head + YUK_LEN - count + 1u) % YUK_LEN];
            let o0 = yukRing[base + (head + YUK_LEN - count) % YUK_LEN];
            vOld = o1.yz / max(o1.x - o0.x, EPSILON);
        }
        let mu2 = mu * mu;
        let mu3 = mu2 * mu;
        let vSq = dot(v, v);
        let rootV = sqrt(max(1.0 - vSq, 0.0));
        // Age and r = Δx − vτ on the world-line clock, comoving; the newest sample's first
        var ageC = tNow - t0;
        var rC = -st.Q;
        var sK = 0.0;
        var prevAge = 0.0;
        var prevPhi = 0.0;
        var prevGrad = vec2(0.0);
        var prevI = vec2(0.0);
        for (var k = 0u; k < YUK_LEN; k++) {
            if (k < count) {
                let smp = yukRing[base + (head + YUK_LEN - 1u - k) % YUK_LEN];
                sK = smp.w;
                if (k > 0u) {
                    // a step back from sample k − 1 to k: that one's displacement, over its interval
                    let newer = yukRing[base + (head + YUK_LEN - k) % YUK_LEN];
                    let h = newer.x - smp.x;
                    ageC += h;
                    rC += newer.yz - v * h;
                }
            } else {
                ageC += 1.0;
                rC += vOld - v;
            }
            let tau = a * ageC;
            if (tau <= prevAge) { continue; }
            let r = a * rC;
            let sig2 = tau * tau * (1.0 - vSq) - 2.0 * tau * dot(v, r) - dot(r, r);
            let xs = mu * sqrt(max(sig2, 0.0));
            let xu = mu * tau * rootV;
            let taper = ringTaper(tau, span);
            // ϕ's integrand s F(σ²), F = μ J₁(μσ)/(μσ); ∇ϕ's −2F′(σ²)(x − z) = μ³ J₂(μσ)/(μσ)² (x − z),
            // x − z = vτ + r; the partners' J₂(μτ)/τ² (x − z − vτ): each less uniform motion's
            let jS = j2x2(xs);
            let fPhi = taper * mu * (sK * j1x(xs) - sNow * j1x(xu));
            let fGrad = taper * mu3 * (tau * v * (sK * jS - sNow * j2x2(xu)) + sK * jS * r);
            let fI = taper * mu2 * j2x2(mu * tau) * r;
            let hw = 0.5 * (tau - prevAge);
            sPhi += hw * (prevPhi + fPhi);
            sGrad += hw * (prevGrad + fGrad);
            sI += hw * (prevI + fI);
            prevAge = tau;
            prevPhi = fPhi;
            prevGrad = fGrad;
            prevI = fI;
        }
    }
    let phiR = g * mu * (m + sPhi);
    let gradPhi = g * mu * sGrad;
    let X = max(m * (phiR - 0.5 * g * m * mu), 0.0);
    let xDot = select(0.0, (X - st.X) / dt, (st.head & YS_HAS_X) != 0u);
    let fR = fLocal - (m / gam) * gradPhi - xDot * w + A * st.fCross;

    var dE = 0.0;
    var wNew = w;
    if (prescribed) {
        // d[X w]/dt's X ẇ explicitly: the curve doesn't answer it
        let fOwn = fR - X * wd;
        dE = -dot(v, fOwn) * dt;
        let push = A * (-fOwn * dt);
        let xDom = vec2(p.posX, p.posY);
        let books = vec4(dE, push, xDom.x * push.y - xDom.y * push.x);
        if (all(books == books)) { st.agent += books; } else { dE = 0.0; }
    } else {
        // The kick's impulse (F + f_R) went to the body and its cloud at the kick's midpoint, F's
        // share paid by the potential: the cloud's kinetic share and the reaction's work are the
        // field's. What else changed the momentum takes the inertia here, at its own midpoint.
        let pot = potentials[i];
        let vK = A * driftVelocity(A * (st.wSEnd / a + 0.5 * dk), pot);
        dE = dot(xK * dk - A * st.fR * u.kickDt, vK);
        let dw = -X * ddO / (m + X);
        if (all(dw == dw) && any(dw != vec2(0.0))) {
            let vO = A * driftVelocity(A * (wSc + 0.5 * dw), pot);
            dE -= m * dot(dw, vO);
            wNew = w + dw;
            let dwS = A * dw;
            p.velWX += dwS.x;
            p.velWY += dwS.y;
            particles[i].velWX = p.velWX;
            particles[i].velWY = p.velWY;
        }
        st.fR = select(vec2(0.0), A * fR, all(fR == fR));
    }
    if (dE == dE) { radState[i].yukawaRadAccum += dE; }

    let rho = m * (jerk / (3.0 * gam) - 0.5 * mu * wd / gam - mu * mu * sI);
    st.rho = select(vec2(0.0), A * rho, all(rho == rho));

    // The ring's displacement each unit of the world-line clock, and at once for a fresh history
    var nextHead = head;
    if (count == 0u || floor(tNow) > floor(tPrev)) {
        let disp = select(vec2(0.0), v * (tNow - t0) - st.Q, count > 0u);
        yukRing[base + head] = vec4(tNow, disp, m / sqrt(1.0 + dot(wNew, wNew)));
        nextHead = (head + 1u) % YUK_LEN;
        st.count = min(count + 1u, YUK_LEN);
        st.Q = vec2(0.0);
    }
    if (!all(st.Q == st.Q)) { st.Q = vec2(0.0); }
    st.wSEnd = a * A * vec2(p.velWX, p.velWY);
    st.awPass = select(vec2(0.0), aH, hasW && all(aH == aH));
    st.wFlat = select(A * flatW(driftVelocity(vec2(p.velWX, p.velWY), potentials[i])), A * vec2(p.velWX, p.velWY), prescribed);
    st.uPass = v;
    st.wdot = select(vec2(0.0), wd, all(wd == wd));
    st.X = X;
    st.head = nextHead | YS_HAS_W | YS_HAS_X | YS_HAS_WDOT | select(0u, YS_HAS_AW, hasW);
    yukState[i] = st;
}
