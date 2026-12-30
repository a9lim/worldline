// ─── World Lines: reading the store ───
// worldline.wgsl writes the samples; this include reads them. Prepended after
// shared-topology.wgsl and shared-relativity.wgsl; callers declare the wlData (f32) and
// wlMeta (u32) bindings.
//
// Sample, WL_STRIDE = 12 f32:
//   [0] t  [1] x  [2] y  [3] wx  [4] wy  [5] ax  [6] ay  [7] τ  [8] θ  [9] angw  [10] m  [11] q
// Positions, velocities (w, proper), accelerations (dw/dη), θ and angw are on the
// covering plane: the slot's deck maps its wrapped position x to C = A·x/a + b, A a
// diagonal of ±1, and boundary.wgsl updates the deck at every crossing so C never
// jumps. Times are GPU times (the world-line clock minus the rolling epoch).
//
// The store is comoving and conformal: positions are x/a and times conformal time η
// (dη = dt/a), so v = w/γ, the peculiar velocity, is dC/dη and light runs at 1 in (η, C).
// Without expansion a = 1, η is lab time and C the lab position. Maxwell's equations are
// conformally invariant, so a Liénard–Wiechert field solved in (η, C) is exact in an
// expanding universe; delayedState() converts back to physical (see there).
//
// Meta, WL_META_STRIDE = 8 u32:
//   [0] writeIdx  [1] count  [2] creationTime (f32 bits)  [3] generation
//   [4] deck flips (bit 0: x mirrored, bit 1: y mirrored)  [5] bx  [6] by (f32 bits)  [7] _pad
//
// Between samples a world line is one curve (wlFit), whose velocity and acceleration are its
// position's derivatives: the velocity is the cubic through both ends' velocities and
// accelerations, the position its integral, and what that leaves between the ends' positions a
// constant drift. Where the velocity could leave the light cone it falls back to the line
// between the ends' velocities, then to the chord, so every reader's light cone crosses the
// curve once. τ, angw and m interpolate linearly, θ the short way round, q is the earlier
// sample's. Two samples at one time are a break (a merge): no segment spans it.

fn wlSampleBase(src: u32, ringIdx: u32) -> u32 {
    return src * WL_LEN * WL_STRIDE + (ringIdx & WL_MASK) * WL_STRIDE;
}

/** The slot's deck as (sx, sy, bx, by): cover = (sx·x + bx, sy·y + by). */
fn wlDeck(src: u32) -> vec4<f32> {
    let mb = src * WL_META_STRIDE;
    let bits = wlMeta[mb + 4u];
    return vec4(select(1.0, -1.0, (bits & 1u) != 0u), select(1.0, -1.0, (bits & 2u) != 0u),
                bitcast<f32>(wlMeta[mb + 5u]), bitcast<f32>(wlMeta[mb + 6u]));
}

/** Coordinate velocity from a proper velocity (c = 1). */
fn wlCoordVel(w: vec2<f32>) -> vec2<f32> {
    return w * inverseSqrt(1.0 + dot(w, w));
}

/** Coordinate acceleration dv/dt from proper velocity w and dw/dt. */
fn wlCoordAcc(w: vec2<f32>, wdot: vec2<f32>) -> vec2<f32> {
    let g = sqrt(1.0 + dot(w, w));
    let v = w / g;
    return (wdot - v * dot(v, wdot)) / g;
}

/** One point on a world line, on the covering plane. */
struct WLPoint {
    t: f32,
    pos: vec2<f32>,
    vel: vec2<f32>,    // coordinate velocity
    acc: vec2<f32>,    // coordinate acceleration
    tau: f32,
    theta: f32,
    angw: f32,
    mass: f32,
    charge: f32,
};

fn wlReadPoint(base: u32) -> WLPoint {
    var p: WLPoint;
    p.t = wlData[base];
    p.pos = vec2(wlData[base + 1u], wlData[base + 2u]);
    let w = vec2(wlData[base + 3u], wlData[base + 4u]);
    p.vel = wlCoordVel(w);
    p.acc = wlCoordAcc(w, vec2(wlData[base + 5u], wlData[base + 6u]));
    p.tau = wlData[base + 7u];
    p.theta = wlData[base + 8u];
    p.angw = wlData[base + 9u];
    p.mass = wlData[base + 10u];
    p.charge = wlData[base + 11u];
    return p;
}

/** A source's recorded history plus, while it lives, its current state as a last point. */
struct WLView {
    src: u32,
    start: u32,        // ring index of the oldest sample
    count: u32,        // recorded samples
    n: u32,            // count, plus one for the current state
    creation: f32,
    now: WLPoint,      // valid when n > count
};

fn wlView(src: u32, alive: bool, now: WLPoint) -> WLView {
    let mb = src * WL_META_STRIDE;
    var v: WLView;
    v.src = src;
    v.count = wlMeta[mb + 1u];
    v.start = (wlMeta[mb] + WL_LEN - v.count) & WL_MASK;
    v.creation = bitcast<f32>(wlMeta[mb + 2u]);
    v.now = now;
    v.n = v.count + select(0u, 1u, alive && v.count > 0u);
    return v;
}

fn wlPointAt(v: WLView, i: u32) -> WLPoint {
    if (i >= v.count) { return v.now; }
    return wlReadPoint(wlSampleBase(v.src, v.start + i));
}

fn wlTimeAt(v: WLView, i: u32) -> f32 {
    if (i >= v.count) { return v.now.t; }
    return wlData[wlSampleBase(v.src, v.start + i)];
}

fn wlPosAt(v: WLView, i: u32) -> vec2<f32> {
    if (i >= v.count) { return v.now.pos; }
    let b = wlSampleBase(v.src, v.start + i);
    return vec2(wlData[b + 1u], wlData[b + 2u]);
}

/**
 * A segment as one curve, C(u) = Σ c_k u^k for u = s/dt ∈ [0, 1]. kind: 3 the cubic velocity,
 * 1 the linear one, 0 the chord (wlFit).
 */
struct WLSeg {
    c0: vec2<f32>, c1: vec2<f32>, c2: vec2<f32>, c3: vec2<f32>, c4: vec2<f32>, c5: vec2<f32>,
    dt: f32,
    kind: u32,
};

/**
 * The curve from p0 to p1. Its velocity is the cubic Hermite through v₀, v₁ with slopes a₀, a₁,
 * plus the constant drift R/Δ that brings the integral from C₀ onto C₁, with
 * R = ΔC − Δ(v₀ + v₁)/2 − Δ²(a₀ − a₁)/12; so the ends' positions and accelerations hold exactly
 * and their velocities to R/Δ, which is O(Δ⁴) on a smooth path and otherwise f32's rounding of
 * the positions. Built from positions alone (a quintic through position, velocity and
 * acceleration) the acceleration would come from position differences, which f32 rounds at
 * about 3·10⁻⁵ at a coordinate of 256, more than a slow body's whole Δ²·a: velocities and
 * accelerations don't lose that, so the curve is built on them. The cubic stays in the hull of its
 * Bernstein points v₀, v₀ + Δa₀/3, v₁ − Δa₁/3, v₁ (each plus the drift), so when all four lie inside
 * the light cone every velocity on the curve does. Arbitrary end data can overshoot (an impulse
 * inside the segment, a fast turn sampled coarsely): then the velocity is the line from v₀ to v₁
 * with its own drift, if both ends stay inside, else the chord, whose speed is the segment's own.
 * With timelike false (Newtonian kinematics, where speed is uncapped) the cubic always stands.
 */
fn wlFit(p0: WLPoint, p1: WLPoint, timelike: bool) -> WLSeg {
    var g: WLSeg;
    let h = p1.t - p0.t;
    g.dt = h;
    g.c0 = p0.pos;
    g.c3 = vec2(0.0);
    g.c4 = vec2(0.0);
    g.c5 = vec2(0.0);
    let D = p1.pos - p0.pos;
    let V0 = h * p0.vel;
    let V1 = h * p1.vel;
    let A0 = h * h * p0.acc;
    let A1 = h * h * p1.acc;
    let lim = h * h * WL_VMAX_SQ;
    // The cubic's drift, and its velocity's Bernstein points (× Δ)
    let R3 = D - 0.5 * (V0 + V1) - (A0 - A1) / 12.0;
    let b0 = V0 + R3;
    let b1 = V0 + A0 / 3.0 + R3;
    let b2 = V1 - A1 / 3.0 + R3;
    let b3 = V1 + R3;
    // The linear velocity's drift and ends
    let R1 = D - 0.5 * (V0 + V1);
    let l0 = V0 + R1;
    let l1 = V1 + R1;
    if (!timelike || max(max(dot(b0, b0), dot(b1, b1)), max(dot(b2, b2), dot(b3, b3))) < lim) {
        g.kind = 3u;
        g.c1 = V0 + R3;
        g.c2 = 0.5 * A0;
        g.c3 = (3.0 * (V1 - V0) - 2.0 * A0 - A1) / 3.0;
        g.c4 = (2.0 * (V0 - V1) + A0 + A1) / 4.0;
    } else if (max(dot(l0, l0), dot(l1, l1)) < lim) {
        g.kind = 1u;
        g.c1 = l0;
        g.c2 = 0.5 * (V1 - V0);
    } else {
        g.kind = 0u;
        g.c1 = D;
        g.c2 = vec2(0.0);
    }
    return g;
}

/** The curve's position at u. */
fn wlSegPos(g: WLSeg, u: f32) -> vec2<f32> {
    return ((((g.c5 * u + g.c4) * u + g.c3) * u + g.c2) * u + g.c1) * u + g.c0;
}

/** Its velocity dC/dt at u. */
fn wlSegVel(g: WLSeg, u: f32) -> vec2<f32> {
    return ((((5.0 * g.c5 * u + 4.0 * g.c4) * u + 3.0 * g.c3) * u + 2.0 * g.c2) * u + g.c1) / g.dt;
}

/** Its acceleration d²C/dt² at u. */
fn wlSegAcc(g: WLSeg, u: f32) -> vec2<f32> {
    return (((20.0 * g.c5 * u + 12.0 * g.c4) * u + 6.0 * g.c3) * u + 2.0 * g.c2) / (g.dt * g.dt);
}

/** The point at offset s ∈ [0, Δ] into the segment from p0 to p1, on its curve g. */
fn wlAlong(p0: WLPoint, p1: WLPoint, g: WLSeg, s: f32) -> WLPoint {
    let dt = p1.t - p0.t;
    var out = p0;
    if (dt <= EPSILON) { return p1; }
    let u = clamp(s / dt, 0.0, 1.0);
    out.pos = wlSegPos(g, u);
    out.vel = wlSegVel(g, u);
    out.acc = wlSegAcc(g, u);
    out.t = p0.t + u * dt;
    out.tau = mix(p0.tau, p1.tau, u);
    out.angw = mix(p0.angw, p1.angw, u);
    out.mass = mix(p0.mass, p1.mass, u);
    // θ wraps; interpolate the short way round
    let dth = p1.theta - p0.theta;
    out.theta = p0.theta + u * (dth - TWO_PI * round(dth / TWO_PI));
    out.charge = p0.charge;
    return out;
}

/** The point at offset s into the segment from p0 to p1 (wlFit, then wlAlong). */
fn wlOnSegment(p0: WLPoint, p1: WLPoint, s: f32, timelike: bool) -> WLPoint {
    if (p1.t - p0.t <= EPSILON) { return p1; }
    return wlAlong(p0, p1, wlFit(p0, p1, timelike), s);
}

/** Uniform motion from p back (s < 0) or forward along its velocity. */
fn wlExtrapolate(p: WLPoint, s: f32) -> WLPoint {
    var out = p;
    out.t = p.t + s;
    out.pos = p.pos + p.vel * s;
    out.acc = vec2(0.0);
    let g = 1.0 / sqrt(max(1.0 - dot(p.vel, p.vel), EPSILON));
    out.tau = p.tau + s / g;
    out.theta = p.theta;
    return out;
}

// ─── The past light cone ───
// g(t) = |C(t) − X_o| − (T − t) increases strictly along a subluminal world line, so the
// root is bracketed among the points, then found on its segment by Newton's method on the
// curve (g' = n̂·v + 1 ≥ 1 − |v| > 0).
//
// The bracket comes from a gallop out from a hint (1, 2, 4 … points, then a bisection
// inside): the pair force keeps each pair's bracket from the last call, and without one the
// search guesses: light from distance R now left about R of the world-line clock ago, R over
// the line's mean sample spacing back from its last point (a retired line's last is its
// death, T − t_last earlier). The hint only places the first probe: where g is monotone the
// bracket is unique, so every hint finds the same one, and a poor one (a source whose path
// curved, a merge break) costs probes.

/** delayedStateHinted() with no hint: it guesses from the distance. */
const WL_NO_HINT: u32 = 0xFFFFFFFFu;

struct DelayedState {
    rel: vec2<f32>,    // source − observer, in the observer's orientation
    vel: vec2<f32>,
    acc: vec2<f32>,
    angw: f32,
    mass: f32,
    charge: f32,
    valid: bool,
};

fn wlConeG(p: vec2<f32>, t: f32, xo: vec2<f32>, T: f32) -> f32 {
    return length(p - xo) - (T - t);
}

fn wlConeAt(v: WLView, i: u32, xo: vec2<f32>, T: f32) -> f32 {
    return wlConeG(wlPosAt(v, i), wlTimeAt(v, i), xo, T);
}

/**
 * The state of source `src` that observer (obsX, obsY) sees at GPU time T.
 * nowPos is the source's current wrapped position (its death position once retired),
 * nowW its proper velocity, nowAngw, nowMass, nowCharge its current values; a retired
 * source has no current point, and its world line ends at its death snapshot. Positions
 * and the domain are physical, scaleA the current scale factor.
 *
 * The cone is solved in comoving, conformal coordinates and the result returned physical:
 * rel = a·ΔC, and acc = (dv/dη)/a, which is (a_ret/a)·dv/dt. Fed to the flat-space
 * Liénard–Wiechert formula, those give exactly E_phys = E_conformal/a²: the Coulomb part
 * falls with the proper distance now, and the radiation part is dimmed by 1/(1 + z).
 */
fn delayedState(
    src: u32, obsX: f32, obsY: f32, T: f32,
    nowPos: vec2<f32>, nowW: vec2<f32>, nowAngw: f32, nowMass: f32, nowCharge: f32,
    alive: bool, periodic: bool, domW: f32, domH: f32, topo: u32, scaleA: f32,
) -> DelayedState {
    var hint = WL_NO_HINT;
    return delayedStateHinted(src, obsX, obsY, T, nowPos, nowW, nowAngw, nowMass, nowCharge,
                               alive, periodic, domW, domH, topo, scaleA, &hint);
}

/**
 * delayedState() with a search hint: *hint is the bracket's distance back from the last
 * point (any value, or WL_NO_HINT), and on return holds this call's, for the next.
 */
fn delayedStateHinted(
    src: u32, obsX: f32, obsY: f32, T: f32,
    nowPos: vec2<f32>, nowW: vec2<f32>, nowAngw: f32, nowMass: f32, nowCharge: f32,
    alive: bool, periodic: bool, domW: f32, domH: f32, topo: u32, scaleA: f32,
    hint: ptr<function, u32>,
) -> DelayedState {
    var r: DelayedState;
    r.valid = false;

    // The nearest image of the source fixes which copy of its world line the observer
    // sees; L carries the source's cover orientation onto the observer's.
    var d = nowPos - vec2(obsX, obsY);
    var imageFlips = vec2(1.0, 1.0);
    if (periodic) {
        let mi = fullMinImageFlipsP(obsX, obsY, nowPos.x, nowPos.y, domW, domH, topo);
        d = mi.xy;
        imageFlips = mi.zw;
    }
    let invA = 1.0 / scaleA;
    let deck = wlDeck(src);
    let L = deck.xy * imageFlips;
    let cNow = deck.xy * nowPos * invA + deck.zw;
    let xo = cNow - L * d * invA;

    var now: WLPoint;
    now.t = T;
    now.pos = cNow;
    now.vel = wlCoordVel(deck.xy * nowW);
    now.tau = 0.0;
    now.theta = 0.0;
    now.angw = deck.x * deck.y * nowAngw;
    now.mass = nowMass;
    now.charge = nowCharge;
    var v = wlView(src, alive, now);
    if (v.count == 0u) { return r; }

    // Where the root lies: 0 between points lo and hi, 1 before the first point (the light
    // left before the first sample), 2 after the last (a retired source whose signal has
    // passed). Invariants: g(lo) ≤ 0 < g(hi).
    let lastIdx = v.n - 1u;
    var side = 0u;
    var lo = 0u;
    var hi = lastIdx;
    if (*hint == WL_NO_HINT && lastIdx > 0u) {
        let tLast = wlTimeAt(v, lastIdx);
        let tFirst = wlTimeAt(v, 0u);
        let spacing = max((tLast - tFirst) / f32(lastIdx), 1e-3);
        let back = length(cNow - xo) - (T - tLast);
        *hint = u32(clamp(back / spacing, 0.0, f32(WL_LEN))) + 1u;
    }
    if (lastIdx == 0u) {
        if (wlConeAt(v, 0u, xo, T) > 0.0) { side = 1u; }
        else if (wlConeAt(v, lastIdx, xo, T) <= 0.0) { side = 2u; }
    } else {
        // 12 doublings reach past every point (2¹¹ − 1 ≥ WL_LEN)
        let start = lastIdx - clamp(*hint, 1u, lastIdx);
        var step = 1u;
        if (wlConeAt(v, start, xo, T) <= 0.0) {
            lo = start;
            for (var it = 0; it < 12; it++) {
                let probe = min(lo + step, lastIdx);
                if (wlConeAt(v, probe, xo, T) > 0.0) { hi = probe; break; }
                lo = probe;
                if (probe == lastIdx) { side = 2u; break; }
                step = step << 1u;
            }
        } else {
            hi = start;
            for (var it = 0; it < 12; it++) {
                if (hi == 0u) { side = 1u; break; }
                let probe = hi - min(step, hi);
                if (wlConeAt(v, probe, xo, T) <= 0.0) { lo = probe; break; }
                hi = probe;
                step = step << 1u;
            }
        }
    }

    var p: WLPoint;
    if (side == 1u) {
        *hint = lastIdx;
        // Uniform motion back from the first sample, no further than the source's creation
        // (−∞ for a scene's and loaded bodies)
        let oldest = wlPointAt(v, 0u);
        let dx = oldest.pos - xo;
        let Tr = T - oldest.t;
        let a = dot(oldest.vel, oldest.vel) - 1.0;
        let h = dot(dx, oldest.vel) + Tr;
        let c = dot(dx, dx) - Tr * Tr;
        let disc = h * h - a * c;
        if (disc < 0.0 || abs(a) < EPSILON) { return r; }
        // With a = v² − 1 < 0 the roots are (−h ± √disc)/a; the past cone's is the "+" one
        // (for v = 0 it gives s = Tr − |dx|; the other is the future cone's, Tr + |dx|)
        let s = (-h + sqrt(disc)) / a;
        if (s > 0.0 || oldest.t + s < v.creation) { return r; }
        p = wlExtrapolate(oldest, s);
    } else if (side == 2u) {
        *hint = 1u;
        return r;
    } else {
        for (var it = 0; it < 12; it++) {
            if (hi - lo <= 1u) { break; }
            let mid = (lo + hi) >> 1u;
            if (wlConeAt(v, mid, xo, T) <= 0.0) { lo = mid; } else { hi = mid; }
        }
        *hint = lastIdx - lo;
        // The current point carries the newest sample's acceleration and τ
        if (hi >= v.count) {
            let newest = wlPointAt(v, v.count - 1u);
            v.now.acc = newest.acc;
            v.now.tau = newest.tau;
        }
        let p0 = wlPointAt(v, lo);
        let p1 = wlPointAt(v, hi);
        let dt = p1.t - p0.t;
        if (dt <= EPSILON) {
            p = p1;
        } else {
            // Start from the chord's exact root, then refine on the curve
            let seg = wlFit(p0, p1, true);
            let vc = (p1.pos - p0.pos) / dt;
            let dx = p0.pos - xo;
            let Tr = T - p0.t;
            let a = dot(vc, vc) - 1.0;
            let h = dot(dx, vc) + Tr;
            let c = dot(dx, dx) - Tr * Tr;
            var s = 0.5 * dt;
            let disc = h * h - a * c;
            if (disc >= 0.0 && abs(a) > EPSILON) { s = (-h + sqrt(disc)) / a; }
            s = clamp(s, 0.0, dt);
            for (var k = 0; k < 3; k++) {
                let u = s / dt;
                let rv = wlSegPos(seg, u) - xo;
                let rl = max(length(rv), EPSILON);
                let g = rl - (T - p0.t - s);
                let gp = dot(rv / rl, wlSegVel(seg, u)) + 1.0;
                s = clamp(s - g / max(gp, 0.05), 0.0, dt);
            }
            p = wlAlong(p0, p1, seg, s);
        }
    }

    r.rel = scaleA * L * (p.pos - xo);
    r.vel = L * p.vel;
    r.acc = invA * L * p.acc;
    r.angw = L.x * L.y * p.angw;
    r.mass = p.mass;
    r.charge = p.charge;
    r.valid = true;
    return r;
}
