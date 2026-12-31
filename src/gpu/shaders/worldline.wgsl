// ─── World Lines ───
// Every particle's history: a ring of WL_LEN samples, one every WORLDLINE_DT of the
// world-line clock (lab time, or conformal time under expansion), recorded whatever the
// toggles. Samples are comoving (x/a) and carry dw/dη = a·(dw/dt − H·w): within a step the
// universe is static and expansion.wgsl applies the Hubble drag between steps, but the world
// line's acceleration is the continuous one. Signal delay solves its light cone against it, and
// frame slicing and sight read it. shared-worldline.wgsl documents the layout and reads it back.
//
// Samples are on the covering plane: position, proper velocity, dw/dt and θ go through
// the slot's deck (C = A·x + b), which boundary.wgsl keeps continuous across crossings.
//
// A free body's sample is centred on the substep that crosses its mark (writeCentred): at the
// substep's start, where it was then, with the mean of the proper velocities it started and
// ended with and their difference as dw/dt. That difference is everything the substep did to
// it (the kick, the magnetic and gravitomagnetic turn, spin–orbit, radiation reaction, contact),
// so the curve the readers fit through the samples is the integrator's.
// wlPrev holds each slot's state at the end of the last substep for this. A prescribed body's
// sample is its curve's state now, exact; so is a body's first after its birth.
//
// Entry points (one of them every substep, which also refreshes wlPrev):
//   recordWorldLines — a sample for every particle (when one is due), plus breaks
//   recordBreaks     — breaks only
// A break records a merge's jump: the old body carried one substep on from wlPrev, then the
// merged body, both at the same time, so no segment interpolates across the jump.

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleState>;  // rw: clears FLAG_WL_BREAK
@group(0) @binding(2) var<storage, read> allForces: array<AllForces>;
@group(0) @binding(3) var<storage, read> clocks: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> particleAux: array<ParticleAux>;
@group(0) @binding(5) var<storage, read> potentials: array<Potentials>;

@group(1) @binding(0) var<storage, read_write> wlData: array<f32>;
@group(1) @binding(1) var<storage, read_write> wlMeta: array<u32>;
// Per slot, at the end of the last substep, on the cover: [2i] position and a·w (a·w is
// unchanged by expansion's stretch, so its drag stays out of a substep's Δw), [2i + 1] τ, θ,
// angw and the slot's generation (f32 bits), which tells a stale entry from its body's own
@group(1) @binding(2) var<storage, read_write> wlPrev: array<vec4<f32>>;

fn deckOf(i: u32) -> vec4<f32> {
    let mb = i * WL_META_STRIDE;
    let bits = wlMeta[mb + 4u];
    return vec4(select(1.0, -1.0, (bits & 1u) != 0u), select(1.0, -1.0, (bits & 2u) != 0u),
                bitcast<f32>(wlMeta[mb + 5u]), bitcast<f32>(wlMeta[mb + 6u]));
}

/** Append one sample (12 floats, already on the cover) to slot i's ring. */
fn appendSample(i: u32, s0: vec4<f32>, s1: vec4<f32>, s2: vec4<f32>) {
    let metaBase = i * WL_META_STRIDE;
    let writeIdx = wlMeta[metaBase];
    let count = wlMeta[metaBase + 1u];
    let base = i * WL_LEN * WL_STRIDE + (writeIdx & WL_MASK) * WL_STRIDE;
    wlData[base + 0u] = s0.x;
    wlData[base + 1u] = s0.y;
    wlData[base + 2u] = s0.z;
    wlData[base + 3u] = s0.w;
    wlData[base + 4u] = s1.x;
    wlData[base + 5u] = s1.y;
    wlData[base + 6u] = s1.z;
    wlData[base + 7u] = s1.w;
    wlData[base + 8u] = s2.x;
    wlData[base + 9u] = s2.y;
    wlData[base + 10u] = s2.z;
    wlData[base + 11u] = s2.w;
    wlMeta[metaBase] = (writeIdx + 1u) & WL_MASK;
    wlMeta[metaBase + 1u] = min(count + 1u, WL_LEN);
}

/**
 * Slot i's state now on the cover: position, proper velocity, θ and angw. The proper velocity
 * is the flat reading of the coordinate velocity, v/√(1 − v²), which every reader inverts. Under
 * Relativity a free body's stored w is its kinetic momentum in the others' field
 * (shared-metric.wgsl), so its velocity is the drift's reading of it (boris.wgsl), taken from w as
 * it is now so that a bounce or a merge since the drift is in it; a prescribed body's w is its
 * curve's.
 */
struct Cover {
    pos: vec2<f32>,
    w: vec2<f32>,
    theta: f32,
    angw: f32,
};

fn coverOf(i: u32) -> Cover {
    let p = particles[i];
    let deck = deckOf(i);
    let th = clocks[i].z;
    var c: Cover;
    c.pos = deck.xy * vec2(p.posX, p.posY) / u.scaleA + deck.zw;
    var w = vec2(p.velWX, p.velWY);
    let free = (p.flags & FLAG_PRESCRIBED) == 0u && (p.flags & FLAG_ALIVE) != 0u;
    if (free && (u.toggles0 & RELATIVITY_BIT) != 0u) { w = flatW(driftVelocity(w, potentials[i])); }
    c.w = deck.xy * w;
    // a mirror reverses θ's sense and angw's sign
    c.theta = atan2(deck.y * sin(th), deck.x * cos(th));
    c.angw = deck.x * deck.y * p.angW;
    return c;
}

fn generationOf(i: u32) -> u32 { return wlMeta[i * WL_META_STRIDE + 3u]; }

/** Slot i's state as wlPrev keeps it for the next substep. */
fn storePrev(i: u32) {
    let c = coverOf(i);
    wlPrev[2u * i] = vec4(c.pos, u.scaleA * c.w);
    wlPrev[2u * i + 1u] = vec4(clocks[i].x, c.theta, c.angw, bitcast<f32>(generationOf(i)));
}

/** True when wlPrev holds this body's state from the last substep. */
fn hasPrev(i: u32) -> bool {
    return bitcast<u32>(wlPrev[2u * i + 1u].w) == generationOf(i);
}

/** Slot i's sample centred on the substep just run (see the header). */
fn writeCentred(i: u32) {
    let p = particles[i];
    let a = wlPrev[2u * i];
    let b = wlPrev[2u * i + 1u];
    let wEnd = coverOf(i).w;
    let wStart = a.zw / u.scaleA;
    let w = 0.5 * (wStart + wEnd);
    let ac = u.scaleA * ((wEnd - wStart) / u.dt - u.hubble * w);
    appendSample(i, vec4(u.simTime - u.dt / u.scaleA, a.xy, w.x), vec4(w.y, ac, b.x),
                 vec4(b.y, b.z, p.mass, p.charge));
}

/** The current state of slot i as a sample: t, x, y, wx, wy, ax, ay, τ, θ, angw, m, q. */
fn writeCurrent(i: u32) {
    let p = particles[i];
    let af = allForces[i];
    let w = vec2<f32>(p.velWX, p.velWY);
    let relOn = (u.toggles0 & RELATIVITY_BIT) != 0u;
    let v = w / select(1.0, gammaFromW(w), relOn);
    var dwdt = af.totalForce;
    // A prescribed body's totalForce is its curve's m·dw/dt (prescribed.wgsl), Boris's rotation
    // and the Hubble drag included
    let free = (p.flags & FLAG_PRESCRIBED) == 0u;
    let rot = vec2<f32>(v.y, -v.x); // v × ẑ
    if (free && ((u.toggles0 & MAGNETIC_BIT) != 0u || u.extBz != 0.0)) { dwdt += p.charge * af.bFields.x * rot; }
    if (free && (u.toggles0 & GRAVITOMAG_BIT) != 0u) { dwdt += 4.0 * p.mass * af.bFields.y * rot; }
    dwdt /= max(p.mass, EPSILON);
    if (free) { dwdt -= u.hubble * w; }
    let c = coverOf(i);
    let deck = deckOf(i);
    let ac = deck.xy * dwdt * u.scaleA;
    // A retired slot's mass is zeroed by merges and annihilation; its death mass is the last
    let retired = (p.flags & FLAG_ALIVE) == 0u;
    let m = select(p.mass, particleAux[i].deathMass, retired);

    appendSample(i, vec4(u.simTime, c.pos, c.w.x), vec4(c.w.y, ac, clocks[i].x), vec4(c.theta, c.angw, m, p.charge));
}

/**
 * The old body at a merge: wlPrev carried one substep on by uniform motion, with the newest
 * sample's acceleration, mass and charge. Without a wlPrev of its own (a body born this
 * substep), the newest sample carried to now instead.
 */
fn writePreBreak(i: u32) {
    let metaBase = i * WL_META_STRIDE;
    let count = wlMeta[metaBase + 1u];
    if (count == 0u) { return; }
    let base = i * WL_LEN * WL_STRIDE + ((wlMeta[metaBase] + WL_LEN - 1u) & WL_MASK) * WL_STRIDE;
    var t0 = wlData[base];
    var pos = vec2(wlData[base + 1u], wlData[base + 2u]);
    var w = vec2(wlData[base + 3u], wlData[base + 4u]);
    var s2 = vec4(wlData[base + 7u], wlData[base + 8u], wlData[base + 9u], 0.0);   // τ, θ, angw
    if (hasPrev(i)) {
        let a = wlPrev[2u * i];
        t0 = u.simTime - u.dt / u.scaleA;
        pos = a.xy;
        w = a.zw / u.scaleA;
        s2 = wlPrev[2u * i + 1u];
    }
    let dt = max(u.simTime - t0, 0.0);
    let g = sqrt(1.0 + dot(w, w));
    appendSample(i,
        vec4(u.simTime, pos + (w / g) * dt, w.x),
        vec4(w.y, wlData[base + 5u], wlData[base + 6u], s2.x + u.scaleA * dt / g),
        vec4(s2.y, s2.z, wlData[base + 10u], wlData[base + 11u]));
}

/** Returns true when slot i still needs its regular sample. */
fn recordCommon(i: u32) -> bool {
    let flags = particles[i].flags;

    // A newly retired particle records one final sample, then FLAG_DEATH_HIST stops it
    if ((flags & FLAG_RETIRED) != 0u && (flags & FLAG_ALIVE) == 0u) {
        if ((flags & FLAG_DEATH_HIST) != 0u) { return false; }
        particles[i].flags = flags | FLAG_DEATH_HIST;
        writeCurrent(i);
        return false;
    }
    if ((flags & FLAG_ALIVE) == 0u) { return false; }

    if ((flags & FLAG_WL_BREAK) != 0u) {
        writePreBreak(i);
        writeCurrent(i);
        particles[i].flags = flags & ~FLAG_WL_BREAK;
        storePrev(i);
        return false;
    }
    return true;
}

@compute @workgroup_size(64)
fn recordWorldLines(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= u.aliveCount) { return; }
    if (recordCommon(i)) {
        let free = (particles[i].flags & FLAG_PRESCRIBED) == 0u;
        if (free && hasPrev(i)) { writeCentred(i); } else { writeCurrent(i); }
        storePrev(i);
    }
}

@compute @workgroup_size(64)
fn recordBreaks(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= u.aliveCount) { return; }
    let flags = particles[i].flags;
    if ((flags & FLAG_WL_BREAK) == 0u && (flags & FLAG_ALIVE) != 0u) { storePrev(i); return; }
    _ = recordCommon(i);
}
