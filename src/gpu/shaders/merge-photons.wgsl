// The photons of the collisions' and captures' events (collision.wgsl, capture.wgsl), each
// carrying its event's energy and momentum exactly:
//   - annihilation: a momentum-conserving pair;
//   - a merge's flash, what the merged body couldn't keep: a ring of photons isotropic in the frame
//     its momentum names (none without Relativity), from the merged body's edge, which doesn't
//     absorb its own light.

const MERGE_ANNIHILATION: u32 = 0u;
const MERGE_FLASH: u32 = 1u;
const FLASH_PHOTONS: u32 = 8u;

struct MergeResult {
    p0: vec4<f32>, // x, y, energy, type
    p1: vec4<f32>, // px, py, and for a flash the merged body's radius and id (bitcast)
};

@group(0) @binding(0) var<storage, read> mergeResults: array<MergeResult>;
@group(0) @binding(1) var<storage, read> mergeCounter: array<u32>;
@group(0) @binding(2) var<storage, read_write> photons: array<Photon>;
@group(0) @binding(3) var<storage, read_write> phCount: PoolCount;

fn appendPhoton(x: f32, y: f32, dirX: f32, dirY: f32, energy: f32) {
    emitPhoton(makePhoton(x + dirX * SPAWN_OFFSET_FLOOR, y + dirY * SPAWN_OFFSET_FLOOR, dirX, dirY,
                          energy, 0xFFFFFFFFu, 0u));
}

/** A flash: n photons evenly round a ring in the frame of proper velocity p/E*, boosted to the lab,
    so they sum to (E, p); fewer than a quantum's worth go as two. */
fn flash(ev: MergeResult, i: u32) {
    let e = ev.p0.z;
    let p = ev.p1.xy;
    if (!(e > 0.0)) { return; }
    let eStar = sqrt(max(e * e - dot(p, p), 0.0));
    if (!(eStar > 0.0)) { return; }
    let w = p / eStar;
    let n = select(2u, FLASH_PHOTONS, e >= f32(FLASH_PHOTONS) * PHOTON_QUANTUM);
    let e0 = eStar / f32(n);
    let spawn = max(ev.p1.z, SPAWN_OFFSET_FLOOR);
    let emitter = bitcast<u32>(ev.p1.w);
    let phase = pcgRand(bitcast<u32>(e) ^ ((i + 1u) * 2891336453u)) * TWO_PI;
    for (var k = 0u; k < n; k++) {
        let a = phase + TWO_PI * f32(k) / f32(n);
        let lab = boostToLab(e0, e0 * vec2(cos(a), sin(a)), w);
        let dir = lab.yz / max(length(lab.yz), EPSILON);
        emitPhoton(makePhoton(ev.p0.x + dir.x * spawn, ev.p0.y + dir.y * spawn, dir.x, dir.y, lab.x, emitter, 0u));
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= min(mergeCounter[0], MAX_PARTICLES)) { return; }

    let ev = mergeResults[i];
    let energy = ev.p0.z;
    if (u32(ev.p0.w + 0.5) == MERGE_FLASH) { flash(ev, i); return; }
    if (u32(ev.p0.w + 0.5) != MERGE_ANNIHILATION) { return; }
    if (energy <= EPSILON) { return; }

    var betaX = ev.p1.x / energy;
    var betaY = ev.p1.y / energy;
    var betaSq = betaX * betaX + betaY * betaY;
    if (betaSq > 1.0) {
        let invBeta = inverseSqrt(betaSq);
        betaX *= invBeta;
        betaY *= invBeta;
        betaSq = 1.0;
    }

    var perpX: f32;
    var perpY: f32;
    if (betaSq > EPSILON) {
        let invBeta = inverseSqrt(betaSq);
        perpX = -betaY * invBeta;
        perpY = betaX * invBeta;
    } else {
        let angle = pcgRand((i + 1u) * 747796405u) * TWO_PI;
        perpX = cos(angle);
        perpY = sin(angle);
    }

    let spread = sqrt(max(0.0, 1.0 - betaSq));
    let ePh = 0.5 * energy;
    appendPhoton(ev.p0.x, ev.p0.y, betaX + spread * perpX, betaY + spread * perpY, ePh);
    appendPhoton(ev.p0.x, ev.p0.y, betaX - spread * perpX, betaY - spread * perpY, ePh);
}
