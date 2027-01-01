// ─── Emitting a photon ───
// Prepended to the shaders that emit light; each binds `photons` and `phCount: PoolCount`.
// A photon takes the next slot: below the pool's cap it is live; past the cap it waits in the
// reserve behind the pool (QUANTUM_WAITING), drifting along its path and ageing
// (quanta.wgsl) until the pack admits it where the pool has room (quanta-compact.wgsl); past the
// reserve it escapes at once, its energy and momentum added to the pool's escapes, which the
// ledger books as it books what the culls remove. So an event always consumes its parents and
// nothing it makes is lost.

fn phEscAdd(k: u32, v: f32) {
    if (v == 0.0 || v != v) { return; }
    var old = atomicLoad(&phCount.esc[k]);
    loop {
        let res = atomicCompareExchangeWeak(&phCount.esc[k], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (res.exchanged) { break; }
        old = res.old_value;
    }
}

/** Emit ph (its PHOTON_THROUGH bit kept); false if it escaped at once. */
fn emitPhoton(ph: Photon) -> bool {
    let slot = atomicAdd(&phCount.n, 1u);
    if (slot < MAX_PHOTONS + PHOTON_RESERVE) {
        var p = ph;
        p.flags = (p.flags & ~(QUANTUM_ALIVE | QUANTUM_WAITING))
                | select(QUANTUM_WAITING, QUANTUM_ALIVE, slot < MAX_PHOTONS);
        photons[slot] = p;
        return true;
    }
    atomicSub(&phCount.n, 1u);
    phEscAdd(0u, ph.energy);
    phEscAdd(1u, ph.energy * ph.velX);
    phEscAdd(2u, ph.energy * ph.velY);
    return false;
}

/** A photon of energy e leaving (x, y) along the unit direction (dx, dy), born now. */
fn makePhoton(x: f32, y: f32, dx: f32, dy: f32, e: f32, emitter: u32, flags: u32) -> Photon {
    var ph: Photon;
    ph.posX = x;
    ph.posY = y;
    ph.velX = dx;
    ph.velY = dy;
    ph.energy = e;
    ph.emitterId = emitter;
    ph.lifetime = 0.0;
    ph.flags = flags | QUANTUM_ALIVE;
    return ph;
}
