// ─── Emitting a pion or lepton ───
// Prepended to the shaders that emit into the pion pool; each binds `pions` and
// `piCount: PoolCount`. As for photons (shared-emit-photon.wgsl): below the cap live, past it
// waiting in the reserve, past the reserve escaped at once with its kinetic energy, momentum,
// charge and rest mass added to the pool's escapes.

fn piEscAdd(k: u32, v: f32) {
    if (v == 0.0 || v != v) { return; }
    var old = atomicLoad(&piCount.esc[k]);
    loop {
        let res = atomicCompareExchangeWeak(&piCount.esc[k], old, bitcast<u32>(bitcast<f32>(old) + v));
        if (res.exchanged) { break; }
        old = res.old_value;
    }
}

/** Emit p; false if it escaped at once. */
fn emitPion(p: Pion) -> bool {
    let slot = atomicAdd(&piCount.n, 1u);
    if (slot < PION_POOL_CAP + PION_RESERVE) {
        var q = p;
        q.flags = (q.flags & ~(QUANTUM_ALIVE | QUANTUM_WAITING))
                | select(QUANTUM_WAITING, QUANTUM_ALIVE, slot < PION_POOL_CAP);
        pions[slot] = q;
        return true;
    }
    atomicSub(&piCount.n, 1u);
    let w = vec2(p.wX, p.wY);
    piEscAdd(0u, p.mass * dot(w, w) / (sqrt(1.0 + dot(w, w)) + 1.0));
    piEscAdd(1u, p.mass * w.x);
    piEscAdd(2u, p.mass * w.y);
    piEscAdd(3u, p.charge);
    piEscAdd(4u, p.mass);
    return false;
}

/** A lepton of charge q at (x, y) with proper velocity w, born now. */
fn makeLepton(x: f32, y: f32, w: vec2<f32>, q: f32, emitter: u32) -> Pion {
    var lep: Pion;
    lep.posX = x;
    lep.posY = y;
    lep.wX = w.x;
    lep.wY = w.y;
    lep.mass = ELECTRON_MASS;
    lep.charge = q;
    lep.energy = 0.0;     // a lepton's age (quanta.wgsl)
    lep.emitterId = emitter;
    lep.age = 0.0;
    lep.flags = QUANTUM_ALIVE;
    lep.kind = 1u;
    lep._pad1 = 0u;
    return lep;
}
