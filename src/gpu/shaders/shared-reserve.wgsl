// ─── The reserve's drift (quanta.wgsl, quanta-tree-walk.wgsl) ───
// A quantum waiting in its pool's reserve (shared-emit-*.wgsl) drifts in a straight line and
// ages, with no lensing, absorption or decay, until the pack admits it (quanta-compact.wgsl);
// the culls take it at the same age as a live one.

/** Drift a waiting photon by dt; true if it was waiting. */
fn waitPhoton(ph: ptr<function, Photon>, dt: f32) -> bool {
    if (((*ph).flags & QUANTUM_WAITING) == 0u) { return false; }
    (*ph).posX += (*ph).velX * dt;
    (*ph).posY += (*ph).velY * dt;
    (*ph).lifetime += dt;
    return true;
}

/** Drift a waiting pion or lepton by dt at its velocity; true if it was waiting. */
fn waitPion(pi: ptr<function, Pion>, dt: f32) -> bool {
    if (((*pi).flags & QUANTUM_WAITING) == 0u) { return false; }
    let w = vec2((*pi).wX, (*pi).wY);
    let v = w / sqrt(1.0 + dot(w, w));
    (*pi).posX += v.x * dt;
    (*pi).posY += v.y * dt;
    (*pi).age += dt;
    if ((*pi).kind == 1u) { (*pi).energy += dt; }
    return true;
}
