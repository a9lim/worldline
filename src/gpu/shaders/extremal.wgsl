// ─── Extremal Charge Shedding ───
// One thread per particle, black-hole mode only. A Kerr–Newman hole whose charge passes
// √(M² − a²) would be a naked singularity, so it sheds same-sign leptons, a quantum of charge
// each, until the lightened hole can hold what is left. The area theorem that bounds a discharge
// (radiation.wgsl schwingerDischarge) has no horizon to apply to here, so each lepton leaves at
// the fixed toy speed 1/√3 in the hole's rest frame and the hole pays its whole energy: the
// remnant's mass and velocity are what remains of the hole's four-momentum, so energy, momentum
// and charge close exactly. A hole that would fall below MIN_MASS stops shedding and sheds the
// rest at later steps as it can.

@group(0) @binding(0) var<uniform> u: SimUniforms;

@group(1) @binding(0) var<storage, read_write> particles: array<ParticleState>;
@group(1) @binding(1) var<storage, read_write> particleAux: array<ParticleAux>;
@group(1) @binding(2) var<storage, read_write> derived: array<ParticleDerived>;

@group(2) @binding(0) var<storage, read_write> pions: array<Pion>;
@group(2) @binding(1) var<storage, read_write> piCount: PoolCount;

@compute @workgroup_size(256)
fn shedExtremalCharge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= u.aliveCount) { return; }
    if ((u.toggles0 & BLACK_HOLE_BIT) == 0u) { return; }

    let p = particles[pid];
    if ((p.flags & (FLAG_ALIVE | FLAG_PRESCRIBED)) != FLAG_ALIVE) { return; }

    let m = p.mass;
    if (m <= MIN_MASS) { return; }
    let d = derived[pid];
    let bodyRSq = max(d.bodyRSq, EPSILON);

    let q0 = p.charge;
    let absQ = abs(q0);
    if (absQ < CHARGE_QUANTUM - EPSILON) { return; }

    let a = abs(d.angMomentum) / m;   // a = J/M
    let qLimit = sqrt(max(m * m - a * a, 0.0));
    let targetAbs = floor((qLimit + EPSILON) / CHARGE_QUANTUM) * CHARGE_QUANTUM;
    if (absQ <= targetAbs + EPSILON) { return; }

    let sign = select(-1.0, 1.0, q0 > 0.0);
    var emitted: u32 = 0u;
    var seed = (pid * 2654435761u) ^ u.aliveCount;
    let offset = max(particleAux[pid].radius * SPAWN_OFFSET_MUL, SPAWN_OFFSET_FLOOR);
    let wHole = vec2<f32>(p.velWX, p.velWY);
    let restSpeed = 0.57735;
    let eLep = ELECTRON_MASS / sqrt(1.0 - restSpeed * restSpeed);
    let pLep = eLep * restSpeed;
    // The remnant's four-momentum in the hole's rest frame: (M, 0) less each lepton's
    var eRem = m;
    var pRem = vec2<f32>(0.0);
    var mLeft = m;
    var qLeft = absQ;
    for (var ci = 0u; ci < 64u; ci++) {
        // Stop at the first whole-quantum charge the lightened hole can hold
        let rSqLeft = pow(mLeft, 2.0 / 3.0);
        let aLeft = INERTIA_K * rSqLeft * abs(p.angW / sqrt(1.0 + p.angW * p.angW * rSqLeft));
        let limLeft = floor((sqrt(max(mLeft * mLeft - aLeft * aLeft, 0.0)) + EPSILON) / CHARGE_QUANTUM) * CHARGE_QUANTUM;
        if (qLeft <= limLeft + EPSILON) { break; }
        seed = seed * 747796405u + 2891336453u;
        let angle = f32(seed) / 4294967296.0 * TWO_PI;
        let dir = vec2<f32>(cos(angle), sin(angle));
        let e1 = eRem - eLep;
        let p1 = pRem - pLep * dir;
        let mSq1 = e1 * e1 - dot(p1, p1);
        if (e1 <= 0.0 || mSq1 < MIN_MASS * MIN_MASS) { break; }
        let lab = boostToLab(eLep, pLep * dir, wHole);
        let labDir = lab.yz / max(length(lab.yz), EPSILON);
        emitPion(makeLepton(p.posX + labDir.x * offset, p.posY + labDir.y * offset,
                            lab.yz / ELECTRON_MASS, sign * CHARGE_QUANTUM, particleAux[pid].particleId));
        eRem = e1;
        pRem = p1;
        mLeft = sqrt(mSq1);
        emitted++;
        qLeft -= CHARGE_QUANTUM;
    }
    if (emitted == 0u) { return; }

    let newMass = mLeft;
    let newCharge = q0 - sign * CHARGE_QUANTUM * f32(emitted);
    particles[pid].mass = newMass;
    if (m > EPSILON) {
        particles[pid].baseMass *= newMass / m;
    }
    // The remnant's lab momentum, its proper velocity over its mass
    let remLab = boostToLab(eRem, pRem, wHole);
    let wNew = remLab.yz / newMass;
    particles[pid].velWX = wNew.x;
    particles[pid].velWY = wNew.y;

    let newBodyRSq = pow(max(newMass, EPSILON), 2.0 / 3.0);
    let newAngVel = p.angW / sqrt(1.0 + p.angW * p.angW * newBodyRSq);
    particles[pid].charge = newCharge;
    // Under the dilaton the charge is in the mass: the mass pass keeps this mass and takes
    // baseMass from the fields (field-forces.wgsl fieldMass)
    if ((u.toggles0 & DILATON_BIT) != 0u) { particles[pid].flags |= FLAG_REBASE; }
    let newRadius = holeRadius(newMass, newCharge);
    var nd = d;
    nd.invMass = select(0.0, 1.0 / newMass, newMass > EPSILON);
    nd.radiusSq = newRadius * newRadius;
    nd.bodyRSq = newBodyRSq;
    nd.angVel = newAngVel;
    derived[pid] = nd;
    particleAux[pid].radius = newRadius;
}
