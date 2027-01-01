// Build indirect dispatch records from active quantum counters.
// Six records, each 3 × u32: live photons, live pions/leptons, total live quanta, quanta-tree
// nodes, then each pool with its reserve (the drift, which moves the waiting quanta too).

@group(0) @binding(0) var<storage, read> phCount: array<u32>;
@group(0) @binding(1) var<storage, read> piCount: array<u32>;
@group(0) @binding(2) var<storage, read_write> dispatchArgs: array<u32>;

fn wg64(n: u32) -> u32 {
    return max(1u, (n + 63u) / 64u);
}

@compute @workgroup_size(1)
fn buildQuantumDispatchArgs() {
    let phN = min(phCount[0], MAX_PHOTONS);
    let piN = min(piCount[0], PION_POOL_CAP);
    let total = min(phN + piN, MAX_PHOTONS + PION_POOL_CAP);

    dispatchArgs[0] = wg64(phN);
    dispatchArgs[1] = 1u;
    dispatchArgs[2] = 1u;

    dispatchArgs[3] = wg64(piN);
    dispatchArgs[4] = 1u;
    dispatchArgs[5] = 1u;

    dispatchArgs[6] = wg64(total);
    dispatchArgs[7] = 1u;
    dispatchArgs[8] = 1u;

    dispatchArgs[9] = wg64(total * 2u);
    dispatchArgs[10] = 1u;
    dispatchArgs[11] = 1u;

    dispatchArgs[12] = wg64(min(phCount[0], MAX_PHOTONS + PHOTON_RESERVE));
    dispatchArgs[13] = 1u;
    dispatchArgs[14] = 1u;

    dispatchArgs[15] = wg64(min(piCount[0], PION_POOL_CAP + PION_RESERVE));
    dispatchArgs[16] = 1u;
    dispatchArgs[17] = 1u;
}
