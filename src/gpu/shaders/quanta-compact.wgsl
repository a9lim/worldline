// ─── Compaction of the pools of quanta ───
// Every emitter appends to a pool (shared-emit-*.wgsl), and a culled, absorbed, decayed,
// annihilated or collapsed quantum only clears its flag, so without this the counts were
// high-water marks and a pool filled for good after its capacity in emissions. Once a frame,
// right after the culls (so the frame's decays and emissions find room; what dies later is
// packed the next frame), one workgroup packs each pool's kept entries, live and waiting, to its
// front in their order (so the result is the same every run), clears the stale tail and sets
// the count to the kept number. The live entries all sit below the cap and the waiting ones past
// it, so the live stay first; a waiting entry packed below the cap is admitted, and the rest
// wait on in the reserve. No quantum state outlives a frame by index (the claim buffers are
// cleared before each use and the trees rebuilt), so moving entries is safe.
//
// Each thread takes a contiguous chunk: it counts its kept entries, a workgroup scan gives
// each chunk its offset, the kept entries go to the scratch pool at their offsets, and after a
// storage barrier the packed range is copied back.

@group(0) @binding(0) var<storage, read_write> photons: array<Photon>;
@group(0) @binding(1) var<storage, read_write> pions: array<Pion>;
@group(0) @binding(2) var<storage, read_write> phCount: PoolCount;
@group(0) @binding(3) var<storage, read_write> piCount: PoolCount;
@group(0) @binding(4) var<storage, read_write> photonScratch: array<Photon>;
@group(0) @binding(5) var<storage, read_write> pionScratch: array<Pion>;

const CW: u32 = 256u;

fn kept(flags: u32) -> bool { return (flags & (QUANTUM_ALIVE | QUANTUM_WAITING)) != 0u; }

/** A kept entry's flags at packed slot i of a pool whose cap is cap: admitted below the cap. */
fn admitted(flags: u32, i: u32, cap: u32) -> u32 {
    if (i < cap && (flags & QUANTUM_WAITING) != 0u) { return (flags & ~QUANTUM_WAITING) | QUANTUM_ALIVE; }
    return flags;
}
var<workgroup> wgScan: array<u32, CW>;

/** Inclusive Hillis–Steele scan of each thread's count; returns this thread's exclusive offset. */
fn exclusiveOffset(lid: u32, count: u32) -> u32 {
    wgScan[lid] = count;
    workgroupBarrier();
    for (var s = 1u; s < CW; s <<= 1u) {
        var v = wgScan[lid];
        if (lid >= s) { v += wgScan[lid - s]; }
        workgroupBarrier();
        wgScan[lid] = v;
        workgroupBarrier();
    }
    return wgScan[lid] - count;
}

@compute @workgroup_size(CW)
fn compactQuanta(@builtin(local_invocation_index) lid: u32) {
    // Photons
    let nPh = min(atomicLoad(&phCount.n), arrayLength(&photons));
    let cPh = (nPh + CW - 1u) / CW;
    let aPh = min(lid * cPh, nPh);
    let bPh = min(aPh + cPh, nPh);
    var live = 0u;
    for (var i = aPh; i < bPh; i++) { if (kept(photons[i].flags)) { live++; } }
    var at = exclusiveOffset(lid, live);
    let totalPh = wgScan[CW - 1u];
    for (var i = aPh; i < bPh; i++) {
        if (kept(photons[i].flags)) { photonScratch[at] = photons[i]; at++; }
    }
    storageBarrier();
    workgroupBarrier();
    for (var i = lid; i < nPh; i += CW) {
        if (i < totalPh) {
            var p = photonScratch[i];
            p.flags = admitted(p.flags, i, MAX_PHOTONS);
            photons[i] = p;
        } else { photons[i].flags = 0u; }
    }
    workgroupBarrier();

    // Pions and leptons
    let nPi = min(atomicLoad(&piCount.n), arrayLength(&pions));
    let cPi = (nPi + CW - 1u) / CW;
    let aPi = min(lid * cPi, nPi);
    let bPi = min(aPi + cPi, nPi);
    live = 0u;
    for (var i = aPi; i < bPi; i++) { if (kept(pions[i].flags)) { live++; } }
    at = exclusiveOffset(lid, live);
    let totalPi = wgScan[CW - 1u];
    for (var i = aPi; i < bPi; i++) {
        if (kept(pions[i].flags)) { pionScratch[at] = pions[i]; at++; }
    }
    storageBarrier();
    workgroupBarrier();
    for (var i = lid; i < nPi; i += CW) {
        if (i < totalPi) {
            var p = pionScratch[i];
            p.flags = admitted(p.flags, i, PION_POOL_CAP);
            pions[i] = p;
        } else { pions[i].flags = 0u; }
    }

    if (lid == 0u) {
        atomicStore(&phCount.n, totalPh);
        atomicStore(&piCount.n, totalPi);
    }
}
