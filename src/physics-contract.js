/**
 * Shared physics contract for CPU/GPU parity.
 *
 * Keep data that defines cross-backend behavior here instead of duplicating it
 * in the CPU save path, GPU save path, and UI glue. This file is deliberately
 * declarative so future generated CPU/WGSL parity targets can use the same
 * source of truth.
 */

export const TOGGLE_KEYS = Object.freeze([
    'gravityEnabled',
    'quantaInterEnabled',
    'coulombEnabled',
    'relativityEnabled',
    'radiationEnabled',
    'blackHoleEnabled',
    'onePNEnabled',
    'yukawaEnabled',
    'dilatonEnabled',
    'expansionEnabled',
    'higgsEnabled',
]);

/**
 * The sectors Relativity brings, with no switches of their own (a9, 2026-12-30): magnetism and
 * gravitomagnetism are what Coulomb and Newton become in motion, and spin–orbit is their
 * gradients' pull on spinning bodies. Without Relativity the laws are at rest-frame order, and
 * only the external B_z acts magnetically.
 */
export function relativitySectors(s) {
    const rel = !!s.relativityEnabled;
    return {
        magnetic: rel && !!s.coulombEnabled,
        gravitomag: rel && !!s.gravityEnabled,
        spinOrbit: rel && !!(s.coulombEnabled || s.gravityEnabled),
    };
}

export const PARAMETER_KEYS = Object.freeze([
    'yukawaMu',
    'dilatonMass',
    'hubbleParam',
    'cosmoSchedule',
    'fieldDamping',
    'higgsMass',
    'extGravity',
    'extGravityAngle',
    'extElectric',
    'extElectricAngle',
    'extBz',
]);

export const GPU_PARAMETER_SLOTS = Object.freeze({
    yukawaMu: '_yukawaMu',
    dilatonMass: '_dilatonMass',
    hubbleParam: '_hubbleParam',
    cosmoSchedule: '_cosmoSchedule',
    fieldDamping: '_fieldDamping',
    higgsMass: '_higgsMass',
    extGravity: '_extGravity',
    extGravityAngle: '_extGravityAngle',
    extElectric: '_extElectric',
    extElectricAngle: '_extElectricAngle',
    extBz: '_extBz',
});

export const CONSERVATION_CONTRACTS = Object.freeze({
    saveState: Object.freeze({
        conserved: Object.freeze(['toggles', 'parameters', 'modes', 'camera']),
        cpu: 'save-load._cpuSaveState',
        gpu: 'GPUPhysics.serialize',
    }),
});
