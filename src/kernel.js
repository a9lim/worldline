// The compact kernel, the CPU copy of shared-kernel.wgsl (the two agree term for term): every
// pair law's 1/r, softened inside contact by the potential of GADGET's cubic-spline density with
// full support h, a pair's h being the sum of its bodies' radii. Exactly 1/r from contact out.

/** [K, g3, g5] at separation r for support h: the potential, −K′/r and −g3′/r (1/r, 1/r³, 3/r⁵ outside). */
export function kernel(r, h) {
    if (r >= h || h <= 0) {
        const ir = 1 / Math.max(r, 1e-30), ir2 = ir * ir;
        return [ir, ir * ir2, 3 * ir * ir2 * ir2];
    }
    const u = r / h, u2 = u * u, u3 = u2 * u;
    let K, G3, G5;
    if (u < 0.5) {
        K = 2.8 - (16 / 3) * u2 + u2 * u2 * (9.6 - 6.4 * u);
        G3 = 32 / 3 - 38.4 * u2 + 32 * u3;
        G5 = 76.8 - 96 * u;
    } else {
        const iu = 1 / u, iu3 = iu * iu * iu;
        K = 3.2 - iu / 15 - (32 / 3) * u2 + 16 * u3 - 9.6 * u2 * u2 + (32 / 15) * u2 * u3;
        G3 = 64 / 3 - 48 * u + 38.4 * u2 - (32 / 3) * u3 - iu3 / 15;
        G5 = 32 * u - 76.8 + 48 * iu - 0.2 * iu3 * iu * iu;
    }
    return [K / h, G3 / h ** 3, G5 / h ** 5];
}

/** −g5′/r (15/r⁷ outside), for a dipole force's jerk; 1/r at the centre, 0 at r = 0. */
export function kernelG7(r, h) {
    if (r >= h || h <= 0) return 15 / Math.max(r, 1e-30) ** 7;
    const u = r / h, s = 1 / h ** 7;
    if (u < 0.5) return (u > 1e-6 ? 96 / u : 0) * s;
    return (-32 / u + 48 / u ** 3 - 1 / u ** 7) * s;
}

/** The density's enclosed fraction −r²K′: 0 at the centre, 1 from contact outward. */
export function kernelEnclosed(r, h) {
    if (r >= h || h <= 0) return 1;
    const u = r / h, u3 = u * u * u;
    if (u < 0.5) return u3 * (32 / 3 - 38.4 * u * u + 32 * u3);
    return u3 * (64 / 3 - 48 * u + 38.4 * u * u - (32 / 3) * u3) - 1 / 15;
}

/**
 * The kernel's slopes against its support at fixed r, from kernel()'s k: [∂K/∂h, ∂g3/∂h] =
 * [−(K − r²g3)/h, −(3g3 − r²g5)/h], zero from contact outward. A pair's energy inside contact
 * moves with the bodies' radii, so with the mass under the Higgs.
 */
export function kernelDh(r, h, k) {
    if (r >= h || h <= 0) return [0, 0];
    return [-(k[0] - r * r * k[1]) / h, -(3 * k[1] - r * r * k[2]) / h];
}

/** Yukawa on the kernel, K·e^{−μρ} with ρ = 1/K: [K_Y, g3_Y, g5_Y] from kernel()'s k. */
export function kernelYukawa(k, mu) {
    const rho = 1 / k[0], muRho = mu * rho, e = muRho < 80 ? Math.exp(-muRho) : 0;
    return [k[0] * e, k[1] * (1 + muRho) * e, k[2] * (1 + muRho) * e + mu * mu * rho ** 3 * k[1] * k[1] * e];
}

/**
 * Yukawa's μ at a body: μ₀√(m/baseMass) under the Higgs (m_π² ∝ the quark masses, which scale as
 * the body's mass), μ₀ without it; a pair takes the two bodies' mean (shared-kernel.wgsl).
 */
export function yukawaMuOf(m, baseMass, mu0, higgsOn) {
    if (!higgsOn || !(baseMass > 0)) return mu0;
    return mu0 * Math.sqrt(Math.max(m / baseMass, 0));
}

/** A body's radius, the kernel's half-width: ∛m. */
export const bodyRadius = (m) => Math.cbrt(Math.max(m, 0));
