# The independent route: solve the scalar's static field equation in a weak gravitational
# background on a 3D grid, read the energy, and differentiate it in the background's strength.
#
# Static energy of the scalar sector in the 1PN isotropic metric (−(1 − 2λU)dt² + (1 + 2λU)dx²),
#   E[φ; λ] = Σ_a m_a ∫ρ_a (1 − λU)(1 + αφ) + (1/8π)∫[(∇φ)² + μ²(1 + 2λU)φ²],
# (√−g g^{ij} = δ^{ij} + O(U²), √−g = 1 + 2U), stationary in φ. With S = α Σ m_a ρ_a (1 − λU) and
# L = −∇² + μ²(1 + 2λU), the field is φ = −4π L⁻¹S, and the b–b′ interaction (both self-energies
# drop out) is E_int(λ) = −4π⟨S_b, L⁻¹ S_b′⟩. dE_int/dλ at λ = 0 by central differences of full
# solves, so nothing here assumes the Fokker argument; it tests it, with its sign and factor:
#     dE_int/dλ = seagull + 2gμ² m_b m_b′ Σ_c M_c T(c; b, b′)          (closed_forms.py)
# Sources are Gaussians of width w (scalar charges and the gravitating masses alike); outside a
# Gaussian scalar source the Yukawa field is the point field times e^{μ²w²/2}, so the point
# closed forms are compared after e^{μ²w²}, leaving an O(w²) remainder (two widths show it).
# Spectral Laplacian on a periodic box; the background U is analytic (erf/r), not solved, so the
# box's periodicity only touches the short-range scalar.
import numpy as np, scipy.fft as sf
from scipy.special import erf
from closed_forms import T_closed, C

mu, g = 1.0, 1.0; alpha = np.sqrt(g)
W = 8


def run(Lbox, n, w, bodies_b, cs, tag):
    h = Lbox / n
    ax = (np.arange(n) - n // 2) * h
    X, Y, Z = ax[:, None, None], ax[None, :, None], ax[None, None, :]
    k = 2 * np.pi * sf.fftfreq(n, d=h); kz = 2 * np.pi * sf.rfftfreq(n, d=h)
    K2 = k[:, None, None]**2 + k[None, :, None]**2 + kz[None, None, :]**2
    Ginv = 1 / (K2 + mu * mu)
    dV = h**3

    def gauss(p):
        r2 = (X - p[0])**2 + (Y - p[1])**2 + (Z - p[2])**2
        return np.exp(-r2 / (2 * w * w)) / ((2 * np.pi)**1.5 * w**3)

    U = np.zeros((n, n, n))
    for (p, M) in cs:
        s = np.sqrt((X - p[0])**2 + (Y - p[1])**2 + (Z - p[2])**2)
        U += M * np.where(s > 1e-12, erf(s / (np.sqrt(2) * w)) / np.maximum(s, 1e-300), np.sqrt(2 / np.pi) / w)
    (pb, mb), (pbp, mbp) = bodies_b
    rb, rbp = gauss(pb), gauss(pbp)

    def solve(lam, S):
        rhs = -4 * np.pi * S; phi = np.zeros_like(S)
        for it in range(200):
            new = sf.irfftn(sf.rfftn(rhs - 2 * lam * mu * mu * U * phi, workers=W) * Ginv, s=S.shape, workers=W)
            d = np.abs(new - phi).max(); phi = new
            if d < 1e-14 * np.abs(phi).max(): break
        return phi

    def Eint(lam):
        Sb = alpha * mb * rb * (1 - lam * U); Sbp = alpha * mbp * rbp * (1 - lam * U)
        phi_bp = solve(lam, Sbp)
        return (Sb * phi_bp).sum() * dV, phi_bp

    E0, phi0 = Eint(0.0)
    d = 2e-3
    Ep, _ = Eint(d); Em, _ = Eint(-d)
    dE = (Ep - Em) / (2 * d)
    # the seagull on the grid from the unperturbed field: −⟨U S_b, φ_b′⟩ − ⟨U S_b′, φ_b⟩
    phi0_b = solve(0.0, alpha * mb * rb)
    sea_grid = -((U * alpha * mb * rb * phi0).sum() + (U * alpha * mbp * rbp * phi0_b).sum()) * dV
    R = np.linalg.norm(np.subtract(pb, pbp)); KY = np.exp(-mu * R) / R; smear = np.exp(mu * mu * w * w)
    print(f'  {tag}: n = {n}, h = {h:.3f}, w = {w}')
    print(f'    E_int(0) = {E0:.6f}   point·e^(μ²w²) = {-g * mb * mbp * KY * smear:.6f}')
    return dE, sea_grid, R, smear


def run_self(Lbox, n, w, pb, mb, cs):
    """b's own cloud in c's potential: the bulk part (μ²/4π)∫Uφ_b², from E_self(λ) = ½⟨S_b, φ_b⟩."""
    h = Lbox / n; ax = (np.arange(n) - n // 2) * h
    X, Y, Z = ax[:, None, None], ax[None, :, None], ax[None, None, :]
    k = 2 * np.pi * sf.fftfreq(n, d=h); kz = 2 * np.pi * sf.rfftfreq(n, d=h)
    Ginv = 1 / (k[:, None, None]**2 + k[None, :, None]**2 + kz[None, None, :]**2 + mu * mu); dV = h**3
    U = np.zeros((n, n, n))
    for (p, M) in cs:
        s = np.sqrt((X - p[0])**2 + (Y - p[1])**2 + (Z - p[2])**2)
        U += M * np.where(s > 1e-12, erf(s / (np.sqrt(2) * w)) / np.maximum(s, 1e-300), np.sqrt(2 / np.pi) / w)
    rb = np.exp(-((X - pb[0])**2 + (Y - pb[1])**2 + (Z - pb[2])**2) / (2 * w * w)) / ((2 * np.pi)**1.5 * w**3)

    def solve(lam, S):
        rhs = -4 * np.pi * S; phi = np.zeros_like(S)
        for it in range(200):
            new = sf.irfftn(sf.rfftn(rhs - 2 * lam * mu * mu * U * phi, workers=W) * Ginv, s=S.shape, workers=W)
            dd = np.abs(new - phi).max(); phi = new
            if dd < 1e-14 * np.abs(phi).max(): break
        return phi

    def Es(lam):
        S = alpha * mb * rb * (1 - lam * U); return 0.5 * (S * solve(lam, S)).sum() * dV
    d = 2e-3
    dE = (Es(d) - Es(-d)) / (2 * d)
    S0 = alpha * mb * rb; phi0 = solve(0.0, S0)
    return dE + (U * S0 * phi0).sum() * dV        # less the (self-)seagull −⟨U S, φ⟩: the bulk alone


def richardson(ws, vs, p):
    """v(0) from v(w) = v0 + a w^p + b w^(p+1) through the three widths."""
    A = np.array([[1, w**p, w**(p + 1)] for w in ws]); return np.linalg.solve(A, np.array(vs))[0]


grid = ((160, 0.35), (224, 0.25), (288, 0.18))
print('1. three bodies: scalar charges b, b′ (no mass), a gravitating mass c (no charge); the residual is O(w²)')
pb, pbp = (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)
for pc in ((0.0, 1.5, 0.0), (2.3, 0.9, 0.0), (0.4, 0.45, 0.0)):
    tot, blk = [], []
    for (n, w) in grid:
        dE, sg, R, smear = run(16.0, n, w, [(pb, 1.0), (pbp, 1.0)], [(pc, 1.0)], f'c at {pc}')
        rcb = np.linalg.norm(np.subtract(pc, pb)); rcbp = np.linalg.norm(np.subtract(pc, pbp))
        KY = np.exp(-mu * R) / R
        sea = (1 / rcb + 1 / rcbp) * g * KY                       # m_b U_c(x_b) Y_b′(x_b) + (b ↔ b′)
        bulk = 2 * g * mu**2 * T_closed(rcb + rcbp, R, mu)
        pred = (sea + bulk) * smear
        tot.append(dE / pred); blk.append((dE - sg) / (bulk * smear))
        print(f'    dE/dλ = {dE:.6f}   closed (seagull {sea * smear:.6f} + bulk {bulk * smear:.6f}) = {pred:.6f}'
              f'   ratio {tot[-1]:.5f};  (dE − grid seagull)/closed bulk = {blk[-1]:.5f}')
    ws = [w for _, w in grid]
    print(f'    → w → 0 (w², w³): total ratio {richardson(ws, tot, 2):.4f}, bulk ratio {richardson(ws, blk, 2):.4f}')

print('\n2. two bodies, b gravitates as well (c = b): the bulk part against C(μR); the residual is O(w)')
rat = []
for (n, w) in grid:
    dE, sg, R, smear = run(16.0, n, w, [(pb, 1.0), (pbp, 1.0)], [(pb, 1.0)], 'c = b')
    bulk = g * C(mu * R) / R**2        # the m_b² m_b′ coefficient of C: c = b ≠ b′, both orders
    rat.append((dE - sg) / (bulk * smear))
    print(f'    dE/dλ − grid seagull = {dE - sg:.6f}   C(μR)·g/R² · e^(μ²w²) = {bulk * smear:.6f}   ratio {rat[-1]:.5f}')
print(f'    → w → 0 (w, w²): bulk ratio {richardson([w for _, w in grid], rat, 1):.4f}')

print('\n3. one charge b in c\'s potential: (μ²/4π)∫U_c φ_b² against g μ² m_b² M_c T_self(r); the residual is O(w)')
from closed_forms import T_self
for r in (1.0, 2.5):
    rat = []
    for (n, w) in grid:
        bulk = run_self(16.0, n, w, (0.0, 0.0, 0.0), 1.0, [((r, 0.0, 0.0), 1.0)])
        pred = g * mu**2 * T_self(r, mu) * np.exp(mu * mu * w * w)
        rat.append(bulk / pred)
        print(f'    r = {r}, w = {w}: grid {bulk:.6f}   closed {pred:.6f}   ratio {rat[-1]:.5f}')
    print(f'    → w → 0 (w, w²): ratio {richardson([w for _, w in grid], rat, 1):.4f}')
