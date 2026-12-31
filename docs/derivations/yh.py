# Reference implementation of the Yukawa Hamiltonian under Relativity (DERIVATIONS.md §9), with
# near-zone gravity's resummed H (DERIVATIONS §4, neutral, no floor, no shared well) on the
# dressed masses. N bodies in 2D on the compact kernel (a port of src/kernel.js), μ under the
# Higgs optional. Everything closed form: velocity ∂H/∂P, force −∂H/∂x and mass slope ∂H/∂m
# at fixed P; check_yh.py checks them against finite differences of H.
#
#   Y_a = g Σ_b m_b K_Y,ab                      (bare sources, the pair's mean μ)
#   M_a = m_a F(Y_a),  ν_a = m_a G(Yv_a),  Yv_a = g Σ_b m_b (1 + μ̄ρ)K_Y,ab ≥ Y_a
#   (F: 1 − Y to Y = ½, then ¼/Y; G: 1 to ½, then 1/(1 + 4(Y − ½)²)²; both C¹. CTW's test body
#    below Y = ½; G gated on Yv bounds the radial velocity coupling as well as the transverse.)
#   Φ_a = Σ_b M_b K_ab,  S = (1 + Φ/2)²,  N = 1 − Φ²/4          (gravity on, else Φ = 0)
#   h_a = (N/S)√(M_a² + P_a²/S²) − M_a + m_a + ½M_aΦ_a,   v_a = ∂h_a/∂P_a
#   H = Σ h_a − Σ_{a<b} g m_a m_b K_Y,ab
#         − Σ_{a<b} [M_a M_b v_aᵀ𝕄_ab v_b + ½ g ν_a ν_b T_ab]
#   𝕄 = −(7/2)K·1 − ½ g3 r⊗r,   T = K_Y (v_a·v_b) − g3_Y (r·v_a)(r·v_b)   (r K_Y′ n⊗n = −g3_Y r⊗r)
import numpy as np


def kernel(r, h):
    """[K, g3, g5] (kernel.js)."""
    if r >= h or h <= 0:
        ir = 1 / max(r, 1e-30)
        return np.array([ir, ir**3, 3 * ir**5])
    u = r / h; u2 = u * u; u3 = u2 * u
    if u < 0.5:
        K = 2.8 - (16 / 3) * u2 + u2 * u2 * (9.6 - 6.4 * u)
        G3 = 32 / 3 - 38.4 * u2 + 32 * u3
        G5 = 76.8 - 96 * u
    else:
        iu = 1 / u; iu3 = iu**3
        K = 3.2 - iu / 15 - (32 / 3) * u2 + 16 * u3 - 9.6 * u2 * u2 + (32 / 15) * u2 * u3
        G3 = 64 / 3 - 48 * u + 38.4 * u2 - (32 / 3) * u3 - iu3 / 15
        G5 = 32 * u - 76.8 + 48 * iu - 0.2 * iu3 * iu * iu
    return np.array([K / h, G3 / h**3, G5 / h**5])


def kernel_dh(r, h, k):
    """[∂K/∂h, ∂g3/∂h] at fixed r (kernel.js kernelDh)."""
    if r >= h or h <= 0:
        return np.zeros(2)
    return np.array([-(k[0] - r * r * k[1]) / h, -(3 * k[1] - r * r * k[2]) / h])


def kernel_yukawa(k, mu):
    rho = 1 / k[0]; x = mu * rho; e = np.exp(-x)
    return np.array([k[0] * e, k[1] * (1 + x) * e, k[2] * (1 + x) * e + mu * mu * rho**3 * k[1]**2 * e])


def yukawa_dm(k, kd, mu, dmu, dh):
    """[∂K_Y, ∂g3_Y] for a change dμ̄ of the pair's μ and dh of its support."""
    rho = 1 / k[0]; x = mu * rho; e = np.exp(-x)
    dK = -e * dmu + e * (1 + x) * kd[0] * dh
    dg3 = -k[1] * mu * rho**2 * e * dmu + ((1 + x) * e * kd[1] + k[1] * mu**2 * rho**3 * e * kd[0]) * dh
    return np.array([dK, dg3])


# The inertia's dressing F(Y), with F′: CTW's exact test body 1 − Y up to Y = ½, then ¼/Y (C¹).
def F_hinge(Y):
    lo = Y <= 0.5
    return np.where(lo, 1 - Y, 0.25 / np.maximum(Y, 0.5)), np.where(lo, -1.0, -0.25 / np.maximum(Y, 0.5)**2)

def F_pade(Y):
    return 1 / (1 + Y), -1 / (1 + Y)**2

# The velocity charges ν = m G(Y), with G′.
def G_F2(F):        # ν = M F
    def G(Y):
        f, fp = F(Y); return f * f, 2 * f * fp
    return G

def G_bare(Y):
    return np.ones_like(Y), np.zeros_like(Y)

def G_smooth(Y):    # 1 up to Y = ½, then 1/(1 + 4(Y − ½)²)² (C¹)
    d = np.maximum(Y - 0.5, 0); q = 1 + 4 * d * d
    return 1 / q**2, -16 * d / q**3


class World:
    def __init__(self, m, g=14.0, mu0=0.15, base=None, higgs=False, gravity=False, cutoff=None,
                 F=F_hinge, G=None, gate_v=True):
        self.gate_v = gate_v
        self.Ffun = F; self.Gfun = G_smooth if G is None else G
        self.m = np.asarray(m, float); self.g = g; self.mu0 = mu0
        self.base = self.m.copy() if base is None else np.asarray(base, float)
        self.higgs = higgs; self.gravity = gravity; self.cutoff = cutoff   # μ̄r < cutoff, None: no cutoff

    # -- per-body inputs that depend on the mass --
    def mus(self, m):
        return self.mu0 * np.sqrt(m / self.base) if self.higgs else np.full(len(m), self.mu0)

    def pairs(self, x, m):
        """Pair data: r = x_a − x_b, kernel, Yukawa kernel, μ̄, h, in range."""
        n = len(m); R = np.cbrt(m); mu = self.mus(m); out = {}
        for a in range(n):
            for b in range(n):
                if a == b: continue
                r = x[a] - x[b]; rl = np.hypot(*r); h = R[a] + R[b]; mb = 0.5 * (mu[a] + mu[b])
                k = kernel(rl, h); ky = kernel_yukawa(k, mb)
                on = self.cutoff is None or mb * rl < self.cutoff
                out[a, b] = dict(r=r, rl=rl, h=h, mu=mb, k=k, ky=ky, on=on)
        return out

    def state(self, x, P, m=None):
        """Every intermediate the passes produce, in pass order."""
        m = self.m if m is None else m; g = self.g; n = len(m); pr = self.pairs(x, m)
        s = dict(m=m, pr=pr, P=P)
        # pass 1: the bare Yukawa potential
        Y = np.array([sum(g * m[b] * pr[a, b]['ky'][0] for b in range(n) if b != a and pr[a, b]['on']) for a in range(n)])
        # the velocity terms' gate: Σ g m_b (1 + μ̄ρ)K_Y ≥ |the radial coefficient|, so G bounds both directions
        Yv = np.array([sum(g * m[b] * self.qv(pr[a, b])[0] for b in range(n) if b != a and pr[a, b]['on']) for a in range(n)])
        F, Fp = self.Ffun(Y); Gv, Gp = self.Gfun(Yv if self.gate_v else Y); M = m * F; nu = m * Gv
        # pass 2: gravity's potential, sourced by the dressed masses
        Phi = np.array([sum(M[b] * pr[a, b]['k'][0] for b in range(n) if b != a) for a in range(n)]) if self.gravity else np.zeros(n)
        S = (1 + Phi / 2)**2; N = 1 - Phi**2 / 4
        eps = np.sqrt(M**2 + (P**2).sum(1) / S**2)
        v = (N / S**3)[:, None] * P / eps[:, None]
        # pass 3: the pairs' velocity sums
        DG = np.zeros((n, 2)); DY = np.zeros((n, 2))
        for a in range(n):
            for b in range(n):
                if b == a: continue
                p = pr[a, b]; r = p['r']
                if self.gravity:
                    DG[a] += M[b] * (-3.5 * p['k'][0] * v[b] - 0.5 * p['k'][1] * r * (r @ v[b]))
                if p['on']:
                    DY[a] += 0.5 * g * nu[b] * (p['ky'][0] * v[b] - p['ky'][1] * r * (r @ v[b]))
        Dcal = M[:, None] * DG + nu[:, None] * DY        # −∂E_pair/∂v_a
        # ∂v/∂Φ and ∂v/∂M at fixed P
        dv_dPhi = np.zeros((n, 2)); dv_dM = np.zeros((n, 2))
        for a in range(n):
            Sa, Na, ea = S[a], N[a], eps[a]
            dS = 1 + Phi[a] / 2; dN = -Phi[a] / 2; p2 = P[a] @ P[a]
            # v = N S⁻³ P/ε,  ε² = M² + p²/S²
            deps_dS = -p2 / (Sa**3 * ea)
            dv_dS = (Na * (-3 / Sa**4) * P[a] / ea) - (Na / Sa**3) * P[a] / ea**2 * deps_dS
            dv_dN = P[a] / (Sa**3 * ea)
            dv_dPhi[a] = dv_dS * dS + dv_dN * dN
            dv_dM[a] = -(Na / Sa**3) * P[a] * M[a] / ea**3
        # λ = −∂H/∂Φ at fixed M (the body's own h and the velocity channel)
        lam = np.zeros(n); HM_own = np.zeros(n); Hnu = np.zeros(n)
        for a in range(n):
            Sa, Na, ea = S[a], N[a], eps[a]
            dS = 1 + Phi[a] / 2; dN = -Phi[a] / 2; p2 = P[a] @ P[a]
            dh_dS = -(Na / Sa**2) * ea + (Na / Sa) * (-p2 / (Sa**3 * ea))
            dh_dN = ea / Sa
            dh_dPhi = dh_dS * dS + dh_dN * dN + 0.5 * M[a]
            lam[a] = -(dh_dPhi - dv_dPhi[a] @ Dcal[a])
            HM_own[a] = (Na / Sa) * M[a] / ea - 1 + 0.5 * Phi[a] - dv_dM[a] @ Dcal[a] - v[a] @ DG[a]
            Hnu[a] = -v[a] @ DY[a]
        # pass 4: ∂H/∂M_a through the others' Φ (ζ_a = Σ_b λ_b K_ab), then the Yukawa weight Λ = ∂H/∂Y
        zeta = np.array([sum(lam[b] * pr[a, b]['k'][0] for b in range(n) if b != a) for a in range(n)]) if self.gravity else np.zeros(n)
        HM = HM_own - zeta
        if self.gate_v:
            Lam = m * Fp * HM; LamV = m * Gp * Hnu
        else:
            Lam = m * (Fp * HM + Gp * Hnu); LamV = np.zeros(n)
        s.update(Y=Y, Yv=Yv, LamV=LamV, F=F, G=Gv, M=M, nu=nu, Phi=Phi, S=S, N=N, eps=eps, v=v, DG=DG, DY=DY, Dcal=Dcal,
                 lam=lam, HM=HM, Hnu=Hnu, Lam=Lam, zeta=zeta)
        return s

    @staticmethod
    def qv(p):
        """(1 + μ̄ρ)K_Y = (K + μ̄)e^{−μ̄ρ}, with dq/dK = e(1 + μ̄ρ + μ̄²ρ²) and dq/dμ̄ = −μ̄ρe."""
        K = p['k'][0]; mu = p['mu']; rho = 1 / K; e = np.exp(-mu * rho)
        return (K + mu) * e, e * (1 + mu * rho + (mu * rho)**2), -mu * rho * e

    def H(self, x, P, m=None):
        s = self.state(x, P, m); m = s['m']; g = self.g; n = len(m); pr = s['pr']
        M, nu, Phi, S, N, eps, v = (s[k] for k in ('M', 'nu', 'Phi', 'S', 'N', 'eps', 'v'))
        E = np.sum((N / S) * eps - M + m + 0.5 * M * Phi)
        for a in range(n):
            for b in range(a + 1, n):
                p = pr[a, b]; r = p['r']
                if self.gravity:
                    E -= M[a] * M[b] * (-3.5 * p['k'][0] * (v[a] @ v[b]) - 0.5 * p['k'][1] * (r @ v[a]) * (r @ v[b]))
                if p['on']:
                    E -= g * m[a] * m[b] * p['ky'][0]
                    E -= 0.5 * g * nu[a] * nu[b] * (p['ky'][0] * (v[a] @ v[b]) - p['ky'][1] * (r @ v[a]) * (r @ v[b]))
        return E

    def velocity(self, x, P, m=None):
        """dx/dt = ∂H/∂P = v − J·𝒟, J = ∂v/∂P."""
        s = self.state(x, P, m); n = len(s['m']); out = np.zeros((n, 2))
        for a in range(n):
            Sa, Na, ea = s['S'][a], s['N'][a], s['eps'][a]; Pa = P[a]
            J = (Na / Sa**3) * (np.eye(2) / ea - np.outer(Pa, Pa) / (Sa**2 * ea**3))
            out[a] = s['v'][a] - J @ s['Dcal'][a]
        return out

    def force(self, x, P, m=None):
        """−∂H/∂x at fixed P: one Yukawa and one gravity coefficient per pair, plus the pairs' terms at fixed v."""
        s = self.state(x, P, m); m = s['m']; g = self.g; n = len(m); pr = s['pr']
        M, nu, v, lam, Lam, LamV = s['M'], s['nu'], s['v'], s['lam'], s['Lam'], s['LamV']
        f = np.zeros((n, 2))
        for c in range(n):
            for b in range(n):
                if b == c: continue
                p = pr[c, b]; r = p['r']; k = p['k']; ky = p['ky']        # r = x_c − x_b
                if p['on']:
                    Xi = g * (m[c] * m[b] - Lam[b] * m[c] - Lam[c] * m[b])
                    f[c] += -ky[1] * r * Xi
                    if self.gate_v:     # through the gate: −Σ Λv ∂Yv/∂x, ∇q = (dq/dK)(−g3 r)
                        f[c] += g * (LamV[b] * m[c] + LamV[c] * m[b]) * self.qv(p)[1] * k[1] * r
                    # −∂/∂x_c of −½gνν T at fixed v: +½gνν ∇T
                    vc, vb = v[c], v[b]
                    gradT = -ky[1] * r * (vc @ vb) + ky[2] * r * (r @ vc) * (r @ vb) - ky[1] * (vc * (r @ vb) + vb * (r @ vc))
                    f[c] += 0.5 * g * nu[c] * nu[b] * gradT
                if self.gravity:
                    f[c] += -k[1] * r * (lam[b] * M[c] + lam[c] * M[b])
                    vc, vb = v[c], v[b]
                    gradQ = -3.5 * (-k[1] * r) * (vc @ vb) - 0.5 * (-k[2] * r * (r @ vc) * (r @ vb) + k[1] * (vc * (r @ vb) + vb * (r @ vc)))
                    f[c] += M[c] * M[b] * gradQ
        return f

    def dHdm(self, x, P, m=None):
        """∂H/∂m at fixed x, P: the Higgs's charge per unit m′(φ)."""
        s = self.state(x, P, m); m = s['m']; g = self.g; n = len(m); pr = s['pr']
        M, nu, v, lam, Lam, F, G, HM, Hnu, LamV = (s[k] for k in ('M', 'nu', 'v', 'lam', 'Lam', 'F', 'G', 'HM', 'Hnu', 'LamV'))
        mu = self.mus(m); R = np.cbrt(m)
        out = 1 + F * HM + G * Hnu
        for c in range(n):
            dmu_c = (mu[c] / (2 * m[c]) if self.higgs else 0.0) * 0.5     # ∂μ̄/∂m_c = μ_c/4m_c
            dR_c = R[c] / (3 * m[c])
            for b in range(n):
                if b == c: continue
                p = pr[c, b]; r = p['r']; k = p['k']; ky = p['ky']
                kd = kernel_dh(p['rl'], p['h'], k)
                if p['on']:
                    dY = yukawa_dm(k, kd, p['mu'], dmu_c, dR_c)          # [∂K_Y, ∂g3_Y]/∂m_c
                    out[c] += g * ky[0] * (Lam[b] - m[b])
                    out[c] += g * dY[0] * (Lam[c] * m[b] + Lam[b] * m[c] - m[c] * m[b])
                    out[c] -= 0.5 * g * nu[c] * nu[b] * (dY[0] * (v[c] @ v[b]) - dY[1] * (r @ v[c]) * (r @ v[b]))
                    if self.gate_v:
                        q, dqK, dqmu = self.qv(p)
                        out[c] += g * q * LamV[b]
                        out[c] += g * (dqmu * dmu_c + dqK * kd[0] * dR_c) * (LamV[c] * m[b] + LamV[b] * m[c])
                if self.gravity:
                    out[c] -= (lam[c] * M[b] + lam[b] * M[c]) * kd[0] * dR_c
                    out[c] -= M[c] * M[b] * (-3.5 * kd[0] * (v[c] @ v[b]) - 0.5 * kd[1] * (r @ v[c]) * (r @ v[b])) * dR_c
        return out
