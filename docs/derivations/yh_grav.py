# The adopted Yukawa Hamiltonian under Relativity (DERIVATIONS.md §9, yh.py) with the massive
# scalar's gravitating mass at 1PN (§9, The scalar's mass term). The additions to yh.World:
#
#   Z_a = g Σ_b m_b μ̄ e^{−μ̄ρ}          (per body, in the Y pass; ρ = 1/K on the compact kernel)
#   W_a = Y_a + ½Z_a,   M^g_a = m_a F(W_a)   gravity's charge (source and test mass); inertia stays M = m F(Y)
#   Φ_a = Σ_b M^g_b K_ab
#   h_a = (N/S)√(M_a² + P_a²/S²) − M_a + m_a + (M^g_a − M_a)(N/S − 1) + ½ M^g_a Φ_a
#   H  += Σ_{a<b} g (m_a² M^g_b + m_b² M^g_a) u_A − g m_a m_b K_Y (e^{−ε} − 1 + ε_Z),   u_f = K² f(μ̄ρ),
#         ε_ab = (M^g_a + M^g_b)(u_C̃ + u_Z)/K_Y = (M^g_a + M^g_b) K C(μ̄ρ) e^{μ̄ρ}: the bond's range in
#         proper distance, all of C exponentiated (whittaker.py: the exact field of a heavy body);
#         ε_Z = (M^g_a + M^g_b) u_Z/K_Y, u_Z = K² (x/2)e^{−x}(1 − e^{−κx}), the share of C that M^g's
#         ½Z already carries at first order. resum_C=False: + g m_a m_b (M^g_a + M^g_b) u_C̃, linear.
#   H  += Σ_{a<b} (δ_a M_b + M_a δ_b) K e^{−κμ̄ρ},   δ = M^g − M  (the clouds' charge, spread: κ = 3)
#   A(x) = x²E1(2x) − (x/2)e^{−2x},   C̃(x) = x e^{−x}(γ + ln 2x) + x eˣE1(2x) − (x/2)e^{−x}(1 − e^{−κx})
#
# At O(G g) with F = 1 − W this is the seagull Σ m_aΦ_aY_a, the far three-body share
# ½Σ_a m_aZ_a Σ_c m_c(1 − e^{−κμ̄r})/r (each pair's cloud charge at its ends, seen through a
# kernel that spreads it over ~1/κμ̄; κ = None is the bare trapezoid, point charges at the ends)
# and the exact two-body remainder. The bond's exponent, the split of M^g from M, F(W) past W = ½
# and κ = 3 are choices (§9, Choices).
# force() and dHdm() are closed form; check_grav.py checks them against finite differences of H.
import numpy as np
from scipy.special import exp1
import yh
from yh import kernel, kernel_dh, kernel_yukawa, yukawa_dm, F_hinge, G_smooth

EG = np.euler_gamma


def Afun(x):
    e2 = np.exp(-2 * x); E = exp1(2 * x)
    return x * x * E - 0.5 * x * e2, 2 * x * E - 0.5 * e2


def Cfun(x, kappa=None):
    """C̃ = C − (x/2)e^{−x}(1 − e^{−κx}) and its derivative (κ = None: the point form, 1 − e^{−κx} → 1)."""
    e = np.exp(-x); L = EG + np.log(2 * x); E = np.exp(x) * exp1(2 * x)
    C = x * e * L + x * E; Cp = (1 - x) * e * L + (1 + x) * E
    s, sp_ = (1.0, 0.0) if kappa is None else (1 - np.exp(-kappa * x), kappa * np.exp(-kappa * x))
    return C - 0.5 * x * e * s, Cp - 0.5 * (1 - x) * e * s - 0.5 * x * e * sp_


def Zshare(x, kappa=None):
    """(x/2)e^{−x}(1 − e^{−κx}), C − C̃, and its derivative."""
    e = np.exp(-x)
    s, sp_ = (1.0, 0.0) if kappa is None else (1 - np.exp(-kappa * x), kappa * np.exp(-kappa * x))
    return 0.5 * x * e * s, 0.5 * (1 - x) * e * s + 0.5 * x * e * sp_


def u_of(f, K, mu):
    """u = K² f(μ/K): value, du/dK, du/dμ."""
    x = mu / K; F, Fp = f(x)
    return K * K * F, 2 * K * F - mu * Fp, K * Fp


def z_of(K, mu):
    """z = μ e^{−μ/K}: value, dz/dK, dz/dμ."""
    rho = 1 / K; e = np.exp(-mu * rho)
    return mu * e, mu * mu * rho * rho * e, e * (1 - mu * rho)


class World(yh.World):
    def __init__(self, *a, bulk=True, split=True, kappa=3.0, resum_C=True, **k):
        super().__init__(*a, **k)
        self.resum_C = resum_C    # the C part as the bond's exponent (True) or linear
        self.bulk = bulk          # the μ²φ² terms (Z and the pair remainder)
        self.split = split        # gravity's charge m F(Y + ½Z), inertia m F(Y)
        self.kappa = kappa        # the clouds' spread (None: point charges at the ends)

    def state(self, x, P, m=None):
        m = self.m if m is None else m; g = self.g; n = len(m); pr = self.pairs(x, m)
        s = dict(m=m, pr=pr, P=P)
        for p in pr.values():
            K = p['k'][0]
            p['z'] = z_of(K, p['mu']); p['uA'] = u_of(Afun, K, p['mu'])
            kap = self.kappa if self.split else 0.0          # without the split no Z, so the full C
            p['uC'] = u_of(lambda x: Cfun(x, kap), K, p['mu'])
            p['uZ'] = u_of(lambda x: Zshare(x, kap), K, p['mu'])
            if self.kappa is not None and self.split:                   # q = K e^{−κμ̄/K}
                e = np.exp(-kap * p['mu'] / K)
                p['q'] = (K * e, e * (1 + kap * p['mu'] / K), -kap * e)
        on = lambda a, b: pr[a, b]['on']
        Y = np.array([sum(g * m[b] * pr[a, b]['ky'][0] for b in range(n) if b != a and on(a, b)) for a in range(n)])
        Yv = np.array([sum(g * m[b] * self.qv(pr[a, b])[0] for b in range(n) if b != a and on(a, b)) for a in range(n)])
        Z = np.array([sum(g * m[b] * pr[a, b]['z'][0] for b in range(n) if b != a and on(a, b)) for a in range(n)]) \
            if self.bulk else np.zeros(n)
        F, Fp = self.Ffun(Y); Gv, Gp = self.Gfun(Yv if self.gate_v else Y); M = m * F; nu = m * Gv
        W = Y + 0.5 * Z
        if self.split:
            Fg, Fgp = self.Ffun(W)
        else:                     # one mass: M^g = M (then Z enters nowhere but the remainder)
            Fg, Fgp = F, Fp
        Mg = m * Fg
        Phi = np.array([sum(Mg[b] * pr[a, b]['k'][0] for b in range(n) if b != a) for a in range(n)]) if self.gravity else np.zeros(n)
        S = (1 + Phi / 2)**2; N = 1 - Phi**2 / 4
        eps = np.sqrt(M**2 + (P**2).sum(1) / S**2)
        v = (N / S**3)[:, None] * P / eps[:, None]
        DG = np.zeros((n, 2)); DY = np.zeros((n, 2))
        for a in range(n):
            for b in range(n):
                if b == a: continue
                p = pr[a, b]; r = p['r']
                if self.gravity:
                    DG[a] += M[b] * (-3.5 * p['k'][0] * v[b] - 0.5 * p['k'][1] * r * (r @ v[b]))
                if p['on']:
                    DY[a] += 0.5 * g * nu[b] * (p['ky'][0] * v[b] - p['ky'][1] * r * (r @ v[b]))
        Dcal = M[:, None] * DG + nu[:, None] * DY
        dv_dPhi = np.zeros((n, 2)); dv_dM = np.zeros((n, 2))
        lam = np.zeros(n); HM = np.zeros(n); HMg = np.zeros(n); Hnu = np.zeros(n); rem_Mg = np.zeros(n)
        sm_Mg = np.zeros(n); sm_M = np.zeros(n)
        if self.gravity and self.bulk:
            for a in range(n):
                for b in range(n):
                    if b != a and on(a, b):
                        p = pr[a, b]; p['fC'] = self.fC(p, Mg[a] + Mg[b])
                        rem_Mg[a] += g * m[b]**2 * p['uA'][0] - g * m[a] * m[b] * p['fC'][1]
                        if 'q' in p:
                            sm_Mg[a] += M[b] * pr[a, b]['q'][0]
                            sm_M[a] += (Mg[b] - 2 * M[b]) * pr[a, b]['q'][0]
        for a in range(n):
            Sa, Na, ea = S[a], N[a], eps[a]
            dS = 1 + Phi[a] / 2; dN = -Phi[a] / 2; p2 = P[a] @ P[a]
            deps_dS = -p2 / (Sa**3 * ea)
            dv_dS = (Na * (-3 / Sa**4) * P[a] / ea) - (Na / Sa**3) * P[a] / ea**2 * deps_dS
            dv_dN = P[a] / (Sa**3 * ea)
            dv_dPhi[a] = dv_dS * dS + dv_dN * dN
            dv_dM[a] = -(Na / Sa**3) * P[a] * M[a] / ea**3
            dh_dS = -(Na / Sa**2) * ea + (Na / Sa) * (-p2 / (Sa**3 * ea))
            dNS = (dN * Sa - Na * dS) / Sa**2                     # d(N/S)/dΦ
            dh_dPhi = dh_dS * dS + (ea / Sa) * dN + (Mg[a] - M[a]) * dNS + 0.5 * Mg[a]
            lam[a] = -(dh_dPhi - dv_dPhi[a] @ Dcal[a])
            HM[a] = (Na / Sa) * (M[a] / ea - 1) - dv_dM[a] @ Dcal[a] - v[a] @ DG[a]
            Hnu[a] = -v[a] @ DY[a]
        zeta = np.array([sum(lam[b] * pr[a, b]['k'][0] for b in range(n) if b != a) for a in range(n)]) if self.gravity else np.zeros(n)
        HMg = (N / S - 1) + 0.5 * Phi + rem_Mg - zeta + sm_Mg
        HM = HM + sm_M
        LamV = m * Gp * Hnu if self.gate_v else np.zeros(n)
        if self.split:
            Lam = m * (Fp * HM + Fgp * HMg); LamZ = 0.5 * m * Fgp * HMg
        else:
            Lam = m * Fp * (HM + HMg); LamZ = np.zeros(n)
        if not self.gate_v:
            Lam = Lam + m * Gp * Hnu
        s.update(Y=Y, Yv=Yv, Z=Z, W=W, F=F, Fg=Fg, G=Gv, M=M, Mg=Mg, nu=nu, Phi=Phi, S=S, N=N, eps=eps, v=v, DG=DG, DY=DY,
                 Dcal=Dcal, lam=lam, HM=HM, HMg=HMg, Hnu=Hnu, Lam=Lam, LamV=LamV, LamZ=LamZ, zeta=zeta)
        return s

    def fC(self, p, Sg):
        """f = K_Y(e^{−ε} − 1 + ε_Z), Σ = M^g_a + M^g_b, so H ∋ −g m_a m_b f; with ∂f/∂Σ, ∂f/∂K, ∂f/∂μ̄."""
        K = p['k'][0]; mu = p['mu']; e = np.exp(-mu / K)
        KY, KYK, KYmu = K * e, e * (1 + mu / K), -e
        uC, uCK, uCmu = p['uC']
        if not self.resum_C:
            return -Sg * uC, -uC, -Sg * uCK, -Sg * uCmu
        uZ, uZK, uZmu = p['uZ']; w, wK, wmu = uC + uZ, uCK + uZK, uCmu + uZmu      # w = K² C
        eps = Sg * w / KY; ee = np.exp(-eps)
        epsK = Sg * (wK * KY - w * KYK) / KY**2; epsmu = Sg * (wmu * KY - w * KYmu) / KY**2
        return (KY * (ee - 1) + Sg * uZ, -w * ee + uZ,
                KYK * (ee - 1) - KY * ee * epsK + Sg * uZK, KYmu * (ee - 1) - KY * ee * epsmu + Sg * uZmu)

    def H(self, x, P, m=None):
        s = self.state(x, P, m); m = s['m']; g = self.g; n = len(m); pr = s['pr']
        M, Mg, nu, Phi, S, N, eps, v = (s[k] for k in ('M', 'Mg', 'nu', 'Phi', 'S', 'N', 'eps', 'v'))
        E = np.sum((N / S) * eps - M + m + (Mg - M) * (N / S - 1) + 0.5 * Mg * Phi)
        for a in range(n):
            for b in range(a + 1, n):
                p = pr[a, b]; r = p['r']
                if self.gravity:
                    E -= M[a] * M[b] * (-3.5 * p['k'][0] * (v[a] @ v[b]) - 0.5 * p['k'][1] * (r @ v[a]) * (r @ v[b]))
                if p['on']:
                    E -= g * m[a] * m[b] * p['ky'][0]
                    E -= 0.5 * g * nu[a] * nu[b] * (p['ky'][0] * (v[a] @ v[b]) - p['ky'][1] * (r @ v[a]) * (r @ v[b]))
                    if self.gravity and self.bulk:
                        E += g * (m[a]**2 * Mg[b] + m[b]**2 * Mg[a]) * p['uA'][0] - g * m[a] * m[b] * p['fC'][0]
                        if 'q' in p:
                            E += (Mg[a] * M[b] + M[a] * Mg[b] - 2 * M[a] * M[b]) * p['q'][0]
        return E

    def force(self, x, P, m=None):
        s = self.state(x, P, m); m = s['m']; g = self.g; n = len(m); pr = s['pr']
        M, Mg, nu, v, lam, Lam, LamV, LamZ = (s[k] for k in ('M', 'Mg', 'nu', 'v', 'lam', 'Lam', 'LamV', 'LamZ'))
        f = np.zeros((n, 2))
        for c in range(n):
            for b in range(n):
                if b == c: continue
                p = pr[c, b]; r = p['r']; k = p['k']; ky = p['ky']
                if p['on']:
                    Xi = g * (m[c] * m[b] - Lam[b] * m[c] - Lam[c] * m[b])
                    f[c] += -ky[1] * r * Xi
                    if self.gate_v:
                        f[c] += g * (LamV[b] * m[c] + LamV[c] * m[b]) * self.qv(p)[1] * k[1] * r
                    vc, vb = v[c], v[b]
                    gradT = -ky[1] * r * (vc @ vb) + ky[2] * r * (r @ vc) * (r @ vb) - ky[1] * (vc * (r @ vb) + vb * (r @ vc))
                    f[c] += 0.5 * g * nu[c] * nu[b] * gradT
                    if self.bulk:          # Z through W: −Λz ∂Z/∂x, ∇z = −(dz/dK) g3 r
                        f[c] += g * (LamZ[c] * m[b] + LamZ[b] * m[c]) * p['z'][1] * k[1] * r
                        if self.gravity:   # the remainder at fixed M^g: −∇u = (du/dK) g3 r
                            f[c] += g * (m[c]**2 * Mg[b] + m[b]**2 * Mg[c]) * p['uA'][1] * k[1] * r
                            f[c] -= g * m[c] * m[b] * p['fC'][2] * k[1] * r
                            if 'q' in p:
                                f[c] += (Mg[c] * M[b] + M[c] * Mg[b] - 2 * M[c] * M[b]) * p['q'][1] * k[1] * r
                if self.gravity:
                    f[c] += -k[1] * r * (lam[b] * Mg[c] + lam[c] * Mg[b])
                    vc, vb = v[c], v[b]
                    gradQ = -3.5 * (-k[1] * r) * (vc @ vb) - 0.5 * (-k[2] * r * (r @ vc) * (r @ vb) + k[1] * (vc * (r @ vb) + vb * (r @ vc)))
                    f[c] += M[c] * M[b] * gradQ
        return f

    def dHdm(self, x, P, m=None):
        s = self.state(x, P, m); m = s['m']; g = self.g; n = len(m); pr = s['pr']
        M, Mg, nu, v, lam, Lam, F, Fg, G, HM, HMg, Hnu, LamV, LamZ = (s[k] for k in
            ('M', 'Mg', 'nu', 'v', 'lam', 'Lam', 'F', 'Fg', 'G', 'HM', 'HMg', 'Hnu', 'LamV', 'LamZ'))
        mu = self.mus(m); R = np.cbrt(m)
        if self.split:
            out = 1 + F * HM + Fg * HMg + G * Hnu
        else:
            out = 1 + F * (HM + HMg) + G * Hnu
        for c in range(n):
            dmu_c = (mu[c] / (2 * m[c]) if self.higgs else 0.0) * 0.5     # ∂μ̄/∂m_c
            dR_c = R[c] / (3 * m[c])
            for b in range(n):
                if b == c: continue
                p = pr[c, b]; r = p['r']; k = p['k']; ky = p['ky']
                kd = kernel_dh(p['rl'], p['h'], k); dK = kd[0] * dR_c          # ∂K/∂m_c through the support
                if p['on']:
                    dY = yukawa_dm(k, kd, p['mu'], dmu_c, dR_c)
                    out[c] += g * ky[0] * (Lam[b] - m[b])
                    out[c] += g * dY[0] * (Lam[c] * m[b] + Lam[b] * m[c] - m[c] * m[b])
                    out[c] -= 0.5 * g * nu[c] * nu[b] * (dY[0] * (v[c] @ v[b]) - dY[1] * (r @ v[c]) * (r @ v[b]))
                    if self.gate_v:
                        q, dqK, dqmu = self.qv(p)
                        out[c] += g * q * LamV[b]
                        out[c] += g * (dqmu * dmu_c + dqK * kd[0] * dR_c) * (LamV[c] * m[b] + LamV[b] * m[c])
                    if self.bulk:
                        z, dzK, dzmu = p['z']
                        out[c] += g * z * LamZ[b]
                        out[c] += g * (dzmu * dmu_c + dzK * dK) * (LamZ[c] * m[b] + LamZ[b] * m[c])
                        if self.gravity:
                            uA, uAK, uAmu = p['uA']; fC, fS, fK, fmu = p['fC']
                            out[c] += g * 2 * m[c] * Mg[b] * uA - g * m[b] * fC
                            out[c] += g * (m[c]**2 * Mg[b] + m[b]**2 * Mg[c]) * (uAmu * dmu_c + uAK * dK)
                            out[c] -= g * m[c] * m[b] * (fK * dK + fmu * dmu_c)
                            if 'q' in p:
                                q, qK, qmu = p['q']
                                out[c] += (Mg[c] * M[b] + M[c] * Mg[b] - 2 * M[c] * M[b]) * (qmu * dmu_c + qK * dK)
                if self.gravity:
                    out[c] -= (lam[c] * Mg[b] + lam[b] * Mg[c]) * dK
                    out[c] -= M[c] * M[b] * (-3.5 * kd[0] * (v[c] @ v[b]) - 0.5 * kd[1] * (r @ v[c]) * (r @ v[b])) * dR_c
        return out
