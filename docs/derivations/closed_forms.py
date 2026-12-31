# The massive scalar's gravitating mass term at 1PN, closed forms against 3D quadrature.
#
#   ΔH = (μ²/4πg) ∫ U Y² d³x,  U = Σ_c m_c/s_c,  Y = g Σ_b m_b e^{−μ s_b}/s_b
#      = g μ² Σ_{c, b, b'} m_c m_b m_b' T(c; b, b'),   4π T = ∫ e^{−μ(s_b + s_b')}/(s_c s_b s_b') d³x
#
# (b, b' ordered). The pieces:
#   T(σ, R), σ = r_cb + r_cb', R = r_bb'   any c (prolate spheroidal coordinates, n = 0 Neumann term)
#   T at σ = R                              c = b, or c anywhere on the segment
#   T_self(r) = limit R → 0                 b = b' (b's own cloud in c's potential)
#   A(x) = x²[E1(2x) − e^{−2x}/2x]          b's cloud less its tail ½gμm_b² U_c(x_b) (mass renormalization)
#   C(x) = x[e^{−x}(γ + ln 2x) + e^x E1(2x)]   c = b ≠ b', both orders
#   B(x) = A + C: the renormalized two-body term, ΔH₂ = g m₁m₂(m₁ + m₂)B(μr)/r²
# Each 3D integral is estimated by Monte Carlo with a mixture of radial-exponential proposals
# centred on the singular points, which keeps every weight bounded (independent of the
# coordinates the closed forms came from). Bodies sit in the plane z = 0 as in the sim; the
# integrals are three-dimensional.
import numpy as np
from scipy.special import exp1

EG = np.euler_gamma
rng = np.random.default_rng(7)


def T_closed(sig, R, mu):
    k = mu * R
    d = sig - R
    if d <= 1e-12 * R:          # c on the segment (or at a focus)
        return (np.exp(-k) * (EG + np.log(2 * k)) + np.exp(k) * exp1(2 * k)) / (2 * k)
    return (np.exp(-k) * np.log((sig + R) / d) + np.exp(k) * exp1(mu * (sig + R)) - np.exp(-k) * exp1(mu * d)) / (2 * k)


def T_self(r, mu):
    x = mu * r
    return (1 - np.exp(-2 * x)) / (2 * mu * r) + exp1(2 * x)


def A(x):
    return x * x * (exp1(2 * x) - np.exp(-2 * x) / (2 * x))


def C(x):
    return x * (np.exp(-x) * (EG + np.log(2 * x)) + np.exp(x) * exp1(2 * x))


def B(x):
    return A(x) + C(x)


def mc(f, centres, kappa, n=4_000_000, chunks=8):
    """∫ f d³x by importance sampling from (1/J)Σ_j κ e^{−κ s_j}/(4π s_j²)."""
    J = len(centres); tot = []; centres = [np.asarray(c, float) for c in centres]
    for _ in range(chunks):
        j = rng.integers(J, size=n)
        s = rng.exponential(1 / kappa, size=n)
        u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
        x = np.stack(centres)[j] + s[:, None] * u
        q = sum(kappa * np.exp(-kappa * np.linalg.norm(x - c, axis=1)) / (4 * np.pi * np.linalg.norm(x - c, axis=1)**2)
                for c in centres) / J
        tot.append(f(x) / q)
    w = np.concatenate(tot)
    return w.mean(), w.std() / np.sqrt(len(w))


def dist(x, c):
    return np.linalg.norm(x - np.asarray(c, float), axis=1)


if __name__ == '__main__':
    print('1. B(x)/e^{−x}, the renormalized two-body term against the seagull g m₁m₂(m₁+m₂)e^{−x}/r²')
    for x in (0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 4, 6):
        print(f'   x = {x:4}: A = {A(x):+.5f}  C = {C(x):+.5f}  B = {B(x):+.5f}   B/e^-x = {B(x) / np.exp(-x):+.4f}')
    from scipy.optimize import brentq
    x0 = brentq(B, 0.05, 1.0)
    print(f'   B changes sign at x = {x0:.4f}; small x: B/(−x/2) at x = 1e-3: {B(1e-3) / (-5e-4):.4f}')

    print('\n2. Three-centre T against 3D Monte Carlo (4πT = ∫ e^{−μ(s_b+s_b\')}/(s_c s_b s_b\'))')
    mu = 0.7
    cases = [((0, 0, 0), (3, 0, 0), (1.5, 2.0, 0)),     # broadside, near
             ((0, 0, 0), (3, 0, 0), (4.2, 0.3, 0)),     # beyond b', close to the axis
             ((0, 0, 0), (3, 0, 0), (1.0, 0.1, 0)),     # nearly on the segment
             ((0, 0, 0), (1, 0, 0), (-6, 5, 0)),        # far
             ((0, 0, 0), (6, 0, 0), (3.0, 0.5, 0))]     # long pair, middle
    for b, bp, c in cases:
        b, bp, c = map(np.array, (b, bp, c)); R = np.linalg.norm(bp - b)
        sig = np.linalg.norm(c - b) + np.linalg.norm(c - bp)
        f = lambda x: np.exp(-mu * (dist(x, b) + dist(x, bp))) / (dist(x, c) * dist(x, b) * dist(x, bp))
        I, e = mc(f, [b, bp, c], mu)
        print(f'   R = {R:.2f}, σ − R = {sig - R:.3f}: MC {I / (4 * np.pi):.6f} ± {e / (4 * np.pi):.6f}   closed {T_closed(sig, R, mu):.6f}'
              f'   (dev {(I / (4 * np.pi) - T_closed(sig, R, mu)) / (e / (4 * np.pi)):+.1f}σ)')

    print('\n3. The coincident limits')
    R = 2.0
    for b, bp in (((0, 0, 0), (R, 0, 0)),):
        b, bp = map(np.array, (b, bp))
        f = lambda x: np.exp(-mu * (dist(x, b) + dist(x, bp))) / (dist(x, b)**2 * dist(x, bp))      # c = b
        I, e = mc(f, [b, bp], mu)
        print(f'   c = b: MC {I / (4 * np.pi):.6f} ± {e / (4 * np.pi):.6f}   T(R, R) {T_closed(R, R, mu):.6f}   '
              f'C(μR) = 2(μR)²T(R, R): {C(mu * R):.6f} vs {2 * (mu * R)**2 * T_closed(R, R, mu):.6f}')
    for r in (0.5, 2.0, 5.0):
        b, c = np.zeros(3), np.array([r, 0, 0])
        f = lambda x: np.exp(-2 * mu * dist(x, b)) / (dist(x, b)**2 * dist(x, c))                   # b = b'
        I, e = mc(f, [b, c], mu)
        print(f'   b = b\', r = {r}: MC {I / (4 * np.pi):.6f} ± {e / (4 * np.pi):.6f}   T_self {T_self(r, mu):.6f}'
              f'   T(σ→2r, R→0) {T_closed(2 * r, 1e-5, mu):.6f}')
        g = lambda x: np.exp(-2 * mu * dist(x, b)) / dist(x, b)**2 * (1 / dist(x, c) - 1 / r)          # less the tail
        I, e = mc(g, [b, c], mu)
        print(f'        less the tail: MC {I / (4 * np.pi):.6f} ± {e / (4 * np.pi):.6f}   A/(μr)² = E1(2x) − e^(−2x)/2x: {A(mu * r) / (mu * r)**2:.6f}')

    print('\n4. B(x) assembled from T: the m₁²m₂ coefficient, μ²r²[T_self(r) − 1/(2μr)] + 2μ²r²T(r, r)')
    for x in (0.3, 1.0, 3.0):
        r = x / mu
        asm = (mu * r)**2 * (T_self(r, mu) - 1 / (2 * mu * r)) + 2 * (mu * r)**2 * T_closed(r, r, mu)
        print(f'   x = {x}: from T {asm:.8f}   B {B(x):.8f}')
