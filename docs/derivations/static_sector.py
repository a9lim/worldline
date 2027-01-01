"""
Yukawa's static sector at strong coupling: closed forms against the self-consistent scalar.

The scalar couples to each body's mass with its own dressing, m_a(φ) = m_a e^{−Φ_a}, so a body's
charge is its dressed mass ("the charge is the mass, whatever dresses it"). With C_ab = g K_ab the
static energy is the stationary value of

    F(s) = Σ_a m_a e^{−Φ̃_a} + ½ Σ_{a≠b} C_ab s_a s_b,    Φ̃_a = Σ_b C_ab s_b,

reached at s_a = m_a e^{−Φ̃_a} (the dressed masses), where F = Σ_a M_a (1 + ½Φ_a). Candidates:

    linear   Σ m_a − Σ_{a<b} C_ab m_a m_b              (CTW's theory; exactly pairwise)
    bare     F(m) = Σ m_a e^{−Φ_a} + ½Σ m_a Φ_a         (test body in bare potentials, §4's form)
    W        F(s), s_a = m_a W(Φ_a)/Φ_a                  (trial charges from the bare potential)

with Φ_a = Σ_b C_ab m_b the bare potential. Checks: exactness for equal pairs, test bodies and
symmetric crowds; the error's order in g; the pair force's sign along r for mass ratios 1 to 100;
∂E/∂m; random clusters of 3 to 8 bodies. K = 1/r here (the kernel only changes K's values).
"""
import numpy as np
from scipy.special import lambertw

rng = np.random.default_rng(7)


def sigma(x):
    """W(x)/x, 1 at 0."""
    x = np.asarray(x, float)
    out = np.ones_like(x)
    nz = x > 1e-12
    out[nz] = np.real(lambertw(x[nz])) / x[nz]
    return out


def Cmat(X, g):
    d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return g / d


def exact(m, C):
    """The self-consistent dressed masses by damped Newton on Φ = C (m e^{−Φ}); returns E, Φ, M."""
    phi = C @ m
    phi = np.log1p(phi)            # a start inside the basin
    for _ in range(200):
        M = m * np.exp(-phi)
        R = phi - C @ M
        J = np.eye(len(m)) + C * M[None, :]
        step = np.linalg.solve(J, R)
        t = 1.0
        while t > 1e-4 and np.linalg.norm(phi - t * step - C @ (m * np.exp(-(phi - t * step)))) > np.linalg.norm(R) * (1 - 0.3 * t):
            t *= 0.5
        phi = phi - t * step
        if np.linalg.norm(step) < 1e-14:
            break
    M = m * np.exp(-phi)
    assert np.linalg.norm(phi - C @ M) < 1e-11, "no convergence"
    return np.sum(M * (1 + 0.5 * phi)), phi, M


def F(s, m, C):
    pt = C @ s
    return np.sum(m * np.exp(-pt)) + 0.5 * s @ C @ s


def E_linear(m, C):
    return np.sum(m) - 0.5 * m @ C @ m


def E_bare(m, C):
    return F(m, m, C)


def E_W(m, C):
    return F(m * sigma(C @ m), m, C)


CANDS = {"linear": E_linear, "bare": E_bare, "W": E_W}

# ── 1. Exact cases ──────────────────────────────────────────────────────────────────────────
print("1. exactness (|E − E_exact|):")
for name, X, m in [
    ("equal pair, x = 5", np.array([[0, 0], [1, 0]], float), np.array([1.0, 1.0])),
    ("equal triangle", np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]]), np.ones(3)),
    ("square", np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), np.ones(4)),
]:
    C = Cmat(X, 5.0)
    Ee = exact(m, C)[0]
    print(f"   {name:22s}" + "".join(f"  {k} {abs(f(m, C) - Ee):.2e}" for k, f in CANDS.items()))
# test body: m_a → 0 beside a unit mass, at x = g m_b / r from 0.5 to 8
for x in [0.5, 2.0, 8.0]:
    X = np.array([[0, 0], [1, 0]], float)
    m = np.array([1.0, 1e-7])
    C = Cmat(X, x)
    Ee = exact(m, C)[0]
    print(f"   test body x = {x:<4}      " + "".join(f"  {k} {abs(f(m, C) - Ee) / m[1]:.2e}" for k, f in CANDS.items())
          + "   (per test mass)")

# ── 2. Order of the error in g: three random bodies, E − E_exact against g ─────────────────
print("2. error order in the coupling (three unequal bodies at random places; slope of log|ΔE| vs log g):")
X = rng.normal(size=(3, 2))
m = np.array([1.0, 0.4, 0.15])
gs = np.array([1e-3, 2e-3, 4e-3])
for k, f in CANDS.items():
    err = [abs(f(m, Cmat(X, g)) - exact(m, Cmat(X, g))[0]) for g in gs]
    print(f"   {k:7s} slopes {np.diff(np.log(err)) / np.diff(np.log(gs))}")

# ── 3. The pair's force along r, mass ratios 1..100, x_max = g·m₁/r_min up to 50 ──────────────
print("3. isolated pairs: smallest dE/dr over r (negative = repulsive somewhere), binding/Σm at the closest point:")
for q in [1.0, 0.5, 0.2, 0.05, 0.01]:
    m = np.array([1.0, q])
    rs = np.geomspace(0.28, 200, 1500)   # g = 14: x₁ = 14 q/r up to 50 q, x₂ = 14/r up to 50
    rows = {}
    for k, f in list(CANDS.items()) + [("exact", lambda m, C: exact(m, C)[0])]:
        E = np.array([f(m, Cmat(np.array([[0, 0], [r, 0]]), 14.0)) for r in rs])
        dEdr = np.gradient(E, rs)
        rows[k] = (dEdr.min(), (np.sum(m) - E[0]) / np.sum(m))
    print(f"   m₂/m₁ = {q:<5}" + "".join(f"  {k} [{v[0]:+.1e}, {v[1]:.3f}]" for k, v in rows.items()))

# ── 4. ∂E/∂m_a (positions fixed), by finite difference, for the light body of a pair ────────
print("4. ∂E/∂m of the lighter body (pair 1 : 0.2 at g = 14), against e^{−Φ_a}, the exact theory's:")
for r in [40, 10, 4, 1.5, 0.5]:
    C = Cmat(np.array([[0, 0], [r, 0]], float), 14.0)
    m = np.array([1.0, 0.2])
    h = 1e-6
    out = []
    for k, f in list(CANDS.items()) + [("exact", lambda m, C: exact(m, C)[0])]:
        dm = np.array([0, h])
        out.append(f"{k} {(f(m + dm, C) - f(m - dm, C)) / (2 * h):+.4f}")
    print(f"   r = {r:<4} e^{{−Φ}} = {np.exp(-exact(m, C)[1][1]):.4f}   " + "  ".join(out))

# ── 5. Random clusters: relative binding error and the sign of every pair's radial force ────
print("5. random clusters, N = 3..8, masses 0.05..5, g = 14 (the strong-coupling regime), unit-scale boxes:")
worst = {k: 0.0 for k in CANDS}
repulsive = {k: 0 for k in CANDS}
trials = 0; unsolved = 0
for N in range(3, 9):
    for _ in range(40):
        X = rng.uniform(-1, 1, size=(N, 2)) * rng.choice([2, 5, 20, 60])
        m = np.exp(rng.uniform(np.log(0.05), np.log(5), size=N))
        C = Cmat(X, 14.0)
        try:
            with np.errstate(over='ignore', invalid='ignore'):
                Ee, _, _ = exact(m, C)
        except (AssertionError, np.linalg.LinAlgError):
            unsolved += 1; continue          # no self-consistent state found from the start used
        bind = np.sum(m) - Ee
        trials += 1
        for k, f in CANDS.items():
            worst[k] = max(worst[k], abs(f(m, C) - Ee) / bind)
            # the radial derivative along each pair's separation, scaled about the pair's midpoint
            a, b = rng.choice(N, 2, replace=False)
            d = X[a] - X[b]
            eps = 1e-5 * np.linalg.norm(d)
            Xp, Xm = X.copy(), X.copy()
            Xp[a] += eps * d / np.linalg.norm(d)
            Xm[a] -= eps * d / np.linalg.norm(d)
            if f(m, Cmat(Xp, 14.0)) - f(m, Cmat(Xm, 14.0)) < 0:
                repulsive[k] += 1
print(f"   {unsolved} of {trials + unsolved} clusters: damped Newton found no self-consistent state")
print(f"   {trials} clusters; worst |E − E_exact|/binding: " + ", ".join(f"{k} {v:.3f}" for k, v in worst.items()))
print("   pairs pushed apart (one random pair per cluster): " + ", ".join(f"{k} {v}" for k, v in repulsive.items()))
