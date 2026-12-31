# A heavy body's Yukawa field in its own 1PN metric, to all orders in k = μM. With √−g g^{ij} = δ
# and √−g = 1 + 2U, U = M/r, the static field obeys ∇²φ = μ²(1 + 2M/r)φ − 4πq δ³; u = rφ solves
# u'' = μ²(1 + 2M/r)u, so φ = q Γ(1 + k) W_{−k,1/2}(2μr)/r (Whittaker), normalised so that rφ → q.
# A test charge's bond to it, past the seagull (its √−g₀₀), is then −g m_a m_b Γ(1+k)W(2x)/r, against
#   linear (the O(Gg) terms):   e^{−x} − k C(x)/x   (C̃ in the pair, the rest of C as the far share in M^g)
#   C̃ only in the exponent:     e^{−x} exp(−k C̃₃(x)eˣ/x) − (k/2) e^{−x}(1 − e^{−3x})  (the far share linear)
#   yh_grav:                    e^{−x} exp(−k C(x)eˣ/x)   (all of C in the exponent, the far share
#                               subtracted from it at first order)
# all per unit −g m_a m_b/r. Checks the first order (C with γ + ln 2x: an independent route to it),
# then how each resummation does at k = 0.15–0.75 (bodies of 1–5 at μ = 0.15).
import mpmath as mp
import numpy as np
from closed_forms import C
from yh_grav import Cfun


def exact(x, k):
    return mp.gamma(1 + k) * mp.whitw(-k, 0.5, 2 * x)


def linear(x, k):
    return np.exp(-x) - k * C(x) / x


def tilde_only(x, k):
    Ct = Cfun(x, 3.0)[0]
    return np.exp(-x) * np.exp(-k * Ct * np.exp(x) / x) - 0.5 * k * np.exp(-x) * (1 - np.exp(-3 * x))


def ours(x, k):
    return np.exp(-x) * np.exp(-k * C(x) * np.exp(x) / x)


print('1. first order in k: [exact(k) − e^{−x}]/k as k → 0 against −C/x')
for x in (0.2, 0.5, 1.0, 2.0, 4.0):
    d = [(float(exact(x, k)) - np.exp(-x)) / k for k in (1e-3, 5e-4)]
    print(f'   x = {x:4}: {2 * d[1] - d[0]:+.7f}   {-C(x) / x:+.7f}')

print('\n2. the bond, per unit of the flat e^{−x}: exact, linear, C̃ only in the exponent, yh_grav;'
      ' and Γ(1+k)e^{γk}, the large-x ratio exact/yh_grav')
for k in (0.15, 0.3, 0.45, 0.75):
    print(f'   k = μM = {k}   (Γ(1+k)e^(γk) = {float(mp.gamma(1 + k)) * np.exp(np.euler_gamma * k):.4f})')
    for x in (0.3, 1.0, 2.0, 3.0, 4.5, 6.0):
        e = float(exact(x, k)); E0 = np.exp(-x)
        print(f'     x = {x:3}: exact {e / E0:.4f}   linear {linear(x, k) / E0:+.4f}   C̃ only {tilde_only(x, k) / E0:+.4f}'
              f'   yh_grav {ours(x, k) / E0:.4f}')
