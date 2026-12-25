"""Step 2.2: three elastic material laws. Stress is in N/mm2, stiffness inputs are in kPa.
Every law is shape energy + (lam / 2) ln(J)^2, and all three agree at very small strain:
  neo_hookean  (mu / 2) k                      with k = I1 - 3 - 2 ln(J)
  yeoh         (mu / 2) k + c2 mu k^2          stiffens as it stretches
  ogden        (2 mu / a^2) sum(s^a - 1 - a ln(s))   s = the 3 principal stretches"""
from dataclasses import dataclass

import numpy as np

from tools import config

LAWS = ("neo_hookean", "yeoh", "ogden")
EYE = np.eye(3)


@dataclass(frozen=True)
class Material:
    law: str
    mu: float
    lam: float
    c2: float = 0.0
    alpha: float = 2.0


def make(law, shear_kpa, poisson, c2=None, alpha=None):
    """Material from kPa. Missing Yeoh and Ogden numbers come from ranges.yaml."""
    if law not in LAWS:
        raise ValueError(f"unknown law {law}")
    if not (shear_kpa > 0 and 0 <= poisson < 0.5):
        raise ValueError("need shear_kpa > 0 and 0 <= poisson < 0.5")
    extra = config.load(config.RANGES)["ood_model"]["law_parameters"]
    mu = shear_kpa * config.contract()["units"]["kpa_to_n_per_mm2"]
    lam = 2 * mu * poisson / (1 - 2 * poisson)
    return Material(law, mu, lam,
                    c2=extra["yeoh_c2_over_mu"] if c2 is None else c2,
                    alpha=extra["ogden_alpha"] if alpha is None else alpha)


def _k(F, J):
    return (F**2).sum((-2, -1)) - 3 - 2 * np.log(J)


def energy(m, F):
    """Energy per volume for F of shape [n, 3, 3]. Turned-over elements give infinity."""
    J = np.linalg.det(F)
    safe = np.where(J > 0, J, 1.0)
    if m.law == "ogden":
        s = np.linalg.svd(F, compute_uv=False)
        s = np.where(s > 0, s, 1.0)
        shape = 2 * m.mu / m.alpha**2 * (s**m.alpha - 1 - m.alpha * np.log(s)).sum(-1)
    else:
        k = _k(F, safe)
        shape = m.mu / 2 * k + (m.c2 * m.mu * k**2 if m.law == "yeoh" else 0)
    return np.where(J > 0, shape + m.lam / 2 * np.log(safe)**2, np.inf)


def _ogden_parts(m, s):
    p = 2 * m.mu / m.alpha * (s**(m.alpha - 1) - 1 / s)
    slope = 2 * m.mu / m.alpha * ((m.alpha - 1) * s**(m.alpha - 2) + 1 / s**2)
    return p, slope


def stress(m, F):
    """First Piola-Kirchhoff stress, the derivative of energy by F."""
    H = np.swapaxes(np.linalg.inv(F), -1, -2)
    J = np.linalg.det(F)
    P = m.lam * np.log(J)[:, None, None] * H
    if m.law == "ogden":
        U, s, Vt = np.linalg.svd(F)
        return P + (U * _ogden_parts(m, s)[0][:, None, :]) @ Vt
    rate = m.mu / 2 + (2 * m.c2 * m.mu * _k(F, J) if m.law == "yeoh" else 0 * J)
    return P + 2 * rate[:, None, None] * (F - H)


def tangent(m, F):
    """Derivative of stress by F, shape [n, 3, 3, 3, 3], indices i j k l = dP_ij / dF_kl."""
    H = np.swapaxes(np.linalg.inv(F), -1, -2)
    J = np.linalg.det(F)
    swap = np.einsum("nil,nkj->nijkl", H, H)
    A = m.lam * np.einsum("nij,nkl->nijkl", H, H)
    A -= (m.lam * np.log(J))[:, None, None, None, None] * swap
    if m.law == "ogden":
        return A + _ogden_tangent(m, F)
    rate = m.mu / 2 + (2 * m.c2 * m.mu * _k(F, J) if m.law == "yeoh" else 0 * J)
    A += 2 * rate[:, None, None, None, None] * (np.einsum("ik,jl->ijkl", EYE, EYE) + swap)
    if m.law == "yeoh":
        D = 2 * (F - H)
        A += 2 * m.c2 * m.mu * np.einsum("nij,nkl->nijkl", D, D)
    return A


def _ogden_tangent(m, F):
    U, s, Vt = np.linalg.svd(F)
    p, slope = _ogden_parts(m, s)
    B = np.zeros((len(F), 3, 3, 3, 3))
    for i in range(3):
        B[:, i, i, i, i] = slope[:, i]
        for j in range(3):
            if i != j:
                gap = s[:, i] - s[:, j]
                equal = np.abs(gap) < 1e-5
                middle = _ogden_parts(m, (s[:, i] + s[:, j]) / 2)[1]
                a = np.where(equal, middle, (p[:, i] - p[:, j]) / np.where(equal, 1.0, gap))
                b = (p[:, i] + p[:, j]) / (s[:, i] + s[:, j])
                B[:, i, j, i, j] = (a + b) / 2
                B[:, i, j, j, i] = (a - b) / 2
    return np.einsum("nia,nbj,nabcd,nkc,ndl->nijkl", U, Vt, B, U, Vt, optimize=True)


def pull(m, stretch):
    """Exact answer for a bar pulled in x with free sides: side stretch and pulling stress."""
    from scipy.optimize import brentq

    def both(side):
        return stress(m, np.diag([stretch, side, side])[None])[0]

    side = brentq(lambda q: both(q)[1, 1], 0.3, 2.0, xtol=1e-14)
    return side, both(side)[0, 0]
