"""Controlled reference corruptions, applied only to the guide before freezing V1."""

import numpy as np
from scipy.ndimage import gaussian_filter, shift

from physics import Spatial, lift

KINDS = ("clean", "radiometry", "spectral", "texture", "land", "blur", "shift", "mixed")


def pair(x, donor, R, kind, rng, snr=35.0):
    """x, donor and effective SRF must already share the M3 training scale."""
    if kind not in KINDS or x.shape != donor.shape:
        raise ValueError(kind)
    n, h, w = x.shape
    op = Spatial(h, w)

    def smooth(z, s):
        return gaussian_filter(z, (0, s, s), mode="reflect")

    def noisy(q):
        return q + rng.normal(size=q.shape) * np.sqrt(np.mean(q * q)) * 10 ** (
            -snr / 20
        )

    yh = noisy(op.down(x))
    field = gaussian_filter(rng.normal(size=(h, w)), rng.uniform(2, min(h, w) / 5))
    brightness = x.mean(0)
    field = field / (field.std() + 1e-8) + 0.4 * (brightness - brightness.mean()) / (
        brightness.std() + 1e-8
    )
    mask = gaussian_filter(
        (field > np.quantile(field, rng.uniform(0.15, 0.85))).astype(float),
        rng.uniform(0.3, 1.6),
    )[None]
    z = x.copy()
    if kind in ("land", "mixed"):
        z = (1 - mask) * x + mask * donor
    if kind == "texture":
        # Near-preserved low frequency, altered high-frequency content.
        low = smooth(x, 1.6)
        z = x * (1 - mask) + mask * (low + donor - smooth(donor, 1.6))
    if kind in ("radiometry", "mixed"):
        z *= rng.uniform(0.8, 1.2) * (1 + rng.uniform(-0.6, 0.6) * mask)
    if kind in ("spectral", "mixed"):
        gains = np.interp(
            np.linspace(0, 1, n), np.linspace(0, 1, 6), rng.uniform(0.5, 1.5, 6)
        )
        z *= 1 + mask * (gains[:, None, None] - 1)
    ym = lift(R, z.clip(0))
    if kind == "blur":
        ym = smooth(ym, rng.uniform(0.4, 1.2))
    if kind in ("shift", "mixed"):
        ym = shift(ym, (0, *rng.uniform(-3, 3, 2)), order=3, mode="reflect")
    return yh, noisy(ym)
