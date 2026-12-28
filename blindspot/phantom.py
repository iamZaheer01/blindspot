"""Made-up head CTs, so the engine can be tested where the right answer is known.

They are cartoons: an egg-shaped skull, a bumpy base, grey and white matter, fluid spaces, scanner noise,
and streaks that get worse near the base. No patient data goes into them.
"""

import numpy as np
from scipy import ndimage as ndi

from .scan import Scan

SHAPE = (30, 112, 112)
SPACING = (5.0, 1.8, 1.8)


def _texture(rng, shape, spacing, sigma_mm):
    """Smooth random field with mean 0 and standard deviation 1. sigma_mm may differ per axis."""
    sigma = np.broadcast_to(sigma_mm, 3) / np.asarray(spacing)
    field = ndi.gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
    return (field - field.mean()) / field.std()


def make_head(seed, shape=SHAPE, spacing=SPACING, noise=None, streaks=None) -> Scan:
    """One made-up patient without a bleed. noise and streaks are in HU; left out, they vary per patient."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(2.5, 6) if noise is None else noise
    streaks = rng.uniform(1, 5) if streaks is None else streaks

    z, y, x = np.meshgrid(
        *[(np.arange(n) - (n - 1) / 2) * s for n, s in zip(shape, spacing, strict=True)], indexing="ij"
    )
    z = z + 22  # the widest part of the head sits below the middle of the scan
    size = rng.normal(1, 0.03)
    outer = np.array([88, 88, 72]) * size * rng.normal(1, 0.02, 3)
    skull = rng.uniform(5, 9)

    def egg(shrink):
        a, b, c = outer - shrink
        return (z / a) ** 2 + (y / b) ** 2 + (x / c) ** 2

    floor = -32 + 5 * _texture(rng, shape[1:] + (1,), spacing[1:] + (1.0,), (12, 12, 1))[None, :, :, 0]
    head, bone_shell, inside = egg(0) < 1, egg(5) < 1, egg(5 + skull) < 1
    brain = inside & (z > floor)

    hu = np.full(shape, -1000.0)
    hu[head] = 40  # scalp
    hu[bone_shell] = 900
    hu[inside & ~brain] = 600  # skull base

    white = _texture(rng, shape, spacing, 9) + (egg(5 + skull) < 0.55) > 0.6
    tissue = np.where(white, 28.0, 36.0)
    folds = np.abs(_texture(rng, shape, spacing, 5)) < 0.16
    tissue[folds & (egg(5 + skull) > 0.7)] = 14
    tissue[egg(5 + skull + 2) > 1] = 10  # thin rim of fluid under the skull
    wide = rng.uniform(5, 11)
    for side in (-1, 1):
        tissue[((z - 12) / 14) ** 2 + (y / 32) ** 2 + ((x - side * 12) / wide) ** 2 < 1] = 6
    hu[brain] = tissue[brain]

    # The scanner blurs a little, then adds noise. Streaks run left to right and fade with height.
    hu = ndi.gaussian_filter(hu, [0, 0.8 / spacing[1], 0.8 / spacing[2]])
    fade = np.exp(-np.maximum(z + 30, 0) / 18)
    hu = hu + noise * _texture(rng, shape, spacing, (0.1, 1.3, 1.3))
    hu = hu + streaks * fade * _texture(rng, shape, spacing, (3, 4, 25))
    return Scan(hu.astype(np.float32), tuple(spacing), brain)
