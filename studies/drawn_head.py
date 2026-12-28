"""A drawn brain for the README pictures. No patient's scan went into it.

It is an illustration with folds, fluid spaces and a skull, made to look like one level of a head CT. The heads used
for measurements are the plainer ones in blindspot/phantom.py. Bleeds in the pictures are planted by Blindspot itself.
"""

import numpy as np
from scipy import ndimage as ndi

from blindspot import Bleed, Scan

MM = 0.6
SLICES = 11
MIDDLE = SLICES // 2


def _smooth(rng, shape, mm):
    field = ndi.gaussian_filter(rng.standard_normal(shape), mm / MM)
    return field / field.std()


def _line(canvas, points, width):
    """Draw a tapering line through points given in mm."""
    rows, cols = canvas.shape
    points = np.asarray(points, float)
    steps = np.linspace(0, len(points) - 1, 60 * len(points))
    path = np.stack([np.interp(steps, range(len(points)), points[:, i]) for i in (0, 1)], 1)
    for (y, x), wide in zip(path, np.interp(steps, [0, len(points) - 1], width), strict=True):
        r, c, reach = y / MM + rows / 2, x / MM + cols / 2, int(wide / MM) + 2
        r0, c0 = int(r) - reach, int(c) - reach
        yy, xx = np.ogrid[r0 : r0 + 2 * reach + 1, c0 : c0 + 2 * reach + 1]
        dot = np.clip(1 - (np.hypot(yy - r, xx - c) - wide / MM), 0, 1)
        part = canvas[r0 : r0 + 2 * reach + 1, c0 : c0 + 2 * reach + 1]
        np.maximum(part, dot, out=part)


def draw(seed=4, shape=(344, 288)):
    """One level in HU, and where the inside of the skull is."""
    rng = np.random.default_rng(seed)
    y, x = [(np.arange(n) - n / 2) * MM for n in shape]
    y, x = np.meshgrid(y, x, indexing="ij")

    # The inside of the skull: longer than wide, broadest behind the middle, slightly flattened sides.
    wide = 66 + 5 * np.sin(np.clip(y / 84, -1, 1) * 1.3)
    inner = (np.abs(x + 0.4 * _smooth(rng, shape, 14)) / wide) ** 2.25 + (np.abs(y) / 84) ** 2.15
    inside = inner < 1
    depth = ndi.distance_transform_edt(inside) * MM
    out = ndi.distance_transform_edt(~inside) * MM
    bone = 5.6 + 1.6 * np.cos(np.arctan2(x, -y)) ** 2 + 0.3 * _smooth(rng, shape, 9)

    # Folds: wandering lines running inwards from the surface, some of them branching.
    fluid = np.zeros(shape)
    count = 34
    for k in range(count):
        turn = 2 * np.pi * (k + rng.uniform(-0.25, 0.25)) / count
        if abs(np.sin(turn)) < 0.14:  # leave room for the gap between the halves
            continue
        at = np.array([-np.cos(turn) * 82, np.sin(turn) * (66 + 4 * -np.cos(turn))])
        way = -at / np.hypot(*at)
        side = np.array([-way[1], way[0]])
        long, path, lean = rng.uniform(8, 20), [at], rng.normal(0, 0.2)
        for _ in range(5):
            lean = 0.6 * lean + rng.normal(0, 0.4)
            path.append(path[-1] + long / 5 * (way + lean * side))
        _line(fluid, path, (rng.uniform(0.7, 1.3), 0.25))
        if long > 14:
            fork = path[3] + 4.5 * (0.5 * way + rng.choice([-1, 1]) * side)
            _line(fluid, [path[3], (path[3] + fork) / 2 + way, fork], (0.5, 0.2))
    for s in (-1, 1):  # the deep side folds
        _line(fluid, [(-12, s * 67), (-9, s * 55), (-3, s * 46), (8, s * 43), (17, s * 45)], (2.0, 0.7))
        _line(fluid, [(-3, s * 46), (-13, s * 42), (-18, s * 43)], (0.9, 0.3))
    _line(fluid, [(-84, 0), (-60, 0.6), (-34, 0)], (1.4, 0.7))
    _line(fluid, [(84, 0), (62, -0.5), (40, 0)], (1.1, 0.6))
    fluid = np.maximum(fluid, np.clip(1.3 - depth / 1.6, 0, 1))

    # Grey matter is a ribbon a few millimetres thick that follows every fold.
    ribbon = ndi.distance_transform_edt(fluid < 0.5) * MM + 0.5 * _smooth(rng, shape, 5)
    grey = 1 / (1 + np.exp((ribbon - 4.6) / 0.6))

    def oval(cy, cx, a, b, tilt=0.0, soft=0.08):
        c, s = np.cos(tilt), np.sin(tilt)
        u, v = c * (y - cy) + s * (x - cx), -s * (y - cy) + c * (x - cx)
        return 1 / (1 + np.exp(np.minimum((np.hypot(u / a, v / b) - 1) / soft, 50)))

    water = np.zeros(shape)
    for s in (-1, 1):
        grey = np.maximum(grey, oval(-17, s * 14.5, 9, 4.6, s * 0.45))
        grey = np.maximum(grey, oval(12, s * 10.5, 12, 7.5, s * -0.35))
        grey = np.maximum(grey, 0.85 * oval(-3, s * 26, 15, 6.2, s * 0.32))
        water = np.maximum(water, oval(-21, s * 7.5, 11, 3.4, s * 0.42, 0.12))
        water = np.maximum(water, oval(33, s * 22, 13, 4.2, s * 0.38, 0.12))
    water = np.maximum(water, oval(6, 0, 10, 1.3, 0, 0.2))
    water = np.maximum(water, oval(27, 0, 4, 5.5, 0, 0.15))

    hu = 26 + 11 * grey
    hu = hu * (1 - fluid) + 7 * fluid
    hu = hu * (1 - water) + 6 * water
    falx = np.exp(-((x / 0.7) ** 2)) * ((y < -36) | (y > 42)) * (depth > 1)
    hu = hu + 26 * falx
    hu = hu + 90 * oval(23, 0, 2.0, 1.5) + 70 * oval(31, 20.5, 2.6, 1.6) + 60 * oval(31, -20.5, 2.6, 1.6)
    hu = np.where(inside, hu, 1000.0)
    skin = bone + 4.5
    hu = np.where(~inside & (out > bone), 38.0, hu)
    return np.where(out > skin, -1000.0, hu), inside


def drawn_head(seed=4, noise=2.4, grain=0) -> Scan:
    """The drawing as a short stack of equal slices, with scanner blur and noise. grain picks other noise."""
    level, inside = draw(seed)
    rng = np.random.default_rng([seed, grain])
    level = ndi.gaussian_filter(level, 0.55 / MM)
    speckle = ndi.gaussian_filter(rng.standard_normal((SLICES, *level.shape)), (0, 0.8 / MM, 0.8 / MM))
    hu = level + noise * speckle / speckle.std()
    brain = np.broadcast_to(inside, hu.shape).copy()
    brain[[0, -1]] = False
    return Scan(hu.astype(np.float32), (5.0, MM, MM), brain)


def two_bleeds(head):
    """The pair shown in the pictures: a ball in the brain and a thin layer along the skull."""
    rows, cols = head.hu.shape[1:]
    ball = Bleed(head, (MIDDLE, rows // 2 + 62, cols // 2 + 50), "blob", seed=2, blood_hu=62)
    rim = np.argwhere(head.brain[MIDDLE] & (head.depth[MIDDLE] < 1.5))
    side = rim[np.argmin(np.hypot(rim[:, 0] - (rows / 2 - 12), rim[:, 1] - cols))]
    return ball, Bleed(head, (MIDDLE, *side), "sheet", seed=3, blood_hu=62)
