"""A print proposed for an old photo not drawn in 3D: the panorama where most of its details
agree on one homography (its matches against today as `match` kept them), and the print fitted
there (see prints.fit_print), for the user to say yes or no to.

The count is the measure's (06/12, plan 2026-12-05): on each panorama, a matcher's pairs that
agree (prints.agreeing_rows, LEAST at least, one pair per detail, the rays as matched: in the
world), the larger of the two matchers'; the panorama with the most, at least K of them, the
first id on a tie. At K = 50, 53 % of the prints shown blind were judged right (24 of 45; 17 of
19 at 200 pairs or more): only the user admits one."""

import math
from collections.abc import Callable, Iterable

import numpy as np

from flaneur import match, prints
from flaneur.crop import Crop

K = 50  # agreeing pairs on the panorama proposed, at least (the measure's bar, 53 % right)
LEAST = 4  # a matcher's agreeing pairs on a panorama counted, at least (as the measure)
NEAR_M = 25.0  # metres: a camera said near keeps the panoramas this close; one said no, away
FOV_MIN, FOV_MAX = 25.0, 110.0  # degrees: the view a print is first looked at in, width
FOV_ROOM = 1.3  # ... its plate's widest spread from its centre, times this, each side


def pairs_on(observed: match.Observed, panorama: str) -> tuple[prints.Pairs, np.ndarray]:
    """An observation's pairs on a panorama (the photo's [0, 1]², the rays as matched: in the
    world, each from `match`), and the detail each comes from."""
    on = observed.rays.sources.astype(str) == panorama
    keys = observed.rays.keys[on]
    h, w = observed.size
    uv = observed.pixels[keys].astype(float) / [w, h]
    rays = observed.rays.directions[on].astype(float)
    return prints.Pairs(uv, rays, np.full(len(uv), "own", object)), keys


def agreeing(observed: match.Observed) -> dict[str, int]:
    """Each panorama an observation saw the photo in (old photos aside), its agreeing pairs
    (see prints.agreeing_rows, LEAST at least, one per detail; 0 under LEAST)."""
    counts = {}
    for panorama in np.unique(observed.rays.sources.astype(str)):
        if panorama.startswith("photo:"):
            continue
        pairs, keys = pairs_on(observed, panorama)
        rows = prints.agreeing_rows(pairs, LEAST, keys)
        counts[str(panorama)] = 0 if rows is None else len(rows)
    return counts


def best(counts: Iterable[dict[str, int]], allowed: Callable[[str], bool]) -> tuple[str, int]:
    """Among the panoramas `allowed`, the one with the most agreeing pairs of either matcher
    (`counts`: each matcher's, see agreeing), and that count; the first id on a tie ("", 0:
    none)."""
    most: dict[str, int] = {}
    for found in counts:
        for panorama, n in found.items():
            most[panorama] = max(n, most.get(panorama, 0))
    kept = sorted((-n, p) for p, n in most.items() if allowed(p))
    return (kept[0][1], -kept[0][0]) if kept else ("", 0)


def view_fov(m: np.ndarray, plate: Crop) -> float:
    """The width of the view a print is first looked at in: its plate's corners and sides'
    middles as far as FOV_ROOM times the farthest of them from its centre each side, within
    FOV_MIN and FOV_MAX (`m`: the photo's [0, 1]² to level world directions)."""
    x0, y0, x1, y1 = plate
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    edge = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (xm, y0), (xm, y1), (x0, ym), (x1, ym)]
    d = np.array([[u, v, 1.0] for u, v in edge]) @ m.T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    centre = m @ [xm, ym, 1.0]
    centre /= np.linalg.norm(centre)
    worst = math.degrees(math.acos(float(np.clip(d @ centre, -1.0, 1.0).min())))
    return float(np.clip(2 * worst * FOV_ROOM, FOV_MIN, FOV_MAX))
