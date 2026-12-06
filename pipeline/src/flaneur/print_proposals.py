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


def agreeing(observed: match.Observed) -> dict[str, prints.Pairs | None]:
    """Each panorama an observation saw the photo in (old photos, and what they passed on,
    aside), its pairs that agree
    (see prints.agreeing: LEAST at least, one per detail; none under LEAST): the photo's
    [0, 1]², the rays as matched (in the world, each from `match`)."""
    sources = observed.rays.sources.astype(str)
    h, w = observed.size
    found = {}
    for panorama in np.unique(sources):
        if panorama.startswith(("photo:", match.VIA)):  # old photos, not panoramas
            continue
        on = sources == panorama
        keys = observed.rays.keys[on]
        uv = observed.pixels[keys].astype(float) / [w, h]
        rays = observed.rays.directions[on].astype(float)
        pairs = prints.Pairs(uv, rays, np.full(len(uv), "own", object))
        found[str(panorama)] = prints.agreeing(pairs, LEAST, keys)
    return found


def best(
    found: Iterable[dict[str, prints.Pairs | None]], allowed: Callable[[str], bool]
) -> tuple[str, int]:
    """Among the panoramas `allowed`, the one with the most agreeing pairs of either matcher
    (`found`: each matcher's, see agreeing), and how many; the first id on a tie ("", 0:
    none)."""
    most: dict[str, int] = {}
    for agreed in found:
        for panorama, pairs in agreed.items():
            most[panorama] = max(0 if pairs is None else len(pairs), most.get(panorama, 0))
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
