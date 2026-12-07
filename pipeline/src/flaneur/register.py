"""Panoramas set right on the map: a stored correction, kept for the panorama as it was
recorded (see still), applied to it (see applied); and the small readers they share.

(The roofline registration on today's buildings that once lived here was dropped: checked
against landmarks' tops, its correction was the wrong one wherever it and COLMAP's differed.)"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from flaneur.gazetteer import to_degrees
from flaneur.panoramax import Picture


def load(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text()) if path.exists() else {}


def recorded(x: float, y: float, azimuth: float | None) -> list[float]:
    """A panorama's recorded position and heading, as kept beside a correction found for it
    (see still)."""
    return [round(x, 2), round(y, 2), round(azimuth or 0.0, 2)]


def is_sphere(height: int, width: int) -> bool:
    """Whether a picture is a whole 360° sphere (2:1); a few are cropped at the top or bottom,
    and reading them as spheres would mean nothing."""
    return width == 2 * height


def median(values: list[float]) -> float:
    return float(np.median(values)) if values else 0.0


def still(entry: dict | None, p: Picture) -> bool:
    """Whether a stored result was found for this panorama as it is recorded now."""
    if not entry:
        return False
    x, y, azimuth = entry["recorded"]
    return (
        abs(x - p.point.x) < 0.05
        and abs(y - p.point.y) < 0.05
        and abs(azimuth - (p.azimuth or 0.0)) < 0.05
    )


def applied(pictures: list[Picture], fixes: dict[str, tuple[float, float, float]]) -> list[Picture]:
    """The panoramas, each moved and turned by its fix (east, north, turn), if it has one."""
    moved = []
    for p in pictures:
        fix = fixes.get(p.id)
        if fix is None:
            moved.append(p)
            continue
        east, north, turn = fix
        there = to_degrees(Point(p.point.x + east, p.point.y + north))
        moved.append(
            replace(p, lon=there.x, lat=there.y, azimuth=((p.azimuth or 0.0) + turn) % 360)
        )
    return moved
