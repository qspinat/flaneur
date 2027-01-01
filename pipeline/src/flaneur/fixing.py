"""Panoramas set right on the map: a stored correction (COLMAP's fixes, the survey's, the
agreement's), kept for the panorama as it was recorded (see still), applied to it (see
applied)."""

from dataclasses import replace

from shapely.geometry import Point

from flaneur.gazetteer import to_degrees
from flaneur.panoramax import Picture


def recorded(x: float, y: float, azimuth: float | None) -> list[float]:
    """A panorama's recorded position and heading, as kept beside a correction found for it
    (see still)."""
    return [round(x, 2), round(y, 2), round(azimuth or 0.0, 2)]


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


def holding(entries: dict[str, dict], pictures: list[Picture]) -> dict[str, dict]:
    """The stored results (by id) found for these panoramas as they are recorded now."""
    return {p.id: entries[p.id] for p in pictures if still(entries.get(p.id), p)}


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
