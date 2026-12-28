"""Panoramas kept as they stand for good. What is matched, placed and confirmed on a panorama
holds for the way it stands and leans; each step that sets panoramas right (reconstruct, level,
releve, accorder) works from its neighbours, and an area added beside gives it new ones. So those
the agreement was solved with, and those the user answered on, are kept whole, as they then
stand (cli._settle, once agreed and before such a step), and read so whatever the steps find since
(cli._levelled)."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from flaneur import fixing
from flaneur.panoramax import Picture
from flaneur.sources import read_json, write_json

STANDS = ("lon", "lat", "azimuth", "roll", "pitch")  # of a Picture


def load(path: Path, recorded: list[Picture]) -> dict[str, dict]:
    """The rows `save` kept, by id, of the panoramas still `recorded` as they were."""
    kept = read_json(path)
    return {p.id: kept[p.id] for p in recorded if fixing.still(kept.get(p.id), p)}


def row(recorded: Picture, stands: Picture, fixed: bool) -> dict:
    """A panorama to keep: as it is recorded, as it stands, and whether COLMAP placed it (the
    pairs of a wall are taken in that order)."""
    at = fixing.recorded(recorded.point.x, recorded.point.y, recorded.azimuth)
    return {"recorded": at, "stands": [getattr(stands, k) for k in STANDS], "fixed": fixed}


def save(path: Path, rows: dict[str, dict]) -> None:
    write_json(path, dict(sorted(rows.items())))


def applied(pictures: list[Picture], rows: Mapping[str, dict]) -> list[Picture]:
    """The panoramas, those kept as they were then."""
    return [
        replace(p, **dict(zip(STANDS, rows[p.id]["stands"], strict=True))) if p.id in rows else p
        for p in pictures
    ]
