"""Corrections of today's panoramas on the map, as once searched for and kept.

COLMAP placed the panoramas against each other, and on the map by their GPS (off by metres between
buildings); those it did not place borrow their run's. So a panorama's walls, right in its own
picture, may stand off the buildings on the map: measured 2026-11-07, 4 m for one (bd6b343f), 14°
for another, though placed by COLMAP (88e4e410).

A panorama's correction (a shift east and north, a turn about it) was searched for by laying its
building details on BD TOPO's facades, borne out by IGN's LiDAR HD outlines (`flaneur recaler`,
2026-11-08 to 11-10). Measured, never applied: moving a panorama placed by COLMAP alone breaks
the distances to its neighbours that its pairs' depths come from, and its walls got worse
(88e4e410: 2.4 m from the facades as placed, 2.8 m moved). The search was removed on
2026-12-07; what stays is how a stored correction is kept, read and would be applied (APPLIED,
"none"), and the LiDAR surface the street is read from (see in_street)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import httpx
import numpy as np
from scipy import ndimage

from flaneur.sources import write_atomic

LEAST_TURN_DEG = 3.0  # with turns only, a turn this large at least (see to_apply)
ABOVE_STREET_M = 3.0  # LiDAR's surface this far above the street: a building (or a tree)
LIDAR = (  # IGN's LiDAR HD surface model (MNS), Lambert-93, as float32 heights
    "https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&STYLES="
    "&LAYERS=IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93&CRS=EPSG:2154"
    "&BBOX={x0},{y0},{x1},{y1}&WIDTH={n}&HEIGHT={n}&FORMAT=image/x-bil;bits=32"
)
CELL_M = 0.5
HALF_M = 45.0  # the patch fetched around a panorama
STREET_RING_M = 8.0  # the street: LiDAR's lowest tenth within this of the panorama (wide: the
# panorama may be metres off, its ring partly under a roof)
NO_DATA = -1000.0  # a LiDAR height below this: no data there (the service's -99999)
# How verdicts are reached: "1", two surveys' fits agreeing (until 2026-11-10); "2", BD TOPO's
# whole shape borne out by LiDAR, with what decides it. A verdict by another is ignored.
# What of the corrections what reads panoramas' poses takes (cli._placed): "all", "turns" (their
# turn only: no shift changes the distances to neighbours its depths come from) or "none".
Applied = Literal["all", "turns", "none"]
APPLIED: Applied = "none"
# The rule of the removed search (its margin, distances, steps and least details), as written
# beside each verdict it gave.
RULE = "2:1.02,4.0,0.75,3.0,4.0,1.5,3.0,20.0,0.5,14.0,0.25,30.0,300"


class Correction(NamedTuple):
    """A panorama moved east and north (metres), and turned about itself (degrees,
    counter-clockwise on the plan)."""

    east: float
    north: float
    turn: float


@dataclass(frozen=True)
class Verdict:
    """What was found for a panorama: its correction (None: left as placed), BD TOPO's fit
    (east, north, turn; None: too few details there, or two places alike), the details fitted,
    and where the panorama stood when judged (east, north, heading: it holds only while the
    panorama stands there, and is ignored once it is placed otherwise)."""

    correction: Correction | None
    bdtopo: Correction | None
    details: int
    placed: tuple[float, float, float] | None = None
    rule: str = RULE


def moved(points: np.ndarray, origin: np.ndarray, c: Correction) -> np.ndarray:
    """Plan points (n × 2) as a panorama at `origin` would see them corrected by `c`."""
    t = np.radians(c.turn)
    q = np.asarray(points, float) - origin
    turned = np.column_stack(
        [np.cos(t) * q[:, 0] - np.sin(t) * q[:, 1], np.sin(t) * q[:, 0] + np.cos(t) * q[:, 1]]
    )
    return origin + turned + [c.east, c.north]


def stands(then: list | tuple | None, now: tuple | None) -> bool:
    """Whether what was made from a panorama standing `then` (see at) holds with it standing
    `now`: alike, or neither known (made while it was not at hand, and still not). Made before
    poses were kept, or its panorama no longer at hand: made again."""
    return (then is None and now is None) or (
        then is not None and now is not None and tuple(then) == tuple(now)
    )


def carried(
    points: np.ndarray, then: tuple[float, float, float], now: tuple[float, float, float]
) -> np.ndarray:
    """Plan points (n × 2) seen from a panorama that stood `then` (east, north, compass heading)
    and stands `now`: moved and turned with it, about it."""
    (x0, y0, a0), (x1, y1, a1) = then, now
    return moved(points, np.array([x0, y0]), Correction(x1 - x0, y1 - y0, a0 - a1))


def _cells(points: np.ndarray, x0: float, y1: float, cell: float = CELL_M) -> np.ndarray:
    """Plan points as (row, column) in a grid (rows north to south from `y1`, columns east from
    `x0`, `cell` square) whose cells' centres start half a cell in."""
    return np.stack([(y1 - points[:, 1]) / cell - 0.5, (points[:, 0] - x0) / cell - 0.5])


def outline_heights(heights: np.ndarray, x0: float, y1: float, points: np.ndarray) -> np.ndarray:
    """A surface model's heights (see _cells for its layout) at plan points (NaN
    outside it)."""
    cells = _cells(points, x0, y1)
    return ndimage.map_coordinates(heights, cells, order=0, mode="constant", cval=np.nan)


def street_level(heights: np.ndarray, x0: float, y1: float, at) -> float:
    """The street's height around `at` (east, north): LiDAR's lowest tenth within
    STREET_RING_M."""
    grid = np.linspace(-STREET_RING_M, STREET_RING_M, 13)
    ring = np.asarray(at, float)[:2] + np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    return float(np.nanpercentile(outline_heights(heights, x0, y1, ring), 10))


def in_street(x: float, y: float, folder: Path, client: httpx.Client | None) -> bool:
    """Whether a place is in the street, not in a building: LiDAR's surface there within
    ABOVE_STREET_M of the street's (see street_level)."""
    heights, x0, y1 = surface(x, y, folder, client)
    there = float(outline_heights(heights, x0, y1, np.array([[x, y]]))[0])
    return there - street_level(heights, x0, y1, (x, y)) < ABOVE_STREET_M


def surface(
    x: float, y: float, folder: Path, client: httpx.Client | None
) -> tuple[np.ndarray, float, float]:
    """IGN's LiDAR HD surface model around (x, y): heights, west and north edges (fetched with
    `client` once, kept in `folder`)."""
    x0, y1 = round(x) - HALF_M, round(y) + HALF_M
    n = int(2 * HALF_M / CELL_M)
    path = folder / f"mns_{round(x)}_{round(y)}.npy"
    if not path.exists():
        url = LIDAR.format(x0=x0, y0=y1 - 2 * HALF_M, x1=x0 + 2 * HALF_M, y1=y1, n=n)
        answer = client.get(url, timeout=60)
        answer.raise_for_status()
        kind = answer.headers.get("content-type", "")
        if not kind.startswith("image/") or len(answer.content) != 4 * n * n:
            raise ValueError(
                f"LiDAR HD : réponse inattendue ({kind}, {len(answer.content)} octets)"
            )
        heights = np.frombuffer(answer.content, "<f4").reshape(n, n)
        write_atomic(path, lambda out: np.save(out, heights))
    heights = np.load(path).astype(float)
    heights[heights < NO_DATA] = np.nan
    return heights, x0, y1


def load(path: Path) -> dict[str, Verdict]:
    if not path.exists():
        return {}
    rows = json.loads(path.read_text())
    return {
        i: Verdict(
            *(_correction(r[k]) for k in ("correction", "bdtopo")),
            r["details"],
            tuple(r["placed"]) if r.get("placed") else None,
            str(r.get("rule", 1)),
        )
        for i, r in rows.items()
    }


def _correction(row: list | None) -> Correction | None:
    return Correction(*row) if row else None


def still(verdict: Verdict, placed: tuple[float, float, float]) -> bool:
    """Whether a verdict stands for a panorama `placed` so (east, north, heading): judged there,
    by the RULE of now."""
    return stands(verdict.placed, placed) and verdict.rule == RULE


def still_standing(
    verdicts: dict[str, Verdict], placed: dict[str, tuple[float, float, float]]
) -> dict[str, Verdict]:
    """The verdicts that stand (see still) for the panoramas `placed` so, by id."""
    return {i: v for i, v in verdicts.items() if i in placed and still(v, placed[i])}


def at(x: float, y: float, heading: float) -> tuple[float, float, float]:
    """Where a panorama stands, as a verdict keeps it (Verdict.placed): to the hundredth."""
    return round(x, 2), round(y, 2), round(heading, 2)


def poised(x: float, y: float, heading: float, roll: float, pitch: float) -> tuple[float, ...]:
    """How a panorama stands and leans: where (see at), then its roll and pitch to the
    hundredth (what is made in its levelled views holds while these do)."""
    return (*at(x, y, heading), round(roll, 2), round(pitch, 2))


def to_apply(
    verdicts: dict[str, Verdict], placed: dict[str, tuple[float, float, float]], applied: Applied
) -> dict[str, tuple[float, float, float]]:
    """The fixes (east, north, change of heading: compass degrees, clockwise) that set panoramas
    right, as register.applied takes them: the corrections by the RULE of now of those still
    `placed` (see at) where they were judged; `applied` (see APPLIED) "turns": the turn only,
    "none": none. A correction turns counter-clockwise on the plan: the heading by its
    opposite."""
    if applied not in ("all", "turns", "none"):
        raise ValueError(f"applied: all, turns or none, not {applied!r}")
    if applied == "none":
        return {}
    shifts = applied == "all"
    return {
        i: (c.east if shifts else 0.0, c.north if shifts else 0.0, -c.turn)
        for i, c in corrections(still_standing(verdicts, placed)).items()
        if shifts or abs(c.turn) >= LEAST_TURN_DEG  # a turn alone: beyond the surveys' own
    }


def corrections(verdicts: dict[str, Verdict]) -> dict[str, Correction]:
    """The panoramas to move, and how (by the RULE of now)."""
    return {i: v.correction for i, v in verdicts.items() if v.correction and v.rule == RULE}
