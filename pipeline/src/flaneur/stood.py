"""Where the photographer stood, drawn in today's 360° panorama for the confirmation page: a
ring on the street where a camera found stood, a stick up to its eye (a tick each metre), an
arrow at the eye along its heading. Each panorama near it says how it sees the camera's foot;
those offered see it 10 to 30° below their level (nearer, a car's bonnet hides it; farther, it
is small), with no BD TOPO wall before it, those behind the camera first (the arrow then points
into the view). The marks are given as the panorama's own picture shows them, the viewer
levelling it as the walk does."""

import itertools
import math
from collections.abc import Callable
from typing import NamedTuple, Protocol

import numpy as np

from flaneur import match
from flaneur.blocks import Blocks

DOWN_DEG = (10.0, 30.0)  # the foot this far below a panorama's level: seen well
BEHIND_DEG = 60.0  # a camera looking away from the panorama within this stands before it
RING_M = 0.5
RING_POINTS = 48
ARROW_M = 3.0
HEAD_M, HEAD_DEG = 0.6, 25.0  # the arrow's head: its two strokes, back from its tip
MOST = 10  # panoramas offered at most, one after the other

Street = Callable[[np.ndarray, np.ndarray], np.ndarray]  # the street's height at points


class Standing(Protocol):
    """A camera found (match.Situated): where it stood, its eye above the street, its heading."""

    x: float
    y: float
    above_street: float
    heading: float


class Seen(NamedTuple):
    """How a panorama sees a camera's foot: how far (metres, on the ground), how far below its
    level (degrees), whether the camera looks away from it."""

    panorama: match.Panorama
    away_m: float
    down_deg: float
    behind: bool


def seen(p: match.Panorama, m: Standing, foot_z: float) -> Seen:
    """How panorama `p` sees camera `m`'s foot (on the street, at `foot_z`)."""
    away = math.hypot(m.x - p.x, m.y - p.y)
    toward = math.degrees(math.atan2(m.x - p.x, m.y - p.y))
    turn = (m.heading - toward + 180) % 360 - 180
    down = math.degrees(math.atan2(p.z - foot_z, away))
    return Seen(p, away, down, abs(turn) <= BEHIND_DEG)


def walled(p: match.Panorama, foot: tuple[float, float, float], blocks: Blocks) -> bool:
    """Whether a BD TOPO wall stands between panorama `p` and a camera's `foot`."""
    origin = np.array([p.x, p.y, p.z])
    towards = np.asarray(foot, float) - origin
    distance = float(np.linalg.norm(towards))
    met, edge = blocks.near(p.x, p.y, distance + 1).hit(origin, (towards / distance)[None])
    return bool(edge[0] >= 0 and np.linalg.norm(met[0] - origin) < distance - match.HIDDEN_M)


def offered(found: list[Seen], is_walled: Callable[[match.Panorama], bool]) -> list[Seen]:
    """The panoramas offered, in turn (MOST at most): those seeing the foot in DOWN_DEG first,
    behind the camera first, then the nearest; then the others, nearest the band first; none
    with a wall before the foot (`is_walled`, asked in that order until MOST are found)."""

    def off(s: Seen) -> float:
        return max(DOWN_DEG[0] - s.down_deg, s.down_deg - DOWN_DEG[1], 0.0)

    ordered = sorted(found, key=lambda s: (off(s) > 0, off(s), not s.behind, s.away_m))
    return list(itertools.islice((s for s in ordered if not is_walled(s.panorama)), MOST))


def angles(p: match.Panorama, points) -> np.ndarray:
    """World points (east, north, up) as panorama `p`'s own picture shows them, as match
    samples it: yaw from its centre (to the right) and pitch (radians), one row a point."""
    d = np.asarray(points, float).reshape(-1, 3) - [p.x, p.y, p.z]
    own = (d / np.linalg.norm(d, axis=1, keepdims=True)) @ p.axes.T
    return np.column_stack([np.arctan2(own[:, 0], own[:, 1]), np.arcsin(np.clip(own[:, 2], -1, 1))])


def marks(p: match.Panorama, m: Standing, foot_z: float, street: Street) -> dict[str, list]:
    """Camera `m` drawn in panorama `p` (see angles), its foot on the street at `foot_z`: the
    ring on the street, the stick from it to the eye and its middle, the ticks at each whole
    metre, the arrow from the eye along the heading and its head (one stroke, tip in the
    middle)."""
    eye_z = foot_z + m.above_street
    t = np.linspace(0, 2 * np.pi, RING_POINTS, endpoint=False)
    rx, ry = m.x + RING_M * np.sin(t), m.y + RING_M * np.cos(t)
    h = math.radians(m.heading)
    tip = [m.x + ARROW_M * math.sin(h), m.y + ARROW_M * math.cos(h), eye_z]
    wings = []
    for side in (-1, 1):  # back from the tip, either side of the heading
        back = math.radians(m.heading + 180 + side * HEAD_DEG)
        wings.append([tip[0] + HEAD_M * math.sin(back), tip[1] + HEAD_M * math.cos(back), eye_z])
    eye = [m.x, m.y, eye_z]
    parts = {
        "ring": np.column_stack([rx, ry, street(rx, ry)]),
        "stick": [[m.x, m.y, foot_z], eye],
        "middle": [[m.x, m.y, foot_z + m.above_street / 2]],
        "ticks": [[m.x, m.y, foot_z + k] for k in range(1, int(m.above_street) + 1)],
        "arrow": [eye, tip],
        "head": [wings[0], tip, wings[1]],
    }
    return {k: np.round(angles(p, v), 5).tolist() for k, v in parts.items()}


def drawn(found: list[Seen], m: Standing, foot_z: float, street: Street) -> dict:
    """What the page draws (see offered): the camera's eye above the street and, for each
    panorama offered, how it sees the foot, its tilts (degrees, levelled by the page as the
    walk levels it), and the marks."""
    return {
        "above_street": round(m.above_street, 2),
        "panoramas": [
            {
                "id": s.panorama.id,
                "away_m": round(s.away_m, 1),
                "down_deg": round(s.down_deg, 1),
                "behind": s.behind,
                "pitch": s.panorama.pitch,
                "roll": s.panorama.roll,
                "marks": marks(s.panorama, m, foot_z, street),
            }
            for s in found
        ],
    }
