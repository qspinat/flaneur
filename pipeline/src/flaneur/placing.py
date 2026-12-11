"""The placing page: a local page where the user places each photo, on the map (where the
photographer stood, which way they looked), then in its nearest panorama (the proposal checked,
or points clicked in pairs), or says that no panorama sees it. Answers go to
data/overrides/placings.jsonl (see placings). Local use only (see localpage)."""

import sys
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from http.server import HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np
from shapely.geometry import Point

from flaneur import (
    depth,
    facades,
    localpage,
    match,
    placings,
    poses,
    prints,
    queueing,
    registration,
)
from flaneur.crop import Crop
from flaneur.gazetteer import to_degrees, to_metres
from flaneur.panoramas import PANORAMA_HEIGHT_M
from flaneur.registration import ViewOf
from flaneur.sources import append_row, number, rows

PAGE = Path(__file__).with_name("placing_page.html")
HIGHEST_WALL_M = 80.0  # a wall's top, over the street, at most (the page's field says so too)
NEAR_M = queueing.NEAR_M  # the panoramas offered around a photo's spot (where proposals are made)
# pairs proposed between the photo and the view shown (see suggested); measured 2026-12-11 on the
# 74 cameras said yes to, the view from their panorama toward them against it turned 90° and 180°
SUGGESTED = 12  # at most, spread over the photo
SUGGEST_PX = 8.0  # off a facade's geometry (a homography) at most
SUGGEST_LEAST = 25  # agreeing: 95 % of the right views, 1 of 148 turned away
SUGGEST_SCALE = 0.3  # spread on the view over on the photo: with it, none turned away
SHOWN = 2 * match.VIEW_SIDE  # a view's side as the page shows it: 1280 px, what 75° of a
# panorama 6144 px around holds (see Sources.full)
FULL_WIDTH = round(SHOWN * 360 / match.VIEW_FOV)  # 6144 px around: SHOWN px in a 75° view
KEPT_PICTURES = 6  # 360° pictures kept decoded (57 MB each at FULL_WIDTH)
KEPT_VIEWS = 8  # views' depth kept (6.6 MB each at SHOWN, float32), refitted on the same view
RETRY_S = 60.0  # a larger picture not had (offline...) is asked for again after this
EPIPOLAR_M = (1.0, 200.0)  # a detail clicked in a view may stand this far: its ray, sampled
EPIPOLAR_SAMPLES = 1000
WALL_SAMPLES = 40  # points along a wall drawn in a view (a straight wall bends there)
# How far along rays from a panorama, where its walls say nothing (see filler)
Fill = Callable[[np.ndarray], np.ndarray]
TINT_M = (2.0, 60.0)  # the view tinted by depth: warm this near, cool this far
WARM, COOL = np.array([40, 120, 255], np.float32), np.array([255, 160, 40], np.float32)  # BGR
# a pair's second click: its neighbour's camera and its ray, set right against the panorama
Second = tuple[np.ndarray, np.ndarray]
NOT_MET = (
    "les deux rayons ne se rencontrent pas : ils passent à {:.1f} m l'un de l'autre ({:g} m au"
    " plus) — pas le même détail, ou la position d'un des deux panoramas est fausse"
)
BEHIND = "les deux rayons se croisent derrière un des panoramas : pas le même détail"
NOT_SET_RIGHT = (
    "ce voisin ne s'accorde pas avec le panorama (leurs détails communs) : "
    "pas de second clic avec lui"
)
IN_LINE = (
    "ce voisin voit le détail presque dans l'axe (moins de {:g}°) : en montrer un plus de côté"
    " (Voisins)"
)


@dataclass
class Sources:
    photos: dict[str, dict]  # id: title, years, lon, lat, heading, image (its file), inputs
    spheres: list[match.Panorama]  # levelled
    placings: Path
    # (photo, panorama): {registration, carried_from} or None: proposed, not carried
    proposal: Callable[[str, str], dict | None]
    # where the prints proposed to photos placed by hand (a photo's "print": registration,
    # made; see cli._placing_prints) are answered
    print_choices: Path
    # the photos to come first, with why, in order (asked after each answer)
    ahead: Callable[[], dict[str, str]] = dict
    graph: dict[str, set[str]] = field(default_factory=dict)  # old neighbours, by photo
    # the photos proposed from the placed ones: {registration, carried_from}, by photo
    carried: Callable[[], dict[str, dict]] = dict
    # a photo the user said near to, offered with the pairs match found (see cli._offer_of):
    # {panorama, view, pairs: {photo_px, view_px}, lon, lat, heading}; none for the others
    offer: Callable[[str], dict | None] = lambda _: None
    # a panorama's picture larger than its own (see SHOWN), the views shown cut from it; none to
    # be had, its own
    full: Callable[[str], np.ndarray | None] = lambda _: None
    # today's walls around a panorama (see facades), from the neighbours chosen (else those
    # 2-15 m off: see depth.candidates); none without the matcher
    scene: Callable[[str, tuple[str, ...] | None], facades.Scene | None] = lambda *_: None
    # a panorama's neighbours, those giving most in a view facing a heading (fov wide) first
    # (see depth.aimed)
    aimed: Callable[[str, tuple[str, ...], float, float], list[str]] = lambda _, n, *__: list(n)
    # a neighbour set right against a panorama (see depth.set_right), by their ids; None if not
    pair: Callable[[str, str], depth.Pair | None] = lambda *_: None
    # BD TOPO's facades near a spot (Lambert-93): shown under the walls, to draw along
    segments: Callable[[float, float], list[facades.Segment]] = lambda *_: []
    fixed: set[str] = field(default_factory=set)  # the panoramas COLMAP placed itself
    walls: Path | None = None  # where walls drawn and removed by hand are kept (see facades)
    # a model's depth where a scene's walls say nothing (see depthmaps.fills); none: walls only
    fill: Callable[[facades.Scene], Fill | None] = lambda _: None
    # the matcher, one thing at a time: proposals, and depth when it must be made
    matching: threading.Lock = field(default_factory=threading.Lock)
    # the photo (BGR, as shown, mirrored or not) and a view matched: each match's pixels in the
    # photo, in the view, its score (see cli: match_pictures)
    match_pictures: Callable[[np.ndarray, bool, np.ndarray, str], tuple] = lambda *_: (
        np.empty((0, 2)),
        np.empty((0, 2)),
        np.empty(0),
    )
    # where the panoramas stand (see placings.where): answers follow them
    now: dict[str, tuple[float, float, float]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.now = placings.where(self.spheres)


class Around:
    """The panoramas near a spot, found at once among all of them."""

    def __init__(self, spheres: list[match.Panorama]):
        self.spheres = spheres
        self.at = np.array([(p.x, p.y) for p in spheres]).reshape(-1, 2)

    def near(
        self, x: float, y: float, radius: float = NEAR_M
    ) -> list[tuple[match.Panorama, float]]:
        """Those within `radius` metres of (x, y), nearest first, with how far."""
        metres = np.hypot(*(self.at - (x, y)).T)
        return [
            (self.spheres[i], float(metres[i])) for i in np.argsort(metres) if metres[i] <= radius
        ]


def settings() -> dict:
    """What the page shows the user by the server's rules."""
    return {
        "min_points": registration.MIN_POINTS,
        "min_standing": registration.MIN_STANDING,
        "view_step": 360 // len(match.VIEW_HEADINGS),
        "view_fov": match.VIEW_FOV,
        "near_m": NEAR_M,
    }


def _listed(values: np.ndarray) -> list:
    """Numbers as JSON has them: NaN (none) as null, infinite (a fit refused) as "refusé"."""
    return [None if np.isnan(v) else "refusé" if np.isinf(v) else float(v) for v in values]


WHOLE: Crop = (0.0, 0.0, 1.0, 1.0)  # a photo's plate when none is known: all of it


def laid(
    photo_px: np.ndarray,
    view_px: np.ndarray,
    view: ViewOf,
    sphere: match.Panorama,
    size: tuple,
    plate: Crop = WHOLE,
    camera: registration.Registration | None = None,
) -> tuple[registration.Registration, str | None]:
    """The photo laid through pairs clicked in a view shown at SHOWN, as the 3D walk fits its
    print (see print_laid), and why not: refused there (under prints.MIN_POINTS pairs on the
    plate, folded or leaning), by its camera (`camera`, else registration.fit)."""
    registration.clicked_ok(photo_px, view_px, size, SHOWN)  # refused by both fits alike
    try:
        return print_laid(photo_px, view_px, view, sphere, size, plate), None
    except registration.NotFitted as refused:
        if camera is None:
            camera, _ = registration.fit(
                photo_px, view_px, size, SHOWN, sphere.id, view, sphere.axes
            )
        return camera, str(refused)


def print_laid(
    photo_px: np.ndarray,
    view_px: np.ndarray,
    view: ViewOf,
    sphere: match.Panorama,
    size: tuple,
    plate: Crop = WHOLE,
) -> registration.Registration:
    """The walk's print through pairs clicked in a view shown at SHOWN (see prints.fit_on_plate,
    on the photo's `plate` as shown); NotFitted saying why when it refuses it."""
    h, w = size
    pairs = prints.Pairs(
        np.asarray(photo_px, float) / [w, h],
        registration.own_directions(view_px, view, sphere.axes, SHOWN),
        np.full(len(photo_px), "page", object),
    )
    aspect = np.array([w, h], float) / max(w, h)
    m, inside, why = prints.fit_on_plate(pairs, plate, aspect, sphere.axes)
    if len(inside) < prints.MIN_POINTS:
        why = f"{why}, {prints.MIN_POINTS} au moins"
    if m is None:
        raise registration.NotFitted(why)
    return registration.of(sphere.id, m, view, sphere.axes)


def _how(why: str | None) -> dict:
    """How a photo was laid, as the page says it (see laid)."""
    return {"fitted_as": "camera" if why else "print", "not_as_walk": why}


def flat(
    photo_px: np.ndarray,
    view_px: np.ndarray,
    view: ViewOf,
    sphere: match.Panorama,
    size: tuple,
    plate: Crop = WHOLE,
    camera: registration.Registration | None = None,
) -> tuple[dict, registration.Registration]:
    """The photo laid at the panorama from pairs clicked in a view shown at SHOWN, as the 3D walk
    fits it when it can (see laid): as the page has it (each pair's error, fitted and held out,
    how it was fitted and why not as the walk), and the fit."""
    photo_px, view_px = np.asarray(photo_px, float), np.asarray(view_px, float)
    fitted, why = laid(photo_px, view_px, view, sphere, size, plate, camera)
    errors = registration.errors_flat(fitted, photo_px, view_px, size, SHOWN, view, sphere.axes)
    on_plate = prints.on_plate(plate, photo_px / [size[1], size[0]])
    if why is None and on_plate.sum() > prints.MIN_POINTS:  # by the print fitted without it
        others = ~np.eye(len(photo_px), dtype=bool)
        held_out = registration._held_out(
            on_plate,  # one off the plate is in no print: none
            lambda i: print_laid(
                photo_px[others[i]], view_px[others[i]], view, sphere, size, plate
            ),
            lambda r, i: registration.errors_flat(
                r, photo_px[[i]], view_px[[i]], size, SHOWN, view, sphere.axes
            )[0],
        )
    else:  # by the camera (with the least on the plate, any one left out refuses the print)
        held_out = registration.held_out_flat(photo_px, view_px, size, SHOWN, view, sphere.axes)
    found = {
        "registration": registration.to_json(fitted),
        "errors": _listed(errors),
        "held_out": _listed(held_out),
        **_how(why),
    }
    return found, fitted


@dataclass
class _Standing:
    """A camera fitted where the photographer stood, and what it was fitted from."""

    camera: registration.Standing
    used: np.ndarray  # the pairs with a depth
    world: np.ndarray  # their points of today (NaN without depth)
    metres: np.ndarray
    source: list[str | None]  # what each depth came from (see depth_at)
    fitting: tuple  # what registration.fit_standing was given: refitted to hold pairs out


def _rays(view_px: np.ndarray, view: ViewOf, sphere: match.Panorama) -> np.ndarray:
    """The world directions, from the panorama, of points clicked in a view shown at SHOWN."""
    return registration.own_directions(view_px, view, sphere.axes, SHOWN) @ sphere.axes


def depth_at(
    scene: facades.Scene, sphere: match.Panorama, view_px: np.ndarray, view: ViewOf
) -> tuple[np.ndarray, list[str | None]]:
    """How far from the panorama the points clicked in a view stand, where their rays meet
    today's walls (see facades.cast), and what gave each its depth: a wall fitted ("wall") or
    drawn ("drawn"), the street ("ground"); NaN and None meeting nothing."""
    return _depth(scene, _rays(view_px, view, sphere))


def _depth(
    scene: facades.Scene, rays: np.ndarray, fill: Fill | None = None
) -> tuple[np.ndarray, list[str | None]]:
    """See depth_at; where no wall is met, the street included, the model's depth (`fill`, see
    depthmaps.Filler: "model"), when it has one (measured on the walls' test: 0.273; the street
    plane kept, 0.259)."""
    metres, met = facades.cast(scene, rays)
    named = {facades.GROUND: "ground", facades.NOTHING: None} | {
        i: "drawn" if w.made == "drawn" else "wall" for i, w in enumerate(scene.walls)
    }
    source = [named[m] for m in met]
    no_wall = np.flatnonzero(met < 0)
    if fill is not None and len(no_wall):
        found = fill(rays[no_wall])
        known = np.isfinite(found)
        metres[no_wall[known]] = found[known]
        for i in no_wall[known]:
            source[i] = "model"
    return metres, source


def _at(p: match.Panorama) -> np.ndarray:
    """Where a panorama's camera stands (Lambert-93, height)."""
    return np.array([p.x, p.y, p.z])


def _set_right(pair: depth.Pair | None, other: match.Panorama) -> tuple[np.ndarray, np.ndarray]:
    """Where a neighbour's camera stands and how its rays as recorded turn (rays · turn.T), set
    right against the panorama shown; as recorded when they could not be set right."""
    return (pair.at, pair.turn) if pair else (_at(other), np.eye(3))


def _second(pair: depth.Pair | None, ray: np.ndarray) -> Second | None:
    """A second click made in a neighbour's view (its ray, as the neighbour is recorded), set
    right against the panorama shown; none when the two could not be set right (recorded, the
    neighbour may be degrees off)."""
    return None if pair is None else (pair.at, ray @ pair.turn.T)


def _second_depth(sphere: match.Panorama, ray: np.ndarray, second: Second) -> float:
    """How far along `ray` (from the panorama) its second click's ray meets it; refused when
    they do not meet."""
    other_at, seen = second
    met = depth.meeting(_at(sphere), ray, other_at, seen)
    if met is None:
        apart = np.degrees(np.arccos(np.clip(ray @ seen / np.linalg.norm(seen), -1, 1)))
        if apart < match.MEET_DEG:
            raise ValueError(IN_LINE.format(match.MEET_DEG))
        origins, rays = np.vstack([_at(sphere), other_at]), np.vstack([ray, seen])
        at, miss = match.meet(origins, rays)
        if (((at - origins) * rays).sum(axis=1) <= 0).any():
            raise ValueError(BEHIND)
        raise ValueError(NOT_MET.format(2 * miss, match.MEET_M))  # each ray half the gap off
    return met


def _pairs_depth(
    scene: facades.Scene,
    sphere: match.Panorama,
    rays: np.ndarray,
    seconds: list[Second | None],
    refuse: bool = True,
    fill: Fill | None = None,
) -> tuple[np.ndarray, list[str | None]]:
    """Each pair's depth along its ray from the panorama (`rays`): where its second click's
    ray meets it ("click"), else where it meets today's walls, else the model's (see _depth).
    A second click whose rays do not meet is refused, or (`refuse` False: one saved, the
    panoramas placed again since) left to the walls."""
    metres, source = _depth(scene, rays, fill)
    for i, second in enumerate(seconds):
        if second is not None:
            try:
                metres[i], source[i] = _second_depth(sphere, rays[i], second), "click"
            except ValueError as refused:
                if refuse:
                    raise ValueError(f"paire {i + 1} : {refused}") from refused
    return metres, source


def _standing(
    photo_px: np.ndarray,
    view_px: np.ndarray,
    view: ViewOf,
    sphere: match.Panorama,
    size: tuple,
    scene: facades.Scene,
    pin: tuple[float, float],
    start: registration.Registration,
    seconds: list[Second | None] = (),
    refuse: bool = True,
    fill: Fill | None = None,
) -> _Standing:
    """The camera where the photographer stood: from the pairs whose panorama point has a
    depth (see _pairs_depth), started from the flat fit `start` and the user's `pin`."""
    rays = _rays(view_px, view, sphere)
    metres, source = _pairs_depth(scene, sphere, rays, seconds, refuse, fill)
    world = np.array(scene.origin) + metres[:, None] * rays
    fitting = (photo_px, world, size, start, sphere.axes, pin, scene.ground)
    camera, used = registration.fit_standing(*fitting)
    return _Standing(camera, used, world, metres, source, fitting)


def _flat_without(
    photo_px: np.ndarray, view_px: np.ndarray, view: ViewOf, sphere: match.Panorama, size: tuple
) -> Callable[[int], registration.Registration]:
    """The flat fit made without pair i: where a pair held out starts its standing camera."""

    def made(i: int) -> registration.Registration:
        rest = np.arange(len(photo_px)) != i
        fitted = registration.fit(
            photo_px[rest], view_px[rest], size, SHOWN, sphere.id, view, sphere.axes
        )
        return fitted[0]

    return made


def parallax(
    photo_px: np.ndarray,
    view_px: np.ndarray,
    view: ViewOf,
    sphere: match.Panorama,
    size: tuple,
    scene: facades.Scene,
    pin: tuple[float, float],
    held_out: bool = True,
    seconds: list[Second | None] = (),
    fill: Fill | None = None,
    plate: Crop = WHOLE,
) -> dict:
    """The photo's camera where the photographer stood (see _standing), as the page has it:
    where it stood, each pair's depth and what gave it, the neighbours the walls were fitted
    from, and its error, fitted and held out (both fits; `held_out` False, none: when only the
    camera is wanted)."""
    start, _ = registration.fit(photo_px, view_px, size, SHOWN, sphere.id, view, sphere.axes)
    if held_out:  # what is laid and kept: as the walk fits it when it can (see flat)
        shown, kept = flat(photo_px, view_px, view, sphere, size, plate, start)
    try:
        s = _standing(photo_px, view_px, view, sphere, size, scene, pin, start, seconds, fill=fill)
    except registration.NotFitted as refused:
        if scene.walls:
            raise
        raise registration.NotFitted(f"{refused} ; {_no_walls(scene)}") from refused
    lon, lat = _degrees(*s.camera.position[:2])
    return {
        # the flat fit, which an answer keeps too (not asked: only the camera is wanted)
        "registration": registration.to_json(kept) if held_out else None,
        "fitted_as": shown["fitted_as"] if held_out else None,
        "not_as_walk": shown["not_as_walk"] if held_out else None,
        "standing": registration.standing_to_json(s.camera),
        "lon": lon,
        "lat": lat,
        "height_above_ground": s.camera.position[2] - scene.ground,
        "heading": round(s.camera.heading, 1),
        "used": s.used.tolist(),
        "metres": _listed(s.metres),
        "source": s.source,
        "neighbours": list(scene.neighbours),
        "chosen": None if scene.chosen is None else list(scene.chosen),
        "errors": _listed(registration.errors_standing(s.camera, photo_px, s.world)),
        "held_out": held_out
        and {
            "flat": shown["held_out"],
            "parallax": _listed(
                registration.held_out_standing(
                    *s.fitting,
                    restart=_flat_without(photo_px, view_px, view, sphere, size),
                    shift=s.camera.shift,
                )
            ),
        },
    }


def kept_pairs(pairs: dict, sphere: match.Panorama, spheres: dict[str, match.Panorama]) -> dict:
    """Pairs clicked in a view shown at SHOWN, as an answer keeps them: the panorama's as
    directions in its own picture (unmoved when it is levelled again), and so their second
    clicks in the neighbours (`spheres`), if any."""
    view = ViewOf(**pairs["view"])

    def own(px: list, p: match.Panorama) -> list:
        return registration.own_directions(np.array(px, float), view, p.axes, SHOWN).tolist()

    found = {
        "photo_px": pairs["photo_px"],
        "own": own(pairs["view_px"], sphere),
        "view": {"heading": view.heading, "pitch": view.pitch, "fov": view.fov},
        "side": SHOWN,
    }

    def kept(s: dict) -> dict:
        return {"neighbour": s["neighbour"], "own": own([s["px"]], spheres[s["neighbour"]])[0]}

    if any(pairs.get("second_clicks") or []):
        found["second_clicks"] = [None if s is None else kept(s) for s in pairs["second_clicks"]]
    return found


def _kept_seconds(
    pairs: dict,
    spheres: dict[str, match.Panorama],
    pair_of: Callable[[str], depth.Pair | None],
) -> list[Second | None]:
    """An answer's second clicks (see kept_pairs), as rays of the neighbours as placed now, set
    right against the panorama (`pair_of`: by the neighbour's id)."""

    def ray(s: dict) -> Second | None:
        other = spheres[s["neighbour"]]
        return _second(pair_of(other.id), np.array(s["own"]) @ other.axes)  # none: walls

    return [None if s is None else ray(s) for s in pairs.get("second_clicks") or []]


def compared(
    row: dict,
    sphere: match.Panorama,
    size: tuple,
    scene: facades.Scene,
    spheres: dict[str, match.Panorama],
    pair_of: Callable[[str], depth.Pair | None] = lambda _: None,
    fill: Fill | None = None,
) -> dict:
    """An answer's two fits made again from its saved pairs: the flat one, and the camera where
    the photographer stood (started from the pin its parallax fit started from, else from the
    answer's place). For each, the median of each pair's error held out (shares of the
    photo's diagonal), on the same pairs, those with a depth; a refit refused counts as the
    worst, and a camera refused outright as infinitely bad. How far it stood from its start.
    Second clicks give depth as they did (their neighbours among `spheres`, set right against
    the panorama by `pair_of`); where the walls say nothing, `fill` (see filler)."""
    pairs = row["pairs"]
    seconds = _kept_seconds(pairs, spheres, pair_of)
    view = ViewOf(**pairs["view"])
    photo_px = np.array(pairs["photo_px"], float)
    view_px = registration.view_pixels(np.array(pairs["own"], float), view, sphere.axes, SHOWN)
    started = (row.get("standing") or {}).get("start") or row
    pin = _metres(started["lon"], started["lat"])
    found = {"photo_id": row["photo_id"], "fit": row.get("fit") or "flat", "pairs": len(photo_px)}
    rays = _rays(view_px, view, sphere)
    same = ~np.isnan(
        _pairs_depth(scene, sphere, rays, seconds, refuse=False, fill=fill)[0]
    )  # both fits: those with depth
    flat_off = registration.held_out_flat(
        photo_px[same], view_px[same], size, SHOWN, view, sphere.axes
    )
    found |= {"with_depth": int(same.sum()), "refused": {"flat": int(np.isinf(flat_off).sum())}}
    try:
        start = registration.fit(photo_px, view_px, size, SHOWN, sphere.id, view, sphere.axes)[0]
        s = _standing(
            photo_px, view_px, view, sphere, size, scene, pin, start, seconds, False, fill=fill
        )
    except registration.NotFitted as refused:
        flat_median = float(np.median(flat_off)) if len(flat_off) else np.inf
        return {
            **found,
            "flat": flat_median,
            "parallax": np.inf,
            "moved_m": None,
            "refused": {**found["refused"], "parallax": int(same.sum())},
            "why": str(refused),
        }
    restart = _flat_without(photo_px, view_px, view, sphere, size)
    standing_off = registration.held_out_standing(
        *s.fitting, restart=restart, shift=s.camera.shift
    )[same]
    standing_off[np.isnan(standing_off)] = np.inf  # a point it cannot see: the worst
    return {
        **found,
        "flat": float(np.median(flat_off)),
        "parallax": float(np.median(standing_off)),
        "refused": {**found["refused"], "parallax": int(np.isinf(standing_off).sum())},
        "moved_m": float(np.hypot(s.camera.position[0] - pin[0], s.camera.position[1] - pin[1])),
        "why": "",
    }


def _no_walls(scene: facades.Scene) -> str:
    if scene.chosen == ():
        return "aucun mur ici : aucun voisin choisi ; en dessiner sur le plan, ou en choisir"
    if not scene.neighbours:
        low, high = depth.NEAR_M
        return (
            f"aucun mur ici : pas de panorama voisin à {low:g}–{high:g} m pour les trouver ; "
            "en dessiner sur le plan, ou choisir des voisins"
        )
    return (
        f"aucun mur trouvé autour de ce panorama ({scene.details} détails vus avec ses "
        "voisins) : en dessiner sur le plan, ou choisir d'autres voisins"
    )


def _ends(sent: dict) -> facades.Segment:
    """A segment drawn on the map: its two ends (degrees), as Lambert-93."""
    if not isinstance(sent, dict):
        raise ValueError("un mur : ses deux bouts (longitude, latitude)")
    try:
        ends = tuple(_metres(*sent[k]) for k in ("a", "b"))
    except (KeyError, TypeError) as error:
        raise ValueError("un mur : ses deux bouts (longitude, latitude)") from error
    if ends[0] == ends[1]:
        raise ValueError("un mur : deux bouts distincts")
    return ends


def _since(sent: dict) -> int:
    """The save a wall or a removal sent back first was in (0: new)."""
    since = sent.get("since") if isinstance(sent, dict) else None
    if since is None:
        return 0
    if not (type(since) is int and since > 0):
        raise ValueError("un mur : l'enregistrement où il est apparu")
    return since


def _drawn(sent: dict, ground: float) -> facades.Wall:
    """A wall drawn on the map, with its top if the page gives one (else see with_drawn)."""
    top = sent.get("top") if isinstance(sent, dict) else None
    if top is not None and not (number(top) and ground < top <= ground + HIGHEST_WALL_M):
        raise ValueError(f"un mur : son haut, au-dessus de la rue (au plus {HIGHEST_WALL_M:g} m)")
    top = None if top is None else float(top)
    return facades.Wall(*_ends(sent), top, "drawn", since=_since(sent))


def _tinted(view: np.ndarray, metres: np.ndarray) -> np.ndarray:
    """A view tinted by how far each pixel stands: warm near, cool far; the sky untouched."""
    low, high = TINT_M
    t = np.log(np.clip(metres, low, high).astype(np.float32) / low) / float(np.log(high / low))
    tint = (1 - t)[..., None] * WARM + t[..., None] * COOL
    mixed = cv2.addWeighted(view.astype(np.float32), 0.55, tint, 0.45, 0)
    return np.where(np.isfinite(metres)[..., None], mixed, view).astype(np.uint8)


def _pixels_in(points: np.ndarray, sphere: match.Panorama, view: ViewOf) -> np.ndarray:
    """Where points of today (n × 3) fall in a view of the panorama, SHOWN square (NaN behind)."""
    rays = points - _at(sphere)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return registration.view_pixels(rays @ sphere.axes.T, view, sphere.axes, SHOWN)


def _walls_in_view(scene: facades.Scene, sphere: match.Panorama, view: ViewOf) -> list[dict]:
    """Each wall's foot (on the street) and top as a view of the panorama shows them: points of
    a view SHOWN square along it (none where behind the camera)."""
    s = np.linspace(0.0, 1.0, WALL_SAMPLES)[:, None]
    found = []
    for i, w in enumerate(scene.walls):
        plan = np.asarray(w.a) + s * (np.asarray(w.b) - np.asarray(w.a))
        lines = {}
        for name, height in (("foot", scene.ground), ("top", w.top)):
            px = _pixels_in(np.column_stack([plan, np.full(len(plan), height)]), sphere, view)
            lines[name] = [p.tolist() if np.isfinite(p).all() else None for p in px]
        if any(lines["foot"]) or any(lines["top"]):
            found.append({"i": i, "made": w.made, **lines})
    return found


def _degrees(x: float, y: float) -> list[float]:
    at = to_degrees(Point(x, y))
    return [at.x, at.y]


def _walls_shown(
    scene: facades.Scene, segments: list[facades.Segment], own: dict | None = None
) -> dict:
    """A panorama's walls as the page draws them on the map (degrees; a wall drawn, with the
    panorama where it was: the page sends back its own), with BD TOPO's facades near it, the
    neighbours they were fitted from and how many details, the street's level (walls' heights
    are shown over it); why there are none. A wall drawn at this panorama says where it stands
    among its own (`own`: by its ends; `mine`, else none)."""

    def mine(w: facades.Wall) -> int | None:
        here = w.made == "drawn" and w.at == scene.panorama
        return (own or {}).get((w.a, w.b)) if here else None

    return {
        "details": scene.details,
        "ground": scene.ground,
        "walls": [
            {
                "a": _degrees(*w.a),
                "b": _degrees(*w.b),
                "top": w.top,
                "made": w.made,
                "at": w.at,
                "mine": mine(w),
            }
            for w in scene.walls
        ],
        "neighbours": list(scene.neighbours),
        "segments": [[_degrees(*a), _degrees(*b)] for a, b in segments],
        "why": "" if scene.walls else _no_walls(scene),
    }


def _metres(lon: float, lat: float) -> tuple[float, float]:
    here = to_metres(Point(lon, lat))
    return here.x, here.y


def _shown(photo: dict) -> dict:
    """A photo as the page gets it (not its file, its image's hash nor a print proposed)."""
    return {k: v for k, v in photo.items() if k not in ("image", "inputs", "print")}


def print_key(found: dict) -> list:
    """What a print proposed is answered for: its panorama and matrix, to 1e-4 (fitted again
    alike by other code, the same print: not asked again)."""
    return [found["panorama"], *(round(float(v), 4) for v in found["m"])]


def proposed_prints(sources: Sources) -> dict[str, dict]:
    """The prints proposed to photos placed by hand (a photo's "print") not answered yet (see
    Sources.print_choices, print_key), by photo."""
    answered = {(r["photo_id"], tuple(r["print"])) for r in rows(sources.print_choices)}
    return {
        i: p["print"]
        for i, p in sources.photos.items()
        if p.get("print") and (i, tuple(print_key(p["print"]["registration"]))) not in answered
    }


def _print_answered(sources: Sources, photo_id: str, choice: str) -> dict:
    """The print proposed to a photo answered: taken, or the hand's placement kept."""
    offered = sources.photos[photo_id]["print"]
    row = {"photo_id": photo_id, "made": offered["made"], "choice": choice}
    return append_row(sources.print_choices, {**row, "print": print_key(offered["registration"])})


def carried(sources: Sources) -> dict[str, dict]:
    """The photos proposed from those placed; none when making them failed (the page goes on)."""
    try:
        return sources.carried()
    except Exception:  # a pair or a feature kept wrong: the queue and the other proposals go on
        traceback.print_exc(file=sys.stderr)
        return {}


def next_photo(sources: Sources, nearest: dict[str, float], where: dict) -> dict:
    """The next photo to place, in the order of queueing.order (`nearest`: metres to the
    nearest panorama, `where`: x, y, by photo), how many are left, and the photos placed (to
    reopen from the map)."""
    held, skipped, answers = placings.state(sources.placings, sources.now)
    # placed on an image the photo no longer has (cropped again): to see again, first
    stale = {
        i
        for i, r in held.items()
        if r["answer"] in placings.PLACED
        and r["inputs"] != sources.photos.get(i, {}).get("inputs", "")
    }
    printed = {i: p for i, p in proposed_prints(sources).items() if i in held and i not in stale}
    again = {**{i: "revoir" for i in sorted(stale)}, **{i: "tirage" for i in sorted(printed)}}
    held = {i: r for i, r in held.items() if i not in again}
    found = queueing.order(
        list(sources.photos),
        where=where,
        held={
            i: {"answer": r["answer"], **dict(zip("xy", _metres(r["lon"], r["lat"]), strict=True))}
            for i, r in held.items()
        },
        skipped=skipped,
        ahead={**again, **sources.ahead()},
        graph=sources.graph,
        nearest_m=nearest,
        answered=sum(i in sources.photos for i in answers),
    )
    head = found and {"id": found[0][0], **_shown(sources.photos[found[0][0]]), "why": found[0][1]}
    if head and head["id"] in printed:  # its hand placement, and the print proposed beside
        head.update(reopened(sources, head["id"]), why=head["why"], print=printed[head["id"]])
    offered = head and "print" not in head and sources.offer(head["id"])
    if offered:  # opened on match's pairs, in the panorama it found them in, at its camera
        camera = ("lon", "lat", "heading")
        head.update(
            offer={k: v for k, v in offered.items() if k not in camera},
            **{k: offered[k] for k in camera},
        )
    proposed = head and "print" not in head and not offered and carried(sources).get(head["id"])
    if proposed:  # opened where its source was placed, on the panorama it was carried onto
        head.update(
            registration=registration.to_json(proposed["registration"]),
            answer="fits",
            carried_from=proposed["carried_from"],
            **{k: proposed[k] for k in ("lon", "lat", "heading")},
        )
    return {"photo": head or None, "left": len(found), "placed": _placed(held, sources)}


def _placed(held: dict[str, dict], sources: Sources) -> list[dict]:
    """The photos placed, as the map shows them (to reopen)."""
    return [
        {"id": i, "answer": r["answer"], "lon": r["lon"], "lat": r["lat"]}
        for i, r in held.items()
        if i in sources.photos
    ]


def reopened(sources: Sources, photo_id: str) -> dict:
    """A photo answered, as the page shows it again: its answer's place and registration."""
    row = placings.holding(sources.placings, sources.now)[photo_id]
    same_image = row["inputs"] == sources.photos[photo_id].get("inputs", "")
    return {
        "id": photo_id,
        **_shown(sources.photos[photo_id]),
        **{k: row[k] for k in ("lon", "lat", "heading", "answer", "carried_from", "flipped")},
        "fit": row.get("fit"),  # kept in parallax: the page says so (its camera is not shown again)
        "registration": row["registration"] if same_image else None,  # made on another image
    }


def suggested(
    photo_px: np.ndarray,
    view_px: np.ndarray,
    scores: np.ndarray,
    photo_size: tuple[int, int],
    most: int = SUGGESTED,
    side: int = SHOWN,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Pairs to propose from matches between a photo and a view (pixels in each, scores): those
    agreeing on one facade's geometry (a homography, RANSAC within SUGGEST_PX), the best first,
    each next one the farthest on the photo from those taken: `most` at most, spread over it;
    and how many agree. None when fewer than SUGGEST_LEAST agree, or they spread over the view
    (`side` pixels square) far less than over the photo (of `photo_size`: SUGGEST_SCALE): the
    view does not show what the photo shows."""
    none = np.empty((0, 2)), np.empty((0, 2))
    if len(photo_px) < SUGGEST_LEAST:
        return *none, 0
    _, inliers = cv2.findHomography(photo_px, view_px, cv2.RANSAC, SUGGEST_PX)
    kept = np.empty(0, int) if inliers is None else np.flatnonzero(inliers.ravel())
    if len(kept) < SUGGEST_LEAST:
        return *none, len(kept)
    on_view = np.std(view_px[kept], axis=0).mean() / side
    on_photo = np.std(photo_px[kept], axis=0).mean() / max(photo_size)
    if on_view < SUGGEST_SCALE * on_photo:
        return *none, len(kept)
    kept = kept[np.argsort(-scores[kept], kind="stable")]
    taken = kept[most_spread(photo_px[kept], most)]
    return photo_px[taken], view_px[taken], len(kept)


def most_spread(at: np.ndarray, most: int) -> list[int]:
    """Up to `most` of the points `at` (pixels), the most spread: the first, then each in turn
    the farthest from those chosen (none where one is already: never twice the same)."""
    chosen: list[int] = []
    if len(at):
        chosen.append(0)
        gap = np.hypot(*(at - at[0]).T)
        while len(chosen) < min(most, len(at)):
            far = int(np.argmax(gap))
            if gap[far] == 0:
                break
            chosen.append(far)
            gap = np.minimum(gap, np.hypot(*(at - at[far]).T))
    return chosen


def _jpeg(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def _read(path: Path | str, what: str) -> np.ndarray:
    """An image read from disk; refused with `what` it is when it cannot be read (the page is
    told, and it is read again next time: never kept as missing)."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"{what} est illisible ({path})")
    return image


def serve(sources: Sources, port: int) -> HTTPServer:
    spheres = {p.id: p for p in sources.spheres}
    around = Around(sources.spheres)
    where = {i: _metres(p["lon"], p["lat"]) for i, p in sources.photos.items()}
    nearest = {}
    for photo_id, (x, y) in where.items():
        found = around.near(x, y)
        nearest[photo_id] = found[0][1] if found else np.inf
    proposals: dict[tuple[str, str], dict | None] = {}  # made once per photo and panorama
    matching = sources.matching  # one proposal at a time (the matcher and its caches)

    def near(lon: float, lat: float) -> list[dict]:
        found = []
        for p, metres in around.near(*_metres(lon, lat)):
            east, north = _degrees(p.x, p.y)
            found.append(
                {
                    "id": p.id,
                    "lon": east,
                    "lat": north,
                    "metres": round(metres, 1),
                    "fixed": p.id in sources.fixed,  # placed by COLMAP itself: depth surer
                }
            )
        return found

    def proposal(photo_id: str, panorama: str) -> dict | None:
        """Carried from a photo placed (as the answers stand now), else made once; none when
        making it failed (the user places by points)."""
        found = carried(sources).get(photo_id)
        if found and found["registration"].panorama == panorama:
            return {
                "registration": registration.to_json(found["registration"]),
                "carried_from": found["carried_from"],
            }
        with matching:
            if (photo_id, panorama) not in proposals:
                try:
                    found = sources.proposal(photo_id, panorama)
                except Exception:  # the matcher, its models, memory: the page goes on
                    traceback.print_exc(file=sys.stderr)
                    found = None
                proposals[photo_id, panorama] = found and {
                    "registration": registration.to_json(found["registration"]),
                    "carried_from": found["carried_from"],
                }
            return proposals[photo_id, panorama]

    fetching = defaultdict(threading.Lock)  # each larger picture fetched once at a time
    missed: dict[str, float] = {}  # when one could not be had

    @lru_cache(maxsize=KEPT_PICTURES)
    def larger(panorama: str) -> np.ndarray:  # only those had: one not had is asked again
        found = sources.full(panorama)
        if found is None or found.shape[1] != 2 * found.shape[0]:  # none, or not all around
            missed[panorama] = time.monotonic()
            raise LookupError(panorama)
        return found

    @lru_cache(maxsize=KEPT_PICTURES)
    def own(panorama: str) -> np.ndarray:
        return _read(spheres[panorama].path, f"l'image du panorama {panorama[:8]}")

    def picture(panorama: str) -> np.ndarray:
        """The panorama's larger picture, else its own (asked for the larger again RETRY_S
        after it could not be had); one fetched never holds up the views of another."""
        with fetching[panorama]:
            if time.monotonic() - missed.get(panorama, -np.inf) >= RETRY_S:
                try:
                    return larger(panorama)
                except LookupError:
                    pass
            return own(panorama)

    @lru_cache(maxsize=2)  # the photo being placed, as it is and turned over
    def photo_image(photo_id: str, flipped: bool) -> np.ndarray:
        image = _read(sources.photos[photo_id]["image"], f"l'image de la photo {photo_id}")
        return image[:, ::-1].copy() if flipped else image

    def cut(panorama: str, view: ViewOf) -> np.ndarray:
        sphere = spheres[panorama]
        return match.perspective(
            picture(panorama), sphere.axes, view.heading, view.fov, SHOWN, view.pitch
        )

    @lru_cache(maxsize=4)  # the views a photo is laid in, while it is placed
    def view_cut(panorama: str, view: ViewOf) -> np.ndarray:
        return cut(panorama, view)

    def known(body: dict) -> tuple[str, match.Panorama | None]:
        photo_id = body.get("photo_id")
        if photo_id not in sources.photos:
            raise ValueError(f"photo inconnue : {photo_id}")
        panorama = body.get("panorama")
        if panorama is not None and panorama not in spheres:
            raise ValueError(f"panorama inconnu : {panorama}")
        return photo_id, spheres.get(panorama)

    def here(sphere: match.Panorama | None) -> match.Panorama:
        if sphere is None:
            raise ValueError("le panorama où poser la photo manque")
        return sphere

    @lru_cache(maxsize=64)
    def walk_cut(photo_id: str) -> prints.Cut:
        """What the walk cuts of a photo: as its prints were fitted on (`cut`, see
        cli._placing_prints), else as tirages will cut it (prints.plate_cut: the walk's framing,
        `plate` and `label`, less its margins and mount, the mount's edges set by eye)."""
        about = sources.photos[photo_id]
        if about.get("cut"):
            return prints.Cut.drawn(about["cut"], (None, None))
        scan = _read(about["image"], f"l'image de la photo {photo_id}")
        return prints.plate_cut(scan, about.get("plate"), about.get("label"), about.get("mount"))

    def cut_of(photo_id: str, flipped: bool) -> prints.Cut:
        """What the walk cuts of a photo, as shown (mirrored or not): its plate, its label."""
        found = walk_cut(photo_id)
        return found.mirrored() if flipped else found

    def plate_of(body: dict) -> Crop:
        """The plate of the photo a request is about, as shown (mirrored or not)."""
        return cut_of(body["photo_id"], bool(body.get("flipped"))).plate or WHOLE

    def clicked(body: dict, photo_id: str) -> tuple[np.ndarray, np.ndarray, ViewOf, tuple]:
        """The pairs a request sends, the view they were clicked in, and the photo's size."""
        size = photo_image(photo_id, bool(body.get("flipped"))).shape[:2]
        pairs = (np.array(body["photo_px"], float), np.array(body["view_px"], float))
        return *pairs, ViewOf(**body["view"]), size

    def neighbour(body: dict) -> match.Panorama:
        other = spheres.get(body.get("neighbour"))
        if other is None:
            raise ValueError(f"panorama voisin inconnu : {body.get('neighbour')}")
        return other

    def ray_at(px: list, view: ViewOf, sphere: match.Panorama) -> np.ndarray:
        return _rays(np.array([px], float), view, sphere)[0]

    def second_of(sent: dict, view: ViewOf, sphere: match.Panorama) -> Second:
        """A second click sent (a neighbour, and where in its view facing as `view`), set right
        against the panorama shown."""
        if not isinstance(sent, dict):
            raise ValueError("un second clic : le panorama voisin et le point cliqué")
        other = neighbour(sent)
        second = _second(sources.pair(sphere.id, other.id), ray_at(sent["px"], view, other))
        if second is None:
            raise ValueError(NOT_SET_RIGHT)
        return second

    def seconds_of(body: dict, view: ViewOf, sphere: match.Panorama) -> list[Second | None]:
        """The pairs' second clicks a request sends (each none, or as second_of)."""
        sent = body.get("second_clicks") or []
        if sent and not (isinstance(sent, list) and len(sent) == len(body["photo_px"])):
            raise ValueError("un second clic par paire, ou aucun")
        return [None if s is None else second_of(s, view, sphere) for s in sent]

    def walls_shown(sphere: match.Panorama, body: dict) -> dict:
        """A panorama's walls as the page draws them (see _walls_shown), with its own walls
        drawn and removed as saved (`mine`, however far: what the page edits and sends back to
        /api/walls)."""
        drawn, removed, ages = (
            facades.saved_at(sources.walls, sphere.id, sources.now)
            if sources.walls
            else ([], [], [])
        )
        scene = scene_of(sphere, body)
        mine = {  # with the save each first was in, sent back unchanged (see facades.record)
            "drawn": [
                {"a": _degrees(*w.a), "b": _degrees(*w.b), "top": w.top, "since": w.since}
                for w in drawn
            ],
            "removed": [
                {"a": _degrees(*a), "b": _degrees(*b), "since": s}
                for (a, b), s in zip(removed, ages, strict=True)
            ],
        }
        own = {(w.a, w.b): k for k, w in enumerate(drawn)}
        shown = _walls_shown(scene, sources.segments(sphere.x, sphere.y), own)
        low, high = depth.NEAR_M
        candidates = [  # the panoramas the walls may come from: 2–15 m from this one, and where
            {
                "id": p.id,
                "metres": round(float(d), 1),
                "fixed": p.id in sources.fixed,
                "at": _degrees(p.x, p.y),
            }
            for p, d in around.near(sphere.x, sphere.y, high)
            if d >= low and p.id != sphere.id
        ]
        return shown | {
            "mine": mine,
            # the neighbour shown for second clicks: the one giving most where the view looks
            "best": next(iter(aimed(sphere, scene, body)), None),
            "candidates": candidates,
        }

    def chosen(body: dict) -> tuple[str, ...] | None:
        """The neighbours the user chose for the walls (none: those 2-15 m off)."""
        named = body.get("neighbours")
        if named is not None and not (placings.names(named) and all(n in spheres for n in named)):
            raise ValueError("des panoramas voisins connus, ou aucun")
        return None if named is None else tuple(sorted(set(named)))  # (): none, walls drawn only

    def aimed(sphere: match.Panorama, scene: facades.Scene, body: dict) -> list[str]:
        """The walls' neighbours, those giving most where the request's view looks first (its
        heading: the view's, else sent alone; none: as they are)."""
        view = body.get("view") or {}
        heading, fov = view.get("heading", body.get("heading")), view.get("fov", match.VIEW_FOV)
        if not (number(heading) and number(fov)):
            return list(scene.neighbours)
        return sources.aimed(sphere.id, scene.neighbours, float(heading), float(fov))

    def scene_of(sphere: match.Panorama, body: dict) -> facades.Scene:
        """Today's walls around a panorama, from the neighbours a request chose (else those
        2-15 m off); refused without the matcher."""
        try:  # made with the matcher: whatever fails there, the page is told why
            found = sources.scene(sphere.id, chosen(body))
        except ValueError:
            raise
        except Exception as error:
            raise ValueError(f"profondeur impossible à faire ici : {error}") from error
        if found is None:
            low, high = depth.NEAR_M
            raise ValueError(f"pas de panorama voisin à {low:g}–{high:g} m : pas de parallaxe ici")
        return found

    @lru_cache(maxsize=KEPT_VIEWS)
    def fill_of(scene: facades.Scene) -> Fill | None:
        """The model's depth where the scene's walls say nothing (see depthmaps.Filler)."""
        return sources.fill(scene)

    @lru_cache(maxsize=KEPT_VIEWS)
    def metres_in(scene: facades.Scene, view: ViewOf) -> np.ndarray:
        # the depth a clicked pair gets: the walls, else the model (as for the pairs)
        fill = fill_of(scene)
        along = None if fill is None else (lambda rays: _depth(scene, rays, fill)[0])
        return facades.in_view(scene, view, SHOWN, along).astype(np.float32)

    def take_print(photo_id: str, found: dict, seconds: float) -> dict:
        """The print proposed to a photo placed by hand, saved as its answer: where the hand's
        answer put the photographer, the way round it was shown, carried from nothing."""
        laid = registration.from_json(found)
        if laid.panorama not in spheres:
            raise ValueError(f"panorama inconnu : {laid.panorama}")
        held, kept = (
            placings.holding(sources.placings, sources.now)[photo_id],
            spheres[laid.panorama],
        )
        return placings.record(
            sources.placings,
            photo_id,
            "fits",
            seconds,
            lon=held["lon"],
            lat=held["lat"],
            heading=held["heading"],
            registration=laid,
            flipped=held.get("flipped", False),
            inputs=sources.photos[photo_id].get("inputs", ""),
            panorama_at=poses.at(kept.x, kept.y, kept.azimuth),
        )

    def answered_in_parallax(body: dict, photo_id: str, sphere: match.Panorama) -> dict:
        """The camera an answer kept in parallax keeps: made again from its pairs and the pin
        the fit started from (`parallax`: lon, lat; the answer's own place may be the position
        accepted since), never what the page sent back; with each pair's depth and what gave
        it, and the neighbours the walls were fitted from."""
        photo_px, view_px, view, size = clicked({**body, **body["pairs"]}, photo_id)
        start = _metres(body["parallax"]["lon"], body["parallax"]["lat"])
        scene = scene_of(sphere, body)
        seconds = seconds_of(body["pairs"], view, sphere)
        found = parallax(
            photo_px, view_px, view, sphere, size, scene, start, False, seconds, fill=fill_of(scene)
        )
        return {
            "camera": found["standing"],
            "metres": found["metres"],
            "source": found["source"],
            "neighbours": found["neighbours"],
            "chosen": found["chosen"],
            "start": body["parallax"],  # where the fit started (a fair comparison starts there)
        }

    class Handler(localpage.Handler):
        def do_GET(self) -> None:  # noqa: N802 (http.server's naming)
            url = urlsplit(self.path)
            route, ask = unquote(url.path), parse_qs(url.query)
            parts = route.strip("/").split("/")
            try:
                if route == "/":
                    self._send(200, localpage.page(PAGE), "text/html; charset=utf-8")
                elif route == "/api/queue":
                    self._json({"settings": settings(), **next_photo(sources, nearest, where)})
                elif parts[:2] == ["api", "reopen"] and len(parts) == 3:
                    self._json(reopened(sources, parts[2]))
                elif route == "/api/near":
                    self._json(near(float(ask["lon"][0]), float(ask["lat"][0])))
                elif parts[:2] == ["api", "proposal"] and len(parts) == 4:
                    self._json(proposal(parts[2], parts[3]))
                elif parts[0] == "photo" and len(parts) == 2 and parts[1] in sources.photos:
                    flipped = ask.get("flipped", ["0"])[0] == "1"
                    self._send(200, _jpeg(photo_image(parts[1], flipped)), "image/jpeg")
                elif parts[0] == "view" and len(parts) == 2 and parts[1] in spheres:
                    view = ViewOf(
                        float(ask["heading"][0]),
                        float(ask.get("pitch", [match.VIEW_PITCH])[0]),
                        float(ask.get("fov", [match.VIEW_FOV])[0]),
                    )
                    self._send(200, _jpeg(cut(parts[1], view)), "image/jpeg")
                else:
                    self._send(404, b"not found", "text/plain")
            except (KeyError, ValueError) as error:
                self._send(400, str(error).encode(), "text/plain; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._body()
                photo_id, sphere = known(body)
                if self.path == "/api/answer":
                    found = body.get("registration")
                    found = found and registration.from_json(found)
                    if found and found.panorama not in spheres:
                        raise ValueError(f"panorama inconnu : {found.panorama}")
                    pairs = body.get("pairs")
                    if pairs is not None and not found:
                        raise ValueError("des paires vont avec leur panorama")
                    kept = spheres[found.panorama] if found else None
                    standing = None
                    if body.get("parallax"):
                        if pairs is None:
                            raise ValueError("une réponse en parallaxe garde ses paires")
                        standing = answered_in_parallax(body, photo_id, kept)
                    saved = None if pairs is None else kept_pairs(pairs, kept, spheres)
                    fitted_as = body.get("fitted_as") if found else None
                    held = placings.holding(sources.placings, sources.now).get(photo_id)
                    if (  # saved again on the same fit (reopened, its cone turned): kept
                        saved is None
                        and body.get("answer") == "points"
                        and held
                        and held.get("pairs")
                        and placings.registration_of(held) == found
                    ):
                        saved, standing = held["pairs"], held.get("standing")
                        fitted_as = held.get("fitted_as")
                    self._json(
                        placings.record(
                            sources.placings,
                            photo_id,
                            body.get("answer"),
                            body.get("seconds"),
                            lon=body.get("lon"),
                            lat=body.get("lat"),
                            heading=body.get("heading"),
                            registration=found,
                            flipped=body.get("flipped", False),
                            carried_from=body.get("carried_from"),
                            inputs=sources.photos[photo_id].get("inputs", ""),
                            pairs=saved,
                            standing=standing,
                            panorama_at=kept and poses.at(kept.x, kept.y, kept.azimuth),
                            fitted_as=fitted_as,
                        )
                    )
                    if body.get("answer") in placings.PLACED and photo_id in proposed_prints(
                        sources
                    ):
                        _print_answered(sources, photo_id, "mine")  # answered otherwise: kept
                elif self.path == "/api/print":  # a print proposed, answered
                    offered = proposed_prints(sources).get(photo_id)
                    if not offered or body.get("made") != offered["made"]:
                        raise ValueError("ce tirage n'est plus proposé : recharger la page")
                    if body.get("choice") not in ("mine", "print"):
                        raise ValueError("un tirage proposé : « mine » ou « print »")
                    saved = None
                    if body["choice"] == "print":  # its answer saved first: taken only then
                        saved = take_print(
                            photo_id, offered["registration"], body.get("seconds", 0.0)
                        )
                    self._json(
                        {**_print_answered(sources, photo_id, body["choice"]), "answer": saved}
                    )
                elif self.path == "/api/suggest":  # pairs proposed in the view shown
                    sphere, view = here(sphere), ViewOf(**body["view"])
                    flipped = bool(body.get("flipped"))
                    picture = photo_image(photo_id, flipped)
                    try:
                        with sources.matching:
                            found = sources.match_pictures(
                                picture, flipped, cut(sphere.id, view), photo_id
                            )
                        photo_px, view_px, agreeing = suggested(*found, picture.shape[:2])
                    except (RuntimeError, OSError, cv2.error) as error:  # the matcher's
                        self._send(
                            500,
                            f"appariement impossible : {error}".encode(),
                            "text/plain; charset=utf-8",
                        )
                        return
                    self._json(
                        {
                            "photo_px": photo_px.tolist(),
                            "view_px": view_px.tolist(),
                            "matched": len(found[0]),
                            "agreeing": agreeing,
                        }
                    )
                elif self.path == "/api/fit":
                    sphere = here(sphere)
                    photo_px, view_px, view, size = clicked(body, photo_id)
                    self._json(flat(photo_px, view_px, view, sphere, size, plate_of(body))[0])
                elif self.path == "/api/depth":
                    self._json(walls_shown(here(sphere), body))
                elif self.path == "/api/walls":  # the panorama's own walls drawn and removed
                    sphere = here(sphere)
                    if sources.walls is None:
                        raise ValueError("pas de fichier où garder les murs dessinés")
                    ground = sphere.z - PANORAMA_HEIGHT_M
                    sent = [body.get(k) for k in ("drawn", "removed")]
                    if not all(isinstance(s, list) for s in sent):
                        raise ValueError("les murs dessinés et ceux retirés : deux listes")
                    drawn = [_drawn(w, ground) for w in sent[0]]
                    removed = [_ends(r) for r in sent[1]]
                    ages = [_since(r) for r in sent[1]]
                    facades.record(
                        sources.walls,
                        sphere.id,
                        drawn,
                        removed,
                        ages,
                        at=poses.at(sphere.x, sphere.y, sphere.azimuth),
                    )
                    self._json(walls_shown(sphere, body))
                elif self.path == "/api/second":
                    sphere, view = here(sphere), ViewOf(**body["view"])
                    second = second_of({**body, "px": body["neighbour_px"]}, view, sphere)
                    met = _second_depth(sphere, ray_at(body["view_px"], view, sphere), second)
                    self._json({"metres": met})
                elif self.path == "/api/epipolar":
                    sphere, other, view = here(sphere), neighbour(body), ViewOf(**body["view"])
                    along = np.geomspace(*EPIPOLAR_M, EPIPOLAR_SAMPLES)[:, None]
                    seen = _at(sphere) + along * ray_at(body["view_px"], view, sphere)
                    at, turn = _set_right(sources.pair(sphere.id, other.id), other)
                    recorded = _at(other) + (seen - at) @ turn  # as its view was cut
                    px = _pixels_in(recorded, other, view)
                    self._json({"line": px[np.isfinite(px).all(axis=1)].tolist()})
                elif self.path == "/api/wallsview":
                    sphere, view = here(sphere), ViewOf(**body["view"])
                    scene = scene_of(sphere, body)
                    self._json({"walls": _walls_in_view(scene, sphere, view)})
                elif self.path == "/api/depthview":
                    sphere, view = here(sphere), ViewOf(**body["view"])
                    metres = metres_in(scene_of(sphere, body), view)
                    self._send(200, _jpeg(_tinted(cut(sphere.id, view), metres)), "image/jpeg")
                elif self.path == "/api/parallax":
                    sphere = here(sphere)
                    photo_px, view_px, view, size = clicked(body, photo_id)
                    scene = scene_of(sphere, body)
                    pin = _metres(body["lon"], body["lat"])
                    seconds = seconds_of(body, view, sphere)
                    self._json(
                        parallax(
                            photo_px,
                            view_px,
                            view,
                            sphere,
                            size,
                            scene,
                            pin,
                            True,
                            seconds,
                            fill=fill_of(scene),
                            plate=plate_of(body),
                        )
                    )
                elif self.path == "/api/composite":  # as the 3D walk will draw it
                    given = registration.from_json(body["registration"])
                    flipped = bool(body.get("flipped"))
                    drawn = cut_of(photo_id, flipped)
                    composite = registration.composite(
                        view_cut(given.panorama, given.view),
                        photo_image(photo_id, flipped),
                        given,
                        given.view,
                        spheres[given.panorama].axes,
                        drawn.plate or WHOLE,
                        drawn.label,
                    )
                    self._send(200, _jpeg(composite), "image/jpeg")
                else:
                    self._send(404, b"not found", "text/plain")
            except (ValueError, KeyError, TypeError) as error:
                self._send(400, str(error).encode(), "text/plain; charset=utf-8")

    return localpage.server(Handler, port, threaded=True)
