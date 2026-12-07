"""Chaining: old photos placed, round after round, from old photos already placed near them
(their anchors), the chained photo most in doubt set aside and the rounds run again; and the
chaining's known-answer check (photos placed against today held out, cut, placed again). What
it works on (the walk, the stores, round 0) is gathered by cli's _Chaining (see Work)."""

import functools
import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from copy import copy as shallow
from dataclasses import asdict, fields, replace
from typing import NamedTuple, Protocol

import numpy as np
import typer
from scipy.spatial import cKDTree

from flaneur import chain, export, match, paths, scene
from flaneur.gazetteer import angle


class Work(Protocol):
    """What chaining reads (cli's _Chaining): the walk's photos and where each could stand,
    the photos placed against today (round 0), and how a photo is observed, given its
    anchors and placed from them."""

    walk: list[export.WalkPhoto]
    by_id: dict[str, export.WalkPhoto]
    where: dict[str, match.Where]
    heights: scene.CameraHeights
    round_zero: dict[str, chain.Anchor]
    elsewhere: set[str]
    turned_down: set[str]
    refused: set[tuple[str, str]]
    cut: dict[str, match.Observed]

    def inputs(self, photo_id: str) -> str: ...

    def anchor(
        self, photo_id: str, view: match.View, points: match.Points, inputs: str
    ) -> chain.Anchor: ...

    def anchors(
        self, me: export.WalkPhoto, placed: dict[str, chain.Anchor]
    ) -> list[chain.Anchor]: ...

    def observed(self, me: export.WalkPhoto) -> match.Observed | None: ...

    def place(
        self,
        me: export.WalkPhoto,
        observed: match.Observed,
        anchors: list[chain.Anchor],
        trace: match.Trace,
    ) -> match.Found: ...


MERGE_PX = 1.5  # a photo's LoMa-G keypoint this near one of its DISK keypoints: that detail


def rays_at(rays: match.Rays, rows: np.ndarray) -> match.Rays:
    return match.Rays(*(getattr(rays, f.name)[rows] for f in fields(match.Rays)))


def merged(disk: np.ndarray, lomag: np.ndarray, offset: int) -> np.ndarray:
    """The rows of a photo's details its LoMa-G keypoints are: a DISK keypoint's within
    MERGE_PX (the same detail), else their own, after `offset`."""
    own = offset + np.arange(len(lomag))
    if not len(disk) or not len(lomag):
        return own
    pixels, nearest = cKDTree(disk).query(lomag)
    return np.where(pixels <= MERGE_PX, nearest, own)


class LoadedWhenNeeded:
    """A matcher made only when first asked for features or pairs (its model is loaded then):
    those kept are read without it. `precision`: the made matcher's (lomag.LoMaGMatcher's
    for LOMAG), which names the folder its pairs are kept in."""

    def __init__(self, precision: str, make: Callable[[], match.Matcher]) -> None:
        self.precision, self._matcher = precision, functools.cache(make)

    def features(self, bgr: np.ndarray) -> match.Features:
        return self._matcher().features(bgr)

    def match(self, a: match.Features, b: match.Features) -> tuple[np.ndarray, np.ndarray]:
        return self._matcher().match(a, b)


CHAINED = ":from-"  # a chained placement's inputs: then its anchors' (see placed_from)


def is_chained(inputs: str) -> bool:
    return CHAINED in inputs


def keep_chained(photo_id: str, inputs: str, points: match.Points) -> None:
    """Keeps a chained photo's points apart from match's (one file a photo each: a placement
    set aside by eye keeps its own), for the pages (see cli's _kept_store); one placed without
    anchors is a placement against today: nothing kept."""
    if is_chained(inputs):
        chain.Store(paths.CHAINED_POINTS, None).save_points(photo_id, inputs, points)


def unchained(inputs: str) -> str:
    """What the photo of a placement was observed from: its inputs, a chained one's anchors off."""
    return inputs.split(CHAINED, 1)[0]


def placed_from(inputs: str, parents: list[chain.Anchor]) -> str:
    """What a chained photo was placed from: its own inputs, and its anchors' (a verdict on
    it holds while they do); without any, what it was placed from against today."""
    if not parents:
        return inputs
    from_ = repr(sorted((a.id, a.inputs) for a in parents))
    return f"{inputs}{CHAINED}{hashlib.sha1(from_.encode()).hexdigest()[:8]}"


CHAIN_PASSES = 5  # rounds run again without the chained photo most in doubt, at most this often


def set_aside() -> dict[tuple[str, str], str]:
    """The placements judged wrong by eye while the user was away (EYE_CHECKS, not the
    user's verdicts: rows of `photo_id`, `inputs`, `eye` right, doubtful or wrong, `why`):
    the photo and what it was placed from, and why. The last word on each placement holds."""
    last = {}
    if paths.EYE_CHECKS.exists():
        for line in paths.EYE_CHECKS.read_text().splitlines():
            if line.strip() and "inputs" in (row := json.loads(line)):
                last[row["photo_id"], row["inputs"]] = row
    return {k: row.get("why", "") for k, row in last.items() if row.get("eye") == "wrong"}


def passes(
    work: Work,
) -> tuple[dict[str, dict], dict[str, chain.Anchor], dict[str, "Doubt"], dict[str, str]]:
    """Chaining whole (see cli's chain_photos): its rounds run again without the chained photo most
    in doubt, at most CHAIN_PASSES times. The photos chained (their outline not yet
    measured), all those placed, the doubts left and the photos set aside, with why."""
    set_aside: dict[str, str] = {}
    for _ in range(CHAIN_PASSES):
        results, placed = rounds(work, set(set_aside))
        doubts = inconsistent(work, placed, results)
        chained = {k: why for k, why in doubts.items() if k in results}
        if not chained:
            break
        worst = max(chained, key=lambda k: doubts[k].moved)
        typer.echo(f"{worst} : en désaccord ({chained[worst]}), écartée ; tours refaits sans elle")
        set_aside[worst] = str(chained[worst])
    else:  # still in doubt after the last pass: none of them is kept
        set_aside |= {k: str(why) for k, why in chained.items()}
        results, placed = rounds(work, set(set_aside))
    return results, placed, doubts, set_aside


def rounds(work: Work, left_out: set[str]) -> tuple[dict[str, dict], dict[str, chain.Anchor]]:
    """The rounds of chaining from the photos placed against today (round 0), photos
    `left_out` never placed: each photo chained (a Situated's fields, its outline not yet
    measured: NaN; its round and anchors), and all those placed."""
    placed, results = dict(work.round_zero), {}
    tried: dict[str, set[str]] = {}  # the anchors each photo was last tried with
    for k in range(1, chain.MOST_ROUNDS + 1):
        new, why = {}, []
        for me in work.walk:
            if me.id in placed or me.id in left_out or me.id in work.turned_down:
                continue
            if me.id in work.elsewhere:
                continue
            anchors = work.anchors(me, placed)
            ids = {a.id for a in anchors}
            if not anchors or ids == tried.get(me.id):  # nothing new: the same verdict
                continue
            tried[me.id] = ids
            if (observed := work.observed(me)) is None:
                continue
            trace = match.Trace()
            found = work.place(me, observed, anchors, trace)
            if found.camera is not None:
                parents = [a for a in anchors if a.id in chain.provenance(found.points)]
                inputs = placed_from(work.inputs(me.id), parents)
                if (me.id, inputs) in work.refused:
                    trace.verdict = "refusée"
                else:
                    new[me.id] = (found, inputs)
            why.append({"verdict": trace.verdict})
        typer.echo(f"tour {k} : {len(new)} photos situées ; les autres : {match.funnel(why)}")
        for photo_id, (found, inputs) in new.items():
            camera = found.camera
            x, y = work.where[photo_id].around
            situated = match.Situated.of(
                camera,
                street=work.heights.street(camera.x, camera.y),
                walls=found.walls,
                moved_m=float(np.hypot(camera.x - x, camera.y - y)),
                inputs=inputs,
                outline=float("nan"),
            )
            parents = chain.provenance(found.points)
            results[photo_id] = {"situated": asdict(situated), "round": k, "from": parents}
            typer.echo(f"{photo_id} : situé au tour {k} ({camera.agree} points), depuis {parents}")
            placed[photo_id] = work.anchor(photo_id, camera, found.points, inputs)
        if not new:
            break
    return results, placed


def moved(camera: match.View, view: match.View) -> tuple[float, float]:
    """How far a camera found stands from another, and how far it turns from it."""
    return (
        float(np.hypot(camera.x - view.x, camera.y - view.y)),
        abs(float(angle(camera.heading, view.heading))),
    )


def too_far(metres: float, degrees: float) -> bool:
    """Whether a camera found again stands or turns too far from where it was to be the same."""
    return metres > match.CHECK_M or degrees > match.CHECK_DEG


class Doubt(NamedTuple):
    moved: float  # metres; infinite when no longer placed
    why: str

    def __str__(self) -> str:
        return self.why


def inconsistent(
    work: Work, placed: dict[str, chain.Anchor], results: dict[str, dict]
) -> dict[str, Doubt]:
    """The photos placed that, solved again with the others' points as well as their own
    (not those of the photos chained from them, which hold theirs), move more than CHECK_M
    or CHECK_DEG, or are no longer placed (one with no other near it is not solved again:
    nothing has changed for it)."""
    doubts = {}
    for photo_id, anchor in placed.items():
        me = work.by_id[photo_id]
        mine = chained_from(results, photo_id)
        others = [a for a in work.anchors(me, placed) if a.id not in mine]
        if not others or (observed := work.observed(me)) is None:
            continue
        trace = match.Trace()
        camera = work.place(me, observed, others, trace).camera
        if camera is None:
            doubts[photo_id] = Doubt(float("inf"), f"plus située : {trace.verdict}")
        elif too_far(*(off := moved(camera, anchor.view))):
            doubts[photo_id] = Doubt(off[0], f"bouge de {off[0]:.1f} m, {off[1]:.1f}°")
    return doubts


def chained_from(results: dict[str, dict], photo_id: str) -> set[str]:
    """The photos chained, directly or not, from `photo_id` (results in round order)."""
    found = {photo_id}
    for k, row in results.items():
        if found & set(row["from"]):
            found.add(k)
    return found - {photo_id}


CHECK_BLOCK_M = 150  # the chaining's check: photos in a block this wide held out together


CHECK_FOLDS = 5  # the blocks, in this many sets: one held out at a time


CHECK_HALVINGS = 12  # a photo held out: its rays halved at most this often


CHECK_FEWEST_RAYS = 8  # one matching still places from this few: left out of the check


DECOY_M = (30, 150)  # a decoy: a photo confirmed this far from the one it is given for


CHAIN_CHECK_LEAST = 10  # photos held out and placed again, for the check to tell anything


CHAIN_CHECK_WRONG = 0.1  # of them, at most this share off by more than CHECK_M or CHECK_DEG


def check_fold(x: float, y: float) -> int:
    """The set a camera's block falls in (see CHECK_BLOCK_M, CHECK_FOLDS)."""
    return hash((int(x // CHECK_BLOCK_M), int(y // CHECK_BLOCK_M))) % CHECK_FOLDS


def degraded(
    observed: match.Observed, where: match.Where, rng: np.random.Generator
) -> match.Observed | None:
    """A photo placed against today made like those chaining has to place: its rays drawn at
    random and halved until matching alone no longer places it (at most CHECK_HALVINGS
    times); none if it still does from CHECK_FEWEST_RAYS rays or fewer."""
    rays = observed.rays
    for _ in range(CHECK_HALVINGS + 1):
        cut = replace(observed, rays=rays)
        if match.place(cut, where, match.Trace()).camera is None:
            return cut
        if len(rays.keys) <= CHECK_FEWEST_RAYS:
            return None
        rays = rays_at(rays, np.sort(rng.permutation(len(rays.keys))[: len(rays.keys) // 2]))
    return None


def replay(
    work: Work,
    held: dict[str, match.Observed],
    decoys: dict[str, tuple[match.Observed, str]],
) -> Work:
    """Chaining with confirmed photos held out of round 0: each `held` observed as cut (see
    degraded), each decoy as cut and given for being where another held photo stands
    (`decoys`: its cut observation and that photo). What was read is shared with `work`."""
    replay = shallow(work)
    replay.cut = held | {d: seen for d, (seen, _) in decoys.items()}
    replay.round_zero = {k: a for k, a in work.round_zero.items() if k not in replay.cut}
    replay.where = work.where | {
        d: replace(work.where[as_], sights=()) for d, (_, as_) in decoys.items()
    }
    return replay


def off_row(camera: match.View, truth: match.View) -> dict:
    """How far a camera found again stands and turns from the truth, and whether too far."""
    metres, degrees = moved(camera, truth)
    return {"off": [round(metres, 2), round(degrees, 1)], "wrong": too_far(metres, degrees)}


def camera_row(view: match.View) -> list[float]:
    """A camera as the check keeps it: east, north (metres), heading and width (degrees)."""
    return [round(view.x, 2), round(view.y, 2), round(view.heading, 1), round(view.fov, 1)]


class Gate(NamedTuple):
    passed: bool
    wanting: list[str]
    back: int  # photos held out and placed again
    wrong: int  # of them, too far
    fooled: int  # decoys taken


def check_passed(rows: list[dict]) -> Gate:
    """Whether the chaining's check passes, and what it lacks: enough photos held out placed
    again (fewer tell nothing), few of them off, no decoy taken."""
    back = [r for r in rows if r["kind"] == "vérité" and "off" in r]
    wrong = sum(1 for r in back if r["wrong"])
    fooled = sum(1 for r in rows if r["kind"] == "leurre" and r.get("wrong"))
    wanting = [
        need
        for met, need in [
            (len(back) >= CHAIN_CHECK_LEAST, f"au moins {CHAIN_CHECK_LEAST} photos revenues"),
            (wrong <= CHAIN_CHECK_WRONG * len(back), f"au plus {CHAIN_CHECK_WRONG:.0%} fausses"),
            (fooled == 0, "aucun leurre pris"),
        ]
        if not met
    ]
    return Gate(not wanting, wanting, len(back), wrong, fooled)


def by_area(rows: list[dict]) -> dict[str, list[dict]]:
    """The chaining's check's rows, by area (each its `area`)."""
    by_area: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["area"]):
        by_area[r["area"]].append(r)
    return dict(by_area)
