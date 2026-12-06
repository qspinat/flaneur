"""The confirmation page: a local page where the user says yes or no to each photo placed
(against today's panoramas, or chained from other old photos), seeing it beside today's true
view framed as the camera found, with its outlines drawn on that view. Verdicts are appended to
data/overrides/anchors.jsonl (versioned with the code): a "no" withdraws the photo, and the
next chaining places again, without it, the photos it helped place. A "near" (the right
buildings, the camera off) withdraws it too, kept for its camera to be set right later.

A photo not drawn in 3D may have a print proposed (see print_proposals): shown beside its
camera when it has one (« tirage », answered apart from the camera), else as an item of its
own, after the cameras to judge; answers to prints go to data/overrides/print_answers.jsonl,
never with the cameras' verdicts. Local use only."""

import hashlib
from collections.abc import Callable
from http.server import HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote

from flaneur import localpage
from flaneur.sources import append_row, rows, seconds_taken

PAGE = Path(__file__).with_name("confirming_page.html")
VERDICTS = ("yes", "near", "no")
# Why a placement is wrong, said with a "no" (the guards learn from them): a reproduction of
# the photo in today's street (a panel, a poster), another street, not a street view, the
# image mirrored, another reason.
REASONS = ("reproduction", "other_street", "not_street", "mirrored", "other")
# the photo, today's view framed alike, the outlines on it, and so again where today's view sees
# what they show (the parallax of a panorama standing elsewhere set aside)
FRAMES = ("old", "today", "outlines", "parallax", "print", "bare")
# what was on the screen when a print was answered: a print item's views (the print laid in
# today's view, that view bare, the old photo cut to its plate), or a camera item's (the last:
# where the photographer stood, in today's panorama turned around by hand)
VIEWS = ("print", "bare", "old", "today", "outlines", "parallax", "pairs", "photographe")
# the viewer's modules (Photo Sphere Viewer, three), served from the site's own node_modules
MODULE_TYPES = {".js": "text/javascript", ".css": "text/css"}


def record(
    path: Path,
    photo_id: str,
    verdict: str,
    inputs: str,
    seconds: float,
    camera: dict | None = None,
    reason: str | None = None,
    view: str | None = None,
) -> dict:
    """Append the user's verdict on a photo placed from `inputs` (see cli._inputs), with the
    camera judged (`camera`: x, y, heading, fov, horizon), which a verdict follows to a
    placement that hardly moves it (see cli._Judged); a "no" with its `reason` when one was
    given (see REASONS); the `view` it was given on (see VIEWS), when the page says it."""
    _checked(verdict, reason)
    if view is not None and view not in VIEWS:
        raise ValueError(f"une vue est l'une de {VIEWS}")
    row = {
        "photo_id": photo_id,
        "verdict": verdict,
        "inputs": inputs,
        "seconds": seconds_taken(seconds),
    }
    if camera is not None:
        row["camera"] = camera
    if reason is not None:
        row["reason"] = reason
    if view is not None:
        row["view"] = view
    return append_row(path, row)


def record_print(
    path: Path,
    photo_id: str,
    proposed: dict,
    answer: str,
    seconds: float,
    view: str,
    why: str | None = None,
) -> dict:
    """Append the user's answer to a print proposed (`proposed`: what it was `made` from, its
    `key`, see placing.print_key, and its `panorama`): yes, near (the right place, laid
    wrong) or no, with why (see REASONS), and the `view` on the screen (see VIEWS)."""
    _checked(answer, why)
    if view not in VIEWS:
        raise ValueError(f"une vue est l'une de {VIEWS}")
    row = {
        "photo_id": photo_id,
        "made": proposed["made"],
        "print": proposed["key"],
        "panorama": proposed["panorama"],
        "answer": answer,
        "why": why,
        "seconds": seconds_taken(seconds),
        "view": view,
    }
    return append_row(path, row)


def _checked(verdict: object, reason: object) -> None:
    """A verdict (or an answer to a print) is one of VERDICTS, a reason one of REASONS, and
    goes with a no."""
    if verdict not in VERDICTS:
        raise ValueError(f"un verdict est l'un de {VERDICTS}")
    if reason is not None and (verdict != "no" or reason not in REASONS):
        raise ValueError(f"une raison va avec un « non » et est l'une de {REASONS}")


def holds(said: dict | None, proposed: dict) -> bool:
    """Whether an answer to a print (see record_print) was given to this print (`proposed`:
    what it was `made` from, its `key`): another print's (made from other inputs, or in
    another panorama) holds no more."""
    return (
        bool(said) and said.get("made") == proposed["made"] and said.get("print") == proposed["key"]
    )


def answered(path: Path) -> dict[str, dict]:
    """The last answer to a print proposed on each photo (see record_print)."""
    return {row["photo_id"]: row for row in rows(path)}


Point = tuple[float, float]


def point_key(xy) -> Point:
    """A point's pixel on the photo to the thousandth, as kept (chain.Store): what a mark names,
    the same wherever it is made."""
    return round(float(xy[0]), 3), round(float(xy[1]), 3)


def mark_pair(path: Path, photo_id: str, inputs: str, point: Point, wrong: object) -> dict:
    """Append the user's mark on a pair shown (`point`: its point's pixel on the photo, as the
    placement made from `inputs` keeps it — a mark follows its detail, whatever rows a new
    match gives it): wrong (the two details are not the same thing), or that mark taken back."""
    if not isinstance(wrong, bool):
        raise ValueError("une paire est marquée fausse ou ne l'est plus (vrai ou faux)")
    return append_row(
        path,
        {"photo_id": photo_id, "inputs": inputs, "point": list(point_key(point)), "wrong": wrong},
    )


def marked(path: Path) -> dict[tuple[str, str], set[Point]]:
    """The points whose pairs are marked wrong, by placement (photo, inputs): the last mark on
    each holds."""
    last = {(r["photo_id"], r["inputs"], point_key(r["point"])): r["wrong"] for r in rows(path)}
    found: dict[tuple[str, str], set[Point]] = {}
    for (photo_id, inputs, point), wrong in last.items():
        if wrong:
            found.setdefault((photo_id, inputs), set()).add(point)
    return found


def with_marks(scene: dict, wrong: set[Point]) -> dict:
    """A scene's pairs, each saying whether it is marked wrong (`wrong`: their points)."""
    if scene.get("pairs") is None:
        return scene
    return {
        **scene,
        "pairs": [{**p, "wrong": point_key(p["point"]) in wrong} for p in scene["pairs"]],
    }


def queue(
    placed: list[dict],
    verdicts: dict[str, dict],
    prints: list[dict] = (),
    answers: dict[str, dict] | None = None,
) -> list[dict]:
    """The photos placed (`placed`: id, title, round, inputs, `doubt` if the others disagree
    with it, `by` the matcher that found it, why to `check` it closely…), those the user has not
    judged for how they are placed now first, those in doubt or to check first among them,
    round by round; each with its verdict (`verdicts`: the one that holds for each placement as
    it is, see cli._Judged; none: not judged). Then the prints proposed to photos with no
    camera here (`prints`: id, made, agree, near…), those not answered first, the near first
    then by agreeing pairs; the judged cameras, then the answered prints, last. Each print,
    a camera's too, with its answer (`answers`: the last on each photo, see answered; one for
    another print: none)."""
    answers = answers or {}

    def answer(photo_id: str, proposed: dict) -> str | None:
        said = answers.get(photo_id)
        return said["answer"] if holds(said, proposed) else None

    cameras = []
    for photo in placed:
        now = verdicts.get(photo["id"]) or {}
        item = {**photo, "verdict": now.get("verdict"), "reason": now.get("reason")}
        if photo.get("print", {}).get("kind") == "proposal":
            item["print"] = {**photo["print"], "answer": answer(photo["id"], photo["print"])}
        cameras.append(item)
    cameras.sort(
        key=lambda item: (
            item["verdict"] is not None,
            "doubt" not in item and "check" not in item,
            item["round"],
        )
    )
    ids = {photo["id"] for photo in placed}
    items = [{**p, "answer": answer(p["id"], p)} for p in prints if p["id"] not in ids]
    items.sort(key=lambda item: (item["answer"] is not None, not item["near"], -item["agree"]))
    return (
        [c for c in cameras if c["verdict"] is None]
        + [p for p in items if p["answer"] is None]
        + [c for c in cameras if c["verdict"] is not None]
        + [p for p in items if p["answer"] is not None]
    )


def serve(
    placed: list[dict],
    path: Path,
    marks: Path,
    verdicts: Callable[[], dict[str, dict]],
    frame: Callable[..., bytes | None],
    scene: Callable[..., dict | None],
    port: int,
    prints: list[dict] = (),
    print_path: Path | None = None,
    stood: Callable[[str], dict | None] = lambda photo_id: None,
    panorama: Callable[[str], bytes | None] = lambda panorama_id: None,
    modules: Path | None = None,
) -> HTTPServer:
    """`frame(photo_id, part)`: one of its pictures (JPEG), all of one size: the photo
    ("old"), today's real view framed as its camera ("today"), the photo's outlines on that
    view ("outlines"), and drawn where that view sees what they show ("parallax"); None when they
    cannot be drawn. `scene(photo_id)`: what the page draws over them (the pairs its camera was
    found from, the plan around it); None when there is none. Asked with `?from=source`, both
    are given `source=True`: today's view from the panorama the camera was found from, not the
    one next to it. The pairs it gives say which the user marked wrong (`marks`, read anew:
    see mark_pair). `prints`: the prints proposed to photos with no camera here, items of their
    own (see queue: their frames "print", "bare" and "old"); their answers, and those to a
    camera's print proposed, appended to `print_path` (see record_print). `stood(photo_id)`:
    where a camera stood, as panoramas near it see it (see stood.drawn; None: not a camera),
    `panorama(id)` their pictures (JPEG); the viewer turning them around is read from
    `modules` (node_modules: a script or a style sheet, nothing else, nothing outside)."""
    by_id = {photo["id"]: photo for photo in prints} | {photo["id"]: photo for photo in placed}

    def answers() -> dict[str, dict]:
        try:
            return answered(print_path) if print_path else {}
        except (ValueError, KeyError, TypeError):  # the file written wrong: none answered
            return {}

    def verdict(photo: dict, body: dict) -> dict:
        if photo.get("kind") == "print":
            raise ValueError("un tirage proposé se répond par /api/print")
        return record(
            path,
            photo["id"],
            body.get("verdict"),
            photo["inputs"],
            body.get("seconds", 0),
            photo.get("camera"),
            body.get("reason"),
            body.get("view"),
        )

    def print_answer(photo: dict, body: dict) -> dict:
        proposed = photo if photo.get("kind") == "print" else photo.get("print") or {}
        if print_path is None or proposed.get("kind") not in ("print", "proposal"):
            raise ValueError("pas de tirage proposé à cette photo")
        return record_print(
            print_path,
            photo["id"],
            proposed,
            body.get("answer"),
            body.get("seconds", 0),
            body.get("view"),
            body.get("reason"),
        )

    def marks_on(photo: dict) -> set[Point]:
        try:
            return marked(marks).get((photo["id"], photo["inputs"]), set())
        except (ValueError, KeyError, TypeError):  # the file written wrong: none shown
            return set()

    def pair_shown(photo: dict, index: object, source: object) -> dict:
        """The pair the page showed as `index` in the view it showed (`source`: see scene)."""
        if type(index) is not int:
            raise ValueError("une paire est désignée par son numéro")
        for pair in (scene(photo["id"], source=source is True) or {}).get("pairs") or []:
            if pair["index"] == index:
                return pair
        raise ValueError(f"paire inconnue : {index}")

    writes = {  # a verdict on the photo, or a mark on one of its pairs (not a verdict)
        "/api/verdict": verdict,
        "/api/print": print_answer,
        "/api/pair": lambda photo, body: mark_pair(
            marks,
            photo["id"],
            photo["inputs"],
            pair_shown(photo, body.get("index"), body.get("source"))["point"],
            body.get("wrong"),
        ),
    }

    class Handler(localpage.Handler):
        def do_GET(self) -> None:  # noqa: N802 (http.server's naming)
            path, _, query = self.path.partition("?")
            route = unquote(path)
            source = parse_qs(query).get("from") == ["source"]
            parts = [unquote(p) for p in path.strip("/").split("/")]  # ids may hold "/"
            if route == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif route == "/api/queue":
                self._json(queue(placed, verdicts(), prints, answers()))
            elif route == "/api/reasons":
                self._json(list(REASONS))
            elif (
                parts[0] == "frame"
                and len(parts) == 3
                and parts[1] in by_id
                and parts[2] in FRAMES
                and (jpeg := frame(parts[1], parts[2], source=source))
            ):
                self._send(200, jpeg, "image/jpeg")
            elif parts[0] == "stood" and len(parts) == 2 and (found := stood(parts[1])):
                self._json(found)
            elif parts[0] == "panorama" and len(parts) == 2 and (jpeg := panorama(parts[1])):
                self._send_checked(jpeg, "image/jpeg")
            elif parts[0] == "modules" and (module := _module(modules, route)) is not None:
                self._send_checked(module.read_bytes(), MODULE_TYPES[module.suffix])
            elif (
                parts[0] == "scene"
                and len(parts) == 2
                and parts[1] in by_id
                and (found := scene(parts[1], source=source)) is not None
            ):
                self._json(with_marks(found, marks_on(by_id[parts[1]])))
            else:
                self._send(404, b"not found", "text/plain")

        def _send_checked(self, body: bytes, content_type: str) -> None:
            """A file the browser keeps but asks about each time (a panorama's picture, a
            module): not sent again while it is unchanged (its content hashed)."""
            tag = f'"{hashlib.sha1(body).hexdigest()}"'
            kept = {"Cache-Control": "no-cache", "ETag": tag}
            if self.headers.get("If-None-Match") == tag:
                self._send(304, b"", content_type, kept)
            else:
                self._send(200, body, content_type, kept)

        def do_POST(self) -> None:  # noqa: N802
            if self.path not in writes:
                self._send(404, b"not found", "text/plain")
                return
            try:
                body = self._body()
                photo = by_id.get(body.get("photo_id"))
                if photo is None:
                    raise ValueError(f"photo inconnue : {body.get('photo_id')}")
                self._json(writes[self.path](photo, body))
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self._send(400, str(error).encode(), "text/plain; charset=utf-8")

    return localpage.server(Handler, port)


def _module(modules: Path | None, route: str) -> Path | None:
    """The file of node_modules a route /modules/… names: a script or a style sheet inside
    `modules`, else none."""
    if modules is None:
        return None
    root = modules.resolve()
    found = (root / route.removeprefix("/modules/")).resolve()
    if found.is_relative_to(root) and found.suffix in MODULE_TYPES and found.is_file():
        return found
    return None
