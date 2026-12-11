"""The prints of the 3D walk: each photo shown matched directly against every panorama it is
drawn in (`flaneur tirages-paires`), then fitted there to its own points (`flaneur tirages`)."""

import json
import os
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from flaneur import cli, export, match, paths, registration
from flaneur.registration import ViewOf

SIZE = (600, 800)  # the photo's height and width, as exported and as matched
PHOTO = "pm:1"


def _sphere(
    tmp_path, name: str, azimuth=198.0, roll=6.9, pitch=-8.4, at=(0.0, 0.0)
) -> match.Panorama:
    """A panorama leaning, as levelled."""
    return match.Panorama(name, *at, 0.0, azimuth, tmp_path / f"{name}.jpg", roll, pitch)


def _registration(sphere: match.Panorama, heading=140.0, roll=-2.0) -> registration.Registration:
    """The photo as a camera at the panorama facing `heading` saw it, in its own frame."""
    h, w = SIZE
    right, ahead, up = match.camera_axes(heading, 6.0, roll)
    lens = np.column_stack([right, -up, ahead]) @ np.array(
        [[1.0, 0.0, -w / 2], [0.0, 1.0, -h / 2], [0.0, 0.0, 700.0]]
    )
    m = sphere.axes @ lens @ np.diag([w, h, 1.0])
    return registration.of(sphere.id, m, ViewOf(heading), sphere.axes)


def _uv(n=(20, 15)) -> np.ndarray:
    """The photo's details, [0, 1]²."""
    u, v = np.meshgrid(np.linspace(0.03, 0.97, n[0]), np.linspace(0.03, 0.97, n[1]))
    return np.column_stack([u.ravel(), v.ravel()])


def _described(ids: np.ndarray) -> np.ndarray:
    """Descriptors carrying each detail's id (exact in half precision)."""
    d = np.zeros((len(ids), 8), np.float32)
    d[:, 0], d[:, 1] = ids % 1000, ids // 1000
    return d


def _ids(f: match.Features) -> np.ndarray:
    return np.rint(f.descriptors[:, 0] + 1000 * f.descriptors[:, 1]).astype(int)


class _ById:
    """A matcher pairing details by the id their descriptors carry; the photo's details are
    `photo`'s, whatever image it is given."""

    def __init__(self, photo: match.Features):
        self.photo = photo
        self.matched = 0

    def features(self, bgr: np.ndarray) -> match.Features:
        return self.photo

    def pairs(self, a: match.Features, b: match.Features) -> np.ndarray:
        rows = {k: j for j, k in enumerate(_ids(b)) if k >= 0}
        found = [(i, rows[k]) for i, k in enumerate(_ids(a)) if k in rows]
        return np.array(found, int).reshape(-1, 2)

    def match(self, a: match.Features, b: match.Features) -> tuple[np.ndarray, np.ndarray]:
        self.matched += 1
        p = self.pairs(a, b)
        return p[:, 0], p[:, 1]


def _photo(uv: np.ndarray) -> match.Features:
    h, w = SIZE
    return match.Features((uv * [w, h]).astype(np.float32), _described(np.arange(len(uv))), SIZE)


def _views(sphere: match.Panorama, r: registration.Registration, uv: np.ndarray) -> list:
    """`sphere`'s views (one per VIEW_HEADINGS), each detail of the photo laid by `r` where
    the view shows it, carrying its id; and a few details of its own (no id)."""
    side = match.VIEW_SIDE
    world = registration.directions(r, uv) @ sphere.axes  # own = axes @ world
    focal = match.focal(match.VIEW_FOV, side)
    found = []
    for heading in match.VIEW_HEADINGS:
        local = world @ match._view_axes(heading, match.VIEW_PITCH).T
        with np.errstate(divide="ignore", invalid="ignore"):
            px = local[:, :2] / local[:, 2:] * focal + side / 2 - 0.5
        inside = (local[:, 2] > 0) & ((px >= 0) & (px < side)).all(axis=1)
        own = np.random.default_rng(heading).uniform(0, side, (20, 2))
        keypoints = np.vstack([px[inside], own]).astype(np.float32)
        ids = np.r_[np.flatnonzero(inside), np.full(20, -1)]
        found.append(match.Features(keypoints, _described(ids), (side, side)))
    return found


def _blind() -> list:
    """Views where the photo is not seen."""
    nothing = match.Features(np.zeros((0, 2), np.float32), np.zeros((0, 8), np.float32), (640, 640))
    return [nothing] * len(match.VIEW_HEADINGS)


def _image(seed: int = 0, photo: str = PHOTO) -> None:
    path = paths.WEB_DATA / export.image_name(photo)
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(seed).integers(0, 255, (*SIZE, 3), dtype=np.uint8)
    cv2.imwrite(str(path), noise)
    cli._image.cache_clear()


def _world(tmp_path, monkeypatch, spheres, shown, copies=None, seen=None, uv=None):
    """The photos `shown` (rows as _shown_in_3d gives them) on the panoramas `spheres`, carried
    to `copies` ({photo: [registration]}, made from the row as it is); each matcher's views
    (`seen`: {matcher: {panorama: views}}, else blind). The matchers each step loads."""
    uv = _uv() if uv is None else uv
    loaded = []
    matchers = {m: _ById(_photo(uv)) for m in cli.MATCHERS}

    def views(kept=None, matcher=cli.DISK):
        loaded.append(matcher)
        found = (seen or {}).get(matcher, {})
        return SimpleNamespace(
            matcher=matchers[matcher], of=lambda sphere: found.get(sphere.id, _blind())
        )

    for name, value in {
        "_shown_in_3d": lambda answering=None: shown,
        "_lined_up": lambda pictures: [],
        "_panoramas": lambda pictures, heights: spheres,
        "_poised": lambda spheres: {},
        "_views": views,
        "_confirmed_placements": lambda: {},
    }.items():
        monkeypatch.setattr(cli, name, value)
    for m in cli.MATCHERS:
        kept = tmp_path / "data" / "raw" / f"photos_{m}"
        monkeypatch.setitem(cli.MATCHERS, m, cli.MATCHERS[m]._replace(photos=kept, views=kept))
    monkeypatch.setattr(cli.db, "connect", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli.panoramas, "load", lambda conn: [])
    carried = {
        k: {
            "made": cli._answered_as(shown[k]),
            "copies": [{"registration": r} for r in c],
            "at": {},
        }
        for k, c in (copies or {}).items()
    }
    cli.write_json(paths.CARRIED, carried)
    _image()
    for sphere in spheres:  # their pictures, for what is drawn in their views
        picture = np.random.default_rng(len(sphere.id)).integers(0, 255, (256, 512, 3), np.uint8)
        cv2.imwrite(str(sphere.path), cv2.resize(picture, (2048, 1024)))
    return loaded, matchers


def _row(r: registration.Registration, flipped: bool = False) -> dict:
    return {"registration": registration.to_json(r), "inputs": "i", "flipped": flipped}


def _paired(home: match.Panorama, copy: match.Panorama, a=None, b=None) -> None:
    """Today's matches between two panoramas kept, under their names as levelled then."""
    path = paths.PAIR_MATCHES / cli._pair_name(cli._levelled_name(home), cli._levelled_name(copy))
    path.parent.mkdir(parents=True, exist_ok=True)
    unit = np.random.default_rng(5).normal(size=(2, 50, 3))
    unit /= np.linalg.norm(unit, axis=2, keepdims=True)
    np.savez(path, a=unit[0] if a is None else a, b=unit[1] if b is None else b)


def _deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=1), -1, 1)))


def _direct(photo: str, panorama: str, matcher: str) -> dict:
    with np.load(paths.PRINT_MATCHES / matcher / f"{photo.replace(':', '_')}__{panorama}.npz") as z:
        return {k: z[k] for k in z.files}


# --- tirages-paires ----------------------------------------------------------------------------


def test_a_photo_is_matched_directly_once_in_every_panorama_it_is_drawn_in(tmp_path, monkeypatch):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0, roll=-3.0)
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv()), "c": _views(copy, there, _uv())}}
    shown = {PHOTO: _row(at_home)}
    copies = {PHOTO: [registration.to_json(there)]}
    loaded, _ = _world(tmp_path, monkeypatch, [home, copy], shown, copies, seen)
    _paired(copy, home)  # kept the other way round

    cli.match_prints()
    first = list(loaded)
    cli.match_prints()  # nothing changed: nothing matched, no matcher loaded

    assert first == [cli.LOMAG] and loaded == first  # LoMa-G enough everywhere: DISK not loaded
    for r in (at_home, there):  # the panorama's own directions, however it leans
        kept = _direct(PHOTO, r.panorama, cli.LOMAG)
        assert len(kept["keys"]) >= 300 and len(kept["agree"]) == 300  # one a detail
        assert _deg(kept["rays"], registration.directions(r, kept["uv"])).max() < 0.01


def test_a_direct_match_is_made_again_when_the_photo_s_image_changes(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    loaded, matchers = _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)

    cli.match_prints()
    _image(seed=1)  # cropped otherwise since
    cli.match_prints()

    assert loaded == [cli.LOMAG, cli.LOMAG]


def test_disk_matches_a_photo_only_where_lomag_keeps_too_few_pairs(tmp_path, monkeypatch):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0)
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {
        cli.LOMAG: {"h": _views(home, at_home, _uv())},  # blind in "c"
        cli.DISK: {"c": _views(copy, there, _uv())},
    }
    shown, copies = {PHOTO: _row(at_home)}, {PHOTO: [registration.to_json(there)]}
    loaded, matchers = _world(tmp_path, monkeypatch, [home, copy], shown, copies, seen)
    monkeypatch.setattr(cli.depth, "matched", lambda a, b, views: (np.zeros((0, 3)),) * 2)

    cli.match_prints()

    assert loaded == [cli.LOMAG, cli.DISK]
    assert not (paths.PRINT_MATCHES / cli.DISK / "pm_1__h.npz").exists()
    assert len(_direct(PHOTO, "c", cli.DISK)["keys"]) >= 300


def test_today_pairs_missing_are_made_once_a_pair_apart_from_the_walls(
    tmp_path, monkeypatch, capsys
):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0)
    other, far = _sphere(tmp_path, "o", azimuth=50.0), _sphere(tmp_path, "x", azimuth=80.0)
    at_home, there = _registration(home), _registration(copy)
    shown = {PHOTO: _row(at_home), "pm:2": _row(there)}  # each carried to the other's home
    copies = {
        PHOTO: [registration.to_json(_registration(p)) for p in (copy, other, far)],
        "pm:2": [registration.to_json(at_home)],
    }
    _world(tmp_path, monkeypatch, [home, copy, other, far], shown, copies)
    _image(photo="pm:2")
    turned = cli._levelled_name(_sphere(tmp_path, "o", azimuth=12.5))  # under another levelling
    _paired(home, other)
    (
        paths.PAIR_MATCHES / cli._pair_name(cli._levelled_name(home), cli._levelled_name(other))
    ).rename(paths.PAIR_MATCHES / cli._pair_name(turned, cli._levelled_name(home)))
    made = []

    def matched(a, b, views):
        made.append(frozenset((a.id, b.id)))
        if "x" in made[-1]:
            raise MemoryError("trop grand")
        return np.ones((7, 3)), np.ones((7, 3))

    monkeypatch.setattr(cli.depth, "matched", matched)

    cli.match_prints()
    cli.match_prints()  # the one that failed tried again, the others kept

    assert made == [{"c", "h"}, {"h", "x"}, {"h", "x"}]
    assert "x" in capsys.readouterr().err
    [path] = paths.PRINT_PAIRS.glob("*.npz")  # beside the walls' pairs, never among them
    assert {cli._named(n)[0] for n in cli._pair_halves(path)} == {"c", "h"}
    with np.load(path) as z:
        assert z["a"].shape == (7, 3) and z["a"].dtype == np.float32
    assert len(list(paths.PAIR_MATCHES.glob("*.npz"))) == 1


def test_a_panorama_whose_views_cannot_be_had_keeps_no_direct_match(tmp_path, monkeypatch, capsys):
    home = _sphere(tmp_path, "h")
    seen = {m: {"h": []} for m in cli.MATCHERS}  # its picture not read
    loaded, _ = _world(tmp_path, monkeypatch, [home], {PHOTO: _row(_registration(home))}, seen=seen)

    cli.match_prints()
    cli.match_prints()  # tried again

    assert loaded == [cli.LOMAG, cli.DISK] * 2
    assert not list(paths.PRINT_MATCHES.rglob("*.npz")) and "h" in capsys.readouterr().err


# --- tirages ---------------------------------------------------------------------------------


def _printed(panorama: str, photo: str = PHOTO) -> dict:
    return json.loads(paths.PRINTS.read_text())[photo]["panoramas"][panorama]


def _off(row: dict, r: registration.Registration) -> float:
    """The largest angle between where a print kept and `r` lay the photo's points."""
    got = registration.from_json(row["registration"])
    assert got.panorama == r.panorama
    return float(_deg(registration.directions(got, _uv()), registration.directions(r, _uv())).max())


def test_a_print_fitted_to_a_direct_match_is_the_photo_as_registered(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)
    cli.match_prints()

    cli.fit_prints()

    found = _printed("h")
    assert _off(found, at_home) <= 0.1
    assert found["points"] == 300 and found["sources"]["own_new"] == 300  # hand-placed: no own


def test_a_print_fitted_to_match_s_own_points_is_the_photo_as_registered(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)})
    uv = _uv()
    pixels = uv * [SIZE[1], SIZE[0]]
    world = registration.directions(at_home, uv) @ home.axes  # match's rays: in the world
    rays = match.Rays(
        np.arange(len(uv)),
        np.full(len(uv), "h", object),
        np.zeros((len(uv), 3)),
        world,
        np.full((len(uv), 3), np.nan),
        np.full((len(uv), 6), np.nan),
    )
    observed = match.Observed(pixels, SIZE, rays)
    points = match.Points(pixels, np.zeros((len(uv), 3)), np.empty(len(uv), object))
    placement = {"inputs": "s:i", "x": 0.0, "y": 0.0, "heading": 1.0, "fov": 60.0, "horizon": 0.5}
    monkeypatch.setattr(cli, "_confirmed_placements", lambda: {PHOTO: placement})
    monkeypatch.setattr(cli, "_found_from", lambda k, kept: (None, points, observed))

    cli.fit_prints()

    found = _printed("h")
    assert _off(found, at_home) <= 0.1 and found["sources"]["own_old"] == 300


def _cone(around: np.ndarray, n: int, seed: int = 4) -> np.ndarray:
    """Directions within 40° of `around`."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n * 8, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d[d @ around > np.cos(np.radians(40))][:n]


@pytest.mark.parametrize(
    ("levelled", "made_for_prints"), [("now", False), ("otherwise", False), ("now", True)]
)
def test_a_copy_s_print_carries_the_home_s_points_through_today_s_matches(
    tmp_path, monkeypatch, levelled, made_for_prints
):
    home = _sphere(tmp_path, "h")
    copy = _sphere(tmp_path, "c", azimuth=20.0, roll=-3.0, pitch=2.0)  # where the home stands
    at_home = _registration(home)
    m = copy.axes @ home.axes.T @ at_home.matrix  # the same directions, in the copy's frame
    there = registration.of("c", m, ViewOf(100.0), copy.axes)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}  # the copy does not see it itself
    shown, copies = {PHOTO: _row(at_home)}, {PHOTO: [registration.to_json(there)]}
    _world(tmp_path, monkeypatch, [home, copy], shown, copies, seen)
    own_h = _cone(registration.directions(at_home, np.array([[0.5, 0.5]]))[0], 6000)
    own_c = own_h @ home.axes @ copy.axes.T
    then = (
        home if levelled == "now" else _sphere(tmp_path, "h", azimuth=12.5, roll=0.25, pitch=-0.5)
    )
    _paired(copy, then, a=own_c @ copy.axes, b=own_h @ then.axes)  # the other way round
    if made_for_prints:  # by tirages-paires
        paths.PRINT_PAIRS.mkdir(parents=True)
        for path in paths.PAIR_MATCHES.glob("*.npz"):
            path.rename(paths.PRINT_PAIRS / path.name)
    cli.match_prints()

    cli.fit_prints()

    found = _printed("c")
    assert _off(found, there) <= 0.1
    assert found["sources"]["carried_new_home"] >= 200 and found["sources"]["own_new"] == 0


def test_a_flipped_photo_is_fitted_as_its_registration_reads_it(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home, flipped=True)}, seen=seen)
    cli.match_prints()

    cli.fit_prints()

    mirror = np.array([[-1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    flipped = registration.of("h", at_home.matrix @ mirror, at_home.view, home.axes)
    assert _off(_printed("h"), flipped) <= 0.1


def test_a_panorama_with_too_few_points_has_no_print_and_says_why(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    uv = _uv((2, 2))  # four details
    seen = {cli.LOMAG: {"h": _views(home, at_home, uv)}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen, uv=uv)
    cli.match_prints()

    cli.fit_prints()

    found = _printed("h")
    assert found["registration"] is None and found["points"] == 0 and found["why"]


def test_a_print_leaning_more_than_the_blind_check_allows_is_not_shown_and_says_why(
    tmp_path, monkeypatch
):
    home = _sphere(tmp_path, "h")
    leaning = _registration(home, roll=20.0)
    seen = {cli.LOMAG: {"h": _views(home, leaning, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(leaning)}, seen=seen)
    cli.match_prints()

    cli.fit_prints()

    found = _printed("h")
    assert found["registration"] is None and found["points"] == 300
    assert "penche" in found["why"]


def test_a_print_is_fitted_again_only_when_what_it_is_made_from_changes(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)
    cli.match_prints()
    fitted = []
    fit = cli.prints.fit_print
    monkeypatch.setattr(cli.prints, "fit_print", lambda *a: fitted.append(1) or fit(*a))

    cli.fit_prints()
    cli.fit_prints()  # nothing changed
    row = {"photo_id": PHOTO, "side": "left", "pixels": 400}  # a mount's edge set by eye
    paths.PLATE_CUTS.parent.mkdir(parents=True, exist_ok=True)
    paths.PLATE_CUTS.write_text(json.dumps(row) + "\n")
    cli.fit_prints()

    assert len(fitted) == 2
    assert _printed("h")["points"] == 150  # the left half cut off


def test_a_copy_no_longer_carried_from_the_answer_that_holds_has_no_print(tmp_path, monkeypatch):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0, at=(3.0, 4.0))
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv()), "c": _views(copy, there, _uv())}}
    shown, copies = {PHOTO: _row(at_home)}, {PHOTO: [registration.to_json(there)]}
    _world(tmp_path, monkeypatch, [home, copy], shown, copies, seen)
    _paired(home, copy)
    cli.match_prints()
    cli.fit_prints()
    before = json.loads(paths.PRINTS.read_text())[PHOTO]["panoramas"]
    assert [(p["home"], p["metres"]) for p in before.values()] == [(True, 0.0), (False, 5.0)]
    shown[PHOTO]["registration"]["view"]["heading"] = 141.0  # placed again: carried a night late

    cli.fit_prints()

    assert set(before) == {"h", "c"} and set(
        json.loads(paths.PRINTS.read_text())[PHOTO]["panoramas"]
    ) == {"h"}


def test_prints_are_matched_then_fitted_each_night_after_porter():
    steps = [step.args for step in cli.NIGHT_STEPS]

    assert steps.index(("tirages-paires",)) == steps.index(("porter",)) + 1
    assert steps.index(("tirages",)) == steps.index(("tirages-paires",)) + 1


def _fitting(monkeypatch) -> list:
    fitted = []
    fit = cli.prints.fit_print
    monkeypatch.setattr(cli.prints, "fit_print", lambda *a: fitted.append(1) or fit(*a))
    return fitted


def test_a_print_is_fitted_again_when_its_direct_match_is_made_again(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    views = _views(home, at_home, _uv())
    seen = {cli.LOMAG: {"h": views}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)
    cli.match_prints()
    fitted = _fitting(monkeypatch)
    cli.fit_prints()
    (paths.PRINT_MATCHES / cli.LOMAG / "pm_1__h.npz").unlink()  # lost, matched again alike
    seen[cli.LOMAG]["h"] = [replace(v, keypoints=v.keypoints + 0.25) for v in views]
    cli.match_prints()

    cli.fit_prints()

    assert len(fitted) == 2


def test_a_photo_that_fails_keeps_its_print_and_none_is_written_when_all_fail(
    tmp_path, monkeypatch, capsys
):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)
    cli.match_prints()
    plate_of = cli._plate_of

    def unread(photo_id, cut_by):
        raise OSError("illisible")

    monkeypatch.setattr(cli, "_plate_of", unread)
    cli.fit_prints()
    nothing = paths.PRINTS.exists()
    monkeypatch.setattr(cli, "_plate_of", plate_of)
    cli.fit_prints()
    kept = paths.PRINTS.read_text()
    _image(seed=1)  # to fit again
    monkeypatch.setattr(cli, "_plate_of", unread)

    cli.fit_prints()

    assert not nothing and paths.PRINTS.read_text() == kept
    assert "illisible" in capsys.readouterr().err


def test_a_print_s_view_looks_at_it_whatever_view_it_was_drawn_in(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    row = _row(at_home)
    row["registration"]["view"] = {"heading": 320.0, "pitch": 5.0, "fov": 60.0}  # behind it
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: row}, seen=seen)
    cli.match_prints()

    cli.fit_prints()

    found = _printed("h")
    assert _off(found, at_home) <= 0.1
    view = found["registration"]["view"]
    assert abs(view["heading"] - 140.0) < 5 and abs(view["pitch"] - 6.0) < 5 and view["fov"] == 60


def _kept_as(tmp_path, *names: str) -> list:
    paths = [tmp_path / f"{a}{cli.PAIR_SEPARATOR}{b}.npz" for a, b in names]
    for path in paths:
        path.write_bytes(b"")
    return [(path, halves) for path, halves in zip(paths, names, strict=True)]


def test_today_s_matches_are_read_home_first_else_the_latest_levelling(tmp_path):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0)
    now_h, now_c = cli._levelled_name(home), cli._levelled_name(copy)
    both = _kept_as(tmp_path, (now_c, now_h), (now_h, now_c))
    older = _kept_as(tmp_path, ("h_1.0_0.00_0.00", now_c), ("h_2.0_0.00_0.00", now_c))
    for path, _ in older:
        os.utime(path, (1.0, 1.0))  # written at the same time

    assert cli._today_file(home, copy, [{frozenset("hc"): both}]) == both[1]
    assert cli._today_file(home, copy, [{frozenset("hc"): older}]) == older[1]  # by name
    assert cli._today_file(home, copy, [{}, {frozenset("hc"): older}]) == older[1]
    assert (
        cli._today_file(home, copy, [{frozenset("hc"): older}, {frozenset("hc"): both}]) == older[1]
    )


def test_the_walk_takes_the_prints_still_made_from_what_they_are_made_from(tmp_path, monkeypatch):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0, at=(3.0, 4.0))
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv()), "c": _views(copy, there, _uv())}}
    shown, copies = {PHOTO: _row(at_home)}, {PHOTO: [registration.to_json(there)]}
    _world(tmp_path, monkeypatch, [home, copy], shown, copies, seen)
    _paired(home, copy)
    cli.match_prints()
    cli.fit_prints()
    spheres = {p.id: p for p in (home, copy)}

    holding = cli._prints_holding(shown, spheres, cli._carried(shown, {}), {})
    _image(seed=1)  # cropped otherwise since: until tirages runs again
    stale = cli._prints_holding(shown, spheres, cli._carried(shown, {}), {})

    kept = json.loads(paths.PRINTS.read_text())[PHOTO]
    assert holding == {PHOTO: {k: kept[k] for k in ("plate", "label", "panoramas")}}
    assert stale == {}


def test_a_print_keeps_its_plate_cut_as_the_scan_is_for_a_flipped_photo_too(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home, flipped=True)}, seen=seen)
    paths.PLATE_CUTS.parent.mkdir(parents=True, exist_ok=True)
    paths.PLATE_CUTS.write_text(json.dumps({"photo_id": PHOTO, "side": "left", "pixels": 400}))
    cli.match_prints()

    cli.fit_prints()

    kept = json.loads(paths.PRINTS.read_text())[PHOTO]
    assert (kept["plate"], kept["label"]) == ([0.5, 0.0, 1.0, 1.0], None)  # the scan's right half
    assert kept["panoramas"]["h"]["points"] == 150  # read mirrored: the left half of its points


def test_a_photo_whose_plate_is_cut_to_nothing_has_no_print_and_says_why(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)
    paths.PLATE_CUTS.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"photo_id": PHOTO, "side": s, "pixels": 500} for s in ("left", "right")]
    paths.PLATE_CUTS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cli.match_prints()

    cli.fit_prints()

    kept = json.loads(paths.PRINTS.read_text())[PHOTO]
    assert kept["plate"] is None and kept["panoramas"]["h"]["registration"] is None
    assert kept["panoramas"]["h"]["why"]


def test_a_print_kept_in_another_shape_is_stale(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    shown = {PHOTO: _row(at_home)}
    _world(tmp_path, monkeypatch, [home], shown, seen=seen)
    cli.match_prints()
    cli.fit_prints()
    kept = json.loads(paths.PRINTS.read_text())
    old = {PHOTO: {"made": kept[PHOTO]["made"], "panoramas": kept[PHOTO]["panoramas"]}}
    cli.write_json(paths.PRINTS, old)  # as kept before prints had a plate: the same key
    monkeypatch.setattr(cli, "PRINTS_FORMAT", cli.PRINTS_FORMAT + 1)

    assert cli._prints_holding(shown, {"h": home}, cli._carried(shown, {}), {}) == {}


def test_a_photo_placed_by_hand_keeps_its_registration_at_home_its_copies_fitted(
    tmp_path, monkeypatch
):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0)
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv()), "c": _views(copy, there, _uv())}}
    shown = {PHOTO: {**_row(at_home), "source": "page"}}
    _world(tmp_path, monkeypatch, [home, copy], shown, {PHOTO: [registration.to_json(there)]}, seen)
    _paired(home, copy)
    cli.match_prints()
    fitted = _fitting(monkeypatch)

    cli.fit_prints()
    cli.fit_prints()  # a later night: nothing redone, nothing changed

    kept = json.loads(paths.PRINTS.read_text())[PHOTO]["panoramas"]
    assert kept["h"]["registration"] is None and kept["h"]["why"]
    assert _off(kept["c"], there) <= 0.1 and len(fitted) == 2  # the home's proposed, the copy


def test_the_placing_page_draws_a_photo_cut_as_the_walk_will(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)
    paths.PLATE_CUTS.parent.mkdir(parents=True, exist_ok=True)
    paths.PLATE_CUTS.write_text(json.dumps({"photo_id": PHOTO, "side": "left", "pixels": 400}))
    cli.match_prints()
    cli.fit_prints()

    holding = cli._placing_prints(None)
    _image(seed=1)  # cropped otherwise since: the walk's framing until tirages runs again
    stale = cli._placing_prints(None)

    assert holding == {PHOTO: {"plate": [0.5, 0.0, 1.0, 1.0], "label": None}} and stale == {}


def test_a_photo_placed_by_hand_is_proposed_its_print_where_that_is_drawn_otherwise(
    tmp_path, monkeypatch
):
    home = _sphere(tmp_path, "h")
    at_home, off = _registration(home), _registration(home, heading=146.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    shown = {PHOTO: {**_row(off), "source": "page"}, "pm:2": {**_row(at_home), "source": "page"}}
    _world(tmp_path, monkeypatch, [home], shown, seen=seen)
    _image(photo="pm:2")
    cli.match_prints()

    cli.fit_prints()

    kept = json.loads(paths.PRINTS.read_text())
    far, near = (kept[k]["panoramas"]["h"]["proposed"] for k in (PHOTO, "pm:2"))
    assert kept[PHOTO]["panoramas"]["h"]["registration"] is None  # the walk keeps the hand's
    assert _off({"registration": far["registration"]}, at_home) <= 0.1
    assert far["made"] == kept[PHOTO]["made"] and far["differs"] >= 0.03 and far["offered"]
    assert near["differs"] < 0.03 and not near["offered"]  # drawn alike: not offered


def test_a_print_proposed_is_offered_on_the_placing_page_as_tirages_kept_it(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home, off = _registration(home), _registration(home, heading=146.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    shown = {PHOTO: {**_row(off), "source": "page"}}
    _world(tmp_path, monkeypatch, [home], shown, seen=seen)
    cli.match_prints()
    cli.fit_prints()
    proposed = json.loads(paths.PRINTS.read_text())[PHOTO]["panoramas"]["h"]["proposed"]

    offered = cli._placing_prints(None)[PHOTO]["print"]

    assert offered == {k: proposed[k] for k in ("registration", "made")}
    assert _off(offered, at_home) <= 0.1


def test_a_proposal_that_fails_leaves_the_copies_fitted(tmp_path, monkeypatch, capsys):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0)
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv()), "c": _views(copy, there, _uv())}}
    shown = {PHOTO: {**_row(at_home), "source": "page"}}
    _world(tmp_path, monkeypatch, [home, copy], shown, {PHOTO: [registration.to_json(there)]}, seen)
    _paired(home, copy)
    cli.match_prints()

    def broken(*args):
        raise MemoryError("trop grand")

    monkeypatch.setattr(cli, "_proposed", broken)

    cli.fit_prints()

    kept = json.loads(paths.PRINTS.read_text())[PHOTO]["panoramas"]
    assert "proposed" not in kept["h"] and _off(kept["c"], there) <= 0.1
    assert "trop grand" in capsys.readouterr().err


def test_the_placing_page_opens_though_the_prints_cannot_be_read(tmp_path, monkeypatch, capsys):
    _world(
        tmp_path,
        monkeypatch,
        [_sphere(tmp_path, "h")],
        {PHOTO: _row(_registration(_sphere(tmp_path, "h")))},
    )
    paths.PRINTS.parent.mkdir(parents=True, exist_ok=True)
    paths.PRINTS.write_text("{")  # written wrong

    assert cli._placing_prints(None) == {} and capsys.readouterr().err


def test_a_photo_placed_by_a_print_said_yes_to_keeps_it_at_home_its_copies_fitted(
    tmp_path, monkeypatch
):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0, at=(3.0, 4.0))
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv()), "c": _views(copy, there, _uv())}}
    shown = {PHOTO: {**_row(at_home), "source": "print"}}
    _world(tmp_path, monkeypatch, [home, copy], shown, {PHOTO: [registration.to_json(there)]}, seen)
    cli.match_prints()

    cli.fit_prints()

    at, carried = _printed("h"), _printed("c")
    assert at["registration"] is None and "proposed" not in at and at["why"] == "tirage dit oui"
    assert _off(carried, there) <= 0.1


def test_a_photo_placed_by_hand_as_the_walk_fits_its_print_is_proposed_none(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    off = _registration(home, heading=146.0)  # drawn otherwise than its matches would fit it
    seen = {cli.LOMAG: {"h": _views(home, _registration(home), _uv())}}
    shown = {PHOTO: {**_row(off), "source": "page", "fitted_as": "print"}}
    _world(tmp_path, monkeypatch, [home], shown, seen=seen)
    cli.match_prints()

    cli.fit_prints()

    at_home = json.loads(paths.PRINTS.read_text())[PHOTO]["panoramas"]["h"]
    assert at_home["registration"] is None and "proposed" not in at_home  # the hand's, kept
    assert at_home["why"] == "placée à la main, comme la balade"
