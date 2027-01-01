"""A camera said yes to, re-seated on its panoramas as they stand now: its rays turned with the
panoramas they were seen from and cast again, its points made again, its camera refined on the
same details, nothing matched again (cli._reseated)."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from flaneur import chain, cli, match, paths
from flaneur.blocks import Blocks
from flaneur.gazetteer import angle

SIZE = (600, 800)  # the old photo's height and width
# a panorama, and a camera 0.5 m beside it facing north (heading 0), level
HOME = match.Panorama("home", 100.0, 200.0, 2.5, 0.0, Path("home.jpg"))
NEXT = match.Panorama("next", 100.3, 200.0, 2.5, 0.0, Path("next.jpg"))  # 30 cm from it
BESIDE = match.Panorama("beside", 108.0, 200.0, 2.5, 0.0, Path("beside.jpg"))
CAMERA = match.View(100.5, 200.0, 2.5, 0.0, 0.5, 60.0)
# a building 15 m north (BD TOPO's: it stands in the world), details across its facade
# and one 7 m east of the street, its facade facing west: details at many depths
BUILDING = Blocks.of(
    [
        ([(80.0, 215.0), (120.0, 215.0), (120.0, 225.0), (80.0, 225.0)], 0.0, 20.0),
        ([(107.0, 203.0), (117.0, 203.0), (117.0, 214.0), (107.0, 214.0)], 0.0, 20.0),
    ]
)
FACADE = np.array(
    [[x, 215.0, z] for x in np.linspace(92.0, 106.0, 8) for z in (1.0, 4.0, 8.0)]
    + [[107.0, y, z] for y in np.linspace(204.0, 213.0, 6) for z in (1.0, 4.0, 8.0)]
)


def _turned(p: match.Panorama, degrees: float) -> match.Panorama:
    return replace(p, azimuth=p.azimuth + degrees)


def _both(degrees: float) -> tuple[match.Panorama, match.Panorama]:
    """HOME and NEXT, the panoramas a camera is found from, both turned by `degrees`."""
    return _turned(HOME, degrees), _turned(NEXT, degrees)


def _seating(*now: match.Panorama, places=None) -> cli._Seating:
    return cli._Seating({p.id: p for p in now}, lambda x, y: 0.0, BUILDING, None, places or {})


def _kept(photo: str, stood=(HOME, NEXT), by=None) -> dict:
    """A placement said yes to: its camera, and its observation and points kept in DISK's
    store as the panoramas `stood` (`by`: each detail's panorama; HOME's and NEXT's by
    default), each detail cast onto the building."""
    by = by or _halves("next")
    at = {p.id: np.array([p.x, p.y, p.z]) for p in stood}
    origins = np.array([at[i] for i in by])
    directions = (FACADE - origins) / np.linalg.norm(FACADE - origins, axis=1, keepdims=True)
    pixels = match.project(CAMERA, FACADE, SIZE)
    n = len(FACADE)
    rays = match.Rays(
        np.arange(n), np.array(by, object), origins, directions, FACADE.copy(), np.zeros((n, 6))
    )
    observed = match.Observed(pixels, SIZE, rays)
    _store().save_observed(photo, "scene:img", observed, chain.stood_of(stood, by))
    seen = np.array([frozenset({i}) for i in by], dtype=object)
    _store().save_points(photo, "scene:img", match.Points(pixels, FACADE, seen))
    camera = dict(x=CAMERA.x, y=CAMERA.y, above_street=2.5, heading=0.0, horizon=0.5, fov=60.0)
    return dict(
        camera,
        agree=n,
        panoramas=1,
        moved_m=1.0,
        walls=[],
        inputs="scene:img",
        outline=0.1,
        matcher=cli.DISK,
    )


def _said_yes(monkeypatch, kept: dict) -> dict:
    """pm:1 said yes to as `kept`: matches as found then."""
    yes = {"photo_id": "pm:1", "verdict": "yes", "inputs": kept["inputs"], "camera": {}}
    paths.ANCHORS.parent.mkdir(parents=True, exist_ok=True)
    paths.ANCHORS.write_text(json.dumps(yes) + "\n")
    monkeypatch.setattr(cli, "_photo_part", lambda photo_id: "img")
    monkeypatch.setattr(cli, "_exported", lambda photo_id: paths.ANCHORS)  # an image, there
    return {"pm:1": dict(kept)}


def _halves(other: str) -> list[str]:
    """Each detail's panorama: HOME's west of the street's middle, `other`'s east."""
    return ["home" if x < 100 else other for x in FACADE[:, 0]]


def _store() -> chain.Store:
    return chain.Store(cli.MATCHERS[cli.DISK].photos, None)


def _forget_how_they_stood(photo: str) -> None:
    """The observation as kept before observations said how their panoramas stood."""
    path = _store()._path("observed", photo, ".npz")
    with np.load(path) as kept:
        np.savez(path, **{k: v for k, v in kept.items() if not k.startswith("stood_")})


def test_an_observation_says_how_its_panoramas_stood():
    _kept("pm:1")

    axes, at = _store().stood("pm:1", "scene:img")["home"]

    np.testing.assert_allclose(axes, HOME.axes)
    np.testing.assert_allclose(at, [100.0, 200.0, 2.5])


def test_an_observation_kept_before_it_said_how_its_panoramas_stood_says_nothing():
    _kept("pm:1")
    _forget_how_they_stood("pm:1")

    assert _store().stood("pm:1", "scene:img") is None


def test_a_camera_said_yes_to_turns_with_the_panorama_it_was_found_from():
    kept = _kept("pm:1")

    r = cli._reseated("pm:1", kept, _seating(*_both(5.0)))

    assert abs(angle(r.kept["heading"], 5.0)) < 0.3
    assert np.hypot(r.kept["x"] - CAMERA.x, r.kept["y"] - CAMERA.y) < 0.2  # where it stood
    assert r.fit_px[1] < 2.0 and r.explained  # its points seen near where the photo shows them


def test_its_rays_turn_with_their_panorama_and_meet_the_facade_again():
    kept = _kept("pm:1")
    now, beside = _both(5.0)

    r = cli._reseated("pm:1", kept, _seating(now, beside))

    rays, seen = r.observed.rays, FACADE[0] - [100, 200, 2.5]
    turned = seen / np.linalg.norm(seen) @ HOME.axes.T @ now.axes
    np.testing.assert_allclose(rays.directions[0], turned)
    for at in (rays.casts, r.points.world):  # each still on a facade: north's, or east's
        assert (np.isclose(at[:, 1], 215.0) | np.isclose(at[:, 0], 107.0)).all()


def test_a_camera_whose_panoramas_did_not_move_is_left_as_it_is():
    kept = _kept("pm:1")

    assert cli._reseated("pm:1", kept, _seating(HOME, NEXT)) is None


def test_a_camera_re_seated_far_beyond_its_panoramas_moves_is_not_explained():
    moved = {"home": (np.eye(3), np.zeros(3), np.array([0.1, 0.0, 0.0]))}  # 10 cm, no turn

    assert cli._explained(CAMERA, CAMERA, moved)
    assert not cli._explained(CAMERA, replace(CAMERA, x=CAMERA.x + 2.0), moved)
    assert not cli._explained(CAMERA, replace(CAMERA, heading=3.0), moved)


def test_a_panorama_moved_too_little_to_re_seat_keeps_how_it_stood():
    kept = _kept("pm:1")
    barely = replace(NEXT, azimuth=NEXT.azimuth + 0.005)

    r = cli._reseated("pm:1", kept, _seating(_turned(HOME, 2.0), barely))

    np.testing.assert_allclose(r.stood["next"][0], NEXT.axes)  # its drift, to come
    np.testing.assert_allclose(r.stood["home"][0], _turned(HOME, 2.0).axes)


def test_a_camera_re_seated_is_as_far_from_its_caption_as_it_stands():
    kept = _kept("pm:1")

    r = cli._reseated("pm:1", kept, _seating(*_both(5.0), places={"pm:1": (100.0, 190.0)}))

    assert r.kept["moved_m"] == round(np.hypot(r.kept["x"] - 100.0, r.kept["y"] - 190.0), 1)


def test_reseating_writes_the_camera_then_its_rays_as_the_panoramas_stand(monkeypatch):
    found = _said_yes(monkeypatch, _kept("pm:1"))
    seating = _seating(*_both(2.0))  # a turn its points still fit within a pixel of

    cli._reseat_said_yes(found, cli._Judged(), seating)

    written = json.loads(paths.MATCHES.read_text())["pm:1"]
    assert abs(angle(written["heading"], 2.0)) < 0.3 and written["inputs"] == "scene:img"
    assert cli._Judged().holds("pm:1", written)  # the same details: the yes holds
    again = dict(written)
    cli._reseat_said_yes(found, cli._Judged(), seating)  # stood as now: nothing to do
    assert json.loads(paths.MATCHES.read_text())["pm:1"] == again


def test_a_print_whose_image_is_no_longer_kept_is_left_as_it_is(monkeypatch):
    kept = _kept("pm:1")
    found = _said_yes(monkeypatch, kept)
    # another print of its negative is on the site
    monkeypatch.setattr(cli, "_exported", lambda photo_id: Path("no longer.webp"))

    cli._reseat_said_yes(found, cli._Judged(), _seating(*_both(2.0)))

    assert found == {"pm:1": kept}


def test_a_camera_whose_panoramas_turned_apart_is_left_as_it_is(monkeypatch, capsys):
    kept = _kept("pm:1", (HOME, BESIDE), by=_halves("beside"))
    found = _said_yes(monkeypatch, kept)

    cli._reseat_said_yes(
        found, cli._Judged(), _seating(_turned(HOME, 12.0), _turned(BESIDE, -12.0))
    )

    assert found["pm:1"] == kept and not paths.MATCHES.exists()
    assert "pm:1" in capsys.readouterr().out


def test_a_camera_the_yes_would_no_longer_hold_for_is_left_as_it_is(capsys):
    kept = _kept("pm:1")
    found = {"pm:1": dict(kept)}
    judged = SimpleNamespace(holds=lambda k, placed: placed["heading"] == 0.0)  # that camera only

    cli._reseat_said_yes(found, judged, _seating(*_both(2.0)))  # it fits, explained

    assert found["pm:1"] == kept and "pm:1" in capsys.readouterr().out


def test_a_camera_whose_points_would_fit_worse_is_left_as_it_is(monkeypatch, capsys):
    kept = _kept("pm:1")
    found = _said_yes(monkeypatch, kept)

    cli._reseat_said_yes(found, cli._Judged(), _seating(*_both(12.0)))  # over a pixel worse

    assert found["pm:1"] == kept and "pm:1" in capsys.readouterr().out


def test_cameras_said_yes_to_that_cannot_be_re_seated_are_counted(monkeypatch, capsys):
    found = _said_yes(monkeypatch, _kept("pm:1"))
    _forget_how_they_stood("pm:1")

    cli._reseat_said_yes(found, cli._Judged(), _seating(*_both(5.0)))

    assert "1 caméras dites justes sans trace" in capsys.readouterr().out


def test_a_camera_moved_beyond_what_its_panoramas_explain_is_left_as_it_is(monkeypatch, capsys):
    kept = _kept("pm:1")
    found = _said_yes(monkeypatch, kept)
    monkeypatch.setattr(cli, "_explained", lambda view, seated, moved: False)

    cli._reseat_said_yes(found, cli._Judged(), _seating(*_both(2.0)))  # it fits

    assert found["pm:1"] == kept and "pm:1" in capsys.readouterr().out


def test_a_camera_left_with_too_few_points_is_left_as_it_is(monkeypatch, capsys):
    kept = _kept("pm:1")
    found = _said_yes(monkeypatch, kept)
    monkeypatch.setattr(cli.match, "MIN_AGREE", len(FACADE) + 1)  # one more than it has

    cli._reseat_said_yes(found, cli._Judged(), _seating(*_both(2.0)))

    assert found["pm:1"] == kept and "pm:1" in capsys.readouterr().out


def test_the_rays_of_a_photo_with_landmarks_marked_move_with_their_panorama_not_cast_again():
    kept = _kept("pm:1")
    seating = _seating(*_both(5.0))._replace(zoomed=frozenset({"pm:1"}))

    r = cli._reseated("pm:1", kept, seating)

    turn = HOME.axes.T @ _turned(HOME, 5.0).axes
    home = np.array(_halves("next")) == "home"
    at = np.array([100.0, 200.0, 2.5])
    np.testing.assert_allclose(r.observed.rays.casts[home], at + (FACADE[home] - at) @ turn)


def test_only_the_details_of_a_photo_s_bands_move_with_their_panorama_not_cast_again():
    kept = _kept("pm:1")
    path = _store()._path("observed", "pm:1", ".npz")
    own = 12  # its own details, then those of a band zoomed on a landmark
    with np.load(path) as observed:
        np.savez(path, **{**dict(observed), "own": own})
    seating = _seating(*_both(5.0))._replace(zoomed=frozenset({"pm:1"}))

    r = cli._reseated("pm:1", kept, seating)

    casts = r.observed.rays.casts
    on_a_facade = np.isclose(casts[:, 1], 215.0) | np.isclose(casts[:, 0], 107.0)
    home = np.array(_halves("next")) == "home"
    assert on_a_facade[:own].all()  # cast again
    assert not on_a_facade[own:][home[own:]].any()  # moved with HOME, off the facade


def test_a_point_its_rays_no_longer_make_moves_with_its_panorama():
    kept = _kept("pm:1")
    store = _store()
    points = store.points("pm:1", "scene:img")
    known = np.array([[95.0, 215.0, 6.0]])  # a point focus kept as known: no ray of its own
    pixels = np.vstack([points.pixels, [[1.5, 2.5]]])
    seen = np.append(points.seen, frozenset({"home"}))
    store.save_points(
        "pm:1", "scene:img", match.Points(pixels, np.vstack([points.world, known]), seen)
    )

    r = cli._reseated("pm:1", kept, _seating(*_both(5.0)))

    turn, at = HOME.axes.T @ _turned(HOME, 5.0).axes, np.array([100.0, 200.0, 2.5])
    np.testing.assert_allclose(r.points.world[-1], at + (known[0] - at) @ turn, atol=1e-9)


def test_a_camera_whose_own_panoramas_did_not_move_keeps_it_its_rays_brought_to_now(
    monkeypatch, capsys
):
    kept = _kept("pm:1", (HOME, NEXT, BESIDE), by=_halves("beside"))
    store = _store()
    points = store.points("pm:1", "scene:img")
    home = np.array(_halves("beside")) == "home"  # its points: HOME's only; BESIDE's rays
    store.save_points(
        "pm:1",
        "scene:img",
        match.Points(points.pixels[home], points.world[home], points.seen[home]),
    )
    found = _said_yes(monkeypatch, kept)

    cli._reseat_said_yes(found, cli._Judged(), _seating(HOME, NEXT, _turned(BESIDE, 3.0)))

    assert found["pm:1"] == kept and not paths.MATCHES.exists()
    assert "recalées" not in capsys.readouterr().out
    np.testing.assert_allclose(
        store.stood("pm:1", "scene:img")["beside"][0], _turned(BESIDE, 3.0).axes
    )
