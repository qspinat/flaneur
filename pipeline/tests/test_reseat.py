"""A camera said yes to, re-seated on its panoramas as they stand now: its own points turned
with the panoramas they were seen from, nothing matched again (cli._reseated)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from flaneur import chain, cli, match, paths
from flaneur.gazetteer import angle

SIZE = (600, 800)  # the old photo's height and width
# a panorama, and a camera 0.5 m beside it facing north (heading 0), level
HOME = match.Panorama("home", 100.0, 200.0, 2.5, 0.0, Path("home.jpg"))
CAMERA = match.View(100.5, 200.0, 2.5, 0.0, 0.5, 60.0)
# details on a facade 15 m north, across the photo
FACADE = np.array([[x, 215.0, z] for x in np.linspace(92.0, 108.0, 9) for z in (1.0, 4.0, 8.0)])


def _turned(p: match.Panorama, degrees: float) -> match.Panorama:
    return replace(p, azimuth=p.azimuth + degrees)


def _kept(photo: str, stood: list[match.Panorama], world=FACADE, by=None) -> dict:
    """A placement said yes to: its camera, and its observation and points kept in DISK's
    store as the panoramas `stood` (`by`: each detail's panorama; all HOME by default)."""
    by = by or ["home"] * len(world)
    at = {p.id: np.array([p.x, p.y, p.z]) for p in stood}
    origins = np.array([at[i] for i in by])
    directions = (world - origins) / np.linalg.norm(world - origins, axis=1, keepdims=True)
    pixels = match.project(CAMERA, world, SIZE)
    n = len(world)
    rays = match.Rays(
        np.arange(n),
        np.array(by, object),
        origins,
        directions,
        world.copy(),
        np.full((n, 6), np.nan),
    )
    store = chain.Store(cli.MATCHERS[cli.DISK].photos, None)
    store.save_observed(photo, "scene:img", match.Observed(pixels, SIZE, rays), stood)
    seen = np.array([frozenset({i}) for i in by], dtype=object)
    store.save_points(photo, "scene:img", match.Points(pixels, world, seen))
    camera = dict(x=CAMERA.x, y=CAMERA.y, above_street=CAMERA.z, heading=0.0, horizon=0.5, fov=60.0)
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


def _level(_x, _y) -> float:
    return 0.0


def test_an_observation_says_how_its_panoramas_stood():
    _kept("pm:1", [HOME])

    stood = chain.Store(cli.MATCHERS[cli.DISK].photos, None).stood("pm:1", "scene:img")

    axes, at = stood["home"]
    np.testing.assert_allclose(axes, HOME.axes)
    np.testing.assert_allclose(at, [100.0, 200.0, 2.5])


def test_an_observation_kept_before_it_said_how_its_panoramas_stood_says_nothing():
    store = chain.Store(cli.MATCHERS[cli.DISK].photos, None)
    rays = match.Rays.of([])
    store._path("observed", "pm:1", ".npz").parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        store._path("observed", "pm:1", ".npz"),
        inputs="scene:img",
        pixels=np.empty((0, 2)),
        size=SIZE,
        views=0,
        **{k: getattr(rays, k) for k in ("keys", "origins", "directions", "casts", "walls")},
        sources=rays.sources.astype(str),
    )

    assert store.stood("pm:1", "scene:img") is None


def test_a_camera_said_yes_to_turns_with_the_panorama_it_was_found_from():
    kept = _kept("pm:1", [HOME])

    r = cli._reseated("pm:1", kept, {"home": _turned(HOME, 5.0)}, _level)

    assert abs(angle(r.kept["heading"], 5.0)) < 0.05
    assert np.hypot(r.kept["x"] - CAMERA.x, r.kept["y"] - CAMERA.y) < 0.1  # where it stood
    assert r.fit_px[1] < 0.5  # its points seen where the photo shows them


def test_its_rays_and_points_turn_with_their_panorama():
    kept = _kept("pm:1", [HOME])
    now = _turned(HOME, 5.0)

    r = cli._reseated("pm:1", kept, {"home": now}, _level)

    rays = r.observed.rays
    np.testing.assert_allclose(
        rays.directions[0],
        (FACADE[0] - [100, 200, 2.5])
        / np.linalg.norm(FACADE[0] - [100, 200, 2.5])
        @ HOME.axes.T
        @ now.axes,
        atol=1e-12,
    )
    np.testing.assert_allclose(r.points.world, rays.casts, atol=1e-9)


def test_a_camera_whose_panoramas_did_not_move_is_left_as_it_is():
    kept = _kept("pm:1", [HOME])

    assert cli._reseated("pm:1", kept, {"home": HOME}, _level) is None


def test_reseating_writes_the_camera_then_its_rays_as_the_panoramas_stand(monkeypatch, tmp_path):
    kept = _kept("pm:1", [HOME])
    yes = {"photo_id": "pm:1", "verdict": "yes", "inputs": "scene:img", "camera": {}}
    paths.ANCHORS.parent.mkdir(parents=True, exist_ok=True)
    paths.ANCHORS.write_text(json.dumps(yes) + "\n")
    monkeypatch.setattr(cli, "_photo_part", lambda photo_id: "img")
    found = {"pm:1": dict(kept)}
    now = [_turned(HOME, 5.0)]

    cli._reseat_said_yes(found, cli._Judged(), now, _level)

    written = json.loads(paths.MATCHES.read_text())["pm:1"]
    assert abs(angle(written["heading"], 5.0)) < 0.05 and written["inputs"] == "scene:img"
    assert cli._Judged().holds("pm:1", written)  # the same details: the yes holds
    again = dict(written)
    cli._reseat_said_yes(found, cli._Judged(), now, _level)  # stood as now: nothing to do
    assert json.loads(paths.MATCHES.read_text())["pm:1"] == again


def test_a_camera_whose_panoramas_turned_apart_is_left_as_it_is(monkeypatch, capsys):
    beside = match.Panorama("beside", 108.0, 200.0, 2.5, 0.0, Path("beside.jpg"))
    by = ["home" if x < 100 else "beside" for x in FACADE[:, 0]]
    kept = _kept("pm:1", [HOME, beside], by=by)
    yes = {"photo_id": "pm:1", "verdict": "yes", "inputs": "scene:img", "camera": {}}
    paths.ANCHORS.parent.mkdir(parents=True, exist_ok=True)
    paths.ANCHORS.write_text(json.dumps(yes) + "\n")
    monkeypatch.setattr(cli, "_photo_part", lambda photo_id: "img")
    found = {"pm:1": dict(kept)}

    cli._reseat_said_yes(
        found, cli._Judged(), [_turned(HOME, 12.0), _turned(beside, -12.0)], _level
    )

    assert found["pm:1"] == kept and not paths.MATCHES.exists()
    assert "pm:1" in capsys.readouterr().out
