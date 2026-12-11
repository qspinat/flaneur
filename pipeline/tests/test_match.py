"""Finding an old photo's camera from points on today's buildings, on built scenes (the
matcher itself needs its models: it is checked on real photos, see `flaneur match`)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from flaneur import match
from flaneur.blocks import Blocks


def level_camera(heading: float, fov: float, horizon: float, size: tuple[int, int]):
    """Projection of world points (east, north, up) by a level camera at the origin."""
    h, w = size
    f = w / 2 / np.tan(np.radians(fov) / 2)
    r = np.radians(heading)
    right, down, forward = (np.cos(r), -np.sin(r), 0), (0, 0, -1), (np.sin(r), np.cos(r), 0)

    def project(points: np.ndarray) -> np.ndarray:
        x, y, z = (points @ np.array(axis, float) for axis in (right, down, forward))
        return np.stack([w / 2 - 0.5 + f * x / z, horizon * h - 0.5 + f * y / z], axis=1)

    return project


def on_street(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """A flat street at height 0."""
    return np.zeros_like(xs)


def seen_from(n: int, panoramas: int) -> np.ndarray:
    """Which panoramas saw each of n points: one each, in turn."""
    return np.array([frozenset([f"pano:{k % panoramas}"]) for k in range(n)], dtype=object)


def test_a_view_and_its_rays_agree():
    equirectangular = np.zeros((1024, 2048, 3), np.uint8)
    equirectangular[300:310, 1200:1210] = 255  # a bright square, 31° right of the centre
    azimuth, heading = 40.0, 70.0

    view = match.perspective(equirectangular, match.camera_axes(azimuth), heading)

    row, column = np.argwhere(view.max(axis=2) > 128).mean(axis=0)
    [ray] = match.view_directions(np.array([[column, row]]), heading)
    bearing = np.degrees(np.arctan2(ray[0], ray[1])) % 360
    elevation = np.degrees(np.arcsin(ray[2]))
    assert bearing == pytest.approx(azimuth + (1205 / 2048 - 0.5) * 360, abs=0.5)
    assert elevation == pytest.approx((0.5 - 305 / 1024) * 180, abs=0.5)


def street(seed: int) -> np.ndarray:
    """Points on the facades on both sides of a street running north, and on its far end."""
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [
            np.column_stack([np.full(60, -6.0), rng.uniform(5, 60, 60), rng.uniform(0, 18, 60)]),
            np.column_stack([np.full(60, 8.0), rng.uniform(5, 60, 60), rng.uniform(0, 18, 60)]),
            np.column_stack([rng.uniform(-6, 8, 30), np.full(30, 70.0), rng.uniform(0, 18, 30)]),
        ]
    )


def test_solve_finds_a_level_camera_among_wrong_matches():
    rng = np.random.default_rng(1)
    camera = np.array([3.0, -2.0, 1.6])
    walls = street(1)
    size = (800, 600)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    pixels[:40] = rng.uniform(0, 600, (40, 2))  # wrong matches
    sources = seen_from(len(walls), 3)

    found = match.solve(walls, pixels, sources, size, match.Where(on_street))

    assert found is not None
    assert (found.x, found.y, found.z) == pytest.approx(tuple(camera), abs=0.3)
    assert found.heading == pytest.approx(10, abs=1)
    assert found.fov == pytest.approx(50, abs=5)
    assert found.horizon == pytest.approx(0.6, abs=0.05)


def test_two_points_give_the_level_camera_that_sees_them():
    size = (800, 600)
    two = np.array([[-6.0, 20.0, 7.0], [8.0, 35.0, 3.0]])
    camera = np.array([3.0, -2.0, 1.6])
    pixels = level_camera(10.0, 50.0, 0.6, size)(two - camera)
    focal = 300 / np.tan(np.radians(25))

    found = match.upright_pairs(two[None], pixels[None], focal, (299.5, 0.6 * 800 - 0.5))

    [answers] = found
    assert any(np.allclose(a, [3.0, -2.0, 1.6, 10.0], atol=1e-6) for a in answers)


def test_solve_finds_a_camera_when_few_matches_are_right():
    rng = np.random.default_rng(3)
    camera = np.array([3.0, -2.0, 1.6])
    walls = np.concatenate([street(8), street(9)[:50]])  # 200 points
    size = (800, 600)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    wrong = rng.permutation(len(walls))[:175]
    pixels[wrong] = rng.uniform(0, 600, (175, 2))  # one match in eight is right

    found = match.solve(walls, pixels, seen_from(len(walls), 3), size, match.Where(on_street))

    assert found is not None and found.agree == 25
    assert (found.x, found.y, found.heading) == pytest.approx((3.0, -2.0, 10.0), abs=0.3)


def test_solve_keeps_the_camera_out_of_the_buildings_standing_then():
    camera = np.array([3.0, -2.0, 1.6])
    walls = street(4)
    size = (800, 600)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    sources = seen_from(len(walls), 2)

    def outside(xs, ys):  # a house then stood where the camera is
        return np.hypot(xs - 3.0, ys + 2.0) > 3.0

    assert match.solve(walls, pixels, sources, size, match.Where(on_street, outside)) is None
    assert match.solve(walls, pixels, sources, size, match.Where(on_street)) is not None


def test_solve_rejects_a_camera_that_does_not_stand_in_the_street():
    walls = street(2)
    size = (800, 600)
    pixels = level_camera(0.0, 50.0, 0.5, size)(walls - np.array([1.0, 0.0, 12.0]))  # 12 m up

    found = match.solve(walls, pixels, seen_from(len(walls), 2), size, match.Where(on_street))

    assert found is None


def test_solve_is_as_exact_in_lambert_93_metres():
    paris = np.array([652000.0, 6861000.0, 0.0])
    camera = np.array([3.0, -2.0, 1.6])
    walls = street(6)
    size = (800, 600)
    pixels = level_camera(0.0, 50.0, 0.5, size)(walls - camera)

    found = match.solve(
        walls + paris, pixels, seen_from(len(walls), 2), size, match.Where(on_street)
    )

    assert found.agree == len(walls)
    assert (found.x, found.y) == pytest.approx(tuple((camera + paris)[:2]), abs=0.02)


def test_each_detail_is_placed_once_where_its_rays_meet_or_on_its_walls():
    window, ledge = np.array([4.0, 20.0, 7.0]), np.array([-2.0, 15.0, 4.0])
    a, b = np.array([0.0, 0.0, 2.5]), np.array([6.0, 1.0, 2.5])

    def towards(target, origin):
        d = target - origin
        return d / np.linalg.norm(d)

    nowhere = [np.nan] * 3
    casts = [  # (detail, panorama, origin, direction, cast onto today's walls)
        (0, 0, a, towards(window, a), nowhere),  # 0: seen from two panoramas: their rays meet
        (0, 1, b, towards(window, b), nowhere),
        (1, 0, a, towards(window, a), nowhere),  # 1: two rays that miss each other, no wall
        (1, 1, b, towards(ledge, b), nowhere),
        (2, 0, a, towards(ledge, a), ledge),  # 2: one cast, on a wall
        (3, 1, b, towards(ledge, b), nowhere),  # 3: one cast, into the sky
        (4, 0, a, towards(ledge, a), ledge),  # 4: a duplicate capture, parallel rays; walls agree
        (4, 1, a, towards(ledge, a), ledge + 0.2),
        (5, 0, a, towards(ledge, a), ledge),  # 5: two views of one panorama, 5 m apart
        (5, 0, a, towards(window, a), window),
    ]
    keys, sources, origins, directions, spots = (np.array(c) for c in zip(*casts, strict=True))

    points, details, walls, seen = match.placed(keys, sources, origins, directions, spots)

    assert details.tolist() == [0, 2, 4]
    assert points == pytest.approx(np.array([window, ledge, ledge + 0.1]), abs=1e-6)
    assert walls.tolist() == [-1, 4, 6]  # the cast on whose wall each lies
    assert [sorted(s) for s in seen] == [[0, 1], [0], [0, 1]]


def test_a_detail_seen_from_two_panoramas_is_placed_where_their_rays_meet():
    window = np.array([4.0, 20.0, 7.0])
    origins = np.array([[0.0, 0.0, 2.5], [6.0, 1.0, 2.5]])
    directions = (window - origins) / np.linalg.norm(window - origins, axis=1, keepdims=True)

    point, miss = match.meet(origins, directions)

    assert point == pytest.approx(window, abs=1e-6)
    assert miss == pytest.approx(0, abs=1e-6)


def test_a_level_camera_is_refined_from_points_it_sees():
    camera = np.array([3.0, -2.0, 1.6])
    walls = street(7)
    size = (800, 600)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    rough = match.View(4.0, -1.0, 2.5, 13.0, 0.5, 55.0)  # what a first fit might give

    found = match.refine_level(rough, walls, pixels, size)

    assert (found.x, found.y, found.z) == pytest.approx(tuple(camera), abs=0.05)
    assert (found.heading, found.fov, found.horizon) == pytest.approx((10, 50, 0.6), abs=0.1)


def test_a_camera_seeing_one_far_facade_is_unsure_how_far_back_it_stood():
    rng = np.random.default_rng(5)
    camera = np.array([0.0, 0.0, 1.6])
    size = (800, 600)
    facade = np.column_stack(
        [rng.uniform(-10, 10, 60), np.full(60, 60.0), rng.uniform(0, 18, 60)]
    )  # one wall, 60 m ahead, square on
    deep = street(10)
    view = match.View(*camera, heading=0.0, horizon=0.6, fov=50.0)

    def seen(points):
        pixels = level_camera(0.0, 50.0, 0.6, size)(points - camera)
        return pixels + rng.normal(0, 1.0, pixels.shape)  # a pixel of noise

    unsure, _ = match.spread(view, facade, seen(facade), size)
    sure, _ = match.spread(view, deep, seen(deep), size)

    assert unsure > 0.5
    assert sure < 0.1


def test_solve_turns_down_a_camera_it_is_unsure_of():
    rng = np.random.default_rng(6)
    camera = np.array([0.0, 0.0, 1.6])
    size = (800, 600)
    facade = np.column_stack([rng.uniform(-10, 10, 60), np.full(60, 60.0), rng.uniform(0, 18, 60)])
    pixels = level_camera(0.0, 50.0, 0.6, size)(facade - camera)
    pixels += rng.normal(0, 1.0, pixels.shape)
    trace = match.Trace()

    assert (
        match.solve(facade, pixels, seen_from(60, 3), size, match.Where(on_street), trace) is None
    )
    assert trace.verdict == "aucune caméra"
    unsure = [c for c in trace.candidates if c.why == "position incertaine"]
    assert unsure and unsure[0].agree >= match.MIN_AGREE
    assert unsure[0].spread_m > match.MOST_SPREAD_M
    assert unsure[0].far_m > 60 and unsure[0].spread_deg is not None  # far, its heading measured


def test_matches_with_no_two_view_geometry_count_as_none(monkeypatch):
    def fails(*args, **kwargs):  # OpenCV's estimator asserts on some degenerate sets
        raise match.cv2.error("!model.empty()")

    monkeypatch.setattr(match.cv2, "findFundamentalMat", fails)
    matcher = object.__new__(match.Matcher)  # no models: pairs is given
    matcher.pairs = lambda a, b: np.column_stack([np.arange(20), np.arange(20)])
    some = match.Features(
        np.random.default_rng(0).uniform(0, 100, (20, 2)).astype(np.float32),
        np.zeros((20, 128), np.float32),
        (100, 100),
    )

    mine, theirs = matcher.match(some, some)

    assert len(mine) == len(theirs) == 0


def test_solve_turns_down_a_photo_two_cameras_explain_as_well():
    size = (800, 600)
    camera = np.array([3.0, -2.0, 1.6])
    here = street(11)
    turn = np.radians(30)  # another street, turned 30° clockwise about the camera
    around = street(12) - camera
    there = camera + np.column_stack(
        [
            around[:, 0] * np.cos(turn) + around[:, 1] * np.sin(turn),
            -around[:, 0] * np.sin(turn) + around[:, 1] * np.cos(turn),
            around[:, 2],
        ]
    )
    one = level_camera(10.0, 50.0, 0.6, size)(here - camera)
    other = level_camera(40.0, 50.0, 0.6, size)(there - camera)  # seen the same, turned 30°
    walls, pixels = np.concatenate([here, there]), np.concatenate([one, other])
    sources = seen_from(len(walls), 3)

    assert (
        match.solve(walls, pixels, sources, size, match.Where(on_street)) is None
    )  # 150 against 150
    fewer = np.concatenate([here, there[:40]]), np.concatenate([one, other[:40]])
    found = match.solve(*fewer, seen_from(190, 3), size, match.Where(on_street))
    assert found is not None and found.heading == pytest.approx(10, abs=1)  # 150 against 40


def test_solve_keeps_the_camera_near_where_the_caption_puts_the_photo():
    camera = np.array([3.0, -2.0, 1.6])
    walls = street(13)
    size = (800, 600)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    sources = seen_from(len(walls), 2)

    near = match.solve(walls, pixels, sources, size, match.Where(on_street, around=(20.0, 30.0)))
    far = match.solve(walls, pixels, sources, size, match.Where(on_street, around=(60.0, 40.0)))

    assert near is not None and near.x == pytest.approx(3.0, abs=0.1)  # 38 m away
    assert far is None  # 72 m away: past what a caption gets wrong


def test_a_rival_explains_other_points_or_ties():
    def camera(x: float, inliers: range) -> match.Camera:
        found = np.array(inliers)
        return match.Camera(x, 0.0, 1.6, 0.0, 0.5, 60.0, len(found), 3, found)

    best = camera(0.0, range(100))

    assert not match._rivals(camera(4.0, range(90)), best)  # the same points, less well
    assert not match._rivals(camera(4.0, range(40, 110)), best)  # 10 of its own
    assert match._rivals(camera(4.0, range(100, 170)), best)  # 70 of its own: another story
    assert match._rivals(camera(4.0, range(97)), best)  # a tie
    assert not match._rivals(camera(1.0, range(100, 170)), best)  # too near to be another


def test_a_camera_found_is_traced_as_found():
    camera = np.array([3.0, -2.0, 1.6])
    size = (800, 600)
    walls = street(1)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    trace = match.Trace()

    found = match.solve(
        walls, pixels, seen_from(len(walls), 3), size, match.Where(on_street), trace
    )

    assert found is not None and trace.verdict == "située"
    traced = next(c for c in trace.candidates if c.why == "" and c.agree == found.agree)
    away = np.linalg.norm(walls[found.inliers] - camera, axis=1)
    assert traced.far_m == pytest.approx(np.percentile(away, 15), abs=0.5)  # its points, near
    assert traced.error_px < 0.5  # no noise: they fall on their pixels
    assert traced.spread_deg == pytest.approx(found.spread_deg)


def test_too_few_points_are_traced_before_any_camera():
    trace = match.Trace()

    match.solve(
        np.zeros((5, 3)),
        np.zeros((5, 2)),
        seen_from(5, 2),
        (800, 600),
        match.Where(on_street),
        trace,
    )

    assert trace.verdict == "trop peu de points" and trace.points == 5


def sight_of(camera: np.ndarray, heading: float, fov: float, landmark: tuple[float, float]):
    """Where a landmark stands in the photo of a level camera: a sight of it."""
    [[u, _]] = level_camera(heading, fov, 0.5, (100, 100))(np.array([[*landmark, 1.6]]) - camera)
    return match.Sight(points=(landmark,), column=(u + 0.5) / 100)


def test_a_landmark_is_seen_where_the_photo_shows_it():
    camera = np.array([3.0, -2.0, 1.6])
    sight = sight_of(camera, 10.0, 50.0, (60.0, 300.0))
    view = match.View(*camera, heading=10.0, horizon=0.6, fov=50.0)

    assert sight.seen_by(view)
    assert not sight.seen_by(match.View(*camera, heading=20.0, horizon=0.6, fov=50.0))
    assert match.Sight(points=((-60.0, 300.0), (60.0, 300.0)), column=sight.column).seen_by(view)


def test_a_landmark_of_twin_towers_is_seen_where_either_of_them_stands():
    camera = np.array([0.0, 0.0, 1.6])
    one_tower = sight_of(camera, 0.0, 50.0, (18.0, 300.0))  # its point: midway, 18 m from each
    view = match.View(*camera, heading=0.0, horizon=0.6, fov=50.0)
    midway = ((0.0, 300.0),)

    assert match.Sight(points=midway, column=one_tower.column, spreads=(18.0,)).seen_by(view)
    assert not match.Sight(points=midway, column=one_tower.column).seen_by(view)


def test_a_wide_landmark_near_is_seen_as_far_off_as_its_tops_can_stand():
    camera = np.array([0.0, 0.0, 1.6])
    tower = (22.7, 49.6)  # 25 m from the point, seen 24.6° off it: asin(25 / 60)
    sight = sight_of(camera, 10.0, 50.0, tower)
    view = match.View(*camera, heading=10.0, horizon=0.6, fov=50.0)

    assert match.Sight(((0.0, 60.0),), sight.column, spreads=(19.0,)).seen_by(view)


def test_each_alternative_of_a_landmark_keeps_its_own_spread():
    camera = np.array([0.0, 0.0, 1.6])
    beside = sight_of(camera, 0.0, 50.0, (26.0, 300.0))  # 5° off the spire, 300 m away
    view = match.View(*camera, heading=0.0, horizon=0.6, fov=50.0)
    spire, towers = (0.0, 300.0), (-900.0, 300.0)

    either = match.Sight((spire, towers), beside.column, spreads=(0.0, 18.6))
    assert not either.seen_by(view)


def test_a_landmark_tells_two_cameras_that_explain_a_photo_as_well_apart():
    size = (800, 600)
    camera = np.array([3.0, -2.0, 1.6])
    here = street(11)
    turn = np.radians(30)
    around = street(12) - camera
    there = camera + np.column_stack(
        [
            around[:, 0] * np.cos(turn) + around[:, 1] * np.sin(turn),
            -around[:, 0] * np.sin(turn) + around[:, 1] * np.cos(turn),
            around[:, 2],
        ]
    )
    walls = np.concatenate([here, there])
    pixels = np.concatenate(
        [
            level_camera(10.0, 50.0, 0.6, size)(here - camera),
            level_camera(40.0, 50.0, 0.6, size)(there - camera),
        ]
    )
    sighted = match.Where(on_street, sights=(sight_of(camera, 10.0, 50.0, (60.0, 300.0)),))

    found = match.solve(walls, pixels, seen_from(len(walls), 3), size, sighted)

    assert found is not None and found.heading == pytest.approx(10, abs=1)


def test_a_camera_that_does_not_see_the_landmark_is_turned_down():
    camera = np.array([3.0, -2.0, 1.6])
    walls, size = street(1), (800, 600)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    elsewhere = match.Where(on_street, sights=(sight_of(camera, 40.0, 50.0, (60.0, 300.0)),))
    trace = match.Trace()

    assert match.solve(walls, pixels, seen_from(len(walls), 3), size, elsewhere, trace) is None
    assert all(c.why for c in trace.candidates)  # none that sees it there is checked through


def test_a_landmark_does_not_stand_in_for_a_second_panorama():
    camera = np.array([3.0, -2.0, 1.6])
    walls, size = street(1), (800, 600)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    sighted = match.Where(on_street, sights=(sight_of(camera, 10.0, 50.0, (60.0, 300.0)),))
    trace = match.Trace()

    assert match.solve(walls, pixels, seen_from(len(walls), 1), size, sighted, trace) is None
    assert {c.why for c in trace.candidates} >= {"vue d'une seule source"}


def test_a_zoomed_view_is_aimed_at_the_landmarks_middle_and_sees_it_whole():
    panorama = match.Panorama("p", 0.0, 0.0, 0.0, 0.0, None)

    heading, pitch, fov = match.aimed(panorama, (0.0, 100.0), 50.0)

    assert heading == pytest.approx(0.0)
    assert pitch == pytest.approx(np.degrees(np.arctan(25 / 100)))
    assert fov == pytest.approx(2 * np.degrees(np.arctan(35 / 100)))
    assert match.aimed(panorama, (0.0, 3000.0), 50.0)[2] == match.ZOOM_FOV[0]  # far: narrowest


def test_a_ray_of_a_zoomed_view_meets_the_landmark_as_far_as_it_stands():
    origin = np.array([0.0, 0.0, 1.5])
    east = np.radians(10)
    rays = np.array([[0.0, 1.0, 0.0], [np.sin(east), np.cos(east), 0.0], [0.0, -1.0, 0.0]])

    met = match.onto(origin, rays, (0.0, 100.0))

    assert met[0] == pytest.approx([0.0, 100.0, 1.5])
    assert met[1] == pytest.approx([100 * np.tan(east), 100.0, 1.5])
    assert np.isnan(met[2]).all()  # turned away from it


def test_the_band_zoomed_on_maps_back_onto_the_photo_as_matched():
    photo = np.zeros((1000, 2000, 3), np.uint8)

    band, left, scale = match._band(photo, 0.5)

    assert band.shape[:2] == (600, 520)  # the upper part, 13 % of the width either side
    assert left == 740
    assert scale == pytest.approx(match.PHOTO_SIDE / 2000)


def facade_seen_from_the_origin(n: int = 60):
    """Points on a facade 20 m north, and where a level camera 1.6 m up at the origin, facing
    north, sees them (photo of 600 × 800)."""
    rng = np.random.default_rng(1)
    world = np.column_stack([rng.uniform(-10, 10, n), np.full(n, 20.0), rng.uniform(0.5, 12, n)])
    world[:, 1] += rng.uniform(-3, 3, n)  # balconies, cornices: not one plane
    project = level_camera(0.0, 60.0, 0.5, (600, 800))
    return world, project(world - [0, 0, 1.6])


def old_photo_rays(world: np.ndarray, at: tuple[float, float, float], name: str) -> match.Rays:
    """The rays of an old photo placed at `at`, to the points it shares with the photo."""
    origin = np.array(at)
    ahead = (world - origin) / np.linalg.norm(world - origin, axis=1, keepdims=True)
    n = len(world)
    return match.Rays(
        np.arange(n),
        np.full(n, f"photo:{name}", dtype=object),
        np.tile(origin, (n, 1)),
        ahead,
        np.full((n, 3), np.nan),  # never cast: an old photo's walls may since have gone
        np.full((n, 6), np.nan),
    )


def nothing_from_today(pixels: np.ndarray) -> match.Observed:
    return match.Observed(pixels, (600, 800), match.Rays.of([]))


def test_a_photo_matched_with_one_old_photo_only_is_not_placed():
    world, pixels = facade_seen_from_the_origin()
    trace = match.Trace()

    found = match.place(
        nothing_from_today(pixels),
        match.Where(on_street),
        trace,
        old_photo_rays(world, (6.0, -4.0, 1.6), "a"),
    )

    assert found.camera is None  # its rays alone tell directions, never how far
    assert trace.points == 0


def test_rays_of_two_old_photos_that_meet_place_a_photo():
    world, pixels = facade_seen_from_the_origin()
    both = match.Rays.of(
        [
            old_photo_rays(world, (6.0, -4.0, 1.6), "a"),
            old_photo_rays(world, (-7.0, -2.0, 1.6), "b"),
        ]
    )

    found = match.place(nothing_from_today(pixels), match.Where(on_street), match.Trace(), both)

    assert found.camera is not None
    assert np.hypot(found.camera.x, found.camera.y) < 0.2
    assert found.camera.panoramas == 2
    assert {"photo:a", "photo:b"} <= frozenset().union(*found.points.seen)


def test_points_placed_already_keep_the_pictures_that_saw_them():
    world, pixels = facade_seen_from_the_origin()
    seen = np.array([frozenset({"pano:1", "pano:2", "photo:a"})] * len(world), dtype=object)

    found = match.place(
        nothing_from_today(pixels),
        match.Where(on_street),
        match.Trace(),
        known=match.Known(np.arange(len(world)), world, seen),
    )

    assert found.camera is not None
    assert found.points.seen[0] == {"pano:1", "pano:2", "photo:a"}
    assert found.points.world == pytest.approx(
        world[np.isin(np.arange(len(world)), found.camera.inliers)]
    )


def panorama_rays(world: np.ndarray, keys: np.ndarray, at: tuple, name: str) -> match.Rays:
    """Rays of the photo's details `keys`, seen from a panorama `name` at `at`, never cast."""
    rays = old_photo_rays(world[keys], at, name)
    return replace(rays, keys=keys, sources=np.full(len(keys), name, dtype=object))


def test_a_camera_found_far_from_its_place_or_its_sources_is_focused():
    camera = match.View(0.0, 0.0, 1.6, 0.0, 0.5, 60.0)
    near, far = np.array([[3.0, 0.0, 2.5]]), np.array([[40.0, 0.0, 2.5], [0.0, 30.0, 2.5]])

    assert not match.needs_focus(camera, (5.0, 0.0), near)
    assert match.needs_focus(camera, (48.8, 0.0), near)  # its caption: 48.8 m off
    assert match.needs_focus(camera, (5.0, 0.0), far)  # every source 30 m off or more
    assert not match.needs_focus(camera, (5.0, 0.0), np.vstack([far, near]))  # one close


def test_the_panoramas_around_a_camera_are_colmap_s_first_and_new_ones_only():
    camera = match.View(0.0, 0.0, 1.6, 0.0, 0.5, 60.0)
    panoramas = [
        match.Panorama(n, x, 0.0, 2.5, 0.0, None)
        for n, x in [("phone", 2.0), ("survey", 6.0), ("far", 40.0), ("next", 9.0), ("old", 1.0)]
    ]

    around = match.around(camera, panoramas, fixed={"survey", "next"}, but={"old"})

    assert [p.id for p in around] == ["survey", "next", "phone"]  # 40 m: out; "old": compared


FACADE = np.array([-10.0, 20.0, 0.0, 10.0, 20.0, 15.0])  # a wall's edge, as Blocks gives it


def placed_first(keys: np.ndarray, at: float = -35.0):
    """The facade's details `keys` seen from two panoramas `at` metres north of the camera (35 m
    behind it, by default) and cast onto FACADE, and the camera placed from them: the first
    pass."""
    world, pixels = facade_seen_from_the_origin()
    rays = match.Rays.of(
        [
            panorama_rays(world, keys, (8.0, at, 2.5), "a"),
            panorama_rays(world, keys, (-8.0, at, 2.5), "b"),
        ]
    )
    rays = replace(rays, casts=world[rays.keys], walls=np.tile(FACADE, (len(rays.keys), 1)))
    observed = match.Observed(pixels, (600, 800), rays, views=2)
    where = match.Where(on_street)
    return world, pixels, observed, where, match.place(observed, where, match.Trace())


def focused_of(observed, first, where, here, panoramas, trace=None, fixed=(), but=()):
    """match.focus with nothing to match (observe is faked by the tests)."""
    trace = match.Trace() if trace is None else trace
    return match.focus(
        None,
        observed,
        first,
        here,
        panoramas,
        set(fixed),
        set(but),
        None,
        None,
        where,
        trace,
        None,
    )


def test_a_camera_far_from_its_place_is_placed_again_from_the_panoramas_around_it_too(
    monkeypatch,
):
    world, pixels, observed, where, first = placed_first(np.arange(30))
    panoramas = [
        match.Panorama(n, x, y, 2.5, 0.0, None)
        for n, x, y in [("c", 3.0, -4.0), ("d", -3.0, -5.0), ("a", 8.0, -35.0), ("e", 50.0, 0)]
    ]
    asked = []

    def observe(photo, near, blocks, views, where, trace, mine, origin_z, depth=None):
        asked.append([p.id for p in near])
        trace.views = len(near)
        rest = np.arange(30, len(world))
        more = [panorama_rays(world, rest, (p.x, p.y, p.z), p.id) for p in near]
        return match.Observed(pixels, (600, 800), match.Rays.of(more), len(near))

    monkeypatch.setattr(match, "observe", observe)
    trace = match.Trace()

    focused = focused_of(observed, first, where, (60.0, 0.0), panoramas, trace, {"d"}, {"a", "b"})

    assert asked == [["d", "c"]]  # COLMAP's first; "a" compared already, "e" 50 m off
    assert focused.found.camera.agree > first.camera.agree  # both passes' points
    assert {"c", "d"} <= frozenset().union(*focused.found.points.seen)
    assert np.hypot(focused.found.camera.x, focused.found.camera.y) < 0.2
    assert focused.focus == {"panoramas": 2, "moved_m": pytest.approx(0.0, abs=0.2)}
    assert trace.views == 2 and trace.points == len(world)  # the placement kept, traced


def test_a_camera_near_its_place_and_its_sources_is_not_matched_again(monkeypatch):
    _, _, observed, where, first = placed_first(np.arange(60), at=-3.0)
    monkeypatch.setattr(match, "observe", None)  # never called

    focused = focused_of(observed, first, where, (5.0, 0.0), [])

    assert focused.observed is observed and focused.found is first and focused.focus is None


def test_rays_of_the_panoramas_around_never_take_away_a_point_of_the_first_pass(monkeypatch):
    keys = np.arange(60)
    world, pixels, observed, where, first = placed_first(keys)
    wrong = world + [3.0, 0.0, 0.0]  # matched wrongly: 3 m off, every one

    def observe(photo, near, blocks, views, where, trace, mine, origin_z, depth=None):
        rays = panorama_rays(wrong, keys, (3, -4, 2.5), "c")  # cast where it wrongly points
        rays = replace(rays, casts=wrong, walls=np.tile(FACADE, (len(keys), 1)))
        return match.Observed(pixels, (600, 800), rays)

    monkeypatch.setattr(match, "observe", observe)
    trace = match.Trace()

    focused = focused_of(
        observed, first, where, (60.0, 0.0), [match.Panorama("c", 3, -4, 2.5, 0, None)], trace
    )

    assert focused.focus["moved_m"] is not None  # placed from both passes, not the first kept
    assert trace.points == len(world)  # every detail still placed
    assert np.hypot(focused.found.camera.x, focused.found.camera.y) < 0.2
    assert focused.found.walls.tolist() == first.walls.tolist() == [FACADE.tolist()]


def test_a_point_kept_from_a_landmark_s_view_brings_no_wall(monkeypatch):
    keys = np.arange(60)
    world, pixels, observed, where, first = placed_first(keys)
    rays = observed.rays
    on_landmark = rays.keys >= 30  # cast onto the landmark, no wall met (see _cast)
    walls = np.where(on_landmark[:, None], np.nan, rays.walls)
    observed = replace(observed, rays=replace(rays, walls=walls))
    wrong = world + [3.0, 0.0, 0.0]

    def observe(photo, near, blocks, views, where, trace, mine, origin_z, depth=None):
        rays = panorama_rays(wrong, keys, (3, -4, 2.5), "c")
        rays = replace(rays, casts=wrong, walls=np.tile(FACADE, (len(keys), 1)))
        return match.Observed(pixels, (600, 800), rays)

    monkeypatch.setattr(match, "observe", observe)

    focused = focused_of(
        observed, first, where, (60.0, 0.0), [match.Panorama("c", 3, -4, 2.5, 0, None)]
    )

    assert focused.found.walls.tolist() == [FACADE.tolist()]  # no row of NaN


def test_with_no_panorama_around_left_to_compare_nothing_is_matched_again(monkeypatch):
    _, _, observed, where, first = placed_first(np.arange(60))
    monkeypatch.setattr(match, "observe", None)  # never called

    focused = focused_of(observed, first, where, (60.0, 0.0), [])

    assert focused.found is first and focused.focus == {"panoramas": 0, "moved_m": None}


def a_wall_20_m_north() -> Blocks:
    return Blocks.of([([(-50, 20), (50, 20), (50, 30), (-50, 30)], 0.0, 12.0)])


def three_rays_north() -> np.ndarray:
    ahead = np.array([[0.0, 1.0, 0.0], [0.1, 1.0, 0.05], [-0.1, 1.0, 0.1]])
    return ahead / np.linalg.norm(ahead, axis=1, keepdims=True)


GIVEN_ROW = [-5.0, 10.0, 5.0, 10.0, 0.0, 9.0]  # a wall fitted 10 m north
HERE = match.Panorama("here", 0.0, 0.0, 2.5, 0.0, path=None)


def given_for_the_first(
    panorama: match.Panorama, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """A depth for the first ray only: a point on a wall fitted 10 m north."""
    points = np.full((len(directions), 3), np.nan)
    rows = np.full((len(directions), 6), np.nan)
    points[0], rows[0] = [0.0, 10.0, 2.5], GIVEN_ROW
    return points, rows


def test_a_ray_takes_the_depth_given_before_bd_topo():
    rays = match._cast(
        HERE, np.arange(3), three_rays_north(), a_wall_20_m_north(), depth=given_for_the_first
    )

    assert rays.casts[0] == pytest.approx([0.0, 10.0, 2.5])
    assert rays.walls[0].tolist() == GIVEN_ROW
    assert rays.casts[1][1] == pytest.approx(20.0)  # no depth given: BD TOPO's wall


def test_a_ray_with_no_depth_given_falls_back_on_bd_topo():
    def nothing(panorama: match.Panorama, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.full((len(directions), 3), np.nan), np.full((len(directions), 6), np.nan)

    given = match._cast(HERE, np.arange(3), three_rays_north(), a_wall_20_m_north(), depth=nothing)
    plain = match._cast(HERE, np.arange(3), three_rays_north(), a_wall_20_m_north())

    assert np.array_equal(given.casts, plain.casts, equal_nan=True)
    assert np.array_equal(given.walls, plain.walls, equal_nan=True)


def test_a_landmark_s_rays_never_take_the_depth_given():
    rays = match._cast(
        HERE,
        np.arange(3),
        three_rays_north(),
        a_wall_20_m_north(),
        (0.0, 60.0),
        depth=given_for_the_first,
    )

    assert rays.casts[0][1] == pytest.approx(20.0)  # BD TOPO's wall, nearer than the landmark


def test_a_model_downloaded_other_than_pinned_is_refused_and_not_kept(tmp_path, monkeypatch):
    import httpx

    served = httpx.MockTransport(lambda request: httpx.Response(200, content=b"not the model"))
    monkeypatch.setattr(match, "MODELS", {"m.onnx": ("https://models.test/m.onnx", "0" * 64)})

    with httpx.Client(transport=served) as client, pytest.raises(RuntimeError, match="SHA-256"):
        match.fetch_models(client, tmp_path)

    assert not (tmp_path / "m.onnx").exists()


def test_a_street_rising_ahead_is_met_where_it_rises_and_a_ray_up_never():
    eye, down = np.array([0.0, 0.0, 1.6]), np.radians(2.5)
    ahead = np.array([[0.0, np.cos(down), -np.sin(down)], [0.0, 1.0, 0.1]])
    rising = lambda x, y: 0.08 * y  # noqa: E731  # steeper than the ray is low

    met = match.to_street(eye, ahead / np.linalg.norm(ahead, axis=1)[:, None], rising)

    assert met[0] == pytest.approx(1.6 / (np.sin(down) + 0.08 * np.cos(down)), abs=0.05)
    assert np.isinf(met[1])


def test_a_landmark_is_zoomed_on_from_the_nearest_panoramas_whichever_are_compared(monkeypatch):
    from types import SimpleNamespace

    class Zoomed(Exception):
        pass

    def zoom(photo, sight, panoramas, *rest):
        raise Zoomed([p.id for p in panoramas])

    monkeypatch.setattr(match, "_zoom", zoom)
    nearest = [match.Panorama(f"n{i}", float(i), 0.0, 0.0, 0.0, Path("n.jpg")) for i in range(6)]
    marked = SimpleNamespace(sights=(match.Sight(((10.0, 10.0),), 0.5, tops=(30.0,)),))
    views = SimpleNamespace(matcher=None, of=lambda panorama: [])
    mine = match.Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32), (60, 80))

    with pytest.raises(Zoomed) as zoomed:
        match.observe(
            np.zeros((60, 80, 3), np.uint8),
            [],  # compared: none of them
            None,
            views,
            marked,
            match.Trace(),
            mine,
            zoom_from=nearest,
        )

    assert zoomed.value.args[0] == ["n0", "n1", "n2", "n3"]  # ZOOM_FROM of the nearest


def test_a_camera_turned_down_still_says_where_the_photo_was_roughly_placed():
    camera = np.array([3.0, -2.0, 1.6])
    walls = street(4)
    size = (800, 600)
    pixels = level_camera(10.0, 50.0, 0.6, size)(walls - camera)
    one = seen_from(len(walls), 1)  # seen from one panorama only: turned down

    found, rough = match._solved(walls, pixels, one, size, match.Where(on_street))

    assert found is None and (rough.x, rough.y) == pytest.approx((3.0, -2.0), abs=0.3)


def _focused_around(monkeypatch, rough) -> tuple[list, match.Focused]:
    """Where the focusing pass looked for panoramas (none found there), from a first pass that
    placed nothing and roughly placed the photo at `rough` (none: nowhere)."""
    asked = []
    monkeypatch.setattr(match, "around", lambda camera, *rest: asked.append(camera.x) or [])
    nothing = nothing_from_today(np.empty((0, 2)))
    first = match.place(nothing, match.Where(on_street), match.Trace())._replace(rough=rough)
    return asked, focused_of(nothing, first, None, (0.0, 0.0), [])


def test_a_photo_placed_by_no_camera_is_focused_where_it_was_roughly_placed(monkeypatch):
    asked, focused = _focused_around(monkeypatch, match.View(30.0, 0.0, 1.6, 90.0, 0.5, 60.0))

    assert asked == [30.0] and focused.focus == {"panoramas": 0, "moved_m": None, "rough": True}


def test_a_photo_placed_nowhere_even_roughly_is_not_focused(monkeypatch):
    asked, focused = _focused_around(monkeypatch, None)

    assert asked == [] and focused.focus is None


def test_a_photo_seen_from_one_panorama_only_is_placed_nowhere_but_roughly_where_it_stood():
    world, pixels = facade_seen_from_the_origin()
    seen = panorama_rays(world, np.arange(len(world)), (3.0, -2.0, 2.5), "p1")
    observed = match.Observed(pixels, (600, 800), replace(seen, casts=world))  # met its facade

    found = match.place(observed, match.Where(on_street), match.Trace())

    assert found.camera is None  # seen from one panorama only
    assert (found.rough.x, found.rough.y) == pytest.approx((0.0, 0.0), abs=0.3)


def test_a_photo_two_places_fit_is_placed_nowhere_not_even_roughly(monkeypatch):
    world, pixels = facade_seen_from_the_origin()
    seen = panorama_rays(world, np.arange(len(world)), (3.0, -2.0, 2.5), "p1")
    observed = match.Observed(pixels, (600, 800), replace(seen, casts=world))
    monkeypatch.setattr(match, "MIN_SOURCES", 1)  # the one panorama enough: a camera found
    monkeypatch.setattr(match, "_rivals", lambda other, best: True)  # and another place as good

    found = match.place(observed, match.Where(on_street), match.Trace())

    assert found.camera is None and found.rough is None
