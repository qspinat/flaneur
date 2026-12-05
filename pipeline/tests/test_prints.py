"""An old photo laid in a panorama as a flat print fitted to its own points there."""

import numpy as np
import pytest

from flaneur import match, prints, registration
from flaneur.registration import ViewOf

AXES = match.camera_axes(198.0, -8.4, 6.9)  # a panorama leaning, as levelled
SIZE = (600, 800)  # the scan's height and width
ASPECT = np.array([800.0, 600.0]) / 800.0
PLATE = (0.05, 0.04, 0.95, 0.9)


def _camera(heading: float, pitch: float, roll: float, focal: float) -> np.ndarray:
    """A registration's matrix (photo [0, 1]² to the panorama's own directions): a camera at
    the panorama facing `heading`, its nose up `pitch`, leaning `roll`, `focal` scan pixels."""
    h, w = SIZE
    right, ahead, up = match.camera_axes(heading, pitch, roll)
    lens = np.column_stack([right, -up, ahead]) @ np.array(
        [[1.0, 0.0, -w / 2], [0.0, 1.0, -h / 2], [0.0, 0.0, focal]]
    )
    return AXES @ lens @ np.diag([w, h, 1.0])


REAL = registration.of("p", _camera(140.0, 6.0, -2.0, 700.0), ViewOf(140.0), AXES)


def _grid(n: int = 15, plate: tuple[float, float, float, float] = PLATE) -> np.ndarray:
    x0, y0, x1, y1 = plate
    u, v = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    return np.column_stack([u.ravel(), v.ravel()])


def _pairs(
    uv: np.ndarray, r: registration.Registration = REAL, source: str = "own_old"
) -> prints.Pairs:
    return prints.Pairs(uv, registration.directions(r, uv), np.full(len(uv), source))


def _deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def _off(m: np.ndarray, r: registration.Registration = REAL) -> float:
    """The largest angle between where `m` and `r` lay the plate's points."""
    grid = _grid(9)
    got = registration.directions(registration.Registration("p", tuple(m.ravel()), r.view), grid)
    return float(_deg(got, registration.directions(r, grid)).max())


def test_fit_round_trips_a_real_registration():
    rng = np.random.default_rng(1)
    m = prints.fit_print(_pairs(rng.uniform(0.1, 0.85, (120, 2))), PLATE, ASPECT, AXES)
    assert m is not None
    assert _off(m) <= 0.1
    centre = registration.directions(REAL, np.array([[0.5, 0.47]]))[0]
    assert (m @ [0.5, 0.47, 1.0]) @ centre > 0  # in the panorama's own frame, ahead


def test_fit_tolerates_outliers():
    rng = np.random.default_rng(2)
    pairs = _pairs(rng.uniform(0.1, 0.85, (150, 2)))
    bad = rng.choice(150, 15, replace=False)
    rays = pairs.rays.copy()
    rays[bad] = registration.directions(REAL, rng.uniform(0.1, 0.85, (15, 2)))
    m = prints.fit_print(prints.Pairs(pairs.uv, rays, pairs.source), PLATE, ASPECT, AXES)
    assert m is not None
    assert _off(m) <= 0.2


def test_points_outside_the_plate_are_left_out():
    rng = np.random.default_rng(3)
    inside = _pairs(rng.uniform(0.1, 0.85, (60, 2)))
    wrong = rng.uniform(0.0, 0.03, (40, 2))  # on the mount, matched to anything
    far = registration.directions(REAL, rng.uniform(0.6, 0.9, (40, 2)))
    pairs = prints.Pairs(
        np.vstack([inside.uv, wrong]),
        np.vstack([inside.rays, far]),
        np.r_[inside.source, np.full(40, "own_new")],
    )
    m = prints.fit_print(pairs, PLATE, ASPECT, AXES)
    assert m is not None
    assert _off(m) <= 0.1


def test_too_few_points_is_none():
    assert prints.fit_print(_pairs(_grid(3)[:5]), PLATE, ASPECT, AXES) is None
    assert prints.fit_print(_pairs(_grid(3)[:6]), PLATE, ASPECT, AXES) is not None


def test_bunched_points_are_none():
    """Pairs all on one detail span nothing: no print, rather than a failed fit."""
    one = _pairs(np.repeat([[0.4, 0.5]], 8, axis=0))
    assert prints.fit_print(one, PLATE, ASPECT, AXES) is None


def test_folding_is_none():
    # a print whose far half lies behind the panorama: its points all on the near half
    tipped = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [-3.0, 0.0, 1.0]])
    folding = registration.Registration("p", tuple((REAL.matrix @ tipped).ravel()), REAL.view)
    near = _grid(12, (0.05, 0.04, 0.35, 0.9))
    assert prints.folds(folding.matrix, PLATE)
    assert prints.fit_print(_pairs(near, folding), PLATE, ASPECT, AXES) is None


def test_a_level_camera_does_not_lean():
    assert prints.leans(AXES.T @ _camera(140.0, 0.0, 0.0, 700.0), PLATE) < 0.5


def test_a_leaning_camera_leans_by_its_roll():
    assert 19.0 < prints.leans(AXES.T @ _camera(140.0, 0.0, 20.0, 700.0), PLATE) < 21.0
    assert prints.leans(AXES.T @ _camera(140.0, 0.0, 20.0, 700.0), PLATE) > prints.LEAN_MAX


def test_carry_keeps_agreeing_only():
    turn = match.camera_axes(12.0, 2.0, 1.0)  # from one panorama's directions to another's
    spots = np.array([[0.2, 1.0, 0.1], [-0.3, 1.0, 0.0]])  # today's matches bunch around two
    a = np.repeat(spots, 30, axis=0) + np.random.default_rng(4).normal(scale=0.01, size=(60, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    today = prints.TodayPairs(a, a @ turn.T)
    home = prints.Pairs(
        np.array([[0.3, 0.4], [0.6, 0.5], [0.5, 0.5]]),
        np.array([a[0], a[30], [0.0, 1.0, 0.6]]),  # the last one: no match near it
        np.array(["own_old", "own_new", "own_old"]),
    )
    got = prints.carry(home, today)
    assert got.source.tolist() == ["carried_old_home", "carried_new_home"]
    assert _deg(got.rays, home.rays[:2] @ turn.T).max() < 0.05
    assert not len(prints.carry(home[2:], today))
    scaled = prints.Pairs(home.uv, home.rays * 3.0, home.source)  # directions not unit
    assert len(prints.carry(scaled, prints.TodayPairs(a * 2.0, a @ turn.T))) == 2
    with pytest.raises(ValueError, match="carried_old_home"):
        prints.carry(prints.Pairs(home.uv, home.rays, np.full(3, "carried_old_home")), today)


def test_dedupe_prefers_own():
    own = prints.Pairs(np.array([[0.3, 0.3]]), np.array([[0.0, 1.0, 0.0]]), np.array(["own_old"]))
    near = prints.Pairs(
        np.array([[0.301, 0.3], [0.6, 0.6]]),
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array(["carried_old_home", "carried_old_home"]),
    )
    got = prints.dedupe(own, near)
    assert len(got) == 2
    assert got.source.tolist() == ["own_old", "carried_old_home"]
    assert got.rays[0].tolist() == [0.0, 1.0, 0.0]


def test_agreeing_drops_pairs_off_the_others():
    rng = np.random.default_rng(1)
    uv = rng.uniform(0.1, 0.85, (200, 2))
    rays = registration.directions(REAL, uv) + rng.normal(scale=0.0005, size=(200, 3))
    rays[:20] = registration.directions(REAL, rng.uniform(0.1, 0.85, (20, 2)))  # matched wrong
    got = prints.agreeing(prints.Pairs(uv, rays, np.full(200, "own_new")), least=8)
    assert got is not None
    assert len(got) >= 100
    wrong = {tuple(p) for p in uv[:20]}
    assert sum(tuple(p) in wrong for p in got.uv) <= 1
    assert prints.agreeing(prints.Pairs(uv[30:37], rays[30:37], np.full(7, "o")), least=8) is None
    assert np.allclose(np.linalg.norm(got.rays, axis=1), 1.0)


def test_agreeing_keeps_one_pair_per_detail():
    uv = _grid(3)[:7]
    details = prints.Pairs(uv, registration.directions(REAL, uv) * 2.0, np.full(7, "own_new"))
    twice = prints.Pairs(np.vstack([uv, uv]), np.vstack([details.rays] * 2), np.full(14, "own_new"))
    keys = np.r_[np.arange(7), np.arange(7)]
    assert prints.agreeing(twice, least=8) is not None  # 14 pairs, as matched
    assert prints.agreeing(twice, least=8, keys=keys) is None  # 7 details
    got = prints.agreeing(twice, least=6, keys=keys)
    assert len(got) == 7
    assert np.allclose(np.linalg.norm(got.rays, axis=1), 1.0)


def test_flipped_photo_mirrors_uv():
    cut = prints.Cut(plate=(0.1, 0.2, 0.7, 0.9), label=(0.0, 0.8, 0.3, 1.0))
    assert cut.mirrored() == prints.Cut(plate=(0.3, 0.2, 0.9, 0.9), label=(0.7, 0.8, 1.0, 1.0))
    pairs = _pairs(_grid(4))
    assert np.allclose(pairs.mirrored().uv, np.column_stack([1 - pairs.uv[:, 0], pairs.uv[:, 1]]))
    assert np.allclose(pairs.mirrored().mirrored().uv, pairs.uv)


def _scan(top: int = 30) -> np.ndarray:
    scan = np.random.default_rng(5).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    scan[:top] = 128  # a uniform margin along the top
    return scan


def test_plate_cut_drops_uniform_margin():
    cut = prints.plate_cut(_scan(), None, None)
    x0, y0, x1, y1 = cut.plate
    assert y0 == pytest.approx((30 + round(prints.MARGIN_SAFE * 400)) / 400)
    assert (x0, x1, y1) == (0.0, 1.0, 1.0)
    assert cut.label is None


def test_plate_cut_keeps_within_the_framing():
    cut = prints.plate_cut(_scan(0), (0.1, 0.0, 0.9, 1.0), None)
    assert cut.plate[0] == pytest.approx(0.1)
    assert cut.plate[2] == pytest.approx(0.9)


def test_override_wins():
    """A mount edge set by eye replaces the edge test's; a uniform margin is still cut."""
    cut = prints.plate_cut(_scan(), None, None, {"top": 0, "left": 60})
    assert cut.plate[0] == pytest.approx(0.1)
    assert cut.plate[1] == pytest.approx((30 + round(prints.MARGIN_SAFE * 400)) / 400)


def test_label_raised_with_the_plate():
    cut = prints.plate_cut(_scan(0), None, (0.0, 0.8, 0.3, 0.95))
    assert cut.label == pytest.approx((0.0, 0.8 - prints.LABEL_UP, 0.3, 1.0))


def test_plate_cut_reads_a_grey_scan_and_a_thin_framing():
    grey = _scan()[:, :, 0]
    assert prints.plate_cut(grey, None, None) == prints.plate_cut(_scan(), None, None)
    thin = prints.plate_cut(_scan(0), (0.0, 0.5, 1.0, 0.52), None)
    assert thin.plate[1] == pytest.approx(0.5)


def test_agreeing_rows_are_the_pairs_agreeing_keeps():
    rng = np.random.default_rng(1)
    uv = rng.uniform(0.1, 0.85, (60, 2))
    rays = (registration.directions(REAL, uv) + rng.normal(scale=0.0005, size=(60, 3))) * 2.0
    rays[:6] = registration.directions(REAL, rng.uniform(0.1, 0.85, (6, 2)))  # matched wrong
    keys = np.r_[np.arange(60), np.arange(5)]
    pairs = prints.Pairs(np.vstack([uv, uv[:5]]), np.vstack([rays, rays[:5]]), np.full(65, "o"))
    rows = prints.agreeing_rows(pairs, 8, keys)
    got = prints.agreeing(pairs, 8, keys)
    assert np.array_equal(got.uv, pairs.uv[rows]) and len(rows) >= 40
    assert rows.max() < 60 and not set(rows) & set(range(6))  # once a detail, the wrong ones out
    assert np.allclose(
        got.rays, pairs.rays[rows] / np.linalg.norm(pairs.rays[rows], axis=1)[:, None]
    )
    assert prints.agreeing_rows(pairs[np.arange(7)], 8) is None


def _some(n: int, source: str) -> prints.Pairs:
    uv = _grid(5)[:n]
    return prints.Pairs(uv, registration.directions(REAL, uv), np.full(n, source))


def test_direct_pairs_are_lomag_s_where_enough_agree_else_the_larger():
    lomag, disk = _some(prints.OWN_LEAST, "own_new"), _some(20, "own_new")
    assert prints.direct(lomag, disk) is lomag
    fewer = lomag[np.arange(prints.OWN_LEAST - 1)]
    assert prints.direct(fewer, disk) is disk
    assert prints.direct(fewer, disk[np.arange(prints.OWN_LEAST - 1)]) is fewer  # a tie
    assert prints.direct(None, disk) is disk and prints.direct(None, None) is None


def test_points_at_a_copy_are_its_own_first_then_its_home_s_carried_old_then_new():
    turn = match.camera_axes(12.0, 2.0, 1.0)  # from the home's directions to the copy's
    a = np.random.default_rng(4).normal(size=(40000, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    centre = registration.directions(REAL, np.array([[0.5, 0.5]]))[0]
    a = a[a @ centre > np.cos(np.radians(50))]  # around the print
    today = prints.TodayPairs(a, a @ turn.T)
    uv = _grid(6)
    rays = registration.directions(REAL, uv)
    home = prints.points_at(
        prints.Pairs(uv[:20], rays[:20], np.full(20, "own_old")),
        prints.Pairs(uv[20:], rays[20:], np.full(16, "own_new")),
    )
    there = prints.Pairs(uv[30:] + 0.001, rays[30:] @ turn.T, np.full(6, "own_new"))
    got = prints.points_at(None, there, home, today)
    assert (
        got.source.tolist()
        == ["own_new"] * 6 + ["carried_old_home"] * 20 + ["carried_new_home"] * 10
    )
    assert _deg(got.rays[6:], rays[:30] @ turn.T).max() < 0.05
    assert prints.points_at(None, there, home, None).source.tolist() == ["own_new"] * 6
    assert len(prints.points_at(None, None)) == 0


def test_a_plate_cut_to_nothing_is_none():
    cut = prints.plate_cut(_scan(0), None, None, {"left": 400, "right": 300})  # 700 px of 600

    assert cut.plate is None and cut.mirrored().plate is None


def test_what_of_a_photo_is_drawn_is_its_prints_cut_else_the_walk_s_framing():
    kept = {"plate": [0.1, 0.2, 0.7, 0.9], "label": None}
    framed = ((0.0, 0.05, 1.0, 0.95), (0.6, 0.8, 0.9, 0.95))

    assert prints.Cut.drawn(kept, framed) == prints.Cut((0.1, 0.2, 0.7, 0.9), None)
    assert prints.Cut.drawn(None, framed) == prints.Cut(*framed)
    assert prints.Cut.drawn(None, (None, None)) == prints.Cut(None, None)  # the whole photo
    assert prints.Cut.drawn(kept, framed, flipped=True) == prints.Cut((0.3, 0.2, 0.9, 0.9), None)
