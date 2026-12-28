"""Volunteers' panoramas turned to agree with their neighbours, on built scenes."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from shapely.geometry import Point

from flaneur import agreement, depth, match, versions
from flaneur.gazetteer import to_degrees
from flaneur.panoramax import Picture


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _street() -> np.ndarray:
    """Details on two walls 8 m apart (x = ±4) along a street (north, y)."""
    return np.array(
        [[x, y, z] for x in (-4.0, 4.0) for y in np.arange(2.0, 40.0, 1.0) for z in (-1.0, 3.0)]
    )


def _pair(b: np.ndarray, rotvec_deg) -> tuple[np.ndarray, np.ndarray]:
    """A panorama at the origin and a neighbour at `b` whose orientation is off by a rotation:
    their rays to the street's details, as each records them."""
    street = _street()
    turn = Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix()
    return _unit(street), _unit(street - b) @ turn  # recorded = turn⁻¹ · true


def test_a_neighbour_s_turn_is_measured_from_their_pair():
    b = np.array([0.0, 6.0, 0.0])
    rays_a, rays_b = _pair(b, (0.4, -0.8, 1.5))

    r = agreement.measured(np.zeros(3), b, rays_a, rays_b)

    np.testing.assert_allclose(r, (0.4, -0.8, 1.5), atol=0.01)


def test_a_neighbour_too_near_says_nothing():
    b = np.array([0.0, depth.NEAR_M[0] - 0.5, 0.0])
    rays_a, rays_b = _pair(b, (0.4, -0.8, 1.5))

    assert agreement.measured(np.zeros(3), b, rays_a, rays_b) is None


def test_a_pair_set_right_by_a_large_turn_says_nothing():
    b = np.array([0.0, 6.0, 0.0])
    rays_a, rays_b = _pair(b, (0.0, 0.0, agreement.MOST_TURNED_DEG + 2.0))

    assert agreement.measured(np.zeros(3), b, rays_a, rays_b) is None


def _graph(outlier: bool = False):
    """Eight panoramas, two of the survey (right as they stand), all linked; each link says
    how far the second turns against the first (a little noise; one link, `outlier`, wildly
    wrong); and the turn that sets each right."""
    rng = np.random.default_rng(0)
    ids = [f"p{k}" for k in range(8)]
    truth = {i: rng.normal(0.0, 1.0, 3) for i in ids}
    held = {"p0", "p1"}
    truth.update({i: np.zeros(3) for i in held})
    links = [
        (i, j, truth[j] - truth[i] + rng.normal(0.0, 0.05, 3))
        for n, i in enumerate(ids)
        for j in ids[n + 1 :]
    ]
    if outlier:
        i, j, r = links[5]
        links[5] = (i, j, r + [20.0, -15.0, 10.0])
    return links, held, truth


def test_each_volunteer_takes_the_turn_its_links_agree_on():
    links, held, truth = _graph()

    found = agreement.averaged(links, held)

    assert found.keys() == truth.keys() - held  # the survey's held where they stand
    for i, c in found.items():
        np.testing.assert_allclose(c, truth[i], atol=0.1)


def test_one_link_wildly_wrong_does_not_drag_the_others():
    links, held, truth = _graph(outlier=True)

    found = agreement.averaged(links, held)

    for i, c in found.items():  # its pull bounded (SCALE_DEG): a plain average moves them 4°
        np.testing.assert_allclose(c, truth[i], atol=0.25)


def test_no_link_turns_nothing():
    assert agreement.averaged([], {"p0"}) == {}


def test_a_camera_s_angles_are_read_back_from_its_axes():
    rng = np.random.default_rng(0)
    angles = np.column_stack(
        [rng.uniform(0, 360, 200), rng.uniform(-15, 15, 200), rng.uniform(-15, 15, 200)]
    )

    found = np.array([agreement.camera_angles(match.camera_axes(*a)) for a in angles])

    np.testing.assert_allclose(found, angles, atol=1e-9)


def _picture(id="v", east=0.0, azimuth=40.0, pitch=2.0, roll=-3.0) -> Picture:
    """A panorama `east` metres from a spot in Paris, facing and leaning so."""
    where = to_degrees(Point(652000.0 + east, 6862000.0))
    return Picture(
        id, where.x, where.y, azimuth, True, "2024-01-01", "", "", roll=roll, pitch=pitch
    )


def test_a_panorama_turned_faces_and_leans_as_its_axes_turned():
    p, rotvec = _picture(), np.array([0.7, -1.2, 2.5])

    turned = agreement.corrected(p, rotvec)

    expected = match.camera_axes(p.azimuth, p.pitch, p.roll) @ (
        Rotation.from_rotvec(np.radians(rotvec)).as_matrix().T
    )
    np.testing.assert_allclose(
        match.camera_axes(turned.azimuth, turned.pitch, turned.roll), expected, atol=1e-12
    )
    assert (turned.lon, turned.lat) == (p.lon, p.lat)


TURN = (0.0, 0.0, 1.0)


def _kept(p: Picture, *held: Picture) -> agreement.Agreement:
    """`p`'s correction, solved with `held` (the survey's) in the graph, as they stand."""
    stood = {q.id: agreement.stance(q) for q in (p, *held)}
    return agreement.Agreement(versions.AGREEMENT, {p.id: TURN}, stood)


def test_a_correction_turns_its_panorama():
    p = _picture()

    assert agreement.applied([p], _kept(p), "all") == [agreement.corrected(p, np.array(TURN))]


def test_a_correction_turns_no_other_panorama():
    p, other = _picture(), _picture(id="w")

    assert agreement.applied([other], _kept(p), "all") == [other]


def test_corrections_not_applied_turn_nothing():
    p = _picture()

    assert agreement.applied([p], _kept(p), "none") == [p]


def test_corrections_applied_otherwise_than_all_or_none_are_refused():
    p = _picture()

    with pytest.raises(ValueError, match="turns"):
        agreement.applied([p], _kept(p), "turns")


def test_corrections_hold_while_every_panorama_solved_with_stands_as_it_did():
    p, s = _picture(), _picture("s", east=5.0)

    assert agreement.holds(_kept(p, s), [p, s])


def test_corrections_go_stale_once_a_panorama_is_levelled_otherwise():
    p = _picture()

    assert not agreement.holds(_kept(p), [replace(p, roll=p.roll - 0.05)])


def test_corrections_go_stale_once_a_panorama_has_moved():
    p = _picture()

    assert not agreement.holds(_kept(p), [_picture(east=0.5)])  # its pairs are other


def test_corrections_go_stale_once_a_neighbour_solved_with_has_moved():
    p, s = _picture(), _picture("s", east=5.0)  # s held, its own turn none

    assert not agreement.holds(_kept(p, s), [p, _picture("s", east=5.5)])


def test_a_panorama_no_longer_known_is_not_judged():
    p, s = _picture(), _picture("s", east=5.0)

    assert agreement.holds(_kept(p, s), [p])


def test_corrections_go_stale_once_their_version_is_raised(monkeypatch):
    p = _picture()
    kept = _kept(p)

    monkeypatch.setattr(agreement.versions, "AGREEMENT", "raised")

    assert not agreement.holds(kept, [p])


def test_corrections_are_read_as_they_were_kept(tmp_path):
    path = tmp_path / "agreed.json"
    kept = _kept(_picture(), _picture("s", east=5.0))

    agreement.save(path, kept)

    assert agreement.load(path) == kept


def test_no_corrections_kept_reads_none(tmp_path):
    assert agreement.load(tmp_path / "none.json") is None


def test_corrections_kept_otherwise_are_not_taken_for_an_agreement(tmp_path):
    path = tmp_path / "agreed.json"
    path.write_text('{"setup": "1", "panoramas": {"v": {"rotation": [0, 0, 1]}}}')

    with pytest.raises(ValueError):
        agreement.load(path)


def test_a_turn_not_three_finite_angles_is_not_kept(tmp_path):
    with pytest.raises(ValueError):
        agreement.save(
            tmp_path / "agreed.json", agreement.Agreement("1", {"v": (np.nan, 0, 0)}, {})
        )

    assert not (tmp_path / "agreed.json").exists()


@pytest.mark.parametrize(
    "turn",
    [
        "abc",
        "123",
        ["1", "2", "3"],
        [True, False, True],
        [0.1, 0.2],
        [0.1, "x", 0.3],
        [float("nan"), 0, 0],
        [10**400, 0, 0],
    ],
)
def test_corrections_with_a_turn_not_three_angles_are_not_taken_for_an_agreement(tmp_path, turn):
    path = tmp_path / "agreed.json"
    path.write_text(json.dumps({"setup": "1", "turns": {"v": turn}, "stood": {}}))

    with pytest.raises(ValueError):
        agreement.load(path)


def test_corrections_applied_otherwise_than_all_or_none_are_refused_on_import():
    source = Path(agreement.__file__).read_text()
    mistyped = source.replace('APPLIED: poses.Applied = "all"', 'APPLIED: poses.Applied = "turns"')

    with pytest.raises(ValueError, match="turns"):
        exec(compile(mistyped, agreement.__file__, "exec"), {"__name__": "mistyped"})


def test_each_walk_link_with_a_pair_made_is_measured_once():
    pictures = [_picture("s"), _picture("v", east=5.0), _picture("w", east=-5.0)]
    spheres = [
        match.Panorama(p.id, p.point.x, p.point.y, 0.0, p.azimuth, Path(f"{p.id}.jpg"))
        for p in pictures
    ]
    read = []

    def made(home: match.Panorama, other: match.Panorama) -> bool:
        return {home.id, other.id} == {"s", "v"}  # s and w linked too, never matched

    def rays(home: match.Panorama, other: match.Panorama) -> tuple[np.ndarray, np.ndarray]:
        read.append((home.id, other.id))
        return _pair(np.array([other.x - home.x, other.y - home.y, 0.0]), (0.2, 0.4, -0.6))

    found = agreement.links(pictures, spheres, made, rays, held=set())

    assert read == [("s", "v")]
    [(i, j, r)] = found
    assert (i, j) == ("s", "v")
    np.testing.assert_allclose(r, (0.2, 0.4, -0.6), atol=0.01)
