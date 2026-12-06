"""Where the photographer stood: the panoramas offered and the marks drawn in them."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flaneur import match, stood
from flaneur.blocks import Blocks


def _panorama(x=0.0, y=0.0, z=2.5, azimuth=0.0, pitch=0.0, roll=0.0, name="p"):
    return match.Panorama(name, x, y, z, azimuth, Path(f"{name}.jpg"), roll, pitch)


def _camera(x=0.0, y=10.0, heading=0.0, above_street=1.6):
    return SimpleNamespace(x=x, y=y, heading=heading, above_street=above_street)


def _flat(xs, ys):
    return np.zeros(len(xs))


def test_a_point_s_angles_are_where_the_panorama_s_picture_shows_it():
    level = _panorama(azimuth=30.0)
    ahead = [10 * np.sin(np.radians(30)), 10 * np.cos(np.radians(30)), 2.5]
    right_below = [np.sin(np.radians(120)), np.cos(np.radians(120)), 1.5]  # 1 m off, 1 m down
    tilted = _panorama(azimuth=200.0, pitch=-6.0, roll=4.0)
    point = np.array([[3.0, -7.0, 0.4]])

    (yaw, pitch), (yaw2, pitch2) = stood.angles(level, np.array([ahead, right_below]))
    tilted_yaw, tilted_pitch = stood.angles(tilted, point)[0]

    assert (yaw, pitch) == pytest.approx((0, 0), abs=1e-9)
    assert (yaw2, pitch2) == pytest.approx((np.pi / 2, -np.pi / 4))
    # the pixel match samples in a picture 2000 × 1000: the marks sit on the picture as it is
    direction = (point - [tilted.x, tilted.y, tilted.z]) / np.linalg.norm(
        point - [tilted.x, tilted.y, tilted.z]
    )
    u, v = match._in_panorama(direction, tilted.axes, (1000, 2000))
    assert ((0.5 + tilted_yaw / (2 * np.pi)) % 1) * 2000 - 0.5 == pytest.approx(u[0])
    assert (0.5 - tilted_pitch / np.pi) * 1000 - 0.5 == pytest.approx(v[0])


def test_the_ring_is_centred_under_the_stick_and_the_stick_rises_to_the_eye():
    marks = stood.marks(_panorama(), _camera(x=2.0, y=8.0, above_street=2.3), 0.0, _flat)

    foot, eye = marks["stick"]
    ring_yaws = [yaw for yaw, _ in marks["ring"]]
    ring_pitches = [pitch for _, pitch in marks["ring"]]
    assert foot[0] == pytest.approx((min(ring_yaws) + max(ring_yaws)) / 2, abs=1e-4)
    assert min(ring_pitches) < foot[1] < max(ring_pitches)
    assert eye[0] == pytest.approx(foot[0]) and eye[1] > foot[1]
    assert len(marks["ticks"]) == 2  # at 1 m and 2 m above the street
    assert marks["arrow"][0] == eye  # the arrow leaves from the eye
    assert stood.marks(_panorama(), _camera(above_street=0.8), 0.0, _flat)["ticks"] == []


def _seen(name, away, down, behind=False):
    return stood.Seen(_panorama(name=name), away, down, behind)


def test_the_panoramas_offered_see_the_foot_in_the_band_those_behind_the_camera_first():
    asked = []

    def walled(p):
        asked.append(p.id)
        return p.id == "walled"  # a wall before the foot

    offered = stood.offered(
        [
            _seen("near_flat", 3.0, 40.0),  # under the car's bonnet
            _seen("in_band", 5.0, 20.0),
            _seen("behind", 8.0, 15.0, behind=True),
            _seen("walled", 4.0, 20.0, behind=True),
            _seen("far", 30.0, 5.0),
        ],
        walled,
    )

    assert [s.panorama.id for s in offered] == ["behind", "in_band", "far", "near_flat"]
    assert asked == ["walled", "behind", "in_band", "far", "near_flat"]  # in the order offered


def test_walls_are_asked_for_only_until_enough_panoramas_are_offered():
    asked = []
    found = [_seen(f"p{k}", 5.0 + k, 20.0) for k in range(stood.MOST + 5)]

    offered = stood.offered(found, lambda p: asked.append(p.id) or False)

    assert len(offered) == len(asked) == stood.MOST


def test_a_panorama_seen_is_behind_the_camera_when_the_camera_looks_away_from_it():
    p = _panorama()  # 2.5 m above a flat street, 10 m south of the camera

    seen = stood.seen(p, _camera(heading=20.0), 0.0)

    assert seen.behind and not stood.seen(p, _camera(heading=180.0), 0.0).behind
    assert seen.away_m == pytest.approx(10.0)
    assert seen.down_deg == pytest.approx(14.04, abs=0.01)


def test_a_wall_between_the_panorama_and_the_foot_hides_it():
    wall = Blocks.of([([(-5.0, 5.0), (5.0, 5.0), (5.0, 6.0), (-5.0, 6.0)], 0.0, 10.0)])

    assert stood.walled(_panorama(), (0.0, 10.0, 0.0), wall)
    assert not stood.walled(_panorama(), (0.0, 3.0, 0.0), wall)  # the foot before the wall
