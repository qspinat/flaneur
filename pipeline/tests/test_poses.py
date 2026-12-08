"""Today's panoramas set right on the map against two surveys (BD TOPO, LiDAR HD)."""

import json

import numpy as np
import pytest

from flaneur import match, poses

ORIGIN = np.array([1000.0, 2000.0])
# a crossroads: two facades along the street, one across it ahead, one behind (on the plan, metres)
FACADES = np.array(
    [
        [[995.0, 1970.0], [995.0, 2030.0]],
        [[1005.0, 1970.0], [1005.0, 2030.0]],
        [[980.0, 2025.0], [995.0, 2025.0]],
        [[1005.0, 1985.0], [1020.0, 1985.0]],
    ]
)


def _details(count: int = 3000, seed: int = 0) -> np.ndarray:
    """Points on the facades (as a panorama standing at ORIGIN sees them, if placed right)."""
    rng = np.random.default_rng(seed)
    k = rng.integers(len(FACADES), size=count)
    t = rng.uniform(0, 1, count)[:, None]
    a, b = FACADES[k, 0], FACADES[k, 1]
    return a + t * (b - a) + rng.normal(0, 0.05, (count, 2))


def test_corrections_are_kept_and_read_back(tmp_path, keep_verdicts):
    path = tmp_path / "poses.json"
    kept = {
        "p1": poses.Verdict(
            poses.Correction(2.2, -3.3, 0.8),
            poses.Correction(2.0, -3.0, 1.0),
            900,
            (652000.0, 6861000.0, 12.5),
        ),
        "p2": poses.Verdict(None, poses.Correction(0.1, 0.0, 0.2), 40, (1.0, 2.0, 3.0)),
    }

    keep_verdicts(path, kept)

    assert poses.load(path) == kept
    assert poses.corrections(poses.load(path)) == {"p1": poses.Correction(2.2, -3.3, 0.8)}


def test_verdicts_kept_with_a_lidar_fit_of_their_own_still_read(tmp_path):
    path = tmp_path / "poses.json"
    row = {"correction": None, "bdtopo": [0.1, 0.0, 0.2], "lidar": [0.3, 0.1, 0.0], "details": 40}
    path.write_text(json.dumps({"p1": row}))

    found = poses.load(path)["p1"]

    assert found == poses.Verdict(None, poses.Correction(0.1, 0.0, 0.2), 40, None, "1")


def test_only_corrections_by_the_rule_of_now_are_to_apply():
    now = poses.Verdict(poses.Correction(2.0, 0.0, 0.0), None, 900)
    before = poses.Verdict(poses.Correction(3.0, 0.0, 0.0), None, 900, rule="1")

    assert poses.corrections({"p1": now, "p2": before}) == {"p1": poses.Correction(2.0, 0.0, 0.0)}


def test_verdicts_judged_by_an_earlier_rule_are_judged_again(tmp_path):
    path = tmp_path / "poses.json"
    row = {"correction": None, "bdtopo": None, "details": 40, "placed": [1.0, 2.0, 3.0]}
    path.write_text(json.dumps({"p1": row}))
    placed = (1.0, 2.0, 3.0)

    assert not poses.still(poses.load(path)["p1"], placed)
    assert poses.still(poses.Verdict(None, None, 40, placed), placed)
    assert not poses.still(poses.Verdict(None, None, 40, placed), (1.0, 2.0, 4.0))


class _Answer:
    def __init__(self, content, kind="image/x-bil;bits=32"):
        self.content, self.headers = content, {"content-type": kind}

    def raise_for_status(self):
        pass


class _Client:
    def __init__(self, answer):
        self.answer = answer

    def get(self, url, timeout):
        return self.answer


def test_lidar_cells_without_data_are_unknown_and_a_wrong_answer_is_refused(tmp_path):
    n = int(2 * poses.HALF_M / poses.CELL_M)
    heights = np.full((n, n), 35.0, "<f4")
    heights[0, :10] = -99999.0  # no data there
    found, _, _ = poses.surface(1000.0, 2000.0, tmp_path, _Client(_Answer(heights.tobytes())))

    assert np.isnan(found[0, :10]).all() and np.isfinite(found[1:]).all()
    with pytest.raises(ValueError):
        poses.surface(
            3000.0, 2000.0, tmp_path, _Client(_Answer(b"<ServiceException/>", "text/xml"))
        )
    assert not (tmp_path / "mns_3000_2000.npy").exists()


JUDGED = {"p": poses.Verdict(poses.Correction(2.0, -1.0, 4.0), None, 900, (1.0, 2.0, 30.0))}


@pytest.mark.parametrize(
    "where, applied, expected",
    [
        ((1.0, 2.0, 30.0), "all", {"p": (2.0, -1.0, -4.0)}),
        ((1.0, 2.5, 30.0), "all", {}),  # COLMAP moved it since it was judged
        ((1.0, 2.0, 30.0), "turns", {"p": (0.0, 0.0, -4.0)}),
        ((1.0, 2.0, 30.0), "none", {}),
    ],
)
def test_corrections_apply_where_they_were_judged_as_much_as_asked(where, applied, expected):
    assert poses.to_apply(JUDGED, {"p": where}, applied) == expected


def test_an_unknown_way_of_applying_is_refused():
    with pytest.raises(ValueError):
        poses.to_apply(JUDGED, {"p": (1.0, 2.0, 30.0)}, "turn")


def test_a_corrected_heading_turns_what_the_panorama_sees_as_the_correction_does():
    turned = {"p": poses.Verdict(poses.Correction(0.0, 0.0, 10.0), None, 900, (1.0, 2.0, 30.0))}
    _, _, heading = poses.to_apply(turned, {"p": (1.0, 2.0, 30.0)}, "all")["p"]

    ahead = match.camera_axes(30.0 + heading)[1][:2]

    expected = poses.moved(
        match.camera_axes(30.0)[1][None, :2], np.zeros(2), turned["p"].correction
    )
    assert ahead == pytest.approx(expected[0], abs=1e-9)


def test_turns_alone_are_applied_only_beyond_the_surveys_own_disagreement():
    small = {"p": poses.Verdict(poses.Correction(2.0, 0.5, 1.2), None, 900, (1.0, 2.0, 30.0))}

    assert poses.to_apply(small, {"p": (1.0, 2.0, 30.0)}, "turns") == {}
    assert poses.to_apply(small, {"p": (1.0, 2.0, 30.0)}, "all") == {"p": (2.0, 0.5, -1.2)}


def test_points_are_carried_as_their_panorama_moved_about_it():
    points = np.array([[100.0, 210.0]])  # 10 m north of the panorama

    moved = poses.carried(points, (100.0, 200.0, 0.0), (102.0, 200.0, 90.0))

    assert moved == pytest.approx(np.array([[112.0, 200.0]]))  # 2 m east, turned right: east


def test_a_pose_stands_only_where_it_was_recorded():
    assert poses.stands([1.0, 2.0, 30.0], (1.0, 2.0, 30.0))
    assert not poses.stands([1.0, 2.0, 30.0], (1.0, 2.0, 33.0))
    assert not poses.stands(None, (1.0, 2.0, 30.0))  # made before poses were kept
    assert not poses.stands([1.0, 2.0, 30.0], None)  # its panorama no longer at hand
    assert poses.stands(None, None)  # made while it was not at hand, and still not
