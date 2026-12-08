from dataclasses import replace

import pytest

from flaneur import register
from flaneur.panoramax import Picture

HERE = Picture("p1", 2.347, 48.853, 90.0, True, "2025-05-01", "", "https://x/p1.jpg")
THERE = Picture("p2", 2.348, 48.853, 10.0, True, "2025-05-01", "", "https://x/p2.jpg")


def test_a_panorama_with_a_fix_is_moved_and_turned_by_it_the_others_left_as_they_are():
    moved, left = register.applied([HERE, THERE], {"p1": (3.0, -2.0, -12.0)})

    assert (moved.point.x, moved.point.y) == pytest.approx(
        (HERE.point.x + 3, HERE.point.y - 2), abs=0.01
    )
    assert moved.azimuth == pytest.approx(78)
    assert left == THERE


def test_a_result_holds_only_for_the_pose_the_panorama_was_recorded_with():
    entry = {"recorded": register.recorded(HERE.point.x, HERE.point.y, HERE.azimuth)}

    assert register.still(entry, HERE)
    assert not register.still(entry, replace(HERE, azimuth=120.0))  # harvested again since
    assert not register.still(None, HERE)
