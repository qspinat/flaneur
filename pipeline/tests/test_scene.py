import numpy as np
import pytest
from shapely.geometry import Point, box

from flaneur import scene


def feature(x: float, y: float, ground: float) -> dict:
    """A 10 m square BD TOPO building at (x, y) Lambert-93."""
    return {
        "geometry": box(x, y, x + 10, y + 10).__geo_interface__,
        "properties": {"hauteur": 18.0, "altitude_minimale_sol": ground, "date_d_apparition": None},
    }


def test_ground_follows_the_buildings_bases():
    features = [feature(0, 0, 30.0), feature(100, 0, 40.0)]

    ground = scene.Ground.from_buildings(features, area=box(0, 0, 110, 10), step=5)

    assert ground.at(Point(5, 5)) == pytest.approx(30, abs=0.5)
    assert ground.at(Point(105, 5)) == pytest.approx(40, abs=0.5)
    assert 30 < ground.at(Point(55, 5)) < 40


def test_buildings_stand_on_their_ground_relative_to_the_origin():
    features = [feature(0, 0, 30.0), feature(100, 0, 40.0)]
    ground = scene.Ground.from_buildings(features, area=box(0, 0, 110, 10), step=5)

    found = scene.buildings_of(features, origin=(50, 0, 35.0))

    assert found[1]["base"] == pytest.approx(5.0)
    assert found[1]["height"] == 18.0
    assert min(x for x, _ in found[1]["footprint"]) == pytest.approx(50)
    assert np.isfinite(ground.heights).all()


def test_the_ground_comes_out_the_same_in_batches(monkeypatch):
    features = [feature(x, y, 30.0 + x / 10) for x in range(0, 200, 20) for y in range(0, 100, 25)]
    area = box(0, 0, 210, 110)
    whole = scene.Ground.from_buildings(features, area, step=5).heights

    monkeypatch.setattr("flaneur.scene.MOST_PAIRS", 50)  # a few grid nodes at a time

    np.testing.assert_allclose(scene.Ground.from_buildings(features, area, step=5).heights, whole)


def test_an_area_added_leaves_the_cameras_heights_where_the_smaller_stood():
    from flaneur import cli

    def heights(area):  # as fetched: the buildings of each area's own box
        corners = [(x, y) for x in range(0, 700, 25) for y in range(0, 600, 25)]
        inside = [(x, y) for x, y in corners if area.contains(Point(x, y))]
        return cli._heights([feature(x, y, 30 + x / 50 + y / 90) for x, y in inside], area)

    small, wide = heights(box(203.3, 101.7, 497, 398)), heights(box(37.9, 12.2, 671, 588))
    well_inside = [(320.0, 210.0), (350.5, 251.2), (390.0, 290.0)]

    np.testing.assert_allclose(
        [small(x, y) for x, y in well_inside], [wide(x, y) for x, y in well_inside]
    )
