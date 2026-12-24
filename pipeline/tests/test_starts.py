import numpy as np
from shapely.geometry import Point, box

from flaneur import starts


def _facing(like: int, size: int = 4) -> np.ndarray:
    """A panorama's descriptors, like the photo (first axis) only at heading number `like`."""
    views = np.zeros((len(starts.HEADINGS), size), np.float16)
    views[:, 1] = 1
    views[like] = [1, 0, 0, 0]
    return views


def test_the_start_is_the_panorama_most_like_the_photo_and_the_way_it_looks_there():
    photo = np.array([0.8, 0.0, 0.6, 0.0], np.float32)
    unlike = np.tile(np.array([0, 1, 0, 0], np.float16), (len(starts.HEADINGS), 1))

    start = starts.most_alike(photo, [unlike, _facing(6), unlike])

    assert (start.panorama, start.heading) == (1, 270)
    assert abs(start.likeness - 0.8) < 1e-3


def test_no_panorama_there_no_start():
    assert starts.most_alike(np.ones(4, np.float32), []) is None


def test_a_photo_is_looked_for_around_its_point_else_along_its_street():
    street = box(0, 0, 500, 10)
    xs, ys = np.array([250.0, 0.0, 480.0, 250.0]), np.array([5.0, 0.0, 45.0, 300.0])

    around = starts.inside(starts.searched(Point(250, 5), street), xs, ys)
    along = starts.inside(starts.searched(None, street), xs, ys)

    assert around.tolist() == [0]
    assert along.tolist() == [0, 1, 2]
    assert starts.searched(None, None) is None
