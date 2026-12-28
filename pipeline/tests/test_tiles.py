import json

import pytest

from flaneur import tiles

HERE, EAST = (2.3421, 48.8501), (2.3421 + tiles.CELL_LON, 48.8501)


def _photo(id: str, at: tuple[float, float], ways: int = 0, **more) -> dict:
    links = {d: {"id": "x"} if n < ways else None for n, d in enumerate(tiles.DIRECTIONS)}
    return {
        "id": id, "lon": at[0], "lat": at[1], "heading": 90.0, "years": [1900, 1905],
        "links": links, "today": None, "images": {"960": f"{id}.webp"}, **more,
    }  # fmt: skip


def _panorama(id: str, at: tuple[float, float], links: list, credit: int = 0) -> dict:
    return {"id": id, "lon": at[0], "lat": at[1], "credit": credit, "links": links}


@pytest.fixture
def scene() -> dict:
    return {
        "credits": ["Ville", "Bénévole"],
        "panoramas": [
            _panorama("a", HERE, [[1, 90.0, 5.0], [2, 0.0, 6.0]], 1),
            _panorama("b", EAST, [[0, 270.0, 5.0]]),
            _panorama("c", HERE, [[0, 180.0, 6.0]]),
        ],
        "photos": [{"id": "p", "shown": [{"panorama": "b"}, {"panorama": "a"}]}],
    }


def test_each_panorama_is_in_its_cell_its_links_leading_to_the_same_ones(scene):
    cells = tiles.of_scene(scene, [])

    here, east = tiles.cell(*HERE), tiles.cell(*EAST)
    led = {
        p["id"]: [
            (cells[link[3] if len(link) > 3 else c]["panoramas"][link[0]]["id"], *link[1:3])
            for link in p["links"]
        ]
        for c in cells
        for p in cells[c]["panoramas"]
    }
    assert {c: [p["id"] for p in cells[c]["panoramas"]] for c in cells} == {
        here: ["a", "c"],
        east: ["b"],
    }
    assert led == {"a": [("b", 90.0, 5.0), ("c", 0.0, 6.0)], "b": [("a", 270.0, 5.0)], "c": [
        ("a", 180.0, 6.0)
    ]}  # fmt: skip
    credits = {
        p["id"]: cells[c]["credits"][p["credit"]] for c in cells for p in cells[c]["panoramas"]
    }
    assert credits == {"a": "Bénévole", "b": "Ville", "c": "Ville"}


def test_a_photo_in_3d_is_in_the_cell_of_its_home_and_the_index_says_which(scene):
    photos = [_photo("p", HERE), _photo("q", HERE, ways=2)]

    cells, index = tiles.of_scene(scene, photos), tiles.index_of(photos, scene)

    east = tiles.cell(*EAST)
    assert [p["id"] for p in cells[east]["photos"]] == ["p"]
    assert cells[east]["photos"][0]["images"] == {"960": "p.webp"}
    assert index["photos"] == [
        ["p", *HERE, 90.0, 1900, 1905, east],
        ["q", *HERE, 90.0, 1900, 1905, None],
    ]
    assert index["start"] == "q"


def test_the_cells_of_a_place_left_are_removed_and_the_version_follows_their_content(
    scene, tmp_path
):
    tiles.write({"photos": [_photo("p", HERE), _photo("q", EAST)]}, scene, tmp_path)
    before = json.loads((tmp_path / "index.json").read_text())["version"]
    tiles.write({"photos": [_photo("p", HERE)]}, scene, tmp_path)
    after = json.loads((tmp_path / "index.json").read_text())["version"]
    tiles.write({"photos": [_photo("p", HERE)]}, scene, tmp_path)

    assert [f.stem for f in (tmp_path / "walk").glob("*.json")] == [tiles.cell(*HERE)]
    assert before != after == json.loads((tmp_path / "index.json").read_text())["version"]
    assert {json.loads(f.read_text())["version"] for f in tmp_path.glob("*/*.json")} == {after}
