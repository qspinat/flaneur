import json

import pytest

from flaneur import tiles

HERE = {"lon": 2.3421, "lat": 48.8501}
EAST = {**HERE, "lon": HERE["lon"] + tiles.GRID[0]}


def _photo(id: str, at: dict, ways: int = 0, in_3d: bool = True) -> dict:
    links = {d: {"id": "x"} if n < ways else None for n, d in enumerate(("forward", "back"))}
    said = {"heading": 90.0, "years": [1900, 1905], "today": None}
    return {"id": id, **at, **said, "links": links, "in_3d": in_3d, "images": {"960": f"{id}.webp"}}


def _panorama(id: str, at: dict, links: list, credit: int = 0) -> dict:
    return {"id": id, **at, "credit": credit, "links": links}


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


def test_each_panorama_is_in_its_cell_with_its_credit_its_links_saying_where_they_lead(scene):
    here, east = tiles.cell(HERE), tiles.cell(EAST)

    cells = tiles.of_scene(scene, [])

    found = {
        c: {p["id"]: (p["links"], s["credits"][p["credit"]]) for p in s["panoramas"]}
        for c, s in cells.items()
    }
    assert found == {
        here: {
            "a": ([["b", 90.0, 5.0, east], ["c", 0.0, 6.0]], "Bénévole"),
            "c": ([["a", 180.0, 6.0]], "Ville"),
        },
        east: {"b": ([["a", 270.0, 5.0, here]], "Ville")},
    }


def test_a_photo_in_3d_is_in_the_cell_of_its_home_and_the_index_says_which(scene):
    photos = [_photo("p", HERE), _photo("q", HERE, ways=2)]

    cells = tiles.of_scene(scene, photos)
    index = tiles.index_of(photos, cells)

    east = tiles.cell(EAST)
    assert [(p["id"], p["images"]) for p in cells[east]["photos"]] == [("p", {"960": "p.webp"})]
    assert index["photos"] == [
        ["p", *HERE.values(), 90.0, 1900, 1905, east],
        ["q", *HERE.values(), 90.0, 1900, 1905, None],
    ]
    assert index["start"] == "q"


def test_a_photo_the_walk_no_longer_has_is_not_in_the_street(scene):
    cells = tiles.of_scene(scene, [_photo("q", HERE)])

    assert not any(s["photos"] for s in cells.values())


@pytest.mark.parametrize(
    ("marked", "in_scene", "home"),
    [(True, True, tiles.cell(EAST)), (True, False, None), (False, True, None)],
)
def test_a_photo_is_in_3d_when_the_walk_and_the_scene_both_say_so(
    scene, tmp_path, marked, in_scene, home
):
    if not in_scene:
        scene["photos"] = []

    tiles.write({"photos": [_photo("p", HERE, in_3d=marked)]}, scene, tmp_path)

    def read(pattern: str) -> list[dict]:
        return [json.loads(f.read_text()) for f in tmp_path.glob(pattern)]

    [index], [walk] = read("index.json"), read("walk/*.json")
    drawn = [p["id"] for s in read("scene/*.json") for p in s["photos"]]
    assert index["photos"][0][-1] == home
    assert walk["photos"][0]["in_3d"] == bool(home)
    assert drawn == (["p"] if home else [])


def test_a_cell_changed_is_another_file_the_others_the_same_those_left_removed(scene, tmp_path):
    def files() -> set[str]:
        index = json.loads((tmp_path / "index.json").read_text())
        named = {
            f"{f}/{c}.{h}.json" for f, cells in index["files"].items() for c, h in cells.items()
        }
        assert named == {str(p.relative_to(tmp_path)) for p in tmp_path.glob("*/*.json")}
        return named

    p, q = _photo("p", HERE), _photo("q", EAST)
    tiles.write({"photos": [p, q]}, scene, tmp_path)
    before = files()
    tiles.write({"photos": [p, q | {"heading": 180.0}]}, scene, tmp_path)
    turned = files()
    tiles.write({"photos": [p]}, scene, tmp_path)

    east = f"walk/{tiles.cell(EAST)}."
    assert {f.rsplit(".", 2)[0] + "." for f in before ^ turned} == {east}
    assert files() == {f for f in turned if not f.startswith(east)}
