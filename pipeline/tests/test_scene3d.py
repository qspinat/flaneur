"""The 3D walk's scene: today's panoramas, and the photos placed in them."""

from pathlib import Path

from flaneur import facades, scene
from flaneur.export import WalkPhoto
from flaneur.panoramax import Picture

REG = {
    "panorama": "p1",
    "m": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    "view": {"heading": 30.0, "pitch": 5.0, "fov": 75.0},
}


def _picture(n: str, lon: float) -> Picture:
    return Picture(
        n,
        lon,
        48.852,
        120.0,
        True,
        "2024-05-01",
        "t",
        f"https://pano/{n}.jpg",
        producer="Jean Dupont",
        roll=2.0,
        pitch=-1.0,
    )


def _photo(n: str) -> WalkPhoto:
    return WalkPhoto(
        n,
        "Rue",
        None,
        [1900, 1900],
        "Eugène Atget",
        "Paris Musées, CC0",
        None,
        2.3466,
        48.852,
        40.0,
        ("Rue", "Galande"),
        5,
        "u",
        None,
    )


def _row(**kw):
    placed = {"registration": REG, "inputs": "now", "flipped": False, "status": "checked"}
    return {
        **placed,
        "unchecked_area": False,
        "proposed_marks": False,
        "unsure_sources": False,
        "standing": None,
        **kw,
    }


def _build(shown, prints=None):
    pictures = [_picture("p1", 2.3466), _picture("p2", 2.3467), _picture("p3", 2.3500)]
    walk = [_photo("pm:1"), _photo("pm:2")]
    return scene.build3d(pictures, shown, prints or {}, walk)


def _print(panorama: str, metres: float, fitted: bool = True) -> dict:
    """A print as `flaneur tirages` keeps it (prints.json), in `panorama`."""
    m = [0.9, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    return {
        "registration": {**REG, "panorama": panorama, "m": m} if fitted else None,
        "home": metres == 0,
        "metres": metres,
        "points": 40,
        "sources": {"own_new": 40},
    }


def test_a_photo_is_shown_by_its_prints_at_home_then_on_its_copies_nearest_first():
    prints = {"pm:1": {"p1": _print("p1", 0.0), "p3": _print("p3", 30.2), "p2": _print("p2", 7.4)}}

    built, copied = _build({"pm:1": _row()}, prints)

    assert [p["id"] for p in built["photos"]] == ["pm:1"]
    assert built["photos"][0]["shown"] == [
        {"panorama": q, "registration": prints["pm:1"][q]["registration"], "strength": 1.0}
        | {"metres": metres}
        for q, metres in (("p1", 0.0), ("p2", 7.4), ("p3", 30.2))
    ]
    assert copied == {"p1", "p2", "p3"}


def test_a_photo_without_a_print_holding_is_shown_at_home_by_its_registration_alone():
    built, _ = _build({"pm:1": _row()})

    assert built["photos"][0]["shown"] == [
        {"panorama": "p1", "registration": REG, "strength": 1.0, "metres": 0.0}
    ]


def test_no_print_fitted_leaves_a_copy_out_and_the_home_by_its_registration():
    prints = {"pm:1": {"p1": _print("p1", 0.0, fitted=False), "p2": _print("p2", 7.4, False)}}

    built, copied = _build({"pm:1": _row()}, prints)

    assert built["photos"][0]["shown"] == [
        {"panorama": "p1", "registration": REG, "strength": 1.0, "metres": 0.0}
    ]
    assert copied == {"p1"}


def test_the_scene_lays_no_photo_on_walls_any_more():
    standing = {"position": [1.0, 0.5, 0.2], "focal": 700.0}  # as kept before the prints

    built, _ = _build({"pm:1": _row(standing=standing)}, {"pm:1": {"p1": _print("p1", 0.0)}})

    assert "standing" not in built["photos"][0]["shown"][0]
    assert not any({"walls", "ground"} & set(p) for p in built["panoramas"])


def test_panoramas_holding_a_photo_are_copied_others_are_not():
    built, copied = _build({"pm:1": _row()})

    images = {p["id"]: p["image"] for p in built["panoramas"]}
    assert copied == {"p1"}
    assert images == {
        "p1": "panoramas/p1.jpg",
        "p2": "https://pano/p2.jpg",
        "p3": "https://pano/p3.jpg",
    }


def test_panoramas_come_with_what_levels_them_their_credit_and_the_next_ones_by_index():
    built, _ = _build({})

    p1, p2 = built["panoramas"][:2]
    assert (p1["azimuth"], p1["roll"], p1["pitch"]) == (120.0, 2.0, -1.0)
    assert "Jean Dupont" in built["credits"][p1["credit"]]
    assert [link[0] for link in p1["links"]] == [1]  # p2, 7 m east; p3 is 250 m away
    assert [link[0] for link in p2["links"]] == [0]


def test_a_flipped_photo_is_shown_flipped_and_its_credit_says_so():
    built, _ = _build({"pm:1": _row(flipped=True)})

    photo = built["photos"][0]
    assert photo["flipped"] is True and "image retournée" in photo["credit"]


def test_a_photo_on_a_panorama_no_longer_there_is_left_out_and_a_copy_too():
    gone = {**REG, "panorama": "gone"}
    prints = {"pm:1": {"p1": _print("p1", 0.0), "gone": _print("gone", 5.0)}}

    built, copied = _build({"pm:1": _row(), "pm:2": _row(registration=gone)}, prints)

    assert [p["id"] for p in built["photos"]] == ["pm:1"]
    assert [w["panorama"] for w in built["photos"][0]["shown"]] == ["p1"] and copied == {"p1"}


def test_a_photo_says_how_sure_its_placement_is():
    row = _row(status="automatic", unchecked_area=True, proposed_marks=False, unsure_sources=True)

    built, _ = _build({"pm:1": row})

    photo = built["photos"][0]
    assert (
        photo["status"],
        photo["unchecked_area"],
        photo["proposed_marks"],
        photo["unsure_sources"],
    ) == ("automatic", True, False, True)


def _scene_of(*walls):
    return facades.Scene(
        "p1",
        (0.0, 0.0, 0.0),
        -2.5,
        tuple(facades.Wall(a, b, 10.0, "fitted") for a, b in walls),
        (),
        8,
    )


def test_walls_fitted_apart_meet_at_their_corner_in_the_walk():
    corner = _scene_of(((-10.0, 5.0), (-1.0, 5.0)), ((0.0, 6.0), (0.0, 20.0)))  # 1 m short of it

    shown = scene.walls_shown(corner)

    assert shown == [[-10.0, 5.0, 0.0, 5.0, 10.0], [0.0, 5.0, 0.0, 20.0, 10.0]]


def test_walls_with_a_street_between_stay_apart():
    across = _scene_of(((-10.0, 5.0), (-3.0, 5.0)), ((3.0, 5.0), (10.0, 5.0)))  # a 6 m street

    assert scene.walls_shown(across) == [[-10.0, 5.0, -3.0, 5.0, 10.0], [3.0, 5.0, 10.0, 5.0, 10.0]]


def test_only_the_nearest_walls_go_to_the_walk():
    many = _scene_of(*(((-1.0, d), (1.0, d)) for d in range(200, 5, -3)))  # 3 m apart

    shown = scene.walls_shown(many)

    assert len(shown) == scene.MOST_WALLS
    assert max(w[1] for w in shown) == 8 + 3 * (scene.MOST_WALLS - 1)


def test_three_walls_ending_near_one_corner_all_meet_at_one_point():
    corner = _scene_of(
        ((-10.0, 5.0), (0.0, 5.0)), ((0.6, 5.4), (0.6, 20.0)), ((-0.4, 6.0), (-8.0, 14.0))
    )

    shown = scene.walls_shown(corner)

    assert shown[0][2:4] == shown[1][0:2] == shown[2][0:2]


def test_the_walk_draws_as_many_walls_as_the_scene_sends():
    photo = Path(__file__).parents[2] / "web" / "src" / "sphere" / "photo.ts"

    assert f"const MOST_WALLS = {scene.MOST_WALLS};" in photo.read_text()
