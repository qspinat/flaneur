"""The 3D walk's scene: today's panoramas, and the photos placed in them."""

from dataclasses import replace

from flaneur import scene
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
        **kw,
    }


CUT = {"plate": [0.05, 0.04, 0.95, 0.9], "label": [0.7, 0.8, 0.95, 0.9]}  # as tirages cut it


def _build(shown, prints=None):
    """The scene of the photos `shown`, with their prints (`prints`: by photo, by panorama),
    each photo's cut to CUT."""
    pictures = [_picture("p1", 2.3466), _picture("p2", 2.3467), _picture("p3", 2.3500)]
    walk = [_photo("pm:1"), replace(_photo("pm:2"), plate=(0.02, 0.03, 0.98, 0.9))]
    kept = {k: {**CUT, "panoramas": v} for k, v in (prints or {}).items()}
    return scene.build3d(pictures, shown, kept, walk)


def _print(panorama: str, metres: float, fitted: bool = True) -> dict:
    """A print as `flaneur tirages` keeps it (prints.json), in `panorama`."""
    m = [0.9, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    return {
        "registration": {**REG, "panorama": panorama, "m": m} if fitted else None,
        "metres": metres,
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


def test_a_photo_with_prints_is_drawn_cut_as_they_were_fitted_one_without_as_the_walk_frames_it():
    built, _ = _build({"pm:1": _row(), "pm:2": _row()}, {"pm:1": {"p1": _print("p1", 0.0)}})

    cut, framed = built["photos"]
    assert (cut["plate"], cut["label"]) == (CUT["plate"], CUT["label"])
    assert (framed["plate"], framed["label"]) == ([0.02, 0.03, 0.98, 0.9], None)  # the walk's


def test_a_photo_placed_by_hand_is_shown_at_home_as_placed_whatever_its_print():
    built, _ = _build(
        {"pm:1": _row(source="page")}, {"pm:1": {"p1": _print("p1", 0.0), "p2": _print("p2", 7.4)}}
    )

    home, copy = built["photos"][0]["shown"]
    assert home["registration"] == REG and copy["panorama"] == "p2"


def test_a_photo_placed_by_a_print_said_yes_to_is_shown_at_home_as_said_yes_to():
    built, _ = _build(
        {"pm:1": _row(source="print")}, {"pm:1": {"p1": _print("p1", 0.0), "p2": _print("p2", 7.4)}}
    )

    home, copy = built["photos"][0]["shown"]
    assert home["registration"] == REG and copy["panorama"] == "p2"


def test_a_photo_says_whether_its_photographer_s_place_is_only_approached():
    walk = replace(_photo("pm:1"), pin_approx=True)
    pictures = [_picture("p1", 2.3466)]

    built, _ = scene.build3d(pictures, {"pm:1": _row(source="print")}, {}, [walk])

    assert built["photos"][0]["pin_approx"] is True
