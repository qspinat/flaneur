"""The prints proposed for the photos not drawn in 3D (`flaneur propositions`): the panorama where
most of a photo's details agree, as the measure counted them, and the print fitted there."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_tirages import PHOTO, SIZE, _deg, _image, _registration, _row, _sphere, _uv, _views
from test_tirages import _world as _tirages_world

from flaneur import chain, cli, match, paths, print_proposals, prints, registration

SCENE = "s"
SHOWN_IN_3D = cli._shown_in_3d  # as it is, before a world fakes it


def _world(tmp_path, monkeypatch, spheres, shown=None):
    """The panoramas `spheres` (at hand, as levelled), the photo in the walk, its image
    exported, `shown` the photos drawn in 3D."""
    for name, value in {
        "_shown_in_3d": lambda answering=None: shown or {},
        "_lined_up": lambda pictures: [],
        "_panoramas": lambda pictures, heights: spheres,
        "_scenes_now": lambda: {PHOTO: SCENE},
    }.items():
        monkeypatch.setattr(cli, name, value)
    for m in cli.MATCHERS:
        kept = tmp_path / "data" / "raw" / f"photos_{m}"
        monkeypatch.setitem(cli.MATCHERS, m, cli.MATCHERS[m]._replace(photos=kept, views=kept))
    monkeypatch.setattr(cli.db, "connect", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli.panoramas, "load", lambda conn: [])
    _image()


def _observed(seen: dict) -> match.Observed:
    """The photo's details seen in panoramas (`seen`: {panorama: (registration, sphere, uv)}),
    their rays in the world, as match keeps them."""
    h, w = SIZE
    pixels, sources, directions = [], [], []
    for panorama, (r, sphere, uv) in seen.items():
        pixels.append(uv * [w, h])
        directions.append(registration.directions(r, uv) @ sphere.axes)  # own = axes @ world
        sources += [panorama] * len(uv)
    n = len(sources)
    rays = match.Rays(
        np.arange(n),
        np.array(sources, object),
        np.zeros((n, 3)),
        np.vstack(directions),
        np.full((n, 3), np.nan),
        np.full((n, 6), np.nan),
    )
    return match.Observed(np.vstack(pixels), SIZE, rays)


def _seen(matcher: str, seen: dict, inputs: str | None = None) -> None:
    """A matcher's observation of the photo kept, made from `inputs` (by default its own now)."""
    store = chain.Store(cli.MATCHERS[matcher].photos, None)
    store.save_observed(PHOTO, inputs or cli._inputs(SCENE, PHOTO), _observed(seen))


def _at(sphere, n: tuple[int, int], **turned) -> tuple:
    """The photo seen in `sphere`, n[0] × n[1] of its details."""
    return _registration(sphere, **turned), sphere, _uv(n)


def _proposed(path=None) -> dict:
    return json.loads((path or paths.PRINT_PROPOSALS).read_text())


def _rows(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _two(tmp_path, monkeypatch, far=(10.0, 0.0)):
    """Panoramas "a" (at the origin, 60 agreeing) and "b" (at `far`, 90 agreeing), LoMa-G's."""
    a, b = _sphere(tmp_path, "a"), _sphere(tmp_path, "b", azimuth=40.0, at=far)
    _world(tmp_path, monkeypatch, [a, b])
    _seen(cli.LOMAG, {"a": _at(a, (10, 6)), "b": _at(b, (10, 9), heading=60.0)})
    return a, b


# --- the count ---------------------------------------------------------------------------------


def test_a_panorama_s_count_is_its_pairs_agreeing_on_one_homography_old_photos_aside(tmp_path):
    a, b = _sphere(tmp_path, "a"), _sphere(tmp_path, "b", azimuth=40.0)
    r = _registration(a)
    uv = _uv((10, 8))
    seen = {"a": (r, a, uv), "b": (_registration(b), b, _uv((3, 1)))}
    seen |= {"photo:pm:2": (r, a, uv), "via:pm:3": (r, a, uv)}  # not panoramas

    found = print_proposals.agreeing(_observed(seen))

    assert set(found) == {"a", "b"} and len(found["a"]) == 80
    assert found["b"] is None  # 3 pairs, under LEAST


@pytest.mark.parametrize(
    ("counts", "allowed", "best"),
    [
        ([{"a": 60, "b": 70}, {"a": 80}], set("ab"), ("a", 80)),  # the larger matcher's
        ([{"b": 60}, {"a": 60}], set("ab"), ("a", 60)),  # a tie: the first id
        ([{"a": 60, "b": 70}, {"a": 80}], {"b"}, ("b", 70)),
        ([{"a": 60}], set(), ("", 0)),
    ],
)
def test_the_best_panorama_is_the_one_allowed_with_most_pairs_of_either_matcher(
    counts, allowed, best
):
    def pairs(n: int) -> prints.Pairs:
        return prints.Pairs(np.zeros((n, 2)), np.zeros((n, 3)), np.full(n, "own", object))

    found = [{p: pairs(n) for p, n in c.items()} for c in counts]

    assert print_proposals.best(found, allowed.__contains__) == best


# --- propositions -------------------------------------------------------------------------------


def test_the_print_proposed_is_the_photo_as_seen_from_the_panorama_counted_best(
    tmp_path, monkeypatch
):
    a, b = _sphere(tmp_path, "a"), _sphere(tmp_path, "b", azimuth=40.0, at=(10.0, 0.0))
    _world(tmp_path, monkeypatch, [a, b])
    at_a = _at(a, (10, 6))
    _seen(cli.LOMAG, {"a": at_a, "b": _at(b, (10, 7), heading=60.0)})
    _seen(cli.DISK, {"a": _at(a, (10, 8))})  # DISK's more on a: 80 there

    cli.propose_prints()

    found = _proposed()[PHOTO]
    assert (found["panorama"], found["agree"]) == ("a", 80)
    r = registration.from_json(found["registration"])
    true = at_a[0]
    assert _deg(registration.directions(r, _uv()), registration.directions(true, _uv())).max() < 0.1
    assert print_proposals.FOV_MIN <= r.view.fov <= print_proposals.FOV_MAX


def test_no_print_is_proposed_under_k_pairs_agreeing_and_it_says_why(tmp_path, monkeypatch):
    a = _sphere(tmp_path, "a")
    _world(tmp_path, monkeypatch, [a])
    _seen(cli.LOMAG, {"a": _at(a, (7, 7))})  # 49

    cli.propose_prints()

    found = _proposed()[PHOTO]
    assert "registration" not in found and "49" in found["why"] and "50" in found["why"]


def test_an_observation_made_from_other_inputs_is_not_read(tmp_path, monkeypatch):
    a, b = _sphere(tmp_path, "a"), _sphere(tmp_path, "b", azimuth=40.0)
    _world(tmp_path, monkeypatch, [a, b])
    _seen(cli.LOMAG, {"b": _at(b, (10, 9), heading=60.0)}, inputs="t:old")  # matched before
    _seen(cli.DISK, {"a": _at(a, (10, 6))})

    cli.propose_prints()

    assert _proposed()[PHOTO]["panorama"] == "a"


def _placed_at(x: float, said: list[dict]) -> None:
    """The photo placed by match with a camera at (x, 0), the user's verdicts on it (`said`:
    each verdict, on these inputs unless it says others, on a camera kept whole if it says
    so)."""
    inputs = f"{SCENE}:{cli._image(PHOTO)}"
    camera = {"x": x, "y": 0.0, "heading": 90.0}
    whole = {**camera, "fov": 60.0, "horizon": 0.5, "above_street": 2.4}
    cli.write_json(
        paths.MATCHES, {PHOTO: {"inputs": inputs, **camera, "fov": 60.0, "horizon": 0.5}}
    )
    rows = [
        {
            "photo_id": PHOTO,
            "verdict": row["verdict"],
            "inputs": row.get("inputs", inputs),
            "camera": whole if row.get("whole") else camera,
        }
        | ({"reason": row["reason"]} if "reason" in row else {})
        for row in said
    ]
    _rows(paths.ANCHORS, rows)


def test_a_photo_said_near_is_proposed_only_within_25_m_of_its_camera(tmp_path, monkeypatch):
    _two(tmp_path, monkeypatch, far=(100.0, 0.0))
    cli.propose_prints()
    before = _proposed()[PHOTO]["panorama"]
    _placed_at(20.0, [{"verdict": "near"}])  # a in reach, b not

    cli.propose_prints()

    assert before == "b" and _proposed()[PHOTO]["panorama"] == "a"


@pytest.mark.parametrize(
    ("said", "panorama"),
    [
        ([{"verdict": "no"}], "a"),
        ([{"verdict": "no", "reason": "reproduction"}], "a"),  # the panel stands there
        ([{"verdict": "no", "reason": "mirrored"}], "b"),  # the camera stood right
        ([{"verdict": "no"}, {"verdict": "near"}], "b"),  # the last word on that camera holds
        (  # ... on that camera found again from other panoramas, its height kept since
            [{"verdict": "no", "inputs": "t:i"}, {"verdict": "near", "inputs": "u:i", "whole": 1}],
            "b",
        ),
    ],
)
def test_no_panorama_within_25_m_of_a_camera_said_no_last_is_proposed(
    tmp_path, monkeypatch, said, panorama
):
    _two(tmp_path, monkeypatch, far=(100.0, 0.0))
    _placed_at(110.0, said)

    cli.propose_prints()

    assert _proposed()[PHOTO]["panorama"] == panorama


def test_a_photo_said_not_a_street_view_has_no_print_proposed(tmp_path, monkeypatch):
    _two(tmp_path, monkeypatch, far=(100.0, 0.0))
    _placed_at(110.0, [{"verdict": "no", "reason": "not_street"}])

    cli.propose_prints()

    assert _proposed()[PHOTO] | {"made": None, "limits": None} == {
        "why": "pas une vue de rue",
        "near": False,
        "made": None,
        "limits": None,
    }


def test_the_proposals_are_kept_as_they_were_when_the_verdicts_cannot_be_read(
    tmp_path, monkeypatch, capsys
):
    _two(tmp_path, monkeypatch, far=(100.0, 0.0))
    _placed_at(20.0, [{"verdict": "near"}])
    cli.propose_prints()
    before = paths.PRINT_PROPOSALS.read_text()
    with paths.ANCHORS.open("a") as anchors:
        anchors.write("{pas du json\n")

    cli.propose_prints()

    assert paths.PRINT_PROPOSALS.read_text() == before and '"a"' in before
    assert "illisibles" in capsys.readouterr().err


def test_answers_and_proposals_written_without_what_they_were_made_from_are_not_held(
    tmp_path, monkeypatch
):
    _two(tmp_path, monkeypatch)
    _rows(paths.PRINT_ANSWERS, [{"photo_id": PHOTO, "answer": "no", "panorama": "b"}])
    cli.write_json(paths.PRINT_PROPOSALS, {PHOTO: {"panorama": "a"}})

    cli.propose_prints()

    assert _proposed()[PHOTO]["panorama"] == "b"


def test_a_proposal_in_a_panorama_no_longer_at_hand_is_made_again(tmp_path, monkeypatch):
    a, _ = _two(tmp_path, monkeypatch)
    cli.propose_prints()
    before = _proposed()[PHOTO]["panorama"]
    monkeypatch.setattr(cli, "_panoramas", lambda pictures, heights: [a])  # b's picture gone

    cli.propose_prints()

    assert (before, _proposed()[PHOTO]["panorama"]) == ("b", "a")


def test_a_print_said_no_is_not_proposed_again_until_what_it_is_made_from_changes(
    tmp_path, monkeypatch
):
    _two(tmp_path, monkeypatch)
    cli.propose_prints()
    first = _proposed()[PHOTO]
    no = {"photo_id": PHOTO, "made": first["made"], "answer": "no", "panorama": "b"}
    _rows(paths.PRINT_ANSWERS, [no])

    cli.propose_prints()
    refused = _proposed()[PHOTO]
    _rows(paths.PLATE_CUTS, [{"photo_id": PHOTO, "side": "left", "pixels": 8}])  # cut otherwise
    cli.propose_prints()

    assert (first["panorama"], refused["panorama"]) == ("b", "a")
    assert _proposed()[PHOTO]["panorama"] == "b"


def test_a_print_said_yes_to_is_kept_as_it_was_while_the_answer_holds(tmp_path, monkeypatch):
    _two(tmp_path, monkeypatch)
    cli.propose_prints()
    before = _proposed()[PHOTO]
    key = cli.placing.print_key(before["registration"])
    yes = {"photo_id": PHOTO, "made": before["made"], "answer": "yes", "panorama": "b"}
    _rows(paths.PRINT_ANSWERS, [{**yes, "answer": "no", "print": key}, {**yes, "print": key}])
    _placed_at(5.0, [{"verdict": "no"}])  # its place said no since: listed still, to take back

    cli.propose_prints()

    assert _proposed()[PHOTO] == before


def test_a_yes_to_another_print_does_not_keep_the_one_proposed_now(tmp_path, monkeypatch):
    _two(tmp_path, monkeypatch)
    cli.propose_prints()
    made = _proposed()[PHOTO]["made"]
    yes = {"photo_id": PHOTO, "made": made, "answer": "yes", "panorama": "b", "print": ["b", 1.0]}
    _rows(paths.PRINT_ANSWERS, [yes])
    _placed_at(5.0, [{"verdict": "no"}])  # both panoramas refused since

    cli.propose_prints()

    assert "registration" not in _proposed()[PHOTO]


def test_the_confirmer_opens_without_prints_when_the_proposals_cannot_be_read(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "_home_prints", dict)
    paths.PRINT_PROPOSALS.parent.mkdir(parents=True, exist_ok=True)
    paths.PRINT_PROPOSALS.write_text("{pas du json")

    offered, spheres = cli._prints_shown({"a"}, {"a": "", "b": ""})

    assert (offered, spheres) == ({}, {}) and "tirages illisibles" in capsys.readouterr().err


def test_a_photo_drawn_in_3d_is_not_proposed(tmp_path, monkeypatch):
    a = _sphere(tmp_path, "a")
    _world(tmp_path, monkeypatch, [a], shown={PHOTO: {}})
    _seen(cli.LOMAG, {"a": _at(a, (10, 6))})

    cli.propose_prints()

    assert _proposed() == {}


def test_a_print_leaning_too_far_is_not_proposed_and_says_why(tmp_path, monkeypatch):
    a = _sphere(tmp_path, "a")
    _world(tmp_path, monkeypatch, [a])
    _seen(cli.LOMAG, {"a": _at(a, (10, 6), roll=20.0)})

    cli.propose_prints()

    found = _proposed()[PHOTO]
    assert "registration" not in found and "penche" in found["why"]


def test_a_print_folding_is_not_proposed_and_says_why(tmp_path, monkeypatch):
    _two(tmp_path, monkeypatch)
    monkeypatch.setattr(cli.prints, "fit_print", lambda *a: None)

    cli.propose_prints()

    assert "replie" in _proposed()[PHOTO]["why"]


def test_a_plate_with_too_few_points_has_no_print_proposed(tmp_path, monkeypatch):
    _two(tmp_path, monkeypatch)
    _rows(paths.PLATE_CUTS, [{"photo_id": PHOTO, "side": "left", "pixels": 790}])  # no detail left

    cli.propose_prints()

    assert _proposed()[PHOTO]["why"] == "0 points sur le tirage"


def test_a_proposal_is_not_made_again_when_nothing_changed(tmp_path, monkeypatch):
    _two(tmp_path, monkeypatch)
    fitted = []
    fit = cli.prints.fit_print
    monkeypatch.setattr(cli.prints, "fit_print", lambda *a: fitted.append(1) or fit(*a))

    cli.propose_prints()
    cli.propose_prints()  # nothing changed

    assert len(fitted) == 1


def test_proposals_are_written_where_asked(tmp_path, monkeypatch):
    _two(tmp_path, monkeypatch)

    cli.propose_prints(sortie=tmp_path / "essai.json")

    assert _proposed(tmp_path / "essai.json")[PHOTO]["panorama"] == "b"
    assert not paths.PRINT_PROPOSALS.exists()


# --- on the confirmation page ------------------------------------------------------------------


def _wide(sphere, heading: float, view_heading: float) -> registration.Registration:
    """A print 150° wide facing `heading`, registered in a view facing `view_heading`."""
    h, w = SIZE
    right, ahead, up = match.camera_axes(heading, 0.0, 0.0)
    lens = np.column_stack([right, -up, ahead]) @ np.array(
        [[1.0, 0.0, -w / 2], [0.0, 1.0, -h / 2], [0.0, 0.0, 100.0]]
    )
    m = sphere.axes @ lens @ np.diag([w, h, 1.0])
    return registration.of(sphere.id, m, registration.ViewOf(view_heading, 0.0, 90.0), sphere.axes)


@pytest.mark.parametrize("behind", [False, True])  # a plate corner behind the view: per pixel
def test_a_print_is_drawn_in_today_s_view_as_the_walk_draws_it(tmp_path, behind):
    sphere = _sphere(tmp_path, "a")
    r = _wide(sphere, 140.0, 200.0) if behind else _registration(sphere)
    picture = np.random.default_rng(1).integers(0, 255, (512, 1024, 3), np.uint8)
    scan = np.full((*SIZE, 3), 255, np.uint8)  # white: seen wherever it is laid
    cut = cli.prints.Cut((0.1, 0.1, 0.9, 0.9), None)
    r_cut = registration.of(
        sphere.id,
        r.matrix @ np.array([[0.8, 0, 0.1], [0, 0.8, 0.1], [0, 0, 1.0]]),
        r.view,
        sphere.axes,
    )
    assert behind == bool(
        np.any(
            registration._CORNERS_1 @ registration.in_view(r_cut, r.view, sphere.axes).T[:, 2] <= 0
        )
    )

    frames = cli._print_frames(scan, cut, False, r, picture, sphere.axes, 200)

    assert frames["print"].shape == frames["bare"].shape == (200, 200, 3)
    assert frames["old"].shape[1] == 200
    white = (frames["print"] == 255).all(axis=2).mean()
    assert white > 0.05 and (frames["bare"] == 255).all(axis=2).mean() < 0.01


def test_a_photo_with_a_camera_shows_its_print_and_one_without_is_an_item_of_its_own():
    r = {"panorama": "a", "m": [1.0] * 9, "view": {"heading": 10.0, "pitch": 0.0, "fov": 60.0}}
    proposal = {"panorama": "a", "agree": 80, "near": False, "made": "m1", "registration": r}
    proposals = {
        "cam": proposal,
        "alone": {**proposal, "near": True},
        "unfitted": {"why": "le tirage se replie", "made": "m2", "near": False},
        "untitled": proposal,
        "home": proposal,  # its home print first
    }
    homes = {"home": {"registration": r, "plate": [0, 0, 1, 1], "label": None, "flipped": False}}

    offered = cli._prints_offered(
        {"cam", "home", "none"},
        {"cam": "", "home": "", "alone": "Rue", "none": ""},
        proposals,
        homes,
    )

    assert {k: v["kind"] for k, v in offered.items()} == {
        "cam": "proposal",
        "home": "home",
        "alone": "print",
    }
    assert offered["cam"]["key"] == ["a", *[1.0] * 9] and offered["alone"]["near"] is True


def test_a_home_print_is_shown_only_while_it_holds(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    _tirages_world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)
    cli.match_prints()
    cli.fit_prints()
    holding = cli._home_prints()
    _image(seed=1)  # cropped otherwise since: its print no longer what the walk draws

    assert set(holding) == {PHOTO} and holding[PHOTO]["flipped"] is False
    assert cli._home_prints() == {}


# --- a print said yes to: the photo placed by it -------------------------------------------------


def _said_yes_to_print(tmp_path, monkeypatch) -> dict:
    """The photo's print proposed, then said yes to; its row as proposed."""
    _two(tmp_path, monkeypatch)
    cli.propose_prints()
    row = _proposed()[PHOTO]
    yes = {
        "photo_id": PHOTO,
        "made": row["made"],
        "print": cli.placing.print_key(row["registration"]),
        "panorama": row["panorama"],
        "answer": "yes",
        "at": "2026-12-06T10:00:00",
    }
    _rows(paths.PRINT_ANSWERS, [yes])
    return row


def test_a_print_said_yes_to_places_its_photo_until_a_later_no(tmp_path, monkeypatch):
    row = _said_yes_to_print(tmp_path, monkeypatch)

    placed = cli._placed_photos(write=True)[PHOTO]
    yes = json.loads(paths.PRINT_ANSWERS.read_text())
    _rows(paths.PRINT_ANSWERS, [yes, {**yes, "answer": "no"}])
    cli._printed_now.cache_clear()  # the next run

    assert (placed.source, placed.registration, placed.flipped) == (
        "print",
        row["registration"],
        False,
    )
    assert not paths.PLACINGS.exists()  # never the placing page's answer
    assert PHOTO not in cli._placed_photos()  # gone from the 3D walk, its copies with it


def test_a_print_said_no_to_is_not_proposed_again_from_other_observations(tmp_path, monkeypatch):
    row = _said_yes_to_print(tmp_path, monkeypatch)
    said = json.loads(paths.PRINT_ANSWERS.read_text())
    _rows(paths.PRINT_ANSWERS, [{**said, "answer": "no"}])
    monkeypatch.setattr(cli, "_proposal_made", lambda *_: "from other observations")

    cli.propose_prints()

    assert row["panorama"] == "b"
    assert _proposed()[PHOTO].get("panorama") == "a"  # the next best


def test_a_print_said_yes_to_holds_when_panoramas_come_near(tmp_path, monkeypatch):
    row = _said_yes_to_print(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_proposal_made", lambda *_: "from other observations")
    cli._printed_now.cache_clear()  # the next run

    cli.propose_prints()

    assert _proposed()[PHOTO] == row
    assert set(cli._printed_now()) == {PHOTO}


def test_a_print_said_yes_to_no_longer_holds_once_the_photo_changed(tmp_path, monkeypatch):
    _said_yes_to_print(tmp_path, monkeypatch)
    before = set(cli._printed_now())
    _image(seed=1)  # cropped otherwise since: its matches, its print made from another image
    cli._printed_now.cache_clear()  # the next run

    assert before == {PHOTO} and cli._printed_now() == {}


@pytest.mark.parametrize("camera_said_yes", [False, True])
def test_the_photographer_stands_at_the_print_s_panorama_unless_a_camera_was_said_yes_to(
    tmp_path, monkeypatch, camera_said_yes
):
    row = _said_yes_to_print(tmp_path, monkeypatch)
    camera = SimpleNamespace(x=30.0, y=40.0, heading=12.0)
    monkeypatch.setattr(cli, "_confirmed", lambda: {PHOTO: camera} if camera_said_yes else {})

    pin = cli._pins()[PHOTO]

    heading = 12.0 if camera_said_yes else row["registration"]["view"]["heading"]
    assert (pin["heading"], pin.get("approx", False)) == (heading, not camera_said_yes)


def test_a_print_said_yes_to_stays_proposed_as_it_was_while_it_places_its_photo(
    tmp_path, monkeypatch
):
    row = _said_yes_to_print(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_shown_in_3d", SHOWN_IN_3D)  # in 3D by that very yes

    cli.propose_prints()
    kept, placed = _proposed().get(PHOTO), set(cli._placed_photos())
    yes = json.loads(paths.PRINT_ANSWERS.read_text())
    _rows(paths.PRINT_ANSWERS, [yes, {**yes, "answer": "no"}])
    cli._printed_now.cache_clear()  # the next run

    assert kept == row and PHOTO in placed
    assert PHOTO not in cli._placed_photos()


def test_an_image_written_by_the_export_is_read_again_by_the_photos_placed_by_print(
    tmp_path, monkeypatch
):
    _said_yes_to_print(tmp_path, monkeypatch)
    before = set(cli._printed_now())
    _image(seed=1)  # the export writes another image

    cli._images_written()

    assert before == {PHOTO} and cli._printed_now() == {}


def test_answers_to_prints_that_cannot_be_read_place_nothing_and_say_so(
    tmp_path, monkeypatch, capsys
):
    _said_yes_to_print(tmp_path, monkeypatch)
    with paths.PRINT_ANSWERS.open("a") as answers:
        answers.write('{"photo_id": "pm:1", "ans')  # cut short

    assert cli._printed_now() == {} and PHOTO not in cli._placed_photos()
    assert "illisibles" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("far_at", "placed_by_print"), [("2026-12-06T11:00:00", False), ("2026-12-06T09:00:00", True)]
)
def test_the_latest_of_a_print_said_yes_to_and_far_on_the_placing_page_holds(
    tmp_path, monkeypatch, far_at, placed_by_print
):
    _said_yes_to_print(tmp_path, monkeypatch)
    far = {"photo_id": PHOTO, "answer": "far", "lon": 2.35, "lat": 48.85, "heading": None}
    _rows(paths.PLACINGS, [{**far, "flipped": False, "at": far_at}])

    assert (PHOTO in cli._placed_photos()) == placed_by_print
