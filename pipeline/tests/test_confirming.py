"""The confirmation page: the user's yes or no to each photo placed."""

import json
import re
from html.parser import HTMLParser

import pytest

from flaneur import confirming


def test_a_verdict_is_appended_with_what_the_photo_was_placed_from(tmp_path):
    path = tmp_path / "anchors.jsonl"

    confirming.record(path, "pm:1", "yes", "abc", 3.24)
    confirming.record(path, "pm:1", "no", "abc", 1)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["photo_id"], r["verdict"], r["inputs"], r["seconds"]) for r in rows] == [
        ("pm:1", "yes", "abc", 3.2),
        ("pm:1", "no", "abc", 1.0),
    ]


@pytest.mark.parametrize(("verdict", "seconds"), [("maybe", 1), ("yes", -1), ("yes", True)])
def test_a_verdict_written_wrong_is_refused(tmp_path, verdict, seconds):
    with pytest.raises(ValueError):
        confirming.record(tmp_path / "anchors.jsonl", "pm:1", verdict, "abc", seconds)


def test_the_photos_not_judged_as_placed_now_come_first_round_by_round():
    placed = [
        {"id": "a", "round": 0, "inputs": "1"},
        {"id": "b", "round": 2, "inputs": "1"},
        {"id": "c", "round": 1, "inputs": "1"},
        {"id": "d", "round": 0, "inputs": "2"},
    ]
    verdicts = {"a": {"verdict": "yes", "inputs": "1"}}  # the word that holds for each

    queue = confirming.queue(placed, verdicts)

    assert [(p["id"], p["verdict"]) for p in queue] == [
        ("d", None),
        ("c", None),
        ("b", None),
        ("a", "yes"),
    ]


def test_photos_the_others_disagree_with_come_first_among_those_to_judge():
    placed = [
        {"id": "a", "round": 0, "inputs": "1"},
        {"id": "b", "round": 1, "inputs": "1", "doubt": "bouge de 3.0 m"},
    ]

    assert [p["id"] for p in confirming.queue(placed, {})] == ["b", "a"]


def test_photos_to_check_closely_come_first_among_those_to_judge():
    placed = [
        {"id": "a", "round": 0, "inputs": "1", "by": "LoMa-G"},
        {"id": "b", "round": 0, "inputs": "1", "by": "DISK", "check": "LoMa-G n'a rien trouvé"},
    ]

    assert [p["id"] for p in confirming.queue(placed, {})] == ["b", "a"]


def test_a_no_keeps_the_reason_it_was_given(tmp_path):
    path = tmp_path / "anchors.jsonl"

    confirming.record(path, "pm:1", "no", "abc", 1, reason="reproduction")

    assert json.loads(path.read_text())["reason"] == "reproduction"


@pytest.mark.parametrize(("verdict", "reason"), [("yes", "reproduction"), ("no", "because")])
def test_a_reason_goes_only_with_a_no_and_is_one_of_the_page_s(tmp_path, verdict, reason):
    with pytest.raises(ValueError):
        confirming.record(tmp_path / "anchors.jsonl", "pm:1", verdict, "abc", 1, reason=reason)


def test_a_no_comes_back_with_its_reason():
    placed = [{"id": "a", "round": 0, "inputs": "1"}, {"id": "b", "round": 0, "inputs": "1"}]
    verdicts = {"a": {"verdict": "no", "inputs": "1", "reason": "mirrored"}}  # b: none holds

    queue = {p["id"]: p for p in confirming.queue(placed, verdicts)}

    assert (queue["a"]["reason"], queue["b"]["reason"]) == ("mirrored", None)


def test_the_last_mark_on_a_pair_holds_for_its_placement_only(tmp_path):
    path = tmp_path / "wrong_pairs.jsonl"
    confirming.mark_pair(path, "pm:1", "abc", [3.0, 4.5], True)
    confirming.mark_pair(path, "pm:1", "abc", [5.0, 1.0], True)
    confirming.mark_pair(path, "pm:1", "abc", [5.0, 1.0], False)  # taken back
    confirming.mark_pair(path, "pm:1", "other", [7.0, 2.0], True)  # found again from other inputs

    assert confirming.marked(path) == {
        ("pm:1", "abc"): {(3.0, 4.5)},
        ("pm:1", "other"): {(7.0, 2.0)},
    }


@pytest.mark.parametrize("wrong", ["1", 1, None])
def test_a_mark_neither_wrong_nor_right_is_refused(tmp_path, wrong):
    with pytest.raises(ValueError):
        confirming.mark_pair(tmp_path / "wrong_pairs.jsonl", "pm:1", "abc", (1.0, 2.0), wrong)


def test_a_points_key_is_its_pixel_to_the_thousandth_the_same_wherever_made():
    assert confirming.point_key([84.9015, 2.0]) == confirming.point_key((84.9015, 2.0))
    assert confirming.point_key([1.00049, 2.0]) == (1.0, 2.0)


def test_the_pairs_shown_say_which_are_marked_wrong():
    scene = {"pairs": [{"index": 3, "point": [1.0, 2.0]}, {"index": 4, "point": [3.0, 4.0]}]}

    shown = confirming.with_marks(scene, {(1.0, 2.0)})

    assert [p["wrong"] for p in shown["pairs"]] == [True, False]
    assert confirming.with_marks({"pairs": None}, {(1.0, 2.0)}) == {"pairs": None}


def test_a_pair_marked_on_the_page_comes_back_marked_and_judges_nothing(tmp_path, ask):
    placed = [{"id": "pm:1", "inputs": "abc", "round": 0}]
    anchors, marks = tmp_path / "anchors.jsonl", tmp_path / "wrong_pairs.jsonl"
    scene = {"pairs": [{"index": 3, "point": [1.0, 2.0]}, {"index": 4, "point": [3.0, 4.0]}]}
    asked = []
    server = confirming.serve(
        placed,
        anchors,
        marks,
        dict,
        lambda *a, **k: None,
        lambda photo_id, source=False: asked.append(source) or scene,
        0,
    )

    (marked, _), (unshown, _), (unknown, _), (not_a_number, _), (_, shown) = ask(
        server,
        ("POST", "/api/pair", {"photo_id": "pm:1", "index": 4, "wrong": True, "source": True}),
        ("POST", "/api/pair", {"photo_id": "pm:1", "index": 99, "wrong": True}),  # not shown
        ("POST", "/api/pair", {"photo_id": "pm:2", "index": 4, "wrong": True}),
        ("POST", "/api/pair", {"photo_id": "pm:1", "index": True, "wrong": True}),
        ("GET", "/scene/pm:1"),
    )

    assert (marked, unshown, unknown, not_a_number) == (200, 400, 400, 400)
    assert asked[0] is True  # only the view the page showed
    assert [p["wrong"] for p in json.loads(shown)["pairs"]] == [False, True]
    assert confirming.marked(marks) == {("pm:1", "abc"): {(3.0, 4.0)}}  # by its point
    assert not anchors.exists()  # a mark is not a verdict


def test_a_marks_file_written_wrong_leaves_the_pairs_shown_unmarked(tmp_path, ask):
    placed = [{"id": "pm:1", "inputs": "abc", "round": 0}]
    marks = tmp_path / "wrong_pairs.jsonl"
    marks.write_text("{not json\n")
    scene = {"pairs": [{"index": 3, "point": [1.0, 2.0]}]}
    server = confirming.serve(
        placed, tmp_path / "a.jsonl", marks, dict, lambda *a, **k: None, lambda *a, **k: scene, 0
    )

    ((status, shown),) = ask(server, ("GET", "/scene/pm:1"))

    assert status == 200 and json.loads(shown)["pairs"][0]["wrong"] is False


# --- the prints proposed: answered apart from the cameras ------------------------------------


PRINT = {"made": "m1", "key": ["p1", 0.1], "panorama": "p1"}


def test_an_answer_to_a_print_is_appended_with_what_the_print_was_made_from(tmp_path):
    path = tmp_path / "print_answers.jsonl"

    confirming.record_print(path, "pm:1", PRINT, "no", 4.26, "bare", "other_street")

    row = json.loads(path.read_text())
    assert {k: row[k] for k in row if k != "at"} == {
        "photo_id": "pm:1",
        "made": "m1",
        "print": ["p1", 0.1],
        "panorama": "p1",
        "answer": "no",
        "why": "other_street",
        "seconds": 4.3,
        "view": "bare",
    }


@pytest.mark.parametrize(
    ("answer", "view", "why"),
    [("maybe", "print", None), ("yes", "elsewhere", None), ("yes", "print", "mirrored")],
)
def test_an_answer_to_a_print_written_wrong_is_refused(tmp_path, answer, view, why):
    with pytest.raises(ValueError):
        confirming.record_print(tmp_path / "a.jsonl", "pm:1", PRINT, answer, 1, view, why)


def test_the_last_answer_on_a_photo_s_print_holds(tmp_path):
    path = tmp_path / "print_answers.jsonl"
    confirming.record_print(path, "pm:1", PRINT, "yes", 1, "print")
    confirming.record_print(path, "pm:1", PRINT, "no", 1, "print")

    assert confirming.answered(path)["pm:1"]["answer"] == "no"


def _print_item(photo_id: str, agree: int, near: bool = False) -> dict:
    return {"id": photo_id, "kind": "print", "agree": agree, "near": near, **PRINT}


def test_the_queue_puts_prints_after_cameras_to_judge_and_answered_ones_last():
    placed = [
        {"id": "a", "round": 0, "inputs": "1"},
        {"id": "b", "round": 0, "inputs": "1"},
    ]
    prints = [
        _print_item("p", 60),
        _print_item("q", 300),
        _print_item("r", 55, near=True),
        _print_item("s", 400),
        _print_item("a", 90),  # a camera item already: never twice
    ]
    answers = {
        "s": {"answer": "yes", "made": "m1", "print": ["p1", 0.1]},
        "q": {"answer": "no", "made": "old", "print": ["p1", 0.1]},
        "p": {"answer": "no", "made": "m1", "print": ["p0", 0.3]},  # another panorama's print
    }

    queue = confirming.queue(placed, {"a": {"verdict": "yes"}}, prints, answers)

    assert [(p["id"], p.get("kind", "camera")) for p in queue] == [
        ("b", "camera"),
        ("r", "print"),  # near first
        ("p", "print"),  # its answer was for another print
        ("a", "camera"),
        ("s", "print"),
        ("q", "print"),  # the same print found again from other inputs: answered already
    ]
    assert [p["answer"] for p in queue[-2:]] == ["yes", "no"] and queue[2]["answer"] is None


def test_a_camera_s_proposal_comes_back_with_its_answer():
    placed = [{"id": "a", "round": 0, "inputs": "1", "print": {"kind": "proposal", **PRINT}}]

    said = {"a": {"answer": "no", "made": "m1", "print": ["p1", 0.1]}}

    (item,) = confirming.queue(placed, {}, [], said)

    assert item["print"]["answer"] == "no"


def _served(tmp_path, ask, *requests):
    placed = [
        {"id": "c", "round": 0, "inputs": "1", "print": {"kind": "proposal", **PRINT}},
        {"id": "h", "round": 0, "inputs": "1", "print": {"kind": "home"}},
    ]
    paths = {k: tmp_path / f"{k}.jsonl" for k in ("anchors", "marks", "prints")}
    server = confirming.serve(
        placed,
        paths["anchors"],
        paths["marks"],
        dict,
        lambda photo_id, part, source=False: b"jpeg",
        lambda *a, **k: None,
        0,
        prints=[_print_item("p", 80)],
        print_path=paths["prints"],
    )
    return ask(server, *requests), paths


def test_a_print_item_s_answer_is_a_print_answer_never_a_camera_verdict(tmp_path, ask):
    answer = {"photo_id": "p", "answer": "yes", "seconds": 2, "view": "print"}
    ((ok, _), (refused, _), (queued, body)), paths = _served(
        tmp_path,
        ask,
        ("POST", "/api/print", answer),
        ("POST", "/api/verdict", {"photo_id": "p", "verdict": "yes", "seconds": 2}),
        ("GET", "/api/queue"),
    )

    assert (ok, refused, queued) == (200, 400, 200)
    row = json.loads(paths["prints"].read_text())
    assert (row["photo_id"], row["made"], row["print"], row["view"]) == (
        "p",
        "m1",
        ["p1", 0.1],
        "print",
    )
    assert not paths["anchors"].exists()
    assert {p["id"]: p.get("answer") for p in json.loads(body)}["p"] == "yes"


def test_a_camera_s_proposal_is_answered_apart_from_its_camera_a_home_print_is_not(tmp_path, ask):
    take = {"photo_id": "c", "answer": "yes", "seconds": 1, "view": "print"}
    ((taken, _), (home, _), (camera, _)), paths = _served(
        tmp_path,
        ask,
        ("POST", "/api/print", take),
        ("POST", "/api/print", {**take, "photo_id": "h"}),  # in the walk already: shown only
        ("POST", "/api/verdict", {"photo_id": "c", "verdict": "near", "seconds": 1}),
    )

    assert (taken, home, camera) == (200, 400, 200)
    assert [json.loads(r)["photo_id"] for r in paths["prints"].read_text().splitlines()] == ["c"]
    assert [json.loads(r)["verdict"] for r in paths["anchors"].read_text().splitlines()] == ["near"]


def test_the_page_served_answers_prints_with_their_own_keys(tmp_path, ask):
    ((status, page),), _ = _served(tmp_path, ask, ("GET", "/"))

    html = page.decode()
    assert status == 200 and "/api/print" in html
    for element in ("take", "leave", "print", "bare", "plate", "print-help", "legend-print"):
        assert f'id="{element}"' in html
    judge = html[html.index("function judge(") : html.index("function judge(") + 400]
    assert "backToCamera()" in judge  # a camera is never judged on its print's view
    assert "x: sayNoKey" in html and "backToCamera() || openReasons()" in html
    keys = html[html.index("const KEYS = {") : html.index("};", html.index("const KEYS = {"))]
    assert all(f" {key}: " in keys for key in ("t", "a", "u", "g", "r"))


def test_a_camera_with_a_print_proposed_waits_for_both_answers_before_the_next_photo(tmp_path, ask):
    ((_, page),), _ = _served(tmp_path, ask, ("GET", "/"))

    html = page.decode()
    after = html.split("function afterAnswer(")[1].split("\nfunction ")[0]
    # the print still to answer first, then the camera, then the next photo
    assert after.index("printWaiting(p)") < after.index("!p.verdict") < after.index("open(at + 1)")
    judge = html.split("function judge(")[1].split("\nfunction ")[0]
    assert "printAsked(p)" in judge  # on its print, Enter answers the print
    assert html.count("afterAnswer(p);") == 2  # called after the camera's answer and the print's


def test_a_print_can_be_seen_without_itself_on_every_item_that_has_one(tmp_path, ask):
    ((_, page),), _ = _served(tmp_path, ask, ("GET", "/"))

    html = page.decode()
    show = html.split("function show(")[1].split("\nfunction ")[0]
    assert "next === 'old'" in show  # a camera with a print: its print and its street bare
    assert re.search(r":not\(\.has-print\) :is\([^)]*#bare", html)  # A shown where there is a print
    part = html.split("const todayPart = ")[1].split("\n")[0]
    assert "'bare'" in part  # Space held on the print: the street bare while held


def test_on_a_camera_s_print_view_the_answers_go_to_the_print(tmp_path, ask):
    ((_, page),), _ = _served(tmp_path, ask, ("GET", "/"))

    html = page.decode()
    asked = html.split("const printAsked = ")[1].split("\n")[0]
    assert "printOpen(p) && onPrint(p)" in asked  # judged camera or not, on its print's views
    for uses in ("const askingPrint = ", "function judge(", "const sayNoKey = "):
        assert "printAsked(" in html.split(uses)[1].split("\n}")[0]  # one rule, read everywhere


def test_an_answer_holds_for_the_print_it_was_given_to():
    said = {"answer": "no", "made": "m1", "print": ["p1", 0.1]}

    assert confirming.holds(said, PRINT["key"])
    assert confirming.holds({**said, "made": "m0"}, PRINT["key"])  # found again, the same
    assert not confirming.holds({**said, "print": ["p2", 0.1]}, PRINT["key"])  # another print
    assert not confirming.holds({"answer": "no"}, PRINT["key"])
    assert not confirming.holds(None, PRINT["key"])


@pytest.mark.parametrize("view", ["parallax", "photographe"])
def test_a_camera_verdict_keeps_the_view_it_was_given_on(tmp_path, view):
    path = tmp_path / "anchors.jsonl"

    confirming.record(path, "pm:1", "yes", "abc", 1, view=view)
    confirming.record(path, "pm:1", "yes", "abc", 1)

    first, second = (json.loads(r) for r in path.read_text().splitlines())
    assert first["view"] == view and "view" not in second
    with pytest.raises(ValueError):
        confirming.record(path, "pm:1", "yes", "abc", 1, view="elsewhere")


class _Ancestors(HTMLParser):
    """Each element's id, with the ids of the elements it sits in."""

    VOID = {"area", "br", "hr", "img", "input", "link", "meta", "source", "wbr"}

    def __init__(self):
        super().__init__()
        self.open, self.within = [], {}

    def handle_starttag(self, tag, attrs):
        if element := dict(attrs).get("id"):
            self.within[element] = {e for _, e in self.open if e}
        if tag not in self.VOID:
            self.open.append((tag, dict(attrs).get("id")))

    def handle_endtag(self, tag):
        while self.open and self.open.pop()[0] != tag:
            pass


def test_the_page_served_keeps_parallax_out_of_the_main_views_and_its_help_behind_a_key(
    tmp_path, ask
):
    ((_, page),), _ = _served(tmp_path, ask, ("GET", "/"))

    html = page.decode()
    tree = _Ancestors()
    tree.feed(html)
    assert "views" in tree.within["outlines"]
    assert "more-views" in tree.within["parallax"] and "views" not in tree.within["parallax"]
    assert "help" in tree.within["camera-help"] and "help-open" in tree.within
    keys = re.search(r"const KEYS = \{(.*?)\n\};", html, re.DOTALL).group(1)
    assert re.search(r"'\?': ", keys) and re.search(r"\bl: ", keys)  # help on ?, parallax on L


def _served_stood(tmp_path, ask, *requests):
    modules = tmp_path / "node_modules"
    (modules / "three" / "build").mkdir(parents=True)
    (modules / "three" / "build" / "three.module.js").write_text("export const REVISION = '1';")
    (tmp_path / "secret.js").write_text("nope")
    server = confirming.serve(
        [{"id": "c", "round": 0, "inputs": "1"}],
        tmp_path / "anchors.jsonl",
        tmp_path / "marks.jsonl",
        dict,
        lambda *a, **k: None,
        lambda *a, **k: None,
        0,
        stood=lambda photo_id: {"panoramas": []} if photo_id == "c" else None,
        panorama=lambda panorama_id: b"jpeg" if panorama_id == "p1" else None,
        modules=modules,
    )
    return ask(server, *requests)


def test_where_the_photographer_stood_its_panoramas_and_the_viewer_s_modules_are_served(
    tmp_path, ask
):
    answers = _served_stood(
        tmp_path,
        ask,
        ("GET", "/stood/c"),
        ("GET", "/stood/elsewhere"),
        ("GET", "/panorama/p1"),
        ("GET", "/panorama/p2"),
        ("GET", "/modules/three/build/three.module.js"),
        ("GET", "/modules/../secret.js"),
        ("GET", "/modules/three/build/%2E%2E/%2E%2E/%2E%2E/secret.js"),
    )

    assert [status for status, _ in answers] == [200, 404, 200, 404, 200, 404, 404]
    assert json.loads(answers[0][1]) == {"panoramas": []}
    assert answers[4][1].startswith(b"export")


def test_the_page_served_turns_around_where_the_photographer_stood_on_e_fetching_nothing_away(
    tmp_path, ask
):
    ((_, page),), _ = _served(tmp_path, ask, ("GET", "/"))

    html = page.decode()
    tree = _Ancestors()
    tree.feed(html)
    assert "more-views" in tree.within["stood"] and "views" not in tree.within["stood"]
    keys = re.search(r"const KEYS = \{(.*?)\n\};", html, re.DOTALL).group(1)
    assert re.search(r"\be: ", keys)
    imports = json.loads(
        re.search(r'<script type="importmap">(.*?)</script>', html, re.DOTALL).group(1)
    )
    assert {"three", "@photo-sphere-viewer/core"} <= set(imports["imports"])
    assert all(url.startswith("/modules/") for url in imports["imports"].values())
    away = set(re.findall(r"https?://[^\s'\"<>)]+", html)) - {"http://www.w3.org/2000/svg"}
    assert not away  # nothing fetched from the internet
    assert "E</kbd>" in html.split('id="camera-help"')[1].split("</p>")[0]
    # leaving it goes back to the camera's view looked at before, never kept as one itself
    assert "view !== STOOD && !PRINT_PARTS.has(view)) cameraView = view" in html
    assert "function leaveStood() { view = cameraView; showToday(); }" in html


def test_panoramas_and_modules_are_asked_again_and_not_sent_when_unchanged(tmp_path, ask):
    import hashlib

    tag = '"' + hashlib.sha1(b"jpeg").hexdigest() + '"'
    answers = _served_stood(
        tmp_path,
        ask,
        ("GET", "/panorama/p1", None, {"If-None-Match": tag}),
        ("GET", "/panorama/p1", None, {"If-None-Match": '"older"'}),
        ("GET", "/modules/three/build/three.module.js"),
    )

    assert [status for status, _ in answers] == [304, 200, 200]
    assert answers[0][1] == b"" and answers[1][1] == b"jpeg"


def test_the_photographer_s_view_never_shows_another_photo_s_panorama_nor_turns_back_on_redraw(
    tmp_path, ask
):
    ((_, page),), _ = _served(tmp_path, ask, ("GET", "/"))

    html = page.decode()
    show = html.split("async function showStood(")[1].split("\n}\n")[0]
    # hidden from the start, shown again only once this photo's panorama is set
    assert (
        show.index("visibility = 'hidden'")
        < show.index("setPanorama(")
        < show.index("visibility = ''")
    )
    assert "Emplacement indisponible (erreur du serveur)" in show and "30 m" not in show
    sphere = html.split("function sphere(")[1].split("\n}\n")[0]
    assert "viewer = null" in sphere  # an import failed: tried again at the next E
    today = html.split("function showToday(")[1].split("\n}\n")[0]
    assert "stoodFor" in today  # the same photo and panorama: redrawn, not set again
