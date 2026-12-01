"""The prints of the 3D walk: each photo shown matched directly against every panorama it is
drawn in (`flaneur tirages-paires`), then fitted there to its own points (`flaneur tirages`)."""

from types import SimpleNamespace

import cv2
import numpy as np

from flaneur import cli, export, match, registration
from flaneur.registration import ViewOf

SIZE = (600, 800)  # the photo's height and width, as exported and as matched
PHOTO = "pm:1"


def _sphere(tmp_path, name: str, azimuth=198.0, roll=6.9, pitch=-8.4) -> match.Panorama:
    """A panorama leaning, as levelled."""
    return match.Panorama(name, 0.0, 0.0, 0.0, azimuth, tmp_path / f"{name}.jpg", roll, pitch)


def _registration(sphere: match.Panorama, heading=140.0) -> registration.Registration:
    """The photo as a camera at the panorama facing `heading` saw it, in its own frame."""
    h, w = SIZE
    right, ahead, up = match.camera_axes(heading, 6.0, -2.0)
    lens = np.column_stack([right, -up, ahead]) @ np.array(
        [[1.0, 0.0, -w / 2], [0.0, 1.0, -h / 2], [0.0, 0.0, 700.0]]
    )
    m = sphere.axes @ lens @ np.diag([w, h, 1.0])
    return registration.of(sphere.id, m, ViewOf(heading), sphere.axes)


def _uv(n=(20, 15)) -> np.ndarray:
    """The photo's details, [0, 1]²."""
    u, v = np.meshgrid(np.linspace(0.03, 0.97, n[0]), np.linspace(0.03, 0.97, n[1]))
    return np.column_stack([u.ravel(), v.ravel()])


def _described(ids: np.ndarray) -> np.ndarray:
    """Descriptors carrying each detail's id (exact in half precision)."""
    d = np.zeros((len(ids), 8), np.float32)
    d[:, 0], d[:, 1] = ids % 1000, ids // 1000
    return d


def _ids(f: match.Features) -> np.ndarray:
    return np.rint(f.descriptors[:, 0] + 1000 * f.descriptors[:, 1]).astype(int)


class _ById:
    """A matcher pairing details by the id their descriptors carry; the photo's details are
    `photo`'s, whatever image it is given."""

    def __init__(self, photo: match.Features):
        self.photo = photo
        self.matched = 0

    def features(self, bgr: np.ndarray) -> match.Features:
        return self.photo

    def pairs(self, a: match.Features, b: match.Features) -> np.ndarray:
        rows = {k: j for j, k in enumerate(_ids(b)) if k >= 0}
        found = [(i, rows[k]) for i, k in enumerate(_ids(a)) if k in rows]
        return np.array(found, int).reshape(-1, 2)

    def match(self, a: match.Features, b: match.Features) -> tuple[np.ndarray, np.ndarray]:
        self.matched += 1
        p = self.pairs(a, b)
        return p[:, 0], p[:, 1]


def _photo(uv: np.ndarray) -> match.Features:
    h, w = SIZE
    return match.Features((uv * [w, h]).astype(np.float32), _described(np.arange(len(uv))), SIZE)


def _views(sphere: match.Panorama, r: registration.Registration, uv: np.ndarray) -> list:
    """`sphere`'s views (one per VIEW_HEADINGS), each detail of the photo laid by `r` where
    the view shows it, carrying its id; and a few details of its own (no id)."""
    side = match.VIEW_SIDE
    world = registration.directions(r, uv) @ sphere.axes  # own = axes @ world
    focal = match.focal(match.VIEW_FOV, side)
    found = []
    for heading in match.VIEW_HEADINGS:
        local = world @ match._view_axes(heading, match.VIEW_PITCH).T
        with np.errstate(divide="ignore", invalid="ignore"):
            px = local[:, :2] / local[:, 2:] * focal + side / 2 - 0.5
        inside = (local[:, 2] > 0) & ((px >= 0) & (px < side)).all(axis=1)
        own = np.random.default_rng(heading).uniform(0, side, (20, 2))
        keypoints = np.vstack([px[inside], own]).astype(np.float32)
        ids = np.r_[np.flatnonzero(inside), np.full(20, -1)]
        found.append(match.Features(keypoints, _described(ids), (side, side)))
    return found


def _blind() -> list:
    """Views where the photo is not seen."""
    nothing = match.Features(np.zeros((0, 2), np.float32), np.zeros((0, 8), np.float32), (640, 640))
    return [nothing] * len(match.VIEW_HEADINGS)


def _image(seed: int = 0) -> None:
    path = cli.WEB_DATA / export.image_name(PHOTO)
    path.parent.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(seed).integers(0, 255, (*SIZE, 3), dtype=np.uint8)
    cv2.imwrite(str(path), noise)
    cli._image.cache_clear()


def _world(tmp_path, monkeypatch, spheres, shown, copies=None, seen=None, uv=None):
    """The photos `shown` (rows as _shown_in_3d gives them) on the panoramas `spheres`, carried
    to `copies` ({photo: [registration]}, made from the row as it is); each matcher's views
    (`seen`: {matcher: {panorama: views}}, else blind). The matchers each step loads."""
    uv = _uv() if uv is None else uv
    loaded = []
    matchers = {m: _ById(_photo(uv)) for m in cli.MATCHERS}

    def views(kept=None, matcher=cli.DISK):
        loaded.append(matcher)
        found = (seen or {}).get(matcher, {})
        return SimpleNamespace(
            matcher=matchers[matcher], of=lambda sphere: found.get(sphere.id) or _blind()
        )

    for name, value in {
        "_shown_in_3d": lambda answering=None: shown,
        "_lined_up": lambda pictures: [],
        "_panoramas": lambda pictures, heights: spheres,
        "_poised": lambda spheres: {},
        "_views": views,
    }.items():
        monkeypatch.setattr(cli, name, value)
    for m in cli.MATCHERS:
        kept = tmp_path / "data" / "raw" / f"photos_{m}"
        monkeypatch.setitem(cli.MATCHERS, m, cli.MATCHERS[m]._replace(photos=kept, views=kept))
    monkeypatch.setattr(cli.db, "connect", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli.panoramas, "load", lambda conn: [])
    carried = {
        k: {
            "made": cli._answered_as(shown[k]),
            "copies": [{"registration": r} for r in c],
            "at": {},
        }
        for k, c in (copies or {}).items()
    }
    cli.write_json(cli.CARRIED, carried)
    _image()
    return loaded, matchers


def _row(r: registration.Registration, flipped: bool = False) -> dict:
    return {"registration": registration.to_json(r), "inputs": "i", "flipped": flipped}


def _paired(home: match.Panorama, copy: match.Panorama, a=None, b=None) -> None:
    """Today's matches between two panoramas kept, under their names as levelled now."""
    path = cli.PAIR_MATCHES / cli._pair_name(cli._levelled_name(home), cli._levelled_name(copy))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, a=np.zeros((1, 3)) if a is None else a, b=np.zeros((1, 3)) if b is None else b)


def _deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=1), -1, 1)))


def _direct(photo: str, panorama: str, matcher: str) -> dict:
    with np.load(cli.PRINT_MATCHES / matcher / f"{photo.replace(':', '_')}__{panorama}.npz") as z:
        return {k: z[k] for k in z.files}


# --- tirages-paires ----------------------------------------------------------------------------


def test_a_photo_is_matched_directly_once_in_every_panorama_it_is_drawn_in(tmp_path, monkeypatch):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0, roll=-3.0)
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv()), "c": _views(copy, there, _uv())}}
    shown = {PHOTO: _row(at_home)}
    copies = {PHOTO: [registration.to_json(there)]}
    loaded, _ = _world(tmp_path, monkeypatch, [home, copy], shown, copies, seen)
    _paired(copy, home)  # kept the other way round

    cli.match_prints()
    first = list(loaded)
    cli.match_prints()  # nothing changed: nothing matched, no matcher loaded

    assert first == [cli.LOMAG] and loaded == first  # LoMa-G enough everywhere: DISK not loaded
    for r in (at_home, there):  # the panorama's own directions, however it leans
        kept = _direct(PHOTO, r.panorama, cli.LOMAG)
        assert len(kept["keys"]) >= 300
        assert _deg(kept["rays"], registration.directions(r, kept["uv"])).max() < 0.01


def test_a_direct_match_is_made_again_when_the_photo_s_image_changes(tmp_path, monkeypatch):
    home = _sphere(tmp_path, "h")
    at_home = _registration(home)
    seen = {cli.LOMAG: {"h": _views(home, at_home, _uv())}}
    loaded, matchers = _world(tmp_path, monkeypatch, [home], {PHOTO: _row(at_home)}, seen=seen)

    cli.match_prints()
    _image(seed=1)  # cropped otherwise since
    cli.match_prints()

    assert loaded == [cli.LOMAG, cli.LOMAG]


def test_disk_matches_a_photo_only_where_lomag_keeps_too_few_pairs(tmp_path, monkeypatch):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0)
    at_home, there = _registration(home), _registration(copy, heading=100.0)
    seen = {
        cli.LOMAG: {"h": _views(home, at_home, _uv())},  # blind in "c"
        cli.DISK: {"c": _views(copy, there, _uv())},
    }
    shown, copies = {PHOTO: _row(at_home)}, {PHOTO: [registration.to_json(there)]}
    loaded, matchers = _world(tmp_path, monkeypatch, [home, copy], shown, copies, seen)
    monkeypatch.setattr(cli.depth, "matched", lambda a, b, views: (np.zeros((0, 3)),) * 2)

    cli.match_prints()

    assert loaded == [cli.LOMAG, cli.DISK]
    assert not (cli.PRINT_MATCHES / cli.DISK / "pm_1__h.npz").exists()
    assert len(_direct(PHOTO, "c", cli.DISK)["keys"]) >= 300


def test_today_pairs_missing_between_a_home_and_its_copy_are_made_once(tmp_path, monkeypatch):
    home, copy = _sphere(tmp_path, "h"), _sphere(tmp_path, "c", azimuth=20.0)
    other = _sphere(tmp_path, "o", azimuth=50.0)
    at_home = _registration(home)
    seen = {cli.LOMAG: {p.id: _views(p, at_home, _uv()) for p in (home, copy, other)}}
    shown = {PHOTO: _row(at_home)}
    copies = {PHOTO: [registration.to_json(_registration(p)) for p in (copy, other)]}
    _world(tmp_path, monkeypatch, [home, copy, other], shown, copies, seen)
    turned = cli._levelled_name(_sphere(tmp_path, "o", azimuth=12.5))  # under another levelling
    kept = cli.PAIR_MATCHES / cli._pair_name(turned, cli._levelled_name(home))
    kept.parent.mkdir(parents=True)
    np.savez(kept, a=np.zeros((1, 3)), b=np.zeros((1, 3)))
    made = []

    def matched(a, b, views):
        made.append((a.id, b.id))
        return np.ones((7, 3)), np.ones((7, 3))

    monkeypatch.setattr(cli.depth, "matched", matched)

    cli.match_prints()
    cli.match_prints()

    assert made == [("h", "c")]
    path = cli.PAIR_MATCHES / cli._pair_name(cli._levelled_name(home), cli._levelled_name(copy))
    with np.load(path) as z:
        assert z["a"].shape == (7, 3) and z["a"].dtype == np.float32
