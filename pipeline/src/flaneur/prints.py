"""An old photo laid in a panorama as a flat print fitted to its own points there: pairs of a
point of the photo ([0, 1]², as its registration reads it: mirrored for a flipped photo) and the
direction it shows in the panorama's own picture; one 3×3 from the photo to those directions
(registration's matrix), or none. Tested blind on 35 photos new to the work (244 views): 83 %
judged fit to show, at home and elsewhere alike (plan 2026-12-01, section G of 2026-11-28).

The pairs come from three sources, each checked on its own (one homography within OUTLIER_DEG):
the placement's own points seen from this panorama, a direct match of the photo against it, and
the home panorama's pairs carried here through today's matches between the two (`carry`). Their
union (`dedupe`, in that order of trust), cut to the plate (`plate_cut`), is fitted in the
gnomonic plane at the points' mean direction, then at the plate's centre: robust least squares
(Huber, HUBER), weakly pulled toward a similarity (SIM_PULL), so a few bunched points do not
tilt the print. No fit under MIN_POINTS points, nor when the 3×3 folds the plate (part of it
behind the panorama)."""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from flaneur.crop import Crop

MIN_POINTS = 6  # pairs inside the plate a print is fitted from, at least
OWN_LEAST = 8  # the placement's own pairs on a panorama, agreeing, at least (else none)
DIRECT_LEAST = 6  # a direct match's pairs, agreeing, at least (else none)
OUTLIER_DEG = 1.0  # a pair farther than this from its source's homography is left out
AHEAD = 0.2  # a pair this far off its source's mean direction (cosine) is left out: behind
DEDUPE = 0.002  # a pair this close (share of the photo) to one already taken is left out
HUBER = 0.005  # gnomonic units (about 0.29°)
SIM_PULL = 3.0  # times √points: as weak per point whatever their number
FOLD_GRID = 9  # the plate's points (per side) checked to lie ahead
LEAN_MAX = 12.0  # degrees a print's side may lean off the vertical (blind check of 05/12)
LEAN_STEPS = 5  # the points along each side where it is measured
NEAR_DEG = 2.0  # today's matches this close to a home pair carry it
LOCAL_DEG = 0.5  # ... agreeing with one local homography within this
LOCAL_MIN = 6  # ... this many distinct ones at least
# the plate cut: the walk's framing less each side's uniform lines and its mount's edge
UNIFORM_STD, MARGIN_MAX, MARGIN_SAFE, LABEL_UP = 3.0, 0.12, 0.004, 0.035
EDGE_MAX, EDGE_STEP, PAPER_BRIGHTER = 0.2, 4.0, 10.0
SIDES = ("top", "bottom", "left", "right")
CARRIED = {"own_old": "carried_old_home", "own_new": "carried_new_home"}  # home pair -> carried


@dataclass(frozen=True)
class Pairs:
    uv: np.ndarray  # (n, 2) the photo's [0, 1]², as its registration reads it
    rays: np.ndarray  # (n, 3) unit directions in a panorama's own picture
    source: np.ndarray  # (n,) where each pair comes from (str)

    def __len__(self) -> int:
        return len(self.uv)

    def __getitem__(self, keep: np.ndarray) -> "Pairs":
        return Pairs(self.uv[keep], self.rays[keep], self.source[keep])

    def mirrored(self) -> "Pairs":
        """The pairs of a flipped photo, as its registration reads it."""
        return Pairs(np.column_stack([1 - self.uv[:, 0], self.uv[:, 1]]), self.rays, self.source)


@dataclass(frozen=True)
class TodayPairs:
    a: np.ndarray  # (n, 3) today's matches seen from one panorama (its own directions)
    b: np.ndarray  # (n, 3) the same, seen from the other


@dataclass(frozen=True)
class Cut:
    plate: Crop | None  # the scan's share shown (none: cut to nothing)
    label: Crop | None  # a caption never drawn

    def mirrored(self) -> "Cut":
        """The cut as a flipped photo's registration reads it."""

        def flip(box: Crop | None) -> Crop | None:
            return box and (round(1 - box[2], 6), box[1], round(1 - box[0], 6), box[3])

        return Cut(flip(self.plate), flip(self.label))

    @staticmethod
    def drawn(kept: dict | None, framed: tuple, flipped: bool = False) -> "Cut":
        """What of a photo the 3D walk draws: the cut its prints were fitted on (`kept`, as
        tirages keeps them), else the walk's `framed` plate and label (none: the whole photo);
        as a flipped photo's registration reads it when `flipped`."""
        boxes = (kept.get("plate"), kept.get("label")) if kept else framed
        found = Cut(*(tuple(box) if box else None for box in boxes))
        return found.mirrored() if flipped else found


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _frame_at(c: np.ndarray) -> np.ndarray:
    """A frame whose third axis is `c`, its first level (when `c` is not straight up)."""
    c = _unit(np.asarray(c, float))
    e1 = np.cross(c, [0.0, 0.0, 1.0])
    e1 = _unit(e1) if np.linalg.norm(e1) > 1e-6 else np.array([1.0, 0.0, 0.0])
    return np.column_stack([e1, np.cross(c, e1), c])


def _gnomonic(frame: np.ndarray, d: np.ndarray) -> np.ndarray:
    local = d @ frame
    with np.errstate(divide="ignore", invalid="ignore"):
        return local[:, :2] / local[:, 2:]


def _apply(h: np.ndarray, xy: np.ndarray) -> np.ndarray:
    p = np.column_stack([xy, np.ones(len(xy))]) @ h.T
    return p[:, :2] / p[:, 2:]


def agreeing_rows(pairs: Pairs, least: int, keys: np.ndarray | None = None) -> np.ndarray | None:
    """The rows of the pairs ahead that one homography (MAGSAC, in the gnomonic plane at their
    mean direction) holds within OUTLIER_DEG; None under `least` of them. `keys`: the detail
    each pair was matched from (a matcher's), only its first pair kept."""
    rows = np.arange(len(pairs))
    if keys is not None and len(keys):
        rows = np.sort(np.unique(keys, return_index=True)[1])
    if len(rows) < least:
        return None
    rays = _unit(pairs.rays[rows])
    mean = _unit(rays.mean(axis=0))
    g = _gnomonic(_frame_at(mean), rays)
    keep = np.isfinite(g).all(axis=1) & (rays @ mean > AHEAD)
    rows, g = rows[keep], g[keep]
    if len(rows) < least:
        return None
    _, mask = cv2.findHomography(
        pairs.uv[rows].astype(np.float64),
        g.astype(np.float64),
        cv2.USAC_MAGSAC,
        math.tan(math.radians(OUTLIER_DEG)),
    )
    if mask is None or mask.sum() < least:
        return None
    return rows[mask.ravel().astype(bool)]


def agreeing(pairs: Pairs, least: int, keys: np.ndarray | None = None) -> Pairs | None:
    """The pairs that agree (see agreeing_rows), their rays made unit; None under `least`."""
    rows = agreeing_rows(pairs, least, keys)
    return (
        None if rows is None else Pairs(pairs.uv[rows], _unit(pairs.rays[rows]), pairs.source[rows])
    )


def direct(lomag: Pairs | None, disk: Pairs | None) -> Pairs | None:
    """A photo's direct pairs on a panorama, of its two matches' agreeing ones: LoMa-G's where
    OWN_LEAST agree, else the larger (LoMa-G's on a tie); None without either."""
    if lomag is not None and len(lomag) >= OWN_LEAST:
        return lomag
    return max((p for p in (lomag, disk) if p is not None), key=len, default=None)


def dedupe(*parts: Pairs) -> Pairs:
    """The pairs of `parts`, in that order of trust: one within DEDUPE of a point already taken
    is left out."""
    uv, rays, source = np.empty((0, 2)), np.empty((0, 3)), np.empty(0, str)
    for p in parts:
        if not len(p):
            continue
        if len(uv):
            p = p[cKDTree(uv).query(p.uv, k=1)[0] > DEDUPE]
        uv, rays = np.vstack([uv, p.uv]), np.vstack([rays, p.rays])
        source = np.concatenate([source, p.source])
    return Pairs(uv, rays, source)


def _distinct(rounded: np.ndarray) -> int:
    return len(np.unique(rounded, axis=0))


def carry(home: Pairs, today: TodayPairs) -> Pairs:
    """The home's pairs carried to another panorama: each direction through one homography of
    today's matches within NEAR_DEG of it (MAGSAC within LOCAL_DEG), kept where LOCAL_MIN
    distinct matches agree; its source renamed as CARRIED says (a home pair is `own_old` or
    `own_new`)."""
    unknown = set(home.source) - set(CARRIED)
    if unknown:
        raise ValueError(f"home pairs carried from {sorted(unknown)}: only {sorted(CARRIED)}")
    today = TodayPairs(_unit(today.a), _unit(today.b))
    tree = cKDTree(today.a)
    ra, rb = np.round(today.a, 4), np.round(today.b, 4)
    chord = 2 * math.sin(math.radians(NEAR_DEG) / 2)
    tol = math.tan(math.radians(LOCAL_DEG))
    out = np.full((len(home), 3), np.nan)
    for i, d in enumerate(_unit(home.rays)):
        near = tree.query_ball_point(d, chord)
        a, b = today.a[near], today.b[near]
        if len(near) < LOCAL_MIN or min(_distinct(ra[near]), _distinct(rb[near])) < LOCAL_MIN:
            continue
        xa = _gnomonic(_frame_at(d), a)
        to = _frame_at(_unit(b.mean(axis=0)))
        xb = _gnomonic(to, b)
        h, _ = cv2.findHomography(xa, xb, cv2.USAC_MAGSAC, tol)
        if h is None:
            continue
        inl = np.linalg.norm(_apply(h, xa) - xb, axis=1) <= tol
        kept = np.asarray(near)[inl]
        if not inl.any() or min(_distinct(ra[kept]), _distinct(rb[kept])) < LOCAL_MIN:
            continue
        out[i] = _unit(to @ [h[0, 2] / h[2, 2], h[1, 2] / h[2, 2], 1.0])  # where d itself goes
    ok = np.isfinite(out).all(axis=1)
    return Pairs(home.uv[ok], out[ok], np.array([CARRIED[s] for s in home.source[ok]], object))


def points_at(
    own_old: Pairs | None,
    own_new: Pairs | None,
    home: Pairs | None = None,
    today: TodayPairs | None = None,
) -> Pairs:
    """A photo's pairs on a panorama, in order of trust (see dedupe): its own (its placement's,
    then its direct match's), then, on a panorama it is carried to, its `home`'s pairs carried
    through `today`'s matches between the two (see carry), the placement's first."""
    parts = [p for p in (own_old, own_new) if p is not None]
    if home is not None and today is not None and len(home):
        carried = carry(home, today)
        parts += [carried[carried.source == s] for s in CARRIED.values()]
    return dedupe(*parts)


def _fit_once(xy: np.ndarray, rays: np.ndarray, c: np.ndarray) -> np.ndarray | None:
    """The 3×3 from the photo (pixel-proportional) to world directions, fitted in the gnomonic
    plane at `c`; None when the points span nothing (no similarity through them)."""
    frame = _frame_at(c)
    g = _gnomonic(frame, rays)
    z, gz = xy[:, 0] + 1j * xy[:, 1], g[:, 0] + 1j * g[:, 1]
    (a0, b0), *_ = np.linalg.lstsq(np.column_stack([z, np.ones(len(z))]), gz, rcond=None)
    start = np.array([a0.real, -a0.imag, b0.real, a0.imag, a0.real, b0.imag, 0.0, 0.0])
    scale, pull = abs(a0), SIM_PULL * math.sqrt(len(xy))
    if not scale > 1e-9:
        return None
    xy1 = np.column_stack([xy, np.ones(len(xy))])

    def off(t: np.ndarray) -> np.ndarray:
        p = xy1 @ np.append(t, 1.0).reshape(3, 3).T
        e = (p[:, :2] / p[:, 2:] - g).ravel() / HUBER
        similar = [(t[0] - t[4]) / scale, (t[1] + t[3]) / scale, t[6], t[7]]
        return np.r_[e, pull * np.array(similar)]

    found = least_squares(off, start, loss="huber", f_scale=1.0, x_scale="jac")
    return frame @ np.append(found.x, 1.0).reshape(3, 3)


def folds(m: np.ndarray, plate: Crop, centre: np.ndarray | None = None) -> bool:
    """Whether the plate crosses the 3×3's horizon: part of it on the far side of `centre`
    (by default the direction of its centre)."""
    x0, y0, x1, y1 = plate
    if centre is None:
        centre = m @ [(x0 + x1) / 2, (y0 + y1) / 2, 1.0]
    u, v = np.meshgrid(np.linspace(x0, x1, FOLD_GRID), np.linspace(y0, y1, FOLD_GRID))
    d = np.column_stack([u.ravel(), v.ravel(), np.ones(u.size)]) @ m.T
    return bool((d @ centre <= 1e-6 * np.linalg.norm(centre)).any())


def leans(m: np.ndarray, plate: Crop) -> float:
    """How far (degrees) a print leans: the largest angle, at LEAN_STEPS points down each of
    the plate's left and right sides, between the photo's up there and the world's vertical
    (`m`: the photo's [0, 1]² to level world directions)."""
    x0, y0, x1, y1 = plate
    centre = m @ [(x0 + x1) / 2, (y0 + y1) / 2, 1.0]
    eps = 0.01 * (y1 - y0)
    up, most = np.array([0.0, 0.0, 1.0]), 0.0
    for x in (x0, x1):
        for y in np.linspace(y0 + eps, y1 - eps, LEAN_STEPS):
            d = _unit(np.array([[x, y, 1.0], [x, y - eps, 1.0], [x, y + eps, 1.0]]) @ m.T)
            a, above, below = d * np.sign(d @ centre)[:, None]
            side = above - below - ((above - below) @ a) * a
            vertical = up - (up @ a) * a
            if np.linalg.norm(side) < 1e-12 or np.linalg.norm(vertical) < 1e-9:
                continue  # looking straight up or down: no vertical to lean from
            cos = _unit(side) @ _unit(vertical)
            most = max(most, math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0)))))
    return most


def fit_print(pairs: Pairs, plate: Crop, aspect: np.ndarray, axes: np.ndarray) -> np.ndarray | None:
    """The registration's matrix (the photo's [0, 1]² to the panorama's own directions) of the
    print fitted to the pairs inside the plate; `aspect` the scan's [width, height] over its
    longer side, `axes` the panorama's levelling (own = axes @ world). None under MIN_POINTS
    pairs or when it folds the plate."""
    x0, y0, x1, y1 = plate
    u, v = pairs.uv[:, 0], pairs.uv[:, 1]
    pairs = pairs[(u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)]
    if len(pairs) < MIN_POINTS:
        return None
    rays = _unit(pairs.rays @ axes)  # to the world: level, as the fit was tested
    xy = pairs.uv * aspect
    s = np.diag([aspect[0], aspect[1], 1.0])
    mean = _unit(rays.mean(axis=0))
    mid = [(x0 + x1) / 2, (y0 + y1) / 2, 1.0]
    first = _fit_once(xy, rays, mean)
    if first is None:
        return None
    centre = first @ s @ mid
    centre = _unit(centre * np.sign(centre @ mean))
    m = _fit_once(xy, rays, centre) @ s
    m = m * np.sign((m @ mid) @ centre)
    if folds(m, plate, centre):  # against the first fit's centre, as tested
        return None
    return axes @ m


def on_plate(plate: Crop, uv: np.ndarray) -> np.ndarray:
    """Which points (shares of the photo) fall on its plate, edges included."""
    x0, y0, x1, y1 = plate
    return (uv[:, 0] >= x0) & (uv[:, 0] <= x1) & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)


def fit_on_plate(
    pairs: Pairs, plate: Crop, aspect: np.ndarray, axes: np.ndarray
) -> tuple[np.ndarray | None, Pairs, str | None]:
    """A print fitted to the pairs inside its plate (see fit_print; `aspect`: the
    scan's, `axes`: the panorama's levelling as the walk takes it), those pairs, and why
    there is none: under MIN_POINTS of them, when it folds or when it leans more than LEAN_MAX
    (see leans)."""
    inside = pairs[on_plate(plate, pairs.uv)]
    if len(inside) < MIN_POINTS:
        return None, inside, f"{len(inside)} points sur le tirage"
    if (m := fit_print(pairs, plate, aspect, axes)) is None:
        return None, inside, "le tirage se replie"
    if (lean := leans(axes.T @ m, plate)) > LEAN_MAX:
        return None, inside, f"le tirage penche de {lean:.1f}° (plus de {LEAN_MAX:.0f}°)"
    return m, inside, None


def plate_cut(
    scan: np.ndarray,
    framing: Crop | None,
    label: Crop | None,
    override: dict[str, int] | None = None,
) -> Cut:
    """What of a scan (BGR) a print shows: the walk's `framing` (None: the whole scan) less, on
    each side, its uniform lines (grey deviation under UNIFORM_STD across the side's middle
    80 %, at most MARGIN_MAX of it, plus MARGIN_SAFE) and its mount (the strongest line step
    within EDGE_MAX of the side, EDGE_STEP × the median step, the paper outside brighter by
    PAPER_BRIGHTER), or the mount's edge set by eye in `override` (pixels in from that side);
    the `label` raised by LABEL_UP and reaching the plate's bottom. None left (the sides'
    cuts overlap): no plate, no label."""
    hs, ws = scan.shape[:2]
    fx0, fy0, fx1, fy1 = framing or (0.0, 0.0, 1.0, 1.0)
    x0, y0, x1, y1 = round(fx0 * ws), round(fy0 * hs), round(fx1 * ws), round(fy1 * hs)
    framed = scan[y0:y1, x0:x1]
    grey = (cv2.cvtColor(framed, cv2.COLOR_BGR2GRAY) if framed.ndim == 3 else framed).astype(float)
    lines = {"top": grey, "bottom": grey[::-1], "left": grey.T, "right": grey.T[::-1]}
    cut = {}
    for side in SIDES:
        rows = lines[side]
        length, n = rows.shape
        mid = rows[:, int(0.1 * n) : int(0.9 * n)]
        top = int(MARGIN_MAX * length)
        std = mid[:top].std(axis=1)
        safe = round(MARGIN_SAFE * length)
        k = 0
        while k < top and std[k] < UNIFORM_STD:
            k += 1
        k = min(top, k + (safe if k else 0))
        step = np.abs(np.diff(mid[: int(EDGE_MAX * length) + 1], axis=0)).mean(axis=1)
        edge = 0
        if len(step) > 2:  # a side long enough to show a mount
            e = int(np.argmax(step[2:])) + 2
            inside = mid[e + 3 : e + 3 + max(10, e)]
            mount = (
                len(inside)
                and step[e] > EDGE_STEP * np.median(step)
                and mid[:e].mean() > inside.mean() + PAPER_BRIGHTER
            )
            edge = e + 1 + safe if mount else 0
        cut[side] = max(k, (override or {}).get(side, edge))
    plate = (
        round((x0 + cut["left"]) / ws, 4),
        round((y0 + cut["top"]) / hs, 4),
        round((x1 - cut["right"]) / ws, 4),
        round((y1 - cut["bottom"]) / hs, 4),
    )
    if plate[2] <= plate[0] or plate[3] <= plate[1]:  # margins and edges set by eye overlap
        return Cut(None, None)
    if label:
        label = (
            round(min(label[0], plate[0]), 4),
            round(max(0.0, label[1] - LABEL_UP), 4),
            round(label[2], 4),
            round(max(label[3], plate[3]), 4),
        )
    return Cut(plate, label)
