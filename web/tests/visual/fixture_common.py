"""What the 3D walk's checks in a browser share (alignment_fixture.py, prints_fixture.py): the
pilot's leaning panorama, copied, and boards (a colour and white) laid in it, written to `out`;
the pipeline's drawing of photos in a view, its soft edge and without it."""

import shutil
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from flaneur import cli, db, match, panoramas, registration

# The 3D walk's opening view: Photo Sphere Viewer's defaultZoomLvl 30 (web/src/sphere/main3d.ts)
# between its default widest 90° and narrowest 30°: 90 - 0.30 * (90 - 30).
OPENING_FOV = 72.0
LEANING = "cf6f0374-23bf-4944-95ac-399b90d77007"  # leans 7°, 8°


HIDDEN = (255, 0, 255)  # magenta: a scan's margin and its label, never to be drawn
PLATE = (0.06, 0.08, 0.94, 0.92)  # the plate a board is cut to: a margin all round


def board(colour=(0, 0, 255), plate=PLATE, label=None) -> np.ndarray:
    """A board of `colour` (BGR) and white stripes, 600 × 800: magenta outside its `plate` and
    on its `label` (shares of it)."""
    white = (np.indices((600, 800)).sum(0) // 50 % 2).astype(bool)
    found = np.empty((600, 800, 3), np.uint8)
    found[white], found[~white] = 255, colour
    rows, columns = np.indices((600, 800)) + 0.5
    u, v = columns / 800, rows / 600

    def on(box) -> np.ndarray:
        return (u >= box[0]) & (u <= box[2]) & (v >= box[1]) & (v <= box[3])

    found[~on(plate) | (on(label) if label else False)] = HIDDEN
    return found


def mirrored(box):
    """A box of a scan, as a flipped photo's registration reads it."""
    return box and (1 - box[2], box[1], 1 - box[0], box[3])


def laid(view: np.ndarray, photos, axes, seen) -> tuple[np.ndarray, np.ndarray]:
    """The view with the photos ((scan, registration, plate, label, flipped), the last on top)
    laid as the pipeline lays them (registration.composite, a flipped one mirrored): with
    their soft edge, and with a hard one."""
    soft, hard = view, view
    for image, r, plate, label, flipped in photos:
        if flipped:
            image, plate, label = (
                np.ascontiguousarray(image[:, ::-1]),
                mirrored(plate),
                mirrored(label),
            )
        soft = registration.composite(soft, image, r, seen, axes, plate, label)
        edge, registration.SOFT_EDGE = registration.SOFT_EDGE, 1e-9
        hard = registration.composite(hard, image, r, seen, axes, plate, label)
        registration.SOFT_EDGE = edge
    return soft, hard


def pilot(out: Path):
    """The leaning panorama (as lined up), its axes and picture, and the red board."""
    out.mkdir(parents=True, exist_ok=True)
    with closing(db.connect(cli.DB_PATH)) as conn:
        pictures = cli._lined_up(panoramas.load(conn))
    p = next(q for q in pictures if q.id == LEANING)
    axes = match.camera_axes(p.azimuth or 0.0, p.pitch, p.roll)
    equirect = cv2.imread(str(cli.PANORAMAS / f"{p.id}.jpg"))
    shutil.copy(cli.PANORAMAS / f"{p.id}.jpg", out / "panorama.jpg")
    red = board()
    cv2.imwrite(str(out / "board.png"), red)
    return p, axes, equirect, red
