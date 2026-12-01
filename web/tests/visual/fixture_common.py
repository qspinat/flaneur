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


def board(colour=(0, 0, 255)) -> np.ndarray:
    """A board of `colour` (BGR) and white squares, 600 × 800."""
    white = (np.indices((600, 800)).sum(0) // 50 % 2).astype(bool)
    found = np.empty((600, 800, 3), np.uint8)
    found[white], found[~white] = 255, colour
    return found


def laid(view: np.ndarray, photos, axes, seen) -> tuple[np.ndarray, np.ndarray]:
    """The view with the photos ((board, registration), the last on top) laid as the pipeline
    lays them (registration.composite): with their soft edge, and with a hard one."""
    soft, hard = view, view
    for image, r in photos:
        soft = registration.composite(soft, image, r, seen, axes)
        edge, registration.SOFT_EDGE = registration.SOFT_EDGE, 1e-9
        hard = registration.composite(hard, image, r, seen, axes)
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
