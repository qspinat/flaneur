"""Makes what tests/visual/walk3d.mjs checks a panorama holding several photos against: four
boards (red, green, blue, yellow and white) registered on a leaning panorama of the pilot, each
over part of the others: the red one at its home, the others carried there from homes farther
and farther; and the pipeline's drawing of them in a view, in the order the walk draws them
(the farthest carried first, the home on top), soft edged and hard edged; written to the
folder given (nothing in the site's data). Run with the pipeline's environment:
    cd pipeline && uv run python ../web/tests/visual/prints_fixture.py <folder> [fov]"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from fixture_common import OPENING_FOV, board, laid, pilot

from flaneur import match, registration

out = Path(sys.argv[1])
fov = float(sys.argv[2]) if len(sys.argv) > 2 else OPENING_FOV
p, axes, equirect, red = pilot(out)
side = 640
spread = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9], [0.5, 0.4], [0.3, 0.7]])
# id, colour (BGR), where it lies in the view (x, y of its corner, its width: shares), metres
# from its home (0: this is its home)
boards = [
    ("test:home", "red", (0, 0, 255), (0.28, 0.30, 0.42), 0.0),
    ("test:near", "green", (0, 200, 0), (0.40, 0.42, 0.40), 8.0),
    ("test:middle", "blue", (255, 0, 0), (0.14, 0.46, 0.40), 21.0),
    ("test:far", "yellow", (0, 255, 255), (0.34, 0.12, 0.40), 40.0),
]
photos, drawn = [], []
for i, (photo_id, colour, bgr, (x, y, w), metres) in enumerate(boards):
    h = np.array([[w, 0.03 * i, x], [-0.02 * i, w * 0.75, y], [0.0001 * i, 0.0002, 1.0]])
    r, _ = registration.fit(
        spread * [800, 600],
        cv2.perspectiveTransform(spread[None], h)[0] * side,
        (600, 800),
        side,
        p.id,
        registration.ViewOf(heading=140.0),
        axes,
    )
    image = red if colour == "red" else board(bgr)
    name = f"{colour}.png"
    cv2.imwrite(str(out / name), image)
    here = {"panorama": p.id, "registration": registration.to_json(r), "strength": 1}
    shown = (
        [{**here, "metres": 0}]
        if not metres
        else [
            {**here, "panorama": "elsewhere", "metres": 0},
            {**here, "metres": metres},
        ]
    )
    photos.append({"id": photo_id, "image": name, "colour": colour, "shown": shown})
    drawn.append((metres, image, r))
seen = registration.ViewOf(heading=140.0, pitch=0.0, fov=fov)  # as "En 3D" opens it
view = match.perspective(equirect, axes, seen.heading, seen.fov, side, seen.pitch)
order = sorted(drawn, key=lambda d: -d[0] if d[0] else 1.0)  # the farthest first, the home last
soft, hard = laid(view, [(image, r) for _, image, r in order], axes, seen)
cv2.imwrite(str(out / "expected.png"), soft)
cv2.imwrite(str(out / "expected_hard.png"), hard)
json.dump(
    {"panorama": p.id, "lon": p.lon, "lat": p.lat, "heading": seen.heading, "photos": photos},
    (out / "fixture.json").open("w"),
)
print(out)
