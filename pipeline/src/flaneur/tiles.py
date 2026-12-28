"""The site's data by area, so that a page loads the streets one walks, not all of Paris: an index
of every photo (what the plan draws), then a file a cell for the photos taken there, and one for
its panoramas and the photos placed in them. Made of walk.json and scene.json, which stay whole
for the pipeline.

    index.json                 {"grid": [lon, lat], "start",
                                "photos": [[id, lon, lat, heading, from, to, home]],
                                "files": {"walk": {cell: hash}, "scene": {cell: hash}}}
    walk/<cell>.<hash>.json    {"photos": […]}, as in walk.json
    scene/<cell>.<hash>.json   {"credits", "panoramas", "photos"}, as in scene.json but for links:
                               [id, bearing, metres], then the cell when it is another

`home`: the cell of the panorama the photo is placed in (none: not in 3D). A file is named by its
content: one changed is another file, those unchanged stay in the browsers' caches, and a page
open while the site is put online again never mixes two. The web's data.ts finds a cell as
cell() does, with the index's grid."""

import hashlib
import json
from collections import defaultdict
from math import floor
from pathlib import Path

from flaneur.sources import write_text

GRID = (0.0034, 0.00225)  # degrees east, north: about 250 m each way in Paris


def cell(place: dict) -> str:
    """The cell a place (as exported) is in."""
    return f"{floor(place['lon'] / GRID[0])}_{floor(place['lat'] / GRID[1])}"


def of_walk(photos: list[dict]) -> dict[str, dict]:
    """The photos of the walk by the cell they were taken in."""
    cells = defaultdict(lambda: {"photos": []})
    for p in photos:
        cells[cell(p)]["photos"].append(p)
    return dict(cells)


def of_scene(scene: dict, photos: list[dict]) -> dict[str, dict]:
    """The panoramas by cell, and the photos by the cell of their home, each with its images'
    sizes from the walk (one it no longer has, or no longer in 3D: left out)."""
    panoramas = scene["panoramas"]
    of = [cell(p) for p in panoramas]
    cells = defaultdict(lambda: {"credits": [], "panoramas": [], "photos": []})
    for here, p in zip(of, panoramas, strict=True):
        credits, credit = cells[here]["credits"], scene["credits"][p["credit"]]
        if credit not in credits:
            credits.append(credit)
        links = [
            [panoramas[i]["id"], b, d, *([] if of[i] == here else [of[i]])]
            for i, b, d in p["links"]
        ]
        found = {**p, "credit": credits.index(credit), "links": links}
        cells[here]["panoramas"].append(found)
    home = {p["id"]: c for p, c in zip(panoramas, of, strict=True)}
    images = {p["id"]: p["images"] for p in photos if p["in_3d"]}
    for p in scene["photos"]:
        if p["id"] in images:
            at = cells[home[p["shown"][0]["panorama"]]]
            at["photos"].append({**p, "images": images[p["id"]]})
    return dict(cells)


def index_of(photos: list[dict], streets: dict[str, dict]) -> dict:
    """What every page loads first (see the module's docstring), but the files' names;
    `streets`: see of_scene."""
    homes = {p["id"]: c for c, found in streets.items() for p in found["photos"]}

    def ways(p: dict) -> int:
        return sum(map(bool, p["links"].values())) + bool(p["today"])

    return {
        "grid": GRID,
        "start": max(photos, key=ways)["id"] if photos else None,  # where a walk begins best
        "photos": [
            [p["id"], p["lon"], p["lat"], p["heading"], *p["years"], homes.get(p["id"])]
            for p in photos
        ],
    }


def write(walk: dict, scene: dict, out_dir: Path) -> int:
    """Writes the cells into `out_dir`, then the index that names them, then removes those it no
    longer does; how many cells. In 3D: the photos both say so, one of them written since the
    other or not."""
    held = {p["id"] for p in scene["photos"]}
    photos = [{**p, "in_3d": p["in_3d"] and p["id"] in held} for p in walk["photos"]]
    streets = of_scene(scene, photos)
    files: dict[str, dict[str, str]] = {}
    for folder, cells in (("walk", of_walk(photos)), ("scene", streets)):
        files[folder] = {}
        for c, found in sorted(cells.items()):
            text = _compact(found)
            files[folder][c] = hashlib.sha256(text.encode()).hexdigest()[:8]
            path = out_dir / folder / f"{c}.{files[folder][c]}.json"
            if not path.exists():
                write_text(path, text)
    write_text(out_dir / "index.json", _compact({**index_of(photos, streets), "files": files}))
    for folder, named in files.items():
        kept = {f"{c}.{digest}.json" for c, digest in named.items()}
        for path in (out_dir / folder).glob("*.json"):
            if path.name not in kept:
                path.unlink()
    return sum(map(len, files.values()))


def _compact(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
