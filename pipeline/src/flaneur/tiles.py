"""The site's data by area, so that a page loads the streets one walks, not all of Paris: an index
of every photo (what the plan draws), then a file a cell for the photos taken there, and one for
its panoramas and the photos placed in them. Made of walk.json and scene.json, which stay whole
for the pipeline.

    index.json          {"version", "start", "photos": [[id, lon, lat, heading, from, to, home]],
                         "streets": [cell, …]}
    walk/<cell>.json    {"version", "photos"}, as in walk.json
    scene/<cell>.json   {"version", "credits", "panoramas", "photos"}, as in scene.json but for links:
                         [index in the cell, bearing, metres], or [index, bearing, metres, cell]

`home`: the cell of the panorama the photo is placed in (none: not in 3D). The web's data.ts
finds a cell as cell() does."""

import hashlib
import json
from collections import defaultdict
from math import floor
from pathlib import Path

from flaneur.sources import write_text

CELL_LON, CELL_LAT = 0.0034, 0.00225  # degrees: about 250 m each way in Paris
DIRECTIONS = ("forward", "back", "left", "right")


def cell(lon: float, lat: float) -> str:
    """The cell a place (as exported) is in."""
    return f"{floor(lon / CELL_LON)}_{floor(lat / CELL_LAT)}"


def of_walk(photos: list[dict]) -> dict[str, dict]:
    """The photos of the walk by the cell they were taken in."""
    cells = defaultdict(list)
    for p in photos:
        cells[cell(p["lon"], p["lat"])].append(p)
    return {c: {"photos": found} for c, found in cells.items()}


def of_scene(scene: dict, photos: list[dict]) -> dict[str, dict]:
    """The panoramas by cell, each link by its panorama's place in its own cell, and the photos
    by the cell of their home (each with its images' sizes, from the walk's)."""
    panoramas = scene["panoramas"]
    of = [cell(p["lon"], p["lat"]) for p in panoramas]
    cells: dict[str, dict] = {}
    place = []  # each panorama's index in its cell
    for c in of:
        found = cells.setdefault(c, {"credits": [], "panoramas": [], "photos": []})
        place.append(len(found["panoramas"]))
        found["panoramas"].append(None)
    for n, p in enumerate(panoramas):
        here = cells[of[n]]
        credit = scene["credits"][p["credit"]]
        if credit not in here["credits"]:
            here["credits"].append(credit)
        links = [
            [place[i], b, d] if of[i] == of[n] else [place[i], b, d, of[i]]
            for i, b, d in p["links"]
        ]
        here["panoramas"][place[n]] = {
            **p,
            "credit": here["credits"].index(credit),
            "links": links,
        }
    home = {p["id"]: c for p, c in zip(panoramas, of, strict=True)}
    images = {p["id"]: p["images"] for p in photos}
    for p in scene["photos"]:
        at = cells[home[p["shown"][0]["panorama"]]]
        at["photos"].append({**p, "images": images.get(p["id"])})
    return cells


def index_of(photos: list[dict], scene: dict) -> dict:
    """What every page loads first (see the module's docstring)."""
    at = {p["id"]: cell(p["lon"], p["lat"]) for p in scene["panoramas"]}
    homes = {p["id"]: at[p["shown"][0]["panorama"]] for p in scene["photos"]}

    def ways(p: dict) -> int:
        return sum(bool(p["links"][d]) for d in DIRECTIONS) + bool(p["today"])

    return {
        "start": max(photos, key=ways)["id"] if photos else None,  # where a walk begins best
        "photos": [
            [p["id"], p["lon"], p["lat"], p["heading"], *p["years"], homes.get(p["id"])]
            for p in photos
        ],
        "streets": sorted(set(at.values())),
    }


def write(walk: dict, scene: dict, out_dir: Path) -> int:
    """Writes the index and the cells into `out_dir`, those of no use any more removed; how many
    cells. Each says the `version` (of all their content) the index says: a page left open while
    another is put online sees that they differ, and starts again (data.ts)."""
    photos = walk["photos"]
    folders = {"walk": of_walk(photos), "scene": of_scene(scene, photos)}
    index = index_of(photos, scene)
    version = hashlib.sha256(_compact([folders, index]).encode()).hexdigest()[:8]
    for folder, cells in folders.items():
        for c, found in cells.items():
            write_text(out_dir / folder / f"{c}.json", _compact({"version": version, **found}))
        for path in (out_dir / folder).glob("*.json"):
            if path.stem not in cells:
                path.unlink()
    write_text(out_dir / "index.json", _compact({"version": version, **index}))
    return sum(map(len, folders.values()))


def _compact(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
