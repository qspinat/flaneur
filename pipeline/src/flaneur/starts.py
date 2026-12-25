"""Where to look first for a photo's camera: the panorama most like it, among those of the place
its caption names. Pictures are described by MegaLoc (Berton and Masone, 2025; MIT), a model
made to recognise a place from another picture of it; the caption picks the street, the model
where along it and which way.

Measured on 98 photos whose camera is known (24/12/2026): the first panorama within 25 m of it for
65 % (the caption's own place: 46 %, one of the street at random: 18 %), its direction 13° off
at the median. A start, never a placement: its likeness does not tell the wrong ones."""

import functools
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import cv2
import httpx
import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from flaneur import match
from flaneur.sources import download, pinned_file

# the model as published in ONNX, at a fixed revision: the same answers as with its own code
REVISION = "a0f34722c4297ff787e022433799250180860af7"
URL = f"https://huggingface.co/gberton/MegaLoc/resolve/{REVISION}/megaloc.onnx"
SHA256 = "9304d7d2473b006d2664736b5c56135c8404ff351d4592cfd9dcb4d7e8f12355"
SIDE = 322  # the pictures it reads, in pixels
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
SPREAD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

HEADINGS = tuple(range(0, 360, 45))  # a panorama is described by its views facing these
VIEW_FOV = 75.0
VIEW_PITCH = 8.0  # a little up, as streets were photographed
AROUND_M = 60.0  # how far from a point (a door, a corner, the museum's position)
BESIDE_M = 40.0  # how far from the footprint of a street, when only the street is known


# Likely enough to show the photo there, as approximate. Of 100 around Odéon looked at: at this
# likeness or more, 20 of 34 surely there and 1 no street view; under it, 7 of 66 and 22.
LIKELY = 0.2


class Start(NamedTuple):
    """The panorama most like a photo: its place in `panoramas` as given, which way it looks
    most like it (degrees), and how much (the cosine of their descriptors)."""

    panorama: int
    heading: float
    likeness: float


class Describer:
    """MegaLoc, kept in `folder` (fetched once, its SHA-256 pinned), run on the processor: the
    graphics chip stays free, and its descriptors do not depend on the machine."""

    def __init__(self, folder: Path):
        self.folder = folder

    @functools.cached_property
    def session(self):
        import onnxruntime

        with httpx.Client(timeout=600, follow_redirects=True) as client:
            path = pinned_file(
                self.folder / "megaloc.onnx",
                SHA256,
                lambda part: download(client, URL, part),
                URL,
            )
        return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def __call__(self, pictures: Sequence[np.ndarray]) -> np.ndarray:
        """Each picture (BGR) as a row of length 1: two alike have a high product."""
        small = [cv2.resize(p, (SIDE, SIDE), interpolation=cv2.INTER_AREA) for p in pictures]
        read = [cv2.cvtColor(p, cv2.COLOR_BGR2RGB) for p in small]
        batch = np.stack(read).transpose(0, 3, 1, 2).astype(np.float32) / 255
        name = self.session.get_inputs()[0].name
        return self.session.run(None, {name: (batch - MEAN) / SPREAD})[0]


def views(picture: np.ndarray, axes: np.ndarray) -> list[np.ndarray]:
    """The views a panorama (`picture`, levelled by `axes`) is described by, one a heading."""
    return [
        match.perspective(picture, axes, heading, fov=VIEW_FOV, side=480, pitch=VIEW_PITCH)
        for heading in HEADINGS
    ]


def searched(point: BaseGeometry | None, street: BaseGeometry | None) -> BaseGeometry | None:
    """Where a photo is looked for (Lambert-93): around its point, else along its street."""
    if point is not None:
        return point.buffer(AROUND_M)
    return None if street is None else street.buffer(BESIDE_M)


def mark(where: BaseGeometry | None) -> str:
    """What a start was looked for within, hashed (to the metre): found elsewhere, it is stale."""
    if where is None:
        return ""
    return hashlib.sha256(shapely.set_precision(where, 1.0).normalize().wkb).hexdigest()[:16]


def inside(where: BaseGeometry, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Which panoramas (by index) stand in `where`."""
    return np.flatnonzero(shapely.contains_xy(where, xs, ys))


def most_alike(photo: np.ndarray, panoramas: Sequence[np.ndarray]) -> Start | None:
    """The panorama (each: a descriptor a heading) most like a photo's descriptor."""
    if not len(panoramas):
        return None
    alike = np.stack(panoramas).astype(np.float32) @ photo.astype(np.float32)
    n, facing = np.unravel_index(int(alike.argmax()), alike.shape)
    return Start(int(n), float(HEADINGS[facing]), float(alike[n, facing]))
