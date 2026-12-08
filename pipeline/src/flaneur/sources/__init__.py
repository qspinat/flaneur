"""Archive sources. Each module exposes `harvest(client, cache_dir) -> Iterator[Photo]`."""

import glob
import hashlib
import json
import math
import os
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

if TYPE_CHECKING:
    import httpx


def write_atomic(path: Path, write: Callable[[BinaryIO], None]) -> None:
    """Write a file whole, then name it: an interrupted write never leaves a truncated one, and
    two processes writing it at once each name a whole draft of their own (the last wins)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for left in path.parent.glob(f"{glob.escape(path.name)}.*-*.tmp"):  # a writer killed
        pid = left.name[len(path.name) + 1 :].split("-")[0]
        if pid.isdigit() and not _alive(int(pid)):
            left.unlink(missing_ok=True)
    draft = path.with_name(f"{path.name}.{os.getpid()}-{secrets.token_hex(4)}.tmp")  # its own
    try:
        with draft.open("wb") as out:
            write(out)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def _alive(pid: int) -> bool:
    """Whether a process runs with this id."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's
        return True
    return True


MODELS_OFFLINE = "FLANEUR_MODELS_OFFLINE"  # set (the night's steps): no model is downloaded


class ModelMissing(RuntimeError):
    """A model's file missing while models are offline (refused, never downloaded), or a
    pinned file refused (ModelRefused). It fails the whole step, never one panorama or photo
    (a model missing for one is for all)."""

    def __init__(self, missing: object):
        super().__init__(f"modèle absent, hors ligne ({MODELS_OFFLINE}) : {missing}")


class ModelRefused(ModelMissing):
    """A pinned file (see pinned_file) other than its SHA-256 says: refused, and as a model
    missing, it fails the whole step."""

    def __init__(self, said: str):
        RuntimeError.__init__(self, said)


def models_offline() -> bool:
    """Whether models must not be downloaded (MODELS_OFFLINE set to 1, true or yes)."""
    return os.environ.get(MODELS_OFFLINE, "").strip().lower() in ("1", "true", "yes")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned_file(
    path: Path, digest: str, download: Callable[[Path], None], source: str = ""
) -> Path:
    """`path`, fetched once by `download(part)` (from `source`, named if an error) and kept
    only if its SHA-256 is `digest`; one fetched or kept other than that is refused (to delete
    by hand), failing the whole step (ModelRefused). Models offline (see models_offline), one
    missing is refused (ModelMissing): only the night sets it, where what is pinned is a model
    (DISK's, LoMa-G's weights)."""
    if not path.exists():
        if models_offline():
            raise ModelMissing(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.part")
        download(part)
        if sha256(part) != digest:
            part.unlink()
            raise ModelRefused(f"{source or path.name} : SHA-256 inattendu, non gardé")
        part.replace(path)
    elif sha256(path) != digest:
        raise ModelRefused(f"{path} : SHA-256 inattendu, refusé (à effacer)")
    return path


def write_text(path: Path, text: str) -> None:
    write_atomic(path, lambda out: out.write(text.encode()))


def append_row(path: Path, row: dict) -> dict:
    """Append a row to a JSON-lines file (the overrides: hand decisions), stamped with when."""
    row = {**row, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def number(value: Any) -> bool:
    """Whether a value a page sent is a finite number (not a bool, a text, NaN or infinity)."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def seconds_taken(seconds: Any) -> float:
    """The seconds the user took on a decision, checked (a page sends them)."""
    if not number(seconds) or seconds < 0:
        raise ValueError("les secondes sont un nombre positif")
    return round(float(seconds), 1)


def rows(path: Path) -> list[dict]:
    """The rows of a JSON-lines file (none when it does not exist yet), in the order written."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, data: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False))


def download(client: "httpx.Client", url: str, path: Path) -> None:
    """What `url` serves, written into `path` as it comes (followed through redirects)."""
    with client.stream("GET", url, follow_redirects=True) as response:
        response.raise_for_status()
        with path.open("wb") as out:
            for chunk in response.iter_bytes():
                out.write(chunk)


def median(values: list[float]) -> float:
    """The median of `values`, 0 when there are none."""
    import numpy as np  # here: most readers of sources need no numpy

    return float(np.median(values)) if len(values) else 0.0


def read_json(path: Path) -> Any:
    """A JSON file's content; none there: an empty mapping."""
    return json.loads(path.read_text()) if path.exists() else {}


def cached_json(path: Path, fetch: Callable[[], Any]) -> Any:
    """Return the JSON stored at `path`, fetching and storing it first if it is missing."""
    if path.exists():
        return json.loads(path.read_text())
    data = fetch()
    write_json(path, data)
    return data
