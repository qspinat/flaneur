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
from typing import Any, BinaryIO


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


def models_offline() -> bool:
    """Whether models must not be downloaded (MODELS_OFFLINE set): those missing are refused."""
    return os.environ.get(MODELS_OFFLINE, "") not in ("", "0")


def refuse_download(missing: Path | str) -> None:
    """Raise, naming the model's file `missing`, if models are offline (see models_offline)."""
    if models_offline():
        raise RuntimeError(f"modèle absent, hors ligne ({MODELS_OFFLINE}) : {missing}")


def require_cached(repo: str, files: tuple[str, ...]) -> None:
    """A Hugging Face model's `files` in the cache, if models are offline: the first missing
    refused by name (the Hub is not asked)."""
    if not models_offline():
        return
    from huggingface_hub import try_to_load_from_cache

    for name in files:
        if not isinstance(try_to_load_from_cache(repo, name), str):
            refuse_download(f"{repo}/{name}")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned_file(
    path: Path, digest: str, download: Callable[[Path], None], source: str = ""
) -> Path:
    """`path`, fetched once by `download(part)` (from `source`, named if an error) and kept
    only if its SHA-256 is `digest`; one kept that no longer has it is refused (to delete by
    hand)."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.part")
        download(part)
        if sha256(part) != digest:
            part.unlink()
            raise RuntimeError(f"{source or path.name} : SHA-256 inattendu, non gardé")
        part.replace(path)
    elif sha256(path) != digest:
        raise RuntimeError(f"{path} : SHA-256 inattendu, refusé (à effacer)")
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


def cached_json(path: Path, fetch: Callable[[], Any]) -> Any:
    """Return the JSON stored at `path`, fetching and storing it first if it is missing."""
    if path.exists():
        return json.loads(path.read_text())
    data = fetch()
    write_json(path, data)
    return data
