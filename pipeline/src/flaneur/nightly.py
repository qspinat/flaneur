"""The night's update: the heavy steps, each in a process of its own with models offline, cut
at an hour; and the light update's lock and watch on the answers (see cli's mettre-a-jour)."""

import fcntl
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import typer

from flaneur import paths
from flaneur.sources import MODELS_OFFLINE

WATCH_S, QUIET_S = 5, 10  # answers looked at every WATCH_S; the update once QUIET_S calm


NIGHT_LANDMARKS = 60  # photos looked at for landmarks a night: new references redo all (~7 h)


class NightStep(NamedTuple):
    """A step of the night: a flaneur command's arguments, and whether it loads a model (a
    matcher, the segmenter): only those that load none start once the hour is past."""

    args: tuple[str, ...]
    model: bool


def steps(matchers: Iterable[str]) -> tuple[NightStep, ...]:
    """The night's steps, each matcher's check in `matchers`' order."""
    return (  # each in its own process (one model in memory at a time), in this order
        # first: views, pairs and walls follow where the panoramas stand (pairs on disk only)
        NightStep(("releve",), model=False),
        NightStep(("segmenter",), model=True),
        NightStep(("murs", "--masques"), model=True),
        NightStep(("murs",), model=True),
        NightStep(("reperes-proposer", "--write", "--au-plus", str(NIGHT_LANDMARKS)), model=True),
        *(NightStep(("match-check", "--perimes", "--matcher", m), model=True) for m in matchers),
        NightStep(("match",), model=True),
        # before chaining, which the hour cuts first: chained photos carried a night late
        NightStep(("porter",), model=True),  # the matcher, for the copies' views
        NightStep(("tirages-paires",), model=True),  # the photos matched where they are carried
        # then fitted there, from the copies last carried (its key holds what they were made from)
        NightStep(("tirages",), model=False),
        NightStep(("propositions",), model=False),  # a print proposed for each photo not in 3D
        NightStep(("chain",), model=True),  # both matchers, for the photos' features
    )


@contextmanager
def refreshing() -> Iterator[None]:
    """Held while a light update writes: a second one waits for it (paths.REFRESH_LOCK)."""
    paths.REFRESH_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with paths.REFRESH_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # let go when the file closes
        yield


# what the night's steps run under: no model downloaded, by the pipeline nor Hugging Face's
OFFLINE = {MODELS_OFFLINE: "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def offline_env() -> dict[str, str]:
    """This process's environment, models offline (OFFLINE)."""
    return {**os.environ, **OFFLINE}


def command(*args: str) -> list[str]:
    """A flaneur command, run in a process of its own."""
    return [sys.executable, "-m", "flaneur", *args]


def until(hour: str | None) -> float | None:
    """The next time it is `hour` ("HH:MM"), in epoch seconds; none: never."""
    if hour is None:
        return None
    at = datetime.combine(date.today(), datetime.strptime(hour, "%H:%M").time())
    return (at if at > datetime.now() else at + timedelta(days=1)).timestamp()


def run_night(
    night: Sequence[NightStep],
    stop_at: float | None,
    run: Callable = subprocess.run,
    clock: Callable[[], float] = time.time,
) -> None:
    """The night's steps (`night`, see steps) in order (all but chaining refresh what is stale
    only; chaining is redone whole): one that fails is said and the next goes on; none loading
    a model starts after `stop_at` (epoch seconds), and the one running then is stopped (each
    writes its files whole: one panorama or photo lost at most); those loading none run
    whatever the hour. Then the light update: it is what shows the night's work. Every step
    runs with models offline: one missing fails its step."""
    for step in night:
        name = " ".join(step.args)
        left = None if stop_at is None or not step.model else stop_at - clock()
        if left is not None and left <= 0:
            typer.echo(f"{name} : pas lancée, l'heure est passée")
            continue
        typer.echo(f"{name} : lancée {datetime.now():%H:%M}")
        try:
            failed = run(command(*step.args), timeout=left, env=offline_env()).returncode
        except subprocess.TimeoutExpired:
            failed = "arrêtée à l'heure"
        if failed:
            typer.echo(f"{name} : échouée ({failed}), la suite continue", err=True)
    run(command("mettre-a-jour"), timeout=None, env=offline_env())


def stamp(files: Iterable[Path]) -> tuple:
    """When each file was last written, and how long it is (none: not there)."""

    def of(path: Path) -> tuple[int, int] | None:
        try:
            found = path.stat()
        except FileNotFoundError:
            return None
        return found.st_mtime_ns, found.st_size

    return tuple(of(p) for p in files)


def follow(
    update: Callable[[], None],
    files: Sequence[Path],
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    stamp: Callable[[Sequence[Path]], object] = stamp,
) -> None:
    """Looks at `files` every WATCH_S; once one changed and all were calm QUIET_S since, runs
    `update` (once for many changes). Never ends."""
    seen, changed = stamp(files), None
    while True:
        sleep(WATCH_S)
        now = stamp(files)
        if now != seen:
            seen, changed = now, clock()
        elif changed is not None and clock() - changed >= QUIET_S:
            changed = None
            update()
