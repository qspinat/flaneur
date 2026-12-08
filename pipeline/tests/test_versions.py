import ast
import functools
import hashlib
import importlib
import importlib.util
import json
import re
import subprocess
import types
from importlib import metadata
from pathlib import Path

import pytest

from flaneur import landmarks, pilot, versions


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def test_loma_s_revision_is_the_one_lomag_s_version_was_set_with():
    installed = json.loads(metadata.distribution("lomatch").read_text("direct_url.json") or "{}")
    revision = installed.get("vcs_info", {}).get("commit_id")

    assert revision == versions.LOMA_REVISION, "raise versions.LOMAG, DIRECT['lomag'] and CHAIN"


def test_the_areas_are_those_chaining_s_version_was_set_with():
    areas = json.dumps({k: v.wkt for k, v in sorted(pilot.AREAS.items())})

    assert _digest(areas) == versions.AREAS, "raise versions.CHAIN"


def test_the_landmarks_are_those_matching_s_version_was_set_with():
    known = repr(sorted(landmarks.LANDMARKS.items()))

    assert _digest(known) == versions.LANDMARKS, "raise versions.MATCH"


def test_every_matcher_has_a_version_of_its_direct_matching():
    from flaneur import cli

    assert set(versions.DIRECT) == set(cli.MATCHERS)


PINNED = Path(__file__).with_name("pinned_numbers.json")


SKIPPED = {"flaneur.versions", "flaneur.paths"}  # the keys themselves, and where the files are


def _is_flaneur(name: str) -> bool:
    return name == "flaneur" or name.startswith("flaneur.")


@functools.cache
def _imports(name: str) -> frozenset[str]:
    """The pipeline's modules `name` imports, anywhere in it."""
    found = set()
    for node in ast.walk(ast.parse(Path(importlib.import_module(name).__file__).read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and _is_flaneur(node.module):
            found |= {node.module} | {f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Import):
            found |= {a.name for a in node.names if _is_flaneur(a.name)}
    return frozenset(m for m in found if m != "flaneur" and _is_module(m))


def _is_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:  # a name inside a module, not a module of a package
        return False


def _reached(start: str) -> set[str]:
    todo, seen = [start], set()
    while todo:
        if (name := todo.pop()) not in seen and (name == start or name not in SKIPPED):
            seen.add(name)
            todo += _imports(name)
    return seen - SKIPPED


@functools.cache
def _feeding() -> dict[str, frozenset[str]]:
    """Every module a versioned step reads (its own, and all they import, however deep), with
    the versions it feeds: those of each covered module that reaches it; a module only cli
    reaches (it runs every step) feeds them all."""
    feeds: dict[str, set[str]] = {}
    for covered, named in versions.COVERS.items():
        for name in _reached(f"flaneur.{covered}"):
            feeds.setdefault(name, set()).update(named)
    every = {v for named in versions.COVERS.values() for v in named}
    for name in _reached("flaneur.cli"):  # cli itself included: its numbers feed every step
        feeds.setdefault(name, set(every))
    return {name: frozenset(named) for name, named in feeds.items()}


class Unknown(Exception):
    pass


def _steady(value):
    """`value` in a form whose repr does not change between runs or versions of numpy; None for
    what is code, not a value (a function, a class, a module); Unknown for anything else."""
    import dataclasses
    import functools
    import operator
    import re

    if isinstance(value, types.FunctionType | type | types.ModuleType):
        return None  # code: its numbers are read where it is defined
    if type(value).__module__.split(".")[0] in ("typer", "click"):
        return None  # how a command is called, not what it computes
    if value is ...:
        return "..."
    if isinstance(value, types.MethodType):  # bound: to what it holds (a projection, say)
        held = value.__self__
        return [value.__qualname__, _name(held) if isinstance(held, type) else _steady(held)]
    if hasattr(value, "definition") and isinstance(value.definition, str):  # a pyproj Transformer
        return value.definition
    if hasattr(value, "item") and hasattr(value, "dtype") and getattr(value, "ndim", 1) == 0:
        return _steady(value.item())  # a numpy number
    if isinstance(value, bool | int | float | str | type(None)):
        return value
    if isinstance(value, range | re.Pattern | operator.itemgetter | operator.attrgetter):
        return repr(value)
    if isinstance(value, Path):  # a file of the package (a page, a picture): its name
        return value.name
    if hasattr(value, "tolist") and hasattr(value, "dtype"):  # an array: its type and shape too
        return [str(value.dtype), list(value.shape), value.tolist()]
    if isinstance(value, functools.partial):
        func = value.func  # a plain function by its name; a bound or configured one by its state
        wrapped = _name(func) if isinstance(func, types.FunctionType | type) else _steady(func)
        return [wrapped, _steady(value.args), _steady(value.keywords)]
    if hasattr(value, "kind") and hasattr(value, "itemsize") and hasattr(value, "str"):
        return str(value)  # a numpy dtype
    if dataclasses.is_dataclass(value):
        return [type(value).__name__, _steady(dataclasses.asdict(value))]
    if hasattr(value, "wkt"):  # a geometry
        return value.wkt
    if isinstance(value, tuple | list):
        return [_steady(v) for v in value]
    if isinstance(value, set | frozenset):
        return sorted((_steady(v) for v in value), key=repr)
    if isinstance(value, dict):
        return sorted(([_steady(k), _steady(v)] for k, v in value.items()), key=repr)
    if callable(value) and not _own_state(value):  # a ufunc, a cached function: by its name
        return _name(value)
    if hasattr(value, "__dict__"):  # an object, callable or not: what it holds
        return [type(value).__name__, _steady(vars(value))]
    raise Unknown(f"{type(value).__name__}: say how to pin it in _steady")


def _name(value) -> str:
    """A function's, a class's or a callable's full name."""
    name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    return f"{getattr(value, '__module__', '')}.{name or type(value).__qualname__}"


def _own_state(value) -> bool:
    """Whether a callable holds values of its own (a configured object), not only code."""
    held = getattr(value, "__dict__", None)
    return isinstance(held, dict) and type(value).__module__.split(".")[0] == "flaneur"


def _numbers(module: types.ModuleType) -> dict[str, str]:
    """The values set at a module's top (inside top-level blocks too) under an upper-case name,
    in a steady repr; and the text of those set inside its functions and classes (`f.NAME`):
    its tuned numbers. Not seen: numbers given as a parameter's default, and values written into
    an array by subscript (x[x > FAR_M] = …): left to review."""
    names, local, todo = [], [], list(ast.parse(Path(module.__file__).read_text()).body)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            local += [  # a number set inside: its value is out of reach, its text is pinned
                (f"{node.name}.{n.id}", ast.unparse(a.value))
                for a in ast.walk(node)
                if isinstance(a, ast.Assign | ast.AnnAssign | ast.AugAssign) and a.value
                for t in (a.targets if isinstance(a, ast.Assign) else [a.target])
                for n in ast.walk(t)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id.isupper()
            ]
            continue
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
            stored = node.targets if isinstance(node, ast.Assign) else [node.target]
            names += [
                n.id
                for t in stored
                for n in ast.walk(t)
                if isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Store)
                and n.id.isupper()
                and hasattr(module, n.id)
            ]
        else:  # if, try, with, for, match… at the top: their bodies too
            todo += [c for c in ast.iter_child_nodes(node) if isinstance(c, ast.stmt)]
            todo += [  # handlers and cases hold statements too
                s
                for c in ast.iter_child_nodes(node)
                if isinstance(c, ast.excepthandler | ast.match_case)
                for s in c.body
            ]
    found = {}
    for k in sorted(set(names)):
        try:
            if (steady := _steady(getattr(module, k))) is not None or getattr(module, k) is None:
                found[k] = repr(steady)
        except Exception as error:  # noqa: BLE001  # whatever it is, said by name
            found[k] = f"<unknown {type(error).__name__}: {error}>"
    texts: dict[str, list[str]] = {}
    for key, text in local:  # every value a name is set to, in a fixed order
        texts.setdefault(key, []).append(text)
    return found | {k: repr(v if len(v) > 1 else v[0]) for k, v in sorted(texts.items())}


def test_the_numbers_of_the_steps_are_those_their_versions_were_set_with():
    pinned, feeds = json.loads(PINNED.read_text()), _feeding()
    said = [f"{m}: pinned, read by no versioned step" for m in pinned.keys() - feeds.keys()]
    said += [  # every value must say what it is
        f"{m}.{k}: {v}"
        for m in feeds
        for k, v in _numbers(importlib.import_module(m)).items()
        if v.startswith("<unknown")
    ]
    for name, named in sorted(feeds.items()):
        now, then = _numbers(importlib.import_module(name)), pinned.get(name, {})
        raise_ = " / ".join(f"{v}[its matcher]" if v == "DIRECT" else v for v in sorted(named))
        for key in sorted(now.keys() | then.keys()):
            if now.get(key) != then.get(key):
                said.append(
                    f"{name}.{key}: {then.get(key)} → {now.get(key)} — if it can change results,"
                    f" raise versions.{raise_}; then pin it ({PINNED.name})"
                )
    assert not said, "\n".join(said)


ACKNOWLEDGED = re.compile(r"^Versions: unchanged \(.+\)\s*$", re.M)  # its own commit's changes
REPO = Path(versions.__file__).resolve().parents[3]  # the checkout the pipeline is loaded from
VERSIONS = "pipeline/src/flaneur/versions.py"


def _git(*args: str) -> str | None:
    command = ["git", "-c", "core.quotePath=false", *args]
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else None


def _base() -> str | None:
    """Where the branch left main: the latest of its meeting points with main and origin/main
    (one of them may be stale)."""
    bases = {b.strip() for ref in ("origin/main", "main") if (b := _git("merge-base", "HEAD", ref))}
    for base in bases:
        if all(
            b == base or _git("merge-base", "--is-ancestor", b, base) is not None for b in bases
        ):
            return base
    for ref in ("origin/main", "main"):  # diverged: the shared main first
        if base := _git("merge-base", "HEAD", ref):
            return base.strip()
    return None


def _versions_at(text: str | None) -> dict | None:
    """The versions written in `text` (a versions.py), by name; None when it cannot be read."""
    found: dict = {}
    if text is not None:
        try:
            exec(compile(text, "versions.py", "exec"), found)
        except Exception:  # noqa: BLE001  # a commit's versions.py left broken
            return None
    return {k: v for k, v in found.items() if k.isupper()}


def _changes(base: str) -> list[tuple[str, str, set[str], dict, dict]]:
    """Each change of the branch: what (a commit, or what is not committed), its message, the
    files it changed, the versions before and after. Merges are not changes of their own (what
    they bring was checked where it was made; one made inside a merge is not seen)."""
    log = _git("log", "--no-merges", "--format=%x00%H%x01%B%x02", "--name-only", f"{base}..HEAD")
    if log is None:
        pytest.fail("git log of the branch failed: nothing could be checked")
    changes = []
    for entry in log.split("\x00")[1:]:
        commit, _, rest = entry.partition("\x01")
        message, _, files = rest.partition("\x02")
        before = _versions_at(_git("show", f"{commit}^:{VERSIONS}"))
        after = _versions_at(_git("show", f"{commit}:{VERSIONS}"))
        changes.append((commit[:8], message, set(files.split("\n")) - {""}, before, after))
    waiting = set((_git("diff", "--name-only", "HEAD") or "").split("\n"))
    waiting |= set((_git("ls-files", "--others", "--exclude-standard") or "").split("\n"))
    head = _versions_at(_git("show", f"HEAD:{VERSIONS}"))
    changes.append(("not committed", "", waiting - {""}, head, _versions_at(
        (REPO / VERSIONS).read_text())))  # fmt: skip
    return changes


def test_a_change_to_what_a_step_reads_raises_its_version_or_says_why_not():
    base = _base()
    if not base:
        pytest.skip("no main to compare with")
    if _git("show", f"{base}:{VERSIONS}") is None:
        pytest.skip("main has no versions yet")
    feeds = _feeding()
    files = {}
    for m in feeds:  # a package by its __init__.py
        try:
            files[str(Path(importlib.util.find_spec(m).origin).resolve().relative_to(REPO))] = m
        except ValueError:
            pytest.fail(f"{m} is loaded from outside {REPO}: run the tests of its own checkout")
    unraised = []
    for what, message, changed, before, after in _changes(base):
        read = changed & files.keys()
        if not read or ACKNOWLEDGED.search(message):
            continue  # nothing a step reads, or said: its results stay as they were
        if before is None or after is None:
            unraised.append(f"{what}: its versions.py cannot be read, to tell what it raised")
            continue
        raised = {k for k, v in after.items() if before.get(k, object()) != v}
        for f in sorted(read):
            named = feeds[files[f]]
            renamed = not named <= after.keys()  # a version named otherwise then: any raise
            if not (named & raised or (renamed and raised)):
                unraised.append(
                    f"{files[f]} ({what}): raise versions.{' / '.join(sorted(named))} in the"
                    f" same commit, or say 'Versions: unchanged (why)' in it"
                )
    assert not unraised, "\n".join(unraised)
