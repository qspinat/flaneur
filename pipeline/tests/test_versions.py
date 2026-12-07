import ast
import hashlib
import importlib
import importlib.util
import json
import types
from importlib import metadata
from pathlib import Path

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


SKIPPED = {"flaneur.cli", "flaneur.versions", "flaneur.paths"}  # all steps', the keys, the files


def _is_flaneur(name: str) -> bool:
    return name == "flaneur" or name.startswith("flaneur.")


def _imports(name: str) -> set[str]:
    """The pipeline's modules `name` imports, anywhere in it."""
    found = set()
    for node in ast.walk(ast.parse(Path(importlib.import_module(name).__file__).read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and _is_flaneur(node.module):
            found |= {node.module} | {f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Import):
            found |= {a.name for a in node.names if _is_flaneur(a.name)}
    return {m for m in found if m != "flaneur" and _is_module(m)}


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


def _feeding() -> dict[str, set[str]]:
    """Every module a versioned step reads (its own, and all they import, however deep), with
    the versions it feeds: those of each covered module that reaches it; a module only cli
    reaches (it runs every step) feeds them all."""
    feeds: dict[str, set[str]] = {}
    for covered, named in versions.COVERS.items():
        for name in _reached(f"flaneur.{covered}"):
            feeds.setdefault(name, set()).update(named)
    every = {v for named in versions.COVERS.values() for v in named}
    for name in _reached("flaneur.cli"):
        feeds.setdefault(name, set(every))
    return feeds


class Unknown(Exception):
    pass


def _steady(value):
    """`value` in a form whose repr does not change between runs or versions of numpy; None for
    what is code, not a value (a function, a class, a module); Unknown for anything else."""
    import dataclasses
    import functools
    import operator
    import re

    code = (
        types.FunctionType | types.BuiltinFunctionType | types.MethodType | type | types.ModuleType
    )
    if isinstance(value, code):
        return None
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
        return [value.func.__qualname__, _steady(value.args), _steady(value.keywords)]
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
    if hasattr(value, "__dict__"):  # a plain object: what it holds
        return [type(value).__name__, _steady(vars(value))]
    raise Unknown(f"{type(value).__name__}: say how to pin it in _steady")


def _numbers(module: types.ModuleType) -> dict[str, str]:
    """The values set at a module's top (inside top-level blocks too) under an upper-case name,
    in a steady repr: its tuned numbers."""
    names, todo = [], list(ast.parse(Path(module.__file__).read_text()).body)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        if isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
            stored = node.targets if isinstance(node, ast.Assign) else [node.target]
            names += [
                n.id
                for t in stored
                for n in ast.walk(t)
                if isinstance(n, ast.Name) and n.id.isupper() and hasattr(module, n.id)
            ]
        else:  # if, try, with, for, match… at the top: their bodies too
            todo += [c for c in ast.iter_child_nodes(node) if isinstance(c, ast.stmt)]
            todo += [s for c in ast.iter_child_nodes(node) for s in getattr(c, "body", [])]
    found = {}
    for k in sorted(set(names)):
        try:
            if (steady := _steady(getattr(module, k))) is not None or getattr(module, k) is None:
                found[k] = repr(steady)
        except Unknown as error:
            found[k] = f"<unknown {error}>"
    return found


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
