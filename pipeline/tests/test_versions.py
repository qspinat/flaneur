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


def _imports(name: str) -> set[str]:
    """The pipeline's modules `name` imports, as written at its top or anywhere in it."""
    found = set()
    for node in ast.walk(ast.parse(Path(importlib.import_module(name).__file__).read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("flaneur"):
            found |= {node.module} if node.module != "flaneur" else set()
            found |= {f"flaneur.{a.name}" for a in node.names if node.module == "flaneur"}
        elif isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.startswith("flaneur.")}
    return {m for m in found if importlib.util.find_spec(m)}


def _feeding() -> dict[str, set[str]]:
    """Every module a versioned step reads (its own, and all they import, however deep), with
    the versions it feeds: those of each covered module that reaches it."""
    feeds: dict[str, set[str]] = {}
    for covered, named in versions.COVERS.items():
        todo, seen = [f"flaneur.{covered}"], set()
        while todo:
            if (name := todo.pop()) in seen or name == "flaneur.cli":
                continue
            seen.add(name)
            feeds.setdefault(name, set()).update(named)
            todo += _imports(name)
    return feeds


def _steady(value):
    """`value` in a form whose repr does not change between runs (None: not a tuned value)."""
    if isinstance(value, bool | int | float | str | type(None)):
        return value
    if isinstance(value, range):
        return repr(value)
    if hasattr(value, "tolist") and not callable(value):  # an array
        return value.tolist()
    if isinstance(value, tuple | list):
        return [_steady(v) for v in value]
    if isinstance(value, set | frozenset):
        return sorted((_steady(v) for v in value), key=repr)
    if isinstance(value, dict):
        return sorted(((repr(k), _steady(v)) for k, v in value.items()), key=repr)
    return None


def _numbers(module: types.ModuleType) -> dict[str, str]:
    """The values set at a module's top (inside top-level if, try, with too) under an upper-case
    name, in a steady repr: its tuned numbers (functions and classes aside)."""
    names, todo = [], list(ast.parse(Path(module.__file__).read_text()).body)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.If | ast.Try | ast.With):
            todo += [*node.body, *getattr(node, "orelse", []), *getattr(node, "finalbody", [])]
            todo += [n for h in getattr(node, "handlers", []) for n in h.body]
        targets = node.targets if isinstance(node, ast.Assign) else []
        targets += [node.target] if isinstance(node, ast.AnnAssign) and node.value else []
        for target in targets:
            for name in target.elts if isinstance(target, ast.Tuple) else [target]:
                if isinstance(name, ast.Name) and name.id.isupper() and hasattr(module, name.id):
                    names.append(name.id)
    steady = {k: _steady(getattr(module, k)) for k in names}
    return {k: repr(v) for k, v in sorted(steady.items()) if v is not None}


def test_the_numbers_of_the_steps_are_those_their_versions_were_set_with():
    pinned, feeds = json.loads(PINNED.read_text()), _feeding()
    said = [f"{m}: pinned, read by no versioned step" for m in pinned.keys() - feeds.keys()]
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
