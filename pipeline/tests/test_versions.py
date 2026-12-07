import ast
import hashlib
import importlib
import json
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


def _numbers(module) -> dict[str, str]:
    """The values written at a module's top under an upper-case name (numbers, ranges, texts,
    tuples of them), as repr: its tuned numbers."""
    names = []
    for node in ast.parse(Path(module.__file__).read_text()).body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        targets += [node.target] if isinstance(node, ast.AnnAssign) else []
        for target in targets:
            for name in target.elts if isinstance(target, ast.Tuple) else [target]:
                if isinstance(name, ast.Name) and name.id.isupper():
                    names.append(name.id)
    kinds = (int, float, str, tuple, range, frozenset)
    return {
        k: repr(sorted(v)) if isinstance(v, frozenset) else repr(v)  # a set: in a steady order
        for k in names
        if isinstance(v := getattr(module, k), kinds)
    }


def test_the_numbers_of_the_steps_are_those_their_versions_were_set_with():
    pinned = json.loads(PINNED.read_text())
    said = []
    for name, versions_named in versions.COVERS.items():
        now, then = _numbers(importlib.import_module(f"flaneur.{name}")), pinned.get(name, {})
        for key in sorted(now.keys() | then.keys()):
            if now.get(key) != then.get(key):
                said.append(
                    f"{name}.{key}: {then.get(key)} → {now.get(key)} — if it can change results,"
                    f" raise versions.{' / '.join(versions_named)}; then pin it ({PINNED.name})"
                )
    assert not said, "\n".join(said)
