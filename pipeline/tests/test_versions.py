import hashlib
import importlib
import json
from importlib import metadata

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


def test_the_tuned_numbers_are_those_the_versions_were_set_with():
    pinned = {
        "AGREEMENT": versions.AGREEMENT_NUMBERS,
        "CHAIN": versions.CHAIN_NUMBERS,
        "DIRECT": versions.DIRECT_NUMBERS,
    }
    moved = [
        f"{name}: {value!r} → {now!r} (raise versions.{version})"
        for version, numbers in pinned.items()
        for name, value in numbers.items()
        if (now := getattr(importlib.import_module(f"flaneur.{name.split('.')[0]}"),
                           name.split(".")[1])) != value
    ]  # fmt: skip

    assert not moved
