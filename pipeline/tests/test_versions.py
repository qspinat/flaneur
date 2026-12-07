import hashlib
import json
from importlib import metadata

from flaneur import landmarks, pilot, versions


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def test_loma_s_revision_is_the_one_lomag_s_version_was_set_with():
    installed = json.loads(metadata.distribution("lomatch").read_text("direct_url.json"))

    assert installed["vcs_info"]["commit_id"] == versions.LOMA_REVISION, "raise versions.LOMAG"


def test_the_areas_are_those_chaining_s_version_was_set_with():
    areas = json.dumps({k: v.wkt for k, v in sorted(pilot.AREAS.items())})

    assert _digest(areas) == versions.AREAS, "raise versions.CHAIN"


def test_the_landmarks_are_those_matching_s_version_was_set_with():
    known = repr(sorted(landmarks.LANDMARKS.items()))

    assert _digest(known) == versions.LANDMARKS, "raise versions.MATCH"
