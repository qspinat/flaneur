import hashlib
import json
from importlib import metadata

from flaneur import agreement, chaining, depth, landmarks, match, panoramas, pilot, prints, versions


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


def _numbers(*values) -> str:
    return hashlib.sha1(repr(values).encode()).hexdigest()[:16]


def test_the_agreement_s_numbers_are_those_its_version_was_set_with():
    numbers = _numbers(
        agreement.PULL, agreement.SCALE_DEG, agreement.MOST_TURNED_DEG, depth.LEAST_MATCHES,
        depth.WIDEST_DEG, depth.ROBUST_DEG, depth.NEAR_M, panoramas.LINK_M, panoramas.SECTOR_DEG,
    )  # fmt: skip

    assert numbers == versions.AGREEMENT_NUMBERS, "raise versions.AGREEMENT"


def test_the_chaining_s_numbers_are_those_its_version_was_set_with():
    numbers = _numbers(
        chaining.MERGE_PX, chaining.PASSES, match.CHECK_M, match.CHECK_DEG,
        chaining.CHECK_BLOCK_M, chaining.CHECK_FOLDS, chaining.CHECK_HALVINGS,
        chaining.CHECK_FEWEST_RAYS, chaining.DECOY_M, chaining.CHECK_LEAST, chaining.CHECK_WRONG,
    )  # fmt: skip

    assert numbers == versions.CHAIN_NUMBERS, "raise versions.CHAIN (and MATCH for CHECK_M/DEG)"


def test_direct_matching_s_numbers_are_those_its_version_was_set_with():
    numbers = _numbers(
        match.VIEW_SIDE, match.VIEW_FOV, match.VIEW_PITCH, list(match.VIEW_HEADINGS),
        match.QUICK_KEYPOINTS, match.QUICK_MIN, match.BEST_VIEWS, match.MIN_MATCHES,
        match.PHOTO_SIDE, match.KEYPOINTS, match.EPIPOLAR_PX,
        prints.OUTLIER_DEG, prints.AHEAD, prints.DIRECT_LEAST,
    )  # fmt: skip

    assert numbers == versions.DIRECT_NUMBERS, "raise versions.DIRECT"
