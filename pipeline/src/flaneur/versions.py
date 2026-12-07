"""What each step's kept results are made by, besides what they are made from: one version per
step, written beside its results; a result kept under another version is made again.

Raise a step's version (any new value: say, append "+1") when a change can change what the step
computes, its tuned numbers included; never for a change that cannot (a refactor, a comment, code
moved or removed). Its results are then made again (a night), and what was said of them by
hand is carried over only where it still applies. Each version names below what it covers: a
change there asks whether that step's results can change.

The values are those the code's own hashes gave on 2026-12-07, when the keys stopped being
hashes of the code's text: nothing kept went stale at the change. What the steps read that is
data written in the code (the areas, the landmarks, LoMa's revision) and the tuned numbers of
AGREEMENT, CHAIN and DIRECT are pinned below, and a test says which version to raise
when one changes."""

MATCH = "8375b595089efd8d"  # match, buildings, landmarks: every camera found and checked
# facades, depth, segment, cli's _Scenes: the walls fitted (a format number, then the version)
WALLS_FITTED = (1, "6531cfc60ced1252")
REGISTERING = "567e86a29bb2fffc"  # bridging, registration, placed: a photo laid in its panorama
PRINTS = "f7b92c519835a586"  # prints, bridging, registration, match; cli's _plate_cuts,
# _framings, _plate_of, _points_in, _print_in, _fit_on_plate and what they call (_own,
# _read_pair, _direct_agreeing…), PRINTS_FORMAT: the prints fitted (tirages)
PRINT_PROPOSALS = "743c646d3c36a504"  # print_proposals, prints, registration, match; cli's
# _proposal, _unplaced, _Judged, _proposal_limits, propose_prints and those of PRINTS: the
# prints proposed, and the user's answers to them
DIRECT = {  # match's views, features, rays and numbers, prints.agreeing_rows and its numbers;
    # cli's _matched_directly, _match_directly, _features: a photo matched directly
    "disk": "865bde8f444a07f9",
    "lomag": "1fa333dd06ea071e",  # and LoMa-G (raise with LOMAG)
}
LOMAG = "fd8a962d"  # lomag.py and LoMa's revision (raise DIRECT["lomag"] and CHAIN with it)
CHAIN = "5a346ad3"  # chain.py, chaining.py (its numbers), cli's _Chaining and chain_check
# with _Judged, _chained_wins, _situation, _kept_store, _features, _for_pages;
# match.funnel, CHECK_M and CHECK_DEG (they raise CHAIN and MATCH: match-check uses them too);
# the areas; LoMa-G
AGREEMENT = "9bda6ab3"  # agreement (links measured, averaged, its PULL, SCALE_DEG,
# MOST_TURNED_DEG), depth.set_right and its terms, panoramas.LINK_M and SECTOR_DEG: accorder
LEVEL = "74c71935"  # level: each panorama's tilt
SURVEY = "1"  # survey, depth, poses, placing, cli's releve with _in_street_or_not,
# _fixed_by_colmap and _Scenes (its rays, stores, made): the volunteers' panoramas set right

# data read by the steps, as it was when their versions were set (tests/test_versions.py)
LOMA_REVISION = "415caedde23a9ed479172ed174fe4ff7b4514d4b"  # LOMAG
AREAS = "31dddfc214a136e8"  # pilot.AREAS: CHAIN
LANDMARKS = "b7a0c9910ae6f2a7"  # landmarks.LANDMARKS: MATCH
# the tuned numbers of AGREEMENT, CHAIN and DIRECT, as their versions were set with them
AGREEMENT_NUMBERS = {  # raise AGREEMENT when one changes
    "agreement.PULL": 0.01,
    "agreement.SCALE_DEG": 0.5,
    "agreement.MOST_TURNED_DEG": 10.0,
    "depth.LEAST_MATCHES": 100,
    "depth.WIDEST_DEG": 0.25,
    "depth.ROBUST_DEG": (1.0, 0.1),
    "depth.NEAR_M": (2.0, 15.0),
    "panoramas.LINK_M": (2, 15),
    "panoramas.SECTOR_DEG": 45,
}
CHAIN_NUMBERS = {  # raise CHAIN (and MATCH for match.CHECK_*) when one changes
    "chaining.MERGE_PX": 1.5,
    "chaining.PASSES": 5,
    "match.CHECK_M": 1.0,
    "match.CHECK_DEG": 2.0,
    "chaining.CHECK_BLOCK_M": 150,
    "chaining.CHECK_FOLDS": 5,
    "chaining.CHECK_HALVINGS": 12,
    "chaining.CHECK_FEWEST_RAYS": 8,
    "chaining.DECOY_M": (30, 150),
    "chaining.CHECK_LEAST": 10,
    "chaining.CHECK_WRONG": 0.1,
}
DIRECT_NUMBERS = {  # raise DIRECT when one changes
    "match.VIEW_SIDE": 640,
    "match.VIEW_FOV": 75,
    "match.VIEW_PITCH": 5,
    "match.VIEW_HEADINGS": range(0, 360, 30),
    "match.QUICK_KEYPOINTS": 512,
    "match.QUICK_MIN": 8,
    "match.BEST_VIEWS": 9,
    "match.MIN_MATCHES": 15,
    "match.PHOTO_SIDE": 800,
    "match.KEYPOINTS": 2048,
    "match.EPIPOLAR_PX": 1.5,
    "prints.OUTLIER_DEG": 1.0,
    "prints.AHEAD": 0.2,
    "prints.DIRECT_LEAST": 6,
}
