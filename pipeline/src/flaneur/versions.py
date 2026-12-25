"""What each step's kept results are made by, besides what they are made from: one version per
step, written beside its results; a result kept under another version is made again.

Raise a step's version (any new value: say, append "+1") when a change can change what the step
computes, its tuned numbers included; never for a change that cannot (a refactor, a comment, code
moved or removed). Its results are then made again (a night), and what was said of them by hand is
carried over only where it still applies. A branch that changes a module a step reads must raise
one of that step's versions, or say in the commit that changes it why its results cannot change, in
a line "Versions: unchanged (why)" (it excuses that commit's own changes only): a test checks it
against main. Each version names below what it covers: a change there asks whether that step's
results can change.

The values are those the code's own hashes gave on 2026-12-07, when the keys stopped being
hashes of the code's text: nothing kept went stale at the change. What the steps read that is
data written in the code (the areas, the landmarks, LoMa's revision) and the tuned numbers of the
modules the versions cover (COVERS) are pinned, and a test says which version to raise
when one changes."""

# match, buildings, landmarks, cli's _compared_with and _spaced: every camera found and checked
MATCH = "8375b595089efd8d+1"
# facades, depth, segment, cli's _Scenes: the walls fitted (a format number, then the version)
WALLS_FITTED = (1, "6531cfc60ced1252")
REGISTERING = "567e86a29bb2fffc"  # bridging, registration, placed: a photo laid in its panorama
PRINTS = "f7b92c519835a586"  # prints, bridging, registration, match; cli's _plate_cuts,
# _framings, _plate_of, _points_in, _print_in and what they call (_own,
# _read_pair, _pairs_own, _direct_agreeing…), PRINTS_FORMAT: the prints fitted (tirages)
PRINT_PROPOSALS = "743c646d3c36a504"  # print_proposals, prints, registration, match; cli's
# _proposal, _unplaced, _Judged, _proposal_limits, propose_prints and those of PRINTS: the
# prints proposed, and the user's answers to them
DIRECT = {  # match's views, features, rays and numbers, prints.agreeing_rows and its numbers;
    # cli's _matched_directly, _match_directly, _features: a photo matched directly
    "disk": "865bde8f444a07f9",
    "lomag": "1fa333dd06ea071e",  # and LoMa-G (raise with LOMAG)
}
LOMAG = "fd8a962d"  # lomag.py and LoMa's revision (raise DIRECT["lomag"] and CHAIN with it)
CHAIN = "5a346ad3+1"  # chain.py, chaining.py (its numbers), cli's _Chaining and chain_check
# with _Judged, _chained_wins, _situation, _kept_store, _features, _for_pages;
# match.funnel, CHECK_M and CHECK_DEG (they raise CHAIN and MATCH: match-check uses them too);
# the areas; LoMa-G
AGREEMENT = "9bda6ab3+1"  # agreement (links measured, averaged, its PULL, SCALE_DEG,
# MOST_TURNED_DEG), depth.set_right and its terms, panoramas.LINK_M and SECTOR_DEG; cli's
# agree_panoramas, _pair_in_world, _pairs_own, _read_pair, _pair_files, _today_file: accorder
LEVEL = "74c71935"  # level: each panorama's tilt
SURVEY = "1"  # survey, depth, poses, placing, cli's releve with _in_street_or_not,
# _fixed_by_colmap and _Scenes (its rays, stores, made): the volunteers' panoramas set right

# data read by the steps, as it was when their versions were set (tests/test_versions.py)
LOMA_REVISION = "415caedde23a9ed479172ed174fe4ff7b4514d4b"  # LOMAG
AREAS = "bf8bc75ce74d3494"  # pilot.AREAS: CHAIN
LANDMARKS = "b7a0c9910ae6f2a7"  # landmarks.LANDMARKS: MATCH
# the modules each version covers, by what they compute themselves; every module they read,
# however deep (their imports: crop, scene, blocks…), feeds their versions too. Every number set
# at the top of each is pinned in tests/pinned_numbers.json, and the test names the versions to
# consider when one moves, comes or goes (cli's own numbers are left to review: it feeds all)
COVERS = {
    "match": ("MATCH", "DIRECT", "PRINTS", "PRINT_PROPOSALS", "CHAIN"),
    "buildings": ("MATCH",),
    "landmarks": ("MATCH",),
    "facades": ("WALLS_FITTED",),
    "segment": ("WALLS_FITTED",),
    "depth": ("WALLS_FITTED", "AGREEMENT", "SURVEY"),
    "bridging": ("REGISTERING", "PRINTS"),
    "registration": ("REGISTERING", "PRINTS", "PRINT_PROPOSALS"),
    "placed": ("REGISTERING",),
    "prints": ("PRINTS", "PRINT_PROPOSALS", "DIRECT"),
    "print_proposals": ("PRINT_PROPOSALS",),
    "chain": ("CHAIN",),
    "chaining": ("CHAIN",),
    "lomag": ("LOMAG", "DIRECT", "CHAIN"),
    "agreement": ("AGREEMENT",),
    "level": ("LEVEL",),
    "survey": ("SURVEY",),
    "poses": ("SURVEY",),
    "placing": ("SURVEY",),
    "panoramas": ("AGREEMENT",),
}
