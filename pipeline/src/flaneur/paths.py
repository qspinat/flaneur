"""Where the pipeline keeps what it reads and writes: its data, the site's, and each file
in them. Read as `paths.X` when used (never copied by `from flaneur.paths import X`): tests move
them all into their own folder. FLANEUR_DATA and FLANEUR_WEB_DATA, when set, put the data and
the site elsewhere: the tests set them before anything is imported, so that nothing made from a
path when a module loads (a default, a table) can be the real data."""

import os
from pathlib import Path

from flaneur import match

ROOT = Path(__file__).resolve().parents[3]


def _folder(variable: str, default: Path) -> Path:
    """The folder a variable names (`~` expanded, a relative path resolved), else `default`."""
    named = os.environ.get(variable)
    return Path(named).expanduser().resolve() if named else default


DATA = _folder("FLANEUR_DATA", ROOT / "data")
PILOT = DATA / "pilot"  # what the steps make
RAW = DATA / "raw"  # what is downloaded, and caches
OVERRIDES = DATA / "overrides"  # what the user said, by hand
DB_PATH = DATA / "flaneur.sqlite"
WEB_DATA = _folder("FLANEUR_WEB_DATA", ROOT / "web" / "public" / "data")  # the walk (not versioned)
WEB_MODULES = ROOT / "web" / "node_modules"  # the confirmation page's 360° viewer, read from there
# the images of photos only seeded (placements.SEED): matched, never published until confirmed
SEEDED = PILOT / "seeded"
REVIEWS = OVERRIDES / "reviews.jsonl"
SIGHTS = OVERRIDES / "sights.jsonl"  # the landmarks marked in photos, by hand
SURVEYED = PILOT / "panorama_survey.json"  # volunteers' panoramas set right on the survey
SURVEYED_FROM = PILOT / "panorama_survey_inputs.json"  # what it was made from (releve)
POSES = PILOT / "panorama_poses.json"  # stored corrections, none applied (see poses)
VIEW_STRUCTURE = (  # each panorama's views' pixel classes (see segment), as views are cut now
    RAW / "view_structure" / f"{match.VIEW_SIDE}_{match.VIEW_FOV}_{match.VIEW_PITCH}"
)
PAIR_MATCHES = (  # each pair's raw matches, made once (matcher), as views are cut now
    RAW / "pair_matches" / f"{match.VIEW_SIDE}_{match.VIEW_FOV}_{match.VIEW_PITCH}"
)
WALLS_FITTED = RAW / "walls_fitted"  # each panorama's walls fitted, kept (see _Scenes)
FIXES = PILOT / "panorama_fixes.json"  # panoramas placed with each other (reconstruct)
STARTS = PILOT / "starts.json"  # where each photo is first looked for (amorces, see starts)
ALIKE = RAW / "alike"  # each panorama described to be recognised (see starts.Describer)
PLACINGS = OVERRIDES / "placings.jsonl"  # the user's answers on the placing page
WALLS = OVERRIDES / "walls.jsonl"  # today's walls drawn and removed by hand
TILTS = PILOT / "panorama_tilts.json"  # how each one's camera leaned (level)
AGREED = PILOT / "panorama_agreed.json"  # each turned to agree with its neighbours
# (accorder)
SETTLED = PILOT / "panorama_settled.json"  # those kept as they stand for good (settled)
PANORAMAS = RAW / "panoramas"  # their pictures
MATCHES = PILOT / "matches.json"  # old photos situated against today (match)
# how far each photo got with each matcher, and why not further
MATCH_TRACE = PILOT / "match_trace.json"
CHECK_TRACE = PILOT / "match_check_trace.json"  # the same, for the known-answer check
MATCH_CHECK = PILOT / "match_check.json"  # the known-answer check's last result
CHAINS = PILOT / "chains.json"  # old photos placed from old photos (chain)
CHAIN_CHECK = PILOT / "chain_check.json"  # the chaining's known-answer check
# Cameras matching turned down although many points agreed with them, once proposed to the
# user (`presque`, 11–12 November; dropped by its rule: 37 % right, 50 % wanted): the file is
# kept as answered (a yes is a placement, a near comes first on the placing page).
PROPOSED_CAMERAS = PILOT / "proposed_cameras.json"
ANCHORS = OVERRIDES / "anchors.jsonl"  # the user's yes or no to photos placed
WRONG_PAIRS = OVERRIDES / "wrong_pairs.jsonl"  # pairs the user marked wrong
CHAINED_POINTS = RAW / "chained"  # the points chained photos were placed from
EYE_CHECKS = PILOT / "eye_checks.jsonl"  # placements looked at while the user was away
REGISTERED = PILOT / "registered.json"  # each placement of match registered on its own
PLACED_PHOTOS = PILOT / "placed.json"  # the photos placed, each with its status
CHECKED_AREAS = PILOT / "checked_areas.json"  # each area's matchers passing the check
PROPOSALS = PILOT / "proposals_3d.json"  # each photo proposed in its nearest panorama
CARRIED = PILOT / "carried.json"  # each photo placed, on its neighbouring panoramas
PRINT_MATCHES = RAW / "prints"  # each photo shown matched against each panorama it is in
PRINT_PAIRS = PRINT_MATCHES / "pairs"  # today's pairs made for them only: the walls never see them
PRINTS = PILOT / "prints.json"  # each photo shown, its print in each panorama it is in
PRINT_CHOICES = OVERRIDES / "print_choices.jsonl"  # the prints proposed, answered
PLATE_CUTS = OVERRIDES / "plate_cuts.jsonl"  # mounts' edges set by eye (prints.plate_cut)
PRINT_PROPOSALS = PILOT / "proposals.json"  # a print proposed for each photo not in 3D
PRINT_ANSWERS = OVERRIDES / "print_answers.jsonl"  # the prints proposed, said yes or no
LIDAR_MNS = RAW / "lidar_mns"  # IGN's LiDAR HD surface model, patches around panoramas
# photos looked at for landmarks: their image's hash, and the references' as used (looked at
# again when either changes)
PROPOSED = RAW / "proposed.json"
# today's pictures of the landmarks, boxed by the user (see proposals): the boxes, the pictures
REFERENCES = OVERRIDES / "landmark_refs.jsonl"
REFERENCE_PICTURES = RAW / "landmark_refs"
ANSWER_FILES = (ANCHORS, PLACINGS, SIGHTS, REVIEWS, PRINT_ANSWERS)  # what the light update reads
REFRESH_LOCK = PILOT / ".mise-a-jour.lock"  # one light update at a time
