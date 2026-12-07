"""Where the pipeline keeps what it reads and writes: its data, the site's, and each file
in them. Read as `paths.X` when used (never copied by `from flaneur.paths import X`): tests move
them all into their own folder."""

from pathlib import Path

from flaneur import match

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
DB_PATH = DATA / "flaneur.sqlite"
WEB_DATA = ROOT / "web" / "public" / "data"  # the walk, as the site reads it (not versioned)
WEB_MODULES = ROOT / "web" / "node_modules"  # the confirmation page's 360° viewer, read from there
# the images of photos only seeded (placements.SEED): matched, never published until confirmed
SEEDED = DATA / "pilot" / "seeded"
REVIEWS = DATA / "overrides" / "reviews.jsonl"
SIGHTS = DATA / "overrides" / "sights.jsonl"  # the landmarks marked in photos, by hand
SURVEYED = DATA / "pilot" / "panorama_survey.json"  # volunteers' panoramas set right on the survey
SURVEYED_FROM = DATA / "pilot" / "panorama_survey_inputs.json"  # what it was made from (releve)
POSES = DATA / "pilot" / "panorama_poses.json"  # stored corrections, none applied (see poses)
VIEW_STRUCTURE = (  # each panorama's views' pixel classes (see segment), as views are cut now
    DATA / "raw" / "view_structure" / f"{match.VIEW_SIDE}_{match.VIEW_FOV}_{match.VIEW_PITCH}"
)
PAIR_MATCHES = (  # each pair's raw matches, made once (matcher), as views are cut now
    DATA / "raw" / "pair_matches" / f"{match.VIEW_SIDE}_{match.VIEW_FOV}_{match.VIEW_PITCH}"
)
WALLS_FITTED = DATA / "raw" / "walls_fitted"  # each panorama's walls fitted, kept (see _Scenes)
FIXES = DATA / "pilot" / "panorama_fixes.json"  # panoramas placed with each other (reconstruct)
PLACINGS = DATA / "overrides" / "placings.jsonl"  # the user's answers on the placing page
WALLS = DATA / "overrides" / "walls.jsonl"  # today's walls drawn and removed by hand
TILTS = DATA / "pilot" / "panorama_tilts.json"  # how each one's camera leaned (level)
AGREED = DATA / "pilot" / "panorama_agreed.json"  # each turned to agree with its neighbours
# (accorder)
PANORAMAS = DATA / "raw" / "panoramas"  # their pictures
MATCHES = DATA / "pilot" / "matches.json"  # old photos situated against today (match)
# how far each photo got with each matcher, and why not further
MATCH_TRACE = DATA / "pilot" / "match_trace.json"
CHECK_TRACE = DATA / "pilot" / "match_check_trace.json"  # the same, for the known-answer check
MATCH_CHECK = DATA / "pilot" / "match_check.json"  # the known-answer check's last result
CHAINS = DATA / "pilot" / "chains.json"  # old photos placed from old photos (chain)
CHAIN_CHECK = DATA / "pilot" / "chain_check.json"  # the chaining's known-answer check
# Cameras matching turned down although many points agreed with them, once proposed to the
# user (`presque`, 11–12 November; dropped by its rule: 37 % right, 50 % wanted): the file is
# kept as answered (a yes is a placement, a near comes first on the placing page).
PROPOSED_CAMERAS = DATA / "pilot" / "proposed_cameras.json"
ANCHORS = DATA / "overrides" / "anchors.jsonl"  # the user's yes or no to photos placed
WRONG_PAIRS = DATA / "overrides" / "wrong_pairs.jsonl"  # pairs the user marked wrong
CHAINED_POINTS = DATA / "raw" / "chained"  # the points chained photos were placed from
EYE_CHECKS = DATA / "pilot" / "eye_checks.jsonl"  # placements looked at while the user was away
REGISTERED = DATA / "pilot" / "registered.json"  # each placement of match registered on its own
PLACED_PHOTOS = DATA / "pilot" / "placed.json"  # the photos placed, each with its status
CHECKED_AREAS = DATA / "pilot" / "checked_areas.json"  # each area's matchers passing the check
PROPOSALS = DATA / "pilot" / "proposals_3d.json"  # each photo proposed in its nearest panorama
CARRIED = DATA / "pilot" / "carried.json"  # each photo placed, on its neighbouring panoramas
PRINT_MATCHES = DATA / "raw" / "prints"  # each photo shown matched against each panorama it is in
PRINT_PAIRS = PRINT_MATCHES / "pairs"  # today's pairs made for them only: the walls never see them
PRINTS = DATA / "pilot" / "prints.json"  # each photo shown, its print in each panorama it is in
PRINT_CHOICES = DATA / "overrides" / "print_choices.jsonl"  # the prints proposed, answered
PLATE_CUTS = DATA / "overrides" / "plate_cuts.jsonl"  # mounts' edges set by eye (prints.plate_cut)
PRINT_PROPOSALS = DATA / "pilot" / "proposals.json"  # a print proposed for each photo not in 3D
PRINT_ANSWERS = DATA / "overrides" / "print_answers.jsonl"  # the prints proposed, said yes or no
LIDAR_MNS = DATA / "raw" / "lidar_mns"  # IGN's LiDAR HD surface model, patches around panoramas
# photos looked at for landmarks: their image's hash, and the references' as used (looked at
# again when either changes)
PROPOSED = DATA / "raw" / "proposed.json"
REFERENCES = DATA / "overrides" / "landmark_refs.jsonl"  # today's pictures of the landmarks,
REFERENCE_PICTURES = DATA / "raw" / "landmark_refs"  # boxed by the user (see proposals)
ANSWER_FILES = (ANCHORS, PLACINGS, SIGHTS, REVIEWS, PRINT_ANSWERS)  # what the light update reads
REFRESH_LOCK = DATA / "pilot" / ".mise-a-jour.lock"  # one light update at a time
