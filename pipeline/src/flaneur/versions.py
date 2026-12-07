"""What each step's kept results are made by, besides what they are made from: one version per
step, written beside its results; a result kept under another version is made again.

Raise a step's version (any new value: say, append "+1") when a change can change what the step
computes, its tuned numbers included; never for a change that cannot (a refactor, a comment, code
moved or removed). Its results are then made again (a night), and what was said of them by
hand is carried over only where it still applies.

The values are those the code's own hashes gave on 2026-12-07, when the keys stopped being
hashes of the code's text: nothing kept went stale at the change."""

MATCH = "8375b595089efd8d"  # match, buildings, landmarks: every camera found and checked
WALLS = "6531cfc60ced1252"  # facades, depth, segment: the walls fitted (beside WALLS_VERSION)
REGISTERING = "567e86a29bb2fffc"  # bridging, registration, placed: a photo laid in its panorama
PRINTS = "f7b92c519835a586"  # the prints fitted (tirages)
PROPOSALS = "743c646d3c36a504"  # the prints proposed (propositions): the user's answers to them
DIRECT = {"disk": "865bde8f444a07f9", "lomag": "1fa333dd06ea071e"}  # a photo matched directly
LOMAG = "fd8a962d"  # LoMa-G's own code and LoMa's revision: raise when either changes
CHAIN = "5a346ad3"  # chaining and its check, with their numbers and the areas
SURVEY = "1"  # releve: the volunteers' panoramas set on the survey
