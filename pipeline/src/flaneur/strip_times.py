"""The hand annotations (data/overrides/*.jsonl) as git keeps them: without when each was made
nor how long it took (`at`, `seconds`), which stay on this computer only. A git "clean" filter:
reads a file on stdin, writes it on stdout; a line without them, or not JSON, as it is.

    git config filter.annotation-times.clean "python3 pipeline/src/flaneur/strip_times.py"
    git config filter.annotation-times.smudge cat
    git config filter.annotation-times.required true
"""

import json
import sys

TIMES = ("at", "seconds")  # when an annotation was made, how long it took


def stripped(line: str) -> str:
    """A line of annotations without its times (as the pages write a row, see append_row)."""
    try:
        row = json.loads(line)
    except ValueError:
        return line
    if not isinstance(row, dict) or not any(k in row for k in TIMES):
        return line
    kept = {k: v for k, v in row.items() if k not in TIMES}
    return json.dumps(kept, ensure_ascii=False) + ("\n" if line.endswith("\n") else "")


if __name__ == "__main__":
    sys.stdout.writelines(stripped(line) for line in sys.stdin)
