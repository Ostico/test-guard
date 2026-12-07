"""Diff-analysis helpers shared across layers.

Kept layer-agnostic on purpose: Layer 1 (coverage) and Layer 3 (AI) both need
to reason about whether a change is trivial, so the logic lives here rather
than being owned by any single layer.
"""

import re

_IMPORT_RE = re.compile(
    r"(?:"
    r"^import\s"
    r"|^from\s+\S+\s+import\s"
    r"|require\s*\("
    r"|^include\s"
    r"|^#include\b"
    r"|^use\s"
    r")",
    re.IGNORECASE,
)

_COMMENT_PREFIXES = ("//", "/*", "*", "--", "#")


def is_trivial_diff(diff: str) -> bool:
    """Return True if the diff contains only whitespace or comment changes.

    Import changes are treated as non-trivial even though they look like
    single-line additions — they alter module dependencies and can introduce
    side effects that warrant test coverage.

    A diff is trivial only when every changed line (+ or -) is either blank,
    a comment, or pure whitespace after stripping the diff prefix.
    """
    for line in diff.splitlines():
        if not (line.startswith("+") or line.startswith("-")):
            continue
        content = line[1:].strip()
        if not content:
            continue
        if _IMPORT_RE.search(content):
            # Import changes affect module dependencies — not trivial.
            return False
        if content.startswith(_COMMENT_PREFIXES):
            continue
        return False
    return True


_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def added_lines(patch: str) -> set[int]:
    """Return the new-file line numbers of the lines a unified-diff ``patch`` adds.

    A changed line shows up as a removal plus an addition, so it is included.
    The patch holds hunks only: GitHub's ``files[].patch``, or one file's hunks
    from a local ``git diff`` (src.git_diff).
    """
    lines: set[int] = set()
    current = 0
    # Split on "\n" only: str.splitlines() also breaks on form feeds and other
    # separators that can sit inside a source line, which would shift the count.
    for raw in patch.split("\n"):
        line = raw.removesuffix("\r")
        header = _HUNK_HEADER_RE.match(line)
        if header:
            current = int(header.group(1))
        elif line.startswith("+"):
            lines.add(current)
            current += 1
        elif line.startswith(" ") or line == "":
            current += 1
        # "-" lines and "\ No newline at end of file" are not in the new file.
    return lines
