"""The glob matcher for every pattern a user gives Test-Guard.

src_pattern and test_template of test-patterns, exclude-patterns and mutation-paths all
match the same way: fnmatch rules, case-sensitive, so ``*`` also crosses ``/``; but a
whole-segment ``**/`` also matches no directory at all, so ``src/**/*.php`` matches
``src/Foo.php`` and ``**/*.py`` matches ``main.py``.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from functools import lru_cache

# fnmatch.translate wraps its regex as (?s:...)\Z on every Python Test-Guard supports.
_TRANSLATE_PREFIX = "(?s:"
_TRANSLATE_SUFFIX = ")\\Z"


def matches_glob(path: str, pattern: str) -> bool:
    """Whether path matches pattern, with ``**/`` also matching no directory."""
    return _cached_compile(pattern).match(path) is not None


def matches_any_glob(path: str, patterns: Iterable[str]) -> bool:
    """Whether path matches one of the patterns; False when there are none."""
    return any(matches_glob(path, pattern) for pattern in patterns)


def _compile(pattern: str) -> re.Pattern[str]:
    """One regex for pattern: each run of whole-segment ``**/`` becomes ``(?:.*/)?``.

    ``(?:.*/)?`` matches what ``**/`` matches in fnmatch (``.*/``, one directory or more)
    or nothing at all. The rest of the pattern is translated by fnmatch.
    """
    parts = [_fnmatch_body(part) for part in _split_at_double_star_segments(pattern)]
    return re.compile(_TRANSLATE_PREFIX + "(?:.*/)?".join(parts) + _TRANSLATE_SUFFIX)


def _split_at_double_star_segments(pattern: str) -> list[str]:
    """The pattern cut at each run of whole-segment ``**/``, which is dropped.

    A ``**/`` is a whole segment at the start of the pattern or after a ``/``. Inside a
    segment (``foo**/``) or inside a bracket expression (``[**/]``) it is plain fnmatch.
    Brackets are read as fnmatch reads them: ``[`` opens one only when a ``]`` closes it,
    and a ``]`` right after ``[`` or ``[!`` is a member.
    """
    parts: list[str] = []
    start = i = 0
    while i < len(pattern):
        if pattern[i] == "[":
            end = i + 1
            if pattern.startswith("!", end):
                end += 1
            if pattern.startswith("]", end):
                end += 1
            end = pattern.find("]", end)
            if end != -1:
                i = end + 1
                continue
        elif pattern.startswith("**/", i) and (i == 0 or pattern[i - 1] == "/"):
            parts.append(pattern[start:i])
            while pattern.startswith("**/", i):
                i += 3
            start = i
            continue
        i += 1
    parts.append(pattern[start:])
    return parts


def _fnmatch_body(pattern: str) -> str:
    """fnmatch.translate(pattern) without its (?s: ... )\\Z wrapper."""
    regex = fnmatch.translate(pattern)
    if not (regex.startswith(_TRANSLATE_PREFIX) and regex.endswith(_TRANSLATE_SUFFIX)):
        raise RuntimeError(f"unexpected fnmatch.translate output: {regex!r}")
    return regex[len(_TRANSLATE_PREFIX) : -len(_TRANSLATE_SUFFIX)]


# Layer 2 matches every repository file against each test template, so each pattern is
# compiled once. Not a decorator: mutation testing skips decorated functions.
_cached_compile = lru_cache(maxsize=1024)(_compile)
