"""The lines a PR adds, read from the local checkout with `git diff`.

A mutation engine runs on the commit the workflow checked out; on
`pull_request` that is the merge commit. GitHub's patches number lines as the
PR head and are empty for large files, so Layer 0 reads the local diff, as
Layer 1 (diff-cover) does, and its line numbers match the engine's report.
"""

from __future__ import annotations

import re
import subprocess

from src.workflow_commands import command_data

_GIT_TIMEOUT_SECONDS = 60

# git's C-style quoting of unusual paths: one-letter escapes and octal bytes.
_ESCAPES = {
    b"a": b"\a",
    b"b": b"\b",
    b"t": b"\t",
    b"n": b"\n",
    b"v": b"\v",
    b"f": b"\f",
    b"r": b"\r",
    b'"': b'"',
    b"\\": b"\\",
}
_ESCAPE_RE = re.compile(rb'\\([0-7]{3}|[abtnvfr"\\])')


def local_patches(base_ref: str) -> dict[str, str] | None:
    """Hunks of each file `git diff origin/<base_ref>...HEAD` adds or changes, by new path.

    None when base_ref is empty (not a pull request event: nothing to diff against), and None with a
    ::warning:: naming the reason when git cannot produce the diff (no git, a shallow clone without
    the base, a timeout).
    """
    if not base_ref:
        return None
    command = [
        "git",
        "-c",
        "core.quotePath=false",
        "diff",
        "--unified=0",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        # Fixed prefixes: a user's diff.noprefix or diff.mnemonicPrefix cannot move the paths.
        "--src-prefix=a/",
        "--dst-prefix=b/",
        "--find-renames",
        "--diff-filter=AMR",
        # Three dots: from the merge base, so the diff is the PR's change only.
        f"origin/{base_ref}...HEAD",
        # A missing base is then "bad revision", not a guess that it was a path.
        "--",
    ]
    try:
        result = subprocess.run(command, capture_output=True, timeout=_GIT_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as exc:
        reason = str(exc)
    else:
        if result.returncode == 0:
            return _split(result.stdout.decode("utf-8", "surrogateescape"))
        last_line = result.stderr.decode("utf-8", "replace").strip().rsplit("\n", 1)[-1]
        reason = last_line or f"exit code {result.returncode}"
    print(
        f"::warning::Layer 0 could not diff against origin/{command_data(base_ref)}: "
        f"{command_data(reason)}; it uses GitHub's patches, whose line numbers follow the PR head"
    )
    return None


def _split(text: str) -> dict[str, str]:
    """Per-file hunk text of a `git diff` output, keyed by the path after `b/`.

    Splits on "\\n" only: a "\\r" is content, and `diff_utils.added_lines`
    strips it from a CRLF line itself. No hunk line starts with "diff --git "
    or "@@" (each begins with "+", "-", " " or "\\"), so both mark headers.
    """
    patches: dict[str, str] = {}
    for section in ("\n" + text).split("\ndiff --git ")[1:]:
        header, hunk_start, hunks = section.partition("\n@@")
        # Only a header names the file: inside the hunks, an added "++ " line is content.
        names = [line[4:] for line in header.split("\n") if line.startswith("+++ ")]
        path = _new_path(names[0]) if names else None
        if path and hunk_start:
            patches[path] = "@@" + hunks
    return patches


def _new_path(name: str) -> str | None:
    """The repository path a `+++ ` header names, or None for /dev/null."""
    # git ends the name with a tab when it holds a space.
    name = name.removesuffix("\t")
    if name == "/dev/null":
        return None
    # git quotes a path that holds a quote, so a leading quote always opens one.
    if name.startswith('"'):
        quoted = name[1:-1].encode("utf-8", "surrogateescape")
        name = _ESCAPE_RE.sub(_unescape, quoted).decode("utf-8", "surrogateescape")
    return name.removeprefix("b/")


def _unescape(match: re.Match[bytes]) -> bytes:
    """The byte one quoted-path escape stands for: three octal digits, or one letter."""
    code = match[1]
    return bytes([int(code, 8)]) if len(code) == 3 else _ESCAPES[code]
