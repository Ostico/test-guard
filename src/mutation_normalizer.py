"""Read mutation reports into one list of Mutant, whatever engine wrote them.

Supported: the open mutation testing report schema (stryker-mutator/
mutation-testing-elements), read as is, and Infection's JSON log. A new engine is
a parse_<engine>(), a MutationFormat member with its detect_mutation_format()
branch, and its entry in _PARSERS. The parser sets Mutant.key to what tells two
mutants on one line with one mutator apart; left "", Layer 0 merges them as one
mutant across reports.
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, NamedTuple, cast

from src.coverage_normalizer import clean_report_path, detect_path_prefix, is_absolute_path
from src.models import Mutant, MutantStatus


class MutationReportError(ValueError):
    """A configured mutation report is missing or unreadable.

    The message is shown to the PR author as the Layer 0 FAIL reason.
    """


class ParseResult(NamedTuple):
    """What a parser read: the mutants, and problems that hide some of them.

    A note never breaks the report; Layer 0 prints it as a ``::warning::``.
    """

    mutants: list[Mutant]
    notes: list[str]


@dataclass(frozen=True)
class MutationReport:
    """One configured report: its path, its mutants (git-relative) and its notes."""

    path: str
    mutants: list[Mutant]
    notes: tuple[str, ...] = ()


class MutationFormat(Enum):
    STRYKER = "stryker"
    INFECTION = "infection"
    UNKNOWN = "unknown"


# Infection puts each mutant in the list named after its status.
_INFECTION_STATUS = {
    "escaped": MutantStatus.SURVIVED,
    "killed": MutantStatus.KILLED,
    "killedByStaticAnalysis": MutantStatus.KILLED,
    "timeouted": MutantStatus.TIMEOUT,
    "uncovered": MutantStatus.NO_COVERAGE,
    "errored": MutantStatus.RUNTIME_ERROR,
    "syntaxErrors": MutantStatus.COMPILE_ERROR,
    "ignored": MutantStatus.IGNORED,
}


def detect_mutation_format(data: object) -> MutationFormat:
    """Tell a mutation report's format from its parsed JSON."""
    if not isinstance(data, dict):
        return MutationFormat.UNKNOWN
    report = cast(dict[str, Any], data)
    if "schemaVersion" in report and isinstance(report.get("files"), dict):
        return MutationFormat.STRYKER
    if any(isinstance(report.get(key), list) for key in _INFECTION_STATUS):
        return MutationFormat.INFECTION
    return MutationFormat.UNKNOWN


def _as_dict(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _as_list(value: object, where: str) -> list[Any]:
    """A list from the report; absent (None) is empty, any other type is broken."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise MutationReportError(f"{where} is not a list")
    return cast(list[Any], value)


def _require_dict(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise MutationReportError(f"{where} is not an object")
    return cast(dict[str, Any], value)


def _is_position(value: object) -> bool:
    """A 1-based line or column: a real int (not bool, not float), at least 1."""
    return type(value) is int and value >= 1


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


# Every 1.x and 2.x form seen in the wild: "1", "1.0", "1.7", "2", "2.0".
_SCHEMA_VERSION = re.compile(r"[12](\.[0-9]+){0,2}")
_STATUS_BY_VALUE = {status.value: status for status in MutantStatus}


def _check_schema_version(value: object) -> None:
    # JSON gives str, int, float, bool, None, list or dict: only a string or a
    # number can print as "2" or "1.7" (True prints as "True").
    if not _SCHEMA_VERSION.fullmatch(str(value)):
        raise MutationReportError(
            f"unsupported schemaVersion {json.dumps(value)}; "
            "Test-Guard reads schema versions 1 and 2"
        )


def _project_prefix(value: object) -> str:
    """An absolute projectRoot as a "/"-separated prefix ending in "/"; else ""."""
    if not isinstance(value, str):
        return ""
    root = value.replace("\\", "/")
    return root.rstrip("/") + "/" if is_absolute_path(root) else ""


def _unknown_status_note(unknown: list[str]) -> list[str]:
    if not unknown:
        return []
    names = ", ".join(sorted(set(unknown)))
    return [f"not counted: {len(unknown)} mutants with unknown status ({names})"]


def parse_infection(data: dict[str, Any]) -> ParseResult:
    """Convert Infection's JSON log; every list is optional.

    Each Infection mutant also carries the whole original and mutated file; they
    are not copied. The key is the diff.
    """
    mutants: list[Mutant] = []
    for key, status in _INFECTION_STATUS.items():
        for raw in _as_list(data.get(key), f"'{key}'"):
            entry = _as_dict(raw)
            mutator = _as_dict(entry.get("mutator"))
            path = mutator.get("originalFilePath")
            line = mutator.get("originalStartLine")
            if not isinstance(path, str) or not path or not _is_position(line):
                raise MutationReportError(
                    f"a mutant in '{key}' has no valid mutator.originalFilePath or "
                    "mutator.originalStartLine"
                )
            diff = _text(entry.get("diff"))
            mutants.append(
                Mutant(
                    file=path,
                    line=cast(int, line),
                    mutator=_text(mutator.get("mutatorName")),
                    status=status,
                    diff=diff,
                    key=diff,
                )
            )
    return ParseResult(mutants, [])


def parse_stryker(data: dict[str, Any]) -> ParseResult:
    """Read the mutation testing report schema, versions 1 and 2.

    Keys use "/" separators. A relative key is joined to an absolute projectRoot
    (StrykerJS cwd, Muter project root), so normalize_mutant_paths() can strip the
    checkout prefix; a relative projectRoot is ignored (Stryker4s writes keys that
    already start with it). Statuses outside the schema are skipped and counted in
    a note. The key is "start_col:end_line:end_col:replacement".
    """
    _check_schema_version(data.get("schemaVersion"))
    prefix = _project_prefix(data.get("projectRoot"))
    mutants: list[Mutant] = []
    unknown: list[str] = []
    files: dict[str, Any] = data["files"]
    for key, raw_file in files.items():
        if not key:
            raise MutationReportError("a file entry has an empty path")
        # "./src/a.ts" under a projectRoot must join as "<root>/src/a.ts".
        path = clean_report_path(key)
        if not is_absolute_path(path):
            path = prefix + path
        file_entry = _require_dict(raw_file, f"{path}: file entry")
        source = file_entry.get("source")
        lines = (
            [line.removesuffix("\r") for line in source.split("\n")]
            if isinstance(source, str)
            else None
        )
        for raw_mutant in _as_list(file_entry.get("mutants"), f"{path}: mutants"):
            raw = _require_dict(raw_mutant, f"{path}: a mutant")
            raw_status = raw.get("status")
            if not isinstance(raw_status, str):
                raise MutationReportError(f"{path}: a mutant has no status")
            status = _STATUS_BY_VALUE.get(raw_status)
            if status is None:
                unknown.append(raw_status)
                continue
            location = _as_dict(raw.get("location"))
            start = _as_dict(location.get("start"))
            end = _as_dict(location.get("end"))
            position = (start.get("line"), start.get("column"), end.get("line"), end.get("column"))
            if not all(_is_position(value) for value in position):
                raise MutationReportError(f"{path}: a mutant has no valid location")
            start_line, start_col, end_line, end_col = cast(tuple[int, int, int, int], position)
            replacement = raw.get("replacement")
            diff = ""
            # A location past the end of source would diff the wrong line: show none.
            if lines is not None and isinstance(replacement, str) and end_line <= len(lines):
                diff = _stryker_diff(
                    lines[start_line - 1 : end_line], start_col, end_col, replacement
                )
            mutants.append(
                Mutant(
                    file=path,
                    line=start_line,
                    mutator=_text(raw.get("mutatorName")),
                    status=status,
                    diff=diff,
                    key=f"{start_col}:{end_line}:{end_col}:{_text(replacement)}",
                )
            )
    return ParseResult(mutants, _unknown_status_note(unknown))


def _stryker_diff(original: list[str], start_col: int, end_col: int, replacement: str) -> str:
    """Show the source lines a mutant touches, then the same lines mutated.

    Columns are 1-based and the end is exclusive: start_col is on the first line of
    ``original``, end_col on the last. An empty replacement deletes the span.
    """
    if not original:
        return ""
    mutated = original[0][: start_col - 1] + replacement + original[-1][end_col - 1 :]
    removed = "\n".join(f"-{line}" for line in original)
    added = "\n".join(f"+{line}" for line in mutated.split("\n"))
    return f"{removed}\n{added}"


_PARSERS: dict[MutationFormat, Callable[[dict[str, Any]], ParseResult]] = {
    MutationFormat.STRYKER: parse_stryker,
    MutationFormat.INFECTION: parse_infection,
}


def load_mutation_reports(
    patterns: list[str], changed_files: Sequence[str] = ()
) -> list[MutationReport]:
    """Load every report the patterns name, in pattern order then sorted glob order.

    Returns one MutationReport per report file. Each report's paths are made
    git-relative on their own (normalize_mutant_paths against changed_files), so
    reports written under different roots all match.

    Raises:
        MutationReportError: A pattern matches nothing, or a file is unreadable,
            not JSON, or of an unknown format.
    """
    changed = list(changed_files)
    reports: list[MutationReport] = []
    seen: set[str] = set()
    for pattern in patterns:
        # An existing path is taken as written, so "[" or "*" in a file name is no glob.
        paths = [pattern] if os.path.exists(pattern) else sorted(glob.glob(pattern, recursive=True))
        if not paths:
            raise MutationReportError(f"no mutation report matches {pattern!r}")
        for path in paths:
            # Overlapping patterns or two spellings of one file (a.json, ./a.json) would
            # otherwise count a report's mutants twice.
            real = os.path.realpath(path)
            if real in seen:
                continue
            seen.add(real)
            mutants, notes = _load_report(path)
            reports.append(
                MutationReport(path, normalize_mutant_paths(mutants, changed), tuple(notes))
            )
    return reports


def _load_report(path: str) -> ParseResult:
    # A directory, FIFO or device (a committed link to /dev/zero) is no report.
    if not os.path.isfile(path):
        raise MutationReportError(f"{path}: not a regular file")
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as err:
        raise MutationReportError(f"{path}: cannot read a JSON mutation report ({err})") from err

    parser = _PARSERS.get(detect_mutation_format(data))
    if parser is None:
        raise MutationReportError(
            f"{path}: not a mutation testing report schema or Infection JSON report"
        )
    try:
        return parser(data)
    except MutationReportError as err:
        raise MutationReportError(f"{path}: {err}") from err


def normalize_mutant_paths(mutants: list[Mutant], changed_files: list[str]) -> list[Mutant]:
    """Make one report's paths git-relative, the way coverage paths are."""
    unique_paths = list(dict.fromkeys(m.file for m in mutants))
    prefix = detect_path_prefix(unique_paths, changed_files)
    # Reports hold thousands of mutants over few files: clean each path once, and
    # copy a Mutant only when its path changes.
    cleaned = {path: clean_report_path(path, prefix) for path in unique_paths}
    return [m if cleaned[m.file] == m.file else replace(m, file=cleaned[m.file]) for m in mutants]
