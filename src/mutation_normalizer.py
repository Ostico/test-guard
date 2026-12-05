"""Read mutation reports into one list of Mutant, whatever engine wrote them.

Supported: the open mutation testing report schema (stryker-mutator/
mutation-testing-elements), read as is, and Infection's JSON log. A new engine is
a parse_<engine>(), a MutationFormat member with its detect_mutation_format()
branch, and its entry in _PARSERS.
"""

from __future__ import annotations

import glob
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from enum import Enum
from typing import Any, cast

from src.coverage_normalizer import clean_report_path, detect_path_prefix
from src.models import Mutant, MutantStatus


class MutationReportError(ValueError):
    """A configured mutation report is missing or unreadable.

    The message is shown to the PR author as the Layer 0 FAIL reason.
    """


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


def parse_infection(data: dict[str, Any]) -> list[Mutant]:
    """Convert Infection's JSON log; every list is optional.

    Each Infection mutant also carries the whole original and mutated file; they
    are not copied.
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
            mutants.append(
                Mutant(
                    file=path,
                    line=cast(int, line),
                    mutator=_text(mutator.get("mutatorName")),
                    status=status,
                    diff=_text(entry.get("diff")),
                )
            )
    return mutants


def parse_stryker(data: dict[str, Any]) -> list[Mutant]:
    """Read the mutation testing report schema."""
    mutants: list[Mutant] = []
    files: dict[str, Any] = data["files"]
    for path, raw_file in files.items():
        if not path:
            raise MutationReportError("a file entry has an empty path")
        file_entry = _require_dict(raw_file, f"{path}: file entry")
        source = file_entry.get("source")
        lines = (
            [line.removesuffix("\r") for line in source.split("\n")]
            if isinstance(source, str)
            else None
        )
        for raw_mutant in _as_list(file_entry.get("mutants"), f"{path}: mutants"):
            raw = _require_dict(raw_mutant, f"{path}: a mutant")
            try:
                status = MutantStatus(raw.get("status"))
            except ValueError as err:
                raise MutationReportError(
                    f"{path}: unknown mutant status {raw.get('status')!r}"
                ) from err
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
                )
            )
    return mutants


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


_PARSERS: dict[MutationFormat, Callable[[dict[str, Any]], list[Mutant]]] = {
    MutationFormat.STRYKER: parse_stryker,
    MutationFormat.INFECTION: parse_infection,
}


def load_mutation_reports(
    patterns: list[str], changed_files: Sequence[str] = ()
) -> list[tuple[str, list[Mutant]]]:
    """Load every report the patterns name, in pattern order then sorted glob order.

    Returns each report's path with its mutants. Each report's paths are made
    git-relative on their own (normalize_mutant_paths against changed_files), so
    reports written under different roots all match.

    Raises:
        MutationReportError: A pattern matches nothing, or a file is unreadable,
            not JSON, or of an unknown format.
    """
    changed = list(changed_files)
    reports: list[tuple[str, list[Mutant]]] = []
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
            reports.append((path, normalize_mutant_paths(_load_report(path), changed)))
    return reports


def _load_report(path: str) -> list[Mutant]:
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
