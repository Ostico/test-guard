"""Read mutation reports into one list of Mutant, whatever engine wrote them.

Supported: the open mutation testing report schema (stryker-mutator/
mutation-testing-elements), read as is, Infection's JSON log, PIT's
mutations.xml and mutmut's .meta files.

How a report is told apart: load_mutation_reports sends the .meta files a
pattern names (every *.py.meta under a directory, see _report_paths) to
parse_mutmut as one report. _load_report reads any other file: one starting
with "<" is PIT, the rest is JSON whose format detect_mutation_format() names.

Adding an engine:
- JSON: a parse_<engine>(data) -> ParseResult, a MutationFormat member with
  its detect_mutation_format() branch, and its entry in _PARSERS.
- One file of another type: a branch in _load_report, before the JSON read.
- Many files that make one report, like mutmut's: group them in
  load_mutation_reports, the way .meta files are grouped.

The parser sets Mutant.key to what tells two mutants on one line with one
mutator apart; left "", Layer 0 merges them as one mutant across reports.
"""

from __future__ import annotations

import codecs
import glob
import json
import os
import posixpath
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, NamedTuple, cast
from xml.etree import ElementTree as ET

from src.coverage_normalizer import clean_report_path, detect_path_prefix, is_absolute_path
from src.models import Mutant, MutantStatus


class MutationReportError(ValueError):
    """A configured mutation report is missing or unreadable.

    The message is shown to the PR author as the Layer 0 FAIL reason.
    """


class MissingMutationReportError(MutationReportError):
    """A pattern names no report: it matches no file, or names a directory with no .meta file."""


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
    (StrykerJS cwd, Stryker4s base directory, Muter project root), so
    normalize_mutant_paths() can strip the checkout prefix; a relative projectRoot
    is ignored (keys written with one may already start with it). Statuses outside
    the schema are skipped and counted in a note. The key is
    "start_col:end_line:end_col:replacement".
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


# PIT's DetectionStatus; the "detected" attribute is derived from it.
_PIT_STATUS = {
    "KILLED": MutantStatus.KILLED,
    "SURVIVED": MutantStatus.SURVIVED,
    "NO_COVERAGE": MutantStatus.NO_COVERAGE,
    "TIMED_OUT": MutantStatus.TIMEOUT,
    "NON_VIABLE": MutantStatus.COMPILE_ERROR,
    "RUN_ERROR": MutantStatus.RUNTIME_ERROR,
    "MEMORY_ERROR": MutantStatus.RUNTIME_ERROR,
    "EQUIVALENT": MutantStatus.IGNORED,
    "NOT_STARTED": MutantStatus.PENDING,
    "STARTED": MutantStatus.PENDING,
}


# A Maven or Gradle Java source root: below it, the path is the package.
_JAVA_ROOT = re.compile(r"(?:^|/)src/[^/]+/java/")


def _report_head(path: str) -> bytes:
    """The first 1024 bytes without a BOM and leading whitespace.

    Raises:
        OSError: The file cannot be read.
    """
    with open(path, "rb") as handle:
        head = handle.read(1024)
    return head.removeprefix(codecs.BOM_UTF8).lstrip()


def parse_pit(path: str, changed_files: Sequence[str]) -> ParseResult:
    """Read PIT's mutations.xml, placing each class on one of the changed files.

    PIT names a class and its source file name, not a path. Layer 0 judges only
    the changed files, so each mutant goes on the changed file that ends with its
    package path, else on the one changed file left with that file name. A file
    under a Java source root (src/<set>/java/) has its package in its path, so
    the file name alone never places a class there: with one report per module,
    that file can belong to another module's class of the same name. A class
    with several candidate files, or sharing its one file with another class,
    keeps its package path, and a note names the files.
    The key is the method, its descriptor and the instruction indexes.
    """
    found: list[Mutant] = []
    unknown: list[str] = []
    try:
        if _report_head(path).lower().startswith((b"<html", b"<!doctype html")):
            raise MutationReportError(
                "an HTML report; for PIT, add XML to outputFormats and point "
                "mutation-report at mutations.xml"
            )
        with open(path, "rb") as handle:
            # expat limits entity expansion and ElementTree loads no external
            # entity, so an untrusted report cannot blow up memory or read files.
            events = ET.iterparse(handle, events=("start", "end"))  # noqa: S314
            _, root = next(events)
            if root.tag != "mutations":
                raise MutationReportError(f"not a PIT mutations.xml (root <{root.tag}>)")
            for event, element in events:
                if event == "end" and element.tag == "mutation":
                    _read_pit_mutation(element, found, unknown)
                    root.clear()
    except (OSError, ET.ParseError) as err:
        raise MutationReportError(f"cannot read an XML mutation report ({err})") from err
    mutants, notes = _place_pit_mutants(found, changed_files)
    return ParseResult(mutants, notes + _unknown_status_note(unknown))


def _read_pit_mutation(element: ET.Element, found: list[Mutant], unknown: list[str]) -> None:
    """Append the mutant on its package path (placed later), or its unknown status."""
    source_file = element.findtext("sourceFile")
    mutated_class = element.findtext("mutatedClass")
    line_text = element.findtext("lineNumber", "")
    # int() refuses more than 4300 digits; no source file has a billion lines.
    valid = line_text.isascii() and line_text.isdigit() and len(line_text) <= 9
    line = int(line_text) if valid else 0
    if not source_file or not mutated_class or line < 1:
        raise MutationReportError(
            "a <mutation> has no valid sourceFile, mutatedClass or lineNumber"
        )
    raw_status = element.get("status")
    if raw_status is None:
        raise MutationReportError("a <mutation> has no status")
    status = _PIT_STATUS.get(raw_status)
    if status is None:
        unknown.append(raw_status)
        return
    package = mutated_class.rpartition(".")[0]
    indexes = ",".join(index.text or "" for index in element.iter("index"))
    method = element.findtext("mutatedMethod", "") + element.findtext("methodDescription", "")
    found.append(
        Mutant(
            file=posixpath.join(package.replace(".", "/"), source_file),
            line=line,
            mutator=element.findtext("mutator", "").rpartition(".")[2],
            status=status,
            diff=element.findtext("description", ""),
            key=f"{method}:{indexes}",
        )
    )


def _place_pit_mutants(
    found: list[Mutant], changed_files: Sequence[str]
) -> tuple[list[Mutant], list[str]]:
    """Move each mutant from its package path to its changed file (see parse_pit)."""
    candidates = list(dict.fromkeys(m.file for m in found))
    placed: dict[str, str] = {}
    # Why a class is not placed, as the note words it.
    unplaced: dict[str, str] = {}
    # Pass 1, by package path: a file found for one class only is claimed by it.
    for candidate in candidates:
        files = [f for f in changed_files if f == candidate or f.endswith("/" + candidate)]
        if len(files) == 1:
            placed[candidate] = files[0]
        elif files:
            unplaced[candidate] = _several_files(files)
    claimed = set(placed.values())
    # Pass 2, by file name, over the files no class claimed, outside Java roots.
    by_name: dict[str, list[str]] = {}
    for candidate in candidates:
        if candidate in placed:
            continue
        name = posixpath.basename(candidate)
        files = [
            f
            for f in changed_files
            if f not in claimed and posixpath.basename(f) == name and not _JAVA_ROOT.search(f)
        ]
        if len(files) == 1:
            by_name.setdefault(files[0], []).append(candidate)
        elif files:
            unplaced[candidate] = _several_files(files)
    for file, classes in by_name.items():
        if len(classes) == 1:
            placed[classes[0]] = file
            unplaced.pop(classes[0], None)
        else:
            for candidate in classes:
                unplaced[candidate] = f"match the same changed file as another class ({file})"
    counts = Counter(
        (posixpath.basename(m.file), unplaced[m.file]) for m in found if m.file in unplaced
    )
    notes = [f"not placed: {n} mutants of {name} {why}" for (name, why), n in counts.items()]
    mutants = [replace(m, file=placed[m.file]) if m.file in placed else m for m in found]
    return mutants, notes


def _several_files(files: list[str]) -> str:
    return f"match several changed files ({', '.join(sorted(files))})"


# mutmut's status_by_exit_code (mutmut 3.10.0, stats.py), None being not run
# yet. Any other integer is what mutmut calls suspicious or a segfault.
_MUTMUT_STATUS: dict[int | None, MutantStatus] = {
    1: MutantStatus.KILLED,
    3: MutantStatus.KILLED,
    0: MutantStatus.SURVIVED,
    36: MutantStatus.TIMEOUT,
    24: MutantStatus.TIMEOUT,
    -24: MutantStatus.TIMEOUT,
    152: MutantStatus.TIMEOUT,
    255: MutantStatus.TIMEOUT,
    33: MutantStatus.NO_COVERAGE,
    5: MutantStatus.NO_COVERAGE,
    37: MutantStatus.COMPILE_ERROR,
    34: MutantStatus.IGNORED,
    2: MutantStatus.PENDING,
    None: MutantStatus.PENDING,
}


# The "not placed" note names this many keys at most, so it stays one short line.
_NOTE_KEYS = 10


def parse_mutmut(meta_files: list[str], directory: str | None = None) -> ParseResult:
    """Read mutmut's .meta files, one per source file, as one report.

    The file is the .meta path without mutmut's mutants directory and the .meta
    suffix (see _mutmut_source; directory is the pattern the files were found
    under, if any). The line starts the mutant's source span, which mutmut
    writes from 3.9.0. The diff is the command that prints the mutant, and the
    key is mutmut's mutant name. A 0-byte .meta, or one without mutants, is
    skipped; a mutant without a source line is left out and named in a note.
    """
    mutants: list[Mutant] = []
    unplaced: list[str] = []
    for meta in meta_files:
        found, lost = _read_meta(meta, directory)
        mutants += found
        unplaced += lost
    keys = ", ".join(sorted(unplaced)[:_NOTE_KEYS])
    more = f" and {len(unplaced) - _NOTE_KEYS} more" if len(unplaced) > _NOTE_KEYS else ""
    notes = [f"not placed: {len(unplaced)} mutants without a source line ({keys}{more})"]
    return ParseResult(mutants, notes if unplaced else [])


def _read_meta(meta: str, directory: str | None) -> tuple[list[Mutant], list[str]]:
    """One .meta file: its mutants, and the keys of those without a source line."""
    file = _mutmut_source(meta, directory)
    _require_file(meta)
    if os.path.getsize(meta) == 0:
        return [], []
    data = _read_json(meta, "a mutmut .meta file")
    if not isinstance(data, dict):
        raise MutationReportError(f"{meta}: not a JSON object")
    raw = cast(dict[str, Any], data)
    raw_codes = raw.get("exit_code_by_key")
    codes = {} if raw_codes is None else _require_dict(raw_codes, f"{meta}: exit_code_by_key")
    if not codes:
        return [], []
    raw_spans = raw.get("source_span_by_key")
    if raw_spans is None:
        raise MutationReportError(
            f"{meta}: no source_span_by_key; mutmut >= 3.9.0 is required"
        )
    spans = _require_dict(raw_spans, f"{meta}: source_span_by_key")
    mutants: list[Mutant] = []
    unplaced: list[str] = []
    for key, code in codes.items():
        if code is not None and type(code) is not int:
            raise MutationReportError(
                f"{meta}: mutant {key} has exit code {json.dumps(code)}, not an integer"
            )
        span = spans.get(key)
        line = cast(list[Any], span)[0] if isinstance(span, list) and span else None
        if not _is_position(line):
            unplaced.append(key)
            continue
        mutants.append(
            Mutant(
                file=file,
                line=cast(int, line),
                mutator="mutmut",
                status=_MUTMUT_STATUS.get(code, MutantStatus.RUNTIME_ERROR),
                diff=f"mutmut show {key}",
                key=key,
            )
        )
    return mutants, unplaced


def _mutmut_source(meta: str, directory: str | None = None) -> str:
    """The source file a .meta describes: mutants/src/a.py.meta gives src/a.py.

    mutmut's tree starts at the first mutants/ component of the path. Under a
    directory pattern, the path is read from the pattern down, and the pattern
    is the tree itself when it is named mutants or holds no mutants/ (mutmut's
    mutants_dir setting). A relative prefix before the tree is made absolute,
    so normalize_mutant_paths strips it like a checkout prefix: that is the
    folder an artifact was downloaded to, or a package in a monorepo.
    """
    if directory is None:
        base, parts = "", meta.replace("\\", "/").split("/")
    else:
        base = posixpath.normpath(directory.replace("\\", "/"))
        parts = posixpath.relpath(meta.replace("\\", "/"), base).split("/")
    if directory is not None and (
        posixpath.basename(base) == "mutants" or "mutants" not in parts[:-1]
    ):
        before, rest = posixpath.dirname(base), parts
    elif "mutants" in parts[:-1]:
        cut = parts.index("mutants")
        # "/".join keeps the leading "" of an absolute path as "/".
        head = [base, *parts[:cut]] if base else parts[:cut]
        before, rest = "/".join(head), parts[cut + 1 :]
    else:
        raise MutationReportError(f"{meta}: a .meta file outside a mutants/ directory")
    file = "/".join(rest).removesuffix(".meta")
    before = posixpath.normpath(before)
    if before == ".":
        return file
    if not is_absolute_path(before):
        before = os.path.abspath(before).replace("\\", "/")
    return posixpath.join(before, file)


_PARSERS: dict[MutationFormat, Callable[[dict[str, Any]], ParseResult]] = {
    MutationFormat.STRYKER: parse_stryker,
    MutationFormat.INFECTION: parse_infection,
}


def load_mutation_reports(
    patterns: list[str], changed_files: Sequence[str] = ()
) -> list[MutationReport]:
    """Load every report the patterns name, in pattern order then sorted glob order.

    Returns one MutationReport per report file, except for mutmut: the .meta
    files under a directory, or those one glob matches, form one report named
    after the pattern. Each report's paths are made git-relative on their own
    (normalize_mutant_paths against changed_files), so reports written under
    different roots all match.

    Raises:
        MutationReportError: A pattern matches nothing, a directory holds no .meta
            file, or a file is unreadable, neither JSON nor PIT XML, or of an
            unknown format.
    """
    return _load(patterns, changed_files, None)


def load_present_mutation_reports(
    patterns: list[str], changed_files: Sequence[str] = ()
) -> tuple[list[MutationReport], list[str]]:
    """Load the reports like load_mutation_reports, setting missing ones aside.

    Returns the reports and, in pattern order, the patterns that name no report
    (MissingMutationReportError). Any other problem still raises.
    """
    missing: list[str] = []
    return _load(patterns, changed_files, missing), missing


def _load(
    patterns: list[str], changed_files: Sequence[str], missing: list[str] | None
) -> list[MutationReport]:
    """Load the reports; a missing pattern goes to missing, or raises when it is None."""
    changed = list(changed_files)
    loaded: list[tuple[str, ParseResult]] = []
    seen: set[str] = set()
    for pattern in patterns:
        try:
            paths = _report_paths(pattern)
        except MissingMutationReportError:
            if missing is None:
                raise
            missing.append(pattern)
            continue
        metas: list[str] = []
        for path in paths:
            # Overlapping patterns or two spellings of one file (a.json, ./a.json) would
            # otherwise count a report's mutants twice.
            real = os.path.realpath(path)
            if real in seen:
                continue
            seen.add(real)
            if path.endswith(".meta"):
                metas.append(path)
            else:
                loaded.append((path, _load_report(path, changed)))
        if metas:
            directory = pattern if os.path.isdir(pattern) else None
            loaded.append((pattern, parse_mutmut(metas, directory)))
    return [
        MutationReport(path, normalize_mutant_paths(mutants, changed), tuple(notes))
        for path, (mutants, notes) in loaded
    ]


def missing_report_reason(pattern: str) -> str:
    """Why a pattern names no report, as MissingMutationReportError says it."""
    if os.path.isdir(pattern):
        return f"{pattern}: a directory with no mutmut .meta files"
    return f"no mutation report matches {pattern!r}"


def _report_paths(pattern: str) -> list[str]:
    """The files a pattern names: a directory's .meta files, or the glob's matches."""
    if os.path.isdir(pattern):
        # mutmut writes <source>.py.meta, and copies every other file of the sources
        # into mutants/ as is. os.walk follows no directory link, so a link loop ends.
        metas = [
            os.path.join(root, name)
            for root, _dirs, names in os.walk(pattern)
            for name in names
            if name.endswith(".py.meta")
        ]
        if not metas:
            raise MissingMutationReportError(missing_report_reason(pattern))
        return sorted(metas)
    # An existing path is taken as written, so "[" or "*" in a file name is no glob.
    paths = [pattern] if os.path.exists(pattern) else sorted(glob.glob(pattern, recursive=True))
    if not paths:
        raise MissingMutationReportError(missing_report_reason(pattern))
    return paths


def _require_file(path: str) -> None:
    # A directory, FIFO or device (a committed link to /dev/zero) is no report.
    if not os.path.isfile(path):
        raise MutationReportError(f"{path}: not a regular file")


def _read_json(path: str, what: str) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    # ValueError covers bad UTF-8, bad JSON and an int over 4300 digits.
    except (OSError, ValueError, RecursionError) as err:
        raise MutationReportError(f"{path}: cannot read {what} ({err})") from err


def _load_report(path: str, changed_files: Sequence[str]) -> ParseResult:
    _require_file(path)
    try:
        head = _report_head(path)
    except OSError as err:
        raise MutationReportError(f"{path}: cannot read the report ({err})") from err
    if head.startswith(b"<"):
        try:
            return parse_pit(path, changed_files)
        except MutationReportError as err:
            raise MutationReportError(f"{path}: {err}") from err
    data = _read_json(path, "a JSON mutation report")

    parser = _PARSERS.get(detect_mutation_format(data))
    if parser is None:
        raise MutationReportError(
            f"{path}: not a mutation testing report schema, Infection JSON or PIT "
            "mutations.xml report"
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
