"""The split-mode result artifact: a Report as capped JSON out, validated JSON in.

evaluate runs PR code, so publish reads the file it wrote as untrusted input: every
field is checked for type, range and size, and an error names the field path
(layers[1].file_verdicts[3].verdict), never its content.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Callable, Sized
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from typing import Any, NoReturn

from src.models import (
    FileVerdict,
    LayerResult,
    Mutant,
    MutantStatus,
    MutationFileStats,
    Report,
    Verdict,
)

RESULT_FILE = "test-guard-result.json"
SCHEMA_VERSION = 1
MAX_RESULT_BYTES = 4 * 1024 * 1024

# Caps, shared by dump_result (cuts and drops) and parse_result (rejects).
_PATH_CAP = 1024
_TEXT_CAP = 4000
_REPOSITORY_CAP = 200  # read side only: the runner sets the repository name
_ENTRY_CAP = 2000
_MATCHED_TESTS_CAP = 20
_FILE_SURVIVORS_CAP = 20
_REPORT_SURVIVORS_CAP = 400

# Layer 3 runs in publish, so the artifact never carries it.
_LAYER_NAMES = ("layer0", "layer1", "layer2")
_REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_SHA = re.compile(r"[0-9a-f]{40}")

_TOP_KEYS = frozenset({"schema", "repository", "pr_number", "head_sha", "layers"})
_LAYER_KEYS = frozenset(
    {
        "layer",
        "verdict",
        "details",
        "short_circuit",
        "file_verdicts",
        "coverage_details",
        "unmeasurable_files",
        "mutation_stats",
    }
)
_FILE_VERDICT_KEYS = frozenset(
    {"file", "verdict", "reason", "layer", "matched_test", "matched_tests"}
)
_STATS_KEYS = frozenset({"file", "killed", "survived", "survivors"})
_MUTANT_KEYS = frozenset({"file", "line", "mutator", "status", "diff", "key"})

_SIZE_ERROR = "the result is larger than 4 MiB"


class ResultError(Exception):
    """The result cannot be written or read; the message names a field, never its content."""


@dataclass(frozen=True)
class EvaluationResult:
    """What evaluate hands to publish: the PR it judged and Layers 0 to 2."""

    repository: str
    pr_number: int
    head_sha: str
    report: Report


# --- dump ---------------------------------------------------------------------------


def dump_result(result: EvaluationResult) -> str:
    """The result as JSON, strings cut and lists dropped to their caps.

    Survivors are kept in report order, files first to last: _FILE_SURVIVORS_CAP per
    file and _REPORT_SURVIVORS_CAP in all;
    a file past the budget keeps its counts with no survivors. report.summary is not
    carried: publish makes the summary.

    Raises:
        ResultError: The text is still larger than MAX_RESULT_BYTES, or publish would
            reject it (parse_result names the field).
    """
    budget = _REPORT_SURVIVORS_CAP
    layers: list[dict[str, Any]] = []
    for lr in result.report.layers:
        stats: list[dict[str, Any]] = []
        for ms in lr.mutation_stats[:_ENTRY_CAP]:
            kept = ms.survivors[: min(_FILE_SURVIVORS_CAP, budget)]
            budget -= len(kept)
            stats.append(_dump_stats(ms, kept))
        layers.append(_dump_layer(lr, stats))
    data = {
        "schema": SCHEMA_VERSION,
        "repository": result.repository,
        "pr_number": result.pr_number,
        "head_sha": result.head_sha,
        "layers": layers,
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > MAX_RESULT_BYTES:
        raise ResultError(_SIZE_ERROR)
    # Evaluate fails in its own log rather than hand publish a result it rejects.
    parse_result(text)
    return text


def _dump_layer(lr: LayerResult, stats: list[dict[str, Any]]) -> dict[str, Any]:
    coverage = lr.coverage_details
    return {
        "layer": lr.layer,
        "verdict": lr.verdict.value,
        "details": _cut(lr.details, _TEXT_CAP),
        "short_circuit": lr.short_circuit,
        "file_verdicts": [_dump_file_verdict(fv) for fv in lr.file_verdicts[:_ENTRY_CAP]],
        "coverage_details": None
        if coverage is None
        else {
            _cut(name, _PATH_CAP): value for name, value in islice(coverage.items(), _ENTRY_CAP)
        },
        "unmeasurable_files": [
            _cut(name, _PATH_CAP) for name in sorted(lr.unmeasurable_files)[:_ENTRY_CAP]
        ],
        "mutation_stats": stats,
    }


def _dump_file_verdict(fv: FileVerdict) -> dict[str, Any]:
    return {
        "file": _cut(fv.file, _PATH_CAP),
        "verdict": fv.verdict.value,
        "reason": _cut(fv.reason, _TEXT_CAP),
        "layer": fv.layer,
        "matched_test": None if fv.matched_test is None else _cut(fv.matched_test, _PATH_CAP),
        "matched_tests": [_cut(name, _PATH_CAP) for name in fv.matched_tests[:_MATCHED_TESTS_CAP]],
    }


def _dump_stats(ms: MutationFileStats, kept: tuple[Mutant, ...]) -> dict[str, Any]:
    return {
        "file": _cut(ms.file, _PATH_CAP),
        "killed": ms.killed,
        "survived": ms.survived,
        "survivors": [
            {
                "file": _cut(m.file, _PATH_CAP),
                "line": m.line,
                "mutator": _cut(m.mutator, _TEXT_CAP),
                "status": m.status.value,
                "diff": _cut(m.diff, _TEXT_CAP),
                "key": _cut(m.key, _TEXT_CAP),
            }
            for m in kept
        ],
    }


def _cut(text: str, cap: int) -> str:
    """text cut to cap characters, a lone surrogate replaced by "?" so it encodes."""
    return text[:cap].encode("utf-8", "replace").decode("utf-8")


def write_result(directory: str, result: EvaluationResult) -> str:
    """Write the result into directory (created if missing) and return the file's path."""
    text = dump_result(result)
    path = os.path.join(directory, RESULT_FILE)
    try:
        os.makedirs(directory, exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(text.encode("utf-8"))
    except OSError as err:
        raise ResultError(f"cannot write {RESULT_FILE}: {err.strerror}") from None
    return path


# --- read ---------------------------------------------------------------------------


def read_result(directory: str) -> EvaluationResult | None:
    """Read and validate the result in directory; None when there is no file.

    A symlink or anything but a regular file is rejected without being opened, and no
    more than MAX_RESULT_BYTES + 1 bytes are read.

    Raises:
        ResultError: The file is not a regular file, too large, not UTF-8, or invalid.
    """
    path = os.path.join(directory, RESULT_FILE)
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode):
            raise ResultError(f"{RESULT_FILE} is not a regular file")
        with open(path, "rb") as handle:
            raw = handle.read(MAX_RESULT_BYTES + 1)
    except FileNotFoundError:
        return None
    except OSError as err:
        raise ResultError(f"cannot read {RESULT_FILE}: {err.strerror}") from None
    if len(raw) > MAX_RESULT_BYTES:
        raise ResultError(_SIZE_ERROR)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ResultError("the result is not valid UTF-8") from None
    return parse_result(text)


def _reject_constant(_name: str) -> NoReturn:
    # parse_result maps any ValueError to one message, so this one carries none.
    raise ValueError


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # json keeps the last of two equal keys; a reader of the file would see the first.
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def parse_result(text: str) -> EvaluationResult:
    """Validate untrusted JSON text and build the result from it.

    Raises:
        ResultError: The text is not JSON (NaN and Infinity included) or breaks a rule.
    """
    try:
        data: object = json.loads(
            text, parse_constant=_reject_constant, object_pairs_hook=_unique_keys
        )
    except (ValueError, RecursionError):
        raise ResultError("the result is not valid JSON") from None
    top = _object(data, "result", _TOP_KEYS)
    if _int(top["schema"], "schema") != SCHEMA_VERSION:
        _fail("schema", "unsupported version")
    repository = _matching(top["repository"], "repository", _REPOSITORY)
    if len(repository) > _REPOSITORY_CAP:
        _fail("repository", "too long")
    pr_number = _int(top["pr_number"], "pr_number", 1)
    head_sha = _matching(top["head_sha"], "head_sha", _SHA)
    return EvaluationResult(repository, pr_number, head_sha, Report(_layers(top["layers"])))


def _layers(value: object) -> list[LayerResult]:
    items = _array(value, "layers")
    if not 1 <= len(items) <= len(_LAYER_NAMES):
        _fail("layers", "wrong number of entries")
    layers: list[LayerResult] = []
    last = -1
    for i, item in enumerate(items):
        path = f"layers[{i}]"
        obj = _object(item, path, _LAYER_KEYS)
        name = obj["layer"]
        if name not in _LAYER_NAMES:
            _fail(f"{path}.layer", "unknown value")
        rank = _LAYER_NAMES.index(name)
        if rank <= last:
            _fail(f"{path}.layer", "out of order")
        last = rank
        layers.append(_layer(obj, path, _LAYER_NAMES[rank]))
    survivors = sum(len(ms.survivors) for lr in layers for ms in lr.mutation_stats)
    if survivors > _REPORT_SURVIVORS_CAP:
        _fail("layers", "too many survivors")
    return layers


def _layer(obj: dict[str, object], path: str, name: str) -> LayerResult:
    verdict = _choice(obj["verdict"], f"{path}.verdict", Verdict)
    details = _text(obj["details"], f"{path}.details", _TEXT_CAP)
    short_circuit = obj["short_circuit"]
    if not isinstance(short_circuit, bool):
        _fail(f"{path}.short_circuit", "not a boolean")
    return LayerResult(
        name,
        verdict,
        details,
        file_verdicts=_each(
            obj["file_verdicts"],
            f"{path}.file_verdicts",
            _ENTRY_CAP,
            lambda item, item_path: _file_verdict(item, item_path, name),
        ),
        short_circuit=short_circuit,
        coverage_details=_coverage(obj["coverage_details"], f"{path}.coverage_details"),
        unmeasurable_files=set(
            _each(obj["unmeasurable_files"], f"{path}.unmeasurable_files", _ENTRY_CAP, _path)
        ),
        mutation_stats=_each(obj["mutation_stats"], f"{path}.mutation_stats", _ENTRY_CAP, _stats),
    )


def _file_verdict(value: object, path: str, layer: str) -> FileVerdict:
    obj = _object(value, path, _FILE_VERDICT_KEYS)
    file = _path(obj["file"], f"{path}.file")
    verdict = _choice(obj["verdict"], f"{path}.verdict", Verdict)
    reason = _text(obj["reason"], f"{path}.reason", _TEXT_CAP)
    if obj["layer"] != layer:
        _fail(f"{path}.layer", "wrong layer")
    matched_test = obj["matched_test"]
    if matched_test is not None:
        matched_test = _path(matched_test, f"{path}.matched_test")
    matched_tests = _each(obj["matched_tests"], f"{path}.matched_tests", _MATCHED_TESTS_CAP, _path)
    return FileVerdict(file, verdict, reason, layer, matched_test, tuple(matched_tests))


def _coverage(value: object, path: str) -> dict[str, float] | None:
    if value is None:
        return None
    obj = _dict(value, path)
    _count(obj, path, _ENTRY_CAP)
    return {
        _path(name, f"{path}[{i}].key"): _percent(number, f"{path}[{i}].value")
        for i, (name, number) in enumerate(obj.items())
    }


def _stats(value: object, path: str) -> MutationFileStats:
    obj = _object(value, path, _STATS_KEYS)
    stats = MutationFileStats(
        _path(obj["file"], f"{path}.file"),
        _int(obj["killed"], f"{path}.killed", 0),
        _int(obj["survived"], f"{path}.survived", 0),
        tuple(_each(obj["survivors"], f"{path}.survivors", _FILE_SURVIVORS_CAP, _mutant)),
    )
    # The list may be cut, never longer: the report divides by killed + survived.
    if len(stats.survivors) > stats.survived:
        _fail(f"{path}.survivors", "more than survived")
    return stats


def _mutant(value: object, path: str) -> Mutant:
    obj = _object(value, path, _MUTANT_KEYS)
    return Mutant(
        _path(obj["file"], f"{path}.file"),
        _int(obj["line"], f"{path}.line", 1),
        _text(obj["mutator"], f"{path}.mutator", _TEXT_CAP),
        _choice(obj["status"], f"{path}.status", MutantStatus),
        _text(obj["diff"], f"{path}.diff", _TEXT_CAP),
        _text(obj["key"], f"{path}.key", _TEXT_CAP),
    )


# --- one validator per type -----------------------------------------------------------


def _fail(path: str, problem: str) -> NoReturn:
    raise ResultError(f"{path}: {problem}")


def _dict(value: object, path: str) -> dict[str, object]:
    if not isinstance(value, dict):
        _fail(path, "not an object")
    return value  # pyright: ignore[reportUnknownVariableType]


def _object(value: object, path: str, keys: frozenset[str]) -> dict[str, object]:
    obj = _dict(value, path)
    if obj.keys() != keys:
        _fail(path, "wrong keys")
    return obj


def _array(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        _fail(path, "not a list")
    return value  # pyright: ignore[reportUnknownVariableType]


def _count(items: Sized, path: str, cap: int) -> None:
    if len(items) > cap:
        _fail(path, "too many entries")


def _each[T](value: object, path: str, cap: int, parse: Callable[[object, str], T]) -> list[T]:
    """A list of at most cap entries, each parsed with its own path (path[i])."""
    items = _array(value, path)
    _count(items, path, cap)
    return [parse(item, f"{path}[{i}]") for i, item in enumerate(items)]


def _string(value: object, path: str) -> str:
    if not isinstance(value, str):
        _fail(path, "not a string")
    try:
        # A JSON escape such as \ud800 decodes to a lone surrogate, which no UTF-8
        # output (the job log, the comment) can write.
        value.encode("utf-8")
    except UnicodeEncodeError:
        _fail(path, "not valid UTF-8")
    return value


def _text(value: object, path: str, cap: int) -> str:
    text = _string(value, path)
    if len(text) > cap:
        _fail(path, "too long")
    return text


def _path(value: object, path: str) -> str:
    """A file path: a string of at most _PATH_CAP characters."""
    return _text(value, path, _PATH_CAP)


def _matching(value: object, path: str, pattern: re.Pattern[str]) -> str:
    text = _string(value, path)
    if not pattern.fullmatch(text):
        _fail(path, "invalid format")
    return text


def _int(value: object, path: str, minimum: int | None = None) -> int:
    # bool is an int subclass: true is not a count.
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, "not an integer")
    if minimum is not None and value < minimum:
        _fail(path, "out of range")
    return value


def _percent(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        _fail(path, "not a number")
    # Also rejects 1e999, which json reads as inf without calling parse_constant.
    if not 0 <= value <= 100:
        _fail(path, "out of range")
    return value


def _choice[E: Enum](value: object, path: str, enum: type[E]) -> E:
    try:
        return enum(value)
    except ValueError:
        _fail(path, "unknown value")
