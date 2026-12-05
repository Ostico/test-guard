"""Tests for the split-mode result artifact: capped JSON out, validated JSON in."""

import dataclasses
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import pytest

from src import result_artifact
from src.models import (
    FileVerdict,
    LayerResult,
    Mutant,
    MutantStatus,
    MutationFileStats,
    Report,
    Verdict,
)
from src.result_artifact import (
    MAX_RESULT_BYTES,
    RESULT_FILE,
    SCHEMA_VERSION,
    EvaluationResult,
    ResultError,
    dump_result,
    parse_result,
    read_result,
    write_result,
)

SHA = "0123456789abcdef0123456789abcdef01234567"
SIZE_ERROR = "the result is larger than 4 MiB"
JSON_ERROR = "the result is not valid JSON"
UTF8_ERROR = "the result is not valid UTF-8"
FILE_ERROR = "test-guard-result.json is not a regular file"
DELETE = object()


def _report(
    *,
    details: str = "Changed lines: 50% covered",
    file: str = "src/c.py",
    reason: str = "fully covered",
    matched_test: str = "tests/test_a.py",
    matched_test_item: str = "tests/it/test_a.py",
    coverage_key: str = "src/c.py",
    unmeasurable: str = "src/b.py",
    ms_file: str = "src/a.py",
    mutant_file: str = "src/a.py",
    mutator: str = "Negate",
    diff: str = "-x\n+not x",
    key: str = "k2",
) -> Report:
    """All three evaluate layers, a survivor, coverage details and an unmeasurable file.

    The keyword arguments replace one string each, so a test can make it long.
    """
    return Report(
        layers=[
            LayerResult(
                "layer0",
                Verdict.FAIL,
                "Covered MSI 60.0%",
                [FileVerdict("src/a.py", Verdict.FAIL, "2 mutants survived", "layer0")],
                mutation_stats=[
                    MutationFileStats(
                        ms_file,
                        3,
                        2,
                        (
                            Mutant(
                                "src/a.py",
                                4,
                                "AddToSub",
                                MutantStatus.SURVIVED,
                                "-a + b\n+a - b",
                                "k1",
                            ),
                            Mutant(mutant_file, 9, mutator, MutantStatus.SURVIVED, diff, key),
                        ),
                    )
                ],
            ),
            LayerResult(
                "layer1",
                Verdict.WARNING,
                details,
                [
                    FileVerdict("src/a.py", Verdict.WARNING, "50% covered", "layer1"),
                    FileVerdict(file, Verdict.PASS, reason, "layer1"),
                ],
                coverage_details={"src/a.py": 50.0, coverage_key: 100.0},
                unmeasurable_files={unmeasurable},
            ),
            LayerResult(
                "layer2",
                Verdict.PASS,
                "File matching: 1 pass",
                [
                    FileVerdict(
                        "src/a.py",
                        Verdict.PASS,
                        "Test modified",
                        "layer2",
                        matched_test,
                        ("tests/test_a.py", matched_test_item),
                    )
                ],
                short_circuit=True,
            ),
        ]
    )


def _result(report: Report | None = None) -> EvaluationResult:
    return EvaluationResult("o/r", 7, SHA, report if report is not None else _report())


def _survivor_dict(line: int = 1) -> dict[str, Any]:
    return {
        "file": "src/a.py",
        "line": line,
        "mutator": "Negate",
        "status": "Survived",
        "diff": "",
        "key": "",
    }


def _ms_dict(file: str, survivors: int) -> dict[str, Any]:
    return {
        "file": file,
        "killed": 0,
        "survived": survivors,
        "survivors": [_survivor_dict(i + 1) for i in range(survivors)],
    }


def _fv_dict(file: str, layer: str) -> dict[str, Any]:
    return {
        "file": file,
        "verdict": "pass",
        "reason": "ok",
        "layer": layer,
        "matched_test": None,
        "matched_tests": [],
    }


def _valid_dict() -> dict[str, Any]:
    """The JSON form of _result(), written by hand so it does not depend on dump_result."""
    return {
        "schema": 1,
        "repository": "o/r",
        "pr_number": 7,
        "head_sha": SHA,
        "layers": [
            {
                "layer": "layer0",
                "verdict": "fail",
                "details": "Covered MSI 60.0%",
                "short_circuit": False,
                "file_verdicts": [
                    {
                        "file": "src/a.py",
                        "verdict": "fail",
                        "reason": "2 mutants survived",
                        "layer": "layer0",
                        "matched_test": None,
                        "matched_tests": [],
                    }
                ],
                "coverage_details": None,
                "unmeasurable_files": [],
                "mutation_stats": [
                    {
                        "file": "src/a.py",
                        "killed": 3,
                        "survived": 2,
                        "survivors": [
                            {
                                "file": "src/a.py",
                                "line": 4,
                                "mutator": "AddToSub",
                                "status": "Survived",
                                "diff": "-a + b\n+a - b",
                                "key": "k1",
                            },
                            {
                                "file": "src/a.py",
                                "line": 9,
                                "mutator": "Negate",
                                "status": "Survived",
                                "diff": "-x\n+not x",
                                "key": "k2",
                            },
                        ],
                    }
                ],
            },
            {
                "layer": "layer1",
                "verdict": "warning",
                "details": "Changed lines: 50% covered",
                "short_circuit": False,
                "file_verdicts": [
                    {
                        "file": "src/a.py",
                        "verdict": "warning",
                        "reason": "50% covered",
                        "layer": "layer1",
                        "matched_test": None,
                        "matched_tests": [],
                    },
                    {
                        "file": "src/c.py",
                        "verdict": "pass",
                        "reason": "fully covered",
                        "layer": "layer1",
                        "matched_test": None,
                        "matched_tests": [],
                    },
                ],
                "coverage_details": {"src/a.py": 50.0, "src/c.py": 100.0},
                "unmeasurable_files": ["src/b.py"],
                "mutation_stats": [],
            },
            {
                "layer": "layer2",
                "verdict": "pass",
                "details": "File matching: 1 pass",
                "short_circuit": True,
                "file_verdicts": [
                    {
                        "file": "src/a.py",
                        "verdict": "pass",
                        "reason": "Test modified",
                        "layer": "layer2",
                        "matched_test": "tests/test_a.py",
                        "matched_tests": ["tests/test_a.py", "tests/it/test_a.py"],
                    }
                ],
                "coverage_details": None,
                "unmeasurable_files": [],
                "mutation_stats": [],
            },
        ],
    }


def _with(path: tuple[str | int, ...], value: Any) -> str:
    """_valid_dict() as JSON text with one value set (or deleted with DELETE).

    A callable value is called with a fresh _valid_dict() and its return value is set.
    """
    data = _valid_dict()
    new = value(_valid_dict()) if callable(value) else value
    *parents, last = path
    target: Any = data
    for step in parents:
        target = target[step]
    if new is DELETE:
        del target[last]
    else:
        target[last] = new
    return json.dumps(data)


def _raises(call: Callable[..., object], *args: object) -> str:
    """The message of the ResultError that call(*args) raises."""
    with pytest.raises(ResultError) as excinfo:
        call(*args)
    return str(excinfo.value)


def _error(text: str) -> str:
    return _raises(parse_result, text)


def _assert_round_trips(text: str) -> None:
    """Parsing text and dumping it again gives back the same JSON."""
    assert json.loads(dump_result(parse_result(text))) == json.loads(text)


class TestConstants:
    def test_result_file_name(self):
        assert RESULT_FILE == "test-guard-result.json"

    def test_schema_version(self):
        assert SCHEMA_VERSION == 1

    def test_max_result_bytes_is_4_mib(self):
        assert MAX_RESULT_BYTES == 4 * 1024 * 1024

    def test_evaluation_result_is_frozen(self):
        result = _result()
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.pr_number = 8  # type: ignore[misc]


class TestDump:
    def test_dump_has_exactly_the_format_keys(self):
        assert json.loads(dump_result(_result())) == _valid_dict()

    def test_summary_is_not_carried(self):
        report = _report()
        report.summary = "AI summary that publish makes again"
        assert json.loads(dump_result(_result(report))) == _valid_dict()

    def test_summary_comes_back_as_none(self):
        report = _report()
        report.summary = "AI summary"
        assert parse_result(dump_result(_result(report))).report.summary is None

    def test_dump_is_compact_and_keeps_non_ascii(self):
        # Compact separators and raw UTF-8 leave more of the 4 MiB for the report.
        text = dump_result(_result(_report(reason="caf\u00e9 \u2713")))
        assert '"reason":"caf\u00e9 \u2713","layer":"layer1"' in text

    def test_dump_replaces_a_lone_surrogate(self):
        # A mutation report can carry one through a JSON escape; evaluate still writes.
        text = dump_result(_result(_report(reason="x\ud800y")))
        assert parse_result(text).report.layers[1].file_verdicts[1].reason == "x?y"

    def test_unmeasurable_files_are_sorted(self):
        layer = LayerResult(
            "layer1", Verdict.PASS, "d", [], unmeasurable_files={"z.py", "a.py", "m.py"}
        )
        data = json.loads(dump_result(_result(Report([layer]))))
        assert data["layers"][0]["unmeasurable_files"] == ["a.py", "m.py", "z.py"]


class TestRoundTrip:
    def test_round_trip_keeps_every_field(self):
        # _report() has no summary; matched_tests come back as a tuple, unmeasurable_files
        # as a set, survivors as a tuple.
        result = _result()
        assert parse_result(dump_result(result)) == result

    def test_parse_of_the_hand_written_dict(self):
        assert parse_result(json.dumps(_valid_dict())) == _result()

    def test_round_trip_keeps_non_ascii_text(self):
        result = _result(_report(reason="café ✓ 日本"))
        assert parse_result(dump_result(result)) == result

    @pytest.mark.parametrize("verdict", list(Verdict))
    def test_each_verdict_is_read(self, verdict: Verdict):
        text = _with(("layers", 1, "verdict"), verdict.value)
        assert parse_result(text).report.layers[1].verdict is verdict

    @pytest.mark.parametrize("verdict", list(Verdict))
    def test_each_file_verdict_is_read(self, verdict: Verdict):
        text = _with(("layers", 1, "file_verdicts", 1, "verdict"), verdict.value)
        assert parse_result(text).report.layers[1].file_verdicts[1].verdict is verdict

    @pytest.mark.parametrize("status", list(MutantStatus))
    def test_each_status_is_read(self, status: MutantStatus):
        text = _with(("layers", 0, "mutation_stats", 0, "survivors", 1, "status"), status.value)
        survivor = parse_result(text).report.layers[0].mutation_stats[0].survivors[1]
        assert survivor.status is status


class TestAcceptedValues:
    @pytest.mark.parametrize(
        ("path", "value"),
        [
            (("pr_number",), 1),
            (("repository",), "A-z_0.9/r-e_p.o"),
            (("layers", 0, "mutation_stats", 0, "killed"), 0),
            (("layers", 0, "mutation_stats", 0, "survivors", 1, "line"), 1),
            (("layers", 1, "coverage_details", "src/c.py"), 0),
            (("layers", 1, "coverage_details", "src/c.py"), 0.0),
            (("layers", 1, "coverage_details", "src/c.py"), 100),
            (("layers", 1, "coverage_details", "src/c.py"), 100.0),
            (("layers", 1, "coverage_details", "src/c.py"), 33.3),
        ],
    )
    def test_boundary_value_is_accepted(self, path: tuple[str | int, ...], value: Any):
        _assert_round_trips(_with(path, value))

    def test_zero_survived_with_no_survivors_is_accepted(self):
        def no_survivors(data: dict[str, Any]) -> dict[str, Any]:
            return {**data["layers"][0]["mutation_stats"][0], "survived": 0, "survivors": []}

        _assert_round_trips(_with(("layers", 0, "mutation_stats", 0), no_survivors))

    def test_as_many_survived_as_listed_survivors_is_accepted(self):
        stats = parse_result(_with(("pr_number",), 7)).report.layers[0].mutation_stats[0]
        assert stats.survived == len(stats.survivors) == 2

    def test_empty_coverage_details_read_as_empty(self):
        text = _with(("layers", 1, "coverage_details"), {})
        assert parse_result(text).report.layers[1].coverage_details == {}

    @pytest.mark.parametrize(
        "kept",
        [[0], [1], [2], [0, 1], [0, 2], [1, 2]],
        ids=lambda kept: "+".join(f"layer{i}" for i in kept),
    )
    def test_layers_in_rising_order_are_accepted(self, kept: list[int]):
        text = _with(("layers",), lambda d: [d["layers"][i] for i in kept])
        layers = parse_result(text).report.layers
        assert [lr.layer for lr in layers] == [f"layer{i}" for i in kept]


# One row per validation rule: (path to set, value, exact error message).
INVALID_CASES: list[tuple[tuple[str | int, ...], Any, str]] = [
    # Top-level keys.
    (("extra",), 1, "result: wrong keys"),
    (("schema",), DELETE, "result: wrong keys"),
    (("layers",), DELETE, "result: wrong keys"),
    # schema
    (("schema",), 2, "schema: unsupported version"),
    (("schema",), 0, "schema: unsupported version"),
    (("schema",), True, "schema: not an integer"),
    (("schema",), 1.0, "schema: not an integer"),
    (("schema",), "1", "schema: not an integer"),
    # repository
    (("repository",), 5, "repository: not a string"),
    (("repository",), "o", "repository: invalid format"),
    (("repository",), "o/", "repository: invalid format"),
    (("repository",), "/r", "repository: invalid format"),
    (("repository",), "o/r/x", "repository: invalid format"),
    (("repository",), "o r/x", "repository: invalid format"),
    (("repository",), "o/r\n", "repository: invalid format"),
    (("repository",), "o/r$", "repository: invalid format"),
    (("repository",), "", "repository: invalid format"),
    # pr_number
    (("pr_number",), 0, "pr_number: out of range"),
    (("pr_number",), -1, "pr_number: out of range"),
    (("pr_number",), True, "pr_number: not an integer"),
    (("pr_number",), 7.0, "pr_number: not an integer"),
    (("pr_number",), "7", "pr_number: not an integer"),
    (("pr_number",), None, "pr_number: not an integer"),
    # head_sha
    (("head_sha",), 5, "head_sha: not a string"),
    (("head_sha",), "a" * 39, "head_sha: invalid format"),
    (("head_sha",), "a" * 41, "head_sha: invalid format"),
    (("head_sha",), "A" * 40, "head_sha: invalid format"),
    (("head_sha",), "g" * 40, "head_sha: invalid format"),
    (("head_sha",), "a" * 40 + "\n", "head_sha: invalid format"),
    (("head_sha",), "", "head_sha: invalid format"),
    # layers
    (("layers",), {}, "layers: not a list"),
    (("layers",), "layer0", "layers: not a list"),
    (("layers",), [], "layers: wrong number of entries"),
    (
        ("layers",),
        lambda d: [*d["layers"], d["layers"][2]],
        "layers: wrong number of entries",
    ),
    (("layers", 1), "layer1", "layers[1]: not an object"),
    (("layers", 1, "extra"), 1, "layers[1]: wrong keys"),
    (("layers", 1, "mutation_stats"), DELETE, "layers[1]: wrong keys"),
    (("layers", 0, "layer"), "layer3", "layers[0].layer: unknown value"),
    (("layers", 2, "layer"), "layer3", "layers[2].layer: unknown value"),
    (("layers", 0, "layer"), "Layer0", "layers[0].layer: unknown value"),
    (("layers", 0, "layer"), None, "layers[0].layer: unknown value"),
    (
        ("layers",),
        lambda d: [d["layers"][1], d["layers"][0]],
        "layers[1].layer: out of order",
    ),
    (
        ("layers",),
        lambda d: [d["layers"][0], d["layers"][0]],
        "layers[1].layer: out of order",
    ),
    (
        ("layers",),
        lambda d: [d["layers"][0], d["layers"][2], d["layers"][1]],
        "layers[2].layer: out of order",
    ),
    (("layers", 1, "verdict"), "maybe", "layers[1].verdict: unknown value"),
    (("layers", 1, "verdict"), "PASS", "layers[1].verdict: unknown value"),
    (("layers", 1, "verdict"), None, "layers[1].verdict: unknown value"),
    (("layers", 1, "details"), 3, "layers[1].details: not a string"),
    (("layers", 1, "details"), None, "layers[1].details: not a string"),
    (("layers", 2, "short_circuit"), 1, "layers[2].short_circuit: not a boolean"),
    (("layers", 2, "short_circuit"), "true", "layers[2].short_circuit: not a boolean"),
    (("layers", 2, "short_circuit"), None, "layers[2].short_circuit: not a boolean"),
    # file_verdicts
    (("layers", 1, "file_verdicts"), "x", "layers[1].file_verdicts: not a list"),
    (("layers", 1, "file_verdicts"), {}, "layers[1].file_verdicts: not a list"),
    (("layers", 1, "file_verdicts", 1), [], "layers[1].file_verdicts[1]: not an object"),
    (("layers", 1, "file_verdicts", 1, "extra"), 1, "layers[1].file_verdicts[1]: wrong keys"),
    (
        ("layers", 1, "file_verdicts", 1, "matched_tests"),
        DELETE,
        "layers[1].file_verdicts[1]: wrong keys",
    ),
    (
        ("layers", 1, "file_verdicts", 1, "verdict"),
        "nope",
        "layers[1].file_verdicts[1].verdict: unknown value",
    ),
    (
        ("layers", 1, "file_verdicts", 1, "layer"),
        "layer2",
        "layers[1].file_verdicts[1].layer: wrong layer",
    ),
    (
        ("layers", 0, "file_verdicts", 0, "layer"),
        "layer1",
        "layers[0].file_verdicts[0].layer: wrong layer",
    ),
    (("layers", 1, "file_verdicts", 1, "file"), 5, "layers[1].file_verdicts[1].file: not a string"),
    (
        ("layers", 1, "file_verdicts", 1, "reason"),
        None,
        "layers[1].file_verdicts[1].reason: not a string",
    ),
    (
        ("layers", 2, "file_verdicts", 0, "matched_test"),
        5,
        "layers[2].file_verdicts[0].matched_test: not a string",
    ),
    (
        ("layers", 2, "file_verdicts", 0, "matched_tests"),
        "tests/test_a.py",
        "layers[2].file_verdicts[0].matched_tests: not a list",
    ),
    (
        ("layers", 2, "file_verdicts", 0, "matched_tests"),
        None,
        "layers[2].file_verdicts[0].matched_tests: not a list",
    ),
    (
        ("layers", 2, "file_verdicts", 0, "matched_tests", 1),
        5,
        "layers[2].file_verdicts[0].matched_tests[1]: not a string",
    ),
    # coverage_details
    (("layers", 1, "coverage_details"), [], "layers[1].coverage_details: not an object"),
    (("layers", 1, "coverage_details"), "x", "layers[1].coverage_details: not an object"),
    (
        ("layers", 1, "coverage_details", "src/c.py"),
        True,
        "layers[1].coverage_details[1].value: not a number",
    ),
    (
        ("layers", 1, "coverage_details", "src/c.py"),
        False,
        "layers[1].coverage_details[1].value: not a number",
    ),
    (
        ("layers", 1, "coverage_details", "src/c.py"),
        "50",
        "layers[1].coverage_details[1].value: not a number",
    ),
    (
        ("layers", 1, "coverage_details", "src/c.py"),
        None,
        "layers[1].coverage_details[1].value: not a number",
    ),
    (
        ("layers", 1, "coverage_details", "src/c.py"),
        -0.1,
        "layers[1].coverage_details[1].value: out of range",
    ),
    (
        ("layers", 1, "coverage_details", "src/c.py"),
        100.1,
        "layers[1].coverage_details[1].value: out of range",
    ),
    (
        ("layers", 1, "coverage_details", "src/c.py"),
        101,
        "layers[1].coverage_details[1].value: out of range",
    ),
    (
        ("layers", 1, "coverage_details", "src/c.py"),
        -1,
        "layers[1].coverage_details[1].value: out of range",
    ),
    # unmeasurable_files
    (("layers", 1, "unmeasurable_files"), "src/b.py", "layers[1].unmeasurable_files: not a list"),
    (("layers", 1, "unmeasurable_files"), {}, "layers[1].unmeasurable_files: not a list"),
    (
        ("layers", 1, "unmeasurable_files", 0),
        5,
        "layers[1].unmeasurable_files[0]: not a string",
    ),
    # mutation_stats
    (("layers", 0, "mutation_stats"), {}, "layers[0].mutation_stats: not a list"),
    (("layers", 0, "mutation_stats", 0), 5, "layers[0].mutation_stats[0]: not an object"),
    (("layers", 0, "mutation_stats", 0, "extra"), 1, "layers[0].mutation_stats[0]: wrong keys"),
    (
        ("layers", 0, "mutation_stats", 0, "survivors"),
        DELETE,
        "layers[0].mutation_stats[0]: wrong keys",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "file"),
        5,
        "layers[0].mutation_stats[0].file: not a string",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "killed"),
        -1,
        "layers[0].mutation_stats[0].killed: out of range",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "killed"),
        True,
        "layers[0].mutation_stats[0].killed: not an integer",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "killed"),
        False,
        "layers[0].mutation_stats[0].killed: not an integer",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "killed"),
        1.5,
        "layers[0].mutation_stats[0].killed: not an integer",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "killed"),
        "3",
        "layers[0].mutation_stats[0].killed: not an integer",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survived"),
        -1,
        "layers[0].mutation_stats[0].survived: out of range",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survived"),
        True,
        "layers[0].mutation_stats[0].survived: not an integer",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survived"),
        2.0,
        "layers[0].mutation_stats[0].survived: not an integer",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors"),
        "x",
        "layers[0].mutation_stats[0].survivors: not a list",
    ),
    # More listed survivors than counted ones would divide by zero in the report.
    (
        ("layers", 0, "mutation_stats", 0, "survived"),
        1,
        "layers[0].mutation_stats[0].survivors: more than survived",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survived"),
        0,
        "layers[0].mutation_stats[0].survivors: more than survived",
    ),
    # survivors
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1),
        5,
        "layers[0].mutation_stats[0].survivors[1]: not an object",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "key"),
        DELETE,
        "layers[0].mutation_stats[0].survivors[1]: wrong keys",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "extra"),
        1,
        "layers[0].mutation_stats[0].survivors[1]: wrong keys",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "line"),
        0,
        "layers[0].mutation_stats[0].survivors[1].line: out of range",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "line"),
        -4,
        "layers[0].mutation_stats[0].survivors[1].line: out of range",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "line"),
        True,
        "layers[0].mutation_stats[0].survivors[1].line: not an integer",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "line"),
        9.0,
        "layers[0].mutation_stats[0].survivors[1].line: not an integer",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "status"),
        "Escaped",
        "layers[0].mutation_stats[0].survivors[1].status: unknown value",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "status"),
        "survived",
        "layers[0].mutation_stats[0].survivors[1].status: unknown value",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "status"),
        None,
        "layers[0].mutation_stats[0].survivors[1].status: unknown value",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "file"),
        None,
        "layers[0].mutation_stats[0].survivors[1].file: not a string",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "mutator"),
        1,
        "layers[0].mutation_stats[0].survivors[1].mutator: not a string",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "diff"),
        None,
        "layers[0].mutation_stats[0].survivors[1].diff: not a string",
    ),
    (
        ("layers", 0, "mutation_stats", 0, "survivors", 1, "key"),
        2,
        "layers[0].mutation_stats[0].survivors[1].key: not a string",
    ),
]


class TestInvalidField:
    @pytest.mark.parametrize(
        ("path", "value", "message"), INVALID_CASES, ids=[case[2] for case in INVALID_CASES]
    )
    def test_invalid_field_is_rejected(
        self, path: tuple[str | int, ...], value: Any, message: str
    ):
        assert _error(_with(path, value)) == message

    def test_text_that_is_not_json_is_rejected(self):
        assert _error('{"schema": 1') == JSON_ERROR

    def test_empty_text_is_rejected(self):
        assert _error("") == JSON_ERROR

    def test_duplicate_key_is_rejected(self):
        text = json.dumps(_valid_dict())[:-1] + ', "pr_number": 8}'
        assert _error(text) == JSON_ERROR

    @pytest.mark.parametrize(
        ("path", "value", "message"),
        [
            (("layers", 1, "details"), "x\ud800", "layers[1].details: not valid UTF-8"),
            (
                ("layers", 1, "coverage_details"),
                {"src/a.py": 50.0, "\udfff": 1.0},
                "layers[1].coverage_details[1].key: not valid UTF-8",
            ),
        ],
        ids=["value", "key"],
    )
    def test_lone_surrogate_is_rejected(
        self, path: tuple[str | int, ...], value: Any, message: str
    ):
        assert _error(_with(path, value)) == message

    def test_deeply_nested_json_is_rejected(self):
        # json recurses per level: a few hundred thousand brackets fit in 4 MiB.
        assert _error("[" * 200_000 + "]" * 200_000) == JSON_ERROR

    @pytest.mark.parametrize("top", ["[]", "1", '"o/r"', "null"])
    def test_top_level_that_is_not_an_object_is_rejected(self, top: str):
        assert _error(top) == "result: not an object"

    @pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
    def test_non_finite_numbers_are_rejected(self, constant: str):
        # json.dumps writes a float nan or inf as the bare NaN or Infinity literal.
        text = _with(("layers", 1, "coverage_details", "src/c.py"), float(constant))
        assert _error(text) == JSON_ERROR

    @pytest.mark.parametrize("constant", ["NaN", "Infinity"])
    def test_non_finite_number_where_an_int_goes_is_rejected(self, constant: str):
        assert _error(_with(("pr_number",), float(constant))) == JSON_ERROR

    @pytest.mark.parametrize("literal", ["1e999", "-1e999"])
    def test_coverage_that_overflows_to_infinity_is_rejected(self, literal: str):
        # json reads 1e999 as inf without calling parse_constant.
        text = json.dumps(_valid_dict()).replace('"src/c.py": 100.0', f'"src/c.py": {literal}')
        assert literal in text
        assert _error(text) == "layers[1].coverage_details[1].value: out of range"

    def test_coverage_key_over_its_cap_is_rejected(self):
        text = _with(
            ("layers", 1, "coverage_details"), {"src/a.py": 50.0, "k" * 1025: 1.0}
        )
        assert _error(text) == "layers[1].coverage_details[1].key: too long"

    def test_coverage_key_at_its_cap_is_accepted(self):
        text = _with(("layers", 1, "coverage_details"), {"src/a.py": 50.0, "k" * 1024: 1.0})
        coverage = parse_result(text).report.layers[1].coverage_details
        assert coverage == {"src/a.py": 50.0, "k" * 1024: 1.0}


# (path, cap, value of a given length): every capped string field.
STRING_CAP_CASES: list[tuple[tuple[str | int, ...], int, Callable[[int], str]]] = [
    (("repository",), 200, lambda n: "o/" + "r" * (n - 2)),
    (("layers", 1, "details"), 4000, lambda n: "d" * n),
    (("layers", 1, "file_verdicts", 1, "file"), 1024, lambda n: "f" * n),
    (("layers", 1, "file_verdicts", 1, "reason"), 4000, lambda n: "r" * n),
    (("layers", 2, "file_verdicts", 0, "matched_test"), 1024, lambda n: "t" * n),
    (("layers", 2, "file_verdicts", 0, "matched_tests", 1), 1024, lambda n: "t" * n),
    (("layers", 1, "unmeasurable_files", 0), 1024, lambda n: "u" * n),
    (("layers", 0, "mutation_stats", 0, "file"), 1024, lambda n: "m" * n),
    (("layers", 0, "mutation_stats", 0, "survivors", 1, "file"), 1024, lambda n: "s" * n),
    (("layers", 0, "mutation_stats", 0, "survivors", 1, "mutator"), 4000, lambda n: "x" * n),
    (("layers", 0, "mutation_stats", 0, "survivors", 1, "diff"), 4000, lambda n: "+" * n),
    (("layers", 0, "mutation_stats", 0, "survivors", 1, "key"), 4000, lambda n: "k" * n),
]


def _dotted(path: tuple[str | int, ...]) -> str:
    """("layers", 1, "details") as "layers[1].details", the error path format."""
    out = ""
    for step in path:
        out += f"[{step}]" if isinstance(step, int) else (f".{step}" if out else step)
    return out


class TestStringCaps:
    @pytest.mark.parametrize(
        ("path", "cap", "make"), STRING_CAP_CASES, ids=[_dotted(c[0]) for c in STRING_CAP_CASES]
    )
    def test_string_at_its_cap_is_accepted(
        self, path: tuple[str | int, ...], cap: int, make: Callable[[int], str]
    ):
        value = make(cap)
        assert len(value) == cap
        _assert_round_trips(_with(path, value))

    @pytest.mark.parametrize(
        ("path", "cap", "make"), STRING_CAP_CASES, ids=[_dotted(c[0]) for c in STRING_CAP_CASES]
    )
    def test_string_over_its_cap_is_rejected(
        self, path: tuple[str | int, ...], cap: int, make: Callable[[int], str]
    ):
        value = make(cap + 1)
        assert len(value) == cap + 1
        assert _error(_with(path, value)) == f"{_dotted(path)}: too long"

    def test_dotted_path_format(self):
        path = ("layers", 1, "file_verdicts", 3, "verdict")
        assert _dotted(path) == "layers[1].file_verdicts[3].verdict"


# (path, cap, list of a given length): every capped list.
LIST_CAP_CASES: list[tuple[tuple[str | int, ...], int, Callable[[int], Any]]] = [
    (
        ("layers", 1, "file_verdicts"),
        2000,
        lambda n: [_fv_dict(f"f{i}.py", "layer1") for i in range(n)],
    ),
    (
        ("layers", 0, "mutation_stats"),
        2000,
        lambda n: [_ms_dict(f"f{i}.py", 0) for i in range(n)],
    ),
    (("layers", 1, "coverage_details"), 2000, lambda n: {f"f{i}.py": 1.0 for i in range(n)}),
    # Zero-padded so the sorted dump keeps this order.
    (("layers", 1, "unmeasurable_files"), 2000, lambda n: [f"f{i:04d}.py" for i in range(n)]),
    (
        ("layers", 2, "file_verdicts", 0, "matched_tests"),
        20,
        lambda n: [f"tests/t{i}.py" for i in range(n)],
    ),
]


def _files_of_20(n: int) -> list[dict[str, Any]]:
    return [_ms_dict(f"f{i}.py", 20) for i in range(n)]


def _with_stats(layer0: list[dict[str, Any]], layer1: list[dict[str, Any]]) -> str:
    data = _valid_dict()
    data["layers"][0]["mutation_stats"] = layer0
    data["layers"][1]["mutation_stats"] = layer1
    return json.dumps(data)


class TestListCaps:
    @pytest.mark.parametrize(
        ("path", "cap", "make"), LIST_CAP_CASES, ids=[_dotted(c[0]) for c in LIST_CAP_CASES]
    )
    def test_list_at_its_cap_is_accepted(
        self, path: tuple[str | int, ...], cap: int, make: Callable[[int], Any]
    ):
        _assert_round_trips(_with(path, make(cap)))

    @pytest.mark.parametrize(
        ("path", "cap", "make"), LIST_CAP_CASES, ids=[_dotted(c[0]) for c in LIST_CAP_CASES]
    )
    def test_list_over_its_cap_is_rejected(
        self, path: tuple[str | int, ...], cap: int, make: Callable[[int], Any]
    ):
        assert _error(_with(path, make(cap + 1))) == f"{_dotted(path)}: too many entries"

    # A file's survivors need as many survived mutants, so the whole stats entry changes.
    def test_20_survivors_of_a_file_are_accepted(self):
        _assert_round_trips(_with(("layers", 0, "mutation_stats", 0), _ms_dict("src/a.py", 20)))

    def test_21_survivors_of_a_file_are_rejected(self):
        text = _with(("layers", 0, "mutation_stats", 0), _ms_dict("src/a.py", 21))
        assert _error(text) == "layers[0].mutation_stats[0].survivors: too many entries"

    # (Layer 0 stats, Layer 1 stats): 20 files of 20 survivors, plus or minus one file.
    @pytest.mark.parametrize(
        ("layer0", "layer1"),
        [(_files_of_20(20), []), (_files_of_20(19), [_ms_dict("g.py", 20)])],
        ids=["one layer", "across layers"],
    )
    def test_400_survivors_in_the_report_are_accepted(
        self, layer0: list[dict[str, Any]], layer1: list[dict[str, Any]]
    ):
        report = parse_result(_with_stats(layer0, layer1)).report
        total = sum(len(ms.survivors) for lr in report.layers for ms in lr.mutation_stats)
        assert total == 400

    @pytest.mark.parametrize(
        ("layer0", "layer1"),
        [([*_files_of_20(20), _ms_dict("g.py", 1)], []), (_files_of_20(20), [_ms_dict("g.py", 1)])],
        ids=["one layer", "across layers"],
    )
    def test_401_survivors_in_the_report_are_rejected(
        self, layer0: list[dict[str, Any]], layer1: list[dict[str, Any]]
    ):
        assert _error(_with_stats(layer0, layer1)) == "layers: too many survivors"


FORGED = "@x ::error::"


class TestErrorNamesTheFieldNotItsContent:
    @pytest.mark.parametrize(
        ("path", "value", "message"),
        [
            (("repository",), FORGED, "repository: invalid format"),
            (("head_sha",), FORGED, "head_sha: invalid format"),
            (("layers", 1, "verdict"), FORGED, "layers[1].verdict: unknown value"),
            (("layers", 0, "layer"), FORGED, "layers[0].layer: unknown value"),
            (
                ("layers", 1, "file_verdicts", 1, "reason"),
                FORGED * 400,
                "layers[1].file_verdicts[1].reason: too long",
            ),
            (
                ("layers", 1, "file_verdicts", 1, "layer"),
                "layer2",
                "layers[1].file_verdicts[1].layer: wrong layer",
            ),
            ((FORGED,), 1, "result: wrong keys"),
            (("layers", 1, FORGED), 1, "layers[1]: wrong keys"),
        ],
    )
    def test_error_names_the_field_not_its_content(
        self, path: tuple[str | int, ...], value: Any, message: str
    ):
        # The exact message holds no part of the forged value.
        assert _error(_with(path, value)) == message

    def test_unknown_coverage_value_is_named_by_position(self):
        text = _with(("layers", 1, "coverage_details"), {"src/a.py": 50.0, FORGED: "bad"})
        assert _error(text) == "layers[1].coverage_details[1].value: not a number"


def _layer_result(layer: LayerResult) -> EvaluationResult:
    return _result(Report([layer]))


def _dumped(result: EvaluationResult) -> dict[str, Any]:
    return json.loads(dump_result(result))


class TestDumpCutsLongStrings:
    # (keyword of _report(), cap, where the value lands in the dumped JSON)
    CASES: ClassVar[list[tuple[str, int, Callable[[dict[str, Any]], Any]]]] = [
        ("details", 4000, lambda d: d["layers"][1]["details"]),
        ("file", 1024, lambda d: d["layers"][1]["file_verdicts"][1]["file"]),
        ("reason", 4000, lambda d: d["layers"][1]["file_verdicts"][1]["reason"]),
        ("matched_test", 1024, lambda d: d["layers"][2]["file_verdicts"][0]["matched_test"]),
        (
            "matched_test_item",
            1024,
            lambda d: d["layers"][2]["file_verdicts"][0]["matched_tests"][1],
        ),
        ("coverage_key", 1024, lambda d: list(d["layers"][1]["coverage_details"])[1]),
        ("unmeasurable", 1024, lambda d: d["layers"][1]["unmeasurable_files"][0]),
        ("ms_file", 1024, lambda d: d["layers"][0]["mutation_stats"][0]["file"]),
        (
            "mutant_file",
            1024,
            lambda d: d["layers"][0]["mutation_stats"][0]["survivors"][1]["file"],
        ),
        (
            "mutator",
            4000,
            lambda d: d["layers"][0]["mutation_stats"][0]["survivors"][1]["mutator"],
        ),
        ("diff", 4000, lambda d: d["layers"][0]["mutation_stats"][0]["survivors"][1]["diff"]),
        ("key", 4000, lambda d: d["layers"][0]["mutation_stats"][0]["survivors"][1]["key"]),
    ]

    @pytest.mark.parametrize(("field", "cap", "where"), CASES, ids=[c[0] for c in CASES])
    def test_dump_cuts_long_strings_to_their_cap(
        self, field: str, cap: int, where: Callable[[dict[str, Any]], Any]
    ):
        value = "a" * cap + "bc"
        assert where(_dumped(_result(_report(**{field: value})))) == "a" * cap

    @pytest.mark.parametrize(("field", "cap", "where"), CASES, ids=[c[0] for c in CASES])
    def test_dump_keeps_a_string_at_its_cap(
        self, field: str, cap: int, where: Callable[[dict[str, Any]], Any]
    ):
        value = "a" * (cap - 1) + "b"
        assert where(_dumped(_result(_report(**{field: value})))) == value

    @pytest.mark.parametrize(("field", "cap", "where"), CASES, ids=[c[0] for c in CASES])
    def test_cut_dump_is_accepted_by_parse(
        self, field: str, cap: int, where: Callable[[dict[str, Any]], Any]
    ):
        text = dump_result(_result(_report(**{field: "a" * (cap + 1)})))
        parsed = parse_result(text)
        assert where(json.loads(dump_result(parsed))) == "a" * cap


def _names(n: int) -> list[str]:
    return [f"f{i:04d}.py" for i in range(n)]


def _many_file_verdicts(n: int) -> EvaluationResult:
    fvs = [FileVerdict(name, Verdict.PASS, "ok", "layer1") for name in _names(n)]
    return _layer_result(LayerResult("layer1", Verdict.PASS, "d", fvs))


def _many_mutation_stats(n: int) -> EvaluationResult:
    stats = [MutationFileStats(name, 1, 0, ()) for name in _names(n)]
    return _layer_result(LayerResult("layer0", Verdict.PASS, "d", [], mutation_stats=stats))


def _many_coverage(n: int) -> EvaluationResult:
    # i % 101 runs from 0 to 100: every value is a valid percentage.
    coverage = {name: float(i % 101) for i, name in enumerate(_names(n))}
    return _layer_result(LayerResult("layer1", Verdict.PASS, "d", [], coverage_details=coverage))


def _many_unmeasurable(n: int) -> EvaluationResult:
    # Inserted in reverse so sorting matters.
    files = set(reversed(_names(n)))
    return _layer_result(LayerResult("layer1", Verdict.PASS, "d", [], unmeasurable_files=files))


def _many_matched_tests(n: int) -> EvaluationResult:
    tests = tuple(f"tests/t{i:02d}.py" for i in range(n))
    fv = FileVerdict("a.py", Verdict.PASS, "ok", "layer2", tests[0], tests)
    return _layer_result(LayerResult("layer2", Verdict.PASS, "d", [fv]))


class TestDumpDropsListEntries:
    # (builder of a result with n entries, cap, the dumped entries, the expected kept entries)
    CASES: ClassVar[
        list[
            tuple[
                Callable[[int], EvaluationResult],
                int,
                Callable[[dict[str, Any]], list[Any]],
                Callable[[int], list[Any]],
            ]
        ]
    ] = [
        (
            _many_file_verdicts,
            2000,
            lambda d: [fv["file"] for fv in d["layers"][0]["file_verdicts"]],
            _names,
        ),
        (
            _many_mutation_stats,
            2000,
            lambda d: [ms["file"] for ms in d["layers"][0]["mutation_stats"]],
            _names,
        ),
        (_many_coverage, 2000, lambda d: list(d["layers"][0]["coverage_details"]), _names),
        (_many_unmeasurable, 2000, lambda d: d["layers"][0]["unmeasurable_files"], _names),
        (
            _many_matched_tests,
            20,
            lambda d: d["layers"][0]["file_verdicts"][0]["matched_tests"],
            lambda n: [f"tests/t{i:02d}.py" for i in range(n)],
        ),
    ]
    IDS: ClassVar[list[str]] = [
        "file_verdicts",
        "mutation_stats",
        "coverage_details",
        "unmeasurable",
        "matched_tests",
    ]

    @pytest.mark.parametrize(("build", "cap", "entries", "expected"), CASES, ids=IDS)
    def test_dump_drops_entries_past_the_cap(
        self,
        build: Callable[[int], EvaluationResult],
        cap: int,
        entries: Callable[[dict[str, Any]], list[Any]],
        expected: Callable[[int], list[Any]],
    ):
        assert entries(_dumped(build(cap + 1))) == expected(cap)

    @pytest.mark.parametrize(("build", "cap", "entries", "expected"), CASES, ids=IDS)
    def test_dump_keeps_every_entry_at_the_cap(
        self,
        build: Callable[[int], EvaluationResult],
        cap: int,
        entries: Callable[[dict[str, Any]], list[Any]],
        expected: Callable[[int], list[Any]],
    ):
        assert entries(_dumped(build(cap))) == expected(cap)

    @pytest.mark.parametrize(("build", "cap", "entries", "expected"), CASES, ids=IDS)
    def test_dump_past_the_cap_is_accepted_by_parse(
        self,
        build: Callable[[int], EvaluationResult],
        cap: int,
        entries: Callable[[dict[str, Any]], list[Any]],
        expected: Callable[[int], list[Any]],
    ):
        parsed = parse_result(dump_result(build(cap + 1)))
        assert entries(_dumped(parsed)) == expected(cap)

    def test_dropped_coverage_keeps_the_values(self):
        coverage = _dumped(_many_coverage(2001))["layers"][0]["coverage_details"]
        assert coverage["f0007.py"] == 7.0
        assert coverage["f1999.py"] == float(1999 % 101)


def _mutants(file: str, n: int) -> tuple[Mutant, ...]:
    return tuple(Mutant(file, line, "Negate", MutantStatus.SURVIVED) for line in range(1, n + 1))


def _stats(files: int, survivors: int, prefix: str) -> list[MutationFileStats]:
    names = [f"{prefix}{i:02d}.py" for i in range(files)]
    return [MutationFileStats(name, 0, survivors, _mutants(name, survivors)) for name in names]


def _kept(data: dict[str, Any]) -> list[list[int]]:
    """The lines of the kept survivors of each file, files in report order."""
    return [
        [s["line"] for s in ms["survivors"]]
        for layer in data["layers"]
        for ms in layer["mutation_stats"]
    ]


def _dumped_stats(files: int, survivors: int) -> dict[str, Any]:
    """The dump of one Layer 0 with `files` files of `survivors` survivors each."""
    layer = LayerResult(
        "layer0", Verdict.FAIL, "d", [], mutation_stats=_stats(files, survivors, "a")
    )
    return _dumped(_layer_result(layer))


class TestDumpSurvivorCaps:
    @pytest.mark.parametrize("survivors", [20, 21])
    def test_dump_keeps_20_survivors_per_file(self, survivors: int):
        assert _kept(_dumped_stats(1, survivors)) == [list(range(1, 21))]

    def test_dump_keeps_the_survived_count(self):
        stats = _dumped_stats(1, 25)["layers"][0]["mutation_stats"][0]
        assert (stats["killed"], stats["survived"]) == (0, 25)

    def test_dump_keeps_20_survivors_per_file_and_400_in_all(self):
        # 25 files of 25 survivors: the first 20 files keep 20 each, the rest keep none.
        data = _dumped_stats(25, 25)
        assert _kept(data) == [list(range(1, 21))] * 20 + [[]] * 5
        files = [ms["file"] for ms in data["layers"][0]["mutation_stats"]]
        assert files == [f"a{i:02d}.py" for i in range(25)]

    def test_the_400_cap_spans_layers_in_report_order(self):
        # Layer 0: 19 files of 21 (keeps 20 each, 380). Layer 1: 15 then 5 of 15 (400).
        layer0 = LayerResult("layer0", Verdict.FAIL, "d", [], mutation_stats=_stats(19, 21, "a"))
        layer1 = LayerResult("layer1", Verdict.FAIL, "d", [], mutation_stats=_stats(3, 15, "b"))
        data = _dumped(_result(Report([layer0, layer1])))
        assert _kept(data) == [list(range(1, 21))] * 19 + [
            list(range(1, 16)),
            list(range(1, 6)),
            [],
        ]

    def test_dump_with_400_survivors_is_accepted_by_parse(self):
        layer = LayerResult("layer0", Verdict.FAIL, "d", [], mutation_stats=_stats(25, 25, "a"))
        parsed = parse_result(dump_result(_layer_result(layer)))
        total = sum(len(ms.survivors) for ms in parsed.report.layers[0].mutation_stats)
        assert total == 400


def _sized(k: int, last: int) -> EvaluationResult:
    """k file verdicts with 3000-char reasons, then one with a reason of `last` chars."""
    fvs = [FileVerdict(f"f{i:05d}.py", Verdict.FAIL, "r" * 3000, "layer1") for i in range(k)]
    fvs.append(FileVerdict("last.py", Verdict.FAIL, "r" * last, "layer1"))
    return _layer_result(LayerResult("layer1", Verdict.FAIL, "d", fvs))


def _size(result: EvaluationResult) -> int:
    return len(dump_result(result).encode("utf-8"))


def _sized_args_for(size: int) -> tuple[int, int]:
    """The (k, last) arguments of _sized() whose dump is exactly `size` bytes.

    The rest after k entries is under one entry (about 3100 bytes), so it fits in one
    reason below the 4000 cap.
    """
    base = _size(_sized(0, 0))
    per_entry = _size(_sized(1, 0)) - base
    k = (size - base) // per_entry
    return k, size - base - k * per_entry


class TestDumpSize:
    def test_dump_of_a_huge_result_is_an_error(self):
        fvs = [FileVerdict(f"f{i}.py", Verdict.FAIL, "r" * 4000, "layer1") for i in range(2000)]
        result = _layer_result(LayerResult("layer1", Verdict.FAIL, "d", fvs))
        assert _raises(dump_result, result) == SIZE_ERROR

    def test_strings_are_cut_before_the_size_is_measured(self):
        # 500 reasons of 10000 chars are 5 MB raw, 2 MB once cut to 4000.
        fvs = [FileVerdict(f"f{i}.py", Verdict.FAIL, "r" * 10000, "layer1") for i in range(500)]
        result = _layer_result(LayerResult("layer1", Verdict.FAIL, "d", fvs))
        assert _size(result) < MAX_RESULT_BYTES

    def test_dump_of_exactly_max_bytes_is_accepted(self):
        k, last = _sized_args_for(MAX_RESULT_BYTES)
        assert _size(_sized(k, last)) == MAX_RESULT_BYTES

    def test_dump_one_byte_over_max_is_an_error(self):
        k, last = _sized_args_for(MAX_RESULT_BYTES)
        assert _raises(dump_result, _sized(k, last + 1)) == SIZE_ERROR

    def test_write_of_a_huge_result_is_an_error(self, tmp_path: Path):
        k, last = _sized_args_for(MAX_RESULT_BYTES)
        assert _raises(write_result, str(tmp_path), _sized(k, last + 1)) == SIZE_ERROR


class TestWriteResult:
    def test_write_stores_the_dump_as_utf8(self, tmp_path: Path):
        result = _result(_report(reason="café ✓"))
        path = write_result(str(tmp_path), result)
        assert Path(path).read_bytes() == dump_result(result).encode("utf-8")

    def test_write_into_a_path_blocked_by_a_file_is_a_result_error(self, tmp_path: Path):
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory")

        assert _raises(write_result, str(blocker / "out"), _result()) == (
            "cannot write test-guard-result.json: Not a directory"
        )

    def test_write_creates_missing_directories(self, tmp_path: Path):
        directory = str(tmp_path / "a" / "b")
        path = write_result(directory, _result())
        assert path == os.path.join(directory, RESULT_FILE)
        assert Path(path).is_file()

    def test_write_rejects_a_result_publish_would_reject(self, tmp_path: Path):
        # Evaluate fails in its own log instead of handing publish a result it rejects.
        report = _report()
        ms = report.layers[0].mutation_stats[0]
        report.layers[0].mutation_stats[0] = dataclasses.replace(ms, killed=0, survived=0)

        assert _raises(write_result, str(tmp_path), _result(report)) == (
            "layers[0].mutation_stats[0].survivors: more than survived"
        )
        assert not (tmp_path / RESULT_FILE).exists()

    def test_write_rejects_a_coverage_that_is_not_a_number(self, tmp_path: Path):
        report = _report()
        report.layers[1].coverage_details = {"src/a.py": float("nan")}

        assert _raises(write_result, str(tmp_path), _result(report)) == JSON_ERROR
        assert not (tmp_path / RESULT_FILE).exists()

    def test_write_into_an_existing_directory_replaces_the_file(self, tmp_path: Path):
        write_result(str(tmp_path), _result(_report(reason="first")))
        second = _result(_report(reason="second"))
        path = write_result(str(tmp_path), second)
        assert Path(path).read_text(encoding="utf-8") == dump_result(second)


class TestReadResult:
    def test_write_then_read(self, tmp_path: Path):
        result = _result(_report(reason="café ✓"))
        write_result(str(tmp_path), result)
        assert read_result(str(tmp_path)) == result

    def test_missing_file_reads_as_none(self, tmp_path: Path):
        assert read_result(str(tmp_path)) is None

    def test_missing_directory_reads_as_none(self, tmp_path: Path):
        assert read_result(str(tmp_path / "absent")) is None

    def test_symlink_is_rejected(self, tmp_path: Path):
        elsewhere = tmp_path / "elsewhere"
        write_result(str(elsewhere), _result())
        directory = tmp_path / "result"
        directory.mkdir()
        (directory / RESULT_FILE).symlink_to(elsewhere / RESULT_FILE)
        assert _raises(read_result, str(directory)) == FILE_ERROR

    def test_dangling_symlink_is_rejected_not_missing(self, tmp_path: Path):
        (tmp_path / RESULT_FILE).symlink_to(tmp_path / "nowhere.json")
        assert _raises(read_result, str(tmp_path)) == FILE_ERROR

    def test_directory_is_rejected(self, tmp_path: Path):
        (tmp_path / RESULT_FILE).mkdir()
        assert _raises(read_result, str(tmp_path)) == FILE_ERROR

    def test_file_of_exactly_max_bytes_is_read(self, tmp_path: Path):
        text = dump_result(_result())
        padded = text.encode("utf-8") + b" " * (MAX_RESULT_BYTES - len(text.encode("utf-8")))
        assert len(padded) == MAX_RESULT_BYTES
        (tmp_path / RESULT_FILE).write_bytes(padded)
        assert read_result(str(tmp_path)) == _result()

    def test_oversized_file_is_rejected(self, tmp_path: Path):
        text = dump_result(_result())
        padded = text.encode("utf-8") + b" " * (MAX_RESULT_BYTES + 1 - len(text.encode("utf-8")))
        assert len(padded) == MAX_RESULT_BYTES + 1
        (tmp_path / RESULT_FILE).write_bytes(padded)
        assert _raises(read_result, str(tmp_path)) == SIZE_ERROR

    def test_read_never_asks_for_more_than_the_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        sizes: list[int | None] = []

        class _Spy:
            def __init__(self, path: str, mode: str):
                self.handle = open(path, mode)  # noqa: SIM115

            def __enter__(self) -> "_Spy":
                return self

            def __exit__(self, *exc: object) -> None:
                self.handle.close()

            def read(self, size: int | None = -1) -> bytes:
                sizes.append(size)
                return self.handle.read(size)

        write_result(str(tmp_path), _result())
        monkeypatch.setattr(result_artifact, "open", _Spy, raising=False)
        assert read_result(str(tmp_path)) == _result()
        assert sizes == [MAX_RESULT_BYTES + 1]

    def test_invalid_utf8_is_rejected(self, tmp_path: Path):
        text = dump_result(_result()).encode("utf-8").replace(b"fully covered", b"fully \xff")
        assert b"\xff" in text
        (tmp_path / RESULT_FILE).write_bytes(text)
        assert _raises(read_result, str(tmp_path)) == UTF8_ERROR

    def test_unreadable_file_is_a_result_error(self, tmp_path: Path):
        write_result(str(tmp_path), _result())
        (tmp_path / RESULT_FILE).chmod(0)
        try:
            assert _raises(read_result, str(tmp_path)) == (
                "cannot read test-guard-result.json: Permission denied"
            )
        finally:
            (tmp_path / RESULT_FILE).chmod(0o644)

    def test_directory_that_is_a_file_is_a_result_error(self, tmp_path: Path):
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory")
        assert _raises(read_result, str(blocker)) == (
            "cannot read test-guard-result.json: Not a directory"
        )

    def test_read_rejects_what_parse_rejects(self, tmp_path: Path):
        (tmp_path / RESULT_FILE).write_text("[]", encoding="utf-8")
        assert _raises(read_result, str(tmp_path)) == "result: not an object"
