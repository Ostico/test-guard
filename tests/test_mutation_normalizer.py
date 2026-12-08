"""Tests for reading Stryker-schema, Infection and PIT mutation reports."""

import copy
import dataclasses
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from src import mutation_normalizer
from src.models import Mutant, MutantStatus
from src.mutation_normalizer import (
    MutationFormat,
    MutationReport,
    MutationReportError,
    detect_mutation_format,
    load_mutation_reports,
    normalize_mutant_paths,
    parse_infection,
    parse_stryker,
)

FIXTURES = Path(__file__).parent / "fixtures" / "mutation"
INFECTION_FIXTURE = FIXTURES / "infection.json"
STRYKER_FIXTURE = FIXTURES / "stryker.json"


def _load(patterns: list[str], changed_files: list[str] | None = None) -> list[Mutant]:
    """load_mutation_reports() with every report's mutants in one list."""
    reports = load_mutation_reports(patterns, changed_files or [])
    return [mutant for report in reports for mutant in report.mutants]


INFECTION_LIST_STATUS = [
    ("escaped", MutantStatus.SURVIVED),
    ("killed", MutantStatus.KILLED),
    ("killedByStaticAnalysis", MutantStatus.KILLED),
    ("timeouted", MutantStatus.TIMEOUT),
    ("uncovered", MutantStatus.NO_COVERAGE),
    ("errored", MutantStatus.RUNTIME_ERROR),
    ("syntaxErrors", MutantStatus.COMPILE_ERROR),
    ("ignored", MutantStatus.IGNORED),
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _infection_mutant(
    file: str = "/var/www/matecat/lib/Model/Foo.php",
    line: int = 7,
    name: str = "Plus",
    diff: str = "@@ @@\n-a\n+b\n",
    mutant_id: str = "m1",
) -> dict[str, Any]:
    return {
        "mutator": {
            "mutatorName": name,
            "originalSourceCode": "<?php stub",
            "mutatedSourceCode": "<?php stub",
            "originalFilePath": file,
            "originalStartLine": line,
        },
        "diff": diff,
        "processOutput": "",
        "id": mutant_id,
    }


def _stryker_report(
    source: str | None,
    mutants: list[dict[str, Any]],
    path: str = "src/calc.ts",
) -> dict[str, Any]:
    file_entry: dict[str, Any] = {"language": "typescript", "mutants": mutants}
    if source is not None:
        file_entry["source"] = source
    return {"schemaVersion": "2", "thresholds": {}, "files": {path: file_entry}}


def _stryker_mutant(
    start: tuple[int, int],
    end: tuple[int, int],
    replacement: str | None = "X",
    status: str = "Survived",
    mutator: str = "ArithmeticOperator",
) -> dict[str, Any]:
    mutant: dict[str, Any] = {
        "id": "1",
        "mutatorName": mutator,
        "location": {
            "start": {"line": start[0], "column": start[1]},
            "end": {"line": end[0], "column": end[1]},
        },
        "status": status,
    }
    if replacement is not None:
        mutant["replacement"] = replacement
    return mutant


def _mutant(file: str, line: int = 1, diff: str = "") -> Mutant:
    return Mutant(
        file=file,
        line=line,
        mutator="Plus",
        status=MutantStatus.SURVIVED,
        diff=diff,
    )


class TestMutantModel:
    def test_status_values_are_stryker_schema_strings(self):
        assert {s.name: s.value for s in MutantStatus} == {
            "KILLED": "Killed",
            "SURVIVED": "Survived",
            "NO_COVERAGE": "NoCoverage",
            "TIMEOUT": "Timeout",
            "COMPILE_ERROR": "CompileError",
            "RUNTIME_ERROR": "RuntimeError",
            "IGNORED": "Ignored",
            "PENDING": "Pending",
        }

    def test_diff_defaults_to_empty_string(self):
        m = Mutant(file="a.php", line=1, mutator="Plus", status=MutantStatus.KILLED)
        assert m.diff == ""

    def test_mutant_is_frozen(self):
        m = Mutant(file="a.php", line=1, mutator="Plus", status=MutantStatus.KILLED)
        with pytest.raises(AttributeError):
            m.line = 2  # type: ignore[misc]


class TestDetectFormat:
    def test_stryker_fixture_is_stryker(self):
        data = _load_json(STRYKER_FIXTURE)
        assert detect_mutation_format(data) == MutationFormat.STRYKER

    def test_infection_fixture_is_infection(self):
        data = _load_json(INFECTION_FIXTURE)
        assert detect_mutation_format(data) == MutationFormat.INFECTION

    @pytest.mark.parametrize("key", [k for k, _ in INFECTION_LIST_STATUS])
    def test_each_infection_list_key_alone_is_infection(self, key: str):
        assert detect_mutation_format({key: []}) == MutationFormat.INFECTION

    @pytest.mark.parametrize(
        "data",
        [
            {},
            [],
            {"files": []},
            "x",
            None,
            42,
            {"files": {}},  # files without schemaVersion
            {"schemaVersion": "2"},  # schemaVersion without files
            {"schemaVersion": "2", "files": []},  # files is not a dict
            {"escaped": "nope"},  # Infection key holding a non-list
            {"stats": {}},  # stats alone
        ],
    )
    def test_unknown_shapes(self, data: object):
        assert detect_mutation_format(data) == MutationFormat.UNKNOWN


class TestParseInfection:
    @pytest.mark.parametrize(("key", "status"), INFECTION_LIST_STATUS)
    def test_list_key_maps_to_status(self, key: str, status: MutantStatus):
        data = {key: [_infection_mutant()]}
        mutants = parse_infection(data).mutants
        assert [m.status for m in mutants] == [status]

    def test_fixture_status_counts(self):
        mutants = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        counts = {s: sum(1 for m in mutants if m.status == s) for s in MutantStatus}
        assert counts == {
            MutantStatus.SURVIVED: 2,
            MutantStatus.KILLED: 3,
            MutantStatus.TIMEOUT: 1,
            MutantStatus.NO_COVERAGE: 1,
            MutantStatus.RUNTIME_ERROR: 1,
            MutantStatus.COMPILE_ERROR: 1,
            MutantStatus.IGNORED: 1,
            MutantStatus.PENDING: 0,
        }

    def test_killed_by_static_analysis_counts_as_killed(self):
        mutants = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        static = [m for m in mutants if m.file.endswith("Bar.php") and m.line == 15]
        assert [m.status for m in static] == [MutantStatus.KILLED]

    def test_copies_path_line_mutator_and_diff(self):
        mutants = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        escaped_foo = [
            m
            for m in mutants
            if m.status == MutantStatus.SURVIVED and m.file.endswith("Foo.php")
        ]
        # Mutant.key is checked in TestMutantKeys; here every other field.
        assert [(m.file, m.line, m.mutator, m.status, m.diff) for m in escaped_foo] == [
            (
                "/var/www/matecat/lib/Model/Foo.php",
                12,
                "GreaterThan",
                MutantStatus.SURVIVED,
                "--- Original\n+++ New\n@@ @@\n-    return $a > $b;\n+    return $a >= $b;\n",
            )
        ]

    def test_line_is_the_original_start_line(self):
        data = {"escaped": [_infection_mutant(line=123)]}
        assert parse_infection(data).mutants[0].line == 123

    def test_path_is_kept_as_written_in_the_report(self):
        data = {"escaped": [_infection_mutant(file="/var/www/x/lib/A.php")]}
        assert parse_infection(data).mutants[0].file == "/var/www/x/lib/A.php"

    def test_missing_diff_gives_empty_string(self):
        entry = _infection_mutant()
        del entry["diff"]
        assert parse_infection({"escaped": [entry]}).mutants[0].diff == ""

    def test_every_list_missing_gives_empty_list(self):
        assert parse_infection({"stats": {}}).mutants == []

    def test_empty_lists_give_empty_list(self):
        data = {key: [] for key, _ in INFECTION_LIST_STATUS}
        assert parse_infection(data).mutants == []

    def test_mutants_sharing_an_id_are_both_kept(self):
        mutants = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        shared = [m for m in mutants if m.line in (12, 20) and "Foo.php" in m.file]
        assert sorted((m.line, m.status.name) for m in shared) == [
            (12, "SURVIVED"),
            (20, "KILLED"),
        ]

    def test_same_id_in_one_list_keeps_both(self):
        data = {
            "escaped": [
                _infection_mutant(line=1, mutant_id="same"),
                _infection_mutant(line=2, mutant_id="same"),
            ]
        }
        assert [m.line for m in parse_infection(data).mutants] == [1, 2]

    def test_order_within_a_list_is_preserved(self):
        data = {
            "killed": [
                _infection_mutant(line=30),
                _infection_mutant(line=10),
                _infection_mutant(line=20),
            ]
        }
        assert [m.line for m in parse_infection(data).mutants] == [30, 10, 20]

    def test_missing_file_path_raises_naming_the_list(self):
        entry = _infection_mutant()
        del entry["mutator"]["originalFilePath"]
        with pytest.raises(MutationReportError, match="escaped"):
            parse_infection({"escaped": [entry]})

    def test_missing_start_line_raises_naming_the_list(self):
        entry = _infection_mutant()
        del entry["mutator"]["originalStartLine"]
        with pytest.raises(MutationReportError, match="timeouted"):
            parse_infection({"timeouted": [entry]})

    def test_missing_file_path_in_a_later_list_names_that_list(self):
        bad = _infection_mutant()
        del bad["mutator"]["originalFilePath"]
        data = {"escaped": [_infection_mutant()], "syntaxErrors": [bad]}
        with pytest.raises(MutationReportError, match="syntaxErrors"):
            parse_infection(data)

    def test_good_mutants_with_other_keys_still_parse(self):
        # Extra unknown top-level keys (stats, future additions) are ignored.
        data = {"stats": {"msi": 1}, "futureKey": [1], "killed": [_infection_mutant()]}
        assert len(parse_infection(data).mutants) == 1


class TestParseStryker:
    def test_one_mutant_per_schema_mutant(self):
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        assert len(mutants) == 4
        assert {m.file for m in mutants} == {"src/calc.ts"}

    def test_status_comes_from_the_status_string(self):
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        by_mutator = {m.mutator: m.status for m in mutants}
        assert by_mutator == {
            "BlockStatement": MutantStatus.KILLED,
            "ArithmeticOperator": MutantStatus.SURVIVED,
            "ConditionalExpression": MutantStatus.NO_COVERAGE,
            "EqualityOperator": MutantStatus.TIMEOUT,
        }

    def test_line_is_the_location_start_line(self):
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        by_mutator = {m.mutator: m.line for m in mutants}
        assert by_mutator == {
            "BlockStatement": 1,
            "ArithmeticOperator": 2,
            "ConditionalExpression": 2,
            "EqualityOperator": 3,
        }

    def test_survived_diff_splices_replacement_over_the_columns(self):
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        survived = next(m for m in mutants if m.status == MutantStatus.SURVIVED)
        assert survived.diff == "-  return a + b;\n+  return a - b;"

    def test_mutator_is_the_mutator_name(self):
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        survived = next(m for m in mutants if m.status == MutantStatus.SURVIVED)
        assert survived.mutator == "ArithmeticOperator"

    def test_no_replacement_gives_empty_diff(self):
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        timeout = next(m for m in mutants if m.status == MutantStatus.TIMEOUT)
        assert timeout.diff == ""

    def test_no_source_gives_empty_diff(self):
        data = _stryker_report(None, [_stryker_mutant((2, 10), (2, 15), "a - b")])
        assert parse_stryker(data).mutants[0].diff == ""

    def test_no_source_still_keeps_line_and_status(self):
        data = _stryker_report(None, [_stryker_mutant((2, 10), (2, 15), "a - b")])
        m = parse_stryker(data).mutants[0]
        assert (m.file, m.line, m.status) == ("src/calc.ts", 2, MutantStatus.SURVIVED)

    @pytest.mark.parametrize("status", [s.value for s in MutantStatus])
    def test_every_schema_status_is_accepted(self, status: str):
        data = _stryker_report("x = 1\n", [_stryker_mutant((1, 1), (1, 2), "y", status)])
        assert parse_stryker(data).mutants[0].status == MutantStatus(status)

    def test_unknown_status_is_skipped_and_named_in_a_note(self):
        data = _stryker_report("x = 1\n", [_stryker_mutant((1, 1), (1, 2), "y", "Exploded")])
        result = parse_stryker(data)
        assert result.mutants == []
        assert result.notes == ["not counted: 1 mutants with unknown status (Exploded)"]

    def test_empty_files_gives_empty_list(self):
        data: dict[str, Any] = {"schemaVersion": "2", "thresholds": {}, "files": {}}
        assert parse_stryker(data).mutants == []

    def test_file_without_mutants_gives_empty_list(self):
        data = _stryker_report("x = 1\n", [])
        assert parse_stryker(data).mutants == []

    def test_each_file_key_becomes_the_mutant_file(self):
        data = _stryker_report("a\n", [_stryker_mutant((1, 1), (1, 2))], path="src/a.ts")
        data["files"]["src/b.ts"] = copy.deepcopy(data["files"]["src/a.ts"])
        mutants = parse_stryker(data).mutants
        assert sorted(m.file for m in mutants) == ["src/a.ts", "src/b.ts"]

    def test_splice_at_start_of_line(self):
        data = _stryker_report("abcdef\n", [_stryker_mutant((1, 1), (1, 3), "XY")])
        assert parse_stryker(data).mutants[0].diff == "-abcdef\n+XYcdef"

    def test_splice_at_end_of_line(self):
        data = _stryker_report("abcdef\n", [_stryker_mutant((1, 5), (1, 7), "XY")])
        assert parse_stryker(data).mutants[0].diff == "-abcdef\n+abcdXY"

    def test_end_column_is_exclusive(self):
        # Columns 2..4 (1-based, end exclusive) cover exactly "bc".
        data = _stryker_report("abcdef\n", [_stryker_mutant((1, 2), (1, 4), "_")])
        assert parse_stryker(data).mutants[0].diff == "-abcdef\n+a_def"

    def test_splice_on_a_later_line_uses_that_line(self):
        source = "first\nsecond\nthird\n"
        data = _stryker_report(source, [_stryker_mutant((2, 1), (2, 7), "2nd")])
        assert parse_stryker(data).mutants[0].diff == "-second\n+2nd"

    def test_multi_line_location_removes_every_touched_line(self):
        # Original lines 1..3 are touched; the span from line 1 col 27 to line 3
        # col 2 (end exclusive) is replaced by "{}".
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        block = next(m for m in mutants if m.mutator == "BlockStatement")
        assert block.diff == (
            "-export function add(a, b) {\n"
            "-  return a + b;\n"
            "-}\n"
            "+export function add(a, b) {}"
        )

    def test_multi_line_location_keeps_text_after_the_end_column(self):
        source = "keep1 DROP1\nDROP2 keep2\nuntouched\n"
        data = _stryker_report(source, [_stryker_mutant((1, 7), (2, 6), "NEW")])
        assert parse_stryker(data).mutants[0].diff == (
            "-keep1 DROP1\n-DROP2 keep2\n+keep1 NEW keep2"
        )

    def test_multi_line_replacement_becomes_several_added_lines(self):
        data = _stryker_report("a b\n", [_stryker_mutant((1, 2), (1, 3), "\nX\n")])
        assert parse_stryker(data).mutants[0].diff == "-a b\n+a\n+X\n+b"


class TestLoadMutationReports:
    def test_loads_one_stryker_path(self):
        mutants = _load([str(STRYKER_FIXTURE)])
        assert mutants == parse_stryker(_load_json(STRYKER_FIXTURE)).mutants

    def test_loads_one_infection_path(self):
        mutants = _load([str(INFECTION_FIXTURE)])
        assert mutants == parse_infection(_load_json(INFECTION_FIXTURE)).mutants

    def test_two_patterns_concatenate_in_order(self):
        mutants = _load([str(STRYKER_FIXTURE), str(INFECTION_FIXTURE)])
        assert mutants == (
            parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
            + parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        )

    def test_pattern_order_is_respected_not_alphabetical(self):
        mutants = _load([str(INFECTION_FIXTURE), str(STRYKER_FIXTURE)])
        assert mutants == (
            parse_infection(_load_json(INFECTION_FIXTURE)).mutants
            + parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        )

    def test_glob_loads_every_matching_file(self, tmp_path: Path):
        (tmp_path / "a.json").write_text(STRYKER_FIXTURE.read_text())
        (tmp_path / "b.json").write_text(INFECTION_FIXTURE.read_text())
        mutants = _load([str(tmp_path / "*.json")])
        assert len(mutants) == 4 + 10

    def test_glob_matches_are_loaded_in_sorted_order(self, tmp_path: Path):
        # Written in reverse so filesystem creation order cannot explain the result.
        (tmp_path / "b.json").write_text(INFECTION_FIXTURE.read_text())
        (tmp_path / "a.json").write_text(STRYKER_FIXTURE.read_text())
        mutants = _load([str(tmp_path / "*.json")])
        assert mutants == (
            parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
            + parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        )

    def test_glob_ignores_files_that_do_not_match(self, tmp_path: Path):
        (tmp_path / "a.json").write_text(STRYKER_FIXTURE.read_text())
        (tmp_path / "notes.txt").write_text("not json at all")
        mutants = _load([str(tmp_path / "*.json")])
        assert len(mutants) == 4

    def test_recursive_glob_reaches_nested_directories(self, tmp_path: Path):
        nested = tmp_path / "ci" / "out"
        nested.mkdir(parents=True)
        (nested / "report.json").write_text(STRYKER_FIXTURE.read_text())
        mutants = _load([str(tmp_path / "**" / "*.json")])
        assert len(mutants) == 4

    def test_recursive_glob_loads_files_at_several_depths(self, tmp_path: Path):
        (tmp_path / "top.json").write_text(STRYKER_FIXTURE.read_text())
        deep = tmp_path / "x" / "y"
        deep.mkdir(parents=True)
        (deep / "deep.json").write_text(INFECTION_FIXTURE.read_text())
        mutants = _load([str(tmp_path / "**" / "*.json")])
        assert len(mutants) == 4 + 10

    def test_pattern_matching_nothing_raises_with_the_pattern(self, tmp_path: Path):
        pattern = str(tmp_path / "missing" / "*.json")
        with pytest.raises(MutationReportError) as exc:
            _load([pattern])
        assert pattern in str(exc.value)

    def test_literal_missing_file_raises_with_the_path(self, tmp_path: Path):
        pattern = str(tmp_path / "nope.json")
        with pytest.raises(MutationReportError) as exc:
            _load([pattern])
        assert pattern in str(exc.value)

    def test_one_missing_pattern_among_good_ones_still_raises(self, tmp_path: Path):
        pattern = str(tmp_path / "missing.json")
        with pytest.raises(MutationReportError) as exc:
            _load([str(STRYKER_FIXTURE), pattern])
        assert pattern in str(exc.value)

    def test_directory_raises_with_the_path(self, tmp_path: Path):
        report_dir = tmp_path / "reports"
        report_dir.mkdir()
        with pytest.raises(MutationReportError) as exc:
            _load([str(report_dir)])
        assert str(report_dir) in str(exc.value)

    def test_invalid_json_raises_with_the_path(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        with pytest.raises(MutationReportError) as exc:
            _load([str(bad)])
        assert str(bad) in str(exc.value)

    def test_empty_file_raises_with_the_path(self, tmp_path: Path):
        empty = tmp_path / "empty.json"
        empty.write_text("")
        with pytest.raises(MutationReportError) as exc:
            _load([str(empty)])
        assert str(empty) in str(exc.value)

    def test_undecodable_bytes_raise_with_the_path(self, tmp_path: Path):
        binary = tmp_path / "binary.json"
        binary.write_bytes(b"\xff\xfe\x00\x80\x81")
        with pytest.raises(MutationReportError) as exc:
            _load([str(binary)])
        assert str(binary) in str(exc.value)

    def test_unknown_shape_raises_with_the_path(self, tmp_path: Path):
        odd = tmp_path / "odd.json"
        odd.write_text('{"foo": 1}')
        with pytest.raises(MutationReportError) as exc:
            _load([str(odd)])
        assert str(odd) in str(exc.value)

    def test_json_array_raises_with_the_path(self, tmp_path: Path):
        arr = tmp_path / "array.json"
        arr.write_text("[]")
        with pytest.raises(MutationReportError) as exc:
            _load([str(arr)])
        assert str(arr) in str(exc.value)

    def test_bad_file_among_a_glob_raises_with_its_path(self, tmp_path: Path):
        (tmp_path / "a.json").write_text(STRYKER_FIXTURE.read_text())
        bad = tmp_path / "b.json"
        bad.write_text("{oops")
        with pytest.raises(MutationReportError) as exc:
            _load([str(tmp_path / "*.json")])
        assert str(bad) in str(exc.value)

    def test_comma_joined_literal_is_one_pattern_not_split(self, tmp_path: Path):
        (tmp_path / "a.json").write_text(STRYKER_FIXTURE.read_text())
        (tmp_path / "b.json").write_text(INFECTION_FIXTURE.read_text())
        literal = f"{tmp_path / 'a.json'}, {tmp_path / 'b.json'}"
        with pytest.raises(MutationReportError) as exc:
            _load([literal])
        assert literal in str(exc.value)

    def test_malformed_infection_entry_error_surfaces_through_loader(self, tmp_path: Path):
        entry = _infection_mutant()
        del entry["mutator"]["originalFilePath"]
        report = tmp_path / "infection.json"
        report.write_text(json.dumps({"escaped": [entry]}))
        with pytest.raises(MutationReportError, match="escaped"):
            _load([str(report)])

    def test_unknown_stryker_status_note_surfaces_through_loader(self, tmp_path: Path):
        data = _stryker_report("x\n", [_stryker_mutant((1, 1), (1, 2), "y", "Exploded")])
        report = tmp_path / "stryker.json"
        report.write_text(json.dumps(data))
        (loaded,) = load_mutation_reports([str(report)])
        assert loaded.mutants == []
        assert loaded.notes == ("not counted: 1 mutants with unknown status (Exploded)",)

    def test_each_report_strips_its_own_prefix(self, tmp_path: Path):
        # Two engines run in different containers: one prefix per report.
        first = tmp_path / "a.json"
        first.write_text(json.dumps({"escaped": [_infection_mutant(file="/app/lib/A.php")]}))
        second = tmp_path / "b.json"
        second.write_text(
            json.dumps({"escaped": [_infection_mutant(file="/var/www/x/lib/B.php")]})
        )
        mutants = _load(
            [str(first), str(second)], ["lib/A.php", "lib/B.php"]
        )
        assert [m.file for m in mutants] == ["lib/A.php", "lib/B.php"]

    def test_without_changed_files_paths_are_only_cleaned(self, tmp_path: Path):
        report = tmp_path / "r.json"
        report.write_text(
            json.dumps(_stryker_report("x\n", [_stryker_mutant((1, 1), (1, 2))], "./src/a.ts"))
        )
        assert [m.file for m in _load([str(report)])] == ["src/a.ts"]

    def test_error_is_a_value_error(self, tmp_path: Path):
        with pytest.raises(ValueError):
            _load([str(tmp_path / "missing.json")])


class TestNormalizeMutantPaths:
    def test_container_prefix_is_stripped_from_every_mutant(self):
        mutants = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        result = normalize_mutant_paths(mutants, ["lib/Model/Foo.php"])
        assert {m.file for m in result} == {"lib/Model/Foo.php", "lib/Utils/Bar.php"}

    def test_a_file_not_in_changed_files_is_stripped_with_the_shared_prefix(self):
        mutants = [
            _mutant("/var/www/matecat/lib/Model/Foo.php"),
            _mutant("/var/www/matecat/lib/Utils/Bar.php"),
        ]
        result = normalize_mutant_paths(mutants, ["lib/Model/Foo.php"])
        assert [m.file for m in result] == ["lib/Model/Foo.php", "lib/Utils/Bar.php"]

    def test_other_fields_are_preserved(self):
        mutants = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        result = normalize_mutant_paths(mutants, ["lib/Model/Foo.php"])
        assert [(m.line, m.mutator, m.status, m.diff) for m in result] == [
            (m.line, m.mutator, m.status, m.diff) for m in mutants
        ]

    def test_input_list_is_not_modified(self):
        mutants = [_mutant("/var/www/matecat/lib/Model/Foo.php")]
        normalize_mutant_paths(mutants, ["lib/Model/Foo.php"])
        assert mutants[0].file == "/var/www/matecat/lib/Model/Foo.php"

    def test_returns_new_mutants_in_the_same_order(self):
        mutants = [
            _mutant("/var/www/matecat/lib/B.php", line=2),
            _mutant("/var/www/matecat/lib/A.php", line=1),
        ]
        result = normalize_mutant_paths(mutants, ["lib/A.php"])
        assert [(m.file, m.line) for m in result] == [("lib/B.php", 2), ("lib/A.php", 1)]

    def test_leading_dot_slash_is_dropped(self):
        result = normalize_mutant_paths([_mutant("./src/calc.ts")], ["src/calc.ts"])
        assert [m.file for m in result] == ["src/calc.ts"]

    def test_leading_dot_slash_is_dropped_without_changed_files(self):
        result = normalize_mutant_paths([_mutant("./src/calc.ts")], [])
        assert [m.file for m in result] == ["src/calc.ts"]

    def test_windows_backslash_prefix_is_stripped(self):
        result = normalize_mutant_paths(
            [_mutant("C:\\repo\\src\\calc.ts")], ["src/calc.ts"]
        )
        assert [m.file for m in result] == ["src/calc.ts"]

    def test_windows_prefix_is_stripped_from_sibling_files_too(self):
        mutants = [
            _mutant("C:\\repo\\src\\calc.ts"),
            _mutant("C:\\repo\\src\\util\\math.ts"),
        ]
        result = normalize_mutant_paths(mutants, ["src/calc.ts"])
        assert [m.file for m in result] == ["src/calc.ts", "src/util/math.ts"]

    def test_relative_backslash_path_becomes_forward_slashes(self):
        result = normalize_mutant_paths([_mutant("src\\calc.ts")], ["src/calc.ts"])
        assert [m.file for m in result] == ["src/calc.ts"]

    def test_already_relative_paths_are_unchanged(self):
        mutants = [_mutant("src/calc.ts"), _mutant("src/util/math.ts")]
        result = normalize_mutant_paths(mutants, ["src/calc.ts"])
        assert [m.file for m in result] == ["src/calc.ts", "src/util/math.ts"]

    def test_no_prefix_detected_leaves_paths_unchanged(self):
        mutants = [_mutant("/var/www/matecat/lib/Model/Foo.php")]
        result = normalize_mutant_paths(mutants, ["unrelated/File.php"])
        assert [m.file for m in result] == ["/var/www/matecat/lib/Model/Foo.php"]

    def test_empty_changed_files_leaves_absolute_paths_unchanged(self):
        mutants = [_mutant("/var/www/matecat/lib/Model/Foo.php")]
        result = normalize_mutant_paths(mutants, [])
        assert [m.file for m in result] == ["/var/www/matecat/lib/Model/Foo.php"]

    def test_empty_mutants_gives_empty_list(self):
        assert normalize_mutant_paths([], ["src/calc.ts"]) == []


class TestBrokenReportsRaise:
    """A broken report must fail with MutationReportError, never pass or crash."""

    @pytest.mark.parametrize("value", [5, True, {}, "", 0])
    def test_infection_list_of_wrong_type(self, value: object):
        with pytest.raises(MutationReportError, match="killed"):
            parse_infection({"escaped": [], "killed": value})

    def test_infection_null_list_is_empty(self):
        mutants = parse_infection({"escaped": None, "killed": [_infection_mutant()]}).mutants
        assert [m.status for m in mutants] == [MutantStatus.KILLED]

    @pytest.mark.parametrize("line", [True, 0, -3, 1.5, "7"])
    def test_infection_invalid_start_line(self, line: object):
        entry = _infection_mutant()
        entry["mutator"]["originalStartLine"] = line
        with pytest.raises(MutationReportError, match="escaped"):
            parse_infection({"escaped": [entry]})

    def test_infection_invalid_mutant_message_names_both_fields(self):
        entry = _infection_mutant()
        entry["mutator"]["originalStartLine"] = 0
        with pytest.raises(MutationReportError) as exc:
            parse_infection({"escaped": [entry]})
        assert str(exc.value) == (
            "a mutant in 'escaped' has no valid mutator.originalFilePath or "
            "mutator.originalStartLine"
        )

    def test_infection_empty_file_path(self):
        with pytest.raises(MutationReportError, match="escaped"):
            parse_infection({"escaped": [_infection_mutant(file="")]})

    def test_infection_non_string_diff_is_dropped(self):
        entry = _infection_mutant()
        entry["diff"] = {"x": 1}
        assert parse_infection({"escaped": [entry]}).mutants[0].diff == ""

    @pytest.mark.parametrize("entry", [None, 5, "junk", []])
    def test_stryker_file_entry_not_an_object(self, entry: object):
        data = {"schemaVersion": "2", "files": {"a.ts": entry}}
        with pytest.raises(MutationReportError, match=r"a\.ts"):
            parse_stryker(data)

    @pytest.mark.parametrize("mutants", [5, "abc", {"0": {}}])
    def test_stryker_mutants_not_a_list(self, mutants: object):
        data = {"schemaVersion": "2", "files": {"a.ts": {"mutants": mutants}}}
        with pytest.raises(MutationReportError, match="mutants"):
            parse_stryker(data)

    def test_stryker_mutant_not_an_object(self):
        data = {"schemaVersion": "2", "files": {"a.ts": {"mutants": [7]}}}
        with pytest.raises(MutationReportError, match=r"a\.ts"):
            parse_stryker(data)

    def test_stryker_empty_file_path(self):
        data = {"schemaVersion": "2", "files": {"": {"mutants": []}}}
        with pytest.raises(MutationReportError, match="empty path"):
            parse_stryker(data)

    @pytest.mark.parametrize(
        ("start", "end"),
        [((0, 1), (1, 2)), ((-1, 1), (1, 2)), ((1, 0), (1, 2)), ((1, 1), (True, 2))],
    )
    def test_stryker_invalid_location(self, start: tuple[int, int], end: tuple[int, int]):
        data = _stryker_report("ab\ncd\n", [_stryker_mutant(start, end)])
        with pytest.raises(MutationReportError, match="location"):
            parse_stryker(data)

    @pytest.mark.parametrize("line", [1.5, "1", None])
    def test_stryker_non_integer_line(self, line: object):
        mutant = _stryker_mutant((1, 1), (1, 2))
        mutant["location"]["start"]["line"] = line
        with pytest.raises(MutationReportError, match="location"):
            parse_stryker(_stryker_report("ab\n", [mutant]))

    def test_infinity_line_raises_through_loader(self, tmp_path: Path):
        report = tmp_path / "inf.json"
        report.write_text(
            '{"schemaVersion": "2", "files": {"a.ts": {"mutants": [{"status": "Killed",'
            ' "location": {"start": {"line": Infinity, "column": 1},'
            ' "end": {"line": 1, "column": 2}}}]}}}'
        )
        with pytest.raises(MutationReportError) as exc:
            _load([str(report)])
        assert str(report) in str(exc.value)

    def test_deeply_nested_json_raises_with_the_path(self, tmp_path: Path):
        report = tmp_path / "deep.json"
        report.write_text("[" * 100_000 + "]" * 100_000)
        with pytest.raises(MutationReportError) as exc:
            _load([str(report)])
        assert str(report) in str(exc.value)

    def test_stryker_crlf_source_keeps_no_carriage_return(self):
        data = _stryker_report("ab\r\ncd\r\n", [_stryker_mutant((1, 1), (1, 2), "y")])
        assert parse_stryker(data).mutants[0].diff == "-ab\n+yb"


class TestLoadMutationReportsGroups:
    def test_each_report_keeps_its_path_and_its_mutants(self, tmp_path: Path):
        first = tmp_path / "a.json"
        second = tmp_path / "b.json"
        first.write_text(json.dumps({"escaped": [_infection_mutant(file="src/A.php")]}))
        second.write_text(json.dumps({"killed": [_infection_mutant(file="src/B.php")]}))
        reports = load_mutation_reports([str(tmp_path / "*.json")])
        assert [(r.path, [m.file for m in r.mutants]) for r in reports] == [
            (str(first), ["src/A.php"]),
            (str(second), ["src/B.php"]),
        ]

    def test_a_valid_empty_report_is_kept_with_no_mutants(self, tmp_path: Path):
        empty = tmp_path / "empty.json"
        empty.write_text(json.dumps({"schemaVersion": "2", "thresholds": {}, "files": {}}))
        assert load_mutation_reports([str(empty)]) == [
            mutation_normalizer.MutationReport(path=str(empty), mutants=[], notes=())
        ]



class TestReportPathsAreRead:
    """How load_mutation_reports turns a configured pattern into report files."""

    def test_two_spellings_of_one_file_are_read_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        shutil.copy(STRYKER_FIXTURE, tmp_path / "m.json")
        monkeypatch.chdir(tmp_path)
        assert len(load_mutation_reports(["m.json", "./m.json"], [])) == 1

    def test_glob_matches_after_an_already_read_report_are_still_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        shutil.copy(STRYKER_FIXTURE, tmp_path / "m.json")
        shutil.copy(INFECTION_FIXTURE, tmp_path / "n.json")
        monkeypatch.chdir(tmp_path)
        reports = load_mutation_reports(["m.json", "*.json"], [])
        assert [r.path for r in reports] == ["m.json", "n.json"]

    def test_existing_path_with_glob_characters_is_read_as_written(self, tmp_path: Path):
        report = tmp_path / "report[1].json"
        shutil.copy(STRYKER_FIXTURE, report)
        assert _load([str(report)]) == parse_stryker(_load_json(STRYKER_FIXTURE)).mutants

    def test_a_link_to_a_device_is_not_read(self, tmp_path: Path):
        link = tmp_path / "report.json"
        link.symlink_to("/dev/null")
        with pytest.raises(MutationReportError, match="not a regular file"):
            load_mutation_reports([str(link)], [])

    def test_a_link_to_a_regular_report_is_read(self, tmp_path: Path):
        link = tmp_path / "report.json"
        link.symlink_to(STRYKER_FIXTURE)
        assert _load([str(link)]) == parse_stryker(_load_json(STRYKER_FIXTURE)).mutants


class TestStrykerLocationPastSource:
    def test_location_past_the_end_of_source_shows_no_diff(self):
        report = _stryker_report("a + b\n", [_stryker_mutant((1, 3), (9, 4))])
        (mutant,) = parse_stryker(report).mutants
        assert mutant.diff == ""
        assert mutant.line == 1

    def test_location_on_the_last_line_of_source_without_a_newline_shows_a_diff(self):
        report = _stryker_report("a + b", [_stryker_mutant((1, 3), (1, 4), "-")])
        (mutant,) = parse_stryker(report).mutants
        assert mutant.diff == "-a + b\n+a - b"

    def test_location_ending_before_it_starts_shows_no_diff(self):
        report = _stryker_report("a\nb\nc\n", [_stryker_mutant((3, 1), (2, 2), "x")])
        (mutant,) = parse_stryker(report).mutants
        assert (mutant.line, mutant.diff) == (3, "")


STRYKER_NET_FIXTURE = FIXTURES / "stryker_net.json"
STRYKER4S_FIXTURE = FIXTURES / "stryker4s.json"


def _versioned(version: object) -> dict[str, Any]:
    """A one-mutant schema report with the given schemaVersion value."""
    data = _stryker_report("x\n", [_stryker_mutant((1, 1), (1, 2), "y", "Killed")])
    data["schemaVersion"] = version
    return data


def _with_statuses(*statuses: str) -> dict[str, Any]:
    """A schema report with one mutant per status, in that order, all on src/calc.ts."""
    mutants = [_stryker_mutant((1, 1), (1, 2), "y", status) for status in statuses]
    return _stryker_report("x\n", mutants)


def _rooted(project_root: object, key: str) -> dict[str, Any]:
    """A one-mutant schema report with the given projectRoot and file key."""
    data = _stryker_report("x\n", [_stryker_mutant((1, 1), (1, 2))], path=key)
    data["projectRoot"] = project_root
    return data


def _files(data: dict[str, Any]) -> list[str]:
    return [m.file for m in parse_stryker(data).mutants]


def _write_json(tmp_path: Path, name: str, data: dict[str, Any]) -> str:
    report = tmp_path / name
    report.write_text(json.dumps(data))
    return str(report)


class TestReportTypes:
    """ParseResult and MutationReport carry plain data, so part 4 can serialize them."""

    def test_parse_result_fields_are_mutants_then_notes(self):
        assert mutation_normalizer.ParseResult._fields == ("mutants", "notes")

    def test_mutation_report_fields_are_path_mutants_notes(self):
        fields = dataclasses.fields(mutation_normalizer.MutationReport)
        assert [f.name for f in fields] == ["path", "mutants", "notes"]

    def test_mutation_report_notes_default_to_an_empty_tuple(self):
        report = mutation_normalizer.MutationReport(path="r.json", mutants=[])
        assert report.notes == ()

    def test_mutation_report_is_frozen(self):
        report = mutation_normalizer.MutationReport(path="r.json", mutants=[])
        with pytest.raises(dataclasses.FrozenInstanceError):
            report.path = "other.json"  # type: ignore[misc]

    def test_parse_stryker_returns_a_parse_result(self):
        result = parse_stryker(_load_json(STRYKER_FIXTURE))
        assert type(result) is mutation_normalizer.ParseResult

    def test_parse_infection_returns_a_parse_result_without_notes(self):
        result = parse_infection(_load_json(INFECTION_FIXTURE))
        assert type(result) is mutation_normalizer.ParseResult
        assert result.notes == []

    def test_load_returns_one_mutation_report_per_file(self, tmp_path: Path):
        report = _write_json(tmp_path, "r.json", _with_statuses("Killed"))
        (loaded,) = load_mutation_reports([report])
        assert type(loaded) is mutation_normalizer.MutationReport
        assert loaded.path == report

    def test_report_without_unknown_status_has_no_notes(self, tmp_path: Path):
        report = _write_json(tmp_path, "r.json", _with_statuses("Killed", "Survived"))
        (loaded,) = load_mutation_reports([report])
        assert loaded.notes == ()

    def test_infection_report_has_no_notes(self):
        (loaded,) = load_mutation_reports([str(INFECTION_FIXTURE)])
        assert loaded.notes == ()


class TestSchemaReader:
    @pytest.mark.parametrize("version", ["1", "1.0", "1.7", "2", "2.0", 1, 2, 1.7])
    def test_schema_versions_accepted(self, version: object):
        result = parse_stryker(_versioned(version))
        assert [m.status for m in result.mutants] == [MutantStatus.KILLED]

    @pytest.mark.parametrize("version", ["3", "", "v2", True, None])
    def test_schema_version_rejected(self, version: object):
        with pytest.raises(MutationReportError, match="unsupported schemaVersion"):
            parse_stryker(_versioned(version))

    @pytest.mark.parametrize("version", ["1.7.3", "2.0.0", "1.10", 2.0, 1.0])
    def test_schema_version_edge_forms_accepted(self, version: object):
        assert len(parse_stryker(_versioned(version)).mutants) == 1

    @pytest.mark.parametrize(
        "version",
        ["1.7.3.1", "12", "21", " 2", "2 ", "2.", ".2", "1.x", "0", 0, 3, 3.0, False, [2], {}],
    )
    def test_schema_version_edge_forms_rejected(self, version: object):
        with pytest.raises(MutationReportError, match="unsupported schemaVersion"):
            parse_stryker(_versioned(version))

    def test_missing_schema_version_is_rejected(self):
        data = _versioned("2")
        del data["schemaVersion"]
        with pytest.raises(MutationReportError, match="unsupported schemaVersion null"):
            parse_stryker(data)

    def test_schema_version_message_names_the_value_and_the_supported_versions(self):
        with pytest.raises(MutationReportError) as exc:
            parse_stryker(_versioned("3"))
        assert str(exc.value) == (
            'unsupported schemaVersion "3"; Test-Guard reads schema versions 1 and 2'
        )

    def test_unsupported_schema_version_through_loader_names_the_report(self, tmp_path: Path):
        report = _write_json(tmp_path, "r.json", _versioned(3))
        with pytest.raises(MutationReportError) as exc:
            load_mutation_reports([report])
        assert str(exc.value) == (
            f"{report}: unsupported schemaVersion 3; Test-Guard reads schema versions 1 and 2"
        )

    def test_integer_and_string_ids_parse(self):
        data = _with_statuses("Killed", "Survived")
        data["files"]["src/calc.ts"]["mutants"][0]["id"] = 7
        data["files"]["src/calc.ts"]["mutants"][1]["id"] = "8"
        result = parse_stryker(data)
        assert [m.status for m in result.mutants] == [MutantStatus.KILLED, MutantStatus.SURVIVED]

    def test_unknown_status_is_excluded_with_a_note(self):
        result = parse_stryker(_with_statuses("Killed", "BuildError", "Skipped"))
        assert [m.status for m in result.mutants] == [MutantStatus.KILLED]
        assert result.notes == ["not counted: 2 mutants with unknown status (BuildError, Skipped)"]

    def test_note_counts_every_mutant_and_names_each_status_once_sorted(self):
        result = parse_stryker(
            _with_statuses("Skipped", "BuildError", "Killed", "Skipped", "BuildError", "Skipped")
        )
        assert [m.status for m in result.mutants] == [MutantStatus.KILLED]
        assert result.notes == ["not counted: 5 mutants with unknown status (BuildError, Skipped)"]

    def test_one_unknown_mutant_gives_a_count_of_one(self):
        result = parse_stryker(_with_statuses("Survived", "BuildError"))
        assert result.notes == ["not counted: 1 mutants with unknown status (BuildError)"]

    def test_unknown_statuses_in_two_files_give_one_note_for_the_report(self):
        data = _with_statuses("BuildError")
        data["files"]["src/other.ts"] = copy.deepcopy(data["files"]["src/calc.ts"])
        data["files"]["src/other.ts"]["mutants"][0]["status"] = "Skipped"
        result = parse_stryker(data)
        assert result.mutants == []
        assert result.notes == ["not counted: 2 mutants with unknown status (BuildError, Skipped)"]

    def test_status_names_are_case_sensitive(self):
        result = parse_stryker(_with_statuses("killed", "Killed"))
        assert [m.status for m in result.mutants] == [MutantStatus.KILLED]
        assert result.notes == ["not counted: 1 mutants with unknown status (killed)"]

    def test_only_known_statuses_give_no_notes(self):
        result = parse_stryker(_with_statuses(*(s.value for s in MutantStatus)))
        assert len(result.mutants) == len(MutantStatus)
        assert result.notes == []

    def test_mutants_after_an_unknown_one_are_kept_in_order(self):
        result = parse_stryker(_with_statuses("Survived", "BuildError", "Killed"))
        assert [m.status for m in result.mutants] == [MutantStatus.SURVIVED, MutantStatus.KILLED]

    @pytest.mark.parametrize("status", [None, 5, True, ["Killed"], {"name": "Killed"}])
    def test_missing_or_non_string_status_is_an_error(self, status: object):
        data = _with_statuses("Killed")
        data["files"]["src/calc.ts"]["mutants"][0]["status"] = status
        with pytest.raises(MutationReportError, match="status"):
            parse_stryker(data)

    def test_absent_status_is_an_error(self):
        data = _with_statuses("Killed")
        del data["files"]["src/calc.ts"]["mutants"][0]["status"]
        with pytest.raises(MutationReportError, match="status"):
            parse_stryker(data)

    def test_relative_keys_join_an_absolute_project_root(self, tmp_path: Path):
        data = _rooted("/home/runner/work/app/app/packages/web", "src/a.ts")
        report = _write_json(tmp_path, "r.json", data)
        mutants = _load([report], ["packages/web/src/a.ts"])
        assert [m.file for m in mutants] == ["packages/web/src/a.ts"]

    def test_windows_project_root_and_backslash_keys(self, tmp_path: Path):
        data = _rooted("C:\\a\\repo\\svc", "src\\Foo.cs")
        report = _write_json(tmp_path, "r.json", data)
        mutants = _load([report], ["svc/src/Foo.cs"])
        assert [m.file for m in mutants] == ["svc/src/Foo.cs"]

    def test_relative_project_root_is_ignored(self):
        data = _rooted("src/main/scala/stryker4s", "src/main/scala/stryker4s/Config.scala")
        assert _files(data) == ["src/main/scala/stryker4s/Config.scala"]

    def test_absolute_key_ignores_project_root(self):
        data = _rooted("/home/runner/work/app/app/packages/web", "/opt/build/src/a.ts")
        assert _files(data) == ["/opt/build/src/a.ts"]

    def test_parse_joins_a_relative_key_to_an_absolute_project_root(self):
        assert _files(_rooted("/home/runner/app", "src/a.ts")) == ["/home/runner/app/src/a.ts"]

    def test_project_root_with_a_trailing_slash_adds_no_double_slash(self):
        assert _files(_rooted("/home/runner/app/", "src/a.ts")) == ["/home/runner/app/src/a.ts"]

    def test_project_root_with_a_trailing_backslash_adds_no_double_slash(self):
        assert _files(_rooted("C:\\repo\\svc\\", "src\\Foo.cs")) == ["C:/repo/svc/src/Foo.cs"]

    def test_filesystem_root_as_project_root(self):
        assert _files(_rooted("/", "src/a.ts")) == ["/src/a.ts"]

    def test_project_root_keeps_every_character_but_trailing_slashes(self):
        assert _files(_rooted("/srv/BOX//", "a.ts")) == ["/srv/BOX/a.ts"]

    def test_empty_key_is_an_error_with_a_clear_message(self):
        data = _rooted("/home/runner/app", "")
        with pytest.raises(MutationReportError) as exc:
            parse_stryker(data)
        assert str(exc.value) == "a file entry has an empty path"

    def test_windows_project_root_joins_with_forward_slashes(self):
        assert _files(_rooted("C:\\a\\repo\\svc", "src\\Foo.cs")) == ["C:/a/repo/svc/src/Foo.cs"]

    def test_lowercase_drive_project_root_is_absolute(self):
        assert _files(_rooted("c:\\a\\repo\\svc", "src\\Foo.cs")) == ["c:/a/repo/svc/src/Foo.cs"]

    def test_drive_project_root_with_forward_slashes_is_absolute(self):
        assert _files(_rooted("D:/work/svc", "src/Foo.cs")) == ["D:/work/svc/src/Foo.cs"]

    @pytest.mark.parametrize("root", ["C:", "C:svc", "c:"])
    def test_drive_without_a_slash_is_not_an_absolute_project_root(self, root: str):
        assert _files(_rooted(root, "src\\Foo.cs")) == ["src/Foo.cs"]

    @pytest.mark.parametrize("root", ["", ".", "./svc", "svc\\src"])
    def test_relative_project_root_forms_are_ignored(self, root: str):
        assert _files(_rooted(root, "src/a.ts")) == ["src/a.ts"]

    @pytest.mark.parametrize("root", [None, 5, True, ["/home/runner/app"], {"path": "/x"}])
    def test_non_string_project_root_is_ignored(self, root: object):
        assert _files(_rooted(root, "src/a.ts")) == ["src/a.ts"]

    def test_dot_slash_key_joins_without_the_dot(self):
        assert _files(_rooted("/w/r/pk", "./src/a.js")) == ["/w/r/pk/src/a.js"]

    def test_dot_slash_key_under_a_project_root_matches_the_git_path(self, tmp_path: Path):
        report = _write_json(tmp_path, "r.json", _rooted("/w/r/pk", "./src/a.js"))
        (loaded,) = load_mutation_reports([report], ["pk/src/a.js"])
        assert [m.file for m in loaded.mutants] == ["pk/src/a.js"]

    def test_non_ascii_digit_schema_version_is_rejected(self):
        with pytest.raises(MutationReportError, match="unsupported schemaVersion"):
            parse_stryker(_versioned("2.\u0663"))

    def test_absent_project_root_leaves_relative_keys(self):
        data = _stryker_report("x\n", [_stryker_mutant((1, 1), (1, 2))], path="src/a.ts")
        assert _files(data) == ["src/a.ts"]

    def test_backslash_key_without_project_root_uses_forward_slashes(self):
        data = _stryker_report("x\n", [_stryker_mutant((1, 1), (1, 2))], path="src\\sub\\a.ts")
        assert _files(data) == ["src/sub/a.ts"]

    def test_absolute_backslash_key_uses_forward_slashes(self):
        assert _files(_rooted("C:\\repo", "C:\\repo\\src\\Foo.cs")) == ["C:/repo/src/Foo.cs"]

    def test_absolute_lowercase_drive_key_ignores_project_root(self):
        assert _files(_rooted("C:\\repo", "d:\\other\\Foo.cs")) == ["d:/other/Foo.cs"]

    def test_stryker4s_real_report(self):
        data = _load_json(STRYKER4S_FIXTURE)
        result = parse_stryker(data)
        assert Counter(m.status for m in result.mutants) == {
            MutantStatus.KILLED: 162,
            MutantStatus.SURVIVED: 69,
        }
        assert {m.file for m in result.mutants} == set(data["files"])
        assert result.notes == []

    def test_stryker_net_real_report(self):
        result = parse_stryker(_load_json(STRYKER_NET_FIXTURE))
        assert Counter(m.status for m in result.mutants) == {
            MutantStatus.SURVIVED: 11,
            MutantStatus.KILLED: 2,
            MutantStatus.TIMEOUT: 1,
            MutantStatus.PENDING: 1,
        }
        assert result.notes == ["not counted: 3 mutants with unknown status (BuildError, Skipped)"]
        assert all("\\" not in m.file and "/" in m.file for m in result.mutants)

    def test_stryker_net_relative_key_joins_the_windows_project_root(self):
        files = {m.file for m in parse_stryker(_load_json(STRYKER_NET_FIXTURE)).mutants}
        root = "c:/z/github/stryker-mutator/mutation-testing-elements/testResources/csharp-example"
        assert f"{root}/ExampleProject/DummyCalc.cs" in files

    def test_stryker_net_real_report_matches_git_paths(self):
        changed = ["testResources/csharp-example/ExampleProject/DummyCalc.cs"]
        (loaded,) = load_mutation_reports([str(STRYKER_NET_FIXTURE)], changed)
        base = "testResources/csharp-example"
        assert sorted({m.file for m in loaded.mutants}) == [
            f"{base}/ExampleProject.csproj/ExampleProject/DummyMath.cs",
            f"{base}/ExampleProject.csproj/ExampleProject/Endlessloop.cs",
            f"{base}/ExampleProject.csproj/ExampleProject/StringMagic.cs",
            f"{base}/ExampleProject.csproj/ExampleProject/UnsafeCode.cs",
            f"{base}/ExampleProject/DummyCalc.cs",
        ]
        assert loaded.notes == (
            "not counted: 3 mutants with unknown status (BuildError, Skipped)",
        )

    @pytest.mark.parametrize(
        ("fixture", "changed_file"),
        [
            ("strykerjs_project_root", "packages/web/src/cart.ts"),
            ("mull", "src/calc.cpp"),
            ("muter", "Calculator/Sources/Calculator/Rules.swift"),
            ("butcher", "lib/src/pricing.dart"),
            ("lmut", "src/player.lua"),
        ],
    )
    def test_built_engine_reports(self, fixture: str, changed_file: str):
        (loaded,) = load_mutation_reports([str(FIXTURES / f"{fixture}.json")], [changed_file])
        assert {m.file for m in loaded.mutants} == {changed_file}
        statuses = {m.status for m in loaded.mutants}
        assert {MutantStatus.KILLED, MutantStatus.SURVIVED} <= statuses
        assert loaded.notes == ()


class TestMutantKeys:
    """Mutant.key tells two mutants on one line with one mutator apart, per engine."""

    def test_stryker_key(self):
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        survived = next(m for m in mutants if m.status == MutantStatus.SURVIVED)
        assert survived.key == "10:2:15:a - b"

    def test_stryker_keys_of_every_fixture_mutant(self):
        mutants = parse_stryker(_load_json(STRYKER_FIXTURE)).mutants
        assert [m.key for m in mutants] == ["27:3:2:{}", "10:2:15:a - b", "3:2:16:true", "1:3:2:"]

    def test_stryker_key_is_start_column_end_line_end_column_replacement(self):
        data = _stryker_report(None, [_stryker_mutant((2, 3), (4, 5), "r")])
        assert parse_stryker(data).mutants[0].key == "3:4:5:r"

    def test_stryker_key_without_replacement_ends_with_the_colon(self):
        data = _stryker_report(None, [_stryker_mutant((2, 3), (4, 5), None)])
        assert parse_stryker(data).mutants[0].key == "3:4:5:"

    def test_stryker_key_with_empty_replacement_ends_with_the_colon(self):
        data = _stryker_report(None, [_stryker_mutant((2, 3), (4, 5), "")])
        assert parse_stryker(data).mutants[0].key == "3:4:5:"

    @pytest.mark.parametrize("replacement", [None, 5, True, ["x"], {"x": 1}])
    def test_stryker_key_with_non_string_replacement_ends_with_the_colon(
        self, replacement: object
    ):
        raw = _stryker_mutant((2, 3), (4, 5), None)
        raw["replacement"] = replacement
        assert parse_stryker(_stryker_report(None, [raw])).mutants[0].key == "3:4:5:"

    def test_stryker_key_is_set_when_there_is_no_source(self):
        data = _stryker_report(None, [_stryker_mutant((2, 10), (2, 15), "a - b")])
        m = parse_stryker(data).mutants[0]
        assert (m.diff, m.key) == ("", "10:2:15:a - b")

    def test_stryker_key_is_set_when_the_location_is_past_the_source(self):
        data = _stryker_report("x = 1\n", [_stryker_mutant((5, 1), (5, 2), "y")])
        m = parse_stryker(data).mutants[0]
        assert (m.diff, m.key) == ("", "1:5:2:y")

    def test_two_stryker_mutants_on_one_line_get_different_keys(self):
        data = _stryker_report(
            "x = a + b\n",
            [_stryker_mutant((1, 5), (1, 10), "a - b"), _stryker_mutant((1, 5), (1, 10), "a * b")],
        )
        assert [m.key for m in parse_stryker(data).mutants] == ["5:1:10:a - b", "5:1:10:a * b"]

    def test_infection_key_is_the_diff(self):
        mutants = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        escaped = next(m for m in mutants if m.line == 12)
        assert escaped.key == (
            "--- Original\n+++ New\n@@ @@\n-    return $a > $b;\n+    return $a >= $b;\n"
        )

    def test_every_infection_key_equals_its_diff(self):
        mutants = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        assert all(m.key == m.diff != "" for m in mutants)

    def test_infection_without_diff_gives_an_empty_key(self):
        entry = _infection_mutant()
        del entry["diff"]
        assert parse_infection({"escaped": [entry]}).mutants[0].key == ""

    def test_infection_non_string_diff_gives_an_empty_key(self):
        entry = _infection_mutant()
        entry["diff"] = {"x": 1}
        assert parse_infection({"escaped": [entry]}).mutants[0].key == ""

    def test_keys_survive_loading_and_path_normalizing(self):
        (loaded,) = load_mutation_reports([str(INFECTION_FIXTURE)], ["lib/Model/Foo.php"])
        parsed = parse_infection(_load_json(INFECTION_FIXTURE)).mutants
        assert loaded.mutants[0].file == "lib/Model/Foo.php"
        assert [m.key for m in loaded.mutants] == [m.key for m in parsed]
        assert all(m.key for m in loaded.mutants)


PIT_FIXTURES = FIXTURES / "pit"
PIT_REAL = PIT_FIXTURES / "mutations.xml"
PIT_MULTI_MODULE = PIT_FIXTURES / "multi_module.xml"
SAMPLER = "src/main/java/com/mycompany/OrderedWeightedValueSampler.java"
BILLING_ORDER = "billing/src/main/java/com/acme/billing/Order.java"
SHIPPING_ORDER = "shipping/src/main/java/com/acme/shipping/Order.java"
MATH = "org.pitest.mutationtest.engine.gregor.mutators.MathMutator"
MISSING_FIELDS = "a <mutation> has no valid sourceFile, mutatedClass or lineNumber"
NEW_INDEXES = "<indexes><index>4</index></indexes><blocks><block>9</block></blocks>"


def _pit_mutation(
    mutated_class: str | None = "com.x.Foo",
    line: str | None = "7",
    status: str = "KILLED",
    source_file: str | None = "Foo.java",
    method: str | None = "run",
    method_description: str | None = "()V",
    mutator: str | None = MATH,
    indexes: str = NEW_INDEXES,
    description: str | None = "Replaced integer addition with subtraction",
    detected: str = "true",
) -> str:
    """One <mutation> as PIT writes it; None leaves the element out, text goes in as is."""
    parts = [
        ("sourceFile", source_file),
        ("mutatedClass", mutated_class),
        ("mutatedMethod", method),
        ("methodDescription", method_description),
        ("lineNumber", line),
        ("mutator", mutator),
    ]
    body = "".join(f"<{tag}>{text}</{tag}>" for tag, text in parts if text is not None)
    body += indexes + "<killingTest/>"
    if description is not None:
        body += f"<description>{description}</description>"
    return (
        f"<mutation detected='{detected}' status='{status}' numberOfTestsRun='1'>{body}</mutation>"
    )


def _pit_xml(*mutations: str) -> str:
    body = "".join(f"{m}\n" for m in mutations)
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<mutations partial="false">\n{body}</mutations>\n'
    )


def _write_text(tmp_path: Path, name: str, text: str) -> str:
    report = tmp_path / name
    report.write_bytes(text.encode("utf-8"))
    return str(report)


def _parse_pit(
    tmp_path: Path, mutations: list[str], changed: list[str] | None = None
) -> mutation_normalizer.ParseResult:
    report = _write_text(tmp_path, "mutations.xml", _pit_xml(*mutations))
    return mutation_normalizer.parse_pit(report, changed or [])


def _pit_files(
    tmp_path: Path, classes: list[str], changed: list[str], source_file: str = "Foo.java"
) -> tuple[list[str], list[str]]:
    """The file of one mutant per class, in class order, and the notes."""
    mutations = [_pit_mutation(c, source_file=source_file) for c in classes]
    result = _parse_pit(tmp_path, mutations, changed)
    return [m.file for m in result.mutants], result.notes


def _load_error(path: str, changed: list[str] | None = None) -> str:
    with pytest.raises(MutationReportError) as exc:
        load_mutation_reports([path], changed or [])
    return str(exc.value)


PIT_STATUS = [
    ("KILLED", MutantStatus.KILLED),
    ("SURVIVED", MutantStatus.SURVIVED),
    ("NO_COVERAGE", MutantStatus.NO_COVERAGE),
    ("TIMED_OUT", MutantStatus.TIMEOUT),
    ("NON_VIABLE", MutantStatus.COMPILE_ERROR),
    ("RUN_ERROR", MutantStatus.RUNTIME_ERROR),
    ("MEMORY_ERROR", MutantStatus.RUNTIME_ERROR),
    ("EQUIVALENT", MutantStatus.IGNORED),
    ("NOT_STARTED", MutantStatus.PENDING),
    ("STARTED", MutantStatus.PENDING),
]


class TestPit:
    """PIT mutations.xml: statuses, keys, and paths placed on the PR's changed files."""

    # The real report (hcoles/pitest pitest-aggregator test resource).

    def test_real_report(self):
        result = mutation_normalizer.parse_pit(str(PIT_REAL), [SAMPLER])
        assert result.mutants == [
            Mutant(
                file=SAMPLER,
                line=77,
                mutator="MathMutator",
                status=MutantStatus.KILLED,
                diff="Replaced long multiplication with division",
                key="<init>(JLjava/util/function/Consumer;Ljava/util/function/BiFunction;I)V:61",
            ),
            Mutant(
                file=SAMPLER,
                line=202,
                mutator="ReturnValsMutator",
                status=MutantStatus.NO_COVERAGE,
                diff="replaced return of integer sized value with (x == 0 ? 1 : 0)",
                key="close()I:5",
            ),
        ]
        assert result.notes == []

    def test_parse_pit_returns_a_parse_result(self):
        result = mutation_normalizer.parse_pit(str(PIT_REAL), [])
        assert type(result) is mutation_normalizer.ParseResult

    def test_real_report_without_changed_files_keeps_the_package_path(self):
        result = mutation_normalizer.parse_pit(str(PIT_REAL), [])
        assert [m.file for m in result.mutants] == [
            "com/mycompany/OrderedWeightedValueSampler.java"
        ] * 2

    def test_real_report_through_the_loader_uses_the_changed_files(self):
        (loaded,) = load_mutation_reports([str(PIT_REAL)], ["README.md", SAMPLER])
        assert loaded.path == str(PIT_REAL)
        assert [(m.file, m.line) for m in loaded.mutants] == [(SAMPLER, 77), (SAMPLER, 202)]
        assert loaded.notes == ()

    # Statuses.

    @pytest.mark.parametrize(("pit_status", "status"), PIT_STATUS)
    def test_status_map(self, tmp_path: Path, pit_status: str, status: MutantStatus):
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation(status=pit_status)]).mutants
        assert mutant.status == status

    @pytest.mark.parametrize(
        ("pit_status", "detected", "status"),
        [("KILLED", "false", MutantStatus.KILLED), ("SURVIVED", "true", MutantStatus.SURVIVED)],
    )
    def test_detected_attribute_is_ignored(
        self, tmp_path: Path, pit_status: str, detected: str, status: MutantStatus
    ):
        mutation = _pit_mutation(status=pit_status, detected=detected)
        assert [m.status for m in _parse_pit(tmp_path, [mutation]).mutants] == [status]

    def test_unknown_status_is_excluded_with_a_note(self, tmp_path: Path):
        mutations = [
            _pit_mutation(line="1", status="KILLED"),
            _pit_mutation(line="2", status="FOO"),
            _pit_mutation(line="3", status="killed"),
            _pit_mutation(line="4", status="SURVIVED"),
        ]
        result = _parse_pit(tmp_path, mutations)
        assert [(m.line, m.status) for m in result.mutants] == [
            (1, MutantStatus.KILLED),
            (4, MutantStatus.SURVIVED),
        ]
        assert result.notes == ["not counted: 2 mutants with unknown status (FOO, killed)"]

    def test_known_statuses_give_no_note(self, tmp_path: Path):
        mutations = [_pit_mutation(status=s) for s, _ in PIT_STATUS]
        assert _parse_pit(tmp_path, mutations).notes == []

    def test_unknown_status_note_reaches_the_report(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", _pit_xml(_pit_mutation(status="FOO")))
        (loaded,) = load_mutation_reports([report])
        assert loaded.mutants == []
        assert loaded.notes == ("not counted: 1 mutants with unknown status (FOO)",)

    # Mutant fields.

    @pytest.mark.parametrize(
        ("mutator", "name"),
        [
            (MATH, "MathMutator"),
            (
                "org.pitest.mutationtest.engine.gregor.mutators.returns.NullReturnValsMutator",
                "NullReturnValsMutator",
            ),
            (
                "com.example.RemoveConditionalMutator_EQUAL_ELSE",
                "RemoveConditionalMutator_EQUAL_ELSE",
            ),
            ("PlainMutator", "PlainMutator"),
        ],
    )
    def test_mutator_is_the_last_dotted_part(self, tmp_path: Path, mutator: str, name: str):
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation(mutator=mutator)]).mutants
        assert mutant.mutator == name

    def test_missing_mutator_gives_an_empty_name(self, tmp_path: Path):
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation(mutator=None)]).mutants
        assert mutant.mutator == ""

    def test_diff_is_the_description(self, tmp_path: Path):
        mutation = _pit_mutation(description="removed call to java/lang/Object::&lt;init&gt;")
        (mutant,) = _parse_pit(tmp_path, [mutation]).mutants
        assert mutant.diff == "removed call to java/lang/Object::<init>"

    def test_missing_description_gives_an_empty_diff(self, tmp_path: Path):
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation(description=None)]).mutants
        assert mutant.diff == ""

    @pytest.mark.parametrize(("text", "line"), [("1", 1), ("2", 2), ("202", 202)])
    def test_line_is_the_line_number(self, tmp_path: Path, text: str, line: int):
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation(line=text)]).mutants
        assert mutant.line == line

    def test_mutants_keep_the_order_of_the_report(self, tmp_path: Path):
        mutations = [_pit_mutation(line=n) for n in ("9", "3", "5")]
        assert [m.line for m in _parse_pit(tmp_path, mutations).mutants] == [9, 3, 5]

    @pytest.mark.parametrize("mutations", ["", "<!-- no mutant -->"])
    def test_report_without_mutations_is_valid_and_empty(self, tmp_path: Path, mutations: str):
        report = _write_text(tmp_path, "mutations.xml", f"<mutations>{mutations}</mutations>")
        result = mutation_normalizer.parse_pit(report, ["src/Foo.java"])
        assert (result.mutants, result.notes) == ([], [])

    def test_self_closing_root_is_a_valid_empty_report(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", '<?xml version="1.0"?>\n<mutations/>\n')
        (loaded,) = load_mutation_reports([report])
        assert (loaded.mutants, loaded.notes) == ([], ())

    # Keys: method, descriptor and indexes.

    def test_key_from_indexes_old_and_new_form(self, tmp_path: Path):
        mutations = [
            _pit_mutation(line="1", indexes="<indexes><index>3</index><index>7</index></indexes>"),
            _pit_mutation(line="2", indexes="<index>12</index><block>4</block>"),
        ]
        keys = [m.key for m in _parse_pit(tmp_path, mutations).mutants]
        assert keys == ["run()V:3,7", "run()V:12"]

    def test_key_with_one_index_has_no_separator(self, tmp_path: Path):
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation()]).mutants
        assert mutant.key == "run()V:4"

    def test_key_joins_three_indexes_in_report_order(self, tmp_path: Path):
        indexes = "<indexes><index>9</index><index>2</index><index>15</index></indexes>"
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation(indexes=indexes)]).mutants
        assert mutant.key == "run()V:9,2,15"

    def test_block_numbers_are_no_part_of_the_key(self, tmp_path: Path):
        indexes = (
            "<indexes><index>4</index></indexes><blocks><block>1</block><block>2</block></blocks>"
        )
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation(indexes=indexes)]).mutants
        assert mutant.key == "run()V:4"

    @pytest.mark.parametrize("indexes", ["", "<indexes/>", "<indexes></indexes>"])
    def test_key_without_indexes_ends_with_the_colon(self, tmp_path: Path, indexes: str):
        (mutant,) = _parse_pit(tmp_path, [_pit_mutation(indexes=indexes)]).mutants
        assert mutant.key == "run()V:"

    @pytest.mark.parametrize(
        ("method", "method_description", "key"),
        [(None, "()V", "()V:4"), ("run", None, "run:4"), (None, None, ":4")],
    )
    def test_missing_method_or_descriptor_is_empty_text_in_the_key(
        self, tmp_path: Path, method: str | None, method_description: str | None, key: str
    ):
        mutation = _pit_mutation(method=method, method_description=method_description)
        (mutant,) = _parse_pit(tmp_path, [mutation]).mutants
        assert mutant.key == key

    def test_key_unescapes_the_method_name(self, tmp_path: Path):
        mutation = _pit_mutation(method="&lt;init&gt;", method_description="(I)V")
        (mutant,) = _parse_pit(tmp_path, [mutation]).mutants
        assert mutant.key == "<init>(I)V:4"

    def test_two_mutants_on_one_line_get_different_keys(self, tmp_path: Path):
        mutations = [
            _pit_mutation(indexes="<indexes><index>4</index></indexes>"),
            _pit_mutation(indexes="<indexes><index>5</index></indexes>"),
        ]
        assert [m.key for m in _parse_pit(tmp_path, mutations).mutants] == ["run()V:4", "run()V:5"]

    # Invalid mutations.

    @pytest.mark.parametrize("line", ["0", "-1", "x", "", "1.0"])
    def test_invalid_line_number_is_an_error(self, tmp_path: Path, line: str):
        with pytest.raises(MutationReportError, match=re.escape(MISSING_FIELDS)):
            _parse_pit(tmp_path, [_pit_mutation(line=line)])

    def test_missing_line_number_is_an_error(self, tmp_path: Path):
        with pytest.raises(MutationReportError, match=re.escape(MISSING_FIELDS)):
            _parse_pit(tmp_path, [_pit_mutation(line=None)])

    @pytest.mark.parametrize("source_file", [None, ""])
    def test_missing_or_empty_source_file_is_an_error(
        self, tmp_path: Path, source_file: str | None
    ):
        with pytest.raises(MutationReportError, match=re.escape(MISSING_FIELDS)):
            _parse_pit(tmp_path, [_pit_mutation(source_file=source_file)])

    @pytest.mark.parametrize("mutated_class", [None, ""])
    def test_missing_or_empty_mutated_class_is_an_error(
        self, tmp_path: Path, mutated_class: str | None
    ):
        with pytest.raises(MutationReportError, match=re.escape(MISSING_FIELDS)):
            _parse_pit(tmp_path, [_pit_mutation(mutated_class=mutated_class)])

    def test_invalid_mutation_after_good_ones_is_an_error(self, tmp_path: Path):
        mutations = [_pit_mutation(line="3"), _pit_mutation(line="x")]
        with pytest.raises(MutationReportError, match=re.escape(MISSING_FIELDS)):
            _parse_pit(tmp_path, mutations)

    def test_invalid_mutation_error_names_the_report_once(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", _pit_xml(_pit_mutation(line="0")))
        assert _load_error(report) == f"{report}: {MISSING_FIELDS}"

    # Paths: pass 1, the package path.

    def test_same_class_name_in_two_modules(self, tmp_path: Path):
        changed = ["a/src/main/java/com/x/Foo.java", "b/src/main/java/com/y/Foo.java"]
        files, notes = _pit_files(tmp_path, ["com.y.Foo", "com.x.Foo"], changed)
        assert files == ["b/src/main/java/com/y/Foo.java", "a/src/main/java/com/x/Foo.java"]
        assert notes == []

    def test_multi_module_fixture(self):
        result = mutation_normalizer.parse_pit(
            str(PIT_MULTI_MODULE), [SHIPPING_ORDER, BILLING_ORDER]
        )
        assert result.mutants == [
            Mutant(BILLING_ORDER, 12, "MathMutator", MutantStatus.KILLED,
                   "Replaced long addition with subtraction", "total()J:7"),
            Mutant(BILLING_ORDER, 14, "ConditionalsBoundaryMutator", MutantStatus.SURVIVED,
                   "changed conditional boundary", "total()J:11,19"),
            Mutant(BILLING_ORDER, 21, "PrimitiveReturnsMutator", MutantStatus.NO_COVERAGE,
                   "replaced long return with 0 for com/acme/billing/Order$Line::price",
                   "price()J:3"),
            Mutant(BILLING_ORDER, 25, "IncrementsMutator", MutantStatus.TIMEOUT,
                   "Changed increment from 1 to -1", "loop(I)V:9"),
            Mutant(BILLING_ORDER, 30, "VoidMethodCallMutator", MutantStatus.COMPILE_ERROR,
                   "removed call to java/lang/Object::<init>", "<init>()V:2"),
            Mutant(BILLING_ORDER, 33, "BooleanTrueReturnValsMutator", MutantStatus.IGNORED,
                   "replaced boolean return with true for com/acme/billing/Order::isEmpty",
                   "isEmpty()Z:4"),
            Mutant(SHIPPING_ORDER, 8, "NegateConditionalsMutator", MutantStatus.RUNTIME_ERROR,
                   "negated conditional", "ship(Ljava/lang/String;)V:5"),
            Mutant(SHIPPING_ORDER, 9, "MathMutator", MutantStatus.RUNTIME_ERROR,
                   "Replaced integer multiplication with division", "ship(Ljava/lang/String;)V:14"),
            Mutant(SHIPPING_ORDER, 15, "PrimitiveReturnsMutator", MutantStatus.PENDING,
                   "replaced int return with 0 for com/acme/shipping/Order::weight", "weight()I:6"),
            Mutant(SHIPPING_ORDER, 15, "MathMutator", MutantStatus.PENDING,
                   "Replaced integer addition with subtraction", "weight()I:3"),
        ]  # fmt: skip
        assert result.notes == []

    def test_candidate_equal_to_a_changed_file_is_placed_by_package(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["com.x.Foo"], ["lib/Foo.java", "com/x/Foo.java"])
        assert (files, notes) == (["com/x/Foo.java"], [])

    def test_package_path_must_match_whole_directories(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["com.x.Foo"], ["xcom/x/Foo.java", "b/Foo.java"])
        assert files == ["com/x/Foo.java"]
        assert notes == [
            "not placed: 1 mutants of Foo.java match several changed files "
            "(b/Foo.java, xcom/x/Foo.java)"
        ]

    def test_default_package_and_inner_class(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["Foo", "com.x.Foo$1"], [])
        assert (files, notes) == (["Foo.java", "com/x/Foo.java"], [])

    def test_inner_class_lands_on_the_outer_class_file(self, tmp_path: Path):
        changed = ["src/main/java/com/x/Foo.java"]
        files, _ = _pit_files(tmp_path, ["com.x.Foo$Inner$1"], changed)
        assert files == changed

    def test_default_package_class_finds_its_changed_file(self, tmp_path: Path):
        changed = ["src/main/java/Foo.java", "src/main/java/com/x/Bar.java"]
        files, notes = _pit_files(tmp_path, ["Foo"], changed)
        assert (files, notes) == (["src/main/java/Foo.java"], [])

    def test_ambiguous_package_path_is_a_note(self, tmp_path: Path):
        changed = ["b/src/main/java/com/x/Foo.java", "a/src/main/java/com/x/Foo.java"]
        files, notes = _pit_files(tmp_path, ["com.x.Foo"], changed)
        assert files == ["com/x/Foo.java"]
        assert notes == [
            "not placed: 1 mutants of Foo.java match several changed files "
            "(a/src/main/java/com/x/Foo.java, b/src/main/java/com/x/Foo.java)"
        ]

    # Paths: pass 2, the basename among files pass 1 did not claim.

    def test_basename_fallback(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["com.x.Foo"], ["src/Foo.java"])
        assert (files, notes) == (["src/Foo.java"], [])

    def test_basename_fallback_to_a_file_at_the_repository_root(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["com.x.Foo"], ["Foo.java", "src/Bar.java"])
        assert (files, notes) == (["Foo.java"], [])

    def test_basename_must_be_the_whole_file_name(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["com.x.Foo"], ["src/XFoo.java", "src/Foo.java.orig"])
        assert (files, notes) == (["com/x/Foo.java"], [])

    def test_unplaced_mutant_without_a_match_stays_on_its_candidate(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["com.x.Foo"], ["src/main/java/com/x/Bar.java"])
        assert (files, notes) == (["com/x/Foo.java"], [])

    @pytest.mark.parametrize(
        "classes", [["com.x.Foo", "com.y.Foo"], ["com.y.Foo", "com.x.Foo"]], ids=["after", "before"]
    )
    def test_fallback_skips_a_file_claimed_by_package(self, tmp_path: Path, classes: list[str]):
        changed = ["src/main/java/com/x/Foo.java"]
        files, notes = _pit_files(tmp_path, classes, changed)
        placed = dict(zip(classes, files, strict=True))
        assert placed == {"com.x.Foo": changed[0], "com.y.Foo": "com/y/Foo.java"}
        assert notes == []

    @pytest.mark.parametrize(
        "classes", [["com.x.Foo", "com.z.Foo"], ["com.z.Foo", "com.x.Foo"]], ids=["after", "before"]
    )
    def test_fallback_uses_the_one_unclaimed_file(self, tmp_path: Path, classes: list[str]):
        files, notes = _pit_files(tmp_path, classes, ["a/com/x/Foo.java", "b/Foo.java"])
        placed = dict(zip(classes, files, strict=True))
        assert placed == {"com.x.Foo": "a/com/x/Foo.java", "com.z.Foo": "b/Foo.java"}
        assert notes == []

    def test_pass_two_places_a_class_pass_one_found_twice(self, tmp_path: Path):
        # x.Foo ends both changed paths; com.x.Foo claims the first, so b/x/Foo.java is left.
        changed = ["a/com/x/Foo.java", "b/x/Foo.java"]
        files, notes = _pit_files(tmp_path, ["x.Foo", "com.x.Foo"], changed)
        assert files == ["b/x/Foo.java", "a/com/x/Foo.java"]
        assert notes == []

    def test_ambiguous_basename_is_a_note(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["com.x.Foo"], ["a/Foo.java", "b/Foo.java"])
        assert files == ["com/x/Foo.java"]
        assert notes == [
            "not placed: 1 mutants of Foo.java "
            "match several changed files (a/Foo.java, b/Foo.java)"
        ]

    def test_note_keeps_the_package_matches_when_no_file_is_left_by_name(self, tmp_path: Path):
        # a.com.x.Foo and b.com.x.Foo claim their files; com.x.Foo matched both by
        # package and finds no unclaimed Foo.java, so the note names the package matches.
        changed = ["a/com/x/Foo.java", "b/com/x/Foo.java"]
        files, notes = _pit_files(tmp_path, ["a.com.x.Foo", "b.com.x.Foo", "com.x.Foo"], changed)
        assert files == ["a/com/x/Foo.java", "b/com/x/Foo.java", "com/x/Foo.java"]
        assert notes == [
            "not placed: 1 mutants of Foo.java "
            "match several changed files (a/com/x/Foo.java, b/com/x/Foo.java)"
        ]

    def test_note_lists_the_files_sorted(self, tmp_path: Path):
        _, notes = _pit_files(tmp_path, ["com.x.Foo"], ["c/Foo.java", "a/Foo.java", "b/Foo.java"])
        assert notes == [
            "not placed: 1 mutants of Foo.java match several changed files "
            "(a/Foo.java, b/Foo.java, c/Foo.java)"
        ]

    def test_note_counts_every_unplaced_mutant_of_the_file(self, tmp_path: Path):
        mutations = [
            _pit_mutation(line="1"),
            _pit_mutation("com.y.Bar", line="2", source_file="Bar.java"),
            _pit_mutation(line="3"),
            _pit_mutation(line="4", status="SURVIVED"),
        ]
        changed = ["a/Foo.java", "b/Foo.java", "src/com/y/Bar.java"]
        result = _parse_pit(tmp_path, mutations, changed)
        assert [m.file for m in result.mutants] == [
            "com/x/Foo.java",
            "src/com/y/Bar.java",
            "com/x/Foo.java",
            "com/x/Foo.java",
        ]
        assert result.notes == [
            "not placed: 3 mutants of Foo.java "
            "match several changed files (a/Foo.java, b/Foo.java)"
        ]

    def test_two_ambiguous_source_files_give_two_notes(self, tmp_path: Path):
        mutations = [
            _pit_mutation("com.x.Foo", line="1"),
            _pit_mutation("com.x.Bar", line="2", source_file="Bar.java"),
            _pit_mutation("com.x.Bar", line="3", source_file="Bar.java"),
        ]
        changed = ["a/Foo.java", "b/Foo.java", "a/Bar.java", "c/Bar.java"]
        result = _parse_pit(tmp_path, mutations, changed)
        assert [m.file for m in result.mutants] == [
            "com/x/Foo.java",
            "com/x/Bar.java",
            "com/x/Bar.java",
        ]
        assert sorted(result.notes) == [
            "not placed: 1 mutants of Foo.java "
            "match several changed files (a/Foo.java, b/Foo.java)",
            "not placed: 2 mutants of Bar.java "
            "match several changed files (a/Bar.java, c/Bar.java)",
        ]

    def test_ambiguous_note_reaches_the_report(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", _pit_xml(_pit_mutation()))
        (loaded,) = load_mutation_reports([report], ["a/Foo.java", "b/Foo.java"])
        assert loaded.notes == (
            "not placed: 1 mutants of Foo.java "
            "match several changed files (a/Foo.java, b/Foo.java)",
        )

    # Pass 2 never places a class on a file under a Java source root.

    @pytest.mark.parametrize(
        "changed",
        [
            "src/main/java/com/x/Foo.java",
            "a/src/main/java/com/x/Foo.java",
            "a/src/test/java/Foo.java",
            "a/src/integrationTest/java/com/x/Foo.java",
        ],
        ids=["repository-root", "module", "test-set-default-package", "custom-set"],
    )
    def test_fallback_skips_a_file_under_a_java_root(self, tmp_path: Path, changed: str):
        # One report per module: module b's com.y.Foo is unchanged, module a's
        # com.x.Foo changed. b's mutants must not land on a's file.
        files, notes = _pit_files(tmp_path, ["com.y.Foo"], [changed])
        assert (files, notes) == (["com/y/Foo.java"], [])

    @pytest.mark.parametrize(
        "changed",
        [
            "src/main/kotlin/Foo.java",
            "java/Foo.java",
            "srcs/main/java/Foo.java",
            "src/java/Foo.java",
        ],
        ids=["kotlin-root", "java-dir", "not-src", "no-set"],
    )
    def test_fallback_keeps_files_outside_a_java_root(self, tmp_path: Path, changed: str):
        files, notes = _pit_files(tmp_path, ["com.y.Foo"], [changed])
        assert (files, notes) == ([changed], [])

    def test_file_under_a_java_root_leaves_the_fallback_unambiguous(self, tmp_path: Path):
        changed = ["a/Foo.java", "b/src/main/java/com/x/Foo.java"]
        files, notes = _pit_files(tmp_path, ["com.y.Foo"], changed)
        assert (files, notes) == (["a/Foo.java"], [])

    def test_two_classes_on_one_file_by_name_is_a_note(self, tmp_path: Path):
        mutations = [
            _pit_mutation("com.p.Foo", line="1"),
            _pit_mutation("com.q.Foo", line="2"),
            _pit_mutation("com.p.Foo", line="3"),
        ]
        result = _parse_pit(tmp_path, mutations, ["src/Foo.java"])
        assert [m.file for m in result.mutants] == [
            "com/p/Foo.java",
            "com/q/Foo.java",
            "com/p/Foo.java",
        ]
        assert result.notes == [
            "not placed: 3 mutants of Foo.java "
            "match the same changed file as another class (src/Foo.java)"
        ]

    def test_three_classes_on_one_file_give_one_note(self, tmp_path: Path):
        files, notes = _pit_files(tmp_path, ["a.Foo", "b.Foo", "c.Foo"], ["src/Foo.java"])
        assert files == ["a/Foo.java", "b/Foo.java", "c/Foo.java"]
        assert notes == [
            "not placed: 3 mutants of Foo.java "
            "match the same changed file as another class (src/Foo.java)"
        ]

    def test_class_alone_on_its_file_by_name_is_placed_beside_a_shared_one(self, tmp_path: Path):
        mutations = [
            _pit_mutation("com.p.Foo", line="1"),
            _pit_mutation("com.q.Foo", line="2"),
            _pit_mutation("com.p.Bar", line="3", source_file="Bar.java"),
        ]
        result = _parse_pit(tmp_path, mutations, ["src/Foo.java", "src/Bar.java"])
        assert [m.file for m in result.mutants] == [
            "com/p/Foo.java",
            "com/q/Foo.java",
            "src/Bar.java",
        ]
        assert result.notes == [
            "not placed: 2 mutants of Foo.java "
            "match the same changed file as another class (src/Foo.java)"
        ]

    def test_shared_file_replaces_the_package_note(self, tmp_path: Path):
        # x.Foo ends both a/com/x/Foo.java and b/com/x/Foo.java; both are claimed,
        # but pass 2 finds the one unclaimed c/Foo.java, which y.Foo also picks.
        changed = ["a/com/x/Foo.java", "b/com/x/Foo.java", "c/Foo.java"]
        classes = ["a.com.x.Foo", "b.com.x.Foo", "x.Foo", "y.Foo"]
        files, notes = _pit_files(tmp_path, classes, changed)
        assert files == ["a/com/x/Foo.java", "b/com/x/Foo.java", "x/Foo.java", "y/Foo.java"]
        assert notes == [
            "not placed: 2 mutants of Foo.java "
            "match the same changed file as another class (c/Foo.java)"
        ]

    def test_report_of_another_module_stays_off_a_changed_file(self, tmp_path: Path):
        changed = "a/src/main/java/com/x/Foo.java"
        a = _write_text(tmp_path, "a.xml", _pit_xml(_pit_mutation("com.x.Foo", line="5")))
        b = _write_text(tmp_path, "b.xml", _pit_xml(_pit_mutation("com.y.Foo", line="5")))
        reports = load_mutation_reports([a, b], [changed])
        assert [[m.file for m in r.mutants] for r in reports] == [[changed], ["com/y/Foo.java"]]

    # Broken or wrong files.

    def test_html_report_is_an_error(self, tmp_path: Path):
        # PIT's index.html: a doctype, then tags XML cannot parse.
        page = "<!DOCTYPE html>\n<html>\n<head>\n<meta charset='utf-8'>\n<link rel='stylesheet'>"
        report = _write_text(tmp_path, "index.html", page)
        assert _load_error(report) == (
            f"{report}: an HTML report; for PIT, add XML to outputFormats and point "
            "mutation-report at mutations.xml"
        )

    @pytest.mark.parametrize(
        "page",
        [
            "<html><body></body></html>",
            "<HTML lang='en'><body></body></HTML>",
            "<!doctype html><html></html>",
            "<!DOCTYPE HTML>\n<html>",
            "\n  \t<!DOCTYPE html>\n<html>",
            "\ufeff<!DOCTYPE html>\n<html>",
        ],
        ids=["html", "upper", "lower-doctype", "upper-doctype", "whitespace", "bom"],
    )
    def test_html_head_in_any_case_is_an_html_error(self, tmp_path: Path, page: str):
        report = _write_text(tmp_path, "index.html", page)
        with pytest.raises(MutationReportError, match="add XML to outputFormats"):
            mutation_normalizer.parse_pit(report, [])
        assert "add XML to outputFormats" in _load_error(report)

    def test_other_xml_root_is_an_error(self, tmp_path: Path):
        report = _write_text(
            tmp_path, "coverage.xml", '<coverage line-rate="1"><packages/></coverage>'
        )
        assert _load_error(report) == f"{report}: not a PIT mutations.xml (root <coverage>)"

    def test_other_root_holding_mutations_is_an_error(self, tmp_path: Path):
        text = f"<report>{_pit_mutation()}</report>"
        report = _write_text(tmp_path, "report.xml", text)
        with pytest.raises(
            MutationReportError, match=re.escape("not a PIT mutations.xml (root <report>)")
        ):
            mutation_normalizer.parse_pit(report, [])

    def test_malformed_xml_is_an_error(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", "<mutations><mutation status='KILLED'>")
        message = _load_error(report)
        assert message.startswith(f"{report}: cannot read an XML mutation report (")
        assert message.endswith(")")
        assert message.count(report) == 1

    def test_report_cut_after_good_mutations_is_an_error(self, tmp_path: Path):
        text = _pit_xml(_pit_mutation(line="1"), _pit_mutation(line="2"))
        report = _write_text(tmp_path, "mutations.xml", text[: text.index("</mutations>")])
        with pytest.raises(MutationReportError, match="cannot read an XML mutation report"):
            mutation_normalizer.parse_pit(report, [])

    # Several modules.

    def test_one_report_per_module(self, tmp_path: Path):
        for module, fixture in (("billing", PIT_MULTI_MODULE), ("sampler", PIT_REAL)):
            target = tmp_path / module / "target" / "pit-reports"
            target.mkdir(parents=True)
            shutil.copy(fixture, target / "mutations.xml")
        pattern = str(tmp_path / "**" / "target" / "pit-reports" / "mutations.xml")
        reports = load_mutation_reports([pattern], [BILLING_ORDER, SHIPPING_ORDER, SAMPLER])
        assert [r.path for r in reports] == [
            str(tmp_path / "billing" / "target" / "pit-reports" / "mutations.xml"),
            str(tmp_path / "sampler" / "target" / "pit-reports" / "mutations.xml"),
        ]
        assert [Counter(m.file for m in r.mutants) for r in reports] == [
            Counter({BILLING_ORDER: 6, SHIPPING_ORDER: 4}),
            Counter({SAMPLER: 2}),
        ]


class TestReportSniffing:
    """A report starting with "<" (after a BOM and whitespace) is PIT XML, else JSON."""

    def test_bom_before_the_xml_declaration_is_read_as_pit(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", "\ufeff" + _pit_xml(_pit_mutation()))
        (loaded,) = load_mutation_reports([report])
        assert [m.mutator for m in loaded.mutants] == ["MathMutator"]

    @pytest.mark.parametrize(
        "lead", ["\n", "  \t\r\n ", "\ufeff\n  "], ids=["newline", "mixed", "bom"]
    )
    def test_whitespace_before_the_root_is_read_as_pit(self, tmp_path: Path, lead: str):
        text = f"{lead}<mutations>{_pit_mutation()}</mutations>"
        report = _write_text(tmp_path, "mutations.xml", text)
        (loaded,) = load_mutation_reports([report])
        assert [m.key for m in loaded.mutants] == ["run()V:4"]

    def test_json_with_leading_whitespace_is_still_json(self, tmp_path: Path):
        text = "\n \t\r\n" + json.dumps(_with_statuses("Killed", "Survived"))
        report = _write_text(tmp_path, "report.json", text)
        (loaded,) = load_mutation_reports([report])
        assert [m.status for m in loaded.mutants] == [MutantStatus.KILLED, MutantStatus.SURVIVED]

    def test_xml_content_is_read_as_pit_whatever_the_extension(self, tmp_path: Path):
        report = _write_text(tmp_path, "report.json", _pit_xml(_pit_mutation()))
        (loaded,) = load_mutation_reports([report])
        assert [m.status for m in loaded.mutants] == [MutantStatus.KILLED]

    def test_json_content_is_read_as_json_whatever_the_extension(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", json.dumps(_with_statuses("Survived")))
        (loaded,) = load_mutation_reports([report])
        assert [m.status for m in loaded.mutants] == [MutantStatus.SURVIVED]

    def test_root_starting_inside_the_first_1024_bytes_is_read_as_pit(self, tmp_path: Path):
        text = " " * 1023 + f"<mutations>{_pit_mutation()}</mutations>"
        report = _write_text(tmp_path, "mutations.xml", text)
        (loaded,) = load_mutation_reports([report])
        assert len(loaded.mutants) == 1

    def test_root_after_1024_bytes_of_whitespace_is_not_sniffed_as_xml(self, tmp_path: Path):
        text = " " * 1024 + f"<mutations>{_pit_mutation()}</mutations>"
        report = _write_text(tmp_path, "mutations.xml", text)
        assert "cannot read a JSON mutation report" in _load_error(report)

    def test_changed_files_reach_the_pit_reader(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", _pit_xml(_pit_mutation()))
        (loaded,) = load_mutation_reports([report], ["svc/src/main/java/com/x/Foo.java"])
        assert [m.file for m in loaded.mutants] == ["svc/src/main/java/com/x/Foo.java"]


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file permissions")
class TestUnreadableReport:
    """A report the job cannot open fails with the reason, whatever its format."""

    def test_unreadable_pit_report_cannot_be_read(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", _pit_xml(_pit_mutation()))
        os.chmod(report, 0)
        try:
            with pytest.raises(
                MutationReportError, match=r"^cannot read an XML mutation report \(.*Permission"
            ):
                mutation_normalizer.parse_pit(report, [])
        finally:
            os.chmod(report, 0o600)

    def test_unreadable_report_fails_in_the_loader(self, tmp_path: Path):
        report = _write_text(tmp_path, "mutations.xml", _pit_xml(_pit_mutation()))
        os.chmod(report, 0)
        try:
            message = _load_error(report)
        finally:
            os.chmod(report, 0o600)
        assert message.startswith(f"{report}: cannot read the report (")
        assert "Permission denied" in message


class TestPitDetails:
    """PIT corner cases: a missing status, an empty index, a declared encoding."""

    def test_nine_digit_line_is_read(self, tmp_path: Path):
        result = _parse_pit(tmp_path, [_pit_mutation(line="999999999")])
        assert [m.line for m in result.mutants] == [999999999]

    @pytest.mark.parametrize("line", ["1000000000", "9" * 5000], ids=["ten-digits", "huge"])
    def test_line_over_nine_digits_is_an_error(self, tmp_path: Path, line: str):
        with pytest.raises(MutationReportError, match=f"^{MISSING_FIELDS}$"):
            _parse_pit(tmp_path, [_pit_mutation(line=line)])

    def test_huge_integer_in_a_json_report_is_an_error(self, tmp_path: Path):
        report = _write_text(tmp_path, "report.json", '{"schemaVersion": ' + "9" * 5000 + "}")
        message = _load_error(report)
        assert message.startswith(f"{report}: cannot read a JSON mutation report (")

    def test_unknown_json_names_every_format(self, tmp_path: Path):
        report = _write_text(tmp_path, "report.json", '{"a": 1}')
        assert _load_error(report) == (
            f"{report}: not a mutation testing report schema, Infection JSON or PIT "
            "mutations.xml report"
        )

    def test_mutation_without_status_is_an_error(self, tmp_path: Path):
        mutation = _pit_mutation().replace(" status='KILLED'", "")
        with pytest.raises(MutationReportError, match=r"^a <mutation> has no status$"):
            _parse_pit(tmp_path, [mutation])

    def test_empty_index_is_empty_text_in_the_key(self, tmp_path: Path):
        indexes = "<indexes><index/><index>7</index></indexes>"
        result = _parse_pit(tmp_path, [_pit_mutation(indexes=indexes)])
        assert [m.key for m in result.mutants] == ["run()V:,7"]

    def test_declared_latin1_encoding_is_honoured(self, tmp_path: Path):
        text = _pit_xml(_pit_mutation(description="Replaced \u00e9 with x")).replace(
            'encoding="UTF-8"', 'encoding="ISO-8859-1"'
        )
        report = tmp_path / "mutations.xml"
        report.write_bytes(text.encode("latin-1"))
        result = mutation_normalizer.parse_pit(str(report), [])
        assert [m.diff for m in result.mutants] == ["Replaced \u00e9 with x"]


# mutmut 3.10.0: one .meta per source file under mutants/ (see fixtures/mutation/SOURCES.md).

REPO_ROOT = Path(__file__).resolve().parent.parent
MUTMUT_DIR = FIXTURES / "mutmut"
MUTMUT_META = MUTMUT_DIR / "mutants" / "src" / "calc.py.meta"

# `mutmut results --all true` after the fixture's run.
MUTMUT_RESULTS = """\
calc.x_clamp__mutmut_1: survived
calc.x_clamp__mutmut_2: survived
calc.x_discount__mutmut_1: survived
calc.x_discount__mutmut_2: survived
calc.x_discount__mutmut_3: killed
calc.x_discount__mutmut_4: killed
calc.x_discount__mutmut_5: killed
calc.x_discount__mutmut_6: killed
"""
# The line each mutant changes, as `mutmut show <key>` printed it.
MUTMUT_LINES = {
    "calc.x_clamp__mutmut_1": 2,
    "calc.x_clamp__mutmut_2": 4,
    "calc.x_discount__mutmut_1": 10,
    "calc.x_discount__mutmut_2": 10,
    "calc.x_discount__mutmut_3": 12,
    "calc.x_discount__mutmut_4": 12,
    "calc.x_discount__mutmut_5": 12,
    "calc.x_discount__mutmut_6": 12,
}

MUTMUT_EXIT_CODES = [
    (1, MutantStatus.KILLED),
    (3, MutantStatus.KILLED),
    (0, MutantStatus.SURVIVED),
    (36, MutantStatus.TIMEOUT),
    (24, MutantStatus.TIMEOUT),
    (-24, MutantStatus.TIMEOUT),
    (152, MutantStatus.TIMEOUT),
    (255, MutantStatus.TIMEOUT),
    (33, MutantStatus.NO_COVERAGE),
    (5, MutantStatus.NO_COVERAGE),
    (37, MutantStatus.COMPILE_ERROR),
    (34, MutantStatus.IGNORED),
    (2, MutantStatus.PENDING),
    (None, MutantStatus.PENDING),
    (-11, MutantStatus.RUNTIME_ERROR),
    (-9, MutantStatus.RUNTIME_ERROR),
    (35, MutantStatus.RUNTIME_ERROR),
    (99, MutantStatus.RUNTIME_ERROR),
    # Neighbors of the listed codes: any other integer is a RuntimeError.
    *[
        (code, MutantStatus.RUNTIME_ERROR)
        for code in (-25, -23, -1, 4, 6, 23, 25, 32, 38, 151, 153, 254, 256, 2**64)
    ],
]

NO_MUTMUT_META = "a directory with no mutmut .meta files"
OUTSIDE_MUTANTS = "a .meta file outside a mutants/ directory"


def _span(line: object) -> list[object]:
    """A source span as mutmut writes it: start line, start column, end line, end column."""
    return [line, 4, line, 9]


def _meta(codes: dict[str, Any], spans: dict[str, Any] | None = None) -> dict[str, Any]:
    """A .meta as mutmut 3.10.0 writes it; without spans, every mutant is on line 1."""
    return {
        "exit_code_by_key": codes,
        "hash_by_function_name": {},
        "type_check_error_by_key": {},
        "durations_by_key": {},
        "estimated_durations_by_key": {},
        "source_span_by_key": {key: _span(1) for key in codes} if spans is None else spans,
        "removed_span_by_key": {},
    }


def _write_meta(path: Path, data: object) -> str:
    """Write a .meta: bytes or str as is, anything else as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    elif isinstance(data, str):
        path.write_bytes(data.encode("utf-8"))
    else:
        path.write_text(json.dumps(data))
    return str(path)


def _parse_meta(rel: str, data: object) -> mutation_normalizer.ParseResult:
    """parse_mutmut() over one .meta written at rel, relative to the current directory."""
    _write_meta(Path(rel), data)
    return mutation_normalizer.parse_mutmut([rel])


def _mutmut_error(meta_files: list[str]) -> str:
    with pytest.raises(MutationReportError) as exc:
        mutation_normalizer.parse_mutmut(meta_files)
    return str(exc.value)


def _one_mutant(data: dict[str, Any]) -> Mutant:
    (mutant,) = _parse_meta("mutants/src/x.py.meta", data).mutants
    return mutant


@pytest.fixture
def in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the test from tmp_path, so relative .meta paths stay short."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


class TestMutmut:
    """mutmut .meta files: statuses, lines, paths and the report a pattern gives."""

    def test_real_run(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.chdir(REPO_ROOT)
        status = {"survived": MutantStatus.SURVIVED, "killed": MutantStatus.KILLED}
        expected = [
            Mutant(
                file="tests/fixtures/mutation/mutmut/src/calc.py",
                line=MUTMUT_LINES[key],
                mutator="mutmut",
                status=status[word],
                diff=f"mutmut show {key}",
                key=key,
            )
            for key, word in (row.split(": ") for row in MUTMUT_RESULTS.splitlines())
        ]
        changed = ["tests/fixtures/mutation/mutmut/src/calc.py"]
        (report,) = load_mutation_reports(["tests/fixtures/mutation/mutmut"], changed)
        assert report == MutationReport("tests/fixtures/mutation/mutmut", expected, ())

    def test_parse_mutmut_returns_a_parse_result(self):
        result = mutation_normalizer.parse_mutmut([str(MUTMUT_META)])
        assert type(result) is mutation_normalizer.ParseResult
        assert len(result.mutants) == 8
        assert result.notes == []

    @pytest.mark.parametrize(
        ("code", "status"), MUTMUT_EXIT_CODES, ids=[str(code) for code, _ in MUTMUT_EXIT_CODES]
    )
    def test_exit_code_map(self, in_tmp: Path, code: int | None, status: MutantStatus):
        assert _one_mutant(_meta({"k": code})).status == status

    @pytest.mark.parametrize(
        ("code", "shown"),
        [("1", '"1"'), (True, "true"), (False, "false"), (1.0, "1.0"), ([1], "[1]")],
        ids=["string", "true", "false", "float", "list"],
    )
    def test_non_integer_exit_code_is_an_error(self, in_tmp: Path, code: object, shown: str):
        _write_meta(Path("mutants/x.py.meta"), _meta({"ok": 1, "bad": code}))
        assert _mutmut_error(["mutants/x.py.meta"]) == (
            f"mutants/x.py.meta: mutant bad has exit code {shown}, not an integer"
        )

    def test_directory_and_glob_give_one_report_each(self, tmp_path: Path):
        for name in ("b", "a"):
            _write_meta(tmp_path / "mutants" / "src" / f"{name}.py.meta", _meta({name: 0}))
        directory = str(tmp_path / "mutants")
        pattern = str(tmp_path / "mutants" / "**" / "*.meta")
        for configured in (directory, pattern):
            reports = load_mutation_reports([configured])
            assert [(r.path, len(r.mutants)) for r in reports] == [(configured, 2)]

    def test_monorepo_path(self, in_tmp: Path):
        # The prefix is made absolute, so normalize_mutant_paths finds the git path.
        mutant = _parse_meta("packages/api/mutants/src/x.py.meta", _meta({"k": 0})).mutants[0]
        assert mutant.file == os.path.abspath("packages/api/src/x.py")

    @pytest.mark.parametrize(
        "rel",
        [
            "src/x.py.meta",
            "mymutants/src/x.py.meta",
            "src/mutants.py.meta",
            "mutants_old/x.py.meta",
        ],
        ids=["no-mutants", "mymutants", "mutants-file", "mutants-prefix"],
    )
    def test_meta_outside_mutants_is_an_error(self, in_tmp: Path, rel: str):
        _write_meta(Path(rel), _meta({"k": 0}))
        assert _mutmut_error([rel]) == f"{rel}: {OUTSIDE_MUTANTS}"

    def test_old_mutmut_is_an_error(self, in_tmp: Path):
        data = _meta({"k": 0})
        del data["source_span_by_key"]
        _write_meta(Path("mutants/x.py.meta"), data)
        assert _mutmut_error(["mutants/x.py.meta"]) == (
            "mutants/x.py.meta: no source_span_by_key; mutmut >= 3.9.0 is required"
        )

    def test_key_without_span_is_a_note(self, in_tmp: Path):
        result = _parse_meta(
            "mutants/x.py.meta", _meta({"a.x_f__mutmut_1": 0, "kept": 1}, {"kept": _span(3)})
        )
        assert [(m.key, m.line) for m in result.mutants] == [("kept", 3)]
        assert result.notes == ["not placed: 1 mutants without a source line (a.x_f__mutmut_1)"]

    def test_keys_without_span_in_several_files_give_one_sorted_note(self, in_tmp: Path):
        _write_meta(Path("mutants/b.py.meta"), _meta({"b.k": 0}, {}))
        _write_meta(Path("mutants/a.py.meta"), _meta({"a.k": 0, "a.j": 0}, {}))
        result = mutation_normalizer.parse_mutmut(["mutants/b.py.meta", "mutants/a.py.meta"])
        assert result == mutation_normalizer.ParseResult(
            [], ["not placed: 3 mutants without a source line (a.j, a.k, b.k)"]
        )

    @pytest.mark.parametrize(
        "span",
        [[], [0, 4, 0, 9], _span("2"), _span(True), _span(2.0), None, "2", {"line": 2}],
        ids=["empty", "zero", "string-line", "bool-line", "float-line", "null", "string", "object"],
    )
    def test_span_without_a_valid_line_is_a_note(self, in_tmp: Path, span: object):
        result = _parse_meta("mutants/x.py.meta", _meta({"k": 0}, {"k": span}))
        assert result == mutation_normalizer.ParseResult(
            [], ["not placed: 1 mutants without a source line (k)"]
        )

    def test_line_is_the_first_number_of_the_span(self, in_tmp: Path):
        assert _one_mutant(_meta({"k": 0}, {"k": [7, 0, 9, 3]})).line == 7

    @pytest.mark.parametrize(
        "data",
        [b"", {}, {"exit_code_by_key": {}}, {"exit_code_by_key": None}, _meta({})],
        ids=["zero-bytes", "no-codes", "empty-codes-no-spans", "null-codes", "empty-codes"],
    )
    def test_empty_meta_is_skipped(self, in_tmp: Path, data: object):
        assert _parse_meta("mutants/x.py.meta", data) == mutation_normalizer.ParseResult([], [])

    def test_empty_meta_next_to_a_full_one_keeps_the_full_one(self, in_tmp: Path):
        _write_meta(Path("mutants/a.py.meta"), b"")
        _write_meta(Path("mutants/b.py.meta"), _meta({"k": 0}))
        result = mutation_normalizer.parse_mutmut(["mutants/a.py.meta", "mutants/b.py.meta"])
        assert [(m.file, m.key) for m in result.mutants] == [("b.py", "k")]

    @pytest.mark.parametrize(
        "extra", [[], ["calc.py", "mutmut-stats.json"]], ids=["empty", "other-files"]
    )
    def test_directory_without_meta_is_an_error(self, tmp_path: Path, extra: list[str]):
        directory = tmp_path / "mutants"
        directory.mkdir()
        for name in extra:
            (directory / name).write_text("{}")
        assert _load_error(str(directory)) == f"{directory}: {NO_MUTMUT_META}"

    def test_broken_meta_names_the_file(self, tmp_path: Path):
        _write_meta(tmp_path / "mutants" / "a.py.meta", _meta({"k": 0}))
        broken = _write_meta(tmp_path / "mutants" / "src" / "b.py.meta", "{not json")
        message = _load_error(str(tmp_path / "mutants"))
        assert re.fullmatch(
            rf"{re.escape(broken)}: cannot read a mutmut \.meta file \(.+\)", message
        )

    def test_mutator_diff_and_key(self, in_tmp: Path):
        mutant = _one_mutant(_meta({"calc.x_f__mutmut_3": 0}, {"calc.x_f__mutmut_3": _span(5)}))
        assert mutant == Mutant(
            file="src/x.py",
            line=5,
            mutator="mutmut",
            status=MutantStatus.SURVIVED,
            diff="mutmut show calc.x_f__mutmut_3",
            key="calc.x_f__mutmut_3",
        )

    def test_mutants_keep_the_key_order_of_the_file(self, in_tmp: Path):
        result = _parse_meta("mutants/x.py.meta", _meta({"z": 0, "a": 1, "m": None}))
        assert [m.key for m in result.mutants] == ["z", "a", "m"]


class TestMutmutNoteLength:
    """The "not placed" note stays one short line however many keys it has."""

    @pytest.mark.parametrize(
        ("count", "tail"), [(10, ""), (11, " and 1 more"), (5000, " and 4990 more")]
    )
    def test_note_names_ten_keys_at_most(self, in_tmp: Path, count: int, tail: str):
        keys = [f"k{i:04}" for i in range(count)]
        data = _meta(dict.fromkeys(keys, 0))
        data["source_span_by_key"] = {}
        result = _parse_meta("mutants/x.py.meta", data)
        shown = ", ".join(keys[:10])
        assert result.notes == [
            f"not placed: {count} mutants without a source line ({shown}{tail})"
        ]


class TestMutmutPaths:
    """The mutant's file is the .meta path without its mutants/ component and .meta."""

    @pytest.mark.parametrize(
        ("rel", "file"),
        [
            ("mutants/src/calc.py.meta", "src/calc.py"),
            ("mutants/x.py.meta", "x.py"),
            ("mutants/a/mutants/x.py.meta", "a/mutants/x.py"),
            ("mutants/src/mutants.py.meta", "src/mutants.py"),
            # A prefix is made absolute, so normalize_mutant_paths can strip it.
            ("mymutants/mutants/x.py.meta", "{cwd}/mymutants/x.py"),
            ("mutants/src/x.meta.py.meta", "src/x.meta.py"),
        ],
        ids=["plain", "top", "mutants-twice", "mutants-file", "mymutants-before", "meta-inside"],
    )
    def test_file_from_the_meta_path(self, in_tmp: Path, rel: str, file: str):
        expected = file.format(cwd=os.getcwd())
        assert _parse_meta(rel, _meta({"k": 0})).mutants[0].file == expected

    @pytest.mark.skipif(os.name != "posix", reason="a backslash is a file name character on posix")
    def test_windows_backslash_path(self, in_tmp: Path):
        rel = "packages\\api\\mutants\\src\\x.py.meta"
        file = _parse_meta(rel, _meta({"k": 0})).mutants[0].file
        assert file == os.path.abspath("packages/api/src/x.py")

    @pytest.mark.skipif(os.name != "posix", reason="a backslash is a file name character on posix")
    def test_windows_absolute_path_matches_the_git_path(self, in_tmp: Path):
        meta = _write_meta(Path("C:\\a\\repo\\mutants\\src\\x.py.meta"), _meta({"k": 0}))
        (report,) = load_mutation_reports([meta], ["src/x.py"])
        assert [m.file for m in report.mutants] == ["src/x.py"]

    def test_absolute_glob_keeps_the_absolute_path(self, tmp_path: Path):
        _write_meta(tmp_path / "mutants" / "src" / "x.py.meta", _meta({"k": 0}))
        (report,) = load_mutation_reports([str(tmp_path / "mutants" / "**" / "*.meta")])
        assert [m.file for m in report.mutants] == [str(tmp_path / "src" / "x.py")]

    def test_absolute_pattern_matches_the_git_path(self, tmp_path: Path):
        _write_meta(tmp_path / "mutants" / "src" / "x.py.meta", _meta({"k": 0}))
        (report,) = load_mutation_reports([str(tmp_path / "mutants")], ["README.md", "src/x.py"])
        assert [m.file for m in report.mutants] == ["src/x.py"]

    def test_dot_slash_pattern_gives_a_git_path(self, in_tmp: Path):
        _write_meta(Path("mutants/src/x.py.meta"), _meta({"k": 0}))
        (report,) = load_mutation_reports(["./mutants"])
        assert report.path == "./mutants"
        assert [m.file for m in report.mutants] == ["src/x.py"]

    def test_meta_whose_source_is_gone_is_still_read(self, in_tmp: Path):
        # A stale cache: no src/gone.py exists, and nothing checks for it.
        result = _parse_meta("mutants/src/gone.py.meta", _meta({"k": 0}))
        assert [m.file for m in result.mutants] == ["src/gone.py"]

    def test_error_names_the_meta_as_given(self, in_tmp: Path):
        rel = "mutants\\x.py.meta"
        _write_meta(Path(rel), "[]")
        assert _mutmut_error([rel]) == f"{rel}: not a JSON object"


class TestMutmutLoader:
    """How patterns become mutmut reports: grouping, order and deduplication."""

    def test_directory_report_is_sorted(self, tmp_path: Path):
        for rel in ("b.py.meta", "a/z.py.meta", "a.py.meta"):
            _write_meta(tmp_path / "mutants" / rel, _meta({rel: 0}))
        (report,) = load_mutation_reports([str(tmp_path / "mutants")])
        assert [m.key for m in report.mutants] == ["a.py.meta", "a/z.py.meta", "b.py.meta"]

    def test_glob_report_is_sorted(self, tmp_path: Path):
        for name in ("c", "a", "b"):
            _write_meta(tmp_path / "mutants" / f"{name}.py.meta", _meta({name: 0}))
        (report,) = load_mutation_reports([str(tmp_path / "mutants" / "*.meta")])
        assert [m.key for m in report.mutants] == ["a", "b", "c"]

    def test_directory_reads_only_meta_files(self, tmp_path: Path):
        # mutmut keeps mutated copies of the sources and its stats next to the .meta files.
        directory = tmp_path / "mutants"
        _write_meta(directory / "src" / "calc.py.meta", _meta({"k": 0}))
        (directory / "src" / "calc.py").write_text("def f():\n    return 1\n")
        (directory / "mutmut-stats.json").write_text('{"schemaVersion": "1", "files": {}}')
        (directory / "pyproject.toml").write_text("[tool.mutmut]\n")
        reports = load_mutation_reports([str(directory)])
        assert [(r.path, [m.key for m in r.mutants]) for r in reports] == [(str(directory), ["k"])]

    def test_directory_reads_meta_files_at_any_depth(self, tmp_path: Path):
        for rel in ("top.py.meta", "a/b/c/deep.py.meta"):
            _write_meta(tmp_path / "mutants" / rel, _meta({rel: 0}))
        (report,) = load_mutation_reports([str(tmp_path / "mutants")])
        assert sorted(m.key for m in report.mutants) == ["a/b/c/deep.py.meta", "top.py.meta"]

    def test_directory_above_mutants_is_read(self, tmp_path: Path):
        _write_meta(tmp_path / "repo" / "mutants" / "src" / "x.py.meta", _meta({"k": 0}))
        (report,) = load_mutation_reports([str(tmp_path / "repo")], ["src/x.py"])
        assert (report.path, [m.file for m in report.mutants]) == (
            str(tmp_path / "repo"),
            ["src/x.py"],
        )

    def test_single_meta_file_is_one_report(self, tmp_path: Path):
        meta = _write_meta(tmp_path / "mutants" / "src" / "x.py.meta", _meta({"k": 0}))
        (report,) = load_mutation_reports([meta], ["src/x.py"])
        assert (report.path, [m.file for m in report.mutants]) == (meta, ["src/x.py"])

    def test_monorepo_glob_gives_one_report(self, tmp_path: Path):
        for package in ("web", "api"):
            meta = tmp_path / "packages" / package / "mutants" / "src" / "x.py.meta"
            _write_meta(meta, _meta({package: 0}))
        pattern = str(tmp_path / "packages" / "*" / "mutants" / "**" / "*.meta")
        changed = ["packages/api/src/x.py", "packages/web/src/x.py"]
        (report,) = load_mutation_reports([pattern], changed)
        assert report.path == pattern
        assert [(m.key, m.file) for m in report.mutants] == [
            ("api", "packages/api/src/x.py"),
            ("web", "packages/web/src/x.py"),
        ]

    def test_glob_of_meta_and_other_reports(self, tmp_path: Path):
        _write_meta(tmp_path / "out" / "mutants" / "x.py.meta", _meta({"k": 0}))
        stryker = tmp_path / "out" / "stryker.json"
        shutil.copy(STRYKER_FIXTURE, stryker)
        pattern = str(tmp_path / "out" / "**" / "*.*")
        reports = {r.path: r for r in load_mutation_reports([pattern])}
        assert set(reports) == {pattern, str(stryker)}
        assert [m.key for m in reports[pattern].mutants] == ["k"]
        assert reports[str(stryker)].mutants == parse_stryker(_load_json(STRYKER_FIXTURE)).mutants

    def test_mutmut_content_without_the_meta_suffix_is_not_mutmut(self, tmp_path: Path):
        report = _write_meta(tmp_path / "mutants" / "x.py.json", _meta({"k": 0}))
        assert _load_error(report) == (
            f"{report}: not a mutation testing report schema, Infection JSON or PIT "
            "mutations.xml report"
        )

    @pytest.mark.parametrize("second", ["glob", "file"])
    def test_meta_reached_by_two_patterns_counts_once(self, tmp_path: Path, second: str):
        meta = _write_meta(tmp_path / "mutants" / "src" / "x.py.meta", _meta({"k": 0}))
        other = str(tmp_path / "mutants" / "**" / "*.meta") if second == "glob" else meta
        assert [m.key for m in _load([str(tmp_path / "mutants"), other])] == ["k"]

    def test_meta_reached_twice_inside_one_directory_counts_once(self, tmp_path: Path):
        meta = _write_meta(tmp_path / "mutants" / "src" / "calc.py.meta", _meta({"k": 0}))
        (tmp_path / "mutants" / "src" / "link.py.meta").symlink_to(meta)
        (report,) = load_mutation_reports([str(tmp_path / "mutants")])
        assert [(m.file, m.key) for m in report.mutants] == [
            (str(tmp_path / "src" / "calc.py"), "k")
        ]

    def test_thousands_of_meta_files_give_one_report(self, tmp_path: Path):
        # A large project, none of its files changed by the PR.
        directory = tmp_path / "mutants"
        for i in range(2000):
            _write_meta(directory / "pkg" / f"m{i:04}.py.meta", _meta({f"pkg.m{i}": 0}))
        _write_meta(directory / "pkg" / "empty.py.meta", b"")
        reports = load_mutation_reports([str(directory)], ["src/changed.py"])
        assert [(r.path, len(r.mutants), r.notes) for r in reports] == [(str(directory), 2000, ())]


    @pytest.mark.parametrize(
        "pattern",
        [
            "mutmut-unit/mutants",
            "mutmut-unit/mutants/",
            "mutmut-unit",
            "mutmut-unit/mutants/**/*.meta",
        ],
        ids=["directory", "trailing-slash", "above", "glob"],
    )
    def test_relative_artifact_folder_matches_the_git_path(self, in_tmp: Path, pattern: str):
        # download-artifact puts each of several artifacts in a folder of its own.
        _write_meta(Path("mutmut-unit/mutants/src/calc.py.meta"), _meta({"k": 0}))
        (report,) = load_mutation_reports([pattern], ["src/calc.py"])
        assert [m.file for m in report.mutants] == ["src/calc.py"]

    @pytest.mark.parametrize(
        "pattern", ["build/mut", "build/mut/", "./build/mut", "{tmp}/build/mut"]
    )
    def test_renamed_mutants_dir_is_read_from_the_pattern(self, in_tmp: Path, pattern: str):
        # [tool.mutmut] mutants_dir = "build/mut"
        _write_meta(Path("build/mut/src/a.py.meta"), _meta({"k": 0}))
        configured = pattern.format(tmp=os.getcwd())
        (report,) = load_mutation_reports([configured], ["src/a.py"])
        assert (report.path, [m.file for m in report.mutants]) == (configured, ["src/a.py"])

    def test_renamed_mutants_dir_without_changed_files_keeps_an_absolute_path(self, in_tmp: Path):
        _write_meta(Path("build/mut/src/a.py.meta"), _meta({"k": 0}))
        (report,) = load_mutation_reports(["build/mut"])
        assert [m.file for m in report.mutants] == [os.path.abspath("build/src/a.py")]

    def test_tree_two_levels_below_the_pattern(self, in_tmp: Path):
        _write_meta(Path("ws/pkg/mutants/src/a.py.meta"), _meta({"k": 0}))
        (report,) = load_mutation_reports(["ws"], ["pkg/src/a.py"])
        assert [m.file for m in report.mutants] == ["pkg/src/a.py"]

    def test_meta_right_under_mutants_below_the_pattern(self, in_tmp: Path):
        _write_meta(Path("repo/mutants/x.py.meta"), _meta({"k": 0}))
        (report,) = load_mutation_reports(["repo"], ["x.py"])
        assert [m.file for m in report.mutants] == ["x.py"]

    @pytest.mark.skipif(os.name != "posix", reason="a backslash is a file name character on posix")
    def test_windows_separators_in_a_directory_pattern(self, in_tmp: Path):
        # os.walk on Windows joins with backslashes; a posix name with them stands in.
        directory = "pkg\\api\\mutants"
        _write_meta(Path(directory) / "src" / "x.py.meta", _meta({"k": 0}))
        (report,) = load_mutation_reports([directory])
        assert [m.file for m in report.mutants] == [os.path.abspath("pkg/api/src/x.py")]

    def test_mutants_package_under_the_mutants_directory(self, in_tmp: Path):
        # A source package named mutants: the pattern is the tree, not the package.
        _write_meta(Path("mutants/src/mutants/x.py.meta"), _meta({"k": 0}))
        (report,) = load_mutation_reports(["mutants"])
        assert [m.file for m in report.mutants] == ["src/mutants/x.py"]

    def test_directory_skips_meta_files_mutmut_did_not_write(self, tmp_path: Path):
        # mutmut copies every source file into mutants/, a data file named x.meta too.
        directory = tmp_path / "mutants"
        _write_meta(directory / "src" / "calc.py.meta", _meta({"k": 0}))
        (directory / "assets").mkdir()
        (directory / "assets" / "x.meta").write_text("not json")
        (report,) = load_mutation_reports([str(directory)])
        assert [m.key for m in report.mutants] == ["k"]

    def test_directory_with_only_other_meta_files_is_an_error(self, tmp_path: Path):
        directory = tmp_path / "mutants"
        directory.mkdir()
        (directory / "x.meta").write_text("{}")
        assert _load_error(str(directory)) == f"{directory}: {NO_MUTMUT_META}"

    def test_directory_reads_a_dot_directory(self, tmp_path: Path):
        _write_meta(tmp_path / "mutants" / ".tools" / "x.py.meta", _meta({"k": 0}))
        (report,) = load_mutation_reports([str(tmp_path / "mutants")])
        assert [m.key for m in report.mutants] == ["k"]

    def test_directory_link_loops_are_not_followed(self, tmp_path: Path):
        directory = tmp_path / "mutants"
        _write_meta(directory / "src" / "x.py.meta", _meta({"k": 0}))
        (directory / "a").symlink_to(directory)
        (directory / "b").symlink_to(directory)
        (report,) = load_mutation_reports([str(directory)])
        assert [m.key for m in report.mutants] == ["k"]


class TestMutmutBrokenMeta:
    """A .meta that cannot be read fails the run and names the file."""

    @pytest.mark.parametrize(
        "content",
        [
            "{not json",
            "\n",
            b"\xff\xfe{}",
            '{"exit_code_by_key": {"k": ' + "9" * 5000 + "}}",
            "[" * 100_000,
        ],
        ids=["invalid-json", "newline-only", "bad-utf8", "huge-int", "deep-nesting"],
    )
    def test_unreadable_content(self, in_tmp: Path, content: str | bytes):
        _write_meta(Path("mutants/x.py.meta"), content)
        message = _mutmut_error(["mutants/x.py.meta"])
        assert re.fullmatch(
            r"mutants/x\.py\.meta: cannot read a mutmut \.meta file \(.+\)", message
        )

    @pytest.mark.parametrize("content", ["[]", "1", '"x"', "null", "[1]"])
    def test_non_object_meta_is_an_error(self, in_tmp: Path, content: str):
        _write_meta(Path("mutants/x.py.meta"), content)
        assert _mutmut_error(["mutants/x.py.meta"]) == "mutants/x.py.meta: not a JSON object"

    @pytest.mark.parametrize("codes", [[0], "x", 1], ids=["list", "string", "number"])
    def test_exit_codes_not_an_object_is_an_error(self, in_tmp: Path, codes: object):
        _write_meta(Path("mutants/x.py.meta"), {"exit_code_by_key": codes})
        assert _mutmut_error(["mutants/x.py.meta"]) == (
            "mutants/x.py.meta: exit_code_by_key is not an object"
        )

    @pytest.mark.parametrize("spans", [[_span(1)], "x"], ids=["list", "string"])
    def test_spans_not_an_object_is_an_error(self, in_tmp: Path, spans: object):
        data = {"exit_code_by_key": {"k": 0}, "source_span_by_key": spans}
        _write_meta(Path("mutants/x.py.meta"), data)
        assert _mutmut_error(["mutants/x.py.meta"]) == (
            "mutants/x.py.meta: source_span_by_key is not an object"
        )

    def test_error_in_a_later_file_names_that_file(self, in_tmp: Path):
        _write_meta(Path("mutants/a.py.meta"), _meta({"k": 0}))
        _write_meta(Path("mutants/b.py.meta"), "[]")
        assert _mutmut_error(["mutants/a.py.meta", "mutants/b.py.meta"]) == (
            "mutants/b.py.meta: not a JSON object"
        )

    def test_loader_error_is_the_meta_error(self, tmp_path: Path):
        meta = _write_meta(tmp_path / "mutants" / "x.py.meta", "[]")
        assert _load_error(str(tmp_path / "mutants")) == f"{meta}: not a JSON object"

    def test_link_to_a_device_is_not_read(self, tmp_path: Path):
        link = tmp_path / "mutants" / "x.py.meta"
        link.parent.mkdir()
        link.symlink_to("/dev/null")
        assert _load_error(str(tmp_path / "mutants")) == f"{link}: not a regular file"

    @pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file permissions")
    def test_unreadable_meta_is_an_error(self, in_tmp: Path):
        meta = _write_meta(Path("mutants/x.py.meta"), _meta({"k": 0}))
        os.chmod(meta, 0)
        try:
            message = _mutmut_error([meta])
        finally:
            os.chmod(meta, 0o600)
        assert re.fullmatch(
            r"mutants/x\.py\.meta: cannot read a mutmut \.meta file \(.*Permission denied.*\)",
            message,
        )


def _missing_error(pattern: str) -> Exception:
    """The error load_mutation_reports raises for one pattern."""
    with pytest.raises(MutationReportError) as exc:
        load_mutation_reports([pattern], [])
    return exc.value


class TestMissingMutationReportError:
    """A missing report has its own error class, so Layer 0 tells it apart without the message."""

    def test_is_a_mutation_report_error(self):
        assert issubclass(mutation_normalizer.MissingMutationReportError, MutationReportError)

    def test_glob_matching_nothing_raises_it_with_the_message_unchanged(self, tmp_path: Path):
        pattern = str(tmp_path / "nope" / "*.json")
        err = _missing_error(pattern)
        assert type(err) is mutation_normalizer.MissingMutationReportError
        assert str(err) == f"no mutation report matches {pattern!r}"

    def test_plain_path_that_does_not_exist_raises_it(self, tmp_path: Path):
        pattern = str(tmp_path / "report.json")
        err = _missing_error(pattern)
        assert type(err) is mutation_normalizer.MissingMutationReportError
        assert str(err) == f"no mutation report matches {pattern!r}"

    def test_directory_with_no_meta_file_raises_it_with_the_message_unchanged(
        self, tmp_path: Path
    ):
        directory = tmp_path / "mutants"
        directory.mkdir()
        err = _missing_error(str(directory))
        assert type(err) is mutation_normalizer.MissingMutationReportError
        assert str(err) == f"{directory}: {NO_MUTMUT_META}"

    def test_directory_holding_only_copied_sources_raises_it(self, tmp_path: Path):
        directory = tmp_path / "mutants"
        (directory / "src").mkdir(parents=True)
        (directory / "src" / "calc.py").write_text("x = 1\n")
        err = _missing_error(str(directory))
        assert type(err) is mutation_normalizer.MissingMutationReportError

    def test_unreadable_json_is_not_a_missing_report(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        err = _missing_error(str(bad))
        assert not isinstance(err, mutation_normalizer.MissingMutationReportError)

    def test_report_of_unknown_format_is_not_a_missing_report(self, tmp_path: Path):
        odd = tmp_path / "odd.json"
        odd.write_text(json.dumps({"hello": "world"}))
        err = _missing_error(str(odd))
        assert not isinstance(err, mutation_normalizer.MissingMutationReportError)

    def test_a_directory_named_as_a_report_file_is_not_a_missing_report(self, tmp_path: Path):
        # A glob that matches a directory: the path exists, so the report is not missing.
        (tmp_path / "r.json").mkdir()
        err = _missing_error(str(tmp_path / "*.json"))
        assert not isinstance(err, mutation_normalizer.MissingMutationReportError)

    def test_a_link_to_a_device_is_not_a_missing_report(self, tmp_path: Path):
        link = tmp_path / "report.json"
        link.symlink_to("/dev/null")
        err = _missing_error(str(link))
        assert not isinstance(err, mutation_normalizer.MissingMutationReportError)

    def test_a_meta_outside_a_mutants_directory_is_not_a_missing_report(self, tmp_path: Path):
        meta = _write_meta(tmp_path / "loose" / "x.py.meta", _meta({"k": 0}))
        err = _missing_error(meta)
        assert not isinstance(err, mutation_normalizer.MissingMutationReportError)
        assert str(err).endswith(OUTSIDE_MUTANTS)

    def test_load_mutation_reports_still_raises_on_a_missing_pattern_after_a_good_one(
        self, tmp_path: Path
    ):
        pattern = str(tmp_path / "nope-*.json")
        with pytest.raises(mutation_normalizer.MissingMutationReportError):
            load_mutation_reports([str(STRYKER_FIXTURE), pattern], [])


class TestLoadPresentMutationReports:
    """Like load_mutation_reports, but a missing pattern is returned instead of raised."""

    def test_all_present_gives_the_reports_of_load_mutation_reports(self, tmp_path: Path):
        patterns = [str(STRYKER_FIXTURE), str(INFECTION_FIXTURE)]
        reports, missing = mutation_normalizer.load_present_mutation_reports(patterns)
        assert reports == load_mutation_reports(patterns)
        assert missing == []

    def test_no_pattern_gives_nothing(self):
        assert mutation_normalizer.load_present_mutation_reports([]) == ([], [])

    def test_a_missing_glob_is_returned_not_raised(self, tmp_path: Path):
        pattern = str(tmp_path / "nope" / "*.json")
        assert mutation_normalizer.load_present_mutation_reports([pattern]) == ([], [pattern])

    def test_a_directory_with_no_meta_file_is_returned_as_missing(self, tmp_path: Path):
        directory = tmp_path / "mutants"
        directory.mkdir()
        result = mutation_normalizer.load_present_mutation_reports([str(directory)])
        assert result == ([], [str(directory)])

    def test_missing_patterns_keep_pattern_order(self, tmp_path: Path):
        late = str(tmp_path / "b-missing" / "*.json")
        early = str(tmp_path / "a-missing" / "*.json")
        reports, missing = mutation_normalizer.load_present_mutation_reports(
            [late, str(STRYKER_FIXTURE), early]
        )
        assert missing == [late, early]
        assert reports == load_mutation_reports([str(STRYKER_FIXTURE)])

    def test_present_reports_keep_pattern_order_around_a_missing_one(self, tmp_path: Path):
        pattern = str(tmp_path / "nope" / "*.json")
        reports, missing = mutation_normalizer.load_present_mutation_reports(
            [str(INFECTION_FIXTURE), pattern, str(STRYKER_FIXTURE)]
        )
        assert [r.path for r in reports] == [str(INFECTION_FIXTURE), str(STRYKER_FIXTURE)]
        assert missing == [pattern]

    def test_overlapping_patterns_with_one_missing_read_the_report_once(self, tmp_path: Path):
        report = tmp_path / "e.json"
        shutil.copy(STRYKER_FIXTURE, report)
        pattern = str(tmp_path / "nope" / "*.json")
        reports, missing = mutation_normalizer.load_present_mutation_reports(
            [str(report), pattern, str(tmp_path / "e*.json")]
        )
        assert [r.path for r in reports] == [str(report)]
        assert missing == [pattern]

    def test_an_unreadable_report_still_raises(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        with pytest.raises(MutationReportError) as exc:
            mutation_normalizer.load_present_mutation_reports([str(bad)])
        assert not isinstance(exc.value, mutation_normalizer.MissingMutationReportError)
        assert str(bad) in str(exc.value)

    def test_an_unreadable_report_raises_even_after_a_missing_pattern(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        pattern = str(tmp_path / "nope" / "*.json")
        with pytest.raises(MutationReportError) as exc:
            mutation_normalizer.load_present_mutation_reports([pattern, str(bad)])
        assert not isinstance(exc.value, mutation_normalizer.MissingMutationReportError)

    def test_a_report_of_unknown_format_still_raises(self, tmp_path: Path):
        odd = tmp_path / "odd.json"
        odd.write_text(json.dumps({"hello": "world"}))
        with pytest.raises(MutationReportError):
            mutation_normalizer.load_present_mutation_reports([str(odd)])

    def test_changed_files_make_mutant_paths_git_relative(self, tmp_path: Path):
        report = tmp_path / "infection.json"
        report.write_text(json.dumps({"escaped": [_infection_mutant()]}))
        pattern = str(tmp_path / "nope" / "*.json")
        (loaded,), missing = mutation_normalizer.load_present_mutation_reports(
            [str(report), pattern], ["lib/Model/Foo.php"]
        )
        assert [m.file for m in loaded.mutants] == ["lib/Model/Foo.php"]
        assert missing == [pattern]

    def test_changed_files_are_optional(self, tmp_path: Path):
        report = tmp_path / "infection.json"
        report.write_text(json.dumps({"escaped": [_infection_mutant()]}))
        (loaded,), _missing = mutation_normalizer.load_present_mutation_reports([str(report)])
        assert [m.file for m in loaded.mutants] == ["/var/www/matecat/lib/Model/Foo.php"]

    def test_a_mutmut_directory_is_one_report_named_after_the_pattern(self, tmp_path: Path):
        directory = tmp_path / "mutants"
        _write_meta(directory / "src" / "a.py.meta", _meta({"a": 0}))
        _write_meta(directory / "src" / "b.py.meta", _meta({"b": 1}))
        reports, missing = mutation_normalizer.load_present_mutation_reports([str(directory)])
        assert reports == load_mutation_reports([str(directory)])
        assert [r.path for r in reports] == [str(directory)]
        assert missing == []
