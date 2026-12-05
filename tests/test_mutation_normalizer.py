"""Tests for reading Stryker-schema and Infection mutation reports."""

import copy
import dataclasses
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from src import mutation_normalizer
from src.models import Mutant, MutantStatus
from src.mutation_normalizer import (
    MutationFormat,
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
