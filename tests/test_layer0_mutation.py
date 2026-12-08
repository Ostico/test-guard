"""Tests for the Layer 0 mutation evaluator (covered MSI on the changed lines)."""

# pyright: reportPrivateUsage=false

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from src import layer0_mutation
from src.layer0_mutation import run_layer0
from src.models import FileVerdict, LayerResult, Mutant, MutantStatus, Verdict
from src.mutation_normalizer import MutationReport

INFECTION_FIXTURE = Path(__file__).parent / "fixtures" / "mutation" / "infection.json"

# (line, status), (line, status, mutator) or (line, status, mutator, replacement)
MutantSpec = tuple[int, str] | tuple[int, str, str] | tuple[int, str, str, str]


def _added(start: int, end: int) -> str:
    """A GitHub patch that adds lines start..end (inclusive) of a file."""
    count = end - start + 1
    body = "\n".join("+x" for _ in range(count))
    return f"@@ -{start - 1},0 +{start},{count} @@\n{body}"


# Lines 1-200 added: every mutant the helpers below place counts as "on a changed line".
WHOLE_FILE = _added(1, 200)


def _stryker(files: dict[str, list[MutantSpec]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    next_id = 0
    for path, specs in files.items():
        mutants: list[dict[str, Any]] = []
        for spec in specs:
            line, status = spec[0], spec[1]
            mutator = spec[2] if len(spec) >= 3 else "M"
            next_id += 1
            mutant: dict[str, Any] = {
                "id": str(next_id),
                "mutatorName": mutator,
                "status": status,
                "location": {
                    "start": {"line": line, "column": 1},
                    "end": {"line": line, "column": 2},
                },
            }
            if len(spec) == 4:
                mutant["replacement"] = spec[3]
            mutants.append(mutant)
        out[path] = {"mutants": mutants}
    return {"schemaVersion": "2", "thresholds": {}, "files": out}


def _write_report(tmp_path: Path, name: str, files: dict[str, list[MutantSpec]]) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(_stryker(files)))
    return str(path)


def _counts(killed: int, survived: int, start: int = 1) -> list[MutantSpec]:
    """killed Killed mutants then survived Survived mutants, one per line from start."""
    specs: list[MutantSpec] = []
    line = start
    for status, number in (("Killed", killed), ("Survived", survived)):
        for _ in range(number):
            specs.append((line, status))
            line += 1
    return specs


def _run(
    tmp_path: Path,
    files: dict[str, list[MutantSpec]],
    threshold: int = 80,
    diffs: dict[str, str] | None = None,
) -> LayerResult:
    report = _write_report(tmp_path, "report.json", files)
    file_diffs = diffs if diffs is not None else dict.fromkeys(files, WHOLE_FILE)
    return run_layer0([report], threshold, file_diffs)


def _file_verdicts(result: LayerResult) -> dict[str, FileVerdict]:
    return {fv.file: fv for fv in result.file_verdicts}


class TestThresholdBoundary:
    @pytest.mark.parametrize(
        ("killed", "survived", "threshold", "expected"),
        [
            (4, 1, 80, Verdict.PASS),  # exactly 80.0
            (3, 1, 75, Verdict.PASS),  # exactly 75.0
            (3, 1, 76, Verdict.FAIL),  # 75.0 < 76
            (19, 5, 80, Verdict.FAIL),  # 79.17
            (24, 6, 80, Verdict.PASS),  # exactly 80.0
            (57, 43, 57, Verdict.PASS),  # 0.57 * 100 is 56.999...; must not drift under 57
            (29, 71, 29, Verdict.PASS),  # 0.29 * 100 is 28.999...
        ],
    )
    def test_threshold_boundary(
        self, tmp_path: Path, killed: int, survived: int, threshold: int, expected: Verdict
    ):
        result = _run(tmp_path, {"src/a.py": _counts(killed, survived)}, threshold=threshold)
        assert result.verdict == expected

    def test_threshold_100_passes_when_every_mutant_is_killed(self, tmp_path: Path):
        result = _run(tmp_path, {"src/a.py": _counts(10, 0)}, threshold=100)
        assert result.verdict == Verdict.PASS

    def test_threshold_100_fails_on_a_single_survivor(self, tmp_path: Path):
        result = _run(tmp_path, {"src/a.py": _counts(99, 1)}, threshold=100)
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True

    def test_threshold_zero_never_fails_on_msi(self, tmp_path: Path):
        result = _run(tmp_path, {"src/a.py": _counts(0, 5)}, threshold=0)
        assert result.verdict != Verdict.FAIL
        assert result.short_circuit is False

    def test_threshold_zero_passes_when_every_file_is_at_or_above_zero(self, tmp_path: Path):
        result = _run(tmp_path, {"src/a.py": _counts(0, 5)}, threshold=0)
        assert result.verdict == Verdict.PASS


class TestFailVerdict:
    def test_fail_below_threshold(self, tmp_path: Path):
        diffs = {"src/a.py": _added(10, 12)}
        result = _run(
            tmp_path,
            {"src/a.py": [(10, "Killed"), (11, "Killed"), (12, "Survived")]},
            threshold=80,
            diffs=diffs,
        )
        assert result.layer == "layer0"
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert "66.6%" in result.details
        assert "80%" in result.details

    def test_fail_marks_files_below_threshold_fail_and_others_pass(self, tmp_path: Path):
        result = _run(
            tmp_path,
            {
                "src/a.py": _counts(1, 3),  # 25%
                "src/b.py": _counts(9, 1),  # 90%
                "src/c.py": _counts(4, 1),  # exactly 80%
            },
        )
        verdicts = _file_verdicts(result)
        assert result.verdict == Verdict.FAIL  # PR: 14 / 19 = 73.7%
        assert verdicts["src/a.py"].verdict == Verdict.FAIL
        assert verdicts["src/b.py"].verdict == Verdict.PASS
        assert verdicts["src/c.py"].verdict == Verdict.PASS

    def test_pr_msi_is_summed_over_files_not_averaged(self, tmp_path: Path):
        # Per-file: 100% and 30%, average 65% (>= 60). Summed: 4 / 11 = 36.36% (< 60),
        # shown rounded down: 36.3%.
        result = _run(
            tmp_path,
            {"src/a.py": _counts(1, 0), "src/b.py": _counts(3, 7)},
            threshold=60,
        )
        assert result.verdict == Verdict.FAIL
        assert "36.3%" in result.details


class TestPassAndWarning:
    def test_pass_at_exact_threshold(self, tmp_path: Path):
        result = _run(tmp_path, {"src/a.py": _counts(4, 1)}, threshold=80)
        assert result.layer == "layer0"
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is False

    def test_details_state_the_pr_msi_and_the_threshold(self, tmp_path: Path):
        result = _run(
            tmp_path,
            {"src/a.py": _counts(9, 0), "src/b.py": _counts(1, 1)},
            threshold=80,
        )
        assert "90.9%" in result.details
        assert "80%" in result.details

    def test_warning_when_one_file_is_below_but_the_pr_passes(self, tmp_path: Path):
        result = _run(
            tmp_path,
            {"src/a.py": _counts(9, 0), "src/b.py": _counts(1, 1)},  # PR 10/11 = 90.9%
            threshold=80,
        )
        verdicts = _file_verdicts(result)
        assert result.verdict == Verdict.WARNING
        assert result.short_circuit is False
        assert verdicts["src/b.py"].verdict == Verdict.WARNING
        assert verdicts["src/a.py"].verdict == Verdict.PASS

    def test_pr_above_threshold_by_sum_but_below_by_average_is_not_fail(self, tmp_path: Path):
        # Per-file: 50% and 100%, average 75% (< 90). Summed: 100 / 101 = 99.0% (>= 90).
        result = _run(
            tmp_path,
            {"src/a.py": _counts(1, 1), "src/b.py": _counts(99, 0)},
            threshold=90,
        )
        assert result.verdict == Verdict.WARNING

    def test_file_exactly_at_threshold_is_not_a_warning(self, tmp_path: Path):
        result = _run(
            tmp_path,
            {"src/a.py": _counts(4, 1), "src/b.py": _counts(8, 2)},
            threshold=80,
        )
        assert result.verdict == Verdict.PASS
        assert {fv.verdict for fv in result.file_verdicts} == {Verdict.PASS}

    def test_file_verdicts_use_layer0_and_cover_each_counted_file(self, tmp_path: Path):
        result = _run(
            tmp_path,
            {"src/a.py": _counts(2, 0), "src/b.py": _counts(1, 1)},
            threshold=40,
        )
        assert sorted(fv.file for fv in result.file_verdicts) == ["src/a.py", "src/b.py"]
        assert {fv.layer for fv in result.file_verdicts} == {"layer0"}


class TestWhatCounts:
    def test_only_added_lines_count(self, tmp_path: Path):
        diffs = {"src/a.py": _added(10, 12)}
        result = _run(
            tmp_path,
            {"src/a.py": [(5, "Survived"), (10, "Killed"), (11, "Killed")]},
            diffs=diffs,
        )
        assert result.verdict == Verdict.PASS
        assert result.mutation_stats[0].survived == 0
        assert result.mutation_stats[0].killed == 2

    def test_mutants_just_outside_the_added_range_are_ignored(self, tmp_path: Path):
        diffs = {"src/a.py": _added(10, 12)}
        result = _run(
            tmp_path,
            {"src/a.py": [(10, "Killed"), (12, "Killed"), (13, "Survived"), (9, "Survived")]},
            diffs=diffs,
        )
        assert result.verdict == Verdict.PASS

    def test_mutant_next_to_removed_only_lines_is_ignored(self, tmp_path: Path):
        # New file: line 9 context, line 10 added, line 11 context (two lines were removed).
        patch = "@@ -9,4 +9,3 @@\n ctx9\n+new10\n-old1\n-old2\n ctx11"
        result = _run(
            tmp_path,
            {"src/a.py": [(10, "Killed"), (11, "Survived"), (9, "Survived")]},
            diffs={"src/a.py": patch},
        )
        assert result.verdict == Verdict.PASS
        assert result.mutation_stats[0].survived == 0

    def test_mutants_in_files_not_in_file_diffs_are_ignored(self, tmp_path: Path):
        result = _run(
            tmp_path,
            {"src/a.py": _counts(2, 0), "src/other.py": _counts(0, 10)},
            diffs={"src/a.py": WHOLE_FILE},
        )
        assert result.verdict == Verdict.PASS
        assert [s.file for s in result.mutation_stats] == ["src/a.py"]

    @pytest.mark.parametrize(
        "status", ["NoCoverage", "CompileError", "RuntimeError", "Ignored", "Pending"]
    )
    def test_excluded_status_is_not_counted(self, tmp_path: Path, status: str):
        result = _run(tmp_path, {"src/a.py": [(1, "Killed"), (2, status)]})
        assert result.verdict == Verdict.PASS
        assert result.mutation_stats[0].killed == 1
        assert result.mutation_stats[0].survived == 0

    def test_excluded_statuses_not_counted_together(self, tmp_path: Path):
        specs: list[MutantSpec] = [
            (1, "Killed"),
            (2, "NoCoverage"),
            (3, "CompileError"),
            (4, "RuntimeError"),
            (5, "Ignored"),
            (6, "Pending"),
        ]
        result = _run(tmp_path, {"src/a.py": specs})
        assert result.verdict == Verdict.PASS
        assert result.mutation_stats[0].killed == 1
        assert result.mutation_stats[0].survived == 0

    def test_timeout_counts_as_killed(self, tmp_path: Path):
        result = _run(tmp_path, {"src/a.py": [(1, "Timeout")]})
        assert result.verdict == Verdict.PASS
        assert result.mutation_stats[0].killed == 1
        assert result.mutation_stats[0].survived == 0

    def test_timeout_and_killed_add_up_in_the_msi(self, tmp_path: Path):
        specs: list[MutantSpec] = [(1, "Timeout"), (2, "Killed"), (3, "Survived")]
        result = _run(tmp_path, {"src/a.py": specs}, threshold=80)
        assert result.verdict == Verdict.FAIL
        assert "66.6%" in result.details
        assert result.mutation_stats[0].killed == 2


class TestSkip:
    def test_skip_when_no_counted_mutant_on_changed_lines(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        result = _run(tmp_path, {"src/a.py": [(1, "NoCoverage"), (2, "NoCoverage")]})
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert result.file_verdicts == []
        assert result.mutation_stats == []
        assert "::warning::" not in capsys.readouterr().out

    def test_skip_when_counted_mutants_are_all_off_the_changed_lines(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        result = _run(
            tmp_path,
            {"src/a.py": [(1, "Survived"), (2, "Killed")]},
            diffs={"src/a.py": _added(50, 60)},
        )
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert "::warning::" not in capsys.readouterr().out

    def test_skip_valid_empty_report(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
        report = tmp_path / "empty.json"
        report.write_text(json.dumps({"schemaVersion": "2", "thresholds": {}, "files": {}}))
        result = run_layer0([str(report)], 80, {"src/a.py": WHOLE_FILE})
        assert result.layer == "layer0"
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert "::warning::" not in capsys.readouterr().out

    def test_no_files_to_judge(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
        report = _write_report(tmp_path, "report.json", {"src/a.py": _counts(1, 5)})
        result = run_layer0([report], 80, {})
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert "::warning::" not in capsys.readouterr().out

    def test_warns_when_report_matches_no_changed_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(tmp_path, "report.json", {"src/other.py": _counts(2, 1)})
        result = run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        out = capsys.readouterr().out
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert "::warning::" in out
        assert report in out

    def test_warning_line_starts_with_the_workflow_command(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(tmp_path, "report.json", {"src/other.py": _counts(2, 1)})
        run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        lines = [ln for ln in capsys.readouterr().out.splitlines() if report in ln]
        assert lines
        assert all(ln.startswith("::warning::") for ln in lines)

    def test_warns_only_for_the_report_that_matches_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        good = _write_report(tmp_path, "good.json", {"src/a.py": _counts(4, 1)})
        stray = _write_report(tmp_path, "stray.json", {"src/other.py": _counts(1, 1)})
        result = run_layer0([good, stray], 80, {"src/a.py": WHOLE_FILE})
        out = capsys.readouterr().out
        assert "::warning::" in out
        assert stray in out
        assert good not in out
        assert result.verdict == Verdict.PASS


class TestReportProblems:
    def test_missing_report_fails(self, tmp_path: Path):
        pattern = str(tmp_path / "missing" / "*.json")
        result = run_layer0([pattern], 80, {"src/a.py": WHOLE_FILE})
        assert result.layer == "layer0"
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert pattern in result.details

    def test_unparseable_report_fails(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        result = run_layer0([str(bad)], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert str(bad) in result.details

    def test_directory_instead_of_report_fails(self, tmp_path: Path):
        folder = tmp_path / "reports"
        folder.mkdir()
        result = run_layer0([str(folder)], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert str(folder) in result.details

    def test_json_of_unknown_shape_fails(self, tmp_path: Path):
        odd = tmp_path / "odd.json"
        odd.write_text(json.dumps({"hello": "world"}))
        result = run_layer0([str(odd)], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert str(odd) in result.details

    def test_json_list_at_top_level_fails(self, tmp_path: Path):
        odd = tmp_path / "list.json"
        odd.write_text("[]")
        result = run_layer0([str(odd)], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True

    def test_one_bad_report_fails_the_run_even_when_another_is_fine(self, tmp_path: Path):
        good = _write_report(tmp_path, "good.json", {"src/a.py": _counts(5, 0)})
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        result = run_layer0([good, str(bad)], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True

    def test_a_missing_pattern_after_a_good_one_fails(self, tmp_path: Path):
        good = _write_report(tmp_path, "good.json", {"src/a.py": _counts(5, 0)})
        pattern = str(tmp_path / "nope-*.json")
        result = run_layer0([good, pattern], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert pattern in result.details

    def test_unsupported_schema_version_fails(self, tmp_path: Path):
        report = tmp_path / "v3.json"
        data = _stryker({"src/a.py": _counts(5, 0)})
        data["schemaVersion"] = "3"
        report.write_text(json.dumps(data))
        result = run_layer0([str(report)], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert result.details == (
            f'Mutation report problem: {report}: unsupported schemaVersion "3"; '
            "Test-Guard reads schema versions 1 and 2"
        )


class TestSeveralReports:
    def test_mutants_of_two_reports_are_summed(self, tmp_path: Path):
        first = _write_report(tmp_path, "one.json", {"src/a.py": _counts(2, 0)})
        second = _write_report(tmp_path, "two.json", {"src/a.py": _counts(0, 1, start=3)})
        result = run_layer0([first, second], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL  # 2 / 3 = 66.67%, shown rounded down
        assert "66.6%" in result.details

    def test_two_reports_on_one_file_give_one_stats_entry(self, tmp_path: Path):
        first = _write_report(tmp_path, "one.json", {"src/a.py": _counts(2, 0)})
        second = _write_report(tmp_path, "two.json", {"src/a.py": _counts(0, 1, start=3)})
        result = run_layer0([first, second], 50, {"src/a.py": WHOLE_FILE})
        assert len(result.mutation_stats) == 1
        assert result.mutation_stats[0].killed == 2
        assert result.mutation_stats[0].survived == 1

    def test_reports_on_different_files_both_count(self, tmp_path: Path):
        first = _write_report(tmp_path, "one.json", {"src/a.py": _counts(5, 0)})
        second = _write_report(tmp_path, "two.json", {"src/b.py": _counts(1, 1)})
        result = run_layer0([first, second], 80, {"src/a.py": WHOLE_FILE, "src/b.py": WHOLE_FILE})
        assert sorted(s.file for s in result.mutation_stats) == ["src/a.py", "src/b.py"]
        assert result.verdict == Verdict.WARNING  # PR 6/7 = 85.7%, b.py 50%

    def test_glob_pattern_reads_every_matching_report(self, tmp_path: Path):
        folder = tmp_path / "reports"
        folder.mkdir()
        _write_report(folder, "one.json", {"src/a.py": _counts(2, 0)})
        _write_report(folder, "two.json", {"src/a.py": _counts(0, 1, start=3)})
        result = run_layer0([str(folder / "*.json")], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.mutation_stats[0].killed == 2
        assert result.mutation_stats[0].survived == 1

    def test_reports_written_under_different_roots_both_match(self, tmp_path: Path):
        first = _write_report(tmp_path, "one.json", {"/ci/one/src/a.py": _counts(2, 0)})
        second = _write_report(tmp_path, "two.json", {"/work/two/src/a.py": _counts(0, 1, start=3)})
        result = run_layer0([first, second], 80, {"src/a.py": WHOLE_FILE})
        assert [s.file for s in result.mutation_stats] == ["src/a.py"]
        assert result.mutation_stats[0].killed == 2
        assert result.mutation_stats[0].survived == 1


class TestMutationStats:
    def test_stats_carry_counts_and_survivors_with_git_paths(self, tmp_path: Path):
        specs: list[MutantSpec] = [
            (10, "Killed", "Plus"),
            (11, "Survived", "Minus"),
            (12, "Timeout", "Loop"),
        ]
        result = _run(
            tmp_path, {"src/a.py": specs}, threshold=50, diffs={"src/a.py": _added(10, 12)}
        )
        assert len(result.mutation_stats) == 1
        stats = result.mutation_stats[0]
        assert stats.file == "src/a.py"
        assert stats.killed == 2
        assert stats.survived == 1
        # Mutant.key is checked in tests/test_mutation_normalizer.py::TestMutantKeys;
        # here every other field.
        assert [(m.file, m.line, m.mutator, m.status, m.diff) for m in stats.survivors] == [
            ("src/a.py", 11, "Minus", MutantStatus.SURVIVED, "")
        ]

    def test_survivors_keep_report_order(self, tmp_path: Path):
        specs: list[MutantSpec] = [
            (12, "Survived", "C"),
            (10, "Survived", "A"),
            (11, "Killed", "K"),
            (13, "Survived", "B"),
        ]
        result = _run(tmp_path, {"src/a.py": specs}, threshold=0)
        survivors = result.mutation_stats[0].survivors
        assert [(m.line, m.mutator) for m in survivors] == [(12, "C"), (10, "A"), (13, "B")]
        assert {m.status for m in survivors} == {MutantStatus.SURVIVED}

    def test_survivors_only_include_changed_lines(self, tmp_path: Path):
        result = _run(
            tmp_path,
            {"src/a.py": [(5, "Survived"), (10, "Survived"), (11, "Killed")]},
            threshold=0,
            diffs={"src/a.py": _added(10, 12)},
        )
        assert [m.line for m in result.mutation_stats[0].survivors] == [10]

    def test_stats_only_for_files_with_counted_mutants(self, tmp_path: Path):
        result = _run(
            tmp_path,
            {
                "src/a.py": _counts(3, 0),
                "src/b.py": [(1, "NoCoverage"), (2, "Ignored")],
                "src/c.py": [(150, "Survived")],
            },
            diffs={
                "src/a.py": WHOLE_FILE,
                "src/b.py": WHOLE_FILE,
                "src/c.py": _added(1, 10),
            },
        )
        assert [s.file for s in result.mutation_stats] == ["src/a.py"]
        assert [fv.file for fv in result.file_verdicts] == ["src/a.py"]

    def test_stats_msi_matches_counts(self, tmp_path: Path):
        result = _run(tmp_path, {"src/a.py": _counts(2, 1)}, threshold=0)
        stats = result.mutation_stats[0]
        assert stats.counted == 3
        assert round(stats.msi, 1) == 66.7

    def test_a_fully_killed_file_has_no_survivors(self, tmp_path: Path):
        result = _run(tmp_path, {"src/a.py": _counts(3, 0)})
        assert result.mutation_stats[0].survivors == ()


class TestInfectionEndToEnd:
    def _copy_fixture(self, tmp_path: Path) -> str:
        report = tmp_path / "infection.json"
        shutil.copy(INFECTION_FIXTURE, report)
        return str(report)

    def test_container_prefix_paths_match_git_paths(self, tmp_path: Path):
        report = self._copy_fixture(tmp_path)
        diffs = {"lib/Model/Foo.php": WHOLE_FILE, "lib/Utils/Bar.php": WHOLE_FILE}
        result = run_layer0([report], 80, diffs)
        assert result.verdict != Verdict.SKIP
        assert sorted(s.file for s in result.mutation_stats) == [
            "lib/Model/Foo.php",
            "lib/Utils/Bar.php",
        ]

    def test_verdict_reflects_escaped_mutants_on_added_lines(self, tmp_path: Path):
        # Foo: Plus(20) and WhileNegation(40, timeout) detected, GreaterThan(12) escaped.
        # Bar: PublicVisibility(8) and ReturnRemoval(15, static analysis) detected,
        # Increment(30) escaped. Errored, syntax-error, uncovered and ignored do not count.
        report = self._copy_fixture(tmp_path)
        diffs = {"lib/Model/Foo.php": WHOLE_FILE, "lib/Utils/Bar.php": WHOLE_FILE}
        result = run_layer0([report], 80, diffs)
        assert result.verdict == Verdict.FAIL  # 4 / 6 = 66.67%, shown rounded down
        assert result.short_circuit is True
        assert "66.6%" in result.details
        stats = {s.file: s for s in result.mutation_stats}
        assert (stats["lib/Model/Foo.php"].killed, stats["lib/Model/Foo.php"].survived) == (2, 1)
        assert (stats["lib/Utils/Bar.php"].killed, stats["lib/Utils/Bar.php"].survived) == (2, 1)

    def test_survivors_keep_git_relative_paths(self, tmp_path: Path):
        report = self._copy_fixture(tmp_path)
        diffs = {"lib/Model/Foo.php": WHOLE_FILE, "lib/Utils/Bar.php": WHOLE_FILE}
        result = run_layer0([report], 80, diffs)
        survivors = {m.file: m for s in result.mutation_stats for m in s.survivors}
        assert survivors["lib/Model/Foo.php"].line == 12
        assert survivors["lib/Model/Foo.php"].mutator == "GreaterThan"
        assert survivors["lib/Utils/Bar.php"].line == 30
        assert survivors["lib/Utils/Bar.php"].mutator == "Increment"

    def test_only_the_lines_added_by_the_pr_are_judged(self, tmp_path: Path):
        report = self._copy_fixture(tmp_path)
        result = run_layer0([report], 80, {"lib/Model/Foo.php": _added(12, 12)})
        assert result.verdict == Verdict.FAIL  # 0 / 1
        assert result.mutation_stats[0].killed == 0
        assert result.mutation_stats[0].survived == 1

    def test_report_matching_no_changed_file_warns_and_skips(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = self._copy_fixture(tmp_path)
        result = run_layer0([report], 80, {"app/Other.php": WHOLE_FILE})
        assert result.verdict == Verdict.SKIP
        assert "::warning::" in capsys.readouterr().out


class TestReviewFixes:
    def test_overlapping_patterns_count_a_report_once(self, tmp_path: Path):
        report = _write_report(tmp_path, "e.json", {"src/a.py": _counts(2, 1)})
        result = run_layer0([report, str(tmp_path / "e*.json")], 50, {"src/a.py": WHOLE_FILE})
        stats = result.mutation_stats[0]
        assert (stats.killed, stats.survived) == (2, 1)
        assert len(stats.survivors) == 1

    def test_a_failing_msi_is_never_shown_rounded_up_to_the_threshold(self, tmp_path: Path):
        # 1999 / 2500 = 79.96%: a plain .1f would print 80.0% next to a FAIL at 80%.
        result = _run(
            tmp_path,
            {"src/a.py": _counts(1999, 501)},
            threshold=80,
            diffs={"src/a.py": _added(1, 2500)},
        )
        assert result.verdict == Verdict.FAIL
        assert "79.9%" in result.details
        assert "80.0%" not in result.details
        assert "79.9%" in result.file_verdicts[0].reason

    def test_a_passing_msi_keeps_normal_rounding(self, tmp_path: Path):
        # 2 / 3 = 66.67% passes 60%: shown rounded, 66.7%.
        result = _run(tmp_path, {"src/a.py": _counts(2, 1)}, threshold=60)
        assert "66.7%" in result.details

    def test_a_null_patch_has_no_added_lines(self, tmp_path: Path):
        diffs: dict[str, Any] = {"src/a.py": None}
        result = _run(tmp_path, {"src/a.py": _counts(1, 1)}, diffs=diffs)
        assert result.verdict == Verdict.SKIP


class TestUnjudgedFilesAreVisible:
    """Layer 0 says so when it cannot judge a report or a file, never silently."""

    def test_file_without_a_patch_gets_a_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        result = _run(
            tmp_path,
            {"src/big.py": _counts(0, 3), "src/a.py": _counts(1, 0)},
            diffs={"src/big.py": "", "src/a.py": WHOLE_FILE},
        )
        out = capsys.readouterr().out
        assert "::warning::src/big.py has mutants but no diff" in out
        assert result.verdict == Verdict.PASS

    def test_file_without_a_patch_and_no_counted_mutant_gets_no_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        _run(
            tmp_path,
            {"src/moved.py": [(1, "NoCoverage"), (2, "Ignored")], "src/a.py": _counts(1, 0)},
            diffs={"src/moved.py": "", "src/a.py": WHOLE_FILE},
        )
        assert "::warning::" not in capsys.readouterr().out

    def test_skip_details_name_the_report_that_matched_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(tmp_path, "other.json", {"pkg/x.py": _counts(1, 1)})
        result = run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.SKIP
        assert report in result.details
        assert "::warning::Mutation report" in capsys.readouterr().out

    def test_line_break_in_a_report_name_cannot_start_a_workflow_command(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        name = "a\n::error title=X::forged\n%.json"
        report = _write_report(tmp_path, name, {"pkg/x.py": _counts(1, 0)})
        run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        assert lines[0].startswith("::warning::Mutation report ")
        assert "a%0A::error title=X::forged%0A%25.json" in lines[0]


def _note_line(report: str, count: int, names: str) -> str:
    return (
        f"::warning::Mutation report {report}: "
        f"not counted: {count} mutants with unknown status ({names})"
    )


class TestReportNotes:
    """Statuses outside the schema are not counted, and a warning names them."""

    def test_note_is_a_warning(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
        report = _write_report(tmp_path, "report.json", {"src/a.py": [(1, "BuildError")]})
        run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        lines = capsys.readouterr().out.splitlines()
        assert lines == [_note_line(report, 1, "BuildError")]

    def test_note_cannot_start_a_workflow_command(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(tmp_path, "report.json", {"src/a.py": [(1, "X\n::error::boom")]})
        run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        lines = capsys.readouterr().out.splitlines()
        assert lines == [_note_line(report, 1, "X%0A::error::boom")]

    def test_percent_and_carriage_return_in_a_status_are_encoded(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(tmp_path, "report.json", {"src/a.py": [(1, "50%\rdone")]})
        run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        lines = capsys.readouterr().out.splitlines()
        assert lines == [_note_line(report, 1, "50%25%0Ddone")]

    def test_line_break_in_the_report_name_of_a_note_is_encoded(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(tmp_path, "n\n::error::x.json", {"src/a.py": [(1, "Skipped")]})
        run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        lines = capsys.readouterr().out.splitlines()
        assert lines == [_note_line(report.replace("\n", "%0A"), 1, "Skipped")]

    def test_report_with_only_unknown_statuses_skips_and_does_not_fail(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(
            tmp_path, "report.json", {"src/a.py": [(1, "BuildError"), (2, "Skipped")]}
        )
        result = run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert result.mutation_stats == []
        assert capsys.readouterr().out.splitlines() == [
            _note_line(report, 2, "BuildError, Skipped")
        ]

    def test_unknown_status_does_not_change_the_counts(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        specs: list[MutantSpec] = [(1, "Killed"), (2, "BuildError"), (3, "Killed")]
        result = _run(tmp_path, {"src/a.py": specs})
        assert result.verdict == Verdict.PASS
        assert (result.mutation_stats[0].killed, result.mutation_stats[0].survived) == (2, 0)
        assert capsys.readouterr().out.count("::warning::") == 1

    def test_note_is_printed_when_the_verdict_fails(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        specs: list[MutantSpec] = [(1, "Survived"), (2, "Survived"), (3, "BuildError")]
        report = _write_report(tmp_path, "report.json", {"src/a.py": specs})
        result = run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert capsys.readouterr().out.splitlines() == [_note_line(report, 1, "BuildError")]

    def test_notes_from_two_reports_are_both_printed_in_report_order(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        first = _write_report(
            tmp_path, "a.json", {"src/a.py": [(1, "Killed"), (2, "BuildError")]}
        )
        second = _write_report(
            tmp_path, "b.json", {"src/a.py": [(3, "Killed"), (4, "Skipped"), (5, "Skipped")]}
        )
        result = run_layer0([first, second], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.PASS
        assert capsys.readouterr().out.splitlines() == [
            _note_line(first, 1, "BuildError"),
            _note_line(second, 2, "Skipped"),
        ]

    def test_report_without_unknown_status_prints_no_note(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        noisy = _write_report(tmp_path, "a.json", {"src/a.py": [(1, "Killed"), (2, "Skipped")]})
        clean = _write_report(tmp_path, "b.json", {"src/a.py": [(3, "Killed")]})
        run_layer0([noisy, clean], 80, {"src/a.py": WHOLE_FILE})
        assert capsys.readouterr().out.splitlines() == [_note_line(noisy, 1, "Skipped")]

    def test_note_and_unmatched_report_warning_are_both_printed(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(
            tmp_path, "report.json", {"src/other.py": [(1, "Killed"), (2, "BuildError")]}
        )
        result = run_layer0([report], 80, {"src/a.py": WHOLE_FILE})
        lines = capsys.readouterr().out.splitlines()
        assert result.verdict == Verdict.SKIP
        assert lines == [
            _note_line(report, 1, "BuildError"),
            f"::warning::Mutation report {report} matches none of the changed files",
        ]


def _counted(result: LayerResult) -> tuple[int, int]:
    """(killed, survived) of the only file judged."""
    assert len(result.mutation_stats) == 1
    return result.mutation_stats[0].killed, result.mutation_stats[0].survived


class TestMergedReports:
    """Two reports on the same changed line (unit and integration runs) count a mutant once."""

    @pytest.mark.parametrize(("first", "second"), [("Survived", "Killed"), ("Killed", "Survived")])
    def test_killed_in_one_report_counts_as_killed(self, tmp_path: Path, first: str, second: str):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, first)]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(5, second)]})
        result = run_layer0([a, b], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.PASS
        assert "1 killed, 0 survived" in result.details
        assert result.mutation_stats[0].survivors == ()

    def test_same_mutant_in_two_reports_counts_once(self, tmp_path: Path):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, "Survived")]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(5, "Survived")]})
        result = run_layer0([a, b], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert "0 killed, 1 survived" in result.details
        assert len(result.mutation_stats[0].survivors) == 1

    def test_timeout_in_one_report_counts_once_as_killed(self, tmp_path: Path):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, "Survived")]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(5, "Timeout")]})
        result = run_layer0([a, b], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.PASS
        assert "1 killed, 0 survived" in result.details

    def test_duplicates_inside_one_report_are_kept(self, tmp_path: Path):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, "Survived"), (5, "Survived")]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(5, "Killed")]})
        result = run_layer0([a, b], 0, {"src/a.py": WHOLE_FILE})
        assert "1 killed, 1 survived" in result.details

    def test_different_keys_are_different_mutants(self, tmp_path: Path):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, "Survived", "M", "a - b")]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(5, "Killed", "M", "a * b")]})
        result = run_layer0([a, b], 0, {"src/a.py": WHOLE_FILE})
        assert "1 killed, 1 survived" in result.details

    def test_same_key_in_two_reports_merges(self, tmp_path: Path):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, "Survived", "M", "a - b")]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(5, "Killed", "M", "a - b")]})
        result = run_layer0([a, b], 80, {"src/a.py": WHOLE_FILE})
        assert "1 killed, 0 survived" in result.details

    @pytest.mark.parametrize(
        ("first", "second"), [("Survived", "NoCoverage"), ("NoCoverage", "Survived")]
    )
    def test_survived_beats_no_coverage(self, tmp_path: Path, first: str, second: str):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, first)]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(5, second)]})
        result = run_layer0([a, b], 80, {"src/a.py": WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert "0 killed, 1 survived" in result.details

    def test_single_report_is_unchanged(self, tmp_path: Path):
        specs: list[MutantSpec] = [
            (12, "Survived", "C"),
            (10, "Survived", "A"),
            (11, "Killed", "K"),
            (12, "Survived", "C"),
            (11, "Survived", "K"),
        ]
        result = _run(tmp_path, {"src/a.py": specs}, threshold=0)
        assert _counted(result) == (1, 4)
        survivors = result.mutation_stats[0].survivors
        assert [(m.line, m.mutator) for m in survivors] == [
            (12, "C"),
            (10, "A"),
            (12, "C"),
            (11, "K"),
        ]

    def test_merged_survivors_follow_first_seen_order_of_identity(self, tmp_path: Path):
        a = _write_report(
            tmp_path,
            "a.json",
            {"src/a.py": [(12, "Survived", "C"), (10, "Survived", "A"), (12, "Survived", "C")]},
        )
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(11, "Survived", "B")]})
        result = run_layer0([a, b], 0, {"src/a.py": WHOLE_FILE})
        survivors = result.mutation_stats[0].survivors
        assert [(m.line, m.mutator) for m in survivors] == [
            (12, "C"),
            (12, "C"),
            (10, "A"),
            (11, "B"),
        ]

    def test_mutants_on_other_lines_are_not_merged(self, tmp_path: Path):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, "Survived")]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(6, "Killed")]})
        result = run_layer0([a, b], 0, {"src/a.py": WHOLE_FILE})
        assert "1 killed, 1 survived" in result.details

    def test_one_report_copied_under_two_names_counts_once(self, tmp_path: Path):
        diffs = {"lib/Model/Foo.php": WHOLE_FILE, "lib/Utils/Bar.php": WHOLE_FILE}
        first = tmp_path / "unit.json"
        second = tmp_path / "integration.json"
        shutil.copy(INFECTION_FIXTURE, first)
        shutil.copy(INFECTION_FIXTURE, second)
        once = run_layer0([str(first)], 80, diffs)
        twice = run_layer0([str(first), str(second)], 80, diffs)
        assert twice.details == once.details
        assert twice.mutation_stats == once.mutation_stats

    def test_unmatched_report_still_warns_when_another_report_is_merged(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        a = _write_report(tmp_path, "a.json", {"src/a.py": [(5, "Survived")]})
        b = _write_report(tmp_path, "b.json", {"src/a.py": [(5, "Killed")]})
        other = _write_report(tmp_path, "c.json", {"src/other.py": [(5, "Killed")]})
        result = run_layer0([a, b, other], 80, {"src/a.py": WHOLE_FILE})
        assert "1 killed, 0 survived" in result.details
        assert capsys.readouterr().out.splitlines() == [
            f"::warning::Mutation report {other} matches none of the changed files"
        ]


K = MutantStatus.KILLED
T = MutantStatus.TIMEOUT
S = MutantStatus.SURVIVED
NC = MutantStatus.NO_COVERAGE
CE = MutantStatus.COMPILE_ERROR
RE = MutantStatus.RUNTIME_ERROR
IG = MutantStatus.IGNORED
PE = MutantStatus.PENDING
_OTHER_STATUSES = [NC, CE, RE, IG, PE]


def _m(
    status: MutantStatus,
    tag: str = "",
    *,
    file: str = "src/a.py",
    line: int = 1,
    mutator: str = "M",
    key: str = "k",
) -> Mutant:
    """A mutant; tag goes in diff, which is no part of the identity, to tell copies apart."""
    return Mutant(file=file, line=line, mutator=mutator, status=status, diff=tag, key=key)


def _merge_reports(*reports: list[Mutant]) -> list[Mutant]:
    return layer0_mutation._merge(
        [MutationReport(f"r{number}.json", mutants) for number, mutants in enumerate(reports)]
    )


def _tags(mutants: list[Mutant]) -> list[str]:
    return [m.diff for m in mutants]


def _status_tags(mutants: list[Mutant]) -> list[tuple[MutantStatus, str]]:
    return [(m.status, m.diff) for m in mutants]


class TestMerge:
    """_merge(): identity (file, line, mutator, key); best status Killed, Timeout, Survived."""

    def test_zero_reports_give_an_empty_list(self):
        assert _merge_reports() == []

    def test_single_report_returns_its_mutants_in_the_same_order(self):
        mutants = [_m(S, "1"), _m(K, "2"), _m(S, "3", line=2), _m(S, "4")]
        result = _merge_reports(mutants)
        assert result == mutants
        assert all(got is given for got, given in zip(result, mutants, strict=True))

    def test_single_empty_report_gives_an_empty_list(self):
        assert _merge_reports([]) == []

    def test_two_empty_reports_give_an_empty_list(self):
        assert _merge_reports([], []) == []

    def test_empty_report_next_to_another_keeps_the_other(self):
        assert _tags(_merge_reports([], [_m(S, "b1"), _m(K, "b2", line=2)])) == ["b1", "b2"]

    @pytest.mark.parametrize(
        ("best", "worse"),
        [(K, T), (K, S), (T, S)]
        + [(K, other) for other in _OTHER_STATUSES]
        + [(T, other) for other in _OTHER_STATUSES]
        + [(S, other) for other in _OTHER_STATUSES],
    )
    @pytest.mark.parametrize("best_first", [True, False])
    def test_better_status_wins_in_either_report(
        self, best: MutantStatus, worse: MutantStatus, best_first: bool
    ):
        better, poorer = [_m(best, "best")], [_m(worse, "worse")]
        result = _merge_reports(better, poorer) if best_first else _merge_reports(poorer, better)
        assert _status_tags(result) == [(best, "best")]

    @pytest.mark.parametrize("status", list(MutantStatus))
    def test_equal_status_keeps_the_first_report(self, status: MutantStatus):
        assert _tags(_merge_reports([_m(status, "first")], [_m(status, "second")])) == ["first"]

    @pytest.mark.parametrize(
        ("first", "second"),
        [(NC, IG), (IG, NC), (CE, PE), (PE, RE), (RE, CE), (PE, NC)],
    )
    def test_any_two_other_statuses_keep_the_first_report(
        self, first: MutantStatus, second: MutantStatus
    ):
        result = _merge_reports([_m(first, "first")], [_m(second, "second")])
        assert _status_tags(result) == [(first, "first")]

    def test_three_reports_killed_in_the_last(self):
        result = _merge_reports([_m(S, "a")], [_m(S, "b")], [_m(K, "c")])
        assert _status_tags(result) == [(K, "c")]

    def test_three_reports_timeout_in_the_middle(self):
        result = _merge_reports([_m(NC, "a")], [_m(T, "b")], [_m(S, "c")])
        assert _status_tags(result) == [(T, "b")]

    def test_three_reports_on_three_lines_keep_all(self):
        result = _merge_reports([_m(S, "a", line=1)], [_m(S, "b", line=2)], [_m(K, "c", line=3)])
        assert _tags(result) == ["a", "b", "c"]

    def test_duplicates_inside_one_report_are_kept(self):
        result = _merge_reports([_m(S, "a1"), _m(S, "a2")], [_m(K, "b1")])
        assert _status_tags(result) == [(K, "b1"), (S, "a2")]

    def test_the_report_with_more_copies_can_come_second(self):
        result = _merge_reports([_m(K, "a1")], [_m(S, "b1"), _m(S, "b2")])
        assert _status_tags(result) == [(K, "a1"), (S, "b2")]

    def test_the_ith_copies_merge_with_each_other(self):
        result = _merge_reports([_m(S, "a1"), _m(S, "a2")], [_m(S, "b1"), _m(K, "b2")])
        # b sorted best first is [b2 Killed, b1 Survived]: b2 merges with a1, b1 with a2.
        assert _status_tags(result) == [(K, "b2"), (S, "a2")]

    def test_copies_of_one_report_are_sorted_best_first_before_merging(self):
        result = _merge_reports([_m(S, "a1"), _m(K, "a2")], [_m(K, "b1")])
        # Unsorted, a2 would pair with nothing and both copies would count as killed.
        assert _status_tags(result) == [(K, "a2"), (S, "a1")]

    def test_sorting_the_copies_keeps_report_order_among_equal_statuses(self):
        result = _merge_reports([_m(S, "a1"), _m(K, "a2"), _m(S, "a3")], [_m(NC, "b1")])
        assert _tags(result) == ["a2", "a1", "a3"]

    def test_sorting_keeps_report_order_among_other_statuses(self):
        result = _merge_reports([_m(NC, "a1"), _m(IG, "a2")], [_m(IG, "b1"), _m(NC, "b2")])
        assert _status_tags(result) == [(NC, "a1"), (IG, "a2")]

    def test_three_reports_with_uneven_copies(self):
        result = _merge_reports(
            [_m(S, "a1")], [_m(S, "b1"), _m(S, "b2"), _m(T, "b3")], [_m(K, "c1")]
        )
        # b sorted is [b3, b1, b2]; copy 0 is the best of a1, b3 and c1.
        assert _status_tags(result) == [(K, "c1"), (S, "b1"), (S, "b2")]

    def test_output_follows_first_seen_order_of_identity(self):
        result = _merge_reports(
            [_m(S, "a3", line=3), _m(S, "a1", line=1)],
            [_m(S, "b2", line=2), _m(K, "b1", line=1), _m(S, "b4", line=4)],
        )
        assert _tags(result) == ["a3", "b1", "b2", "b4"]

    def test_copies_of_one_identity_are_grouped(self):
        result = _merge_reports(
            [_m(S, "x1"), _m(S, "y1", line=2), _m(S, "x2")], [_m(S, "z1", line=3)]
        )
        assert _tags(result) == ["x1", "x2", "y1", "z1"]

    def test_identity_seen_first_in_the_second_report_comes_after_the_first_report(self):
        result = _merge_reports([_m(S, "a9", line=9)], [_m(S, "b1", line=1), _m(S, "b9", line=9)])
        assert _tags(result) == ["a9", "b1"]

    @pytest.mark.parametrize(
        "changed",
        [{"file": "src/b.py"}, {"line": 2}, {"mutator": "N"}, {"key": "other"}],
        ids=["file", "line", "mutator", "key"],
    )
    def test_each_identity_part_keeps_mutants_apart(self, changed: dict[str, Any]):
        result = _merge_reports([_m(S, "a")], [_m(K, "b", **changed)])
        assert _status_tags(result) == [(S, "a"), (K, "b")]

    def test_empty_key_differs_from_a_set_key(self):
        result = _merge_reports([_m(S, "a", key="")], [_m(K, "b", key="k")])
        assert _tags(result) == ["a", "b"]

    def test_same_identity_with_empty_keys_merges(self):
        result = _merge_reports([_m(S, "a", key="")], [_m(K, "b", key="")])
        assert _status_tags(result) == [(K, "b")]

    def test_diff_is_no_part_of_the_identity(self):
        assert len(_merge_reports([_m(S, "one diff")], [_m(K, "another diff")])) == 1

    def test_merge_does_not_modify_the_reports(self):
        a = [_m(S, "a1"), _m(K, "a2")]
        b = [_m(K, "b1")]
        _merge_reports(a, b)
        assert _tags(a) == ["a1", "a2"]
        assert _tags(b) == ["b1"]


PIT_FOO = "src/main/java/com/x/Foo.java"


def _pit_report(tmp_path: Path, name: str, mutants: list[tuple[int, str]]) -> str:
    """A PIT mutations.xml with one com.x.Foo mutant per (line, status)."""
    rows = "".join(
        f"<mutation detected='false' status='{status}' numberOfTestsRun='1'>"
        "<sourceFile>Foo.java</sourceFile><mutatedClass>com.x.Foo</mutatedClass>"
        "<mutatedMethod>run</mutatedMethod><methodDescription>()V</methodDescription>"
        f"<lineNumber>{line}</lineNumber>"
        "<mutator>org.pitest.mutationtest.engine.gregor.mutators.MathMutator</mutator>"
        f"<indexes><index>{line}</index></indexes><killingTest/>"
        "<description>Replaced integer addition with subtraction</description></mutation>\n"
        for line, status in mutants
    )
    path = tmp_path / name
    path.write_text(f'<?xml version="1.0" encoding="UTF-8"?>\n<mutations>\n{rows}</mutations>\n')
    return str(path)


class TestPitReports:
    """Layer 0 judges a PIT mutations.xml like any other report."""

    def test_pit_report_is_judged(self, tmp_path: Path):
        report = _pit_report(tmp_path, "mutations.xml", [(3, "KILLED"), (4, "SURVIVED")])
        result = run_layer0([report], 50, {PIT_FOO: _added(1, 10)})
        assert result.verdict == Verdict.PASS
        assert "1 killed, 1 survived" in result.details
        assert [fv.file for fv in result.file_verdicts] == [PIT_FOO]

    def test_pit_mutants_off_the_added_lines_are_not_judged(self, tmp_path: Path):
        report = _pit_report(tmp_path, "mutations.xml", [(3, "KILLED"), (40, "SURVIVED")])
        result = run_layer0([report], 50, {PIT_FOO: _added(1, 10)})
        assert "1 killed, 0 survived" in result.details

    def test_pit_html_report_fails_with_the_fix(self, tmp_path: Path):
        page = tmp_path / "index.html"
        page.write_text("<!DOCTYPE html>\n<html>\n<head>\n<meta charset='utf-8'>\n")
        result = run_layer0([str(page)], 50, {PIT_FOO: _added(1, 10)})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert "add XML to outputFormats" in result.details

    def test_pit_class_matching_two_changed_files_is_a_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _pit_report(tmp_path, "mutations.xml", [(3, "SURVIVED")])
        run_layer0([report], 50, {"a/Foo.java": _added(1, 10), "b/Foo.java": _added(1, 10)})
        lines = [ln for ln in capsys.readouterr().out.splitlines() if "not placed" in ln]
        assert lines == [
            f"::warning::Mutation report {report}: not placed: 1 mutants of Foo.java "
            "match several changed files (a/Foo.java, b/Foo.java)"
        ]


MUTMUT_DIR = Path(__file__).parent / "fixtures" / "mutation" / "mutmut"
CALC = "src/calc.py"


def _mutmut_meta(directory: Path, rel: str, codes: dict[str, int | None], line: int = 1) -> str:
    """Write a .meta as mutmut 3.10.0 does, every mutant on one line."""
    path = directory / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "exit_code_by_key": codes,
        "hash_by_function_name": {},
        "type_check_error_by_key": {},
        "durations_by_key": {},
        "estimated_durations_by_key": {},
        "source_span_by_key": {key: [line, 4, line, 9] for key in codes},
        "removed_span_by_key": {},
    }
    path.write_text(json.dumps(data))
    return str(path)


def _warnings(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("::warning::")]


class TestMutmutReports:
    """Layer 0 judges mutmut .meta files like any other report."""

    # The real run (tests/fixtures/mutation/mutmut): clamp() is lines 1-6, discount() 9-12.

    def test_mutmut_survivors_on_added_lines_are_judged(self):
        result = run_layer0([str(MUTMUT_DIR)], 50, {CALC: _added(1, 6)})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert "0 killed, 2 survived" in result.details
        (stats,) = result.mutation_stats
        assert stats.file == CALC
        # The report shows the command that prints each survivor's diff.
        assert [(m.line, m.diff) for m in stats.survivors] == [
            (2, "mutmut show calc.x_clamp__mutmut_1"),
            (4, "mutmut show calc.x_clamp__mutmut_2"),
        ]

    def test_mutmut_mutants_off_the_added_lines_are_not_judged(self):
        result = run_layer0([str(MUTMUT_DIR)], 50, {CALC: _added(12, 12)})
        assert result.verdict == Verdict.PASS
        assert "4 killed, 0 survived" in result.details

    def test_mutmut_report_for_unchanged_files_warns_once(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        directory = tmp_path / "mutants"
        for i in range(50):
            _mutmut_meta(directory, f"pkg/m{i}.py.meta", {f"pkg.m{i}": 0})
        result = run_layer0([str(directory)], 80, {"src/app.py": WHOLE_FILE})
        assert result.verdict == Verdict.SKIP
        assert _warnings(capsys.readouterr().out) == [
            f"::warning::Mutation report {directory} matches none of the changed files"
        ]

    def test_empty_meta_does_not_fail_the_run(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        directory = tmp_path / "mutants"
        codes = {"calc.x_f__mutmut_1": 1, "calc.x_f__mutmut_2": 0}
        _mutmut_meta(directory, "src/calc.py.meta", codes, line=3)
        (directory / "src" / "empty.py.meta").write_bytes(b"")
        result = run_layer0([str(directory)], 50, {CALC: _added(1, 10)})
        assert result.verdict == Verdict.PASS
        assert "1 killed, 1 survived" in result.details
        assert _warnings(capsys.readouterr().out) == []

    def test_same_mutmut_mutant_in_two_runs_counts_once_as_killed(self, tmp_path: Path):
        unit = _mutmut_meta(tmp_path / "unit" / "mutants", "src/calc.py.meta", {"k": 0}, line=3)
        integration = tmp_path / "integration" / "mutants"
        _mutmut_meta(integration, "src/calc.py.meta", {"k": 1}, line=3)
        result = run_layer0([unit, str(integration)], 50, {CALC: _added(1, 10)})
        assert "1 killed, 0 survived" in result.details

    def test_mutmut_note_is_a_warning(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
        meta = tmp_path / "mutants" / "src" / "calc.py.meta"
        meta.parent.mkdir(parents=True)
        meta.write_text(
            json.dumps({"exit_code_by_key": {"calc.x_f__mutmut_1": 0}, "source_span_by_key": {}})
        )
        run_layer0([str(tmp_path / "mutants")], 80, {CALC: WHOLE_FILE})
        assert _warnings(capsys.readouterr().out) == [
            f"::warning::Mutation report {tmp_path / 'mutants'}: "
            "not placed: 1 mutants without a source line (calc.x_f__mutmut_1)"
        ]

    def test_line_break_in_a_mutmut_key_cannot_start_a_workflow_command(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        meta = tmp_path / "mutants" / "src" / "calc.py.meta"
        meta.parent.mkdir(parents=True)
        meta.write_text(
            json.dumps({"exit_code_by_key": {"k\n::error::x": 0}, "source_span_by_key": {}})
        )
        run_layer0([str(tmp_path / "mutants")], 80, {CALC: WHOLE_FILE})
        lines = capsys.readouterr().out.splitlines()
        assert lines == [
            f"::warning::Mutation report {tmp_path / 'mutants'}: "
            "not placed: 1 mutants without a source line (k%0A::error::x)"
        ]

    def test_broken_meta_fails_the_run(self, tmp_path: Path):
        meta = tmp_path / "mutants" / "src" / "calc.py.meta"
        meta.parent.mkdir(parents=True)
        meta.write_text("{not json")
        result = run_layer0([str(tmp_path / "mutants")], 80, {CALC: WHOLE_FILE})
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert result.details.startswith(
            f"Mutation report problem: {meta}: cannot read a mutmut .meta file ("
        )


class TestMatchesMutationPaths:
    """fnmatch semantics (`*` crosses "/"), except that `**/` also matches zero directories."""

    def test_double_star_inside_a_segment_never_matches_zero_directories(self):
        assert layer0_mutation.matches_mutation_paths("src/foox.php", ["src/foo**/x.php"]) is False
        assert layer0_mutation.matches_mutation_paths("src/foo/x.php", ["src/foo**/x.php"]) is True

    @pytest.mark.parametrize(
        ("path", "expected"),
        [("x.php", True), ("a/x.php", True), ("a/b/c/x.php", True), ("x.py", False)],
    )
    def test_many_double_star_segments_in_a_row_match_like_one(self, path: str, expected: bool):
        # Without collapsing, 40 segments would mean 2**40 variants.
        pattern = "**/" * 40 + "x.php"
        assert layer0_mutation.matches_mutation_paths(path, [pattern]) is expected

    def test_a_double_star_run_inside_a_segment_is_not_collapsed(self):
        assert layer0_mutation.matches_mutation_paths("ax.php", ["a**/**/x.php"]) is False
        assert layer0_mutation.matches_mutation_paths("a/x.php", ["a**/**/x.php"]) is True

    def test_a_segment_double_star_after_an_inner_one_still_matches_zero_directories(self):
        assert layer0_mutation.matches_mutation_paths("a/b/c.py", ["a**/b/**/c.py"]) is True
        assert layer0_mutation.matches_mutation_paths("ab/c.py", ["a**/b/**/c.py"]) is False

    @pytest.mark.parametrize(
        ("path", "pattern"),
        [
            ("src/Foo.php", "src/**/*.php"),  # top level: `**/` matches zero directories
            ("src/a/Foo.php", "src/**/*.php"),
            ("src/a/b/Foo.php", "src/**/*.php"),
            ("src/a/Foo.php", "src/*.php"),  # `*` crosses "/"
            ("foo.py", "**/*.py"),  # leading `**/` matches zero directories
            ("a/b/foo.py", "**/*.py"),
            ("src/x/a.py", "src/**/x/**/*.py"),  # both `**/` match zero directories
            ("src/q/x/r/a.py", "src/**/x/**/*.py"),  # both match one directory
            ("src/q/x/a.py", "src/**/x/**/*.py"),  # the first matches one, the second none
            ("src/x/r/a.py", "src/**/x/**/*.py"),  # the first matches none, the second one
            ("a/b.py", "a/**/b.py"),
            ("src/a.py", "src/?.py"),
            ("src/a.py", "src/[ab].py"),
            ("src/a/b/c.py", "src/**"),
        ],
    )
    def test_path_matches_the_pattern(self, path: str, pattern: str):
        assert layer0_mutation.matches_mutation_paths(path, [pattern]) is True

    @pytest.mark.parametrize(
        ("path", "pattern"),
        [
            ("lib/Foo.php", "src/**/*.php"),
            ("src/Foo.py", "src/**/*.php"),
            ("xsrc/Foo.php", "src/**/*.php"),
            ("src.php", "src/**/*.php"),
            ("SRC/Foo.php", "src/**/*.php"),  # case-sensitive
            ("src/Foo.PHP", "src/**/*.php"),
            ("ab.py", "a/**/b.py"),
            ("src/q/y/a.py", "src/**/x/**/*.py"),
            ("src/ab.py", "src/?.py"),
            ("src/c.py", "src/[ab].py"),
            ("lib/src/Foo.php", "src/*.php"),  # anchored at the start
        ],
    )
    def test_path_does_not_match_the_pattern(self, path: str, pattern: str):
        assert layer0_mutation.matches_mutation_paths(path, [pattern]) is False

    def test_true_when_any_of_several_patterns_matches(self):
        patterns = ["lib/**/*.php", "src/**/*.php", "app/*.php"]
        assert layer0_mutation.matches_mutation_paths("src/Foo.php", patterns) is True

    def test_true_when_only_the_last_pattern_matches(self):
        patterns = ["lib/**/*.php", "app/*.php", "src/**/*.php"]
        assert layer0_mutation.matches_mutation_paths("src/Foo.php", patterns) is True

    def test_true_when_only_the_first_pattern_matches(self):
        patterns = ["src/**/*.php", "lib/**/*.php", "app/*.php"]
        assert layer0_mutation.matches_mutation_paths("src/Foo.php", patterns) is True

    def test_false_when_no_pattern_of_several_matches(self):
        patterns = ["lib/**/*.php", "app/*.php"]
        assert layer0_mutation.matches_mutation_paths("src/Foo.php", patterns) is False

    def test_false_for_an_empty_pattern_list(self):
        assert layer0_mutation.matches_mutation_paths("src/Foo.php", []) is False

    def test_accepts_a_tuple_of_patterns(self):
        assert layer0_mutation.matches_mutation_paths("src/Foo.php", ("src/**/*.php",)) is True


PHP_PATHS = ["src/**/*.php"]
SKIP_NO_REPORT = "No mutation report, and the pull request changes no line under src/**/*.php"
# A patch that only removes a line: the file has no added line.
REMOVED_ONLY = "@@ -3,1 +2,0 @@\n-gone"


def _missing(tmp_path: Path, name: str = "missing") -> str:
    """A report pattern that matches no file."""
    return str(tmp_path / name / "*.json")


class TestMutationPathsDefault:
    def test_without_mutation_paths_a_missing_report_fails_even_with_no_added_line(
        self, tmp_path: Path
    ):
        result = run_layer0([_missing(tmp_path)], 80, {"README.md": ""})
        assert result.verdict == Verdict.FAIL


class TestMutationPathsMissingReport:
    """A missing report is SKIP when the PR changes no line under mutation-paths."""

    def test_no_paths_and_a_missing_report_fails_as_today(self, tmp_path: Path):
        pattern = _missing(tmp_path)
        diffs = {"lib/Foo.php": WHOLE_FILE}
        result = run_layer0([pattern], 80, diffs, ())
        assert result == run_layer0([pattern], 80, diffs)
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert result.details == f"Mutation report problem: no mutation report matches {pattern!r}"

    def test_empty_path_list_and_a_missing_report_fails(self, tmp_path: Path):
        pattern = _missing(tmp_path)
        result = run_layer0([pattern], 80, {"lib/Foo.php": WHOLE_FILE}, [])
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True

    def test_added_line_under_the_paths_fails(self, tmp_path: Path):
        pattern = _missing(tmp_path)
        result = run_layer0([pattern], 80, {"src/a/Foo.php": _added(3, 3)}, PHP_PATHS)
        assert result.layer == "layer0"
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert result.file_verdicts == []
        assert result.mutation_stats == []

    def test_fail_details_keep_todays_reason_first(self, tmp_path: Path):
        pattern = _missing(tmp_path)
        result = run_layer0([pattern], 80, {"src/a/Foo.php": _added(3, 3)}, PHP_PATHS)
        assert result.details.startswith(
            f"Mutation report problem: no mutation report matches {pattern!r}"
        )

    def test_fail_details_name_the_missing_pattern_and_the_changed_file(self, tmp_path: Path):
        pattern = _missing(tmp_path)
        result = run_layer0([pattern], 80, {"src/a/Foo.php": _added(3, 3)}, PHP_PATHS)
        assert pattern in result.details
        assert "src/a/Foo.php" in result.details

    def test_added_line_in_a_top_level_file_under_double_star_fails(self, tmp_path: Path):
        # src/Foo.php is under src/**/*.php: a crashed engine must not read as SKIP.
        pattern = _missing(tmp_path)
        result = run_layer0([pattern], 80, {"src/Foo.php": _added(1, 1)}, PHP_PATHS)
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert "src/Foo.php" in result.details

    def test_fail_names_the_file_under_the_paths_not_one_outside(self, tmp_path: Path):
        pattern = _missing(tmp_path)
        diffs = {
            "lib/Outside.php": _added(1, 5),
            "src/Empty.php": "",
            "src/a/Changed.php": _added(2, 2),
        }
        result = run_layer0([pattern], 80, diffs, PHP_PATHS)
        assert result.verdict == Verdict.FAIL
        assert "src/a/Changed.php" in result.details
        assert "lib/Outside.php" not in result.details
        assert "src/Empty.php" not in result.details

    def test_fail_names_the_missing_pattern_not_the_present_one(self, tmp_path: Path):
        good = _write_report(tmp_path, "good.json", {"src/Foo.php": _counts(5, 0)})
        pattern = _missing(tmp_path)
        result = run_layer0([good, pattern], 80, {"src/Foo.php": WHOLE_FILE}, PHP_PATHS)
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert pattern in result.details
        assert good not in result.details

    def test_fail_with_two_missing_patterns_names_the_first(self, tmp_path: Path):
        first = _missing(tmp_path, "first")
        second = _missing(tmp_path, "second")
        result = run_layer0([first, second], 80, {"src/Foo.php": _added(1, 1)}, PHP_PATHS)
        assert result.verdict == Verdict.FAIL
        assert first in result.details

    def test_changes_only_outside_the_paths_skip(self, tmp_path: Path):
        pattern = _missing(tmp_path)
        diffs = {"lib/Foo.php": WHOLE_FILE, "src/Foo.py": WHOLE_FILE}
        result = run_layer0([pattern], 80, diffs, PHP_PATHS)
        assert result.layer == "layer0"
        assert result.verdict == Verdict.SKIP
        assert result.details == SKIP_NO_REPORT
        assert result.short_circuit is False
        assert result.file_verdicts == []
        assert result.mutation_stats == []

    def test_skip_prints_no_warning_for_files_outside_the_paths(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        pattern = _missing(tmp_path)
        run_layer0([pattern], 80, {"lib/Foo.php": WHOLE_FILE, "lib/Bar.php": ""}, PHP_PATHS)
        assert _warnings(capsys.readouterr().out) == []

    def test_skip_details_join_several_paths_with_a_comma(self, tmp_path: Path):
        pattern = _missing(tmp_path)
        paths = ["src/**/*.php", "lib/*.php"]
        result = run_layer0([pattern], 80, {"app/Foo.php": WHOLE_FILE}, paths)
        assert result.verdict == Verdict.SKIP
        assert result.details == (
            "No mutation report, and the pull request changes no line under src/**/*.php, lib/*.php"
        )

    def test_no_changed_file_at_all_skips(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        pattern = _missing(tmp_path)
        result = run_layer0([pattern], 80, {}, PHP_PATHS)
        assert result.verdict == Verdict.SKIP
        assert result.details == SKIP_NO_REPORT
        assert result.short_circuit is False
        assert _warnings(capsys.readouterr().out) == []

    def test_empty_patch_under_the_paths_skips_with_a_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        # A new empty __init__.py has no patch: it counts as unchanged.
        pattern = _missing(tmp_path)
        result = run_layer0([pattern], 80, {"src/pkg/__init__.py": ""}, ["src/**/*.py"])
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert result.details == (
            "No mutation report, and the pull request changes no line under src/**/*.py"
        )
        assert _warnings(capsys.readouterr().out) == [
            "::warning::src/pkg/__init__.py is under mutation-paths but has no diff, "
            "so Layer 0 counts it as unchanged"
        ]

    def test_null_patch_under_the_paths_skips_with_a_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        pattern = _missing(tmp_path)
        diffs: dict[str, Any] = {"src/Bin.php": None}
        result = run_layer0([pattern], 80, diffs, PHP_PATHS)
        assert result.verdict == Verdict.SKIP
        warnings = _warnings(capsys.readouterr().out)
        assert len(warnings) == 1
        assert "src/Bin.php" in warnings[0]

    def test_each_empty_patch_under_the_paths_gets_its_own_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        pattern = _missing(tmp_path)
        diffs = {"src/A.php": "", "lib/Out.php": "", "src/b/B.php": "", "src/C.php": REMOVED_ONLY}
        result = run_layer0([pattern], 80, diffs, PHP_PATHS)
        assert result.verdict == Verdict.SKIP
        warnings = _warnings(capsys.readouterr().out)
        assert len(warnings) == 2
        assert sum("src/A.php" in w for w in warnings) == 1
        assert sum("src/b/B.php" in w for w in warnings) == 1
        assert not any("lib/Out.php" in w for w in warnings)
        assert not any("src/C.php" in w for w in warnings)

    def test_removed_only_patch_under_the_paths_skips_without_a_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        pattern = _missing(tmp_path)
        result = run_layer0([pattern], 80, {"src/Foo.php": REMOVED_ONLY}, PHP_PATHS)
        assert result.verdict == Verdict.SKIP
        assert result.details == SKIP_NO_REPORT
        assert _warnings(capsys.readouterr().out) == []

    def test_line_break_in_an_empty_file_name_cannot_start_a_workflow_command(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        pattern = _missing(tmp_path)
        name = "src/a\n::error::forged.php"
        run_layer0([pattern], 80, {name: ""}, PHP_PATHS)
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        assert lines[0].startswith("::warning::")
        assert "src/a%0A::error::forged.php" in lines[0]

    def test_directory_without_meta_files_counts_as_missing(self, tmp_path: Path):
        folder = tmp_path / "mutants"
        folder.mkdir()
        result = run_layer0([str(folder)], 80, {"lib/x.py": WHOLE_FILE}, ["src/**/*.py"])
        assert result.verdict == Verdict.SKIP
        assert result.details == (
            "No mutation report, and the pull request changes no line under src/**/*.py"
        )

    def test_directory_without_meta_files_and_an_added_line_under_the_paths_fails(
        self, tmp_path: Path
    ):
        folder = tmp_path / "mutants"
        folder.mkdir()
        result = run_layer0([str(folder)], 80, {"src/x.py": WHOLE_FILE}, ["src/**/*.py"])
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert result.details.startswith(
            f"Mutation report problem: {folder}: a directory with no mutmut .meta files"
        )
        assert "src/x.py" in result.details

    def test_unparseable_report_still_fails_with_paths_set(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        result = run_layer0([str(bad)], 80, {"lib/Foo.php": WHOLE_FILE}, PHP_PATHS)
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert result.details.startswith(f"Mutation report problem: {bad}: cannot read")

    def test_unparseable_report_fails_even_when_another_pattern_is_missing(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        pattern = _missing(tmp_path)
        result = run_layer0([pattern, str(bad)], 80, {"lib/Foo.php": WHOLE_FILE}, PHP_PATHS)
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert str(bad) in result.details

    def test_report_of_unknown_shape_still_fails_with_paths_set(self, tmp_path: Path):
        odd = tmp_path / "odd.json"
        odd.write_text(json.dumps({"hello": "world"}))
        result = run_layer0([str(odd)], 80, {}, PHP_PATHS)
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert str(odd) in result.details


class TestMutationPathsPresentReports:
    """With every report present, mutation-paths changes nothing."""

    def test_all_reports_present_gives_the_result_without_paths(self, tmp_path: Path):
        report = _write_report(tmp_path, "r.json", {"src/Foo.php": _counts(3, 2)})
        diffs = {"src/Foo.php": WHOLE_FILE}
        with_paths = run_layer0([report], 80, diffs, PHP_PATHS)
        assert with_paths == run_layer0([report], 80, diffs)
        assert with_paths.verdict == Verdict.FAIL

    def test_all_reports_present_and_an_empty_patch_under_the_paths_print_no_extra_warning(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        report = _write_report(tmp_path, "r.json", {"src/Foo.php": _counts(4, 1)})
        diffs = {"src/Foo.php": WHOLE_FILE, "src/pkg/Empty.php": ""}
        with_paths = run_layer0([report], 80, diffs, PHP_PATHS)
        out_with_paths = capsys.readouterr().out
        without = run_layer0([report], 80, diffs)
        assert with_paths == without
        assert out_with_paths == capsys.readouterr().out
        assert _warnings(out_with_paths) == []

    def test_a_missing_report_keeps_container_paths_matched_to_git_paths(self, tmp_path: Path):
        report = tmp_path / "infection.json"
        shutil.copy(INFECTION_FIXTURE, report)
        diffs = {"lib/Model/Foo.php": WHOLE_FILE, "lib/Utils/Bar.php": WHOLE_FILE}
        result = run_layer0([_missing(tmp_path), str(report)], 80, diffs, ["tests/*.php"])
        assert sorted(s.file for s in result.mutation_stats) == [
            "lib/Model/Foo.php",
            "lib/Utils/Bar.php",
        ]

    def test_present_valid_empty_report_skips_as_today(self, tmp_path: Path):
        report = tmp_path / "empty.json"
        report.write_text(json.dumps({"schemaVersion": "2", "thresholds": {}, "files": {}}))
        result = run_layer0([str(report)], 80, {"lib/Foo.php": WHOLE_FILE}, PHP_PATHS)
        assert result.verdict == Verdict.SKIP
        assert result.details == "No mutant on the changed lines was killed or survived"

    def test_one_missing_and_one_present_passing_report_is_judged_on_the_present_one(
        self, tmp_path: Path
    ):
        good = _write_report(tmp_path, "good.json", {"lib/a.py": _counts(4, 1)})
        diffs = {"lib/a.py": WHOLE_FILE}
        result = run_layer0([_missing(tmp_path), good], 80, diffs, PHP_PATHS)
        assert result == run_layer0([good], 80, diffs)
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is False
        assert result.details == (
            "Covered MSI 80.0% on the changed lines of 1 file (threshold 80%): "
            "4 killed, 1 survived"
        )

    def test_one_missing_and_one_present_failing_report_fails_on_the_present_one(
        self, tmp_path: Path
    ):
        bad = _write_report(tmp_path, "bad.json", {"lib/a.py": _counts(1, 4)})
        diffs = {"lib/a.py": WHOLE_FILE}
        result = run_layer0([bad, _missing(tmp_path)], 80, diffs, PHP_PATHS)
        assert result == run_layer0([bad], 80, diffs)
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is True
        assert "1 killed, 4 survived" in result.details

    def test_present_report_with_no_counted_mutant_gives_todays_skip_details(
        self, tmp_path: Path
    ):
        good = _write_report(tmp_path, "good.json", {"lib/a.py": [(1, "NoCoverage")]})
        result = run_layer0([_missing(tmp_path), good], 80, {"lib/a.py": WHOLE_FILE}, PHP_PATHS)
        assert result.verdict == Verdict.SKIP
        assert result.details == "No mutant on the changed lines was killed or survived"

    def test_one_missing_and_one_present_warn_for_an_empty_patch_under_the_paths(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ):
        good = _write_report(tmp_path, "good.json", {"lib/a.py": _counts(4, 1)})
        diffs = {"lib/a.py": WHOLE_FILE, "src/pkg/New.php": ""}
        result = run_layer0([_missing(tmp_path), good], 80, diffs, PHP_PATHS)
        assert result.verdict == Verdict.PASS
        warnings = _warnings(capsys.readouterr().out)
        assert len(warnings) == 1
        assert "src/pkg/New.php" in warnings[0]

    def test_overlapping_patterns_with_one_missing_read_the_present_report_once(
        self, tmp_path: Path
    ):
        report = _write_report(tmp_path, "e.json", {"lib/a.py": _counts(2, 1)})
        patterns = [report, _missing(tmp_path), str(tmp_path / "e*.json")]
        result = run_layer0(patterns, 50, {"lib/a.py": WHOLE_FILE}, PHP_PATHS)
        (stats,) = result.mutation_stats
        assert (stats.killed, stats.survived) == (2, 1)
        assert len(stats.survivors) == 1
