"""Tests for the Layer 0 mutation evaluator (covered MSI on the changed lines)."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from src.layer0_mutation import run_layer0
from src.models import FileVerdict, LayerResult, Mutant, MutantStatus, Verdict

INFECTION_FIXTURE = Path(__file__).parent / "fixtures" / "mutation" / "infection.json"

# (line, status) or (line, status, mutator)
MutantSpec = tuple[int, str] | tuple[int, str, str]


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
            mutator = spec[2] if len(spec) == 3 else "M"
            next_id += 1
            mutants.append(
                {
                    "id": str(next_id),
                    "mutatorName": mutator,
                    "status": status,
                    "location": {
                        "start": {"line": line, "column": 1},
                        "end": {"line": line, "column": 2},
                    },
                }
            )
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
        assert stats.survivors == (
            Mutant(file="src/a.py", line=11, mutator="Minus", status=MutantStatus.SURVIVED),
        )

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
        assert "::warning::src/big.py has mutants but GitHub sent no diff" in out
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
