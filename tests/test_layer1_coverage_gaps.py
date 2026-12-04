# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportPrivateUsage=false
"""Layer 1 behaviour that mutation testing showed the main suite leaves unpinned.

Covers the diff-cover invocation contract, error reporting, the per-file
verdict table that ends up in the PR comment, threshold boundaries, multi-file
coverage reports and the test/doc/config file classification.
"""

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from src.layer1_coverage import _compute_diff_coverage, _is_non_source, run_layer1
from src.models import Verdict


def _completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess(
        args=["diff-cover"], returncode=returncode, stdout=stdout, stderr=stderr
    )


def _write_cov(tmp_path: Path, name: str = "coverage.xml") -> str:
    path = tmp_path / name
    path.write_text("<xml/>")
    return str(path)


def _clover(*files: str) -> str:
    line = '<line num="1" count="1" type="stmt"/>'
    entries = "".join(f'<file name="{f}">{line}</file>' for f in files)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<coverage generated="1700000000" clover="3.2.0">'
        f'<project timestamp="1700000000">{entries}</project></coverage>'
    )


class TestDiffCoverInvocation:
    @patch("src.layer1_coverage.subprocess.run")
    def test_runs_with_captured_text_output_and_a_timeout(self, mock_run):
        mock_run.return_value = _completed(stdout='{"total_percent_covered": 90}')
        _compute_diff_coverage(["coverage.xml"])
        kwargs = mock_run.call_args.kwargs
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        assert kwargs["timeout"] == 60


class TestDiffCoverFailureReporting:
    @patch("src.layer1_coverage.subprocess.run")
    def test_failure_without_stderr_reports_the_exit_code(self, mock_run, capsys):
        mock_run.return_value = _completed(stderr="", returncode=2)
        total, per_file, reason = _compute_diff_coverage(["coverage.xml"])
        assert (total, per_file) == (-1.0, {})
        assert reason == "exit code 2"
        assert "::warning::" not in capsys.readouterr().out

    @patch("src.layer1_coverage.subprocess.run")
    def test_failure_with_none_stderr_reports_the_exit_code(self, mock_run):
        mock_run.return_value = _completed(returncode=3)
        mock_run.return_value.stderr = None
        _, _, reason = _compute_diff_coverage(["coverage.xml"])
        assert reason == "exit code 3"

    @patch("src.layer1_coverage.subprocess.run")
    def test_failure_with_stderr_emits_a_workflow_warning(self, mock_run, capsys):
        mock_run.return_value = _completed(stderr="  boom: it broke \n", returncode=2)
        _, _, reason = _compute_diff_coverage(["coverage.xml"])
        assert reason == "boom: it broke"
        assert "::warning::diff-cover failed (exit 2): boom: it broke" in capsys.readouterr().out

    @patch("src.layer1_coverage.subprocess.run")
    def test_timeout_emits_a_workflow_warning_with_the_cause(self, mock_run, capsys):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="diff-cover", timeout=60)
        total, per_file, reason = _compute_diff_coverage(["coverage.xml"])
        assert (total, per_file) == (-1.0, {})
        out = capsys.readouterr().out
        assert out.startswith("::warning::diff-cover error:")
        assert "timed out" in out
        assert "timed out" in reason


class TestDiffCoverParsing:
    @patch("src.layer1_coverage.subprocess.run")
    def test_missing_total_is_reported_as_not_computed_without_an_error(self, mock_run):
        mock_run.return_value = _completed(stdout=json.dumps({"src_stats": {}}))
        assert _compute_diff_coverage(["coverage.xml"]) == (-1.0, {}, "")

    @patch("src.layer1_coverage.subprocess.run")
    def test_file_without_a_percentage_is_left_out(self, mock_run):
        mock_run.return_value = _completed(
            stdout=json.dumps(
                {
                    "total_percent_covered": 50.0,
                    "src_stats": {
                        "src/a.py": {"covered_lines": [1]},
                        "src/b.py": {"percent_covered": 50.0},
                    },
                }
            )
        )
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == 50.0
        assert per_file == {"src/b.py": 50.0}
        assert error == ""

    @patch("src.layer1_coverage.subprocess.run")
    def test_file_with_a_non_numeric_percentage_is_left_out(self, mock_run):
        mock_run.return_value = _completed(
            stdout=json.dumps(
                {
                    "total_percent_covered": 50.0,
                    "src_stats": {"src/a.py": {"percent_covered": "n/a"}},
                }
            )
        )
        assert _compute_diff_coverage(["coverage.xml"]) == (50.0, {}, "")


class TestSkipResults:
    def test_no_coverage_files_skip_is_a_layer1_result_that_does_not_short_circuit(self):
        result = run_layer1([], 80, ["src/a.py"])
        assert result.layer == "layer1"
        assert result.verdict == Verdict.SKIP
        assert result.details == "No coverage files provided \u2014 skipping Layer 1."
        assert result.file_verdicts == []
        assert result.short_circuit is False

    def test_missing_coverage_files_are_all_named_in_the_skip_reason(self, tmp_path):
        first = str(tmp_path / "one.xml")
        second = str(tmp_path / "two.xml")
        result = run_layer1([first, second], 80, ["src/a.py"])
        assert result.layer == "layer1"
        assert result.verdict == Verdict.SKIP
        assert result.details == (
            f"No valid coverage files found ({first}, {second}) \u2014 skipping Layer 1."
        )
        assert result.file_verdicts == []
        assert result.short_circuit is False

    def test_no_source_files_skip_is_a_layer1_result_that_does_not_short_circuit(self, tmp_path):
        result = run_layer1([_write_cov(tmp_path)], 80, [])
        assert result.layer == "layer1"
        assert result.verdict == Verdict.SKIP
        assert result.details == (
            "No source files to analyze \u2014 all changed files are tests or excluded."
        )
        assert result.file_verdicts == []
        assert result.short_circuit is False

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_diff_cover_failure_names_the_cause_in_the_skip_reason(self, mock_cov, tmp_path):
        mock_cov.return_value = (-1.0, {}, "branch not found")
        result = run_layer1([_write_cov(tmp_path)], 80, ["src/a.py"])
        assert result.layer == "layer1"
        assert result.details == (
            "diff-cover failed to compute coverage: branch not found \u2014 skipping Layer 1."
        )
        assert result.file_verdicts == []
        assert result.short_circuit is False

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_diff_cover_failure_without_a_cause_still_reads_cleanly(self, mock_cov, tmp_path):
        mock_cov.return_value = (-1.0, {}, "")
        result = run_layer1([_write_cov(tmp_path)], 80, ["src/a.py"])
        assert result.details == "diff-cover failed to compute coverage \u2014 skipping Layer 1."


class TestZeroPercentCoverageIsMeasured:
    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_zero_percent_is_a_failure_not_a_skip(self, mock_cov, tmp_path):
        mock_cov.return_value = (0.0, {"src/a.py": 0.0}, "")
        result = run_layer1([_write_cov(tmp_path)], 80, ["src/a.py"])
        assert result.verdict == Verdict.FAIL
        assert result.details == "Changed lines: 0.0% covered (threshold: 80%)"

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_sub_one_percent_is_a_failure_not_a_skip(self, mock_cov, tmp_path):
        mock_cov.return_value = (0.5, {"src/a.py": 0.5}, "")
        result = run_layer1([_write_cov(tmp_path)], 80, ["src/a.py"])
        assert result.verdict == Verdict.FAIL
        assert result.file_verdicts[0].verdict == Verdict.FAIL


class TestPerFileVerdictTable:
    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_file_at_the_threshold_passes_with_the_comparison_spelled_out(
        self, mock_cov, tmp_path
    ):
        mock_cov.return_value = (80.0, {"src/a.py": 80.0}, "")
        result = run_layer1([_write_cov(tmp_path)], 80, ["src/a.py"])
        (fv,) = result.file_verdicts
        assert fv.verdict == Verdict.PASS
        assert fv.reason == "80% diff coverage ≥ 80% threshold"

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_file_just_below_the_threshold_fails_with_the_comparison_spelled_out(
        self, mock_cov, tmp_path
    ):
        mock_cov.return_value = (79.0, {"src/a.py": 79.0}, "")
        result = run_layer1([_write_cov(tmp_path)], 80, ["src/a.py"])
        (fv,) = result.file_verdicts
        assert fv.verdict == Verdict.FAIL
        assert fv.reason == "79% diff coverage < 80% threshold"

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_report_headline_gives_the_aggregate_and_the_threshold(self, mock_cov, tmp_path):
        mock_cov.return_value = (91.5, {"src/a.py": 91.5}, "")
        result = run_layer1([_write_cov(tmp_path)], 80, ["src/a.py"])
        assert result.details == "Changed lines: 91.5% covered (threshold: 80%)"

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_every_row_and_the_result_are_attributed_to_layer1(self, mock_cov, tmp_path):
        # One row of each kind: passing, failing, absent from the report,
        # trivial and absent, and in the report with nothing executable.
        cov = tmp_path / "coverage.xml"
        cov.write_text(_clover("src/reported.py"))
        mock_cov.return_value = (60.0, {"src/ok.py": 90.0, "src/low.py": 10.0}, "")
        result = run_layer1(
            [str(cov)],
            80,
            ["src/ok.py", "src/low.py", "src/gone.py", "src/trivial.py", "src/reported.py"],
            trivial_files={"src/trivial.py"},
        )
        rows = {fv.file: fv for fv in result.file_verdicts}
        assert set(rows) == {
            "src/ok.py", "src/low.py", "src/gone.py", "src/trivial.py", "src/reported.py",
        }
        assert {fv.layer for fv in rows.values()} == {"layer1"}
        assert result.layer == "layer1"
        assert rows["src/gone.py"].reason == "not in coverage report"
        assert rows["src/trivial.py"].reason == (
            "no executable lines changed (trivial: whitespace/comments)"
        )
        assert rows["src/reported.py"].reason == (
            "in coverage report, but no executable lines changed"
        )


class TestMultipleCoverageReports:
    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_a_file_reported_by_any_report_is_not_counted_as_uninstrumented(
        self, mock_cov, tmp_path
    ):
        first = tmp_path / "unit.xml"
        first.write_text(_clover("src/a.ts"))
        second = tmp_path / "integration.xml"
        second.write_text(_clover("src/b.ts"))
        mock_cov.return_value = (100.0, {"src/c.ts": 100.0}, "")
        result = run_layer1(
            [str(first), str(second)], 80, ["src/a.ts", "src/b.ts", "src/c.ts"]
        )
        assert result.verdict == Verdict.PASS
        assert result.unmeasurable_files == {"src/a.ts", "src/b.ts"}

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_path_mismatch_in_an_earlier_report_still_warns(self, mock_cov, tmp_path, capsys):
        first = tmp_path / "js-coverage.xml"
        first.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<coverage generated="1700000000" clover="3.2.0"><project timestamp="1">'
            '<file name="b.js" path="/var/www/app/src/b.js">'
            '<line num="1" count="1" type="stmt"/></file>'
            '<file name="a.js" path="/srv/other/src/a.js">'
            '<line num="1" count="1" type="stmt"/></file>'
            "</project></coverage>"
        )
        second = tmp_path / "other.xml"
        second.write_text(_clover("src/unrelated.js"))
        mock_cov.return_value = (100.0, {"src/b.js": 100.0}, "")
        run_layer1([str(first), str(second)], 80, ["src/b.js", "src/a.js"])
        assert "'/srv/other/src/a.js'" in capsys.readouterr().out


class TestNormalizedTempFileCleanup:
    _DOCKER_CLOVER = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<coverage generated="1700000000"><project timestamp="1">'
        '<file name="/var/www/app/lib/Auth.php"><line num="1" type="stmt" count="1"/></file>'
        "</project></coverage>"
    )
    _STDOUT = (
        '{"total_percent_covered": 90.0, '
        '"src_stats": {"lib/Auth.php": {"percent_covered": 90.0}}}'
    )

    @patch("src.layer1_coverage.subprocess.run")
    def test_rewritten_copy_is_removed_and_the_original_report_is_kept(self, mock_run, tmp_path):
        cov = tmp_path / "php-coverage.xml"
        cov.write_text(self._DOCKER_CLOVER)
        seen: list[str] = []

        def fake_run(cmd, **kwargs):
            seen.append(cmd[1])
            return _completed(stdout=self._STDOUT)

        mock_run.side_effect = fake_run
        run_layer1([str(cov)], 80, ["lib/Auth.php"])
        assert seen[0] != str(cov)
        assert not Path(seen[0]).exists()
        assert cov.exists()

    @patch("src.layer1_coverage.subprocess.run")
    def test_unrewritten_report_is_never_deleted(self, mock_run, tmp_path):
        cov = tmp_path / "coverage.xml"
        cov.write_text(_clover("lib/Auth.php"))
        mock_run.return_value = _completed(stdout=self._STDOUT)
        run_layer1([str(cov)], 80, ["lib/Auth.php"])
        assert cov.exists()


class TestNonSourceClassification:
    """Absent-from-report files that are tests, docs or config never fail Layer 1."""

    @pytest.mark.parametrize(
        "path",
        [
            "test/helper.py",  # leading "test" directory
            "TEST/Helper.java",  # case-insensitive
            "src/test/Foo.java",  # nested "/test" directory
            "src/Test/Foo.java",
            "src/my_test_helper.py",  # "test_" anywhere in the name
            "src/MY_TEST_HELPER.py",
        ],
    )
    def test_test_paths_are_not_source(self, path):
        assert _is_non_source(path) is True

    @pytest.mark.parametrize(
        "path",
        [
            "docs/a.md", "notes.txt", "NOTES.TXT", "ci.yml", "ci.YML", "ci.yaml", "ci.YAML",
            "data.json", "data.JSON", "pyproject.toml", "pyproject.TOML", "setup.cfg",
            "setup.CFG", "tox.ini", "tox.INI", "poetry.lock", "poetry.LOCK",
        ],
    )
    def test_doc_and_config_extensions_are_not_source(self, path):
        assert _is_non_source(path) is True

    @pytest.mark.parametrize("path", ["src/auth.py", "lib/Model/User.php", "app/main.go"])
    def test_ordinary_source_files_are_source(self, path):
        assert _is_non_source(path) is False

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_absent_test_and_doc_files_do_not_fail_the_layer(self, mock_cov, tmp_path):
        mock_cov.return_value = (95.0, {"src/auth.py": 95.0}, "")
        result = run_layer1(
            [_write_cov(tmp_path)],
            80,
            ["src/auth.py", "test/helper.py", "src/test/Foo.java", "notes.txt", "ci.yml"],
        )
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
