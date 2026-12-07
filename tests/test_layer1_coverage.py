# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportPrivateUsage=false

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import pytest

from src.layer1_coverage import (
    _DIFF_COVER_TIMEOUT,
    _compute_diff_coverage,
    _extract_stderr_message,
    _is_non_source,
    run_layer1,
)
from src.models import Verdict

_SAMPLE_SRC_STATS_JSON = (
    '{"total_percent_covered": 85.0, '
    '"src_stats": {'
    '"src/auth.py": {"covered_lines": [1,2,3], "violation_lines": [15], "percent_covered": 92.5}, '
    '"src/billing.py": {"covered_lines": [1], "violation_lines": [5,6,7], "percent_covered": 25.0}'
    "}}"
)


# A real Clover report: both files instrumented, so report-presence is provable.
_CLOVER_WITH_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000">
    <file name="src/bruno/types.ts"><metrics statements="0"/></file>
    <file name="src/bruno/request.ts"><metrics statements="12"/></file>
  </project>
</coverage>
"""


# Jest/istanbul clover: basename in name=, qualified path in path=.
_CLOVER_JEST_STYLE = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000">
    <file name="types.ts" path="/home/runner/work/app/app/src/bruno/types.ts">
      <metrics statements="3"/>
    </file>
    <file name="request.ts" path="/home/runner/work/app/app/src/bruno/request.ts">
      <metrics statements="40"/>
    </file>
  </project>
</coverage>
"""


# Jest clover run from a subdirectory: path= is relative to it, not to the repo root.
_CLOVER_JEST_SUBDIR_STYLE = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000" name="All files">
    <file name="ok.js" path="src/ok.js"><line num="1" count="1" type="stmt"/></file>
    <file name="a.js" path="src/a.js"><line num="1" count="1" type="stmt"/></file>
  </project>
</coverage>
"""

# b.js sits under a container root the prefix detector strips; a.js under another root.
_CLOVER_TWO_ROOTS = """<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000" name="All files">
    <file name="b.js" path="/var/www/app/src/b.js"><line num="1" count="1" type="stmt"/></file>
    <file name="a.js" path="{other_root}/src/a.js"><line num="1" count="1" type="stmt"/></file>
  </project>
</coverage>
"""


class TestConstants:
    def test_diff_cover_timeout_value(self):
        assert _DIFF_COVER_TIMEOUT == 60

    def test_diff_cover_timeout_type(self):
        assert isinstance(_DIFF_COVER_TIMEOUT, int)


class TestRunLayer1:
    def test_skip_when_no_coverage_file(self):
        result = run_layer1(coverage_files=[], threshold=80, diff_files=[])
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert result.coverage_details is None

    def test_skip_when_coverage_file_missing(self, tmp_path):
        fake_path = str(tmp_path / "nonexistent.xml")
        result = run_layer1(coverage_files=[fake_path], threshold=80, diff_files=["src/foo.py"])
        assert result.verdict == Verdict.SKIP
        assert result.coverage_details is None

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_pass_when_all_files_above_threshold(self, mock_cov, tmp_path):
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        mock_cov.return_value = (92.5, {"src/auth.py": 92.5}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=80,
            diff_files=["src/auth.py"],
        )
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
        assert result.coverage_details == {"src/auth.py": 92.5}

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_fail_when_any_file_below_threshold(self, mock_cov, tmp_path):
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        per_file = {"src/auth.py": 92.5, "src/billing.py": 25.0}
        mock_cov.return_value = (85.0, per_file, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=80,
            diff_files=["src/auth.py", "src/billing.py"],
        )
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is False
        assert result.coverage_details == per_file
        assert any(
            fv.file == "src/billing.py" and fv.verdict == Verdict.FAIL
            for fv in result.file_verdicts
        )
        assert any(
            fv.file == "src/auth.py" and fv.verdict == Verdict.PASS
            for fv in result.file_verdicts
        )

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_no_short_circuit_when_file_absent_from_src_stats(self, mock_cov, tmp_path):
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        mock_cov.return_value = (92.5, {"src/auth.py": 92.5}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=80,
            diff_files=["src/auth.py", "src/new_feature.py"],
        )
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is False
        assert result.coverage_details == {"src/auth.py": 92.5}
        assert any(
            fv.file == "src/new_feature.py" and fv.verdict == Verdict.FAIL
            for fv in result.file_verdicts
        )
        assert any(
            "not in coverage report" in fv.reason
            for fv in result.file_verdicts
            if fv.file == "src/new_feature.py"
        )

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_trivial_absent_file_passes_not_fails(self, mock_cov, tmp_path):
        # A source file absent from src_stats because its changes are trivial
        # (whitespace/comments) has no executable lines to cover -> it must PASS,
        # not FAIL, and must not block the short-circuit.
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        mock_cov.return_value = (100.0, {"src/auth.py": 100.0}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=80,
            diff_files=["src/auth.py", "src/docs_only.py"],
            trivial_files={"src/docs_only.py"},
        )
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
        trivial_fv = next(
            fv for fv in result.file_verdicts if fv.file == "src/docs_only.py"
        )
        assert trivial_fv.verdict == Verdict.PASS
        assert "no executable lines changed" in trivial_fv.reason

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_non_trivial_absent_file_still_fails(self, mock_cov, tmp_path):
        # An absent file NOT marked trivial is a real coverage gap -> FAIL.
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        mock_cov.return_value = (100.0, {"src/auth.py": 100.0}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=80,
            diff_files=["src/auth.py", "src/new_feature.py"],
            trivial_files={"src/docs_only.py"},  # unrelated file marked trivial
        )
        assert result.verdict == Verdict.FAIL
        assert any(
            fv.file == "src/new_feature.py" and fv.verdict == Verdict.FAIL
            for fv in result.file_verdicts
        )

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_absent_but_present_in_report_passes(self, mock_cov, tmp_path):
        # types.ts is instrumented and reported, but its diff touched only
        # interface members, so diff-cover leaves it out of src_stats. Nothing
        # executable changed -> nothing to cover -> PASS, not a coverage gap.
        cov = tmp_path / "clover.xml"
        cov.write_text(_CLOVER_WITH_TYPES)
        mock_cov.return_value = (100.0, {"src/bruno/request.ts": 100.0}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=95,
            diff_files=["src/bruno/request.ts", "src/bruno/types.ts"],
        )
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
        assert result.unmeasurable_files == {"src/bruno/types.ts"}
        fv = next(f for f in result.file_verdicts if f.file == "src/bruno/types.ts")
        assert fv.verdict == Verdict.PASS
        assert "no executable lines changed" in fv.reason

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_absent_but_in_jest_clover_report_passes(self, mock_cov, tmp_path):
        # Regression, Ostico/bruno-mcp#5: jest writes the basename in name= and
        # the real path in path=. Reading name= alone produced a bare basename,
        # so src/bruno/types.ts read as un-instrumented and FAILed at 100%.
        cov = tmp_path / "clover.xml"
        cov.write_text(_CLOVER_JEST_STYLE)
        mock_cov.return_value = (100.0, {"src/bruno/request.ts": 100.0}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=95,
            diff_files=["src/bruno/request.ts", "src/bruno/types.ts"],
        )
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
        assert result.unmeasurable_files == {"src/bruno/types.ts"}

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_suffix_only_report_path_warns_of_mismatch(self, mock_cov, tmp_path, capsys):
        # Regression, Jest clover, container path, MateCat PR #4927: path= is
        # relative to a subdirectory, so diff-cover cannot match it to the git
        # path even though the report mentions the file.
        cov = tmp_path / "js-coverage.xml"
        cov.write_text(_CLOVER_JEST_SUBDIR_STYLE)
        mock_cov.return_value = (100.0, {"app/src/ok.js": 100.0}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=80,
            diff_files=["app/src/ok.js", "app/src/a.js"],
        )
        out = capsys.readouterr().out
        assert "::warning::Coverage path mismatch: app/src/a.js" in out
        assert "'src/a.js'" in out
        assert result.unmeasurable_files == {"app/src/a.js"}

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_exact_report_path_does_not_warn(self, mock_cov, tmp_path, capsys):
        # Regression guard, Jest clover, container path, MateCat PR #4927: a
        # report path equal to the git path is genuinely "nothing to measure".
        cov = tmp_path / "clover.xml"
        cov.write_text(_CLOVER_WITH_TYPES)
        mock_cov.return_value = (100.0, {"src/bruno/request.ts": 100.0}, "")
        run_layer1(
            coverage_files=[str(cov)],
            threshold=95,
            diff_files=["src/bruno/request.ts", "src/bruno/types.ts"],
        )
        assert "path mismatch" not in capsys.readouterr().out

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_unstripped_foreign_root_warns(self, mock_cov, tmp_path, capsys):
        # Regression, Jest clover, container path, MateCat PR #4927: a second
        # container root survives prefix stripping and never reaches diff-cover.
        cov = tmp_path / "js-coverage.xml"
        cov.write_text(_CLOVER_TWO_ROOTS.format(other_root="/srv/other"))
        mock_cov.return_value = (100.0, {"src/b.js": 100.0}, "")
        run_layer1(coverage_files=[str(cov)], threshold=80, diff_files=["src/b.js", "src/a.js"])
        assert "'/srv/other/src/a.js'" in capsys.readouterr().out

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_report_path_under_checkout_does_not_warn(
        self, mock_cov, tmp_path, monkeypatch, capsys
    ):
        # Regression guard, Jest clover, container path, MateCat PR #4927: an
        # absolute path under the checkout resolves in diff-cover, so no warning.
        monkeypatch.chdir(tmp_path)
        cov = tmp_path / "js-coverage.xml"
        cov.write_text(_CLOVER_TWO_ROOTS.format(other_root=tmp_path.resolve().as_posix()))
        mock_cov.return_value = (100.0, {"src/b.js": 100.0}, "")
        run_layer1(coverage_files=[str(cov)], threshold=80, diff_files=["src/b.js", "src/a.js"])
        assert "path mismatch" not in capsys.readouterr().out

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_absent_and_missing_from_report_still_fails(self, mock_cov, tmp_path):
        # Same absence, different cause: the file is nowhere in the report, so
        # it is genuinely un-instrumented. That stays a FAIL.
        cov = tmp_path / "clover.xml"
        cov.write_text(_CLOVER_WITH_TYPES)
        mock_cov.return_value = (100.0, {"src/bruno/request.ts": 100.0}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=95,
            diff_files=["src/bruno/request.ts", "src/bruno/untracked.ts"],
        )
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is False
        assert result.unmeasurable_files == set()
        fv = next(f for f in result.file_verdicts if f.file == "src/bruno/untracked.ts")
        assert fv.verdict == Verdict.FAIL
        assert fv.reason == "not in coverage report"

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_pass_exactly_at_threshold(self, mock_cov, tmp_path):
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        mock_cov.return_value = (80.0, {"src/auth.py": 80.0}, "")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=80,
            diff_files=["src/auth.py"],
        )
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_skip_when_diff_cover_returns_negative(self, mock_cov, tmp_path):
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        mock_cov.return_value = (-1.0, {}, "branch not found")
        result = run_layer1(
            coverage_files=[str(cov)],
            threshold=80,
            diff_files=["src/auth.py"],
        )
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False
        assert "diff-cover failed" in result.details
        assert "branch not found" in result.details
        assert result.coverage_details is None

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_coverage_details_populated_on_pass(self, mock_cov, tmp_path):
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        per_file = {"src/a.py": 95.0, "src/b.py": 88.0}
        mock_cov.return_value = (91.5, per_file, "")
        result = run_layer1(
           coverage_files=[str(cov)],
           threshold=80,
           diff_files=["src/a.py", "src/b.py"],
        )
        assert result.coverage_details == per_file

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_non_source_files_ignored_in_per_file_check(self, mock_cov, tmp_path):
        cov = tmp_path / "coverage.xml"
        cov.write_text("<xml/>")
        mock_cov.return_value = (92.0, {"src/auth.py": 92.0}, "")
        result = run_layer1(
           coverage_files=[str(cov)],
           threshold=80,
           diff_files=["src/auth.py", "tests/test_auth.py", "README.md"],
        )
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True

    def test_empty_diff_files_returns_skip(self, tmp_path):
        """When diff_files is empty, L1 returns SKIP regardless of coverage files."""
        cov = tmp_path / "coverage.xml"
        cov.write_text("<coverage></coverage>")
        result = run_layer1([str(cov)], 80, diff_files=[])
        assert result.verdict == Verdict.SKIP
        assert "No source files" in result.details
        assert result.file_verdicts == []
        assert not result.short_circuit

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_no_source_files_in_coverage_message(self, mock_cov, tmp_path):
        """When source files exist in diff_files but NONE appear in the coverage
        report, details should say 'No changed source files found' rather than
        showing a vacuous 100% coverage message."""
        cov = tmp_path / "coverage.xml"
        cov.write_text("""<?xml version="1.0" ?>
<coverage version="7.6" timestamp="1700000000" lines-valid="100"
          lines-covered="100" line-rate="1" branches-covered="0"
          branches-valid="0" branch-rate="0" complexity="0">
    <packages>
        <package name="." line-rate="1" branch-rate="0" complexity="0">
            <classes>
                <class name="other.py" filename="other.py" line-rate="1"
                       branch-rate="0" complexity="0">
                    <lines><line number="1" hits="1"/></lines>
                </class>
            </classes>
        </package>
    </packages>
</coverage>""")
        # diff_files contains a source file not in the coverage report
        mock_cov.return_value = (100.0, {}, "")
        result = run_layer1([str(cov)], 80, diff_files=["src/auth.py"])
        assert result.verdict == Verdict.FAIL  # absent_files not empty, so FAIL
        assert "No changed source files found in coverage report" in result.details
        assert "80%" in result.details


_REAL_DIFF_COVER_TRACEBACK = (
    "/opt/hostedtoolcache/Python/3.12.13/x64/lib/python3.12/site-packages/"
    "diff_cover/diff_cover_tool.py:315: UserWarning: The --json-report option "
    "is deprecated.\n  warnings.warn(\nTraceback (most recent call last):\n"
    "  File \"/opt/.../git_diff.py\", line 70, in diff_committed\n"
    "    return execute(\ndiff_cover.command_runner.CommandError: fatal: "
    "ambiguous argument 'origin/main...HEAD'\n\nThe above exception was the "
    "direct cause of the following exception:\n\nTraceback (most recent call "
    "last):\n  File \"/opt/.../diff_cover_tool.py\", line 364, in main\n"
    "    percent_covered = generate_coverage_report(\nValueError: \n"
    "Could not find the branch to compare to. Does 'origin/main' exist?\n"
    "the `--compare-branch` argument allows you to set a different branch."
)


class TestExtractStderrMessage:
    def test_extracts_final_exception_from_chained_traceback(self):
        result = _extract_stderr_message(_REAL_DIFF_COVER_TRACEBACK)
        assert result.startswith("ValueError:")
        assert "origin/main" in result
        assert "--compare-branch" in result
        assert "Traceback" not in result

    def test_simple_error_message_returned_as_is(self):
        assert _extract_stderr_message("some error text") == "some error text"

    def test_single_exception_line(self):
        result = _extract_stderr_message("FileNotFoundError: diff-cover not found")
        assert result == "FileNotFoundError: diff-cover not found"

    def test_empty_string_returns_empty(self):
        assert _extract_stderr_message("") == ""

    def test_multiline_non_traceback_returns_last_line(self):
        stderr = "warning: something\nactual error here"
        assert _extract_stderr_message(stderr) == "actual error here"


class TestComputeDiffCoverage:
    @patch("src.layer1_coverage.subprocess.run")
    def test_returns_aggregate_and_per_file(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout=_SAMPLE_SRC_STATS_JSON,
            stderr="",
        )
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == 85.0
        assert per_file == {"src/auth.py": 92.5, "src/billing.py": 25.0}
        assert error == ""

    @patch("src.layer1_coverage.subprocess.run")
    def test_returns_negative_and_empty_when_non_zero(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=1,
            stdout="",
            stderr="error",
        )
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == -1.0
        assert per_file == {}
        assert error == "error"

    @patch("src.layer1_coverage.subprocess.run")
    def test_traceback_stderr_extracts_clean_message(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=1,
            stdout="",
            stderr=_REAL_DIFF_COVER_TRACEBACK,
        )
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == -1.0
        assert per_file == {}
        assert error.startswith("ValueError:")
        assert "origin/main" in error
        assert "Traceback" not in error

    @patch("src.layer1_coverage.subprocess.run")
    def test_returns_negative_and_empty_on_timeout(self, mock_run):
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="diff-cover", timeout=60)
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == -1.0
        assert per_file == {}
        assert "timed out" in error.lower() or "timeout" in error.lower()

    @patch("src.layer1_coverage.subprocess.run")
    def test_returns_negative_and_empty_on_invalid_json(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout="not-json",
            stderr="",
        )
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == -1.0
        assert per_file == {}
        assert error  # non-empty error reason

    @patch("src.layer1_coverage.subprocess.run")
    def test_returns_negative_and_empty_when_not_installed(self, mock_run):
        mock_run.side_effect = FileNotFoundError("diff-cover")
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == -1.0
        assert per_file == {}
        assert "diff-cover" in error

    @patch("src.layer1_coverage.subprocess.run")
    def test_handles_missing_src_stats_key(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout='{"total_percent_covered": 50.0}',
            stderr="",
        )
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == 50.0
        assert per_file == {}
        assert error == ""

    @patch("src.layer1_coverage.subprocess.run")
    def test_handles_empty_src_stats(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout='{"total_percent_covered": 0.0, "src_stats": {}}',
            stderr="",
        )
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == 0.0
        assert per_file == {}
        assert error == ""


class TestComputeDiffCoverageMultiFile:
    @patch.dict(os.environ, {}, clear=False)
    @patch("src.layer1_coverage.subprocess.run")
    def test_passes_multiple_files_as_positional_args(self, mock_run):
        os.environ.pop("GITHUB_BASE_REF", None)
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout='{"total_percent_covered": 80.0, "src_stats": {}}',
            stderr="",
        )
        _compute_diff_coverage(["a.xml", "b.xml"])
        cmd = mock_run.call_args[0][0]
        assert cmd == ["diff-cover", "a.xml", "b.xml", "--json-report", "/dev/stdout", "--quiet"]

    @patch.dict(os.environ, {}, clear=False)
    @patch("src.layer1_coverage.subprocess.run")
    def test_single_file_list_works(self, mock_run):
        os.environ.pop("GITHUB_BASE_REF", None)
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout='{"total_percent_covered": 90.0, "src_stats": {}}',
            stderr="",
        )
        total, per_file, error = _compute_diff_coverage(["coverage.xml"])
        assert total == 90.0
        assert per_file == {}
        assert error == ""
        cmd = mock_run.call_args[0][0]
        assert cmd == ["diff-cover", "coverage.xml", "--json-report", "/dev/stdout", "--quiet"]


class TestCompareBranchAutoDetect:
    @patch.dict(os.environ, {"GITHUB_BASE_REF": "develop"})
    @patch("src.layer1_coverage.subprocess.run")
    def test_appends_compare_branch_when_base_ref_set(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout='{"total_percent_covered": 80.0, "src_stats": {}}',
            stderr="",
        )
        _compute_diff_coverage(["coverage.xml"])
        cmd = mock_run.call_args[0][0]
        assert cmd == [
            "diff-cover", "coverage.xml",
            "--json-report", "/dev/stdout", "--quiet",
            "--compare-branch=origin/develop",
        ]

    @patch.dict(os.environ, {"GITHUB_BASE_REF": "main"})
    @patch("src.layer1_coverage.subprocess.run")
    def test_appends_compare_branch_for_main(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout='{"total_percent_covered": 75.0, "src_stats": {}}',
            stderr="",
        )
        _compute_diff_coverage(["coverage.xml"])
        cmd = mock_run.call_args[0][0]
        assert "--compare-branch=origin/main" in cmd

    @patch.dict(os.environ, {}, clear=False)
    @patch("src.layer1_coverage.subprocess.run")
    def test_no_compare_branch_when_base_ref_unset(self, mock_run):
        os.environ.pop("GITHUB_BASE_REF", None)
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout='{"total_percent_covered": 80.0, "src_stats": {}}',
            stderr="",
        )
        _compute_diff_coverage(["coverage.xml"])
        cmd = mock_run.call_args[0][0]
        assert not any(arg.startswith("--compare-branch") for arg in cmd)

    @patch.dict(os.environ, {"GITHUB_BASE_REF": "  "})
    @patch("src.layer1_coverage.subprocess.run")
    def test_no_compare_branch_when_base_ref_blank(self, mock_run):
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout='{"total_percent_covered": 80.0, "src_stats": {}}',
            stderr="",
        )
        _compute_diff_coverage(["coverage.xml"])
        cmd = mock_run.call_args[0][0]
        assert not any(arg.startswith("--compare-branch") for arg in cmd)


class TestRunLayer1MultiFile:
    def test_skip_when_empty_list(self):
        result = run_layer1(coverage_files=[], threshold=80, diff_files=[])
        assert result.verdict == Verdict.SKIP
        assert result.short_circuit is False

    @patch("src.layer1_coverage._compute_diff_coverage")
    def test_filters_missing_files_and_runs_remaining(self, mock_cov, tmp_path):
        real = tmp_path / "real.xml"
        real.write_text("<xml/>")
        mock_cov.return_value = (85.0, {"src/a.py": 85.0}, "")
        result = run_layer1(
            coverage_files=[str(real), str(tmp_path / "missing.xml")],
            threshold=80,
            diff_files=["src/a.py"],
        )
        assert result.verdict == Verdict.PASS
        mock_cov.assert_called_once_with([str(real)])

    def test_skip_when_all_files_missing(self, tmp_path):
        result = run_layer1(
            coverage_files=[str(tmp_path / "nope.xml")],
            threshold=80,
            diff_files=["src/a.py"],
        )
        assert result.verdict == Verdict.SKIP
        assert "not found" in result.details.lower() or "no valid" in result.details.lower()


class TestDockerPathNormalization:
    """Integration tests verifying Layer 1 handles Docker-internal coverage paths."""

    @patch("src.layer1_coverage.subprocess.run")
    def test_clover_docker_paths_produce_normalized_input(self, mock_run, tmp_path):
        """When Clover XML has Docker paths, the normalizer rewrites them
        so diff-cover receives a file with corrected relative paths."""
        cov = tmp_path / "php-coverage.xml"
        cov.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="/var/www/app/lib/Controller/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
    </file>
    <file name="/var/www/app/lib/Model/UserDao.php">
      <line num="5" type="stmt" count="3"/>
    </file>
  </project>
</coverage>""")
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout=(
                '{"total_percent_covered": 90.0, "src_stats": '
                '{"lib/Controller/AuthCookie.php": {"percent_covered": 90.0}}}'
            ),
            stderr="",
        )
        diff_files = ["lib/Controller/AuthCookie.php", "lib/Model/UserDao.php"]
        result = run_layer1([str(cov)], threshold=80, diff_files=diff_files)

        # diff-cover was called with a DIFFERENT file (the normalized temp file)
        cmd = mock_run.call_args[0][0]
        assert cmd[1] != str(cov)
        # The matched file should PASS
        assert any(
            fv.file == "lib/Controller/AuthCookie.php" and fv.verdict == Verdict.PASS
            for fv in result.file_verdicts
        )

    @patch("src.layer1_coverage.subprocess.run")
    def test_already_relative_paths_use_original_file(self, mock_run, tmp_path):
        """When paths are already relative, no temp file is created."""
        cov = tmp_path / "coverage.xml"
        cov.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000">
  <project timestamp="1700000000">
    <file name="lib/AuthCookie.php">
      <line num="10" type="stmt" count="1"/>
    </file>
  </project>
</coverage>""")
        mock_run.return_value = subprocess.CompletedProcess(
            args=["diff-cover"],
            returncode=0,
            stdout=(
                '{"total_percent_covered": 90.0, "src_stats": '
                '{"lib/AuthCookie.php": {"percent_covered": 90.0}}}'
            ),
            stderr="",
        )
        run_layer1([str(cov)], threshold=80, diff_files=["lib/AuthCookie.php"])
        cmd = mock_run.call_args[0][0]
        # Should use original file (no rewriting)
        assert cmd[1] == str(cov)

    @patch("src.layer1_coverage.subprocess.run")
    def test_jest_container_paths_reach_diff_cover_normalized(self, mock_run, tmp_path):
        """Regression, Jest clover, container path, MateCat PR #4927: diff-cover
        must receive path= with the container prefix stripped, so the changed
        file gets its real verdict instead of 'no executable lines changed'."""
        cov = tmp_path / "js-coverage.xml"
        cov.write_text("""<?xml version="1.0" encoding="UTF-8"?>
<coverage generated="1700000000" clover="3.2.0">
  <project timestamp="1700000000" name="All files">
    <file name="a.js" path="/var/www/app/src/a.js">
      <line num="4" count="12" type="stmt"/>
    </file>
  </project>
</coverage>""")
        received: list[str | None] = []

        def fake_run(cmd, **kwargs):
            # The normalized temp file is deleted once run_layer1 returns.
            file_elem = ET.parse(cmd[1]).find(".//file")  # noqa: S314
            received.append(None if file_elem is None else file_elem.get("path"))
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=(
                    '{"total_percent_covered": 90.0, "src_stats": '
                    '{"src/a.js": {"percent_covered": 90.0}}}'
                ),
                stderr="",
            )

        mock_run.side_effect = fake_run
        result = run_layer1([str(cov)], threshold=80, diff_files=["src/a.js"])

        assert received == ["src/a.js"]
        fv = next(f for f in result.file_verdicts if f.file == "src/a.js")
        assert fv.verdict == Verdict.PASS
        assert "no executable lines changed" not in fv.reason


def _completed(
    stdout: str = "", stderr: str | None = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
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
        mock_run.return_value = _completed(stderr=None, returncode=3)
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
