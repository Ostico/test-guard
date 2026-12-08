"""Tests for main orchestrator."""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportPrivateUsage=false, reportUnknownVariableType=false

import contextlib
import dataclasses
import inspect
import json
import os
import re
import runpy
from collections.abc import Callable, Generator, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

import src.main as main_module
from src.config import Config
from src.github_api import GITHUB_API_URL
from src.layer0_mutation import run_layer0 as real_run_layer0
from src.layer1_coverage import run_layer1 as real_run_layer1
from src.layer2_heuristic import run_layer2 as real_run_layer2
from src.main import _get_pr_context, main, run_pipeline
from src.models import FileVerdict, LayerResult, Report, Verdict
from src.publish import WorkflowRun
from src.report_render import _escape_text, format_verdict_report
from src.result_artifact import RESULT_FILE, EvaluationResult, ResultError, read_result
from src.result_artifact import write_result as real_write_result


@pytest.fixture
def base_config():
    return Config(
        github_token="ghp_fake",
        repo="owner/repo",
        pr_number=42,
        event_name="pull_request",
        coverage_files=[],
        coverage_threshold=80,
        test_patterns={
            "python": {"src_pattern": "**/*.py", "test_template": "tests/test_{name}.py"},
        },
        exclude_patterns=["*.md"],
        ai_enabled=True,
        ai_model="openai/gpt-5-mini",
        ai_confidence_threshold=0.7,
        ai_base_url="https://api.openai.com/v1",
        ai_api_key="sk-fake",
    )


def _ai_disabled_config(base: Config) -> Config:
    return Config(
        github_token=base.github_token,
        repo=base.repo,
        pr_number=base.pr_number,
        event_name=base.event_name,
        coverage_files=base.coverage_files,
        coverage_threshold=base.coverage_threshold,
        test_patterns=base.test_patterns,
        exclude_patterns=base.exclude_patterns,
        ai_enabled=False,
        ai_model=base.ai_model,
        ai_confidence_threshold=base.ai_confidence_threshold,
    )


class TestGetPrContext:
    @patch("src.main.get_json")
    @patch("src.main.get_paginated")
    def test_fetches_pr_files_with_pagination(self, mock_get_paginated, mock_get_json, base_config):
        session = MagicMock()
        pr_files = [
            {"filename": f"src/file_{i}.py", "patch": "+change", "status": "modified"}
            for i in range(150)
        ]
        mock_get_paginated.return_value = pr_files
        mock_get_json.side_effect = [
            {"head": {"sha": "sha123"}},
            {
                "tree": [
                    {"path": "src/file_1.py", "type": "blob"},
                    {"path": "tests/test_file_1.py", "type": "blob"},
                    {"path": "src", "type": "tree"},
                ]
            },
        ]

        changed_files, all_repo_files, head_sha, file_diffs, deleted_files = _get_pr_context(
            base_config, session
        )

        mock_get_paginated.assert_called_once_with(
            session,
            "https://api.github.com/repos/owner/repo/pulls/42/files",
        )
        assert mock_get_json.call_args_list == [
            call(session, "https://api.github.com/repos/owner/repo/pulls/42"),
            call(session, "https://api.github.com/repos/owner/repo/git/trees/sha123?recursive=1"),
        ]
        assert len(changed_files) == 150
        assert changed_files[0] == "src/file_0.py"
        assert head_sha == "sha123"
        assert all_repo_files == ["src/file_1.py", "tests/test_file_1.py"]
        assert file_diffs["src/file_149.py"] == "+change"
        assert deleted_files == set()

    @patch("src.main.get_json")
    @patch("src.main.get_paginated")
    def test_extracts_deleted_files(self, mock_get_paginated, mock_get_json, base_config):
        session = MagicMock()
        mock_get_paginated.return_value = [
            {"filename": "src/active.py", "patch": "+ code", "status": "modified"},
            {"filename": "src/removed.py", "patch": "- old", "status": "removed"},
            {"filename": "src/also_removed.py", "status": "removed"},
        ]
        mock_get_json.side_effect = [
            {"head": {"sha": "sha1"}},
            {"tree": []},
        ]

        _, _, _, file_diffs, deleted_files = _get_pr_context(base_config, session)

        assert deleted_files == {"src/removed.py", "src/also_removed.py"}
        # Files without patches still included with empty string
        assert "src/also_removed.py" in file_diffs
        assert file_diffs["src/also_removed.py"] == ""
        assert file_diffs["src/active.py"] == "+ code"

    @patch("src.main.get_json")
    @patch("src.main.get_paginated")
    def test_null_patch_becomes_empty_text(self, mock_get_paginated, mock_get_json, base_config):
        # GitHub sends "patch": null for binary and very large files; later layers
        # read the patch as text.
        mock_get_paginated.return_value = [
            {"filename": "src/huge.py", "patch": None, "status": "modified"},
        ]
        mock_get_json.side_effect = [{"head": {"sha": "sha1"}}, {"tree": []}]

        _, _, _, file_diffs, _ = _get_pr_context(base_config, MagicMock())

        assert file_diffs == {"src/huge.py": ""}


class TestRunPipeline:
    @patch("src.main._get_pr_context")
    @patch("src.main.run_layer1")
    @patch("src.main.report_to_github")
    def test_layer1_pass_short_circuits(self, _mock_report, mock_l1, mock_ctx, base_config):
        mock_ctx.return_value = (
            ["src/auth.py"],
            ["src/auth.py", "tests/test_auth.py"],
            "sha123",
            {"src/auth.py": "+ new"},
            set(),
        )
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)

        report = run_pipeline(base_config)
        assert report is not None
        assert report.overall_verdict == Verdict.PASS
        assert len(report.layers) == 1

    @patch("src.main._get_pr_context")
    @patch("src.main.run_layer1")
    @patch("src.main.run_layer2")
    @patch("src.main.report_to_github")
    def test_layer2_short_circuits_when_ai_disabled(
        self, _mock_report, mock_l2, mock_l1, mock_ctx, base_config
    ):
        config = _ai_disabled_config(base_config)
        mock_ctx.return_value = (
            ["src/payments.py"],
            ["src/payments.py", "tests/test_payments.py"],
            "sha456",
            {"src/payments.py": "+ pay"},
            set(),
        )
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No coverage", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "Matched tests", [], True)

        report = run_pipeline(config)
        assert report is not None

        assert report.overall_verdict == Verdict.PASS
        assert len(report.layers) == 2

    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer2_advisory_when_ai_enabled(
        self, _mock_report, mock_ctx, mock_l1, mock_l2, mock_l3, base_config
    ):
        """When AI enabled, L2 PASS does NOT short-circuit — L3 still runs."""
        mock_ctx.return_value = (
            ["src/auth.py", "tests/test_auth.py"],
            ["src/auth.py", "tests/test_auth.py"],
            "sha123",
            {"src/auth.py": "+ new", "tests/test_auth.py": "+ test"},
            set(),
        )
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No coverage", [], False)
        mock_l2.return_value = LayerResult(
            "layer2", Verdict.PASS, "Matched",
            [FileVerdict("src/auth.py", Verdict.PASS, "matched", "layer2", "tests/test_auth.py")],
            True,
        )
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "AI ok", [], False)

        report = run_pipeline(base_config)
        assert report is not None

        assert len(report.layers) == 3
        mock_l3.assert_called_once()

    @patch("src.main._get_pr_context")
    @patch("src.main.run_layer1")
    @patch("src.main.run_layer2")
    @patch("src.main.report_to_github")
    def test_ai_disabled_skips_layer3(self, _mock_report, mock_l2, mock_l1, mock_ctx, base_config):
        config = _ai_disabled_config(base_config)
        mock_ctx.return_value = (
            ["src/x.py"],
            ["src/x.py"],
            "sha123",
            {"src/x.py": "+ code"},
            set(),
        )
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No cov", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.FAIL, "Missing", [], False)

        report = run_pipeline(config)
        assert report is not None
        assert len(report.layers) == 2

    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_full_pipeline_classifies_files_for_l3(
        self, _mock_report, mock_ctx, mock_l1, mock_l2, mock_l3, base_config
    ):
        """Verify file classification: source/test/excluded correctly split for L3."""
        mock_ctx.return_value = (
            ["src/auth.py", "tests/test_auth.py", "docs/README.md"],
            ["src/auth.py", "tests/test_auth.py", "docs/README.md"],
            "sha123",
            {
                "src/auth.py": "+ login()",
                "tests/test_auth.py": "+ test_login()",
                "docs/README.md": "+ readme change",
            },
            set(),
        )
        mock_l1.return_value = LayerResult(
            "layer1", Verdict.SKIP, "No cov", [], False,
            coverage_details={"src/auth.py": 75.0},
        )
        mock_l2.return_value = LayerResult(
            "layer2", Verdict.WARNING, "Review",
            [FileVerdict("src/auth.py", Verdict.WARNING, "exists", "layer2", "tests/test_auth.py")],
            False,
        )
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "AI ok", [], False)

        run_pipeline(base_config)

        mock_l3.assert_called_once_with(
            source_diffs={"src/auth.py": "+ login()"},
            deleted_files=set(),
            test_diffs={"tests/test_auth.py": "+ test_login()"},
            l2_matched_tests={"src/auth.py": ["tests/test_auth.py"]},
            coverage_details={"src/auth.py": 75.0},
            coverage_threshold=80,
            model="openai/gpt-5-mini",
            # The provider key, never the GitHub token — the two are unrelated
            # now that GitHub Models is retired.
            token="sk-fake",
            base_url="https://api.openai.com/v1",
            reasoning_effort="none",
            temperature=0.1,
            max_output_tokens=8192,
            max_input_tokens=8000,
            confidence_threshold=0.7,
            unmeasurable_files=set(),
        )

    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_deleted_files_forwarded_to_l3(
        self, _mock_report, mock_ctx, mock_l1, mock_l2, mock_l3, base_config
    ):
        mock_ctx.return_value = (
            ["src/old.py", "src/auth.py"],
            ["src/auth.py"],
            "sha123",
            {"src/old.py": "- removed()", "src/auth.py": "+ new()"},
            {"src/old.py"},
        )
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No cov", [], False)
        mock_l2.return_value = LayerResult(
            "layer2", Verdict.FAIL, "Missing",
            [
                FileVerdict("src/old.py", Verdict.FAIL, "no test", "layer2"),
                FileVerdict("src/auth.py", Verdict.FAIL, "no test", "layer2"),
            ],
            False,
        )
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "ok", [], False)

        run_pipeline(base_config)

        call_kwargs = mock_l3.call_args.kwargs
        assert call_kwargs["deleted_files"] == {"src/old.py"}
        assert "src/old.py" in call_kwargs["source_diffs"]
        assert "src/auth.py" in call_kwargs["source_diffs"]

    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_deleted_files_not_sent_to_l1(
        self, _mock_report, mock_ctx, mock_l1, mock_l2, mock_l3, base_config
    ):
        """A removed file has no lines to cover; Layer 1 must never see it."""
        mock_ctx.return_value = (
            ["src/old.py", "src/auth.py"],
            ["src/auth.py"],
            "sha123",
            {"src/old.py": "- removed()", "src/auth.py": "+ new()"},
            {"src/old.py"},
        )
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No cov", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "ok", [], False)
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "ok", [], False)

        run_pipeline(base_config)

        l1_files = mock_l1.call_args.args[2]
        assert l1_files == ["src/auth.py"]
        assert "src/old.py" not in mock_l1.call_args.args[3]

    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_deleted_file_does_not_fail_real_layer2(
        self, _mock_report, mock_ctx, mock_l1, base_config
    ):
        """With AI disabled Layer 2 is the gate. A deleted source file has no
        test to match; it must not turn a PR whose live files are tested into
        a FAIL."""
        config = _ai_disabled_config(base_config)
        mock_ctx.return_value = (
            ["src/old.py", "src/auth.py", "tests/test_auth.py"],
            ["src/auth.py", "tests/test_auth.py"],
            "sha123",
            {
                "src/old.py": "- removed()",
                "src/auth.py": "+ new()",
                "tests/test_auth.py": "+ test_new()",
            },
            {"src/old.py"},
        )
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No cov", [], False)

        report = run_pipeline(config)
        assert report is not None

        l2 = report.layers[1]
        assert [fv.file for fv in l2.file_verdicts] == ["src/auth.py"]
        assert l2.verdict == Verdict.PASS
        assert report.overall_verdict == Verdict.PASS

    @patch("src.main.run_layer2")
    @patch("src.layer1_coverage.extract_reported_files", return_value={"src/auth.py"})
    @patch("src.layer1_coverage._compute_diff_coverage")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_deleted_file_does_not_fail_real_layer1(
        self, _mock_report, mock_ctx, mock_cov, _mock_reported, mock_l2,
        base_config, tmp_path,
    ):
        """End to end through the real Layer 1: a PR that deletes a source file
        and fully covers the rest must short-circuit PASS, not FAIL the deleted
        file as "not in coverage report"."""
        coverage = tmp_path / "coverage.xml"
        coverage.write_text("<coverage/>")
        config = dataclasses.replace(base_config, coverage_files=[str(coverage)])
        mock_ctx.return_value = (
            ["src/old.py", "src/auth.py"],
            ["src/auth.py"],
            "sha123",
            {"src/old.py": "- removed()", "src/auth.py": "+ new()"},
            {"src/old.py"},
        )
        mock_cov.return_value = (100.0, {"src/auth.py": 100.0}, "")

        report = run_pipeline(config)
        assert report is not None

        l1 = report.layers[0]
        assert l1.verdict == Verdict.PASS
        assert l1.short_circuit is True
        assert [fv.file for fv in l1.file_verdicts] == ["src/auth.py"]
        assert len(report.layers) == 1
        mock_l2.assert_not_called()

    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_l2_matched_tests_built_from_file_verdicts(
        self, _mock_report, mock_ctx, mock_l1, mock_l2, mock_l3, base_config
    ):
        mock_ctx.return_value = (
            ["src/auth.py", "src/billing.py", "tests/test_auth.py"],
            ["src/auth.py", "src/billing.py", "tests/test_auth.py"],
            "sha123",
            {
                "src/auth.py": "+ a",
                "src/billing.py": "+ b",
                "tests/test_auth.py": "+ t",
            },
            set(),
        )
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult(
            "layer2", Verdict.FAIL, "",
            [
                FileVerdict("src/auth.py", Verdict.PASS, "matched", "layer2", "tests/test_auth.py"),
                FileVerdict("src/billing.py", Verdict.FAIL, "no test", "layer2", None),
            ],
            False,
        )
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "", [], False)

        run_pipeline(base_config)

        call_kwargs = mock_l3.call_args.kwargs
        # A source now maps to the LIST of its matched tests (empty if none).
        assert call_kwargs["l2_matched_tests"] == {
            "src/auth.py": ["tests/test_auth.py"],
            "src/billing.py": [],
        }

    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_coverage_details_forwarded_from_l1(
        self, _mock_report, mock_ctx, mock_l1, mock_l2, mock_l3, base_config
    ):
        mock_ctx.return_value = (
            ["src/auth.py", "tests/test_auth.py"],
            ["src/auth.py"],
            "sha123",
            {"src/auth.py": "+ code", "tests/test_auth.py": "+ test"},
            set(),
        )
        cov = {"src/auth.py": 92.0}
        mock_l1.return_value = LayerResult(
            "layer1", Verdict.SKIP, "", [], False, coverage_details=cov,
        )
        mock_l2.return_value = LayerResult(
            "layer2", Verdict.FAIL, "",
            [FileVerdict("src/auth.py", Verdict.FAIL, "no match", "layer2")],
            False,
        )
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "", [], False)

        run_pipeline(base_config)

        assert mock_l3.call_args.kwargs["coverage_details"] == cov


def _mutation_config(base: Config, **changes: object) -> Config:
    return dataclasses.replace(
        base, mutation_reports=["mutation.json", "reports/*.json"], mutation_threshold=75, **changes
    )


def _layer0_args(mock_l0: MagicMock) -> dict[str, object]:
    """run_layer0's arguments by parameter name, however main passes them."""
    return _bound_args(real_run_layer0, mock_l0)


class TestLayer0Pipeline:
    """Layer 0 (mutation evidence) runs before Layer 1, only when mutation-report is set."""

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_no_mutation_report_no_layer0(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)

        report = run_pipeline(base_config)
        assert report is not None

        mock_l0.assert_not_called()
        assert [lr.layer for lr in report.layers] == ["layer1"]

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_fail_stops_pipeline(self, mock_report, mock_ctx, mock_l1, mock_l0, base_config):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        l0 = LayerResult("layer0", Verdict.FAIL, "covered MSI 50.0%", [], True)
        mock_l0.return_value = l0

        report = run_pipeline(_mutation_config(base_config))
        assert report is not None

        mock_l1.assert_not_called()
        mock_report.assert_called_once_with(report, "ghp_fake", "owner/repo", 42, "sha123")
        assert report.layers == [l0]
        assert report.overall_verdict == Verdict.FAIL

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_runs_before_layer1_and_continues(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l0.return_value = LayerResult("layer0", Verdict.WARNING, "one file low", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)

        report = run_pipeline(_mutation_config(base_config))
        assert report is not None

        mock_l1.assert_called_once()
        assert [lr.layer for lr in report.layers] == ["layer0", "layer1"]
        assert report.overall_verdict == Verdict.WARNING

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_is_called_before_layer1(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        order: list[str] = []
        mock_l0.side_effect = lambda *a, **k: (
            order.append("layer0") or LayerResult("layer0", Verdict.PASS, "", [], False)
        )
        mock_l1.side_effect = lambda *a, **k: (
            order.append("layer1") or LayerResult("layer1", Verdict.PASS, "", [], True)
        )

        run_pipeline(_mutation_config(base_config))

        assert order == ["layer0", "layer1"]

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_gets_layer1_files_only(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        mock_ctx.return_value = (
            ["src/a.py", "tests/test_a.py", "docs/x.md", "src/old.py"],
            ["src/a.py", "tests/test_a.py", "docs/x.md"],
            "sha123",
            {
                "src/a.py": "+ a",
                "tests/test_a.py": "+ test_a",
                "docs/x.md": "+ doc",
                "src/old.py": "- old",
            },
            {"src/old.py"},
        )
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        mock_l0.assert_called_once()
        assert _layer0_args(mock_l0) == {
            "report_patterns": ["mutation.json", "reports/*.json"],
            "threshold": 75,
            "file_diffs": {"src/a.py": "+ a"},
            "mutation_paths": [],
        }

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_gets_the_mutation_paths(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)
        paths = ["src/**/*.py", "lib/*.py"]

        run_pipeline(_mutation_config(base_config, mutation_paths=paths))

        mock_l0.assert_called_once()
        assert _layer0_args(mock_l0)["mutation_paths"] == ["src/**/*.py", "lib/*.py"]

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_mutation_paths_without_a_report_do_not_run_layer0(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)
        config = dataclasses.replace(base_config, mutation_paths=["src/**/*.py"])

        report = run_pipeline(config)
        assert report is not None

        mock_l0.assert_not_called()
        assert [lr.layer for lr in report.layers] == ["layer1"]

    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_missing_report_with_no_change_under_the_paths_skips_layer0_and_goes_on(
        self, _mock_report, mock_ctx, mock_l1, base_config, tmp_path
    ):
        # The real Layer 0: a missing report on a PR that changes nothing under the paths.
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)
        config = dataclasses.replace(
            base_config,
            mutation_reports=[str(tmp_path / "none" / "*.json")],
            mutation_paths=["lib/**/*.py"],
        )

        with patch("src.main.local_patches", return_value={}):
            report = run_pipeline(config)
        assert report is not None

        assert [lr.layer for lr in report.layers] == ["layer0", "layer1"]
        assert report.layers[0].verdict == Verdict.SKIP
        assert report.layers[0].details == (
            "No mutation report, and the pull request changes no line under lib/**/*.py"
        )

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_gets_the_patch_text_of_each_source_file(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        patch_a = "@@ -1,2 +1,3 @@\n x = 1\n+y = 2\n z = 3"
        patch_b = "@@ -10,0 +11,1 @@\n+def b(): ..."
        mock_ctx.return_value = (
            ["src/a.py", "src/b.py"],
            ["src/a.py", "src/b.py"],
            "sha123",
            {"src/a.py": patch_a, "src/b.py": patch_b},
            set(),
        )
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _layer0_args(mock_l0)["file_diffs"] == {"src/a.py": patch_a, "src/b.py": patch_b}

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_gets_empty_patch_for_source_file_without_one(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        mock_ctx.return_value = (
            ["src/a.py", "src/big.py"],
            ["src/a.py", "src/big.py"],
            "sha123",
            {"src/a.py": "+ a"},
            set(),
        )
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _layer0_args(mock_l0)["file_diffs"] == {"src/a.py": "+ a", "src/big.py": ""}

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_skips_files_matching_exclude_patterns(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        config = _mutation_config(base_config, exclude_patterns=["src/generated/*", "*_pb2.py"])
        mock_ctx.return_value = (
            ["src/a.py", "src/generated/api.py", "src/proto/user_pb2.py"],
            ["src/a.py", "src/generated/api.py", "src/proto/user_pb2.py"],
            "sha123",
            {"src/a.py": "+ a", "src/generated/api.py": "+ g", "src/proto/user_pb2.py": "+ p"},
            set(),
        )
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(config)

        assert _layer0_args(mock_l0)["file_diffs"] == {"src/a.py": "+ a"}

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_still_runs_with_no_source_files(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        """mutation-report set but only docs changed: Layer 0 judges an empty set."""
        mock_ctx.return_value = (
            ["docs/x.md"],
            ["docs/x.md"],
            "sha123",
            {"docs/x.md": "+ d"},
            set(),
        )
        mock_l0.return_value = LayerResult("layer0", Verdict.SKIP, "nothing to judge", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _layer0_args(mock_l0)["file_diffs"] == {}

    @patch("src.main.run_layer0")
    @patch("src.main.get_json")
    @patch("src.main.get_paginated")
    @patch("src.main.run_layer1")
    @patch("src.main.report_to_github")
    def test_layer0_gets_the_new_path_of_a_renamed_file(
        self, _mock_report, mock_l1, mock_get_paginated, mock_get_json, mock_l0, base_config
    ):
        mock_get_paginated.return_value = [
            {
                "filename": "src/new_name.py",
                "previous_filename": "src/old_name.py",
                "status": "renamed",
                "patch": "+ moved",
            },
        ]
        mock_get_json.side_effect = [
            {"head": {"sha": "sha123"}},
            {"tree": [{"path": "src/new_name.py", "type": "blob"}]},
        ]
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _layer0_args(mock_l0)["file_diffs"] == {"src/new_name.py": "+ moved"}

    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_skip_does_not_stop_pipeline(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l0.return_value = LayerResult("layer0", Verdict.SKIP, "no mutants", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)

        report = run_pipeline(_mutation_config(base_config))
        assert report is not None

        mock_l1.assert_called_once()
        assert [lr.layer for lr in report.layers] == ["layer0", "layer1"]
        assert report.overall_verdict == Verdict.PASS

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_warning_is_not_hidden_by_layer3_pass(
        self,
        _mock_report,
        mock_ctx,
        mock_l1,
        mock_l2,
        mock_l3,
        mock_l0,
        _mock_summary,
        base_config,
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l0.return_value = LayerResult("layer0", Verdict.WARNING, "one file low", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No cov", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "Matched", [], False)
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "AI ok", [], False)

        report = run_pipeline(_mutation_config(base_config))
        assert report is not None

        assert [lr.layer for lr in report.layers] == ["layer0", "layer1", "layer2", "layer3"]
        assert report.overall_verdict == Verdict.WARNING

    @patch("src.main.format_report", return_value="formatted report")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    @patch("src.main.parse_config")
    def test_layer0_fail_exits_nonzero(
        self,
        mock_parse_config,
        _mock_report,
        mock_ctx,
        mock_l1,
        mock_l0,
        _mock_format,
        base_config,
    ):
        mock_parse_config.return_value = _mutation_config(base_config)
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l0.return_value = LayerResult("layer0", Verdict.FAIL, "covered MSI 50.0%", [], True)

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        mock_l1.assert_not_called()

    @patch("src.main.local_patches")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_gets_the_local_patch_over_githubs(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, mock_local, base_config
    ):
        mock_ctx.return_value = (
            ["src/a.py"],
            ["src/a.py"],
            "sha123",
            {"src/a.py": "@@ -1 +1 @@\n-x\n+github"},
            set(),
        )
        mock_local.return_value = {"src/a.py": "@@ -3 +3 @@\n-x\n+local"}
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _layer0_args(mock_l0)["file_diffs"] == {"src/a.py": "@@ -3 +3 @@\n-x\n+local"}

    @patch("src.main.local_patches")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_keeps_githubs_patch_for_a_file_the_local_diff_lacks(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, mock_local, base_config
    ):
        mock_ctx.return_value = (
            ["src/a.py", "src/renamed.py", "src/big.py"],
            ["src/a.py", "src/renamed.py", "src/big.py"],
            "sha123",
            {"src/a.py": "+ github a", "src/renamed.py": "+ github renamed"},
            set(),
        )
        mock_local.return_value = {"src/a.py": "+ local a"}
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _layer0_args(mock_l0)["file_diffs"] == {
            "src/a.py": "+ local a",
            "src/renamed.py": "+ github renamed",
            "src/big.py": "",
        }

    @patch("src.main.local_patches")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_keeps_every_github_patch_when_the_local_diff_fails(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, mock_local, base_config
    ):
        mock_ctx.return_value = (
            ["src/a.py", "src/b.py", "src/big.py"],
            ["src/a.py", "src/b.py", "src/big.py"],
            "sha123",
            {"src/a.py": "+ github a", "src/b.py": "+ github b"},
            set(),
        )
        mock_local.return_value = None
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _layer0_args(mock_l0)["file_diffs"] == {
            "src/a.py": "+ github a",
            "src/b.py": "+ github b",
            "src/big.py": "",
        }

    @patch("src.main.local_patches")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer0_judges_only_source_files_from_the_local_diff(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, mock_local, base_config
    ):
        mock_ctx.return_value = (
            ["src/a.py", "tests/test_a.py"],
            ["src/a.py", "tests/test_a.py"],
            "sha123",
            {"src/a.py": "+ github a", "tests/test_a.py": "+ github test"},
            set(),
        )
        mock_local.return_value = {
            "src/a.py": "+ local a",
            "tests/test_a.py": "+ local test",
            "src/not_in_pr.py": "+ local other",
            "docs/x.md": "+ local doc",
        }
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _layer0_args(mock_l0)["file_diffs"] == {"src/a.py": "+ local a"}

    @patch.dict(os.environ, {"GITHUB_BASE_REF": "  develop "})
    @patch("src.main.local_patches", return_value=None)
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_local_patches_gets_the_stripped_base_ref(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, mock_local, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        mock_local.assert_called_once_with("develop")

    @patch("src.main.local_patches", return_value=None)
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_local_patches_gets_an_empty_base_ref_without_github_base_ref(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, mock_local, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        mock_local.assert_called_once_with("")

    @patch.dict(os.environ, {"GITHUB_BASE_REF": "develop"})
    @patch("src.main.local_patches")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_local_patches_is_not_called_without_mutation_reports(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, mock_local, base_config
    ):
        mock_ctx.return_value = (["src/a.py"], ["src/a.py"], "sha123", {"src/a.py": "+ a"}, set())
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(base_config)

        mock_local.assert_not_called()
        mock_l0.assert_not_called()

    @patch("src.main.local_patches")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer1_trivial_files_come_from_githubs_patches(
        self, _mock_report, mock_ctx, mock_l1, mock_l0, mock_local, base_config
    ):
        mock_ctx.return_value = (
            ["src/a.py", "src/b.py"],
            ["src/a.py", "src/b.py"],
            "sha123",
            {"src/a.py": "+# only a comment", "src/b.py": "+b = compute()"},
            set(),
        )
        mock_local.return_value = {
            "src/a.py": "@@ -0,0 +1 @@\n+a = compute()",
            "src/b.py": "@@ -0,0 +1 @@\n+# only a comment",
        }
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "", [], True)

        run_pipeline(_mutation_config(base_config))

        assert _bound_args(real_run_layer1, mock_l1)["trivial_files"] == {"src/a.py"}

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.local_patches")
    @patch("src.main.run_layer0")
    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    def test_layer3_gets_githubs_patches(
        self,
        _mock_report,
        mock_ctx,
        mock_l1,
        mock_l2,
        mock_l3,
        mock_l0,
        mock_local,
        _mock_summary,
        base_config,
    ):
        mock_ctx.return_value = (
            ["src/a.py", "tests/test_a.py"],
            ["src/a.py", "tests/test_a.py"],
            "sha123",
            {"src/a.py": "+ github a", "tests/test_a.py": "+ github test"},
            set(),
        )
        mock_local.return_value = {"src/a.py": "+ local a", "tests/test_a.py": "+ local test"}
        mock_l0.return_value = LayerResult("layer0", Verdict.PASS, "", [], False)
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No cov", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "Matched", [], False)
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "AI ok", [], False)

        run_pipeline(_mutation_config(base_config))

        kwargs = mock_l3.call_args.kwargs
        assert (kwargs["source_diffs"], kwargs["test_diffs"]) == (
            {"src/a.py": "+ github a"},
            {"tests/test_a.py": "+ github test"},
        )


class TestMainEntryPoint:
    def _config(self, *, event_name: str = "pull_request", pr_number: int | None = 42) -> Config:
        return Config(
            github_token="ghp_fake",
            repo="owner/repo",
            pr_number=pr_number,
            event_name=event_name,
            coverage_files=[],
            coverage_threshold=80,
            test_patterns={
                "python": {"src_pattern": "**/*.py", "test_template": "tests/test_{name}.py"},
            },
            exclude_patterns=["*.md"],
            ai_enabled=True,
            ai_model="openai/gpt-5-mini",
            ai_confidence_threshold=0.7,
        )

    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_non_pr_event_prints_notice_and_returns(
        self,
        mock_parse_config,
        mock_run_pipeline,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config(event_name="push")

        main()

        mock_run_pipeline.assert_not_called()
        assert "only runs on pull_request events. Skipping" in capsys.readouterr().out

    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_missing_pr_number_exits(self, mock_parse_config, mock_run_pipeline):
        mock_parse_config.return_value = self._config(pr_number=None)

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        mock_run_pipeline.assert_not_called()

    @patch("src.main.traceback.print_exc")
    @patch("src.main.parse_config")
    def test_config_parse_error_exits(
        self,
        mock_parse_config,
        mock_print_exc,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.side_effect = ValueError("bad config")

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        mock_print_exc.assert_called_once()
        assert "Failed to parse configuration" in capsys.readouterr().out

    @patch("src.main.traceback.print_exc")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_pipeline_error_exits(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_print_exc,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.side_effect = RuntimeError("boom")

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        mock_print_exc.assert_called_once()
        assert "Pipeline failed with an unexpected error" in capsys.readouterr().out

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_pipeline_fail_verdict_exits(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.FAIL, "fail", [], False)]
        )
        mock_format_report.return_value = "formatted report"

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_pipeline_warning_verdict_prints_warning(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.WARNING, "warn", [], False)]
        )
        mock_format_report.return_value = "formatted warning report"

        main()

        output = capsys.readouterr().out
        assert "formatted warning report" in output
        assert "Test adequacy warnings found (non-blocking)" in output

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_pipeline_pass_verdict_prints_notice(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.PASS, "ok", [], False)]
        )
        mock_format_report.return_value = "formatted pass report"

        main()

        output = capsys.readouterr().out
        assert "formatted pass report" in output
        assert "Test adequacy check passed" in output


class TestMainFullReportLogGroup:
    """main() prints the full per-layer report in a collapsible log group, then the verdict."""

    def _config(self, *, event_name: str = "pull_request") -> Config:
        return Config(
            github_token="ghp_fake",
            repo="owner/repo",
            pr_number=42,
            event_name=event_name,
            coverage_files=[],
            coverage_threshold=80,
            test_patterns={
                "python": {"src_pattern": "**/*.py", "test_template": "tests/test_{name}.py"},
            },
            exclude_patterns=["*.md"],
            ai_enabled=True,
            ai_model="openai/gpt-5-mini",
            ai_confidence_threshold=0.7,
        )

    @staticmethod
    def _full_report(verdict: Verdict) -> Report:
        return Report(
            layers=[
                LayerResult("layer1", Verdict.FAIL, "Changed lines: 45% covered", [], False),
                LayerResult(
                    "layer2",
                    Verdict.PASS,
                    "File matching: 1 pass",
                    [FileVerdict("src/auth.py", Verdict.PASS, "Test modified", "layer2")],
                    False,
                ),
                LayerResult("layer3", verdict, "AI verdict", [], False),
            ]
        )

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_full_report_printed_in_log_group(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.WARNING, "warn", [], False)]
        )
        mock_format_report.return_value = "formatted warning report"

        main()

        output = capsys.readouterr().out
        assert "::group::Test-Guard full report" in output
        assert (
            output.index("::group::Test-Guard full report")
            < output.index("formatted warning report")
            < output.index("::endgroup::")
        )

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_workflow_commands_are_suspended_around_the_report(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        """A PR-controlled line such as '::add-mask::x' in the report must not run."""
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.WARNING, "warn", [], False)]
        )
        mock_format_report.return_value = "row\n::add-mask::secret\n::endgroup::"

        main()

        lines = capsys.readouterr().out.splitlines()
        stop = next(i for i, ln in enumerate(lines) if ln.startswith("::stop-commands::"))
        token = lines[stop].removeprefix("::stop-commands::")
        assert len(token) >= 32
        resume = lines.index(f"::{token}::")
        assert lines.index("::group::Test-Guard full report") < stop
        assert stop < lines.index("::add-mask::secret") < resume
        # The injected ::endgroup:: is inert; the real one comes after the resume line.
        assert lines[resume + 1] == "::endgroup::"

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_resume_token_differs_between_runs(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.PASS, "ok", [], False)]
        )
        mock_format_report.return_value = "report"
        tokens = []
        for _ in range(2):
            main()
            out = capsys.readouterr().out.splitlines()
            tokens.append(next(ln for ln in out if ln.startswith("::stop-commands::")))
        assert tokens[0] != tokens[1]

    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_real_full_report_with_every_layer_sits_between_group_markers(
        self,
        mock_parse_config,
        mock_run_pipeline,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = self._full_report(Verdict.WARNING)

        main()

        output = capsys.readouterr().out
        group = output[
            output.index("::group::Test-Guard full report") : output.index("::endgroup::")
        ]
        assert "Coverage Analysis" in group
        assert "Test File Matching" in group
        assert "Per-File Evaluation" in group
        assert "src/auth.py" in group
        assert "**Result:" in group

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_group_markers_are_on_their_own_lines_and_close_once(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.PASS, "ok", [], False)]
        )
        mock_format_report.return_value = "formatted pass report"

        main()

        lines = capsys.readouterr().out.splitlines()
        assert lines.count("::group::Test-Guard full report") == 1
        assert lines.count("::endgroup::") == 1

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_pass_notice_is_printed_after_the_group_closes(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.PASS, "ok", [], False)]
        )
        mock_format_report.return_value = "formatted pass report"

        main()

        output = capsys.readouterr().out
        assert output.index("::endgroup::") < output.index("::notice::Test adequacy check passed")

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_warning_annotation_is_printed_after_the_group_closes(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.WARNING, "warn", [], False)]
        )
        mock_format_report.return_value = "formatted warning report"

        main()

        output = capsys.readouterr().out
        assert output.index("::endgroup::") < output.index(
            "::warning::Test adequacy warnings found (non-blocking)"
        )

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_fail_annotation_is_printed_after_the_group_closes_and_exit_is_nonzero(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.FAIL, "fail", [], False)]
        )
        mock_format_report.return_value = "formatted fail report"

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        output = capsys.readouterr().out
        assert (
            output.index("::group::Test-Guard full report")
            < output.index("formatted fail report")
            < output.index("::endgroup::")
            < output.index("::error::Test adequacy check FAILED.")
        )

    @patch("src.main.format_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_verdict_annotation_is_not_inside_the_group(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_format_report,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer3", Verdict.WARNING, "warn", [], False)]
        )
        mock_format_report.return_value = "formatted warning report"

        main()

        output = capsys.readouterr().out
        group = output[
            output.index("::group::Test-Guard full report") : output.index("::endgroup::")
        ]
        assert "::warning::" not in group
        assert "::notice::" not in group
        assert "::error::" not in group

    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_non_pr_event_prints_no_group(
        self,
        mock_parse_config,
        mock_run_pipeline,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config(event_name="push")

        main()

        assert "::group::" not in capsys.readouterr().out

    @patch("src.main.traceback.print_exc")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_pipeline_error_prints_no_group(
        self,
        mock_parse_config,
        mock_run_pipeline,
        _mock_print_exc,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = self._config()
        mock_run_pipeline.side_effect = RuntimeError("boom")

        with pytest.raises(SystemExit):
            main()

        assert "::group::" not in capsys.readouterr().out


# --- Split mode: evaluate ---------------------------------------------------------------

_SHA = "0123456789abcdef0123456789abcdef01234567"
_GROUP_OPEN = "::group::Test-Guard full report"
_WRITE_FAILED = "::error::Test-Guard could not write the evaluation result: "
_NON_PR_NOTICE = "::notice::test-guard only runs on pull_request events. Skipping."
_MISSING_PR_ERROR = (
    "::error::Could not determine the PR number from either the event payload "
    "at GITHUB_EVENT_PATH or GITHUB_REF. Nothing was measured, so this is not a "
    "test-adequacy verdict."
)
_PIPELINE_CRASH = "::error::Pipeline failed with an unexpected error."
_CTX = (
    ["src/a.py", "tests/test_a.py"],
    ["src/a.py", "tests/test_a.py"],
    _SHA,
    {"src/a.py": "+ a = 1", "tests/test_a.py": "+ def test_a(): ..."},
    set[str](),
)


def _evaluate_notice(verdict: Verdict) -> str:
    return (
        f"::notice::Test-Guard evaluation verdict: {verdict.name}. "
        "The Test-Guard check run publishes it."
    )


def _evaluate_config(base: Config, result_dir: str = "/unused", **changes: object) -> Config:
    return dataclasses.replace(base, mode="evaluate", result_dir=result_dir, **changes)


def _bound_args(real: Callable[..., LayerResult], mock: MagicMock) -> dict[str, object]:
    """The mock's arguments by the real function's parameter names, however they were passed."""
    bound = inspect.signature(real).bind(*mock.call_args.args, **mock.call_args.kwargs)
    return dict(bound.arguments)


def _report_block(lines: list[str], body: str) -> list[str]:
    """The five lines of the full-report group, with the resume token printed in lines[1]."""
    token = lines[1].removeprefix("::stop-commands::")
    return [_GROUP_OPEN, f"::stop-commands::{token}", body, f"::{token}::", "::endgroup::"]


class TestPrContext:
    def test_fields_in_order(self):
        assert main_module.PrContext._fields == (
            "changed_files",
            "all_repo_files",
            "head_sha",
            "file_diffs",
            "deleted_files",
        )

    @patch("src.main.get_json")
    @patch("src.main.get_paginated")
    def test_get_pr_context_returns_a_pr_context(
        self, mock_get_paginated, mock_get_json, base_config
    ):
        mock_get_paginated.return_value = [
            {"filename": "src/a.py", "patch": "+ a", "status": "modified"},
            {"filename": "src/old.py", "patch": "- o", "status": "removed"},
        ]
        mock_get_json.side_effect = [
            {"head": {"sha": _SHA}},
            {"tree": [{"path": "src/a.py", "type": "blob"}]},
        ]

        ctx = _get_pr_context(base_config, MagicMock())

        assert type(ctx) is main_module.PrContext
        assert ctx == main_module.PrContext(
            changed_files=["src/a.py", "src/old.py"],
            all_repo_files=["src/a.py"],
            head_sha=_SHA,
            file_diffs={"src/a.py": "+ a", "src/old.py": "- o"},
            deleted_files={"src/old.py"},
        )

    @patch("src.main._get_pr_context")
    @patch("src.main.run_layer1")
    @patch("src.main.report_to_github")
    def test_run_pipeline_accepts_a_plain_tuple_from_get_pr_context(
        self, mock_report, mock_l1, mock_ctx, base_config
    ):
        mock_ctx.return_value = _CTX
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)

        report = run_pipeline(base_config)

        mock_report.assert_called_once_with(report, "ghp_fake", "owner/repo", 42, _SHA)


class TestLayer3Due:
    def test_due_when_no_layer_short_circuits(self):
        report = Report(
            layers=[
                LayerResult("layer0", Verdict.WARNING, "", [], False),
                LayerResult("layer1", Verdict.SKIP, "", [], False),
                LayerResult("layer2", Verdict.FAIL, "", [], False),
            ]
        )

        assert main_module._layer3_due(report) is True

    def test_not_due_after_a_layer0_short_circuit(self):
        report = Report(layers=[LayerResult("layer0", Verdict.FAIL, "", [], True)])

        assert main_module._layer3_due(report) is False

    def test_not_due_after_a_layer1_short_circuit(self):
        report = Report(
            layers=[
                LayerResult("layer0", Verdict.PASS, "", [], False),
                LayerResult("layer1", Verdict.PASS, "", [], True),
            ]
        )

        assert main_module._layer3_due(report) is False

    def test_layer2_short_circuit_alone_does_not_block_it(self):
        report = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "", [], False),
                LayerResult("layer2", Verdict.PASS, "", [], True),
            ]
        )

        assert main_module._layer3_due(report) is True


class TestEvaluateLayers:
    """_evaluate runs Layers 0 to 2 as run_pipeline does, and nothing after them."""

    @staticmethod
    def _ctx():
        return main_module.PrContext(
            ["src/a.py", "src/notes.py", "tests/test_a.py", "docs/x.md", "src/old.py"],
            ["src/a.py", "src/notes.py", "tests/test_a.py", "docs/x.md"],
            _SHA,
            {
                "src/a.py": "+ a = 1",
                "src/notes.py": "+# a note",
                "tests/test_a.py": "+ def test_a(): ...",
                "docs/x.md": "+ doc",
                "src/old.py": "- old = 1",
            },
            {"src/old.py"},
        )

    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    def test_layer1_gets_the_live_source_files_and_the_trivial_ones(
        self, mock_l1, mock_l2, base_config
    ):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "", [], False)

        main_module._evaluate(base_config, self._ctx())

        mock_l1.assert_called_once()
        assert _bound_args(real_run_layer1, mock_l1) == {
            "coverage_files": [],
            "threshold": 80,
            "diff_files": ["src/a.py", "src/notes.py"],
            "trivial_files": {"src/notes.py"},
        }

    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    def test_layer2_gets_the_live_files(self, mock_l1, mock_l2, base_config):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "", [], False)

        main_module._evaluate(base_config, self._ctx())

        mock_l2.assert_called_once()
        assert _bound_args(real_run_layer2, mock_l2) == {
            "changed_files": ["src/a.py", "src/notes.py", "tests/test_a.py", "docs/x.md"],
            "all_repo_files": ["src/a.py", "src/notes.py", "tests/test_a.py", "docs/x.md"],
            "patterns": base_config.test_patterns,
            "exclude_patterns": ["*.md"],
        }

    @patch("src.main.run_layer0")
    def test_layer0_gets_the_source_patches(self, mock_l0, base_config):
        mock_l0.return_value = LayerResult("layer0", Verdict.FAIL, "", [], True)

        main_module._evaluate(_mutation_config(base_config), self._ctx())

        mock_l0.assert_called_once()
        assert _layer0_args(mock_l0) == {
            "report_patterns": ["mutation.json", "reports/*.json"],
            "threshold": 75,
            "file_diffs": {"src/a.py": "+ a = 1", "src/notes.py": "+# a note"},
            "mutation_paths": [],
        }

    @patch("src.main.run_layer1")
    @patch("src.main.run_layer0")
    def test_stops_after_a_layer0_short_circuit(self, mock_l0, mock_l1, base_config):
        l0 = LayerResult("layer0", Verdict.FAIL, "covered MSI 50.0%", [], True)
        mock_l0.return_value = l0

        report = main_module._evaluate(_mutation_config(base_config), self._ctx())

        assert report.layers == [l0]
        mock_l1.assert_not_called()

    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main.run_layer0")
    def test_goes_on_after_a_layer0_without_short_circuit(
        self, mock_l0, mock_l1, mock_l2, base_config
    ):
        l0 = LayerResult("layer0", Verdict.WARNING, "one file low", [], False)
        l1 = LayerResult("layer1", Verdict.SKIP, "", [], False)
        l2 = LayerResult("layer2", Verdict.PASS, "", [], False)
        mock_l0.return_value, mock_l1.return_value, mock_l2.return_value = l0, l1, l2

        report = main_module._evaluate(_mutation_config(base_config), self._ctx())

        assert report.layers == [l0, l1, l2]

    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    def test_stops_after_a_layer1_short_circuit(self, mock_l1, mock_l2, base_config):
        l1 = LayerResult("layer1", Verdict.PASS, "92%", [], True)
        mock_l1.return_value = l1

        report = main_module._evaluate(base_config, self._ctx())

        assert report.layers == [l1]
        mock_l2.assert_not_called()

    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    def test_keeps_the_layer2_short_circuit_with_ai_enabled(self, mock_l1, mock_l2, base_config):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "Matched", [], True)

        report = main_module._evaluate(base_config, self._ctx())

        assert [lr.layer for lr in report.layers] == ["layer1", "layer2"]
        assert report.layers[1].short_circuit is True

    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    def test_keeps_the_layer2_short_circuit_with_ai_disabled(self, mock_l1, mock_l2, base_config):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.FAIL, "Missing", [], True)

        report = main_module._evaluate(_ai_disabled_config(base_config), self._ctx())

        assert report.layers[1].short_circuit is True

    @patch("src.main.generate_summary")
    @patch("src.main.run_layer3")
    @patch("src.main.report_to_github")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    def test_runs_no_layer3_no_summary_and_posts_nothing(
        self, mock_l1, mock_l2, mock_report, mock_l3, mock_summary, base_config
    ):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.FAIL, "Missing", [], False)

        main_module._evaluate(base_config, self._ctx())

        assert (mock_l3.call_count, mock_summary.call_count, mock_report.call_count) == (0, 0, 0)


class TestJudge:
    """_judge runs Layer 3 on a report that holds Layers 0 to 2, then attaches the summary."""

    @staticmethod
    def _ctx():
        return main_module.PrContext(
            ["src/auth.py", "src/const.py", "tests/test_auth.py", "docs/README.md", "src/old.py"],
            ["src/auth.py", "src/const.py", "tests/test_auth.py", "docs/README.md"],
            _SHA,
            {
                "src/auth.py": "+ login()",
                "src/const.py": "+ X = 1",
                "tests/test_auth.py": "+ test_login()",
                "docs/README.md": "+ readme",
                "src/old.py": "- old()",
            },
            {"src/old.py"},
        )

    @staticmethod
    def _report() -> Report:
        return Report(
            layers=[
                LayerResult("layer0", Verdict.WARNING, "one file low", [], False),
                LayerResult(
                    "layer1",
                    Verdict.SKIP,
                    "No cov",
                    [],
                    False,
                    coverage_details={"src/auth.py": 75.0},
                    unmeasurable_files={"src/const.py"},
                ),
                LayerResult(
                    "layer2",
                    Verdict.WARNING,
                    "Review",
                    [
                        FileVerdict(
                            "src/auth.py",
                            Verdict.WARNING,
                            "exists",
                            "layer2",
                            "tests/test_auth.py",
                            ("tests/test_auth.py", "tests/it/test_auth.py"),
                        ),
                        FileVerdict("src/const.py", Verdict.FAIL, "no test", "layer2"),
                    ],
                    False,
                ),
            ]
        )

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_runs_layer3_on_the_report_layers_and_the_context(
        self, mock_l3, _mock_summary, base_config
    ):
        mock_l3.return_value = LayerResult("layer3", Verdict.FAIL, "AI", [], False)

        main_module._judge(self._report(), base_config, self._ctx())

        mock_l3.assert_called_once_with(
            source_diffs={
                "src/auth.py": "+ login()",
                "src/const.py": "+ X = 1",
                "src/old.py": "- old()",
            },
            deleted_files={"src/old.py"},
            test_diffs={"tests/test_auth.py": "+ test_login()"},
            l2_matched_tests={
                "src/auth.py": ["tests/test_auth.py", "tests/it/test_auth.py"],
                "src/const.py": [],
            },
            coverage_details={"src/auth.py": 75.0},
            coverage_threshold=80,
            model="openai/gpt-5-mini",
            token="sk-fake",
            base_url="https://api.openai.com/v1",
            reasoning_effort="none",
            temperature=0.1,
            max_output_tokens=8192,
            max_input_tokens=8000,
            confidence_threshold=0.7,
            unmeasurable_files={"src/const.py"},
        )

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_appends_layer3_after_the_existing_layers(self, mock_l3, _mock_summary, base_config):
        l3 = LayerResult("layer3", Verdict.FAIL, "AI", [], False)
        mock_l3.return_value = l3
        report = self._report()
        before = list(report.layers)

        assert main_module._judge(report, base_config, self._ctx()) is None

        assert report.layers == [*before, l3]

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_attaches_the_summary_for_the_pr_files(self, mock_l3, mock_summary, base_config):
        mock_l3.return_value = LayerResult("layer3", Verdict.FAIL, "AI", [], False)
        report = self._report()
        ctx = self._ctx()

        main_module._judge(report, base_config, ctx)

        mock_summary.assert_called_once_with(
            report=report,
            changed_files=ctx.changed_files,
            test_files_in_pr=["tests/test_auth.py"],
            coverage_files_provided=True,  # Layer 1 has coverage details
            model="openai/gpt-5-mini",
            token="sk-fake",
            base_url="https://api.openai.com/v1",
        )
        assert report.summary == "summary"

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_a_file_that_is_neither_source_nor_test_reaches_no_diff(
        self, mock_l3, _mock_summary, base_config
    ):
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "AI", [], False)
        ctx = self._ctx()._replace(
            changed_files=["src/auth.py", "Makefile"],
            file_diffs={"src/auth.py": "+ login()", "Makefile": "+ all:"},
            deleted_files=set[str](),
        )

        main_module._judge(self._report(), base_config, ctx)

        args = mock_l3.call_args.kwargs
        assert (args["source_diffs"], args["test_diffs"]) == ({"src/auth.py": "+ login()"}, {})


class TestSourcePatternDoubleStarReachesTheLayers:
    """A `src/**/*.php` src_pattern counts a file directly in src/ as source for every layer."""

    @staticmethod
    def _config(base: Config) -> Config:
        return dataclasses.replace(
            base,
            test_patterns={
                "php": {"src_pattern": "src/**/*.php", "test_template": "tests/**/{name}Test.php"},
            },
        )

    @staticmethod
    def _ctx():
        return main_module.PrContext(
            ["src/Foo.php"], ["src/Foo.php"], _SHA, {"src/Foo.php": "+ $x = 1;"}, set[str]()
        )

    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    def test_layer1_gets_a_file_directly_in_the_source_dir(
        self, mock_l1, mock_l2, base_config
    ):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "", [], False)

        main_module._evaluate(self._config(base_config), self._ctx())

        assert _bound_args(real_run_layer1, mock_l1)["diff_files"] == ["src/Foo.php"]

    @patch("src.main.local_patches", return_value=None)
    @patch("src.main.run_layer0")
    def test_layer0_gets_a_file_directly_in_the_source_dir(
        self, mock_l0, _mock_local, base_config
    ):
        mock_l0.return_value = LayerResult("layer0", Verdict.FAIL, "", [], True)

        main_module._evaluate(_mutation_config(self._config(base_config)), self._ctx())

        assert _layer0_args(mock_l0)["file_diffs"] == {"src/Foo.php": "+ $x = 1;"}

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_layer3_gets_the_diff_of_a_file_directly_in_the_source_dir(
        self, mock_l3, _mock_summary, base_config
    ):
        mock_l3.return_value = LayerResult("layer3", Verdict.PASS, "AI", [], False)
        report = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "", [], False),
                LayerResult("layer2", Verdict.PASS, "", [], False),
            ]
        )

        main_module._judge(report, self._config(base_config), self._ctx())

        assert mock_l3.call_args.kwargs["source_diffs"] == {"src/Foo.php": "+ $x = 1;"}


class TestScriptEntryPoint:
    @patch("src.config.parse_config", side_effect=ValueError("bad input"))
    def test_running_the_file_as_a_script_calls_main(
        self, _mock_parse, capsys: pytest.CaptureFixture[str]
    ):
        script = Path(main_module.__file__)

        with pytest.raises(SystemExit) as exc_info:
            runpy.run_path(str(script), run_name="__main__")

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == ["::error::Failed to parse configuration."]


class TestPrintFullReport:
    @patch("src.main.format_report", return_value="formatted report")
    def test_prints_the_report_in_a_group_with_commands_stopped(
        self, mock_format, capsys: pytest.CaptureFixture[str]
    ):
        report = Report(layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)])

        main_module._print_full_report(report)

        lines = capsys.readouterr().out.splitlines()
        assert lines == _report_block(lines, "formatted report")
        mock_format.assert_called_once_with(report)

    @patch("src.main.format_report", return_value="formatted report")
    def test_resume_token_is_a_fresh_uuid_hex(self, _mock_format, capsys):
        report = Report(layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)])

        main_module._print_full_report(report)
        main_module._print_full_report(report)

        lines = capsys.readouterr().out.splitlines()
        tokens = [ln.removeprefix("::stop-commands::") for ln in lines if ln.startswith("::stop")]
        assert all(re.fullmatch(r"[0-9a-f]{32}", t) for t in tokens)
        assert tokens[0] != tokens[1]


class TestModeDispatch:
    @patch("src.main.format_report", return_value="formatted report")
    @patch("src.main.run_evaluate")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_mode_all_runs_the_pipeline(
        self, mock_parse_config, mock_run_pipeline, mock_run_evaluate, _mock_format, base_config
    ):
        mock_parse_config.return_value = base_config
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)]
        )

        main()

        mock_run_pipeline.assert_called_once_with(base_config)
        mock_run_evaluate.assert_not_called()

    @patch("src.main._print_full_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_mode_all_prints_the_full_report_through_the_shared_helper(
        self, mock_parse_config, mock_run_pipeline, mock_print, base_config
    ):
        report = Report(layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)])
        mock_parse_config.return_value = base_config
        mock_run_pipeline.return_value = report

        main()

        mock_print.assert_called_once_with(report)

    @patch("src.main.format_report", return_value="formatted report")
    @patch("src.main.run_evaluate")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_mode_evaluate_runs_run_evaluate_not_the_pipeline(
        self, mock_parse_config, mock_run_pipeline, mock_run_evaluate, _mock_format, base_config
    ):
        config = _evaluate_config(base_config)
        mock_parse_config.return_value = config
        mock_run_evaluate.return_value = Report(
            layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)]
        )

        main()

        mock_run_evaluate.assert_called_once_with(config)
        mock_run_pipeline.assert_not_called()

    @patch("src.main.run_publish")
    @patch("src.main.read_workflow_run")
    @patch("src.main.run_evaluate")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_mode_publish_runs_neither_the_pipeline_nor_evaluate(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_run_evaluate,
        mock_read_run,
        mock_run_publish,
        base_config,
    ):
        # A workflow_run event has no PR number: publish must not hit the pull_request checks.
        mock_parse_config.return_value = _publish_config(base_config)
        mock_read_run.return_value = _run()
        mock_run_publish.return_value = None

        main()

        assert (mock_run_pipeline.call_count, mock_run_evaluate.call_count) == (0, 0)
        assert mock_run_publish.call_count == 1


class TestEvaluateMode:
    @patch("src.main.format_report", return_value="formatted report")
    @patch("src.main.create_session")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.report_to_github")
    @patch("src.main.parse_config")
    def test_writes_the_result_and_posts_nothing(
        self,
        mock_parse_config,
        mock_report,
        mock_ctx,
        mock_l1,
        mock_l2,
        _mock_session,
        _mock_format,
        base_config,
        tmp_path,
    ):
        result_dir = str(tmp_path / "result")
        mock_parse_config.return_value = _evaluate_config(base_config, result_dir)
        mock_ctx.return_value = _CTX
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No coverage", [], False)
        mock_l2.return_value = LayerResult(
            "layer2",
            Verdict.FAIL,
            "Missing",
            [FileVerdict("src/a.py", Verdict.FAIL, "no test", "layer2")],
            False,
        )

        main()

        mock_report.assert_not_called()
        assert read_result(result_dir) == EvaluationResult(
            "owner/repo",
            42,
            _SHA,
            Report(
                layers=[
                    LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
                    LayerResult(
                        "layer2",
                        Verdict.FAIL,
                        "Missing",
                        [FileVerdict("src/a.py", Verdict.FAIL, "no test", "layer2")],
                        False,
                    ),
                ]
            ),
        )

    @patch("src.main.write_result")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    def test_hands_write_result_the_result_dir_and_the_report(
        self, mock_ctx, mock_l1, mock_l2, mock_write, base_config
    ):
        config = _evaluate_config(base_config, "/r/out")
        mock_ctx.return_value = _CTX
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "", [], False)

        report = main_module.run_evaluate(config)
        assert report is not None

        mock_write.assert_called_once_with(
            "/r/out", EvaluationResult("owner/repo", 42, _SHA, report)
        )

    @patch("src.main.write_result")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    def test_returns_the_layers_it_ran(self, mock_ctx, mock_l1, mock_l2, _mock_write, base_config):
        l1 = LayerResult("layer1", Verdict.SKIP, "", [], False)
        l2 = LayerResult("layer2", Verdict.PASS, "", [], False)
        mock_ctx.return_value = _CTX
        mock_l1.return_value, mock_l2.return_value = l1, l2

        report = main_module.run_evaluate(_evaluate_config(base_config))
        assert report is not None

        assert report.layers == [l1, l2]

    @patch("src.main.write_result")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.create_session")
    def test_fetches_the_context_with_a_session_for_the_github_token(
        self, mock_session, mock_ctx, mock_l1, _mock_write, base_config
    ):
        config = _evaluate_config(base_config)
        mock_ctx.return_value = _CTX
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)

        main_module.run_evaluate(config)

        mock_session.assert_called_once_with("ghp_fake")
        mock_ctx.assert_called_once_with(config, mock_session.return_value)

    @patch("src.main.generate_summary")
    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    def test_never_runs_layer3(
        self, mock_ctx, mock_l1, mock_l2, mock_l3, mock_summary, base_config, tmp_path
    ):
        # base_config has ai_enabled=True and a key: mode all would run Layer 3 here.
        mock_ctx.return_value = _CTX
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.FAIL, "Missing", [], False)

        main_module.run_evaluate(_evaluate_config(base_config, str(tmp_path)))

        assert (mock_l3.call_count, mock_summary.call_count) == (0, 0)

    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    def test_layer2_short_circuit_is_kept(self, mock_ctx, mock_l1, mock_l2, base_config, tmp_path):
        mock_ctx.return_value = _CTX
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "Matched", [], True)

        main_module.run_evaluate(_evaluate_config(base_config, str(tmp_path)))

        result = read_result(str(tmp_path))
        assert result is not None
        assert [lr.short_circuit for lr in result.report.layers] == [False, True]

    @patch("src.main.run_layer1")
    @patch("src.main.run_layer0")
    @patch("src.main._get_pr_context")
    def test_stops_after_a_layer0_fail(self, mock_ctx, mock_l0, mock_l1, base_config, tmp_path):
        mock_ctx.return_value = _CTX
        mock_l0.return_value = LayerResult("layer0", Verdict.FAIL, "covered MSI 50.0%", [], True)
        config = _evaluate_config(
            base_config,
            str(tmp_path),
            mutation_reports=["mutation.json"],
            mutation_threshold=75,
        )

        main_module.run_evaluate(config)

        result = read_result(str(tmp_path))
        assert result is not None
        assert result.report.layers == [
            LayerResult("layer0", Verdict.FAIL, "covered MSI 50.0%", [], True)
        ]
        mock_l1.assert_not_called()

    @pytest.mark.parametrize("verdict", [Verdict.FAIL, Verdict.WARNING, Verdict.PASS, Verdict.SKIP])
    @patch("src.main.format_report", return_value="formatted report")
    @patch("src.main.run_evaluate")
    @patch("src.main.parse_config")
    def test_exits_0_on_every_verdict(
        self,
        mock_parse_config,
        mock_run_evaluate,
        _mock_format,
        verdict,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        # Every verdict exits 0: the Test-Guard check run made by publish carries it.
        mock_parse_config.return_value = _evaluate_config(base_config)
        mock_run_evaluate.return_value = Report(
            layers=[LayerResult("layer2", verdict, "", [], False)]
        )

        main()

        lines = capsys.readouterr().out.splitlines()
        assert lines == [*_report_block(lines, "formatted report"), _evaluate_notice(verdict)]

    @patch("src.main._print_full_report")
    @patch("src.main.run_evaluate")
    @patch("src.main.parse_config")
    def test_full_report_printed_in_log_group(
        self, mock_parse_config, mock_run_evaluate, mock_print, base_config
    ):
        report = Report(layers=[LayerResult("layer2", Verdict.FAIL, "", [], False)])
        mock_parse_config.return_value = _evaluate_config(base_config)
        mock_run_evaluate.return_value = report

        main()

        mock_print.assert_called_once_with(report)

    @patch("src.main.traceback.print_exc")
    @patch("src.main.run_evaluate")
    @patch("src.main.parse_config")
    def test_crash_exits_1(
        self,
        mock_parse_config,
        mock_run_evaluate,
        mock_print_exc,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = _evaluate_config(base_config)
        mock_run_evaluate.side_effect = RuntimeError("boom")

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == [_PIPELINE_CRASH]
        mock_print_exc.assert_called_once_with()

    @patch("src.main.traceback.print_exc")
    @patch("src.main.write_result")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context")
    @patch("src.main.parse_config")
    def test_result_too_large_exits_1(
        self,
        mock_parse_config,
        mock_ctx,
        mock_l1,
        mock_write,
        _mock_print_exc,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = _evaluate_config(base_config)
        mock_ctx.return_value = _CTX
        mock_l1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)
        mock_write.side_effect = ResultError("the result is larger than 4 MiB")

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == [
            _WRITE_FAILED + "the result is larger than 4 MiB"
        ]

    @patch("src.main.run_evaluate")
    @patch("src.main.parse_config")
    def test_non_pr_event_returns(
        self,
        mock_parse_config,
        mock_run_evaluate,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = _evaluate_config(base_config, event_name="push")

        main()

        assert capsys.readouterr().out.splitlines() == [_NON_PR_NOTICE]
        mock_run_evaluate.assert_not_called()

    @patch("src.main.run_evaluate")
    @patch("src.main.parse_config")
    def test_missing_pr_number_exits_1(
        self,
        mock_parse_config,
        mock_run_evaluate,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = _evaluate_config(base_config, pr_number=None)

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == [_MISSING_PR_ERROR]
        mock_run_evaluate.assert_not_called()


# --- Split mode: publish ----------------------------------------------------------------

_OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"
_RUN_URL = "https://github.com/owner/repo/actions/runs/99"
_NOT_PR_RUN = "::notice::Test-Guard publish skipped: the run was not for a pull request."
_NOT_WORKFLOW_RUN = (
    "::notice::Test-Guard publish skipped: mode publish runs on workflow_run events."
)
_NO_EVENT = "::error::Test-Guard publish could not read the workflow_run event."
_PUBLISH_CRASH = "::error::Publish failed with an unexpected error."
_NO_FAILURE_CHECK = "::warning::Test-Guard could not post the failure check run."
_FAILURE_CHECK_NOT_POSTED = "::error::Test-Guard could not post the failure check run."
_MOVED = (
    "::notice::Test-Guard publish skipped: pull request #7 moved past 0123456; "
    "only a run for its current head publishes."
)
_REJECTED = "Test-Guard result rejected"
_NO_AUTHOR = "AI not run: could not read the pull request author"
_BLOCKED = "AI not run: @author's role is below maintain"
_CTX_MOVED = (*_CTX[:2], _OTHER_SHA, *_CTX[3:])
_PATCHED_IN_MAIN = (
    "create_session",
    "try_get_json",
    "read_result",
    "check_result",
    "head_moved",
    "ai_block_reason",
    "pr_author",
    "report_to_github",
    "_get_pr_context",
    "run_layer3",
    "generate_summary",
    "post_check_run",
)
_REAL_CHECKS = ("check_result", "head_moved", "ai_block_reason", "pr_author")


def _run(**changes: Any) -> WorkflowRun:
    run = WorkflowRun(99, "pull_request", _SHA, "fork/repo", "pusher", _RUN_URL, "pusher")
    return dataclasses.replace(run, **changes)


def _publish_config(base: Config, **changes: Any) -> Config:
    # No PR number: a workflow_run event has none, the result carries it.
    fields: dict[str, Any] = {
        "mode": "publish",
        "event_name": "workflow_run",
        "pr_number": None,
        "result_dir": "/r/out",
        "ai_min_role": "maintain",
    }
    return dataclasses.replace(base, **{**fields, **changes})


def _artifact_report(*, l2_short_circuit: bool = False) -> Report:
    """What an evaluate run uploads: Layers 1 and 2, the second one failing."""
    return Report(
        layers=[
            LayerResult(
                "layer1",
                Verdict.SKIP,
                "No coverage",
                [],
                False,
                coverage_details={"src/a.py": 75.0},
                unmeasurable_files={"src/b.py"},
            ),
            LayerResult(
                "layer2",
                Verdict.FAIL,
                "Missing",
                [
                    FileVerdict(
                        "src/a.py",
                        Verdict.FAIL,
                        "no test",
                        "layer2",
                        "tests/test_a.py",
                        ("tests/test_a.py",),
                    )
                ],
                l2_short_circuit,
            ),
        ]
    )


@contextlib.contextmanager
def _patched_in_main(names: Iterable[str]) -> Generator[SimpleNamespace]:
    """Patch each name in src.main; yield the mocks by bare name (leading "_" dropped).

    A name that src.main does not define raises AttributeError here.
    """
    with contextlib.ExitStack() as stack:
        yield SimpleNamespace(
            **{n.lstrip("_"): stack.enter_context(patch(f"src.main.{n}")) for n in names}
        )


@contextlib.contextmanager
def _publish_env(
    report: Report | None = None, *, real_checks: bool = False
) -> Generator[SimpleNamespace]:
    """Patch every collaborator run_publish uses in src.main; yield the mocks by bare name.

    A name that src.main does not define raises AttributeError here. With
    real_checks, check_result, ai_block_reason and pr_author stay real.
    """
    names = [n for n in _PATCHED_IN_MAIN if not (real_checks and n in _REAL_CHECKS)]
    with _patched_in_main(names) as env:
        env.session = MagicMock(name="session")
        env.create_session.return_value = env.session
        env.pr = {
            "user": {"login": "author"},
            "head": {"sha": _SHA, "repo": {"full_name": "fork/repo"}},
        }
        env.try_get_json.return_value = env.pr
        env.result = EvaluationResult(
            "owner/repo", 7, _SHA, _artifact_report() if report is None else report
        )
        env.read_result.return_value = env.result
        env.get_pr_context.return_value = _CTX
        env.run_layer3.return_value = LayerResult("layer3", Verdict.FAIL, "AI says fail", [], False)
        env.generate_summary.return_value = "summary"
        if not real_checks:
            env.check_result.return_value = None
            env.head_moved.return_value = False
            env.pr_author.return_value = "author"
            env.ai_block_reason.return_value = None
        yield env


class TestPublishMode:
    @pytest.mark.parametrize(
        "event", ["push", "schedule", "workflow_dispatch", "pull_request_target"]
    )
    def test_non_pr_run_is_skipped(self, base_config, capsys, event):
        with _publish_env() as env:
            result = main_module.run_publish(_publish_config(base_config), _run(event=event))

        assert result is None
        assert capsys.readouterr().out.splitlines() == [_NOT_PR_RUN]
        assert env.read_result.call_count == 0
        assert env.post_check_run.call_count == 0
        assert env.report_to_github.call_count == 0

    def test_missing_artifact_posts_a_failure_check(self, base_config, capsys):
        with _publish_env() as env:
            env.read_result.return_value = None
            result = main_module.run_publish(_publish_config(base_config), _run())

        assert result is None
        env.read_result.assert_called_once_with("/r/out")
        env.create_session.assert_called_once_with("ghp_fake")
        env.post_check_run.assert_called_once_with(
            env.session,
            "owner/repo",
            _SHA,
            "failure",
            "Test-Guard evaluation produced no result",
            "The evaluation run uploaded no test-guard-result artifact. "
            f"Evaluation run: {_RUN_URL}",
        )
        assert env.report_to_github.call_count == 0
        assert capsys.readouterr().out == ""

    def test_invalid_artifact_posts_a_failure_check(self, base_config):
        with _publish_env() as env:
            env.read_result.side_effect = ResultError("layers[1].verdict: not a verdict")
            result = main_module.run_publish(_publish_config(base_config), _run())

        assert result is None
        env.post_check_run.assert_called_once_with(
            env.session,
            "owner/repo",
            _SHA,
            "failure",
            _REJECTED,
            "The test-guard-result artifact is not valid: layers[1].verdict: not a verdict. "
            f"Evaluation run: {_RUN_URL}",
        )
        assert env.report_to_github.call_count == 0

    def test_mismatch_posts_a_failure_check_and_no_comment(self, base_config):
        with _publish_env() as env:
            env.check_result.return_value = "the evaluation result names another repository"
            result = main_module.run_publish(_publish_config(base_config), _run())

        assert result is None
        env.post_check_run.assert_called_once_with(
            env.session,
            "owner/repo",
            _SHA,
            "failure",
            _REJECTED,
            "the evaluation result names another repository. "
            f"Evaluation run: {_RUN_URL}",
        )
        assert env.report_to_github.call_count == 0
        assert env.run_layer3.call_count == 0
        assert env.ai_block_reason.call_count == 0

    def test_the_pull_request_is_fetched_and_the_result_checked_against_it(self, base_config):
        run = _run()
        with _publish_env() as env:
            main_module.run_publish(_publish_config(base_config), run)

        env.try_get_json.assert_called_once_with(
            env.session, f"{GITHUB_API_URL}/repos/owner/repo/pulls/7"
        )
        env.check_result.assert_called_once_with(env.result, run, "owner/repo", env.pr)

    @pytest.mark.parametrize(
        "repository, head_sha, reason",
        [
            ("other/repo", _SHA, "the evaluation result names another repository"),
            (
                "owner/repo",
                _OTHER_SHA,
                "the evaluation result is for another commit than the run that produced it",
            ),
        ],
    )
    def test_a_mismatched_result_is_rejected_before_any_api_call(
        self, base_config, repository, head_sha, reason
    ):
        with _publish_env() as env:
            env.read_result.return_value = EvaluationResult(
                repository, 7, head_sha, _artifact_report()
            )
            result = main_module.run_publish(_publish_config(base_config), _run())

        assert result is None
        assert env.try_get_json.call_count == 0
        assert env.check_result.call_count == 0
        assert env.report_to_github.call_count == 0
        env.post_check_run.assert_called_once_with(
            env.session,
            "owner/repo",
            _SHA,
            "failure",
            "Test-Guard result rejected",
            f"{reason}. Evaluation run: {_RUN_URL}",
        )

    @pytest.mark.parametrize("verdict", [Verdict.PASS, Verdict.SKIP])
    def test_ai_disabled_with_nothing_to_summarize_skips_roles_and_publishes(
        self, base_config, verdict
    ):
        # The summary explains a WARNING or a FAIL only: no role check, no context fetch,
        # and a later push to the pull request does not stop this post.
        report = Report(
            layers=[
                LayerResult("layer1", verdict, "", [], False),
                LayerResult("layer2", verdict, "", [], False),
            ]
        )
        with _publish_env(report) as env:
            published = main_module.run_publish(
                _publish_config(base_config, ai_enabled=False), _run()
            )

        assert published is env.result.report
        assert env.ai_block_reason.call_count == 0
        assert env.get_pr_context.call_count == 0
        assert env.generate_summary.call_count == 0
        env.report_to_github.assert_called_once()

    @pytest.mark.parametrize(
        ("files", "coverage_details", "provided"),
        [
            ([], {"src/a.py": 75.0}, True),
            ([], {}, True),
            ([], None, False),
            (["coverage.xml"], None, True),
        ],
    )
    def test_the_summary_knows_whether_the_evaluation_had_coverage(
        self, base_config, files, coverage_details, provided
    ):
        # Publish has no coverage file: the artifact's Layer 1 details show if evaluate had one.
        report = Report(
            layers=[
                LayerResult(
                    "layer1", Verdict.SKIP, "", [], False, coverage_details=coverage_details
                ),
                LayerResult("layer2", Verdict.FAIL, "", [], False),
            ]
        )
        config = _publish_config(base_config, ai_enabled=False, coverage_files=files)
        with _publish_env(report) as env:
            main_module.run_publish(config, _run())

        assert env.generate_summary.call_args.kwargs["coverage_files_provided"] is provided

    def test_an_unreadable_pull_request_is_handed_to_the_check_as_none(self, base_config):
        run = _run()
        with _publish_env() as env:
            env.try_get_json.return_value = None
            main_module.run_publish(_publish_config(base_config), run)

        env.check_result.assert_called_once_with(env.result, run, "owner/repo", None)

    def test_trusted_users_get_layer3_from_api_diffs(self, base_config):
        with _publish_env() as env:
            main_module.run_publish(_publish_config(base_config), _run())

        env.run_layer3.assert_called_once()
        kwargs = env.run_layer3.call_args.kwargs
        # Diffs come from the API (the PrContext); coverage and matched tests from the artifact.
        assert kwargs["source_diffs"] == {"src/a.py": "+ a = 1"}
        assert kwargs["test_diffs"] == {"tests/test_a.py": "+ def test_a(): ..."}
        assert kwargs["deleted_files"] == set()
        assert kwargs["l2_matched_tests"] == {"src/a.py": ["tests/test_a.py"]}
        assert kwargs["coverage_details"] == {"src/a.py": 75.0}
        assert kwargs["unmeasurable_files"] == {"src/b.py"}
        assert kwargs["token"] == "sk-fake"
        assert kwargs["model"] == "openai/gpt-5-mini"
        assert kwargs["coverage_threshold"] == 80

    def test_trusted_users_report_gets_layer3_and_a_summary(self, base_config):
        with _publish_env() as env:
            report = main_module.run_publish(_publish_config(base_config), _run())

        assert report is not None
        assert [lr.layer for lr in report.layers] == ["layer1", "layer2", "layer3"]
        assert report.layers[2] == LayerResult("layer3", Verdict.FAIL, "AI says fail", [], False)
        assert report.layers[1].short_circuit is False
        assert report.summary == "summary"
        assert report.notes == []
        kwargs = env.generate_summary.call_args.kwargs
        assert kwargs["changed_files"] == ["src/a.py", "tests/test_a.py"]
        assert kwargs["test_files_in_pr"] == ["tests/test_a.py"]
        assert kwargs["token"] == "sk-fake"

    def test_layer2_short_circuit_does_not_stop_layer3_when_ai_is_on(self, base_config):
        with _publish_env(_artifact_report(l2_short_circuit=True)) as env:
            report = main_module.run_publish(_publish_config(base_config), _run())

        assert env.run_layer3.call_count == 1
        assert report is not None
        assert report.layers[1].short_circuit is False

    @pytest.mark.parametrize("ai_enabled", [True, False])
    def test_the_context_is_fetched_for_the_result_pr_with_the_publish_session(
        self, base_config, ai_enabled
    ):
        config = _publish_config(base_config, ai_enabled=ai_enabled)
        with _publish_env() as env:
            main_module.run_publish(config, _run())

        env.get_pr_context.assert_called_once_with(
            dataclasses.replace(config, pr_number=7), env.session
        )
        env.create_session.assert_called_once_with("ghp_fake")  # one session, reused

    def test_the_logins_checked_are_the_author_then_the_pusher(self, base_config):
        # The pusher is the actor of the evaluation run; a re-run adds who triggered it.
        run = _run(actor="carol", triggering_actor="bob")
        with _publish_env() as env:
            env.pr_author.return_value = "alice"
            main_module.run_publish(_publish_config(base_config), run)

        env.pr_author.assert_called_once_with(env.pr)
        env.ai_block_reason.assert_called_once_with(
            env.session, "owner/repo", ["alice", "carol", "bob"], "maintain"
        )

    def test_the_same_login_is_handed_over_twice_for_the_role_check_to_dedupe(self, base_config):
        with _publish_env() as env:
            env.pr_author.return_value = "same"
            run = _run(actor="same", triggering_actor="same")
            main_module.run_publish(_publish_config(base_config), run)

        assert env.ai_block_reason.call_args.args[2] == ["same", "same", "same"]

    def test_the_configured_role_is_the_minimum(self, base_config):
        with _publish_env() as env:
            main_module.run_publish(_publish_config(base_config, ai_min_role="read"), _run())

        assert env.ai_block_reason.call_args.args[3] == "read"

    def test_untrusted_user_gets_layer3_skip_and_a_note(self, base_config):
        with _publish_env() as env:
            env.ai_block_reason.return_value = _BLOCKED
            report = main_module.run_publish(_publish_config(base_config), _run())

        assert report is not None
        assert report.layers[2:] == [LayerResult("layer3", Verdict.SKIP, _BLOCKED, [])]
        assert report.notes == [_BLOCKED]
        assert report.summary is None
        # No AI at all: no Layer 3, no summary, no diffs fetched; Layer 2 decides.
        assert env.run_layer3.call_count == 0
        assert env.generate_summary.call_count == 0
        assert env.get_pr_context.call_count == 0
        assert report.overall_verdict == Verdict.FAIL

    def test_untrusted_user_report_is_published(self, base_config):
        with _publish_env() as env:
            env.ai_block_reason.return_value = _BLOCKED
            report = main_module.run_publish(_publish_config(base_config), _run())

        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 7, _SHA)

    def test_unknown_author_gets_layer3_skip_and_a_note(self, base_config):
        with _publish_env() as env:
            env.pr_author.return_value = None
            report = main_module.run_publish(_publish_config(base_config), _run())

        assert report is not None
        assert report.layers[2:] == [LayerResult("layer3", Verdict.SKIP, _NO_AUTHOR, [])]
        assert report.notes == [_NO_AUTHOR]
        assert env.ai_block_reason.call_count == 0
        assert env.run_layer3.call_count == 0
        assert env.generate_summary.call_count == 0
        assert env.get_pr_context.call_count == 0
        assert env.report_to_github.call_count == 1

    @pytest.mark.parametrize("blocked_by", ["role", "unknown-author"])
    def test_ai_disabled_and_blocked_adds_no_layer_note_or_summary(self, base_config, blocked_by):
        with _publish_env() as env:
            if blocked_by == "role":
                env.ai_block_reason.return_value = _BLOCKED
            else:
                env.pr_author.return_value = None
            report = main_module.run_publish(
                _publish_config(base_config, ai_enabled=False), _run()
            )

        assert report is not None
        assert [lr.layer for lr in report.layers] == ["layer1", "layer2"]
        assert report.notes == []
        assert report.summary is None
        assert env.generate_summary.call_count == 0
        assert env.get_pr_context.call_count == 0
        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 7, _SHA)

    def test_ai_disabled_and_not_blocked_summarizes_without_layer3(self, base_config):
        with _publish_env() as env:
            report = main_module.run_publish(
                _publish_config(base_config, ai_enabled=False), _run()
            )

        assert report is not None
        assert [lr.layer for lr in report.layers] == ["layer1", "layer2"]
        assert report.summary == "summary"
        assert report.notes == []
        assert env.run_layer3.call_count == 0
        assert env.generate_summary.call_count == 1
        assert env.generate_summary.call_args.kwargs["changed_files"] == _CTX[0]
        env.ai_block_reason.assert_called_once_with(
            env.session, "owner/repo", ["author", "pusher", "pusher"], "maintain"
        )
        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 7, _SHA)

    def test_ai_disabled_keeps_layer2_as_the_gate(self, base_config):
        with _publish_env() as env:
            report = main_module.run_publish(
                _publish_config(base_config, ai_enabled=False), _run()
            )

        assert report is not None
        assert report.layers[1].short_circuit is False
        assert report.overall_verdict == Verdict.FAIL
        assert env.run_layer3.call_count == 0

    def test_ai_disabled_and_layer2_short_circuit_checks_no_role_and_adds_no_summary(
        self, base_config
    ):
        with _publish_env(_artifact_report(l2_short_circuit=True)) as env:
            report = main_module.run_publish(
                _publish_config(base_config, ai_enabled=False), _run()
            )

        assert report is not None
        assert report.summary is None
        assert report.layers[1].short_circuit is True
        assert env.ai_block_reason.call_count == 0
        assert env.get_pr_context.call_count == 0
        assert env.generate_summary.call_count == 0
        assert env.run_layer3.call_count == 0
        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 7, _SHA)

    @pytest.mark.parametrize("ai_enabled", [True, False])
    def test_no_key_runs_no_ai(self, base_config, ai_enabled):
        config = _publish_config(base_config, ai_enabled=ai_enabled, ai_api_key="")
        with _publish_env() as env:
            report = main_module.run_publish(config, _run())

        assert report is not None
        assert [lr.layer for lr in report.layers] == ["layer1", "layer2"]
        assert report.notes == []
        assert report.summary is None
        assert env.ai_block_reason.call_count == 0
        assert env.get_pr_context.call_count == 0
        assert env.run_layer3.call_count == 0
        assert env.generate_summary.call_count == 0
        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 7, _SHA)

    @pytest.mark.parametrize(
        "layers",
        [
            [LayerResult("layer1", Verdict.PASS, "92%", [], True)],
            [LayerResult("layer0", Verdict.FAIL, "MSI 50%", [], True)],
            [
                LayerResult("layer0", Verdict.WARNING, "one low", [], False),
                LayerResult("layer1", Verdict.PASS, "92%", [], True),
            ],
        ],
        ids=["layer1-pass", "layer0-fail", "layer0-warning-then-layer1-pass"],
    )
    def test_short_circuit_in_artifact_skips_the_role_check(self, base_config, layers):
        report_in = Report(layers=list(layers))
        with _publish_env(report_in) as env:
            report = main_module.run_publish(_publish_config(base_config), _run())

        assert report is report_in
        assert report.layers == layers
        assert report.notes == []
        assert report.summary is None
        assert env.ai_block_reason.call_count == 0
        assert env.pr_author.call_count == 0
        assert env.get_pr_context.call_count == 0
        assert env.run_layer3.call_count == 0
        assert env.generate_summary.call_count == 0
        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 7, _SHA)

    @pytest.mark.parametrize(
        "layers",
        [
            [LayerResult("layer1", Verdict.SKIP, "no cov", [], False)],
            [LayerResult("layer2", Verdict.FAIL, "missing", [], False)],
            [LayerResult("layer0", Verdict.WARNING, "one low", [], False)],
            [
                LayerResult("layer0", Verdict.WARNING, "one low", [], False),
                LayerResult("layer1", Verdict.SKIP, "no cov", [], False),
            ],
        ],
        ids=["no-layer2", "no-layer1", "layer0-only", "layer0-and-layer1"],
    )
    @pytest.mark.parametrize("ai_api_key", ["sk-fake", ""])
    def test_a_result_without_layer1_or_layer2_is_rejected(self, base_config, layers, ai_api_key):
        with _publish_env(Report(layers=list(layers))) as env:
            result = main_module.run_publish(
                _publish_config(base_config, ai_api_key=ai_api_key), _run()
            )

        assert result is None
        env.post_check_run.assert_called_once_with(
            env.session,
            "owner/repo",
            _SHA,
            "failure",
            _REJECTED,
            "The evaluation result lacks the Layer 1 or Layer 2 result. "
            f"Evaluation run: {_RUN_URL}",
        )
        assert env.report_to_github.call_count == 0
        assert env.ai_block_reason.call_count == 0
        assert env.run_layer3.call_count == 0

    @pytest.mark.parametrize("ai_enabled", [True, False])
    def test_head_moved_during_publish_posts_nothing(self, base_config, capsys, ai_enabled):
        with _publish_env() as env:
            env.get_pr_context.return_value = _CTX_MOVED
            result = main_module.run_publish(
                _publish_config(base_config, ai_enabled=ai_enabled), _run()
            )

        assert result is None
        assert capsys.readouterr().out.splitlines() == [_MOVED]
        assert env.report_to_github.call_count == 0
        assert env.post_check_run.call_count == 0
        assert env.run_layer3.call_count == 0
        assert env.generate_summary.call_count == 0

    def test_head_moved_notice_names_the_pr_and_the_run_commit(self, base_config, capsys):
        run = _run(head_sha=_OTHER_SHA)
        with _publish_env() as env:
            env.read_result.return_value = EvaluationResult(
                "owner/repo", 12, _OTHER_SHA, _artifact_report()
            )
            env.get_pr_context.return_value = _CTX  # head _SHA, not the run's
            main_module.run_publish(_publish_config(base_config), run)

        assert capsys.readouterr().out.splitlines() == [
            "::notice::Test-Guard publish skipped: pull request #12 moved past fedcba9; "
            "only a run for its current head publishes."
        ]

    def test_publishes_on_the_run_head_sha(self, base_config):
        with _publish_env() as env:
            env.read_result.return_value = EvaluationResult(
                "owner/repo", 7, _OTHER_SHA, _artifact_report()
            )
            env.get_pr_context.return_value = _CTX_MOVED  # head _OTHER_SHA
            report = main_module.run_publish(
                _publish_config(base_config), _run(head_sha=_OTHER_SHA)
            )

        assert report is not None
        env.report_to_github.assert_called_once_with(
            report, "ghp_fake", "owner/repo", 7, _OTHER_SHA
        )

    def test_publishes_on_the_result_pr_number_not_the_config_one(self, base_config):
        # Layer 1 decided, so Layer 3 is not due: the PR number must still be the result's.
        decided = Report(layers=[LayerResult("layer1", Verdict.PASS, "92%", [], True)])
        with _publish_env() as env:
            env.read_result.return_value = EvaluationResult("owner/repo", 31, _SHA, decided)
            report = main_module.run_publish(_publish_config(base_config, pr_number=5), _run())

        assert report is not None
        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 31, _SHA)

    def test_a_session_is_made_for_the_github_token(self, base_config):
        with _publish_env() as env:
            main_module.run_publish(_publish_config(base_config, github_token="tok"), _run())

        env.create_session.assert_called_with("tok")
        assert env.try_get_json.call_args.args[0] is env.session

    def test_the_real_checks_accept_a_matching_run_and_trusted_users(self, base_config):
        urls: list[str] = []

        def permission(_session: object, url: str, params: object = None) -> dict[str, str]:
            urls.append(url)
            return {"role_name": "admin", "permission": "admin"}

        with (
            _publish_env(real_checks=True) as env,
            patch("src.publish.try_get_json", side_effect=permission),
        ):
            report = main_module.run_publish(_publish_config(base_config), _run())

        assert report is not None
        assert urls == [
            f"{GITHUB_API_URL}/repos/owner/repo/collaborators/author/permission",
            f"{GITHUB_API_URL}/repos/owner/repo/collaborators/pusher/permission",
        ]
        assert env.run_layer3.call_count == 1
        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 7, _SHA)

    def test_the_real_checks_block_a_pusher_below_the_role(self, base_config):
        def permission(_session: object, url: str, params: object = None) -> dict[str, str]:
            role = "read" if url.endswith("/pusher/permission") else "admin"
            return {"role_name": role, "permission": role}

        with (
            _publish_env(real_checks=True) as env,
            patch("src.publish.try_get_json", side_effect=permission),
        ):
            report = main_module.run_publish(_publish_config(base_config), _run())

        assert report is not None
        assert report.notes == ["AI not run: @pusher's role is below maintain"]
        assert env.run_layer3.call_count == 0

    def test_the_real_checks_treat_a_pr_without_an_author_as_untrusted(self, base_config):
        with (
            _publish_env(real_checks=True) as env,
            patch("src.publish.try_get_json", return_value={"role_name": "admin"}),
        ):
            env.pr["user"] = None
            report = main_module.run_publish(_publish_config(base_config), _run())

        assert report is not None
        assert report.notes == [_NO_AUTHOR]
        assert env.run_layer3.call_count == 0

    def test_the_real_check_reason_reaches_the_check_run(self, base_config):
        with _publish_env(real_checks=True) as env:
            env.pr["head"]["repo"]["full_name"] = "other/repo"
            result = main_module.run_publish(_publish_config(base_config), _run())

        assert result is None
        env.post_check_run.assert_called_once_with(
            env.session,
            "owner/repo",
            _SHA,
            "failure",
            _REJECTED,
            "pull request #7 does not come from the repository the run built. "
            f"Evaluation run: {_RUN_URL}",
        )
        assert env.report_to_github.call_count == 0

    def test_a_pr_that_moved_before_the_checks_posts_nothing(self, base_config, capsys):
        # A check run belongs to a commit: a failure on the old head could turn red the
        # check of another pull request at that commit. Only a run for the current head publishes.
        with _publish_env(real_checks=True) as env:
            env.pr["head"]["sha"] = _OTHER_SHA
            result = main_module.run_publish(_publish_config(base_config), _run())

        assert result is None
        assert capsys.readouterr().out.splitlines() == [_MOVED]
        assert env.post_check_run.call_count == 0
        assert env.report_to_github.call_count == 0
        assert env.run_layer3.call_count == 0

    def test_the_move_is_checked_after_the_rejections(self, base_config, capsys):
        run = _run()
        with _publish_env() as env:
            env.head_moved.return_value = True
            result = main_module.run_publish(_publish_config(base_config), run)

        assert result is None
        env.head_moved.assert_called_once_with(env.pr, run)
        assert env.check_result.call_count == 1
        assert capsys.readouterr().out.splitlines() == [_MOVED]
        assert env.post_check_run.call_count == 0
        assert env.ai_block_reason.call_count == 0

    @patch("src.main.post_check_run", return_value=None)
    @patch("src.main.create_session")
    @patch("src.main.read_result", return_value=None)
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_publish_exits_1_when_the_failure_check_cannot_be_posted(
        self,
        mock_parse_config,
        mock_read_run,
        _mock_read_result,
        _mock_session,
        mock_post,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        # The check run carries the verdict: a job that posted none must not end green.
        mock_parse_config.return_value = _publish_config(base_config)
        mock_read_run.return_value = _run()

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert mock_post.call_count == 1
        assert capsys.readouterr().out.splitlines() == [_FAILURE_CHECK_NOT_POSTED]

    # --- main() in mode publish ---

    @pytest.mark.parametrize("event_name", ["pull_request", "push", "unknown"])
    @patch("src.main.run_publish")
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_non_workflow_run_event_returns(
        self,
        mock_parse_config,
        mock_read_run,
        mock_run_publish,
        event_name,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = _publish_config(base_config, event_name=event_name)

        main()

        assert capsys.readouterr().out.splitlines() == [_NOT_WORKFLOW_RUN]
        assert mock_read_run.call_count == 0
        assert mock_run_publish.call_count == 0

    @patch("src.main.run_publish")
    @patch("src.main.read_workflow_run", return_value=None)
    @patch("src.main.parse_config")
    def test_unreadable_event_exits_1(
        self,
        mock_parse_config,
        mock_read_run,
        mock_run_publish,
        base_config,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = _publish_config(base_config)
        monkeypatch.setenv("GITHUB_EVENT_PATH", "/ev/event.json")

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == [_NO_EVENT]
        mock_read_run.assert_called_once_with("/ev/event.json")
        assert mock_run_publish.call_count == 0

    @patch("src.main.run_publish")
    @patch("src.main.read_workflow_run", return_value=None)
    @patch("src.main.parse_config")
    def test_unset_event_path_is_read_as_none(
        self,
        mock_parse_config,
        mock_read_run,
        _mock_run_publish,
        base_config,
        monkeypatch: pytest.MonkeyPatch,
    ):
        mock_parse_config.return_value = _publish_config(base_config)
        monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

        with pytest.raises(SystemExit):
            main()

        mock_read_run.assert_called_once_with(None)

    @patch("src.main.run_publish", return_value=None)
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_hands_the_config_and_the_run_to_run_publish(
        self, mock_parse_config, mock_read_run, mock_run_publish, base_config
    ):
        config, run = _publish_config(base_config), _run()
        mock_parse_config.return_value = config
        mock_read_run.return_value = run

        main()

        mock_run_publish.assert_called_once_with(config, run)

    @patch("src.main._print_full_report")
    @patch("src.main.run_publish")
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_full_report_is_printed_for_a_published_report(
        self, mock_parse_config, mock_read_run, mock_run_publish, mock_print, base_config
    ):
        report = Report(layers=[LayerResult("layer2", Verdict.FAIL, "", [], False)])
        mock_parse_config.return_value = _publish_config(base_config)
        mock_read_run.return_value = _run()
        mock_run_publish.return_value = report

        main()

        mock_print.assert_called_once_with(report)

    @patch("src.main._print_full_report")
    @patch("src.main.run_publish", return_value=None)
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_nothing_is_printed_when_nothing_was_published(
        self,
        mock_parse_config,
        mock_read_run,
        _mock_run_publish,
        mock_print,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = _publish_config(base_config)
        mock_read_run.return_value = _run()

        main()

        assert mock_print.call_count == 0
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("verdict", [Verdict.FAIL, Verdict.WARNING, Verdict.PASS, Verdict.SKIP])
    @patch("src.main.format_report", return_value="formatted report")
    @patch("src.main.run_publish")
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_exit_0_on_a_fail_verdict(
        self,
        mock_parse_config,
        mock_read_run,
        mock_run_publish,
        _mock_format,
        verdict,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        # Every verdict exits 0 and prints only the report: the Test-Guard check run carries it.
        mock_parse_config.return_value = _publish_config(base_config)
        mock_read_run.return_value = _run()
        mock_run_publish.return_value = Report(
            layers=[LayerResult("layer2", verdict, "", [], False)]
        )

        main()

        lines = capsys.readouterr().out.splitlines()
        assert lines == _report_block(lines, "formatted report")

    @patch("src.main.traceback.print_exc")
    @patch("src.main._fail_check")
    @patch("src.main.run_publish", side_effect=RuntimeError("boom"))
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_publish_crash_posts_a_failure_check(
        self,
        mock_parse_config,
        mock_read_run,
        _mock_run_publish,
        mock_fail_check,
        mock_print_exc,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        config, run = _publish_config(base_config), _run()
        mock_parse_config.return_value = config
        mock_read_run.return_value = run

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == [_PUBLISH_CRASH]
        mock_print_exc.assert_called_once_with()
        mock_fail_check.assert_called_once_with(
            config,
            run,
            "Test-Guard publish failed",
            "Publishing crashed; see the publish run log",
        )

    @patch("src.main.traceback.print_exc")
    @patch("src.main.post_check_run")
    @patch("src.main.create_session")
    @patch("src.main.run_publish", side_effect=RuntimeError("boom"))
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_publish_crash_check_run_is_a_failure_on_the_run_head_sha(
        self,
        mock_parse_config,
        mock_read_run,
        _mock_run_publish,
        mock_session,
        mock_post,
        _mock_print_exc,
        base_config,
    ):
        mock_parse_config.return_value = _publish_config(base_config)
        mock_read_run.return_value = _run()

        with pytest.raises(SystemExit):
            main()

        mock_session.assert_called_once_with("ghp_fake")
        mock_post.assert_called_once_with(
            mock_session.return_value,
            "owner/repo",
            _SHA,
            "failure",
            "Test-Guard publish failed",
            f"Publishing crashed; see the publish run log. Evaluation run: {_RUN_URL}",
        )

    @patch("src.main.traceback.print_exc")
    @patch("src.main._fail_check", side_effect=RuntimeError("api down"))
    @patch("src.main.run_publish", side_effect=RuntimeError("boom"))
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_crash_while_posting_the_failure_check_still_exits_1(
        self,
        mock_parse_config,
        mock_read_run,
        _mock_run_publish,
        mock_fail_check,
        _mock_print_exc,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = _publish_config(base_config)
        mock_read_run.return_value = _run()

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == [_PUBLISH_CRASH, _NO_FAILURE_CHECK]
        assert mock_fail_check.call_count == 1

    @patch("src.main.traceback.print_exc")
    @patch("src.main._fail_check")
    @patch("src.main.run_publish", return_value=None)
    @patch("src.main.read_workflow_run")
    @patch("src.main.parse_config")
    def test_no_failure_check_when_publish_does_not_crash(
        self,
        mock_parse_config,
        mock_read_run,
        _mock_run_publish,
        mock_fail_check,
        mock_print_exc,
        base_config,
    ):
        mock_parse_config.return_value = _publish_config(base_config)
        mock_read_run.return_value = _run()

        main()

        assert mock_fail_check.call_count == 0
        assert mock_print_exc.call_count == 0


class TestFailCheck:
    @patch("src.main.post_check_run")
    @patch("src.main.create_session")
    def test_posts_a_failure_check_run_on_the_run_head_sha(
        self, mock_session, mock_post, base_config
    ):
        main_module._fail_check(_publish_config(base_config), _run(), "A title", "The reason")

        mock_session.assert_called_once_with("ghp_fake")
        mock_post.assert_called_once_with(
            mock_session.return_value,
            "owner/repo",
            _SHA,
            "failure",
            "A title",
            f"The reason. Evaluation run: {_RUN_URL}",
        )

    @patch("src.main.post_check_run")
    @patch("src.main.create_session")
    def test_uses_the_repository_and_token_of_the_config(
        self, mock_session, mock_post, base_config
    ):
        config = _publish_config(base_config, repo="a/b", github_token="tok")

        main_module._fail_check(config, _run(html_url="https://x/y"), "T", "R")

        mock_session.assert_called_once_with("tok")
        assert mock_post.call_args.args[1] == "a/b"
        assert mock_post.call_args.args[5] == "R. Evaluation run: https://x/y"


class TestPipelineGaps:
    """Behaviour the mutation run found unpinned: each test kills a surviving mutant."""

    @patch("src.main.get_json")
    @patch("src.main.get_paginated", return_value=[])
    def test_a_tree_response_without_a_tree_gives_no_repo_files(
        self, _mock_paginated, mock_get_json, base_config
    ):
        mock_get_json.side_effect = [{"head": {"sha": _SHA}}, {}]

        assert _get_pr_context(base_config, MagicMock()).all_repo_files == []

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_judge_clears_the_layer2_short_circuit(self, mock_l3, _mock_summary, base_config):
        mock_l3.return_value = LayerResult("layer3", Verdict.FAIL, "AI", [], False)
        report = TestJudge._report()
        l2 = main_module._layer(report, "layer2")
        l2.short_circuit = True

        main_module._judge(report, base_config, TestJudge._ctx())

        assert l2.short_circuit is False

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_summary_says_coverage_files_were_provided(self, mock_l3, mock_summary, base_config):
        mock_l3.return_value = LayerResult("layer3", Verdict.FAIL, "AI", [], False)
        config = dataclasses.replace(base_config, coverage_files=["coverage.xml"])

        main_module._judge(TestJudge._report(), config, TestJudge._ctx())

        assert mock_summary.call_args.kwargs["coverage_files_provided"] is True

    @pytest.mark.parametrize(("short_circuit", "summary"), [(False, "summary"), (True, None)])
    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context", return_value=_CTX)
    @patch("src.main.report_to_github")
    def test_ai_disabled_summarizes_only_without_a_layer2_short_circuit(
        self,
        _mock_report,
        _mock_ctx,
        mock_l1,
        mock_l2,
        _mock_summary,
        base_config,
        short_circuit,
        summary,
    ):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.FAIL, "no test", [], short_circuit)

        report = run_pipeline(dataclasses.replace(base_config, ai_enabled=False))
        assert report is not None

        assert report.summary == summary

    @patch("src.main.traceback.print_exc")
    @patch("src.main.parse_config", side_effect=ValueError("bad config"))
    def test_config_parse_error_prints_exactly_one_error_line(
        self, _mock_parse, _mock_print_exc, capsys: pytest.CaptureFixture[str]
    ):
        with pytest.raises(SystemExit):
            main()

        assert capsys.readouterr().out.splitlines() == ["::error::Failed to parse configuration."]

    @patch("src.main._print_full_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_mode_all_fail_prints_exactly_one_error_line_and_exits_1(
        self,
        mock_parse_config,
        mock_run_pipeline,
        _mock_print,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        mock_parse_config.return_value = base_config
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer1", Verdict.FAIL, "", [], False)]
        )

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == ["::error::Test adequacy check FAILED."]

    @pytest.mark.parametrize(
        ("verdict", "line"),
        [
            (Verdict.WARNING, "::warning::Test adequacy warnings found (non-blocking)."),
            (Verdict.PASS, "::notice::Test adequacy check passed."),
        ],
    )
    @patch("src.main._print_full_report")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_mode_all_prints_exactly_one_verdict_line(
        self,
        mock_parse_config,
        mock_run_pipeline,
        _mock_print,
        base_config,
        capsys: pytest.CaptureFixture[str],
        verdict,
        line,
    ):
        mock_parse_config.return_value = base_config
        mock_run_pipeline.return_value = Report(
            layers=[LayerResult("layer1", verdict, "", [], False)]
        )

        main()

        assert capsys.readouterr().out.splitlines() == [line]


# --- Stale rerun: the event's commit is no longer the PR head ---------------------------

# The commit the rerun's event was for; the PR head (_SHA) has moved past it.
_EVENT_SHA = "1aeb2265f0c4d3b2a1908f7e6d5c4b3a29180706"
_STALE_NOTICE = (
    "::notice::Test-Guard skipped: pull request #42 moved past 1aeb226 to 0123456; "
    "only a run for 0123456 can report on the pull request."
)
# Everything a run may do after fetching the context, patched in src.main.
_AFTER_CONTEXT = (
    "local_patches",
    "run_layer0",
    "run_layer1",
    "run_layer2",
    "run_layer3",
    "generate_summary",
    "report_to_github",
    "write_result",
)


@contextlib.contextmanager
def _stale_env() -> Generator[SimpleNamespace]:
    """Patch the context fetch and every later step; yield the mocks by bare name."""
    with _patched_in_main(("create_session", "_get_pr_context", *_AFTER_CONTEXT)) as env:
        env.get_pr_context.return_value = _CTX
        env.run_layer1.return_value = LayerResult("layer1", Verdict.PASS, "92%", [], True)
        yield env


def _after_context_calls(env: SimpleNamespace) -> dict[str, int]:
    return {n: getattr(env, n).call_count for n in _AFTER_CONTEXT}


_NO_CALLS = dict.fromkeys(_AFTER_CONTEXT, 0)


class TestStaleRerunPipeline:
    """Mode all: a rerun whose event commit is not the PR head posts nothing."""

    def test_returns_none_and_prints_the_skip_notice(self, base_config, capsys):
        config = _mutation_config(base_config, event_head_sha=_EVENT_SHA)
        with _stale_env():
            assert run_pipeline(config) is None
        assert capsys.readouterr().out == _STALE_NOTICE + "\n"

    def test_runs_no_layer_and_posts_nothing(self, base_config):
        config = _mutation_config(base_config, event_head_sha=_EVENT_SHA)
        with _stale_env() as env:
            run_pipeline(config)
        assert _after_context_calls(env) == _NO_CALLS

    def test_the_head_is_read_from_the_pr_context(self, base_config):
        config = dataclasses.replace(base_config, event_head_sha=_EVENT_SHA)
        with _stale_env() as env:
            run_pipeline(config)
        env.create_session.assert_called_once_with("ghp_fake")
        env.get_pr_context.assert_called_once_with(config, env.create_session.return_value)

    def test_notice_shortens_both_commits_and_names_the_pr(self, base_config, capsys):
        config = dataclasses.replace(
            base_config, pr_number=7, event_head_sha="abcdef0" + "1" * 33
        )
        with _stale_env() as env:
            env.get_pr_context.return_value = (*_CTX[:2], "9876543" + "2" * 33, *_CTX[3:])
            run_pipeline(config)
        assert capsys.readouterr().out == (
            "::notice::Test-Guard skipped: pull request #7 moved past abcdef0 to 9876543; "
            "only a run for 9876543 can report on the pull request.\n"
        )

    @pytest.mark.parametrize(
        "event_head_sha", [_SHA, None], ids=["rerun of the current head", "no event sha"]
    )
    def test_publishes_as_before(self, base_config, capsys, event_head_sha):
        config = dataclasses.replace(base_config, event_head_sha=event_head_sha)
        with _stale_env() as env:
            report = run_pipeline(config)
        assert report is not None
        assert report.layers == [LayerResult("layer1", Verdict.PASS, "92%", [], True)]
        env.report_to_github.assert_called_once_with(report, "ghp_fake", "owner/repo", 42, _SHA)
        assert capsys.readouterr().out == ""


_STALE_DETAILS = "Not evaluated: the pull request moved past this commit"
# What a stale evaluate rerun writes: a SKIP placeholder for the event commit, no layer run.
_STALE_RESULT = EvaluationResult(
    "owner/repo",
    42,
    _EVENT_SHA,
    Report([LayerResult("layer1", Verdict.SKIP, _STALE_DETAILS, [])]),
)
_STALE_PUBLISH_NOTICE = (
    "::notice::Test-Guard publish skipped: pull request #42 moved past 1aeb226; "
    "only a run for its current head publishes."
)
# Everything a stale run must not do; the result writer is checked by what it wrote.
_LAYERS_AND_POSTING = tuple(n for n in _AFTER_CONTEXT if n != "write_result")


def _layer_and_posting_calls(env: SimpleNamespace) -> dict[str, int]:
    return {n: getattr(env, n).call_count for n in _LAYERS_AND_POSTING}


def _stale_evaluate(base_config: Config, result_dir: str) -> tuple[Report | None, SimpleNamespace]:
    """Run the stale evaluate rerun with the real result writer; return its value and mocks."""
    config = _evaluate_config(base_config, result_dir, event_head_sha=_EVENT_SHA)
    with _stale_env() as env:
        env.write_result.side_effect = real_write_result
        report = main_module.run_evaluate(config)
    return report, env


class TestStaleRerunEvaluate:
    """Mode evaluate: a stale rerun runs no layer and writes a SKIP result publish drops."""

    def test_returns_none_and_prints_the_skip_notice(self, base_config, capsys, tmp_path):
        report, _env = _stale_evaluate(base_config, str(tmp_path / "result"))
        assert report is None
        assert capsys.readouterr().out == _STALE_NOTICE + "\n"

    def test_runs_no_layer_and_posts_nothing(self, base_config, tmp_path):
        _report, env = _stale_evaluate(base_config, str(tmp_path / "result"))
        assert _layer_and_posting_calls(env) == dict.fromkeys(_LAYERS_AND_POSTING, 0)

    def test_writes_a_skip_result_for_the_event_commit(self, base_config, tmp_path):
        _stale_evaluate(base_config, str(tmp_path / "result"))
        assert read_result(str(tmp_path / "result")) == _STALE_RESULT

    def test_writes_only_the_result_file(self, base_config, tmp_path):
        _stale_evaluate(base_config, str(tmp_path / "result"))
        assert [p.name for p in (tmp_path / "result").iterdir()] == [RESULT_FILE]

    @pytest.mark.parametrize(
        "event_head_sha", [_SHA, None], ids=["rerun of the current head", "no event sha"]
    )
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context", return_value=_CTX)
    def test_writes_the_result_as_before(
        self, _mock_ctx, mock_l1, mock_l2, base_config, tmp_path, event_head_sha
    ):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.PASS, "", [], False)
        config = _evaluate_config(base_config, str(tmp_path), event_head_sha=event_head_sha)

        report = main_module.run_evaluate(config)

        assert report is not None
        # The layers' own results, not the stale placeholder.
        assert report.layers == [mock_l1.return_value, mock_l2.return_value]
        assert read_result(str(tmp_path)) == EvaluationResult("owner/repo", 42, _SHA, report)


class TestStaleRerunSplitMode:
    """Evaluate then publish: the stale rerun's result reaches publish, which posts nothing.

    Without a result publish would post a red "produced no result" check on the old commit.
    """

    @staticmethod
    def _publish_stale_rerun(
        base_config: Config, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> tuple[Report | None, SimpleNamespace, str]:
        result_dir = str(tmp_path / "result")
        _stale_evaluate(base_config, result_dir)
        capsys.readouterr()  # drop the evaluate run's notice
        config = _publish_config(base_config, result_dir=result_dir)
        run = _run(head_sha=_EVENT_SHA)  # the stale run's commit; the PR head is _SHA
        with (
            _publish_env(real_checks=True) as env,
            patch("src.main._fail_check", wraps=main_module._fail_check) as fail_check,
        ):
            env.read_result.side_effect = read_result  # the artifact evaluate wrote
            env.fail_check = fail_check
            report = main_module.run_publish(config, run)
        return report, env, capsys.readouterr().out

    def test_publish_returns_none(self, base_config, tmp_path, capsys):
        report, _env, _out = self._publish_stale_rerun(base_config, tmp_path, capsys)
        assert report is None

    def test_publish_prints_only_the_moved_notice(self, base_config, tmp_path, capsys):
        _report, _env, out = self._publish_stale_rerun(base_config, tmp_path, capsys)
        assert out == _STALE_PUBLISH_NOTICE + "\n"

    def test_publish_posts_no_failure_check(self, base_config, tmp_path, capsys):
        _report, env, _out = self._publish_stale_rerun(base_config, tmp_path, capsys)
        assert env.fail_check.call_count == 0
        assert env.post_check_run.call_count == 0

    def test_publish_posts_no_comment(self, base_config, tmp_path, capsys):
        _report, env, _out = self._publish_stale_rerun(base_config, tmp_path, capsys)
        assert env.report_to_github.call_count == 0


class TestStaleRerunMain:
    """main(): a run that returns no report exits 0 and prints no report or verdict line."""

    @pytest.mark.parametrize(
        ("mode", "runner"), [("all", "run_pipeline"), ("evaluate", "run_evaluate")]
    )
    @patch("src.main._print_full_report")
    @patch("src.main.parse_config")
    def test_no_report_exits_0_and_prints_nothing(
        self, mock_parse_config, mock_print_full, base_config, capsys, mode, runner
    ):
        mock_parse_config.return_value = dataclasses.replace(base_config, mode=mode)
        with patch(f"src.main.{runner}", return_value=None) as mock_runner:
            main()  # no SystemExit: exit code 0
        mock_runner.assert_called_once_with(mock_parse_config.return_value)
        mock_print_full.assert_not_called()
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("mode", ["all", "evaluate"])
    @patch("src.main.parse_config")
    def test_stale_rerun_prints_only_the_notice(
        self, mock_parse_config, base_config, capsys, tmp_path, mode
    ):
        mock_parse_config.return_value = dataclasses.replace(
            base_config, mode=mode, result_dir=str(tmp_path / "result"), event_head_sha=_EVENT_SHA
        )
        with _stale_env() as env:
            main()
        assert capsys.readouterr().out.splitlines() == [_STALE_NOTICE]
        assert _layer_and_posting_calls(env) == dict.fromkeys(_LAYERS_AND_POSTING, 0)

    def test_mode_publish_ignores_the_event_sha(self, base_config):
        # Publish already skips a moved head (head_moved); the event SHA plays no part.
        config = _publish_config(base_config, event_head_sha=_EVENT_SHA)
        with _publish_env() as env:
            report = main_module.run_publish(config, _run())
        assert report is not None
        env.report_to_github.assert_called_once()


class TestStaleEventSha:
    """_stale_event_sha: the event's commit when the PR head moved past it, else None."""

    @staticmethod
    def _stale(base_config: Config, event_head_sha: str | None) -> str | None:
        config = dataclasses.replace(base_config, event_head_sha=event_head_sha)
        return main_module._stale_event_sha(config, main_module.PrContext(*_CTX))

    def test_none_without_an_event_sha(self, base_config):
        assert self._stale(base_config, None) is None

    def test_none_when_the_event_sha_is_the_head(self, base_config):
        assert self._stale(base_config, _SHA) is None

    def test_the_full_event_sha_when_the_head_moved(self, base_config):
        assert self._stale(base_config, _EVENT_SHA) == _EVENT_SHA

    def test_a_sha_that_differs_only_in_the_last_character_is_stale(self, base_config):
        event_sha = _SHA[:39] + "8"
        assert self._stale(base_config, event_sha) == event_sha

    def test_prints_nothing(self, base_config, capsys):
        self._stale(base_config, _EVENT_SHA)
        assert capsys.readouterr().out == ""


class TestSkipStale:
    """_skip_stale prints the one notice of a run whose PR head moved past its commit."""

    def test_prints_the_notice_with_both_commits_shortened(self, capsys):
        main_module._skip_stale(42, _EVENT_SHA, _SHA)
        assert capsys.readouterr().out == _STALE_NOTICE + "\n"

    def test_names_the_pr_and_both_commits_given(self, capsys):
        main_module._skip_stale(7, "abcdef0" + "1" * 33, "9876543" + "2" * 33)
        assert capsys.readouterr().out == (
            "::notice::Test-Guard skipped: pull request #7 moved past abcdef0 to 9876543; "
            "only a run for 9876543 can report on the pull request.\n"
        )


class TestSkipMoved:
    """_skip_moved prints the one notice of a publish run whose PR head moved past it."""

    def test_prints_the_notice_with_the_run_commit_shortened(self, capsys):
        main_module._skip_moved(7, _run())
        assert capsys.readouterr().out == _MOVED + "\n"

    def test_names_the_pr_and_the_run_commit_given(self, capsys):
        main_module._skip_moved(12, _run(head_sha=_OTHER_SHA))
        assert capsys.readouterr().out == (
            "::notice::Test-Guard publish skipped: pull request #12 moved past fedcba9; "
            "only a run for its current head publishes.\n"
        )


class TestStaleRerunUsesTheStaleSha:
    """run_pipeline and run_evaluate act on the SHA _stale_event_sha returns."""

    def test_pipeline_passes_the_stale_sha_and_the_head_to_the_notice(self, base_config):
        config = dataclasses.replace(base_config, event_head_sha=_EVENT_SHA)
        with _stale_env(), patch("src.main._skip_stale") as skip:
            assert run_pipeline(config) is None
        skip.assert_called_once_with(42, _EVENT_SHA, _SHA)

    def test_evaluate_writes_the_result_for_the_returned_sha(self, base_config):
        returned = "f" * 40  # not the config's event SHA: the returned one names the result
        config = _evaluate_config(base_config, event_head_sha=_EVENT_SHA)
        with _stale_env() as env, patch("src.main._stale_event_sha", return_value=returned):
            assert main_module.run_evaluate(config) is None
        env.write_result.assert_called_once_with(
            "/unused", dataclasses.replace(_STALE_RESULT, head_sha=returned)
        )


# --- AI unavailable: a note in the comment ------------------------------------------------

_SUMMARY_NOTE = "AI summary unavailable; see the job log."


def _l3_with_error(verdict: Verdict, error: str | None) -> LayerResult:
    return LayerResult("layer3", verdict, "AI analysis failed", [], False, error=error)


_KEY = "sk-test-SECRET-123"


class TestJudgeAiUnavailableNote:
    """_judge notes a Layer 3 error the comment would not show otherwise.

    A WARNING or FAIL Layer 3 is listed in the comment with its details, which hold the
    error: no note then. A SKIP or PASS Layer 3 is not listed: the note says why.
    """

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_skip_layer3_says_the_other_layers_decided(self, mock_l3, _mock_summary, base_config):
        mock_l3.return_value = _l3_with_error(Verdict.SKIP, "Gemini 503")
        report = TestJudge._report()

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == [
            "AI unavailable: Gemini 503; the other layers decided the verdict."
        ]

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_pass_layer3_says_some_files_were_not_judged(
        self, mock_l3, _mock_summary, base_config
    ):
        mock_l3.return_value = _l3_with_error(Verdict.PASS, "Gemini 503")
        report = TestJudge._report()

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == [
            "AI unavailable: Gemini 503; some files were not judged by the AI."
        ]

    @pytest.mark.parametrize("verdict", [Verdict.WARNING, Verdict.FAIL])
    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_no_note_for_a_warning_or_fail_layer3_with_an_error(
        self, mock_l3, _mock_summary, base_config, verdict
    ):
        mock_l3.return_value = _l3_with_error(verdict, "Gemini 503")
        report = TestJudge._report()

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == []

    @pytest.mark.parametrize(
        "verdict", [Verdict.SKIP, Verdict.PASS, Verdict.WARNING, Verdict.FAIL]
    )
    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_no_note_without_an_error(self, mock_l3, _mock_summary, base_config, verdict):
        mock_l3.return_value = _l3_with_error(verdict, None)
        report = TestJudge._report()

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == []

    @pytest.mark.parametrize(
        ("verdict", "outcome"),
        [
            pytest.param(Verdict.SKIP, "the other layers decided the verdict", id="skip"),
            pytest.param(Verdict.PASS, "some files were not judged by the AI", id="pass"),
        ],
    )
    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_note_quotes_a_long_error_whole(
        self, mock_l3, _mock_summary, base_config, verdict, outcome
    ):
        # Layer 3 caps its error; _judge quotes it as given.
        error = "a" * 200 + "Z" * 100
        mock_l3.return_value = _l3_with_error(verdict, error)
        report = TestJudge._report()

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == [f"AI unavailable: {error}; {outcome}."]

    @pytest.mark.parametrize(
        ("verdict", "outcome"),
        [
            pytest.param(Verdict.SKIP, "the other layers decided the verdict", id="skip"),
            pytest.param(Verdict.PASS, "some files were not judged by the AI", id="pass"),
        ],
    )
    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_note_quotes_the_error_verbatim(
        self, mock_l3, _mock_summary, base_config, verdict, outcome
    ):
        # Layer 3 masks the key in its error; _judge quotes that text unchanged.
        config = dataclasses.replace(base_config, ai_api_key=_KEY)
        mock_l3.return_value = _l3_with_error(verdict, "key *** rejected")
        report = TestJudge._report()

        main_module._judge(report, config, TestJudge._ctx())

        assert report.notes == [f"AI unavailable: key *** rejected; {outcome}."]

    @patch("src.main.generate_summary", return_value=None)
    @patch("src.main.run_layer3")
    def test_layer3_note_comes_before_the_summary_note(self, mock_l3, _mock_summary, base_config):
        mock_l3.return_value = _l3_with_error(Verdict.SKIP, "Gemini 503")
        report = TestJudge._report()

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == [
            "AI unavailable: Gemini 503; the other layers decided the verdict.",
            _SUMMARY_NOTE,
        ]

    @patch("src.main.generate_summary", return_value=None)
    @patch("src.main.run_layer3")
    def test_layer3_success_then_summary_failure_notes_only_the_summary(
        self, mock_l3, _mock_summary, base_config
    ):
        mock_l3.return_value = _l3_with_error(Verdict.FAIL, None)
        report = TestJudge._report()

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == [_SUMMARY_NOTE]

    @patch("src.main.generate_summary", return_value=None)
    @patch("src.main.run_layer3")
    def test_fail_layer3_error_then_summary_failure_notes_only_the_summary(
        self, mock_l3, _mock_summary, base_config
    ):
        mock_l3.return_value = _l3_with_error(Verdict.FAIL, "Gemini 503")
        report = TestJudge._report()

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == [_SUMMARY_NOTE]

    @patch("src.main.generate_summary", return_value="summary")
    @patch("src.main.run_layer3")
    def test_earlier_notes_are_kept(self, mock_l3, _mock_summary, base_config):
        mock_l3.return_value = _l3_with_error(Verdict.SKIP, "Gemini 503")
        report = TestJudge._report()
        report.notes.append("an earlier note")

        main_module._judge(report, base_config, TestJudge._ctx())

        assert report.notes == [
            "an earlier note",
            "AI unavailable: Gemini 503; the other layers decided the verdict.",
        ]



class TestSummarizeUnavailableNote:
    """_summarize notes a summary call that returned nothing; its early returns add nothing."""

    @staticmethod
    def _report(verdict: Verdict) -> Report:
        return Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
                LayerResult("layer2", verdict, "Missing", [], False),
            ]
        )

    @pytest.mark.parametrize("verdict", [Verdict.WARNING, Verdict.FAIL])
    @patch("src.main.generate_summary", return_value=None)
    def test_failed_summary_adds_the_note(self, mock_summary, base_config, verdict):
        report = self._report(verdict)

        main_module._summarize(report, base_config, TestJudge._ctx())

        mock_summary.assert_called_once()
        assert (report.summary, report.notes) == (None, [_SUMMARY_NOTE])

    @patch("src.main.generate_summary", return_value="the summary")
    def test_a_summary_adds_no_note(self, mock_summary, base_config):
        report = self._report(Verdict.FAIL)

        main_module._summarize(report, base_config, TestJudge._ctx())

        mock_summary.assert_called_once()
        assert (report.summary, report.notes) == ("the summary", [])

    @pytest.mark.parametrize(
        ("verdict", "changes"),
        [
            pytest.param(Verdict.PASS, {}, id="pass verdict needs no summary"),
            pytest.param(Verdict.SKIP, {}, id="skip verdict needs no summary"),
            pytest.param(Verdict.FAIL, {"ai_api_key": ""}, id="no key"),
        ],
    )
    @patch("src.main.generate_summary", return_value=None)
    def test_no_note_when_no_summary_is_asked_for(
        self, mock_summary, base_config, verdict, changes
    ):
        report = self._report(verdict)
        config = dataclasses.replace(base_config, **changes)

        main_module._summarize(report, config, TestJudge._ctx())

        mock_summary.assert_not_called()
        assert report.notes == []

    @patch("src.main.generate_summary", return_value=None)
    def test_earlier_notes_are_kept(self, _mock_summary, base_config):
        report = self._report(Verdict.FAIL)
        report.notes.append("AI not run: the author's role is below maintain")

        main_module._summarize(report, base_config, TestJudge._ctx())

        assert report.notes == ["AI not run: the author's role is below maintain", _SUMMARY_NOTE]

    @patch("src.main.generate_summary", return_value=None)
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context", return_value=_CTX)
    @patch("src.main.report_to_github")
    def test_mode_all_summary_step_adds_the_note(
        self, mock_report, _mock_ctx, mock_l1, mock_l2, _mock_summary, base_config
    ):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.FAIL, "no test", [], False)

        report = run_pipeline(dataclasses.replace(base_config, ai_enabled=False))

        assert report is not None
        assert report.notes == [_SUMMARY_NOTE]
        mock_report.assert_called_once_with(report, "ghp_fake", "owner/repo", 42, _SHA)


class TestAiUnavailableNoteInTheComment:
    """End to end: the notes reach the verdict report escaped, after the layers."""

    @patch("src.main.generate_summary", return_value=None)
    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context", return_value=_CTX)
    @patch("src.main.report_to_github")
    def test_skip_layer3_error_is_shown_escaped_with_the_summary_note(
        self, mock_report, _mock_ctx, mock_l1, mock_l2, mock_l3, _mock_summary, base_config
    ):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No coverage", [], False)
        mock_l2.return_value = LayerResult(
            "layer2",
            Verdict.FAIL,
            "Missing",
            [FileVerdict("src/a.py", Verdict.FAIL, "no test", "layer2")],
            False,
        )
        mock_l3.return_value = _l3_with_error(Verdict.SKIP, "503 @team *UNAVAILABLE* see #12")

        report = run_pipeline(base_config)

        assert report is not None
        assert mock_report.call_args.args[0] is report
        body = format_verdict_report(report, _SHA)
        assert body.splitlines()[-3:] == [
            "",
            "AI unavailable: 503 @\u200bteam \\*UNAVAILABLE\\* see \\#\u200b12; "
            "the other layers decided the verdict.",
            _SUMMARY_NOTE,
        ]

    @pytest.mark.parametrize("verdict", [Verdict.WARNING, Verdict.FAIL])
    @patch("src.main.generate_summary", return_value=None)
    @patch("src.main.run_layer3")
    @patch("src.main.run_layer2")
    @patch("src.main.run_layer1")
    @patch("src.main._get_pr_context", return_value=_CTX)
    @patch("src.main.report_to_github")
    def test_warning_or_fail_layer3_shows_its_error_once(
        self, _mock_report, _mock_ctx, mock_l1, mock_l2, mock_l3, _mock_summary, base_config,
        verdict,
    ):
        mock_l1.return_value = LayerResult("layer1", Verdict.SKIP, "No coverage", [], False)
        mock_l2.return_value = LayerResult("layer2", Verdict.FAIL, "Missing", [], False)
        mock_l3.return_value = LayerResult(
            "layer3",
            verdict,
            "AI analysis failed (Gemini 503 overloaded); shortcuts resolved,"
            " remaining files not evaluated.",
            [FileVerdict("src/a.py", verdict, "no test", "layer3")],
            False,
            error="Gemini 503 overloaded",
        )

        report = run_pipeline(base_config)

        assert report is not None
        body = format_verdict_report(report, _SHA)
        assert body.count("Gemini 503 overloaded") == 1


# --- AI unavailable through the real Layer 3: the key never reaches the comment ------------

_AI_ERROR = f"HTTP 401: invalid key {_KEY}"
_AI_ERROR_SHOWN = "HTTP 401: invalid key ***"
_TWO_FILES_CTX = (
    ["src/a.py", "src/b.py", "tests/test_stuff.py"],
    ["src/a.py", "src/b.py", "tests/test_stuff.py"],
    _SHA,
    {"src/a.py": "+ a()", "src/b.py": "+ b()", "tests/test_stuff.py": "+ def test(): ..."},
    set[str](),
)


def _ai_reply(verdict: str, confidence: float = 0.9) -> str:
    """The AI's answer judging src/a.py alone."""
    return json.dumps({
        "verdict": verdict,
        "confidence": confidence,
        "files": [{"file": "src/a.py", "verdict": verdict, "reason": "judged"}],
    })


def _comment_through_layer3(
    base_config: Config, l2_verdict: Verdict, replies: list[object]
) -> tuple[Report, str]:
    """Run mode all with the real Layer 3, one AI call per file; return the report and comment.

    The AI judges src/a.py with replies[0], src/b.py with replies[1].
    """
    with (
        patch("src.main._get_pr_context", return_value=_TWO_FILES_CTX),
        patch("src.main.report_to_github"),
        patch(
            "src.main.run_layer1",
            return_value=LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
        ),
        patch(
            "src.main.run_layer2",
            return_value=LayerResult("layer2", l2_verdict, "Missing", [], False),
        ),
        patch("src.main.generate_summary", return_value=None),
        patch("src.layer3_ai._batch_files", return_value=[["src/a.py"], ["src/b.py"]]),
        patch("src.layer3_ai._call_ai_provider", side_effect=replies),
    ):
        report = run_pipeline(dataclasses.replace(base_config, ai_api_key=_KEY))
    assert report is not None
    return report, format_verdict_report(report, _SHA)


# Each case: Layer 2's verdict, the AI replies, then Layer 3's and the report's verdicts.
_THROUGH_LAYER3_CASES = [
    pytest.param(
        Verdict.SKIP,
        [Exception(_AI_ERROR), Exception(_AI_ERROR)],
        Verdict.SKIP,
        Verdict.SKIP,
        id="every layer skips",
    ),
    pytest.param(
        Verdict.FAIL,
        [Exception(_AI_ERROR), Exception(_AI_ERROR)],
        Verdict.SKIP,
        Verdict.FAIL,
        id="layer 3 skips, layer 2 fails",
    ),
    pytest.param(
        Verdict.FAIL, [_ai_reply("fail"), Exception(_AI_ERROR)], Verdict.FAIL, Verdict.FAIL,
        id="layer 3 fails",
    ),
    pytest.param(
        Verdict.FAIL,
        [_ai_reply("fail", confidence=0.5), Exception(_AI_ERROR)],
        Verdict.WARNING,
        Verdict.WARNING,
        id="layer 3 warns",
    ),
    pytest.param(
        Verdict.FAIL, [_ai_reply("pass"), Exception(_AI_ERROR)], Verdict.PASS, Verdict.PASS,
        id="layer 3 passes",
    ),
]


# Every test takes all four names: pytest requires each parametrized name as an argument.
_THROUGH_LAYER3 = pytest.mark.parametrize(
    ("l2_verdict", "replies", "l3_verdict", "overall"), _THROUGH_LAYER3_CASES
)


class TestAiErrorInTheCommentThroughLayer3:
    """The real Layer 3 masks the key in its error; the comment shows that error once."""

    @_THROUGH_LAYER3
    def test_the_cases_reach_the_verdicts_they_name(
        self, base_config, l2_verdict, replies, l3_verdict, overall
    ):
        report, _body = _comment_through_layer3(base_config, l2_verdict, replies)
        assert (report.layers[-1].verdict, report.overall_verdict) == (l3_verdict, overall)

    @_THROUGH_LAYER3
    def test_the_key_is_never_in_the_comment(
        self, base_config, l2_verdict, replies, l3_verdict, overall
    ):
        _report, body = _comment_through_layer3(base_config, l2_verdict, replies)
        assert _KEY not in body

    @_THROUGH_LAYER3
    def test_the_masked_error_is_shown_exactly_once(
        self, base_config, l2_verdict, replies, l3_verdict, overall
    ):
        _report, body = _comment_through_layer3(base_config, l2_verdict, replies)
        assert body.count(_escape_text(_AI_ERROR_SHOWN)) == 1

    def test_an_all_skip_comment_lists_the_masked_layer3_details(self, base_config):
        _report, body = _comment_through_layer3(
            base_config, Verdict.SKIP, [Exception(_AI_ERROR), Exception(_AI_ERROR)]
        )
        assert body == (
            "**⏭️ SKIP** (commit 0123456): No coverage; Missing; "
            + _escape_text(f"AI analysis failed ({_AI_ERROR_SHOWN}); falling back to L1+L2.")
        )

    def test_a_fail_layer3_lists_its_masked_details_and_adds_no_note(self, base_config):
        report, body = _comment_through_layer3(
            base_config, Verdict.FAIL, [_ai_reply("fail"), Exception(_AI_ERROR)]
        )
        details = (
            f"AI analysis failed ({_AI_ERROR_SHOWN}); shortcuts resolved,"
            " remaining files not evaluated."
        )
        assert (report.layers[-1].details, report.notes) == (details, [_SUMMARY_NOTE])
        assert _escape_text(details) in body.splitlines()

    def test_a_skip_layer3_under_a_layer2_fail_notes_the_masked_error(self, base_config):
        report, _body = _comment_through_layer3(
            base_config, Verdict.FAIL, [Exception(_AI_ERROR), Exception(_AI_ERROR)]
        )
        assert report.notes == [
            f"AI unavailable: {_AI_ERROR_SHOWN}; the other layers decided the verdict.",
            _SUMMARY_NOTE,
        ]

    def test_a_pass_layer3_notes_the_masked_error(self, base_config):
        report, _body = _comment_through_layer3(
            base_config, Verdict.FAIL, [_ai_reply("pass"), Exception(_AI_ERROR)]
        )
        assert report.notes == [
            f"AI unavailable: {_AI_ERROR_SHOWN}; some files were not judged by the AI."
        ]
