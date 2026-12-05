"""Tests for main orchestrator."""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportPrivateUsage=false, reportUnknownVariableType=false

import dataclasses
import inspect
import re
import runpy
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

import src.main as main_module
from src.config import Config
from src.layer0_mutation import run_layer0 as real_run_layer0
from src.layer1_coverage import run_layer1 as real_run_layer1
from src.layer2_heuristic import run_layer2 as real_run_layer2
from src.main import _get_pr_context, main, run_pipeline
from src.models import FileVerdict, LayerResult, Report, Verdict
from src.result_artifact import EvaluationResult, ResultError, read_result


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
        }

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
_PUBLISH_NOT_YET = "::error::mode publish is not available yet"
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
            coverage_files_provided=False,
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

    @patch("src.main.run_evaluate")
    @patch("src.main.run_pipeline")
    @patch("src.main.parse_config")
    def test_mode_publish_is_not_available_yet(
        self,
        mock_parse_config,
        mock_run_pipeline,
        mock_run_evaluate,
        base_config,
        capsys: pytest.CaptureFixture[str],
    ):
        # A workflow_run event has no PR number: publish must not hit the pull_request checks.
        mock_parse_config.return_value = dataclasses.replace(
            base_config, mode="publish", event_name="workflow_run", pr_number=None
        )

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        assert capsys.readouterr().out.splitlines() == [_PUBLISH_NOT_YET]
        assert (mock_run_pipeline.call_count, mock_run_evaluate.call_count) == (0, 0)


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
