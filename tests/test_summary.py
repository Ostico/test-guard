# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportPrivateUsage=false
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.models import FileVerdict, LayerResult, Report, Verdict
from src.summary import _build_summary_context, generate_summary


@pytest.fixture
def warning_report() -> Report:
    return Report(
        layers=[
            LayerResult(
                layer="layer1",
                verdict=Verdict.FAIL,
                details="No changed source files found in coverage report (threshold: 80%)",
                file_verdicts=[
                    FileVerdict("lib/Utils.php", Verdict.FAIL, "not in coverage report", "layer1"),
                ],
            ),
            LayerResult(
                layer="layer2",
                verdict=Verdict.WARNING,
                details="File matching: 1 warning",
                file_verdicts=[
                    FileVerdict(
                        "lib/Utils.php", Verdict.WARNING,
                        "Test file exists (tests/UtilsTest.php) but was not modified",
                        "layer2", matched_test="tests/UtilsTest.php",
                    ),
                ],
            ),
            LayerResult(
                layer="layer3",
                verdict=Verdict.WARNING,
                details="Evaluated 1 files: 1 via AI (1 batch), 0 via shortcuts.",
                file_verdicts=[
                    FileVerdict(
                        "lib/Utils.php", Verdict.WARNING,
                        "Tests indirectly cover slug encoding but miss edge cases.",
                        "layer3",
                    ),
                ],
            ),
        ],
    )


@pytest.fixture
def pass_report() -> Report:
    return Report(
        layers=[
            LayerResult(
                "layer1", Verdict.PASS, "All files above threshold", [], short_circuit=True
            ),
        ],
    )


class TestBuildSummaryContext:
    def test_includes_overall_verdict(self, warning_report):
        ctx = _build_summary_context(
            warning_report, ["lib/Utils.php", "tests/NewTest.php"], ["tests/NewTest.php"], True,
        )
        assert "WARNING" in ctx

    def test_marks_test_files(self, warning_report):
        ctx = _build_summary_context(
            warning_report, ["lib/Utils.php", "tests/NewTest.php"], ["tests/NewTest.php"], True,
        )
        assert "tests/NewTest.php (test file)" in ctx
        assert "lib/Utils.php (source/config)" in ctx

    def test_includes_layer_details(self, warning_report):
        ctx = _build_summary_context(
            warning_report, ["lib/Utils.php"], [], True,
        )
        assert "Coverage Analysis: FAIL" in ctx
        assert "Test File Matching: WARNING" in ctx
        assert "Per-File Evaluation: WARNING" in ctx

    def test_includes_file_verdicts_with_reasons(self, warning_report):
        ctx = _build_summary_context(
            warning_report, ["lib/Utils.php"], [], True,
        )
        assert "not in coverage report" in ctx
        assert "matched test: tests/UtilsTest.php" in ctx

    def test_coverage_provided_context(self, warning_report):
        ctx = _build_summary_context(
            warning_report, ["lib/Utils.php"], [], True,
        )
        assert "Coverage report files WERE provided" in ctx

    def test_no_coverage_context(self, warning_report):
        ctx = _build_summary_context(
            warning_report, ["lib/Utils.php"], [], False,
        )
        assert "No coverage files were provided" in ctx

    def test_test_files_in_pr_listed(self, warning_report):
        ctx = _build_summary_context(
            warning_report, ["lib/Utils.php", "tests/FooTest.php"], ["tests/FooTest.php"], True,
        )
        assert "Test files modified/added in this PR: tests/FooTest.php" in ctx

    def test_no_test_files_in_pr(self, warning_report):
        ctx = _build_summary_context(
            warning_report, ["lib/Utils.php"], [], True,
        )
        assert "No test files were modified or added" in ctx


_NO_TEXT_WARNING = "::warning::Summary generation failed: the AI returned no text\n"


class TestGenerateSummary:
    def test_returns_none_for_pass(self, pass_report):
        result = generate_summary(pass_report, [], [], False, "model", "token")
        assert result is None

    def test_returns_none_for_skip(self):
        report = Report(layers=[
            LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
        ])
        result = generate_summary(report, [], [], False, "model", "token")
        assert result is None

    @patch("src.summary.OpenAI")
    def test_calls_model_on_warning(self, mock_openai_cls, warning_report, capsys):
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client
        mock_choice = MagicMock()
        mock_choice.message.content = "**Why this WARNING?**\n- Explanation here."
        mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

        result = generate_summary(
            warning_report, ["lib/Utils.php"], [], True, "gpt-4.1-mini", "fake-key",
            "https://example.test/v1",
        )

        assert result == "**Why this WARNING?**\n- Explanation here."
        assert capsys.readouterr().out == ""
        mock_openai_cls.assert_called_once_with(
            base_url="https://example.test/v1",
            api_key="fake-key",
        )
        mock_client.chat.completions.create.assert_called_once()

    @patch("src.summary.OpenAI")
    def test_returns_none_on_api_failure(self, mock_openai_cls, warning_report):
        mock_openai_cls.return_value.chat.completions.create.side_effect = RuntimeError("API down")

        result = generate_summary(
            warning_report, ["lib/Utils.php"], [], True, "openai/gpt-4.1-mini", "fake-token",
        )

        assert result is None

    @patch("src.summary.OpenAI")
    def test_returns_none_on_empty_choices(self, mock_openai_cls, warning_report, capsys):
        mock_openai_cls.return_value.chat.completions.create.return_value = MagicMock(choices=[])

        result = generate_summary(
            warning_report, ["lib/Utils.php"], [], True, "openai/gpt-4.1-mini", "fake-token",
        )

        assert result is None
        assert capsys.readouterr().out == _NO_TEXT_WARNING

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(FileNotFoundError("No such file"), id="missing"),
            pytest.param(OSError("Permission denied"), id="unreadable"),
        ],
    )
    @patch("src.summary._PROMPT_PATH")
    def test_returns_none_on_missing_prompt_file(self, mock_path, warning_report, capsys, error):
        mock_path.read_text.side_effect = error

        result = generate_summary(
            warning_report, ["lib/Utils.php"], [], True, "openai/gpt-4.1-mini", "fake-token",
        )

        assert result is None
        assert capsys.readouterr().out == (
            "::warning::Summary generation failed: prompt file missing or unreadable\n"
        )


class TestFormatReportWithSummary:
    def test_includes_summary_when_present(self, warning_report):
        from src.report_render import format_report

        warning_report.summary = "**Why this WARNING?**\n- Coverage config issue."
        md = format_report(warning_report)

        assert "---" in md
        assert "**Why this WARNING?**" in md
        assert "Coverage config issue." in md

    def test_no_summary_section_when_none(self, pass_report):
        from src.report_render import format_report

        md = format_report(pass_report)
        assert "Why this" not in md
        lines = md.strip().splitlines()
        assert lines[-1].startswith("**Result:")


def _report() -> Report:
    return Report(
        layers=[
            LayerResult(
                layer="layer1",
                verdict=Verdict.WARNING,
                details="Coverage is low.",
                file_verdicts=[
                    FileVerdict("src/a.py", Verdict.WARNING, "40% covered", "layer1"),
                ],
            ),
            LayerResult(
                layer="layer2",
                verdict=Verdict.PASS,
                details="Tests matched.",
                file_verdicts=[
                    FileVerdict(
                        "src/b.py", Verdict.PASS, "paired", "layer2",
                        matched_test="tests/test_b.py",
                    ),
                ],
            ),
        ]
    )


# The context text is the only thing the explainer model sees, so its sections,
# labels and per-file lines are part of the contract.
class TestSummaryContextLayout:
    def test_full_context_for_a_warning_report(self):
        text = _build_summary_context(
            _report(),
            ["src/a.py", "tests/test_b.py"],
            ["tests/test_b.py"],
            coverage_files_provided=True,
        )
        assert text == (
            "## Pipeline Results — Overall Verdict: WARNING\n"
            "\n"
            "### Files in this PR:\n"
            "- src/a.py (source/config)\n"
            "- tests/test_b.py (test file)\n"
            "\n"
            "### Coverage Analysis: WARNING\n"
            "Coverage is low.\n"
            "\n"
            "- src/a.py: WARNING — 40% covered\n"
            "\n"
            "### Test File Matching: PASS\n"
            "Tests matched.\n"
            "\n"
            "- src/b.py: PASS — paired (matched test: tests/test_b.py)\n"
            "\n"
            "### Additional Context:\n"
            "- Coverage report files WERE provided and loaded successfully.\n"
            "- If a file shows 'not in coverage report', it means the coverage "
            "instrumentation does not track that file (configuration issue).\n"
            "- Test files modified/added in this PR: tests/test_b.py"
        )

    def test_unknown_layer_is_shown_under_its_own_id(self):
        report = Report(
            layers=[LayerResult(layer="custom", verdict=Verdict.FAIL, details="d",
                                file_verdicts=[])]
        )
        text = _build_summary_context(report, [], [], coverage_files_provided=False)
        assert "### custom: FAIL\nd\n" in text

    def test_without_coverage_or_tests_the_context_says_so(self):
        report = Report(
            layers=[LayerResult(layer="layer1", verdict=Verdict.FAIL, details="d",
                                file_verdicts=[])]
        )
        text = _build_summary_context(report, ["src/a.py"], [], coverage_files_provided=False)
        assert text.endswith(
            "### Additional Context:\n"
            "- No coverage files were provided to the pipeline.\n"
            "- No test files were modified or added in this PR."
        )

    def test_several_test_files_are_listed_comma_separated(self):
        text = _build_summary_context(
            _report(), [], ["tests/a.py", "tests/b.py"], coverage_files_provided=True
        )
        assert "- Test files modified/added in this PR: tests/a.py, tests/b.py" in text


def _client(content: str | None = "explained") -> MagicMock:
    client = MagicMock()
    choice = SimpleNamespace(message=SimpleNamespace(content=content))
    client.chat.completions.create.return_value = SimpleNamespace(choices=[choice])
    return client


class TestGenerateSummaryRequest:
    @patch("src.summary.OpenAI")
    def test_request_carries_the_prompt_the_context_and_the_sampling_settings(
        self, mock_openai: MagicMock, tmp_path: Path
    ):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("  EXPLAIN BRIEFLY \n")
        client = _client()
        mock_openai.return_value = client
        with patch("src.summary._PROMPT_PATH", prompt_file):
            out = generate_summary(
                _report(), ["src/a.py"], [], False, "the-model", "the-token",
                base_url="https://example.test/v1",
            )
        assert out == "explained"
        mock_openai.assert_called_once_with(base_url="https://example.test/v1", api_key="the-token")
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "the-model"
        assert kwargs["temperature"] == 0.2
        assert kwargs["max_tokens"] == 400
        system, user = kwargs["messages"]
        assert system == {"role": "system", "content": "EXPLAIN BRIEFLY"}
        assert user["role"] == "user"
        assert user["content"] == _build_summary_context(_report(), ["src/a.py"], [], False)

    @patch("src.summary.OpenAI")
    def test_coverage_flag_reaches_the_context_the_model_sees(self, mock_openai):
        client = _client()
        mock_openai.return_value = client
        generate_summary(_report(), [], [], True, "m", "t")
        user = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        assert "Coverage report files WERE provided" in user

    @pytest.mark.parametrize("content", [None, ""], ids=["null", "empty"])
    @patch("src.summary.OpenAI")
    def test_empty_model_answer_means_no_summary(self, mock_openai, capsys, content):
        mock_openai.return_value = _client(content=content)
        assert generate_summary(_report(), [], [], True, "m", "t") is None
        assert capsys.readouterr().out == _NO_TEXT_WARNING


class TestGenerateSummaryFailure:
    @patch("src.summary.OpenAI")
    def test_failure_is_a_workflow_warning_with_the_cause(self, mock_openai, capsys):
        mock_openai.side_effect = RuntimeError("boom")
        assert generate_summary(_report(), [], [], True, "m", "t") is None
        assert capsys.readouterr().out == "::warning::Summary generation failed: boom\n"

    @patch("src.summary.OpenAI")
    def test_a_very_long_failure_message_is_cut_to_two_hundred_chars(self, mock_openai, capsys):
        mock_openai.side_effect = RuntimeError("e" * 500)
        generate_summary(_report(), [], [], True, "m", "t")
        assert capsys.readouterr().out == (
            "::warning::Summary generation failed: " + "e" * 200 + "\n"
        )
