# pyright: reportPrivateUsage=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false
"""Summary explainer behaviour that mutation testing showed is not pinned.

The context text is the only thing the explainer model sees, so its sections,
labels and per-file lines are part of the contract. The model request itself
(prompt, sampling, error reporting) is pinned here too.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.models import FileVerdict, LayerResult, Report, Verdict
from src.summary import _build_summary_context, generate_summary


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
        self, mock_openai, tmp_path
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

    @patch("src.summary.OpenAI")
    def test_empty_model_answer_means_no_summary(self, mock_openai):
        mock_openai.return_value = _client(content="")
        assert generate_summary(_report(), [], [], True, "m", "t") is None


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
