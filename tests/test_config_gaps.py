# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportPrivateUsage=false
"""Config behaviour that mutation testing showed the main suite leaves unpinned.

Covers how inputs are read from the environment, the defaults when nothing is
set, the exact warnings and errors a user sees for bad input, and the custom
test-patterns validation.
"""

import json

import pytest

from src.config import _env, _parse_custom_test_patterns, parse_config


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Start every test from an environment with no inputs and a valid GitHub context."""
    import os

    for key in list(os.environ):
        if key.startswith(("INPUT_", "GITHUB_")):
            monkeypatch.delenv(key)
    for plain in (
        "COVERAGE-FILE", "COVERAGE-THRESHOLD", "EXCLUDE-PATTERNS", "EXTRA-EXCLUDE-PATTERNS",
        "TEST-PATTERNS", "AI-ENABLED", "AI-MODEL", "AI-BASE-URL", "AI-API-KEY",
        "AI-REASONING-EFFORT", "AI-TEMPERATURE", "AI-MAX-OUTPUT-TOKENS",
        "AI-MAX-INPUT-TOKENS", "AI-CONFIDENCE-THRESHOLD",
    ):
        monkeypatch.delenv(plain, raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")


class TestEnvLookup:
    def test_workflow_input_is_read_from_the_input_prefixed_variable(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-MODEL", "from-input")
        assert _env("AI-MODEL") == "from-input"

    def test_plain_variable_is_the_fallback_for_local_runs(self, monkeypatch):
        monkeypatch.setenv("AI-MODEL", "from-plain")
        assert _env("ai-model") == "from-plain"

    def test_input_prefixed_variable_wins_over_the_plain_one(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-MODEL", "from-input")
        monkeypatch.setenv("AI-MODEL", "from-plain")
        assert _env("AI-MODEL") == "from-input"

    def test_default_is_used_when_neither_is_set(self):
        assert _env("AI-MODEL", "fallback") == "fallback"

    def test_unset_without_a_default_is_none(self):
        assert _env("AI-MODEL") is None


class TestGithubContext:
    def test_event_name_comes_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request_target")
        assert parse_config().event_name == "pull_request_target"

    def test_event_name_is_unknown_when_github_does_not_say(self):
        assert parse_config().event_name == "unknown"


class TestAiSettings:
    def test_ai_can_be_switched_off_explicitly_even_with_a_key(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("INPUT_AI-ENABLED", "false")
        assert parse_config().ai_enabled is False

    def test_ai_is_on_by_default_when_a_key_is_present(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        assert parse_config().ai_enabled is True

    @pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "Yes"])
    def test_truthy_spellings_keep_ai_on(self, monkeypatch, value):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("INPUT_AI-ENABLED", value)
        assert parse_config().ai_enabled is True

    def test_reasoning_effort_defaults_to_none(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        assert parse_config().ai_reasoning_effort == "none"

    def test_reasoning_effort_is_taken_from_the_input(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("INPUT_AI-REASONING-EFFORT", "high")
        assert parse_config().ai_reasoning_effort == "high"

    def test_reasoning_effort_can_be_blanked_to_send_nothing(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("INPUT_AI-REASONING-EFFORT", "")
        assert parse_config().ai_reasoning_effort == ""

    def test_default_numeric_settings_do_not_trigger_any_warning(self, monkeypatch, capsys):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        cfg = parse_config()
        assert capsys.readouterr().out == ""
        assert cfg.ai_temperature == 0.1
        assert cfg.ai_max_output_tokens == 8192
        assert cfg.ai_max_input_tokens == 8000


class TestMissingApiKeyWarning:
    def test_tells_the_user_what_is_disabled_and_how_to_re_enable_it(self, capsys):
        cfg = parse_config()
        assert cfg.ai_enabled is False
        assert capsys.readouterr().out == (
            "::warning::ai-enabled is true but ai-api-key is empty \u2014 Layer 3 "
            "AI analysis disabled, falling back to Layer 1 + Layer 2. GitHub "
            "Models was retired on 2026-07-30; set ai-api-key (plus "
            "ai-base-url for non-OpenAI providers) to re-enable.\n"
        )

    def test_no_warning_when_ai_was_switched_off_on_purpose(self, monkeypatch, capsys):
        monkeypatch.setenv("INPUT_AI-ENABLED", "false")
        parse_config()
        assert "::warning::" not in capsys.readouterr().out


class TestConfidenceThresholdErrors:
    def test_non_numeric_value_is_rejected_with_the_offending_text(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("INPUT_AI-CONFIDENCE-THRESHOLD", "high")
        with pytest.raises(ValueError) as exc:
            parse_config()
        assert str(exc.value) == "ai-confidence-threshold must be a float, got: 'high'"


class TestCustomTestPatternsErrors:
    def test_invalid_json_says_what_is_accepted(self):
        with pytest.raises(ValueError) as exc:
            _parse_custom_test_patterns("{not json")
        assert str(exc.value) == (
            "test-patterns must be 'auto' or a valid JSON object mapping ids to "
            "{src_pattern, test_template}."
        )

    def test_non_object_json_says_what_is_accepted(self):
        with pytest.raises(ValueError) as exc:
            _parse_custom_test_patterns("[1, 2]")
        assert str(exc.value) == (
            "test-patterns must be a JSON object mapping ids to {src_pattern, test_template}."
        )

    def test_entry_missing_a_key_names_the_entry_and_the_required_keys(self):
        raw = json.dumps({"mine": {"src_pattern": "**/*.py"}})
        with pytest.raises(ValueError) as exc:
            _parse_custom_test_patterns(raw)
        assert str(exc.value) == (
            "test-patterns entry 'mine' must be an object with "
            "'src_pattern' and 'test_template' keys."
        )

    def test_list_entry_that_mentions_both_keys_is_still_not_an_object(self):
        raw = json.dumps({"mine": ["src_pattern", "test_template"]})
        with pytest.raises(ValueError, match="entry 'mine' must be an object"):
            _parse_custom_test_patterns(raw)

    def test_non_string_values_are_rejected_with_the_entry_named(self):
        raw = json.dumps({"mine": {"src_pattern": 1, "test_template": "{name}.py"}})
        with pytest.raises(ValueError) as exc:
            _parse_custom_test_patterns(raw)
        assert str(exc.value) == (
            "test-patterns entry 'mine': src_pattern and test_template must be strings."
        )

    def test_template_without_the_name_placeholder_is_rejected(self):
        raw = json.dumps({"mine": {"src_pattern": "**/*.py", "test_template": "tests/x.py"}})
        with pytest.raises(ValueError) as exc:
            _parse_custom_test_patterns(raw)
        assert str(exc.value) == (
            "test-patterns entry 'mine': test_template must contain the {name} placeholder."
        )
