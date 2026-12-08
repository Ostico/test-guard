# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportPrivateUsage=false
"""Tests for configuration parsing."""

import dataclasses
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import src.config as config_module
from src.config import Config, _env, _parse_custom_test_patterns, parse_config

# The fields Config has no default for.
_REQUIRED_FIELDS: dict[str, Any] = dict(
    github_token="t",
    repo="o/r",
    pr_number=1,
    event_name="pull_request",
    coverage_files=[],
    coverage_threshold=80,
    test_patterns={},
    exclude_patterns=[],
    ai_enabled=False,
    ai_model="m",
    ai_confidence_threshold=0.7,
)


def _required(**overrides: Any) -> Config:
    """A Config built from only the fields it has no default for, plus overrides."""
    return Config(**{**_REQUIRED_FIELDS, **overrides})


class TestParseConfig:
    def test_defaults(self, monkeypatch):
        """All inputs have sensible defaults."""
        monkeypatch.delenv("INPUT_COVERAGE-FILE", raising=False)
        monkeypatch.delenv("INPUT_COVERAGE-THRESHOLD", raising=False)
        monkeypatch.delenv("INPUT_TEST-PATTERNS", raising=False)
        monkeypatch.delenv("INPUT_EXCLUDE-PATTERNS", raising=False)
        monkeypatch.delenv("INPUT_AI-ENABLED", raising=False)
        monkeypatch.delenv("INPUT_AI-MODEL", raising=False)
        monkeypatch.delenv("INPUT_AI-CONFIDENCE-THRESHOLD", raising=False)
        monkeypatch.delenv("INPUT_AI-BASE-URL", raising=False)
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake123")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        cfg = parse_config()
        assert cfg.coverage_files == []
        assert cfg.coverage_threshold == 80
        assert cfg.ai_enabled is True
        assert cfg.ai_model == "gpt-4.1-mini"
        assert cfg.ai_base_url == "https://api.openai.com/v1"
        assert cfg.ai_api_key == "sk-fake"
        assert cfg.ai_confidence_threshold == 0.7
        assert cfg.github_token == "ghp_fake123"
        assert cfg.repo == "owner/repo"

    def test_custom_values(self, monkeypatch):
        monkeypatch.setenv("INPUT_COVERAGE-FILE", "coverage.xml")
        monkeypatch.setenv("INPUT_COVERAGE-THRESHOLD", "90")
        monkeypatch.setenv("INPUT_AI-ENABLED", "false")
        monkeypatch.setenv("INPUT_AI-MODEL", "openai/gpt-4.1-mini")
        monkeypatch.setenv("INPUT_AI-CONFIDENCE-THRESHOLD", "0.9")
        monkeypatch.setenv("INPUT_EXCLUDE-PATTERNS", "*.md,docs/**")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_real456")
        monkeypatch.setenv("GITHUB_REPOSITORY", "org/project")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        cfg = parse_config()
        assert cfg.coverage_files == ["coverage.xml"]
        assert cfg.coverage_threshold == 90
        assert cfg.ai_enabled is False
        assert cfg.ai_model == "openai/gpt-4.1-mini"
        assert cfg.ai_confidence_threshold == 0.9
        assert cfg.exclude_patterns == ["*.md", "docs/**"]

    def test_custom_endpoint_and_key(self, monkeypatch):
        """ai-base-url / ai-api-key point Layer 3 at any OpenAI-compatible provider."""
        monkeypatch.setenv("INPUT_AI-BASE-URL", "https://openrouter.ai/api/v1")
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-or-abc")
        monkeypatch.setenv("INPUT_AI-MODEL", "openai/gpt-4.1-mini")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake123")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        cfg = parse_config()
        assert cfg.ai_base_url == "https://openrouter.ai/api/v1"
        assert cfg.ai_api_key == "sk-or-abc"
        # Publisher-prefixed IDs pass through untouched — OpenRouter needs them.
        assert cfg.ai_model == "openai/gpt-4.1-mini"
        assert cfg.ai_enabled is True

    def test_invalid_temperature_falls_back(self, monkeypatch, capsys):
        """A bad temperature must not abort the run — warn and use the default."""
        monkeypatch.setenv("INPUT_AI-TEMPERATURE", "not-a-number")
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake123")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        cfg = parse_config()
        assert cfg.ai_temperature == 0.1
        out = capsys.readouterr().out
        assert "::warning::" in out
        assert "ai-temperature" in out

    def test_max_input_tokens_is_configurable(self, monkeypatch):
        """Raising the prompt budget is how large test diffs stop being shed."""
        monkeypatch.setenv("INPUT_AI-MAX-INPUT-TOKENS", "32000")
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake123")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        assert parse_config().ai_max_input_tokens == 32000

    def test_invalid_max_input_tokens_falls_back(self, monkeypatch, capsys):
        monkeypatch.setenv("INPUT_AI-MAX-INPUT-TOKENS", "huge")
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake123")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        cfg = parse_config()
        assert cfg.ai_max_input_tokens == 8000
        out = capsys.readouterr().out
        assert "::warning::" in out
        assert "ai-max-input-tokens" in out

    def test_invalid_max_output_tokens_falls_back(self, monkeypatch, capsys):
        monkeypatch.setenv("INPUT_AI-MAX-OUTPUT-TOKENS", "lots")
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake123")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        cfg = parse_config()
        assert cfg.ai_max_output_tokens == 8192
        out = capsys.readouterr().out
        assert "::warning::" in out
        assert "ai-max-output-tokens" in out

    def test_valid_temperature_and_max_output_tokens_are_used(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-TEMPERATURE", "1.0")
        monkeypatch.setenv("INPUT_AI-MAX-OUTPUT-TOKENS", "16384")
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake123")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        cfg = parse_config()
        assert cfg.ai_temperature == 1.0
        assert cfg.ai_max_output_tokens == 16384

    def test_missing_api_key_disables_ai(self, monkeypatch, capsys):
        """No key means no AI phase: GITHUB_TOKEN is not a provider credential.

        GitHub Models was retired 2026-07-30, so there is no endpoint a bare
        GitHub token authenticates against. Degrade to L1+L2 with a warning
        instead of failing every run with a 401/410.
        """
        monkeypatch.setenv("INPUT_AI-ENABLED", "true")
        monkeypatch.delenv("INPUT_AI-API-KEY", raising=False)
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake123")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        cfg = parse_config()
        assert cfg.ai_enabled is False
        assert cfg.ai_api_key == ""
        out = capsys.readouterr().out
        assert "::warning::" in out
        assert "ai-api-key" in out

    def _base_env(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.delenv("INPUT_EXCLUDE-PATTERNS", raising=False)
        monkeypatch.delenv("INPUT_EXTRA-EXCLUDE-PATTERNS", raising=False)

    def test_extra_exclude_unions_with_defaults(self, monkeypatch):
        """extra-exclude-patterns adds to the defaults without re-listing them."""
        from src.config import _DEFAULT_EXCLUDE

        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_EXTRA-EXCLUDE-PATTERNS", "benchmarks/**")

        cfg = parse_config()
        defaults = [p.strip() for p in _DEFAULT_EXCLUDE.split(",") if p.strip()]
        # Every default is still present, plus the extra pattern, once.
        assert set(defaults).issubset(set(cfg.exclude_patterns))
        assert "benchmarks/**" in cfg.exclude_patterns
        assert cfg.exclude_patterns == [*defaults, "benchmarks/**"]

    def test_extra_exclude_unions_onto_override(self, monkeypatch):
        """extra is unioned onto a full override, not the defaults."""
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_EXCLUDE-PATTERNS", "*.md,docs/**")
        monkeypatch.setenv("INPUT_EXTRA-EXCLUDE-PATTERNS", "benchmarks/**,*.tmp")

        cfg = parse_config()
        assert cfg.exclude_patterns == ["*.md", "docs/**", "benchmarks/**", "*.tmp"]

    def test_extra_exclude_dedups_overlap(self, monkeypatch):
        """A pattern already in the base is not duplicated by extra."""
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_EXCLUDE-PATTERNS", "*.md,docs/**")
        monkeypatch.setenv("INPUT_EXTRA-EXCLUDE-PATTERNS", "docs/**,benchmarks/**")

        cfg = parse_config()
        assert cfg.exclude_patterns == ["*.md", "docs/**", "benchmarks/**"]

    def test_extra_exclude_empty_is_noop(self, monkeypatch):
        """Unset/empty extra leaves the base untouched (backward compatible)."""
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_EXCLUDE-PATTERNS", "*.md,docs/**")

        cfg = parse_config()
        assert cfg.exclude_patterns == ["*.md", "docs/**"]

    def test_missing_github_token_raises(self, monkeypatch):
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        with pytest.raises(ValueError, match="GITHUB_TOKEN"):
            parse_config()

    def test_invalid_threshold_raises(self, monkeypatch):
        monkeypatch.setenv("INPUT_COVERAGE-THRESHOLD", "not-a-number")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        with pytest.raises(ValueError, match="coverage-threshold"):
            parse_config()

    def test_pr_number_from_env(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
        # This suite runs inside Actions too, where GITHUB_EVENT_PATH points at a
        # real payload naming a real PR. Without this the assertion below would
        # measure that PR instead of the ref under test.
        monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
        cfg = parse_config()
        assert cfg.pr_number == 42

    def test_pr_number_from_event_payload_when_the_ref_has_none(self, monkeypatch, tmp_path):
        # The case the action used to abort on: a pull_request event whose ref is
        # not refs/pull/<n>/merge. Observed on the `edited` activity type, where
        # the run failed with "Could not determine PR number" without having
        # measured anything.
        payload = tmp_path / "event.json"
        payload.write_text(json.dumps({"pull_request": {"number": 180}}), encoding="utf-8")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(payload))
        assert parse_config().pr_number == 180

    def test_the_event_payload_wins_over_the_ref(self, monkeypatch, tmp_path):
        # The payload describes the event being processed; the ref is a pointer
        # that may lag it. When they disagree, the payload is the one to trust.
        payload = tmp_path / "event.json"
        payload.write_text(json.dumps({"pull_request": {"number": 180}}), encoding="utf-8")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(payload))
        assert parse_config().pr_number == 180

    @pytest.mark.parametrize(
        "payload_text",
        [
            pytest.param('{"pull_request": {"number": ', id="truncated json"),
            pytest.param("not json at all", id="not json"),
            pytest.param('{"push": {"ref": "refs/heads/main"}}', id="another event"),
            pytest.param('{"pull_request": null}', id="null pull_request"),
            pytest.param('{"pull_request": {"number": "180"}}', id="number as a string"),
            pytest.param('{"pull_request": {"number": true}}', id="number as a boolean"),
            pytest.param('{"pull_request": {}}', id="no number"),
            pytest.param("[]", id="payload is a list"),
        ],
    )
    def test_an_unusable_event_payload_falls_back_to_the_ref(
        self, monkeypatch, tmp_path, payload_text
    ):
        # None of these may raise. Each still has a usable ref, and a raise here
        # would turn a recoverable run into a failed one.
        payload = tmp_path / "event.json"
        payload.write_text(payload_text, encoding="utf-8")
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(payload))
        assert parse_config().pr_number == 42

    def test_a_missing_event_file_falls_back_to_the_ref(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "absent.json"))
        assert parse_config().pr_number == 42

    def test_no_pr_number_when_neither_source_has_one(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
        monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
        monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)
        assert parse_config().pr_number is None

    def test_coverage_threshold_range_validation(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        monkeypatch.setenv("INPUT_COVERAGE-THRESHOLD", "-1")
        with pytest.raises(ValueError, match="coverage-threshold must be 0-100"):
            parse_config()

        monkeypatch.setenv("INPUT_COVERAGE-THRESHOLD", "101")
        with pytest.raises(ValueError, match="coverage-threshold must be 0-100"):
            parse_config()

        monkeypatch.setenv("INPUT_COVERAGE-THRESHOLD", "0")
        assert parse_config().coverage_threshold == 0

        monkeypatch.setenv("INPUT_COVERAGE-THRESHOLD", "100")
        assert parse_config().coverage_threshold == 100

    def test_ai_confidence_threshold_range_validation(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

        monkeypatch.setenv("INPUT_AI-CONFIDENCE-THRESHOLD", "-0.1")
        with pytest.raises(ValueError, match=r"ai-confidence-threshold must be 0\.0-1\.0"):
            parse_config()

        monkeypatch.setenv("INPUT_AI-CONFIDENCE-THRESHOLD", "1.1")
        with pytest.raises(ValueError, match=r"ai-confidence-threshold must be 0\.0-1\.0"):
            parse_config()

        monkeypatch.setenv("INPUT_AI-CONFIDENCE-THRESHOLD", "0.0")
        assert parse_config().ai_confidence_threshold == 0.0

        monkeypatch.setenv("INPUT_AI-CONFIDENCE-THRESHOLD", "1.0")
        assert parse_config().ai_confidence_threshold == 1.0

    def test_ai_confidence_threshold_must_be_a_number(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("INPUT_AI-CONFIDENCE-THRESHOLD", "high")
        with pytest.raises(
            ValueError, match=r"^ai-confidence-threshold must be a float, got: 'high'$"
        ):
            parse_config()

    def _pattern_env(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")

    def test_auto_test_patterns_uses_defaults(self, monkeypatch):
        """'auto' (and unset) yields the built-in default pattern set unchanged."""
        from src.config import _DEFAULT_TEST_PATTERNS

        self._pattern_env(monkeypatch)
        monkeypatch.setenv("INPUT_TEST-PATTERNS", "auto")
        assert parse_config().test_patterns == _DEFAULT_TEST_PATTERNS

    def test_custom_test_patterns_json_merges_defaults(self, monkeypatch):
        """A custom JSON pattern is merged on top of the built-in defaults."""
        self._pattern_env(monkeypatch)
        monkeypatch.setenv(
            "INPUT_TEST-PATTERNS",
            '{"mylang": {"src_pattern": "**/*.ml", "test_template": "**/{name}_test.ml"}}',
        )
        patterns = parse_config().test_patterns
        # Custom entry present.
        assert patterns["mylang"] == {
            "src_pattern": "**/*.ml",
            "test_template": "**/{name}_test.ml",
        }
        # Built-in defaults still present (merge, not replace).
        assert patterns["python"] == {
            "src_pattern": "**/*.py",
            "test_template": "tests/test_{name}.py",
        }

    def test_custom_test_patterns_override_default_key(self, monkeypatch):
        """A custom entry reusing a default key overrides that default."""
        self._pattern_env(monkeypatch)
        monkeypatch.setenv(
            "INPUT_TEST-PATTERNS",
            '{"python": {"src_pattern": "**/*.py", "test_template": "spec/{name}_spec.py"}}',
        )
        assert parse_config().test_patterns["python"] == {
            "src_pattern": "**/*.py",
            "test_template": "spec/{name}_spec.py",
        }

    def test_invalid_json_test_patterns_raises(self, monkeypatch):
        self._pattern_env(monkeypatch)
        monkeypatch.setenv("INPUT_TEST-PATTERNS", "custom_value")
        with pytest.raises(ValueError, match="test-patterns must be 'auto' or a valid JSON object"):
            parse_config()

    def test_test_patterns_not_object_raises(self, monkeypatch):
        self._pattern_env(monkeypatch)
        monkeypatch.setenv("INPUT_TEST-PATTERNS", "[1, 2, 3]")
        with pytest.raises(ValueError, match="test-patterns must be a JSON object"):
            parse_config()

    def test_test_patterns_missing_keys_raises(self, monkeypatch):
        self._pattern_env(monkeypatch)
        monkeypatch.setenv("INPUT_TEST-PATTERNS", '{"x": {"src_pattern": "**/*.py"}}')
        with pytest.raises(ValueError, match=r"src_pattern.*test_template"):
            parse_config()

    def test_test_patterns_template_missing_name_raises(self, monkeypatch):
        self._pattern_env(monkeypatch)
        monkeypatch.setenv(
            "INPUT_TEST-PATTERNS",
            '{"x": {"src_pattern": "**/*.py", "test_template": "tests/foo.py"}}',
        )
        with pytest.raises(ValueError, match=r"\{name\}"):
            parse_config()

    def test_test_patterns_non_string_values_raise(self, monkeypatch):
        self._pattern_env(monkeypatch)
        monkeypatch.setenv(
            "INPUT_TEST-PATTERNS",
            '{"x": {"src_pattern": 123, "test_template": "tests/{name}.py"}}',
        )
        with pytest.raises(ValueError, match="must be strings"):
            parse_config()


class TestCoverageFilesMulti:
    def _base_env(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.delenv("INPUT_COVERAGE-FILE", raising=False)

    def test_no_env_gives_empty_list(self, monkeypatch):
        self._base_env(monkeypatch)
        cfg = parse_config()
        assert cfg.coverage_files == []

    def test_single_file(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-FILE", "coverage.xml")
        cfg = parse_config()
        assert cfg.coverage_files == ["coverage.xml"]

    def test_comma_separated(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-FILE", "php-coverage.xml,js-coverage.xml")
        cfg = parse_config()
        assert cfg.coverage_files == ["php-coverage.xml", "js-coverage.xml"]

    def test_strips_whitespace(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-FILE", " a.xml , b.xml ")
        cfg = parse_config()
        assert cfg.coverage_files == ["a.xml", "b.xml"]

    def test_filters_empty_entries(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-FILE", "a.xml,,b.xml,")
        cfg = parse_config()
        assert cfg.coverage_files == ["a.xml", "b.xml"]

    def test_empty_string_gives_empty_list(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-FILE", "")
        cfg = parse_config()
        assert cfg.coverage_files == []

    def test_multiline_newline_separated(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-FILE", "php-coverage.xml\njs-coverage.xml")
        cfg = parse_config()
        assert cfg.coverage_files == ["php-coverage.xml", "js-coverage.xml"]

    def test_multiline_with_trailing_newline(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-FILE", "a.xml\nb.xml\n")
        cfg = parse_config()
        assert cfg.coverage_files == ["a.xml", "b.xml"]

    def test_mixed_comma_and_newline(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-FILE", "a.xml,b.xml\nc.xml")
        cfg = parse_config()
        assert cfg.coverage_files == ["a.xml", "b.xml", "c.xml"]


class TestMutationConfig:
    def _base_env(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.delenv("INPUT_MUTATION-REPORT", raising=False)
        monkeypatch.delenv("INPUT_MUTATION-THRESHOLD", raising=False)
        monkeypatch.delenv("INPUT_COVERAGE-THRESHOLD", raising=False)

    def test_unset_report_gives_empty_list(self, monkeypatch):
        self._base_env(monkeypatch)
        assert parse_config().mutation_reports == []

    def test_unset_threshold_defaults_to_80(self, monkeypatch):
        self._base_env(monkeypatch)
        assert parse_config().mutation_threshold == 80

    def test_config_built_directly_defaults_mutation_fields(self):
        cfg = _required()
        assert cfg.mutation_reports == []
        assert cfg.mutation_threshold == 80

    def test_default_report_list_is_not_shared_between_configs(self):
        assert _required().mutation_reports is not _required().mutation_reports

    def test_single_report(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "mutation.json")
        assert parse_config().mutation_reports == ["mutation.json"]

    def test_comma_separated_reports_are_split_and_stripped(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "a.json, b/*.json")
        assert parse_config().mutation_reports == ["a.json", "b/*.json"]

    def test_multiline_reports_are_split(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "a.json\nb.json\n")
        assert parse_config().mutation_reports == ["a.json", "b.json"]

    def test_mixed_comma_and_newline_reports(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "a.json,b.json\nreports/**/*.json")
        assert parse_config().mutation_reports == ["a.json", "b.json", "reports/**/*.json"]

    def test_trailing_comma_drops_empty_entry(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "a.json,")
        assert parse_config().mutation_reports == ["a.json"]

    def test_empty_entries_between_separators_are_dropped(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "a.json,,\n\nb.json")
        assert parse_config().mutation_reports == ["a.json", "b.json"]

    def test_empty_report_gives_empty_list(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "")
        assert parse_config().mutation_reports == []

    def test_whitespace_only_report_gives_empty_list(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "  \n \t , ")
        assert parse_config().mutation_reports == []

    def test_report_input_goes_to_mutation_reports_not_coverage_files(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.delenv("INPUT_COVERAGE-FILE", raising=False)
        monkeypatch.setenv("INPUT_MUTATION-REPORT", "mutation.json")
        cfg = parse_config()
        assert (cfg.mutation_reports, cfg.coverage_files) == (["mutation.json"], [])

    def test_custom_threshold(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", "70")
        assert parse_config().mutation_threshold == 70

    def test_threshold_goes_to_mutation_threshold_not_coverage_threshold(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", "70")
        cfg = parse_config()
        assert (cfg.mutation_threshold, cfg.coverage_threshold) == (70, 80)

    def test_threshold_with_surrounding_spaces_is_accepted(self, monkeypatch):
        """int() strips whitespace, so coverage-threshold accepts " 70 " today; mirror it."""
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", " 70 ")
        assert parse_config().mutation_threshold == 70

    def test_threshold_zero_is_accepted(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", "0")
        assert parse_config().mutation_threshold == 0

    def test_threshold_hundred_is_accepted(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", "100")
        assert parse_config().mutation_threshold == 100

    def test_non_integer_threshold_raises(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", "abc")
        with pytest.raises(
            ValueError,
            match="^" + re.escape("mutation-threshold must be an integer, got: 'abc'") + "$",
        ):
            parse_config()

    def test_decimal_threshold_raises_integer_error(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", "70.5")
        with pytest.raises(ValueError, match="mutation-threshold must be an integer"):
            parse_config()

    def test_threshold_above_100_raises(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", "101")
        with pytest.raises(
            ValueError, match=f"^{re.escape('mutation-threshold must be 0-100, got: 101')}$"
        ):
            parse_config()

    def test_threshold_below_0_raises(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-THRESHOLD", "-1")
        with pytest.raises(
            ValueError, match=f"^{re.escape('mutation-threshold must be 0-100, got: -1')}$"
        ):
            parse_config()

    def test_coverage_threshold_integer_message_unchanged(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-THRESHOLD", "abc")
        with pytest.raises(
            ValueError,
            match="^" + re.escape("coverage-threshold must be an integer, got: 'abc'") + "$",
        ):
            parse_config()

    def test_coverage_threshold_range_message_unchanged(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_COVERAGE-THRESHOLD", "101")
        with pytest.raises(
            ValueError, match=f"^{re.escape('coverage-threshold must be 0-100, got: 101')}$"
        ):
            parse_config()


class TestSplitModeConfig:
    _DEFAULT_RESULT_DIR = os.path.join(tempfile.gettempdir(), "test-guard-result")
    _MISSING_KEY_WARNING = "ai-api-key is empty"

    def _base_env(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        # conftest clears the plain names; clear the INPUT_ ones too.
        for name in ("INPUT_MODE", "INPUT_AI-MIN-ROLE"):
            monkeypatch.delenv(name, raising=False)

    def test_defaults(self, monkeypatch):
        self._base_env(monkeypatch)
        cfg = parse_config()
        assert (cfg.mode, cfg.ai_min_role, cfg.result_dir) == (
            "all", "triage", self._DEFAULT_RESULT_DIR
        )

    def test_config_built_directly_defaults_split_fields(self):
        cfg = _required()
        assert (cfg.mode, cfg.ai_min_role, cfg.result_dir) == (
            "all", "triage", self._DEFAULT_RESULT_DIR
        )

    @pytest.mark.parametrize("raw", ["evaluate", " Publish ", "ALL"])
    def test_mode_is_trimmed_and_lowercased(self, monkeypatch, raw):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MODE", raw)
        assert parse_config().mode == raw.strip().lower()

    def test_unknown_mode_is_an_error(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MODE", "split")
        message = "mode must be one of all, evaluate, publish, got: 'split'"
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            parse_config()

    @pytest.mark.parametrize("raw", ["read", " Triage ", "WRITE", "maintain", "\tAdmin\n"])
    def test_each_role_is_accepted(self, monkeypatch, raw):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_AI-MIN-ROLE", raw)
        assert parse_config().ai_min_role == raw.strip().lower()

    def test_unknown_role_is_an_error(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_AI-MIN-ROLE", "owner")
        message = "ai-min-role must be one of read, triage, write, maintain, admin, got: 'owner'"
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            parse_config()

    @pytest.mark.parametrize(("value", "expected"), [("/r/t", "/r/t"), ("", None)])
    def test_result_dir_from_env(self, monkeypatch, value, expected):
        self._base_env(monkeypatch)
        monkeypatch.setenv("TEST_GUARD_RESULT_DIR", value)
        assert parse_config().result_dir == (expected or self._DEFAULT_RESULT_DIR)

    @pytest.mark.parametrize(
        ("mode", "warns"), [("evaluate", False), ("all", True), ("publish", True)]
    )
    def test_missing_ai_key(self, monkeypatch, capsys, mode, warns):
        # Layer 3 runs in publish, never in evaluate, so evaluate needs no key.
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MODE", mode)
        monkeypatch.setenv("INPUT_AI-ENABLED", "true")
        monkeypatch.delenv("INPUT_AI-API-KEY", raising=False)
        assert parse_config().ai_enabled is False
        assert (self._MISSING_KEY_WARNING in capsys.readouterr().out) is warns

    def test_evaluate_mode_turns_ai_off_even_with_a_key(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MODE", "evaluate")
        monkeypatch.setenv("INPUT_AI-ENABLED", "true")
        assert parse_config().ai_enabled is False


# The classes below pin how inputs are read from the environment, the defaults
# when nothing is set, and the exact warnings and errors a user sees for bad
# input. Each starts from a clean environment.
@pytest.fixture
def _clean_env(monkeypatch):
    """Start a test from an environment with no inputs and a valid GitHub context."""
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


@pytest.mark.usefixtures("_clean_env")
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


@pytest.mark.usefixtures("_clean_env")
class TestGithubContext:
    def test_event_name_comes_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request_target")
        assert parse_config().event_name == "pull_request_target"

    def test_event_name_is_unknown_when_github_does_not_say(self):
        assert parse_config().event_name == "unknown"


@pytest.mark.usefixtures("_clean_env")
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


@pytest.mark.usefixtures("_clean_env")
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


@pytest.mark.usefixtures("_clean_env")
class TestConfidenceThresholdErrors:
    def test_non_numeric_value_is_rejected_with_the_offending_text(self, monkeypatch):
        monkeypatch.setenv("INPUT_AI-API-KEY", "sk-fake")
        monkeypatch.setenv("INPUT_AI-CONFIDENCE-THRESHOLD", "high")
        with pytest.raises(ValueError) as exc:
            parse_config()
        assert str(exc.value) == "ai-confidence-threshold must be a float, got: 'high'"


@pytest.mark.usefixtures("_clean_env")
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


# A pull_request payload's head commit, as GitHub writes it: 40 lowercase hex characters.
_EVENT_SHA = "0909114c3e5d2f8a7b6c5d4e3f2a1b0c9d8e7f6a"

_SetEvent = Callable[[str | bytes], None]


@pytest.fixture
def set_event(
    monkeypatch: pytest.MonkeyPatch, write_event: Callable[[str | bytes], Path]
) -> _SetEvent:
    """Point GITHUB_EVENT_PATH at a file holding the given content (json.dumps for a payload)."""

    def set_(content: str | bytes) -> None:
        monkeypatch.setenv("GITHUB_EVENT_PATH", str(write_event(content)))

    return set_


def _pr_with_sha(sha: object) -> dict[str, object]:
    """A `.pull_request` object whose head names sha."""
    return {"number": 16, "head": {"sha": sha}}


def _with_sha(sha: object) -> dict[str, object]:
    return {"pull_request": _pr_with_sha(sha)}


def _forty(sha: str) -> str:
    """A non-hex case, checked at collection to be 40 characters: only the hex check fails it."""
    assert len(sha) == 40, sha
    return sha


@pytest.mark.usefixtures("_clean_env")
class TestEventPullRequest:
    """_event_pull_request: the `.pull_request` object of the event file, or None.

    Anything unexpected yields None, never a raise: the callers then fall back to
    GITHUB_REF and skip the stale-rerun check, which is what a local run needs.
    """

    def test_returns_the_pull_request_object(self, set_event: _SetEvent):
        set_event(json.dumps(_with_sha(_EVENT_SHA)))
        assert config_module._event_pull_request() == _pr_with_sha(_EVENT_SHA)

    @pytest.mark.parametrize(
        "event_path",
        [
            pytest.param(None, id="unset"),
            pytest.param("", id="empty"),
            pytest.param("{tmp}/absent.json", id="missing file"),
            pytest.param("{tmp}", id="a directory"),
        ],
    )
    def test_none_for_an_unusable_event_path(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, event_path: str | None
    ):
        if event_path is not None:
            monkeypatch.setenv("GITHUB_EVENT_PATH", event_path.format(tmp=tmp_path))
        assert config_module._event_pull_request() is None

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(b"\xff\xfe{", id="not utf-8"),
            pytest.param('{"pull_request": {"head": {"sha": ', id="not json: truncated"),
            pytest.param("not json at all", id="not json: text"),
            pytest.param("", id="not json: empty file"),
            pytest.param(json.dumps([_with_sha(_EVENT_SHA)]), id="not an object: list"),
            pytest.param(json.dumps(_EVENT_SHA), id="not an object: string"),
            pytest.param(json.dumps(None), id="not an object: null"),
            pytest.param(json.dumps(40), id="not an object: number"),
        ],
    )
    def test_none_for_an_unusable_event_file(self, set_event: _SetEvent, content: str | bytes):
        set_event(content)
        assert config_module._event_pull_request() is None

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param({}, id="no pull_request: empty payload"),
            pytest.param({"push": {"head": {"sha": _EVENT_SHA}}}, id="no pull_request: push"),
            pytest.param({"head": {"sha": _EVENT_SHA}}, id="no pull_request: top-level head"),
            pytest.param({"pull_request": None}, id="pull_request: null"),
            pytest.param(
                {"pull_request": [{"head": {"sha": _EVENT_SHA}}]}, id="pull_request: list"
            ),
            pytest.param({"pull_request": _EVENT_SHA}, id="pull_request: string"),
        ],
    )
    def test_none_without_a_pull_request_object(self, set_event: _SetEvent, payload: object):
        set_event(json.dumps(payload))
        assert config_module._event_pull_request() is None


class TestHeadShaFromEvent:
    """_head_sha_from_event(pull_request): the PR head commit the event was for, or None.

    It reads the `.pull_request` object it is given, never the event file. Anything
    unexpected yields None, never a raise: the caller then skips the stale-rerun check.
    """

    @pytest.mark.parametrize(
        "sha",
        [
            pytest.param(_EVENT_SHA, id="digits and letters"),
            pytest.param("0123456789" * 4, id="all digits"),
            pytest.param("abcdef" * 6 + "abcd", id="all letters"),
        ],
    )
    def test_returns_the_head_sha_of_the_pull_request(self, sha: str):
        assert config_module._head_sha_from_event(_pr_with_sha(sha)) == sha

    def test_none_without_a_pull_request(self):
        assert config_module._head_sha_from_event(None) is None

    @pytest.mark.usefixtures("_clean_env")
    def test_does_not_read_the_event_file(self, set_event: _SetEvent):
        # The file names another commit: only the object given counts.
        set_event(json.dumps(_with_sha("0123456789" * 4)))
        assert config_module._head_sha_from_event(_pr_with_sha(_EVENT_SHA)) == _EVENT_SHA

    @pytest.mark.parametrize(
        "pull_request",
        [
            pytest.param({}, id="no head: empty object"),
            pytest.param({"number": 16}, id="no head"),
            pytest.param({"number": 16, "head": None}, id="head: null"),
            pytest.param({"number": 16, "head": _EVENT_SHA}, id="head: string"),
            pytest.param({"number": 16, "head": [{"sha": _EVENT_SHA}]}, id="head: list"),
            pytest.param({"number": 16, "base": {"sha": _EVENT_SHA}}, id="base only"),
            pytest.param({"head": {"ref": "main"}}, id="no sha in the head"),
        ],
    )
    def test_none_without_a_head_object_holding_a_sha(self, pull_request: dict[str, object]):
        assert config_module._head_sha_from_event(pull_request) is None

    @pytest.mark.parametrize(
        "sha",
        [
            pytest.param(None, id="not a string: null"),
            pytest.param(int("1" * 40), id="not a string: number"),
            pytest.param(True, id="not a string: boolean"),
            pytest.param([_EVENT_SHA], id="not a string: list"),
            pytest.param({"sha": _EVENT_SHA}, id="not a string: object"),
            pytest.param("", id="length: empty"),
            pytest.param(_EVENT_SHA[:7], id="length: short sha"),
            pytest.param(_EVENT_SHA[:39], id="length: 39 characters"),
            pytest.param(_EVENT_SHA + "0", id="length: 41 characters"),
            pytest.param(_EVENT_SHA * 2, id="length: 80 characters"),
            # 41 characters, which a "$"-anchored pattern would still accept.
            pytest.param(_EVENT_SHA + "\n", id="length: valid sha then a newline"),
            pytest.param(_EVENT_SHA.upper(), id="uppercase: all"),
            pytest.param("A" + _EVENT_SHA[1:], id="uppercase: one letter first"),
            pytest.param(_EVENT_SHA[:39] + "F", id="uppercase: one letter last"),
            pytest.param(_forty("g" + _EVENT_SHA[1:]), id="not hex: g first"),
            pytest.param(_forty(_EVENT_SHA[:39] + "g"), id="not hex: g last"),
            pytest.param(_forty(_EVENT_SHA[:20] + "X" + _EVENT_SHA[21:]), id="not hex: X"),
            pytest.param(_forty(_EVENT_SHA[:20] + "-" + _EVENT_SHA[21:]), id="not hex: dash"),
            pytest.param(_forty(" " + _EVENT_SHA[1:]), id="not hex: leading space"),
            pytest.param(_forty(_EVENT_SHA[:39] + "\n"), id="not hex: trailing newline"),
            pytest.param(_forty("z" * 40), id="not hex: all z"),
        ],
    )
    def test_none_unless_the_sha_is_40_lowercase_hex(self, sha: object):
        assert config_module._head_sha_from_event(_pr_with_sha(sha)) is None

    def test_does_not_depend_on_the_pr_number(self):
        pull_request: dict[str, object] = {"number": "not a number", "head": {"sha": _EVENT_SHA}}
        assert config_module._head_sha_from_event(pull_request) == _EVENT_SHA


class TestPrNumberFromEvent:
    """_pr_number_from_event(pull_request): `.number` of the object given, or None."""

    @pytest.mark.parametrize("number", [0, 1, 16, 180])
    def test_returns_the_number(self, number: int):
        assert config_module._pr_number_from_event({"number": number}) == number

    def test_none_without_a_pull_request(self):
        assert config_module._pr_number_from_event(None) is None

    @pytest.mark.usefixtures("_clean_env")
    def test_does_not_read_the_event_file(self, set_event: _SetEvent):
        # The file names another PR: only the object given counts.
        set_event(json.dumps({"pull_request": {"number": 99}}))
        assert config_module._pr_number_from_event({"number": 16}) == 16

    @pytest.mark.parametrize(
        "pull_request",
        [
            pytest.param({}, id="no number"),
            pytest.param({"number": None}, id="number: null"),
            pytest.param({"number": "16"}, id="number: string"),
            pytest.param({"number": 16.0}, id="number: float"),
            pytest.param({"number": [16]}, id="number: list"),
            pytest.param({"number": True}, id="number: true"),
            pytest.param({"number": False}, id="number: false"),
        ],
    )
    def test_none_unless_the_number_is_an_int(self, pull_request: dict[str, object]):
        assert config_module._pr_number_from_event(pull_request) is None

    def test_reads_the_number_when_the_head_sha_is_unusable(self):
        assert config_module._pr_number_from_event({"number": 16, "head": None}) == 16


class TestEventHeadShaField:
    def test_defaults_to_none(self):
        assert _required().event_head_sha is None

    def test_is_the_last_field(self):
        assert dataclasses.fields(Config)[-1].name == "event_head_sha"

    def test_keeps_the_value_given(self):
        assert _required(event_head_sha=_EVENT_SHA).event_head_sha == _EVENT_SHA


@pytest.mark.usefixtures("_clean_env")
class TestParseConfigEventHeadSha:
    def test_filled_from_the_event_payload(self, set_event: _SetEvent):
        set_event(json.dumps(_with_sha(_EVENT_SHA)))
        cfg = parse_config()
        assert (cfg.pr_number, cfg.event_head_sha) == (16, _EVENT_SHA)

    def test_none_without_an_event_payload(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
        cfg = parse_config()
        assert (cfg.pr_number, cfg.event_head_sha) == (42, None)

    def test_none_when_the_payload_sha_is_invalid(self, set_event: _SetEvent):
        set_event(json.dumps(_with_sha(_EVENT_SHA.upper())))
        cfg = parse_config()
        assert (cfg.pr_number, cfg.event_head_sha) == (16, None)

    def test_filled_even_when_the_pr_number_comes_from_the_ref(
        self, monkeypatch: pytest.MonkeyPatch, set_event: _SetEvent
    ):
        set_event(json.dumps({"pull_request": {"head": {"sha": _EVENT_SHA}}}))
        monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
        cfg = parse_config()
        assert (cfg.pr_number, cfg.event_head_sha) == (42, _EVENT_SHA)


@pytest.mark.usefixtures("_clean_env")
class TestParseConfigReadsTheEventOnce:
    """parse_config reads the event file once; the PR number and head SHA share that read."""

    def test_reads_the_event_pull_request_once(
        self, monkeypatch: pytest.MonkeyPatch, set_event: _SetEvent
    ):
        set_event(json.dumps(_with_sha(_EVENT_SHA)))
        real = config_module._event_pull_request
        calls: list[None] = []

        def counting() -> dict[str, object] | None:
            calls.append(None)
            return real()

        monkeypatch.setattr(config_module, "_event_pull_request", counting)
        cfg = parse_config()
        assert (len(calls), cfg.pr_number, cfg.event_head_sha) == (1, 16, _EVENT_SHA)

    def test_both_values_come_from_the_first_read(self, monkeypatch: pytest.MonkeyPatch):
        # A second read would see another payload; neither value may come from it.
        reads = iter([
            {"number": 7, "head": {"sha": _EVENT_SHA}},
            {"number": 8, "head": {"sha": "0123456789" * 4}},
        ])
        monkeypatch.setattr(config_module, "_event_pull_request", lambda: next(reads))
        cfg = parse_config()
        assert (cfg.pr_number, cfg.event_head_sha) == (7, _EVENT_SHA)

    def test_both_values_come_from_one_payload_file(
        self, monkeypatch: pytest.MonkeyPatch, set_event: _SetEvent
    ):
        set_event(json.dumps({"pull_request": {"number": 180, "head": {"sha": _EVENT_SHA}}}))
        monkeypatch.setenv("GITHUB_REF", "refs/pull/42/merge")
        cfg = parse_config()
        assert (cfg.pr_number, cfg.event_head_sha) == (180, _EVENT_SHA)


def _warning_lines(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith("::warning::")]


class TestMutationPathsConfig:
    """mutation-paths: globs split like mutation-report; useless without a report."""

    def _base_env(self, monkeypatch, report: str | None = "mutation.json"):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
        # No AI key warning: every ::warning:: line left comes from mutation-paths.
        monkeypatch.setenv("INPUT_AI-ENABLED", "false")
        monkeypatch.delenv("INPUT_MUTATION-PATHS", raising=False)
        if report is None:
            monkeypatch.delenv("INPUT_MUTATION-REPORT", raising=False)
        else:
            monkeypatch.setenv("INPUT_MUTATION-REPORT", report)

    def test_config_built_directly_has_no_mutation_paths(self):
        assert _required().mutation_paths == []

    def test_default_path_list_is_not_shared_between_configs(self):
        assert _required().mutation_paths is not _required().mutation_paths

    def test_unset_paths_give_an_empty_list(self, monkeypatch):
        self._base_env(monkeypatch)
        assert parse_config().mutation_paths == []

    def test_single_path(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "src/**/*.php")
        assert parse_config().mutation_paths == ["src/**/*.php"]

    def test_comma_separated_paths_are_split_and_stripped(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", " src/**/*.php , lib/*.php ")
        assert parse_config().mutation_paths == ["src/**/*.php", "lib/*.php"]

    def test_multiline_paths_are_split(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "src/**/*.php\nlib/*.php\n")
        assert parse_config().mutation_paths == ["src/**/*.php", "lib/*.php"]

    def test_mixed_comma_and_newline_paths_drop_blank_entries(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "a/*.py,,\n\n b/*.py ,\t\nc/*.py")
        assert parse_config().mutation_paths == ["a/*.py", "b/*.py", "c/*.py"]

    def test_empty_paths_give_an_empty_list(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "")
        assert parse_config().mutation_paths == []

    def test_whitespace_only_paths_give_an_empty_list(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "  \n \t , ")
        assert parse_config().mutation_paths == []

    @pytest.mark.parametrize(
        ("raw", "kept"),
        [
            ("./src/**/*.php", "src/**/*.php"),
            ("././src/*.py", "src/*.py"),
            (" ./lib/*.php ", "lib/*.php"),
            ("src/./x.py", "src/./x.py"),
            (".github/*.yml", ".github/*.yml"),
        ],
    )
    def test_a_leading_dot_slash_is_dropped(self, monkeypatch, raw: str, kept: str):
        # Git paths never start with "./", so such a pattern would match nothing.
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", raw)
        assert parse_config().mutation_paths == [kept]

    def test_an_absolute_path_prints_a_warning_and_is_kept(self, monkeypatch, capsys):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "src/*.py,/app/src/**/*.php")
        cfg = parse_config()
        warnings = _warning_lines(capsys.readouterr().out)
        assert cfg.mutation_paths == ["src/*.py", "/app/src/**/*.php"]
        assert len(warnings) == 1
        assert "/app/src/**/*.php" in warnings[0]
        assert "relative to the repository root" in warnings[0]

    def test_relative_paths_print_no_path_warning(self, monkeypatch, capsys):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "./src/*.py,lib/**")
        parse_config()
        assert _warning_lines(capsys.readouterr().out) == []

    def test_paths_input_goes_to_mutation_paths_not_mutation_reports(self, monkeypatch):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "src/**/*.php")
        cfg = parse_config()
        assert (cfg.mutation_paths, cfg.mutation_reports) == (["src/**/*.php"], ["mutation.json"])

    def test_paths_without_a_report_print_one_warning(self, monkeypatch, capsys):
        self._base_env(monkeypatch, report=None)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "src/**/*.php")
        cfg = parse_config()
        warnings = _warning_lines(capsys.readouterr().out)
        assert len(warnings) == 1
        assert "mutation-paths" in warnings[0]
        assert "Layer 0" in warnings[0]
        assert cfg.mutation_paths == ["src/**/*.php"]

    def test_paths_with_an_empty_report_print_the_warning(self, monkeypatch, capsys):
        self._base_env(monkeypatch, report=" , ")
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "src/**/*.php")
        parse_config()
        warnings = _warning_lines(capsys.readouterr().out)
        assert len(warnings) == 1
        assert "mutation-paths" in warnings[0]

    def test_paths_with_a_report_print_no_warning(self, monkeypatch, capsys):
        self._base_env(monkeypatch)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", "src/**/*.php")
        parse_config()
        assert _warning_lines(capsys.readouterr().out) == []

    def test_neither_paths_nor_report_print_no_warning(self, monkeypatch, capsys):
        self._base_env(monkeypatch, report=None)
        parse_config()
        assert _warning_lines(capsys.readouterr().out) == []

    def test_blank_paths_without_a_report_print_no_warning(self, monkeypatch, capsys):
        self._base_env(monkeypatch, report=None)
        monkeypatch.setenv("INPUT_MUTATION-PATHS", " \n , ")
        parse_config()
        assert _warning_lines(capsys.readouterr().out) == []

    def test_report_without_paths_prints_no_warning(self, monkeypatch, capsys):
        self._base_env(monkeypatch)
        parse_config()
        assert _warning_lines(capsys.readouterr().out) == []
