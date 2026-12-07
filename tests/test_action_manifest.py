"""Text checks on action.yml and README.md for the split mode (no YAML dependency)."""

import functools
import re
from pathlib import Path

import pytest

from src.result_artifact import RESULT_FILE

ROOT = Path(__file__).resolve().parent.parent
ACTION_YML = ROOT / "action.yml"
README = ROOT / "README.md"


def _text() -> str:
    return ACTION_YML.read_text(encoding="utf-8")


def _step(text: str, name: str) -> str:
    """The step block that starts with `    - name: <name>`, up to the next step or the end."""
    start = text.index(f"    - name: {name}\n")
    end = text.find("\n    - name: ", start + 1)
    return text[start:] if end == -1 else text[start : end + 1]


def _step_lines(name: str) -> list[str]:
    return [line.strip() for line in _step(_text(), name).splitlines()]


class TestActionManifest:
    def test_upload_step_appears_once(self):
        assert _text().count("    - name: Upload Test-Guard result\n") == 1

    def test_upload_step_pins_upload_artifact_to_a_commit(self):
        uses = [ln for ln in _step_lines("Upload Test-Guard result") if ln.startswith("uses: ")]
        assert len(uses) == 1
        assert re.fullmatch(r"uses: actions/upload-artifact@[0-9a-f]{40} # v\d+\.\d+\.\d+", uses[0])

    def test_upload_step_runs_always_in_evaluate_mode_only(self):
        assert "if: always() && inputs.mode == 'evaluate'" in _step_lines(
            "Upload Test-Guard result"
        )

    def test_upload_step_names_the_artifact_and_tolerates_a_missing_file(self):
        lines = _step_lines("Upload Test-Guard result")
        assert {"name: test-guard-result", "if-no-files-found: ignore"} <= set(lines)

    def test_upload_step_replaces_the_artifact_of_an_earlier_attempt(self):
        # A re-run of evaluate keeps the artifact name; without overwrite the upload fails.
        assert "overwrite: true" in _step_lines("Upload Test-Guard result")

    def test_upload_step_comes_after_run_test_guard(self):
        text = _text()
        assert text.index("    - name: Run Test Guard\n") < text.index(
            "    - name: Upload Test-Guard result\n"
        )

    def test_upload_path_is_the_result_file_in_the_result_dir(self):
        # evaluate writes RESULT_FILE into TEST_GUARD_RESULT_DIR; the upload must pick it up there.
        run_lines = _step_lines("Run Test Guard")
        result_dir = next(
            line.removeprefix("TEST_GUARD_RESULT_DIR: ")
            for line in run_lines
            if line.startswith("TEST_GUARD_RESULT_DIR: ")
        )
        assert f"path: {result_dir}/{RESULT_FILE}" in _step_lines("Upload Test-Guard result")


DOWNLOAD_STEP = "Download Test-Guard result"
DOWNLOAD_IF = (
    "if: inputs.mode == 'publish' && github.event_name == 'workflow_run' "
    "&& github.event.workflow_run.event == 'pull_request'"
)


def _download_lines() -> list[str]:
    return [line for line in _step_lines(DOWNLOAD_STEP) if line]


class TestDownloadStep:
    def test_download_step_appears_once(self):
        assert _text().count(f"    - name: {DOWNLOAD_STEP}\n") == 1

    def test_download_step_is_pinned_and_tolerates_no_artifact(self):
        # The whole step, line by line: nothing more, nothing less, in this order.
        assert _download_lines() == [
            f"- name: {DOWNLOAD_STEP}",
            DOWNLOAD_IF,
            "continue-on-error: true",
            "uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333 # v8.0.2",
            "with:",
            "name: test-guard-result",
            "run-id: ${{ github.event.workflow_run.id }}",
            "github-token: ${{ inputs.github-token }}",
            "path: ${{ runner.temp }}/test-guard-result",
        ]

    def test_download_step_pins_download_artifact_to_a_commit(self):
        uses = [ln for ln in _download_lines() if ln.startswith("uses: ")]
        assert len(uses) == 1
        assert re.fullmatch(
            r"uses: actions/download-artifact@[0-9a-f]{40} # v\d+\.\d+\.\d+", uses[0]
        )

    def test_download_step_runs_only_for_a_pull_request_workflow_run_in_publish_mode(self):
        assert DOWNLOAD_IF in _download_lines()

    def test_download_step_does_not_fail_the_job_when_there_is_no_artifact(self):
        assert "continue-on-error: true" in _download_lines()

    def test_download_step_reads_the_artifact_of_the_triggering_run(self):
        lines = _download_lines()
        assert "name: test-guard-result" in lines
        assert "run-id: ${{ github.event.workflow_run.id }}" in lines
        assert "github-token: ${{ inputs.github-token }}" in lines

    def test_download_step_comes_before_run_test_guard(self):
        text = _text()
        assert text.index(f"    - name: {DOWNLOAD_STEP}\n") < text.index(
            "    - name: Run Test Guard\n"
        )

    def test_download_path_is_the_directory_the_upload_step_reads_from(self):
        # publish reads RESULT_FILE from TEST_GUARD_RESULT_DIR; it must be where the download lands.
        upload_path = next(
            ln.removeprefix("path: ")
            for ln in _step_lines("Upload Test-Guard result")
            if ln.startswith("path: ")
        )
        download_path = next(
            ln.removeprefix("path: ") for ln in _download_lines() if ln.startswith("path: ")
        )
        assert download_path == upload_path.removesuffix(f"/{RESULT_FILE}")
        assert download_path.startswith("${{ runner.temp }}/")

    def test_download_path_is_the_result_dir_run_test_guard_reads(self):
        result_dir = next(
            line.removeprefix("TEST_GUARD_RESULT_DIR: ")
            for line in _step_lines("Run Test Guard")
            if line.startswith("TEST_GUARD_RESULT_DIR: ")
        )
        assert f"path: {result_dir}" in _download_lines()


def _input_names() -> list[str]:
    """Input keys of action.yml: the two-space-indented `<name>:` lines under `inputs:`."""
    text = _text()
    start = text.index("\ninputs:\n")
    end = text.index("\nruns:\n", start)
    return re.findall(r"^  ([A-Za-z0-9_-]+):[ \t]*$", text[start:end], flags=re.MULTILINE)


@functools.cache
def _readme() -> str:
    return README.read_text(encoding="utf-8")


class TestReadmeInputs:
    def test_input_parser_finds_the_known_inputs(self):
        # Guards the parametrized test below against a parser that returns nothing.
        names = _input_names()
        assert names
        assert {"coverage-file", "mode", "ai-min-role", "github-token"} <= set(names)

    @pytest.mark.parametrize("name", _input_names())
    def test_readme_documents_every_input(self, name: str):
        # A row of the inputs table, not any mention in the prose.
        assert f"\n| `{name}` |" in _readme()

    def test_readme_documents_mutation_paths(self):
        assert "\n| `mutation-paths` |" in _readme()


def _input_block(name: str) -> list[str]:
    """The stripped lines of one input's block under `inputs:`, its `<name>:` line first."""
    text = _text()
    start = text.index(f"\n  {name}:\n", text.index("\ninputs:\n")) + 1
    end = re.search(r"^  [A-Za-z0-9_-]+:[ \t]*$|^runs:$", text[start + 1 :], flags=re.MULTILINE)
    assert end is not None
    return [line.strip() for line in text[start : start + 1 + end.start()].splitlines()]


class TestInputEnv:
    """Every input reaches src/main.py as an INPUT_<NAME> variable of the Run Test Guard step."""

    @pytest.mark.parametrize("name", [n for n in _input_names() if n != "github-token"])
    def test_run_step_passes_every_input(self, name: str):
        line = f"INPUT_{name.upper()}: ${{{{ inputs.{name} }}}}"
        assert line in _step_lines("Run Test Guard")

    def test_mutation_paths_is_an_input(self):
        assert "mutation-paths" in _input_names()

    def test_mutation_paths_defaults_to_empty(self):
        block = _input_block("mutation-paths")
        assert block[0] == "mutation-paths:"
        assert "default: ''" in block

    def test_run_step_passes_mutation_paths(self):
        assert "INPUT_MUTATION-PATHS: ${{ inputs.mutation-paths }}" in _step_lines(
            "Run Test Guard"
        )


@functools.cache
def _split_section() -> str:
    """README text under `## Split mode`, up to the next `## ` heading ('' if absent)."""
    return next((p for p in _readme().split("\n## ") if p.startswith("Split mode\n")), "")


@functools.cache
def _yaml_blocks() -> list[str]:
    return re.findall(r"```yaml\n(.*?)```", _split_section(), flags=re.DOTALL)


def _workflow(mode: str) -> str:
    """The yaml block of the section whose action step sets `mode: <mode>` ('' if none)."""
    for block in _yaml_blocks():
        if re.search(rf"^\s*mode:\s*{mode}\s*$", block, flags=re.MULTILINE):
            return block
    return ""


def _prose() -> str:
    """The split-mode section without its fenced code blocks."""
    return re.sub(r"```.*?```", "", _split_section(), flags=re.DOTALL)


class TestReadmeSplitMode:
    def test_readme_has_a_split_mode_section(self):
        assert _split_section()

    def test_section_has_an_evaluate_workflow_and_a_publish_workflow(self):
        assert _workflow("evaluate")
        assert _workflow("publish")

    def test_evaluate_workflow_runs_on_pull_request(self):
        block = _workflow("evaluate")
        assert re.search(r"^(on:\s*pull_request\s*$|\s+pull_request:)", block, flags=re.MULTILINE)

    def test_evaluate_workflow_does_not_use_pull_request_target(self):
        block = _workflow("evaluate")
        assert block
        assert "pull_request_target" not in block

    def test_evaluate_workflow_checks_out_the_code(self):
        assert "actions/checkout" in _workflow("evaluate")

    @pytest.mark.parametrize("permission", ["contents: read", "pull-requests: read"])
    def test_evaluate_workflow_grants_read_permissions(self, permission: str):
        assert permission in _workflow("evaluate")

    def test_evaluate_workflow_grants_no_write_permission(self):
        block = _workflow("evaluate")
        assert block
        assert not re.search(r":\s*write\b", block)

    def test_evaluate_workflow_passes_no_ai_api_key(self):
        block = _workflow("evaluate")
        assert block
        assert "ai-api-key" not in block

    def test_publish_workflow_runs_on_completed_workflow_run(self):
        block = _workflow("publish")
        assert "workflow_run" in block
        assert "workflows:" in block
        assert "types: [completed]" in block

    @pytest.mark.parametrize(
        "permission",
        ["pull-requests: write", "checks: write", "actions: read", "contents: read"],
    )
    def test_publish_workflow_grants_permission(self, permission: str):
        assert permission in _workflow("publish")

    def test_publish_workflow_does_not_check_out_code(self):
        block = _workflow("publish")
        assert block
        assert "actions/checkout" not in block

    def test_publish_workflow_passes_the_ai_key_from_a_secret(self):
        assert "ai-api-key: ${{ secrets." in _workflow("publish")

    def test_publish_workflow_passes_ai_min_role(self):
        assert "ai-min-role" in _workflow("publish")

    def test_publish_job_runs_for_pull_request_runs_only(self):
        assert "if: github.event.workflow_run.event == 'pull_request'" in _workflow("publish")

    def test_publish_concurrency_is_keyed_on_the_run_not_the_pull_request(self):
        # github.event.pull_request is empty on workflow_run.
        block = _workflow("publish")
        assert "concurrency:" in block
        assert "github.event.workflow_run.head_branch" in block
        assert "github.event.pull_request" not in block

    def test_section_says_one_evaluate_job_per_pull_request(self):
        assert "one evaluate job" in _prose()

    def test_section_warns_against_the_read_role_in_a_public_repository(self):
        line = next(ln for ln in _prose().splitlines() if "`ai-min-role: read`" in ln)
        assert "public" in line

    def test_section_names_the_test_guard_check_run_as_the_required_check(self):
        bullet = next(ln for ln in _prose().splitlines() if "required check" in ln)
        assert "`Test-Guard` check run" in bullet

    def test_publish_is_triggered_by_the_evaluate_workflow_name(self):
        name = re.search(r"^name: (.+)$", _workflow("evaluate"), flags=re.MULTILINE)
        assert name is not None
        assert f"workflows: [{name.group(1)}]" in _workflow("publish")

    @pytest.mark.parametrize(
        "phrase",
        [
            "ai-min-role",
            "Require approval for all external contributors",
            "spend",
            "default branch",
            "same commit",
        ],
    )
    def test_threat_model_mentions(self, phrase: str):
        _, sep, threat_model = _prose().partition("### Threat model")
        assert sep
        assert phrase.lower() in threat_model.lower()
