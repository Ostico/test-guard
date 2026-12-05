"""Text checks on action.yml: the steps the split mode adds (no YAML dependency)."""

import re
from pathlib import Path

from src.result_artifact import RESULT_FILE

ACTION_YML = Path(__file__).resolve().parent.parent / "action.yml"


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
