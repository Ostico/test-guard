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
