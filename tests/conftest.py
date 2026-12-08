# pyright: reportUnknownParameterType=false, reportMissingTypeArgument=false
"""Shared test fixtures."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from src import globs
from src.models import FileVerdict, LayerResult, Report, Verdict
from tests.mutation_script_harness import Sandbox, ScriptSpec, build_template

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _no_leaking_env(monkeypatch):
    """Keep a shell's MODE or result directory from reaching parse_config.

    _env falls back to the plain name, and MODE is a common shell variable.
    A CI runner's GITHUB_BASE_REF would make Layer 0 diff the test checkout
    against a real branch: tests that need it set it themselves.
    """
    for name in ("MODE", "AI-MIN-ROLE", "TEST_GUARD_RESULT_DIR", "GITHUB_BASE_REF"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _cold_glob_cache():
    """Start every test with no glob variants cached.

    A pattern compiled by an earlier test would skip _compile, so mutation testing
    would see no test reaching it.
    """
    globs._cached_compile.cache_clear()


@pytest.fixture(scope="session")
def mutation_template(tmp_path_factory: pytest.TempPathFactory) -> Callable[[ScriptSpec], Path]:
    """The template repository of a mutation script, built once per session."""
    built: dict[str, Path] = {}

    def get(spec: ScriptSpec) -> Path:
        if spec.name not in built:
            built[spec.name] = build_template(tmp_path_factory.mktemp("template"), spec)
        return built[spec.name]

    return get


@pytest.fixture
def sb(
    tmp_path: Path, spec: ScriptSpec, mutation_template: Callable[[ScriptSpec], Path]
) -> Sandbox:
    """A sandbox for the mutation script of the `spec` fixture each test module defines."""
    return Sandbox(tmp_path, spec, mutation_template(spec))


@pytest.fixture
def write_event(tmp_path: Path) -> Callable[[str | bytes], Path]:
    """Write an event payload file in tmp_path and return its path.

    Callers pass the file's exact content: json.dumps for a payload, any other
    text for a malformed one. A str is written as UTF-8, bytes as given.
    """

    def write(content: str | bytes) -> Path:
        path = tmp_path / "event.json"
        path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
        return path

    return write


@pytest.fixture
def sample_cobertura() -> str:
    return (FIXTURES_DIR / "sample_cobertura.xml").read_text()


@pytest.fixture
def sample_changed_files() -> list[str]:
    return [
        "src/auth.py",
        "src/billing.py",
        "src/utils/helpers.py",
        "README.md",
        "migrations/001_init.sql",
    ]


@pytest.fixture
def sample_ai_response() -> dict:
    return json.loads((FIXTURES_DIR / "sample_ai_response.json").read_text())


@pytest.fixture
def sample_report() -> Report:
    return Report(
        layers=[
            LayerResult(
                layer="layer1",
                verdict=Verdict.PASS,
                details="Changed lines: 92% covered (threshold: 80%)",
                file_verdicts=[],
                short_circuit=True,
            ),
        ]
    )


@pytest.fixture
def full_report() -> Report:
    return Report(
        layers=[
            LayerResult("layer1", Verdict.FAIL, "Changed lines: 45% (threshold: 80%)", [], False),
            LayerResult(
                "layer2",
                Verdict.FAIL,
                "File matching: 1 pass, 1 fail",
                [
                    FileVerdict(
                        "src/auth.py", Verdict.PASS, "Test modified: tests/test_auth.py", "layer2"
                    ),
                    FileVerdict("src/billing.py", Verdict.FAIL, "No matching test file", "layer2"),
                ],
                False,
            ),
            LayerResult(
                "layer3",
                Verdict.WARNING,
                "AI verdict: warning (confidence: 82%)",
                [
                    FileVerdict(
                        "src/billing.py",
                        Verdict.FAIL,
                        "No edge case test for negatives",
                        "layer3",
                    ),
                ],
                False,
            ),
        ]
    )
