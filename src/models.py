"""Shared data models for test-guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Verdict(Enum):
    """Test adequacy verdict for a file or overall report.

    Priority (worst-wins): FAIL > WARNING > PASS > SKIP.
    SKIP means the layer was unable to produce a verdict (e.g., no coverage data).
    """
    PASS = "pass"
    FAIL = "fail"
    WARNING = "warning"
    SKIP = "skip"


class MutantStatus(Enum):
    """Mutant status; the values are the mutation testing report schema strings."""

    KILLED = "Killed"
    SURVIVED = "Survived"
    NO_COVERAGE = "NoCoverage"
    TIMEOUT = "Timeout"
    COMPILE_ERROR = "CompileError"
    RUNTIME_ERROR = "RuntimeError"
    IGNORED = "Ignored"
    PENDING = "Pending"


@dataclass(frozen=True)
class Mutant:
    """One mutant from a mutation report, whatever engine wrote it.

    Attributes:
        file: Path as written in the report until normalize_mutant_paths() makes it
            git-relative.
        line: 1-based line where the mutation starts.
        mutator: Name of the mutation operator.
        status: What the test run did to the mutant.
        diff: The change as unified-diff-like text; "" when the report has none.
    """

    file: str
    line: int
    mutator: str
    status: MutantStatus
    diff: str = ""


@dataclass(frozen=True)
class FileVerdict:
    """Verdict for a single file."""

    file: str
    verdict: Verdict
    reason: str
    layer: str
    matched_test: str | None = None
    # All test files matched to this source (a class/module can have several:
    # unit + integration + e2e). matched_test stays the canonical one for
    # reporting; matched_tests carries the full set for batching.
    matched_tests: tuple[str, ...] = ()


@dataclass
class LayerResult:
    """Result from one layer of analysis.

    Attributes:
        layer: Layer identifier (e.g., "layer1", "layer2", "layer3").
        verdict: Verdict for this layer (PASS/FAIL/WARNING/SKIP).
        details: Human-readable summary of the layer's findings.
        file_verdicts: Per-file verdicts produced by this layer.
        short_circuit: If True, this layer's verdict is final (Layer 2 in AI-disabled mode).
        coverage_details: Per-file coverage percentages (populated by Layer 1).
        unmeasurable_files: Changed source files that ARE in the coverage report
            but have no executable changed lines, so there is nothing to cover
            (populated by Layer 1, consumed by Layer 3's Gate 2).
    """

    layer: str
    verdict: Verdict
    details: str
    file_verdicts: list[FileVerdict]
    short_circuit: bool = False
    coverage_details: dict[str, float] | None = None
    unmeasurable_files: set[str] = field(default_factory=lambda: set[str]())


@dataclass
class Report:
    """Final report aggregating all layers.

    deciding_layers() says which layers decide: Layer 3 alone when it ran and returned
    non-SKIP, otherwise every other layer. overall_verdict is the worst verdict among
    them: FAIL > WARNING > PASS > SKIP.
    """

    # Use default_factory to create a new list per instance (avoid mutable default).
    layers: list[LayerResult] = field(default_factory=lambda: list[LayerResult]())
    summary: str | None = None

    def deciding_layers(self) -> list[LayerResult]:
        """The layers whose verdicts make up overall_verdict.

        Layer 3 is authoritative: if it ran and returned non-SKIP, it decides alone.
        Otherwise (Layer 3 skipped or didn't run) every other layer decides, worst wins.
        """
        layer3_results = [lr for lr in self.layers if lr.layer == "layer3"]
        if layer3_results and layer3_results[-1].verdict != Verdict.SKIP:
            return [layer3_results[-1]]
        return [lr for lr in self.layers if lr.layer != "layer3"]

    @property
    def overall_verdict(self) -> Verdict:
        """Worst verdict among the deciding layers: FAIL > WARNING > PASS > SKIP."""
        verdicts = {lr.verdict for lr in self.deciding_layers()}
        for verdict in (Verdict.FAIL, Verdict.WARNING, Verdict.PASS):
            if verdict in verdicts:
                return verdict
        return Verdict.SKIP
