"""Shared data models for test-guard."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

# A full commit SHA as GitHub sends it: 40 lowercase hex digits.
FULL_SHA = re.compile(r"[0-9a-f]{40}")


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
        key: What tells two mutants of one engine apart when they share file, line
            and mutator, so reports on the same code (unit and integration runs) can
            be merged; "" when unknown.
    """

    file: str
    line: int
    mutator: str
    status: MutantStatus
    diff: str = ""
    key: str = ""


@dataclass(frozen=True)
class MutationFileStats:
    """Covered mutation score of one file's changed lines (Layer 0).

    Attributes:
        file: Git-relative path.
        killed: Killed plus Timeout mutants (a static-analysis kill is Killed).
        survived: Survived mutants.
        survivors: The survived mutants, in report order (merged across reports:
            first-seen order, copies of one mutant together).
    """

    file: str
    killed: int
    survived: int
    survivors: tuple[Mutant, ...]

    @property
    def counted(self) -> int:
        return self.killed + self.survived

    @property
    def msi(self) -> float:
        """Covered MSI in percent; only built for files with counted mutants."""
        return covered_msi(self.killed, self.counted)


def covered_msi(killed: int, counted: int) -> float:
    """Killed share of the counted mutants, in percent; counted must be above 0."""
    return 100.0 * killed / counted


def shown_msi(killed: int, counted: int, below: bool) -> str:
    """Covered MSI to one decimal, in integers so no float drift; counted must be above 0.

    A score below its threshold is rounded down, so it never shows higher than it is
    (79.96% under 80% shows 79.9%); any other score is rounded half up.
    """
    tenths = 1000 * killed // counted if below else (2000 * killed + counted) // (2 * counted)
    return f"{tenths // 10}.{tenths % 10}%"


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
        layer: Layer identifier (e.g., "layer0", "layer1", "layer2", "layer3").
        verdict: Verdict for this layer (PASS/FAIL/WARNING/SKIP).
        details: Human-readable summary of the layer's findings.
        file_verdicts: Per-file verdicts produced by this layer.
        short_circuit: If True, this layer's verdict is final (Layer 2 in AI-disabled mode).
        coverage_details: Per-file coverage percentages (populated by Layer 1).
        unmeasurable_files: Changed source files that ARE in the coverage report
            but have no executable changed lines, so there is nothing to cover
            (populated by Layer 1, consumed by Layer 3's Gate 2).
        mutation_stats: Per-file covered mutation scores (populated by Layer 0).
        error: Why the layer could not finish, when an external call failed
            (today, Layer 3's AI); None when it finished. Ready to show: the AI
            key is masked and the text is cut to layer3_ai._ERROR_CAP characters.
    """

    layer: str
    verdict: Verdict
    details: str
    file_verdicts: list[FileVerdict]
    short_circuit: bool = False
    coverage_details: dict[str, float] | None = None
    unmeasurable_files: set[str] = field(default_factory=lambda: set[str]())
    mutation_stats: list[MutationFileStats] = field(
        default_factory=lambda: list[MutationFileStats]()
    )
    error: str | None = None


# A deciding Layer 3 replaces Layers 1 and 2 (and any earlier Layer 3 result); every
# other layer (today, Layer 0) keeps its say.
_OVERRIDDEN_BY_LAYER3 = frozenset({"layer1", "layer2", "layer3"})


@dataclass
class Report:
    """Final report aggregating all layers.

    deciding_layers() says which layers decide: when Layer 3 ran and returned non-SKIP,
    Layer 3 and every layer it does not override (today, Layer 0); otherwise every
    layer but Layer 3.
    overall_verdict is the worst verdict among them: FAIL > WARNING > PASS > SKIP.
    """

    # Use default_factory to create a new list per instance (avoid mutable default).
    layers: list[LayerResult] = field(default_factory=lambda: list[LayerResult]())
    summary: str | None = None
    # Lines publish adds to the report, e.g. why Layer 3 did not run.
    notes: list[str] = field(default_factory=lambda: list[str]())

    def deciding_layers(self) -> list[LayerResult]:
        """The layers whose verdicts make up overall_verdict.

        Layer 0 (mutation evidence) always decides: it measured the tests directly.
        Layer 3 overrides Layers 1 and 2: if it ran and returned non-SKIP, it decides
        with every layer it does not override (today, Layer 0). Otherwise (Layer 3
        skipped or didn't run) every other layer decides, worst wins.
        """
        layer3_results = [lr for lr in self.layers if lr.layer == "layer3"]
        if layer3_results and layer3_results[-1].verdict != Verdict.SKIP:
            decider = layer3_results[-1]
            return [
                lr
                for lr in self.layers
                if lr is decider or lr.layer not in _OVERRIDDEN_BY_LAYER3
            ]
        return [lr for lr in self.layers if lr.layer != "layer3"]

    @property
    def overall_verdict(self) -> Verdict:
        """Worst verdict among the deciding layers: FAIL > WARNING > PASS > SKIP."""
        verdicts = {lr.verdict for lr in self.deciding_layers()}
        for verdict in (Verdict.FAIL, Verdict.WARNING, Verdict.PASS):
            if verdict in verdicts:
                return verdict
        return Verdict.SKIP
