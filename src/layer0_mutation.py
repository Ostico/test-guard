"""Layer 0: judge the changed lines by their covered mutation score (MSI).

Covered MSI = (killed + timeout) / (killed + timeout + survived), counting only
mutants on lines the PR adds. NoCoverage, CompileError, RuntimeError, Ignored and
Pending mutants are not counted: Layer 1 already judges coverage.

Verdicts:
    PR MSI below the threshold: FAIL, final (short_circuit).
    PR passes but a file is below: WARNING.
    Every file at or above: PASS.
    No counted mutant on the changed lines: SKIP.
    A report missing or unreadable: FAIL, final.
"""

from __future__ import annotations

import math

from src.diff_utils import added_lines
from src.models import (
    FileVerdict,
    LayerResult,
    Mutant,
    MutantStatus,
    MutationFileStats,
    Verdict,
    covered_msi,
)
from src.mutation_normalizer import MutationReportError, load_mutation_reports

_LAYER = "layer0"

# Killed and Timeout count as killed; Survived is the rest of the covered MSI.
_COUNTED = frozenset({MutantStatus.KILLED, MutantStatus.TIMEOUT, MutantStatus.SURVIVED})


def run_layer0(
    report_patterns: list[str], threshold: int, file_diffs: dict[str, str]
) -> LayerResult:
    """Judge the files in file_diffs (git path to GitHub patch) by their mutants.

    Prints a ``::warning::`` for each report whose mutants match none of the files.
    """
    try:
        reports = load_mutation_reports(report_patterns, list(file_diffs))
    except MutationReportError as err:
        return LayerResult(
            layer=_LAYER,
            verdict=Verdict.FAIL,
            details=f"Mutation report problem: {err}",
            file_verdicts=[],
            short_circuit=True,
        )

    # GitHub can send "patch": null (binary or huge files): nothing added to judge.
    changed = {path: added_lines(patch or "") for path, patch in file_diffs.items()}
    on_changed_lines: list[Mutant] = []
    for path, mutants in reports:
        if changed and mutants and not any(m.file in changed for m in mutants):
            print(f"::warning::Mutation report {path} matches none of the changed files")
        on_changed_lines.extend(m for m in mutants if m.line in changed.get(m.file, ()))

    stats = _file_stats(on_changed_lines)
    if not stats:
        return LayerResult(
            layer=_LAYER,
            verdict=Verdict.SKIP,
            details="No mutant on the changed lines was killed or survived",
            file_verdicts=[],
        )
    return _judge(stats, threshold)


def _file_stats(mutants: list[Mutant]) -> list[MutationFileStats]:
    """One MutationFileStats per file with counted mutants, in first-seen order."""
    counted: dict[str, list[Mutant]] = {}
    for mutant in mutants:
        if mutant.status in _COUNTED:
            counted.setdefault(mutant.file, []).append(mutant)
    stats: list[MutationFileStats] = []
    for file, file_mutants in counted.items():
        survivors = tuple(m for m in file_mutants if m.status == MutantStatus.SURVIVED)
        stats.append(
            MutationFileStats(
                file=file,
                killed=len(file_mutants) - len(survivors),
                survived=len(survivors),
                survivors=survivors,
            )
        )
    return stats


def _meets(killed: int, counted: int, threshold: int) -> bool:
    """100 * killed / counted >= threshold, in integers so no float drift."""
    return 100 * killed >= threshold * counted


def _shown_msi(killed: int, counted: int, threshold: int) -> str:
    """The covered MSI to one decimal, never rounded up to a threshold it misses.

    79.96% under an 80% threshold shows as 79.9%, not 80.0%.
    """
    msi = covered_msi(killed, counted)
    if not _meets(killed, counted, threshold) and round(msi, 1) >= threshold:
        msi = math.floor(msi * 10) / 10
    return f"{msi:.1f}%"


def _judge(stats: list[MutationFileStats], threshold: int) -> LayerResult:
    killed = sum(s.killed for s in stats)
    survived = sum(s.survived for s in stats)
    pr_passes = _meets(killed, killed + survived, threshold)
    below = Verdict.WARNING if pr_passes else Verdict.FAIL

    file_verdicts = [
        FileVerdict(
            file=s.file,
            verdict=Verdict.PASS if _meets(s.killed, s.counted, threshold) else below,
            reason=(
                f"covered MSI {_shown_msi(s.killed, s.counted, threshold)} "
                f"({s.killed} killed, {s.survived} survived)"
            ),
            layer=_LAYER,
        )
        for s in stats
    ]
    # When the PR fails, some file is below too (the PR score is a weighted mean).
    any_below = any(fv.verdict != Verdict.PASS for fv in file_verdicts)
    verdict = below if any_below else Verdict.PASS

    files = "file" if len(stats) == 1 else "files"
    details = (
        f"Covered MSI {_shown_msi(killed, killed + survived, threshold)} on the changed lines "
        f"of {len(stats)} {files} (threshold {threshold}%): {killed} killed, "
        f"{survived} survived"
    )
    return LayerResult(
        layer=_LAYER,
        verdict=verdict,
        details=details,
        file_verdicts=file_verdicts,
        short_circuit=verdict == Verdict.FAIL,
        mutation_stats=stats,
    )
