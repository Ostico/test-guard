"""Layer 0: judge the changed lines by their covered mutation score (MSI).

Covered MSI = (killed + timeout) / (killed + timeout + survived), counting only
mutants on lines the PR adds. NoCoverage, CompileError, RuntimeError, Ignored and
Pending mutants are not counted: Layer 1 already judges coverage.

Verdicts:
    PR MSI below the threshold: FAIL, final (short_circuit).
    PR passes but a file is below: WARNING.
    Every file at or above: PASS.
    No counted mutant on the changed lines: SKIP.
    A report missing or unreadable: FAIL, final. With mutation-paths set, a
    missing report is dropped instead when the PR adds no line under them.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Sequence
from dataclasses import replace

from src.diff_utils import added_lines
from src.models import (
    FileVerdict,
    LayerResult,
    Mutant,
    MutantStatus,
    MutationFileStats,
    Verdict,
    shown_msi,
)
from src.mutation_normalizer import (
    MutationReport,
    MutationReportError,
    load_mutation_reports,
    load_present_mutation_reports,
    missing_report_reason,
)
from src.workflow_commands import command_data

_LAYER = "layer0"

# Killed and Timeout count as killed; Survived is the rest of the covered MSI.
_COUNTED = frozenset({MutantStatus.KILLED, MutantStatus.TIMEOUT, MutantStatus.SURVIVED})
# Best status first when reports disagree; every other status ranks after Survived.
_RANK = {MutantStatus.KILLED: 0, MutantStatus.TIMEOUT: 1, MutantStatus.SURVIVED: 2}

# What makes two mutants the same one: (file, line, mutator, key).
_Identity = tuple[str, int, str, str]

# Two or more whole-segment `**/` in a row: at the start of the pattern or after a "/".
_DOUBLE_STAR_RUN = re.compile(r"(?<![^/])(?:\*\*/){2,}")


def matches_mutation_paths(path: str, patterns: Sequence[str]) -> bool:
    """Whether path matches one of the mutation-paths patterns.

    fnmatch rules, case-sensitive, so ``*`` also crosses ``/``; but ``**/`` also
    matches no directory at all, so ``src/**/*.php`` matches ``src/Foo.php``.
    """
    return any(
        fnmatch.fnmatchcase(path, variant)
        for pattern in patterns
        for variant in _zero_dir_variants(pattern)
    )


def _zero_dir_variants(pattern: str) -> list[str]:
    """The pattern with each whole-segment ``**/`` kept or dropped, in every combination.

    A ``**/`` is a whole segment at the start of the pattern or after a ``/``; inside a
    segment (``foo**/``) it is always kept. A run of whole-segment ``**/`` matches like
    one, so it is collapsed first: the variants double with each ``**/`` left.
    """
    pattern = _DOUBLE_STAR_RUN.sub("**/", pattern)
    head, sep, tail = pattern.partition("**/")
    if not sep:
        return [pattern]
    middles = (sep, "") if head[-1:] in ("", "/") else (sep,)
    return [head + middle + rest for rest in _zero_dir_variants(tail) for middle in middles]


def run_layer0(
    report_patterns: list[str],
    threshold: int,
    file_diffs: dict[str, str],
    mutation_paths: Sequence[str] = (),
) -> LayerResult:
    """Judge the files in file_diffs (git path to its patch) by their mutants.

    Prints a ``::warning::`` for each report whose mutants match none of the files.
    With mutation_paths, a missing report fails only when the PR adds a line under
    them; otherwise it is dropped, and with no report left the result is SKIP.
    """
    try:
        if mutation_paths:
            reports, missing = load_present_mutation_reports(report_patterns, list(file_diffs))
        else:
            reports, missing = load_mutation_reports(report_patterns, list(file_diffs)), []
    except MutationReportError as err:
        return _report_problem(str(err))
    if missing:
        outcome = _missing_report_outcome(missing[0], bool(reports), file_diffs, mutation_paths)
        if outcome is not None:
            return outcome

    # A binary or renamed-only file has no patch, nor a very large one on GitHub: nothing to judge.
    changed = {path: added_lines(patch or "") for path, patch in file_diffs.items()}
    unmatched: list[str] = []
    no_patch: set[str] = set()
    # Only mutants on added lines are judged: merge those, not whole reports.
    on_changed_lines: list[MutationReport] = []
    for report in reports:
        path, mutants = report.path, report.mutants
        shown = command_data(path)
        for note in report.notes:
            print(f"::warning::Mutation report {shown}: {command_data(note)}")
        if changed and mutants and not any(m.file in changed for m in mutants):
            unmatched.append(path)
            print(f"::warning::Mutation report {shown} matches none of the changed files")
        no_patch.update(
            m.file
            for m in mutants
            if m.status in _COUNTED and m.file in file_diffs and not file_diffs[m.file]
        )
        on_changed_lines.append(
            replace(report, mutants=[m for m in mutants if m.line in changed.get(m.file, ())])
        )
    for file in sorted(no_patch):
        print(
            f"::warning::{command_data(file)} has mutants but no diff "
            "(binary, only renamed, or too large for GitHub's patch), so Layer 0 cannot judge it"
        )

    stats = _file_stats(_merge(on_changed_lines))
    if not stats:
        details = "No mutant on the changed lines was killed or survived"
        if unmatched:
            details += f"; reports matching none of the changed files: {', '.join(unmatched)}"
        return LayerResult(layer=_LAYER, verdict=Verdict.SKIP, details=details, file_verdicts=[])
    return _judge(stats, threshold)


def _report_problem(reason: str) -> LayerResult:
    return LayerResult(
        layer=_LAYER,
        verdict=Verdict.FAIL,
        details=f"Mutation report problem: {reason}",
        file_verdicts=[],
        short_circuit=True,
    )


def _missing_report_outcome(
    pattern: str,
    any_report: bool,
    file_diffs: dict[str, str],
    mutation_paths: Sequence[str],
) -> LayerResult | None:
    """The result for a missing report under mutation_paths, or None to judge the rest.

    FAIL when the PR adds a line under the paths; SKIP when no report is left.
    """
    under = [path for path in file_diffs if matches_mutation_paths(path, mutation_paths)]
    added = next((path for path in under if added_lines(file_diffs[path] or "")), None)
    if added:
        return _report_problem(
            f"{missing_report_reason(pattern)}; "
            f"the pull request changes lines under mutation-paths ({added})"
        )
    for path in under:
        if not file_diffs[path]:
            print(
                f"::warning::{command_data(path)} is under mutation-paths but has no diff, "
                "so Layer 0 counts it as unchanged"
            )
    if any_report:
        return None
    return LayerResult(
        layer=_LAYER,
        verdict=Verdict.SKIP,
        details="No mutation report, and the pull request changes no line under "
        + ", ".join(mutation_paths),
        file_verdicts=[],
    )


def _rank(mutant: Mutant) -> int:
    return _RANK.get(mutant.status, len(_RANK))


def _identity(mutant: Mutant) -> _Identity:
    return (mutant.file, mutant.line, mutant.mutator, mutant.key)


def _merge(reports: list[MutationReport]) -> list[Mutant]:
    """Count a mutant once when several reports hold it, with its best status.

    A mutant is (file, line, mutator, key). Unit and integration runs over the
    same file each report it: killed in either means killed. A report never
    merges with itself: its own copies (two identical mutants on one line) stay
    apart, and the i-th best copy of each report merges with the i-th of the
    others. One report comes back as it is; with several, the result keeps
    first-seen order, copies of a mutant together.
    """
    if len(reports) == 1:
        return reports[0].mutants
    merged: dict[_Identity, list[Mutant]] = {}
    for report in reports:
        copies: dict[_Identity, list[Mutant]] = {}
        for mutant in report.mutants:
            copies.setdefault(_identity(mutant), []).append(mutant)
        for identity, found in copies.items():
            best = merged.setdefault(identity, [])
            for i, mutant in enumerate(sorted(found, key=_rank)):
                if i == len(best):
                    best.append(mutant)
                elif _rank(mutant) < _rank(best[i]):
                    best[i] = mutant
    return [mutant for group in merged.values() for mutant in group]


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
    return shown_msi(killed, counted, below=not _meets(killed, counted, threshold))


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
