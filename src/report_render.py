"""Render a Report as Markdown.

The verdict report goes to the PR comment and the check run; the full report goes to
the job log.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from src.models import (
    FileVerdict,
    LayerResult,
    Mutant,
    MutationFileStats,
    Report,
    Verdict,
    shown_msi,
)

VERDICT_EMOJI = {
    Verdict.PASS: "✅",
    Verdict.FAIL: "❌",
    Verdict.WARNING: "⚠️",
    Verdict.SKIP: "⏭️",
}

LAYER_DISPLAY_NAMES = {
    "layer0": "Mutation Evidence",
    "layer1": "Coverage Analysis",
    "layer2": "Test File Matching",
    "layer3": "Per-File Evaluation",
}

# FAIL and WARNING also come from Layer 0 (surviving mutants), so they say "tests",
# not "coverage".
TLDR_MESSAGES = {
    Verdict.PASS: "All changed source files have adequate test coverage.",
    Verdict.FAIL: "Some changed source files lack adequate tests.",
    Verdict.WARNING: "Tests have minor gaps; review recommended.",
    Verdict.SKIP: "Unable to evaluate; no layers produced a verdict.",
}

# Commit SHAs are shown in their usual short form.
SHORT_SHA_LEN = 7

# GitHub caps comment bodies and check run summaries at 65,536 characters.
BODY_BUDGET = 60_000
_TRUNCATION_NOTICE = (
    "\n\n---\n*Report truncated due to GitHub API limits. See the job log for the full report.*"
)

# Most characters the survived-mutant sections of the verdict report may take. They
# are filled last, from what every other part of the report leaves of BODY_BUDGET less
# _WRAPPER_RESERVE (the comment's title and footer, the "... and N more" line), so the
# body is never cut inside a diff block or before a deciding layer's table.
MUTATION_DETAIL_BUDGET = 40_000
_WRAPPER_RESERVE = 1_000

_PROBLEM_VERDICTS = (Verdict.FAIL, Verdict.WARNING)
_TABLE_HEADER = ("| File | Verdict | Reason |", "|---|---|---|")

# File names, reasons, details, mutator names and the AI summary come from the PR, a
# report it produced or a model: none of them may break the Markdown around them or
# mention anybody.
_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_BACKTICK_RUN = re.compile(r"`+")
# "&" too, so an entity such as "&#64;" shows as typed instead of becoming "@".
_MARKDOWN_CHARS = frozenset("\\`*_[]<>#|~&")
# "#12" or "owner/repo#12" would link, and notify, an issue or pull request.
_ISSUE_REFERENCE = re.compile(r"#(?=\d)")


def _one_line(text: str) -> str:
    return _LINE_BREAK.sub(" ", text)


def _no_mention(text: str) -> str:
    # A zero-width space after "@" keeps the text readable and pings nobody.
    return text.replace("@", "@\u200b")


def _longest_backtick_run(text: str) -> int:
    return max((len(run) for run in _BACKTICK_RUN.findall(text)), default=0)


def escape_cell(text: str) -> str:
    """Make text safe inside a table cell: one line, no column break, no mention."""
    return _no_mention(_one_line(text).replace("|", "\\|"))


def code_span(text: str) -> str:
    """Inline code on one line that shows text exactly, whatever backticks it holds."""
    text = _one_line(text)
    fence = "`" * (_longest_backtick_run(text) + 1)
    # Content that starts or ends with a backtick needs a space against the fence;
    # GFM strips one space from each side, so pad text already wrapped in spaces too.
    if "`" in (text[:1], text[-1:]) or (text[:1] == text[-1:] == " " and text.strip(" ")):
        text = f" {text} "
    return f"{fence}{text}{fence}"


def code_block(text: str, lang: str = "") -> str:
    """A fenced block that no backtick run inside text can close."""
    fence = "`" * max(3, _longest_backtick_run(text) + 1)
    body = text.removesuffix("\n")
    return f"{fence}{lang}\n{body}\n{fence}"


def _escape_text(text: str) -> str:
    """Plain text in Markdown: one line, every Markdown character escaped, no mention.

    A zero-width space after "#" before a digit keeps it from linking an issue.
    """
    escaped = "".join(f"\\{c}" if c in _MARKDOWN_CHARS else c for c in _one_line(text))
    return _no_mention(_ISSUE_REFERENCE.sub("#\u200b", escaped))


def _file_line(stats: MutationFileStats) -> str:
    # Only files below the threshold get a line.
    msi = shown_msi(stats.killed, stats.counted, below=True)
    return (
        f"{code_span(stats.file)}: covered MSI {msi} "
        f"({stats.counted} counted: {stats.killed} killed, {stats.survived} survived)"
    )


def _survivor_lines(m: Mutant, plain: bool) -> list[str]:
    mutator = _no_mention(_one_line(m.mutator)) if plain else _escape_text(m.mutator)
    lines = ["", f"{code_span(f'{m.file}:{m.line}')} {mutator}"]
    if m.diff:
        lines.append(code_block(m.diff, "diff"))
    return lines


def format_mutation_details(
    stats: list[MutationFileStats],
    files_below: set[str],
    budget: int | None,
    *,
    plain: bool = False,
) -> list[str]:
    """Survived mutants of files_below (the files under the threshold), in report order.

    With a budget, stop before the survivor that would take the section past it and
    say how many were left out; budget=None lists them all. plain=True keeps mutator
    names unescaped, for the job log, which nobody renders.
    """
    # One chunk per survivor; a file's heading rides with its first survivor, so a
    # cut never leaves a heading with nothing under it.
    chunks = [
        ["", _file_line(s), *_survivor_lines(m, plain)] if i == 0 else _survivor_lines(m, plain)
        for s in stats
        if s.file in files_below
        for i, m in enumerate(s.survivors)
    ]
    lines: list[str] = []
    size = 0
    for n, chunk in enumerate(chunks):
        if budget is not None:
            size += len("\n".join(chunk)) + (n > 0)
            if size > budget:
                left = len(chunks) - n
                noun = "mutant" if left == 1 else "mutants"
                return [*lines, "", f"... and {left} more survived {noun}"]
        lines.extend(chunk)
    return lines


def _mutation_section(lr: LayerResult, budget: int | None, plain: bool = False) -> list[str]:
    # A Layer 0 file fails or warns exactly when it is below the threshold.
    below = {fv.file for fv in lr.file_verdicts if fv.verdict in _PROBLEM_VERDICTS}
    return format_mutation_details(lr.mutation_stats, below, budget, plain=plain)


def _layer_name(lr: LayerResult) -> str:
    return LAYER_DISPLAY_NAMES.get(lr.layer, lr.layer)


def _badge(verdict: Verdict) -> str:
    return f"{VERDICT_EMOJI[verdict]} {verdict.value.upper()}"


def _details(lr: LayerResult) -> str:
    # Details can quote a configured path or a report's or a tool's error text. The job
    # log is plain text, so there it only has to stay on one line and ping nobody.
    return _no_mention(_one_line(lr.details))


def _shown_details(lr: LayerResult) -> str:
    # The verdict report is rendered: details are plain text there, never Markdown.
    return _escape_text(lr.details)


def _heading(lr: LayerResult) -> str:
    return f"### {_layer_name(lr)}: {_badge(lr.verdict)}"


def _row(fv: FileVerdict, reason: Callable[[str], str]) -> str:
    """A table row; reason escapes the reason (plain text in the verdict report)."""
    verdict = f"{VERDICT_EMOJI[fv.verdict]} {fv.verdict.value}"
    # GFM splits a row on "|" even inside code, and reads "\\|" there as "|".
    file = code_span(fv.file.replace("|", "\\|"))
    return f"| {file} | {verdict} | {reason(fv.reason)} |"


def _summary_tail(report: Report) -> list[str]:
    # The summary is Markdown from a model: keep its formatting, drop its mentions.
    return ["", "---", "", _no_mention(report.summary)] if report.summary else []


def _notes(report: Report, shown: Callable[[str], str]) -> list[str]:
    # A blank line, then each note on its own line; nothing when there is none.
    return ["", *map(shown, report.notes)] if report.notes else []


def _build_details_summary(file_verdicts: list[FileVerdict]) -> str:
    """Summarize file verdicts for the collapsible <details> element.

    Example: "5 files: 3 ✅ pass, 1 ❌ fail, 1 ⚠️ warning".
    """
    counts: dict[Verdict, int] = {}
    for fv in file_verdicts:
        counts[fv.verdict] = counts.get(fv.verdict, 0) + 1

    parts = [
        f"{counts[v]} {VERDICT_EMOJI[v]} {v.value}"
        for v in (Verdict.FAIL, Verdict.WARNING, Verdict.PASS, Verdict.SKIP)
        if v in counts
    ]
    return f"{len(file_verdicts)} files: {', '.join(parts)}"


def format_report(report: Report) -> str:
    """Format every layer and every file of a Report; printed to the job log."""
    verdict = report.overall_verdict
    lines = [
        "## 🧪 Test-Guard Report",
        "",
        f"**{_badge(verdict)}** — {TLDR_MESSAGES[verdict]}",
        "",
    ]

    for lr in report.layers:
        lines.extend([_heading(lr), _details(lr), ""])

        if lr.file_verdicts:
            summary_text = _build_details_summary(lr.file_verdicts)
            lines.extend([f"<details><summary>📋 {summary_text}</summary>", ""])
            lines.extend(_TABLE_HEADER)
            lines.extend(_row(fv, escape_cell) for fv in lr.file_verdicts)
            lines.extend(["", "</details>", ""])

        if section := _mutation_section(lr, None, plain=True):
            lines.extend([*section, ""])

    lines.append(f"**Result: {_badge(verdict)}**")
    lines.extend(_notes(report, lambda note: _no_mention(_one_line(note))))
    lines.extend(_summary_tail(report))
    return "\n".join(lines)


def format_verdict_report(report: Report, head_sha: str) -> str:
    """Format the verdict and what decided it; used for the PR comment and the check run.

    PASS and SKIP are one line. FAIL and WARNING list, for each deciding layer that
    failed or warned, its failing and warning files only. Notes follow, one per line,
    except for SKIP, which already lists every layer's details.
    """
    verdict = report.overall_verdict
    head = f"**{_badge(verdict)}** (commit {head_sha[:SHORT_SHA_LEN]}): "
    deciding = report.deciding_layers()

    if verdict == Verdict.PASS:
        passed = [lr for lr in deciding if lr.verdict == Verdict.PASS]
        rows = [fv for lr in passed for fv in lr.file_verdicts]
        # A SKIP row (trivial change, AI unavailable) was not checked: never count it
        # as "no issues", say it was skipped.
        checked = {fv.file for fv in rows if fv.verdict != Verdict.SKIP}
        skipped = {fv.file for fv in rows} - checked
        names = " and ".join(_layer_name(lr) for lr in passed)
        noun = "file" if len(checked) == 1 else "files"
        line = f"{len(checked)} changed {noun} checked by" if checked else "checked by"
        line = f"{line} {names}, no issues"
        if skipped:
            line = f"{line}; {len(skipped)} skipped"
        return "\n".join([f"{head}{line}.", *_notes(report, _escape_text)])

    if verdict == Verdict.SKIP:
        # Every layer skipped; each one's reason helps, including Layer 3's.
        # Collapse whitespace so a multi-line reason (an exception message) stays one line.
        reasons = dict.fromkeys(" ".join(_shown_details(lr).split()) for lr in report.layers)
        return head + ("; ".join(reasons) or TLDR_MESSAGES[Verdict.SKIP])

    # Every part but the survivor lists first; a LayerResult marks where its list goes.
    parts: list[str | LayerResult] = [head + TLDR_MESSAGES[verdict]]
    for lr in deciding:
        if lr.verdict not in _PROBLEM_VERDICTS:
            continue
        parts.extend(["", _heading(lr), _shown_details(lr)])
        problems = [fv for fv in lr.file_verdicts if fv.verdict in _PROBLEM_VERDICTS]
        if problems:
            parts.append("")
            parts.extend(_TABLE_HEADER)
            parts.extend(_row(fv, _escape_text) for fv in problems)
        if lr.mutation_stats:
            parts.append(lr)
    parts.extend(_notes(report, _escape_text))
    parts.extend(_summary_tail(report))

    fixed = [p for p in parts if isinstance(p, str)]
    room = BODY_BUDGET - _WRAPPER_RESERVE - len("\n".join(fixed))
    lines: list[str] = []
    for part in parts:
        if isinstance(part, str):
            lines.append(part)
            continue
        section = _mutation_section(part, max(0, min(MUTATION_DETAIL_BUDGET, room)))
        room -= len("\n".join(section)) + len(section)
        lines.extend(section)
    return "\n".join(lines)


PROJECT_URL = "https://github.com/Ostico/test-guard"
_COMMENT_TITLE = "## 🧪 Test-Guard"


def format_comment(verdict_report: str, run_url: str | None) -> str:
    """Wrap the verdict report for the PR comment: a title on top, links at the bottom.

    The check run shows the verdict report alone: GitHub already names it Test-Guard.
    """
    footer = f"Powered by [Test-Guard]({PROJECT_URL})"
    if run_url:
        footer = f"Full report in the [job log]({run_url}) · {footer}"
    return f"{_COMMENT_TITLE}\n\n{verdict_report}\n\n<sub>{footer}</sub>"


def truncate_body(body: str, budget: int = BODY_BUDGET) -> str:
    """Cut a body to fit the budget, ending with a notice that points to the job log."""
    if len(body) <= budget:
        return body
    return body[: budget - len(_TRUNCATION_NOTICE)] + _TRUNCATION_NOTICE
