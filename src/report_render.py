"""Render a Report as Markdown.

The verdict report goes to the PR comment and the check run; the full report goes to
the job log.
"""

from __future__ import annotations

from src.models import FileVerdict, LayerResult, Report, Verdict

VERDICT_EMOJI = {
    Verdict.PASS: "✅",
    Verdict.FAIL: "❌",
    Verdict.WARNING: "⚠️",
    Verdict.SKIP: "⏭️",
}

LAYER_DISPLAY_NAMES = {
    "layer1": "Coverage Analysis",
    "layer2": "Test File Matching",
    "layer3": "Per-File Evaluation",
}

TLDR_MESSAGES = {
    Verdict.PASS: "All changed source files have adequate test coverage.",
    Verdict.FAIL: "Some changed source files lack adequate test coverage.",
    Verdict.WARNING: "Test coverage has minor gaps; review recommended.",
    Verdict.SKIP: "Unable to evaluate; no layers produced a verdict.",
}

# Commit SHAs are shown in their usual short form.
SHORT_SHA_LEN = 7

# GitHub caps comment bodies and check run summaries at 65,536 characters.
BODY_BUDGET = 60_000
_TRUNCATION_NOTICE = (
    "\n\n---\n*Report truncated due to GitHub API limits. See the job log for the full report.*"
)

_PROBLEM_VERDICTS = (Verdict.FAIL, Verdict.WARNING)
_TABLE_HEADER = ("| File | Verdict | Reason |", "|---|---|---|")


def _layer_name(lr: LayerResult) -> str:
    return LAYER_DISPLAY_NAMES.get(lr.layer, lr.layer)


def _badge(verdict: Verdict) -> str:
    return f"{VERDICT_EMOJI[verdict]} {verdict.value.upper()}"


def _heading(lr: LayerResult) -> str:
    return f"### {_layer_name(lr)}: {_badge(lr.verdict)}"


def _row(fv: FileVerdict) -> str:
    return f"| `{fv.file}` | {VERDICT_EMOJI[fv.verdict]} {fv.verdict.value} | {fv.reason} |"


def _summary_tail(report: Report) -> list[str]:
    return ["", "---", "", report.summary] if report.summary else []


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
        lines.extend([_heading(lr), lr.details, ""])

        if lr.file_verdicts:
            summary_text = _build_details_summary(lr.file_verdicts)
            lines.extend([f"<details><summary>📋 {summary_text}</summary>", ""])
            lines.extend(_TABLE_HEADER)
            lines.extend(_row(fv) for fv in lr.file_verdicts)
            lines.extend(["", "</details>", ""])

    lines.append(f"**Result: {_badge(verdict)}**")
    lines.extend(_summary_tail(report))
    return "\n".join(lines)


def format_verdict_report(report: Report, head_sha: str) -> str:
    """Format the verdict and what decided it; used for the PR comment and the check run.

    PASS and SKIP are one line. FAIL and WARNING list, for each deciding layer that
    failed or warned, its failing and warning files only.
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
        return f"{head}{line}."

    if verdict == Verdict.SKIP:
        # Every layer skipped; each one's reason helps, including Layer 3's.
        # Collapse whitespace so a multi-line reason (an exception message) stays one line.
        reasons = dict.fromkeys(" ".join(lr.details.split()) for lr in report.layers)
        return head + ("; ".join(reasons) or TLDR_MESSAGES[Verdict.SKIP])

    lines = [head + TLDR_MESSAGES[verdict]]
    for lr in deciding:
        if lr.verdict not in _PROBLEM_VERDICTS:
            continue
        lines.extend(["", _heading(lr), lr.details])
        problems = [fv for fv in lr.file_verdicts if fv.verdict in _PROBLEM_VERDICTS]
        if problems:
            lines.append("")
            lines.extend(_TABLE_HEADER)
            lines.extend(_row(fv) for fv in problems)

    lines.extend(_summary_tail(report))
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
