"""GitHub API client for PR comments and commit status checks."""

from __future__ import annotations

import re

import requests

from src.github_api import GITHUB_API_URL, create_session, post_json
from src.models import Report, Verdict
from src.report_render import format_verdict_report, truncate_body

# Maps Verdict enum to GitHub check run conclusion values.
# WARNING → "neutral" is intentional: non-blocking in status checks.
_VERDICT_CONCLUSION = {
    Verdict.PASS: "success",
    Verdict.FAIL: "failure",
    Verdict.WARNING: "neutral",  # Non-blocking in status checks
    Verdict.SKIP: "skipped",
}

# Regex patterns to detect and redact GitHub tokens from error messages.
# Covers personal access tokens (ghp_), OAuth tokens (gho_), fine-grained PATs (github_pat_),
# and Bearer tokens. Used to prevent accidental token leakage in logs.
_TOKEN_PATTERNS = (
    r"ghp_\w+",
    r"gho_\w+",
    r"github_pat_\w+",
    r"Bearer\s+\S+",
)


def _redact_response_text(text: str, max_len: int = 200) -> str:
    """Redact sensitive tokens and truncate response text for logging."""
    redacted = text[:max_len]
    for pattern in _TOKEN_PATTERNS:
        redacted = re.sub(pattern, "[REDACTED]", redacted)
    return redacted


def post_comment(
    session: requests.Session,
    repo: str,
    pr_number: int,
    body: str,
) -> None:
    """Post or update a comment on a PR.

    Uses the GitHub API issues endpoint (not pull_requests) because GitHub treats
    PR comments as issue comments internally. Logs a warning on failure but does
    not raise, allowing the pipeline to continue even if the comment fails.
    """
    # GitHub API uses issue numbers for PR comments (PRs are a type of issue)
    url = f"{GITHUB_API_URL}/repos/{repo}/issues/{pr_number}/comments"
    resp = post_json(session, url, {"body": body})
    if not resp.ok:
        print(
            "::warning::Failed to post PR comment "
            f"({resp.status_code}): {_redact_response_text(resp.text)}"
        )


_CHECK_RUN_NAME = "Test-Guard"


def post_check_run(
    session: requests.Session,
    repo: str,
    sha: str,
    conclusion: str,
    title: str,
    summary: str,
) -> None:
    """Create a completed check run via the Checks API.

    Logs a warning on failure but does not raise, allowing the pipeline to
    continue even if the check run creation fails.
    """
    url = f"{GITHUB_API_URL}/repos/{repo}/check-runs"
    resp = post_json(
        session,
        url,
        {
            "name": _CHECK_RUN_NAME,
            "head_sha": sha,
            "status": "completed",
            "conclusion": conclusion,
            "output": {
                "title": title,
                "summary": summary,
            },
        },
    )
    if not resp.ok:
        print(
            "::warning::Failed to create check run "
            f"({resp.status_code}): {_redact_response_text(resp.text)}"
        )


def report_to_github(
    report: Report,
    token: str,
    repo: str,
    pr_number: int | None,
    sha: str,
) -> None:
    """Post a check run and optionally a PR comment.

    Catches all exceptions to ensure reporting failures never crash the pipeline.
    Logs warnings for any errors but allows the action to complete successfully.
    """
    try:
        session = create_session(token)

        desc_map = {
            Verdict.PASS: "All test adequacy checks passed",
            Verdict.FAIL: "Test adequacy issues found",
            Verdict.WARNING: "Test adequacy warnings (non-blocking)",
            Verdict.SKIP: "Analysis skipped",
        }
        conclusion = _VERDICT_CONCLUSION[report.overall_verdict]
        body = truncate_body(format_verdict_report(report, sha))
        post_check_run(session, repo, sha, conclusion, desc_map[report.overall_verdict], body)

        if pr_number is not None:
            post_comment(session, repo, pr_number, body)
    except Exception as exc:
        # Catch all exceptions to prevent reporting failures from crashing the pipeline.
        # GitHub Actions will still see the action as successful (exit 0), but the warning
        # will be visible in the logs for debugging.
        print(f"::warning::GitHub reporting failed: {_redact_response_text(str(exc), max_len=500)}")
