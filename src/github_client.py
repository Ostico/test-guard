"""GitHub API client for PR comments and commit status checks."""

from __future__ import annotations

import re
from typing import Any

import requests

from src.github_api import (
    DEFAULT_TIMEOUT,
    GITHUB_API_URL,
    create_session,
    get_paginated,
    patch_json,
    post_json,
)
from src.models import Report, Verdict
from src.report_render import SHORT_SHA_LEN, format_verdict_report, truncate_body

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
    r"gh[pousr]_\w+",
    r"github_pat_\w+",
    r"Bearer\s+\S+",
)


def _redact_response_text(text: str, max_len: int = 200) -> str:
    """Redact sensitive tokens and truncate response text for logging."""
    redacted = text[:max_len]
    for pattern in _TOKEN_PATTERNS:
        redacted = re.sub(pattern, "[REDACTED]", redacted)
    return redacted


def _warn_on_failure(resp: requests.Response, action: str) -> bool:
    """Return resp.ok; on failure print a redacted ::warning:: naming the action."""
    if not resp.ok:
        print(
            f"::warning::Failed to {action} "
            f"({resp.status_code}): {_redact_response_text(resp.text)}"
        )
    return resp.ok


def post_comment(
    session: requests.Session,
    repo: str,
    pr_number: int,
    body: str,
) -> None:
    """Post a new comment on a PR.

    Uses the GitHub API issues endpoint (not pull_requests) because GitHub treats
    PR comments as issue comments internally. Logs a warning on failure but does
    not raise, allowing the pipeline to continue even if the comment fails.
    """
    # GitHub API uses issue numbers for PR comments (PRs are a type of issue)
    url = f"{GITHUB_API_URL}/repos/{repo}/issues/{pr_number}/comments"
    _warn_on_failure(post_json(session, url, {"body": body}), "post PR comment")


# Hidden first line of every report comment. It carries the head SHA the verdict
# belongs to, so a later run can tell whether it is newer than the published one.
_MARKER_PREFIX = "<!-- test-guard:report sha="
_MARKER_SUFFIX = " -->"
_MARKER_RE = re.compile(
    re.escape(_MARKER_PREFIX) + "([0-9a-f]{40})" + re.escape(_MARKER_SUFFIX)
)

# The action always posts with github.token (action.yml), whose comments are authored
# by this account. Filtering on it keeps the token from editing a human's comment
# that happens to quote the marker.
_COMMENT_AUTHOR = "github-actions[bot]"


def report_marker(head_sha: str) -> str:
    """Return the hidden marker line for a report about head_sha."""
    return f"{_MARKER_PREFIX}{head_sha}{_MARKER_SUFFIX}"


def find_report_comment(
    session: requests.Session,
    repo: str,
    pr_number: int,
) -> tuple[int, str] | None:
    """Return (comment id, marked SHA) of the most recent Test-Guard report comment."""
    url = f"{GITHUB_API_URL}/repos/{repo}/issues/{pr_number}/comments"
    found: tuple[int, str] | None = None
    for comment in get_paginated(session, url):
        user = comment.get("user") or {}
        if user.get("login") != _COMMENT_AUTHOR:
            continue
        # Only a marker opening the body counts: a bot comment from another workflow
        # that quotes a marker further down is not a Test-Guard report.
        match = _MARKER_RE.match(comment.get("body") or "")
        if match and "id" in comment:
            found = (comment["id"], match.group(1))
    return found


def _get_json_object(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """GET a JSON object; None on any failure (status, transport, retries, bad JSON).

    The session raises RetryError instead of returning a 5xx/429 once retries run out,
    so callers that fall back on failure must not rely on resp.ok alone.
    """
    try:
        resp = session.get(url, params=params, timeout=DEFAULT_TIMEOUT)
        data = resp.json() if resp.ok else None
    except (requests.RequestException, ValueError):
        return None
    return data if isinstance(data, dict) else None


def compare_status(
    session: requests.Session,
    repo: str,
    old_sha: str,
    new_sha: str,
) -> str | None:
    """Return how new_sha relates to old_sha (identical, ahead, behind, diverged).

    None when the comparison is unavailable: 404 after a force push removed old_sha,
    a server or network error, or an unexpected response.
    """
    url = f"{GITHUB_API_URL}/repos/{repo}/compare/{old_sha}...{new_sha}"
    # per_page caps the commit list only; the response still lists changed files.
    # The API has no way to ask for the status alone.
    data = _get_json_object(session, url, params={"per_page": 1})
    status = data.get("status") if data else None
    return status if isinstance(status, str) else None


def pr_head_sha(session: requests.Session, repo: str, pr_number: int) -> str | None:
    """Return the PR's current head SHA, or None if it cannot be read."""
    data = _get_json_object(session, f"{GITHUB_API_URL}/repos/{repo}/pulls/{pr_number}")
    head = data.get("head") if data else None
    sha = head.get("sha") if isinstance(head, dict) else None
    return sha if isinstance(sha, str) else None


def update_comment(
    session: requests.Session,
    repo: str,
    comment_id: int,
    body: str,
) -> bool:
    """Replace a comment's body. Logs a warning and returns False on failure."""
    url = f"{GITHUB_API_URL}/repos/{repo}/issues/comments/{comment_id}"
    try:
        resp = patch_json(session, url, {"body": body})
    except requests.RequestException as exc:
        # Retries exhausted (RetryError) or a network error: let the caller fall back.
        print(f"::warning::Failed to update PR comment: {_redact_response_text(str(exc))}")
        return False
    return _warn_on_failure(resp, "update PR comment")


def publish_comment(
    session: requests.Session,
    repo: str,
    pr_number: int,
    head_sha: str,
    body: str,
) -> None:
    """Keep one report comment per PR: update it in place unless this run is older.

    Same SHA or new commits on top: update. Otherwise a run whose SHA is no longer
    the PR head is stale (a slow run that finished last) and leaves the comment alone.
    A current run updates when it is behind (a force push back to an older commit) and
    posts a new comment when history diverged or the comparison failed. No earlier
    comment: post one.
    """
    existing = find_report_comment(session, repo, pr_number)
    if existing is not None:
        comment_id, old_sha = existing
        status = "identical" if old_sha == head_sha else compare_status(
            session, repo, old_sha, head_sha
        )
        if status not in ("identical", "ahead"):
            current = pr_head_sha(session, repo, pr_number)
            # Behind means a newer verdict is published, so an unreadable head keeps it.
            # Otherwise only a head known to be another commit marks this run stale.
            if current != head_sha and (status == "behind" or current is not None):
                print(
                    "::notice::Test-Guard comment left unchanged: it reports "
                    f"{old_sha[:SHORT_SHA_LEN]}, and this run's commit "
                    f"{head_sha[:SHORT_SHA_LEN]} is not the PR head."
                )
                return
        if status in ("identical", "ahead", "behind") and update_comment(
            session, repo, comment_id, body
        ):
            return
    post_comment(session, repo, pr_number, body)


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
    _warn_on_failure(resp, "create check run")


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
            comment = f"{report_marker(sha)}\n{body}"
            publish_comment(session, repo, pr_number, sha, comment)
    except Exception as exc:
        # Catch all exceptions to prevent reporting failures from crashing the pipeline.
        # GitHub Actions will still see the action as successful (exit 0), but the warning
        # will be visible in the logs for debugging.
        print(f"::warning::GitHub reporting failed: {_redact_response_text(str(exc), max_len=500)}")
