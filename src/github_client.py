"""GitHub API client for PR comments and commit status checks."""

from __future__ import annotations

import os
import re

import requests

from src.github_api import (
    GITHUB_API_URL,
    create_session,
    get_paginated,
    patch_json,
    post_json,
    try_get_json,
)
from src.models import Report, Verdict
from src.report_render import (
    SHORT_SHA_LEN,
    format_comment,
    format_verdict_report,
    truncate_body,
)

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

# Report comments come from a bot account: github-actions[bot] for the default
# github.token, or '<app-slug>[bot]' for a GitHub App token passed as github-token.
# A bot can comment only through an app installed on the repository, so requiring
# one keeps a person from planting a marker that the next run would trust or edit.
# When the check run names its app, only that app's bot counts (see report_to_github).
_COMMENT_AUTHOR_TYPE = "Bot"


def report_marker(head_sha: str) -> str:
    """Return the hidden marker line for a report about head_sha."""
    return f"{_MARKER_PREFIX}{head_sha}{_MARKER_SUFFIX}"


def find_report_comment(
    session: requests.Session,
    repo: str,
    pr_number: int,
    author: str | None = None,
) -> tuple[int, str] | None:
    """Return (comment id, marked SHA) of the most recent Test-Guard report comment.

    author, when given, is the bot login that must have written it; otherwise any bot.
    """
    url = f"{GITHUB_API_URL}/repos/{repo}/issues/{pr_number}/comments"
    found: tuple[int, str] | None = None
    for comment in get_paginated(session, url):
        user = comment.get("user") or {}
        if user.get("type") != _COMMENT_AUTHOR_TYPE:
            continue
        if author is not None and user.get("login") != author:
            continue
        # Only a marker opening the body counts: a bot comment from another workflow
        # that quotes a marker further down is not a Test-Guard report.
        match = _MARKER_RE.match(comment.get("body") or "")
        if match and "id" in comment:
            found = (comment["id"], match.group(1))
    return found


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
    data = try_get_json(session, url, params={"per_page": 1})
    status = data.get("status") if data else None
    return status if isinstance(status, str) else None


def pr_head_sha(session: requests.Session, repo: str, pr_number: int) -> str | None:
    """Return the PR's current head SHA, or None if it cannot be read."""
    data = try_get_json(session, f"{GITHUB_API_URL}/repos/{repo}/pulls/{pr_number}")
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
    author: str | None = None,
) -> None:
    """Keep one report comment per PR: update it in place unless this run is older.

    Same SHA or new commits on top: update. Otherwise a run whose SHA is no longer
    the PR head is stale (a slow run that finished last) and leaves the comment alone.
    A current run updates when it is behind (a force push back to an older commit) and
    posts a new comment when history diverged or the comparison failed. No earlier
    comment: post one. author narrows the search as in find_report_comment.
    """
    existing = find_report_comment(session, repo, pr_number, author)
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
) -> str | None:
    """Create a completed check run via the Checks API; return the slug of its app.

    The app is the one behind the token: 'github-actions' for the workflow token, or
    the GitHub App whose installation token was passed as github-token. Logs a warning
    and returns None on failure, so the pipeline continues.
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
    if not _warn_on_failure(resp, "create check run"):
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    app = data.get("app") if isinstance(data, dict) else None
    slug = app.get("slug") if isinstance(app, dict) else None
    return slug if isinstance(slug, str) and slug else None


def _run_url(repo: str) -> str | None:
    """Return the URL of this workflow run, or None outside GitHub Actions."""
    run_id = os.environ.get("GITHUB_RUN_ID")
    if not run_id:
        return None
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return f"{server}/{repo}/actions/runs/{run_id}"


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
        app_slug = post_check_run(
            session, repo, sha, conclusion, desc_map[report.overall_verdict], body
        )

        if pr_number is not None:
            comment = f"{report_marker(sha)}\n{format_comment(body, _run_url(repo))}"
            # The token's own bot wrote our earlier comments; pin the search to it. Without
            # a check run to name the app, accept any bot (see _COMMENT_AUTHOR_TYPE).
            author = f"{app_slug}[bot]" if isinstance(app_slug, str) else None
            publish_comment(session, repo, pr_number, sha, comment, author=author)
    except Exception as exc:
        # Catch all exceptions to prevent reporting failures from crashing the pipeline.
        # GitHub Actions will still see the action as successful (exit 0), but the warning
        # will be visible in the logs for debugging.
        print(f"::warning::GitHub reporting failed: {_redact_response_text(str(exc), max_len=500)}")
