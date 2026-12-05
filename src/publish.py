"""Checks the publish job makes before it trusts an evaluation result.

Publish runs on workflow_run with write access, on a result that code from the
pull request produced. The result counts only once it matches the run that
produced it and the pull request as GitHub reports it now. Layer 3 runs only
when the pull request's author and the user who triggered the run both hold at
least the configured repository role.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import requests

from src.config import ROLE_ORDER
from src.github_api import GITHUB_API_URL, try_get_json
from src.report_render import SHORT_SHA_LEN
from src.result_artifact import EvaluationResult

# Values of the legacy `permission` field that map to a base role; `none` is left out on
# purpose. Tuples, not sets, here and in ROLE_ORDER: a malformed value may be unhashable.
_LEGACY_ROLES = ("admin", "write", "read")


class _MalformedError(Exception):
    """A field of the event payload is missing or not of the expected type."""


@dataclass(frozen=True)
class WorkflowRun:
    """The run that produced the result, as the workflow_run event payload names it."""

    id: int
    event: str
    head_sha: str
    head_repository: str
    triggering_actor: str
    html_url: str


def read_workflow_run(event_path: str | None) -> WorkflowRun | None:
    """The workflow_run of the event payload; None when it is missing or not well typed."""
    if not event_path:
        return None
    try:
        payload: object = json.loads(Path(event_path).read_bytes())
    except (OSError, ValueError):
        return None
    run = _dig(payload, "workflow_run")
    try:
        return WorkflowRun(
            id=_typed(run, int, "id"),
            event=_typed(run, str, "event"),
            head_sha=_typed(run, str, "head_sha"),
            head_repository=_typed(run, str, "head_repository", "full_name"),
            triggering_actor=_typed(run, str, "triggering_actor", "login"),
            html_url=_typed(run, str, "html_url"),
        )
    except _MalformedError:
        return None


def result_mismatch(result: EvaluationResult, run: WorkflowRun, repo: str) -> str | None:
    """The checks of check_result that need no API call: the repository and the commit."""
    if result.repository != repo:
        return "the evaluation result names another repository"
    if result.head_sha != run.head_sha:
        return "the evaluation result is for another commit than the run that produced it"
    return None


def check_result(
    result: EvaluationResult,
    run: WorkflowRun,
    repo: str,
    pr: dict[str, Any] | None,
) -> str | None:
    """The first reason the result cannot be published, or None when it can.

    The reasons name the pull request and the run's commit, never the result's content.
    """
    n = result.pr_number
    mismatch = result_mismatch(result, run, repo)
    if mismatch is not None:
        return mismatch
    if pr is None:
        return f"pull request #{n} could not be read"
    if _dig(pr, "head", "sha") != run.head_sha:
        return (
            f"pull request #{n} is not at commit {run.head_sha[:SHORT_SHA_LEN]} "
            "of the run that produced the result"
        )
    if _dig(pr, "head", "repo", "full_name") != run.head_repository:
        return f"pull request #{n} does not come from the repository the run built"
    return None


def pr_author(pr: dict[str, Any] | None) -> str | None:
    """The login of the pull request's author; None when it is missing or not a string."""
    login = _dig(pr, "user", "login")
    return login if isinstance(login, str) else None


def user_role(session: requests.Session, repo: str, login: str) -> str | None:
    """The user's role on repo, one of ROLE_ORDER; None when it cannot be read or is none.

    A legacy `permission` of `none` wins over any role_name.
    """
    data = try_get_json(session, f"{GITHUB_API_URL}/repos/{repo}/collaborators/{login}/permission")
    if data is None:
        return None
    permission = data.get("permission")
    if permission == "none":  # no access, whatever role_name says: fail closed
        return None
    role = data.get("role_name")
    if role in ROLE_ORDER:
        return role
    # A custom role: its role_name is not a base role, but `permission` names the base one.
    return permission if permission in _LEGACY_ROLES else None


def ai_block_reason(
    session: requests.Session,
    repo: str,
    logins: list[str],
    min_role: str,
) -> str | None:
    """Why Layer 3 must not run, or None when every login holds at least min_role.

    Each distinct login is checked once, in order; the first failure stops the checks.
    """
    for login in dict.fromkeys(logins):
        role = user_role(session, repo, login)
        if role is None:
            return f"AI not run: could not read @{login}'s role"
        if ROLE_ORDER.index(role) < ROLE_ORDER.index(min_role):
            return f"AI not run: @{login}'s role is below {min_role}"
    return None


def _typed[T](value: object, kind: type[T], *keys: str) -> T:
    """value[key1][key2]... when its type is exactly kind, so that a bool is not an int."""
    found = _dig(value, *keys)
    if type(found) is not kind:
        raise _MalformedError
    return cast(T, found)


def _dig(value: object, *keys: str) -> object:
    """value[key1][key2]..., or None as soon as a level is not an object."""
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = cast(dict[str, Any], value).get(key)
    return value
