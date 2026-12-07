# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Tests for the split-mode publish checks: the workflow_run, the result match and the roles."""

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, call

import pytest

from src import publish
from src.config import ROLE_ORDER
from src.models import Report
from src.result_artifact import EvaluationResult

SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"
RUN_URL = "https://github.com/o/r/actions/runs/99"
API = "https://api.github.com"
DELETE = object()
SESSION = MagicMock(name="session")


# --- read_workflow_run ------------------------------------------------------------


def _payload() -> dict[str, Any]:
    """A workflow_run event payload with every field read_workflow_run needs, plus noise."""
    return {
        "action": "completed",
        "workflow_run": {
            "id": 99,
            "event": "pull_request",
            "head_sha": SHA,
            "head_repository": {"full_name": "fork/r", "id": 5},
            "triggering_actor": {"login": "pusher", "id": 6},
            "actor": {"login": "opener", "id": 7},
            "html_url": RUN_URL,
            "pull_requests": [],
        },
    }


def _set(obj: dict[str, Any], path: tuple[str, ...], value: object) -> dict[str, Any]:
    """Return a copy of obj with the key at path replaced, or removed when value is DELETE."""
    out = copy.deepcopy(obj)
    target = out
    for key in path[:-1]:
        target = target[key]
    if value is DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return out


def _write(tmp_path: Path, payload: object) -> str:
    path = tmp_path / "event.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


EXPECTED_RUN = publish.WorkflowRun(
    id=99,
    event="pull_request",
    head_sha=SHA,
    head_repository="fork/r",
    triggering_actor="pusher",
    html_url=RUN_URL,
    actor="opener",
)


def test_read_workflow_run_from_payload(tmp_path):
    assert publish.read_workflow_run(_write(tmp_path, _payload())) == EXPECTED_RUN


def test_read_workflow_run_keeps_a_non_pr_event(tmp_path):
    # The event check belongs to run_publish; the reader only parses.
    payload = _set(_payload(), ("workflow_run", "event"), "push")
    assert publish.read_workflow_run(_write(tmp_path, payload)) == dataclasses.replace(
        EXPECTED_RUN, event="push"
    )


def test_read_workflow_run_reads_a_utf8_login(tmp_path):
    payload = _set(_payload(), ("workflow_run", "triggering_actor", "login"), "jörg")
    path = tmp_path / "event.json"
    path.write_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    run = publish.read_workflow_run(str(path))
    assert run is not None
    assert run.triggering_actor == "jörg"


@pytest.mark.parametrize("event_path", [None, ""], ids=["none", "empty"])
def test_read_workflow_run_without_a_path_is_none(event_path):
    assert publish.read_workflow_run(event_path) is None


def test_read_workflow_run_with_a_missing_file_is_none(tmp_path):
    assert publish.read_workflow_run(str(tmp_path / "absent.json")) is None


def test_read_workflow_run_with_invalid_json_is_none(tmp_path):
    path = tmp_path / "event.json"
    path.write_text("not json", encoding="utf-8")
    assert publish.read_workflow_run(str(path)) is None


def test_read_workflow_run_with_invalid_utf8_is_none(tmp_path):
    path = tmp_path / "event.json"
    path.write_bytes(b'{"workflow_run": "\xff"}')
    assert publish.read_workflow_run(str(path)) is None


@pytest.mark.parametrize(
    "payload",
    [None, [], "workflow_run", 1, True, {}],
    ids=["null", "list", "string", "int", "bool", "empty-object"],
)
def test_read_workflow_run_rejects_a_bad_top_level(tmp_path, payload):
    assert publish.read_workflow_run(_write(tmp_path, payload)) is None


WR = "workflow_run"

_BAD_FIELDS: list[tuple[tuple[str, ...], object]] = [
    ((WR,), DELETE),
    ((WR,), None),
    ((WR,), []),
    ((WR,), "run"),
    ((WR, "id"), DELETE),
    ((WR, "id"), None),
    ((WR, "id"), "99"),
    ((WR, "id"), True),
    ((WR, "id"), 99.0),
    ((WR, "event"), DELETE),
    ((WR, "event"), None),
    ((WR, "event"), 1),
    ((WR, "event"), True),
    ((WR, "head_sha"), DELETE),
    ((WR, "head_sha"), None),
    ((WR, "head_sha"), 1),
    ((WR, "head_sha"), ["a"]),
    ((WR, "head_repository"), DELETE),
    ((WR, "head_repository"), None),
    ((WR, "head_repository"), "fork/r"),
    ((WR, "head_repository"), []),
    ((WR, "head_repository", "full_name"), DELETE),
    ((WR, "head_repository", "full_name"), None),
    ((WR, "head_repository", "full_name"), 1),
    ((WR, "triggering_actor"), DELETE),
    ((WR, "triggering_actor"), None),
    ((WR, "triggering_actor"), "pusher"),
    ((WR, "triggering_actor"), []),
    ((WR, "triggering_actor", "login"), DELETE),
    ((WR, "triggering_actor", "login"), None),
    ((WR, "triggering_actor", "login"), 6),
    ((WR, "html_url"), DELETE),
    ((WR, "html_url"), None),
    ((WR, "html_url"), 1),
    ((WR, "actor"), DELETE),
    ((WR, "actor"), None),
    ((WR, "actor"), "opener"),
    ((WR, "actor", "login"), DELETE),
    ((WR, "actor", "login"), None),
    ((WR, "actor", "login"), 7),
]


@pytest.mark.parametrize(
    "path, value",
    _BAD_FIELDS,
    ids=[".".join(p) + ("=<deleted>" if v is DELETE else f"={v!r}") for p, v in _BAD_FIELDS],
)
def test_read_workflow_run_rejects_a_missing_or_mistyped_field(tmp_path, path, value):
    assert publish.read_workflow_run(_write(tmp_path, _set(_payload(), path, value))) is None


def test_workflow_run_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        EXPECTED_RUN.head_sha = OTHER_SHA  # type: ignore[misc]


# --- check_result -----------------------------------------------------------------

R1 = "the evaluation result names another repository"
R2 = "the evaluation result is for another commit than the run that produced it"
R3 = "pull request #42 could not be read"
R5 = "pull request #42 does not come from the repository the run built"


def _result(repository: str = "o/r", head_sha: str = SHA) -> EvaluationResult:
    return EvaluationResult(repository, 42, head_sha, Report(layers=[]))


def _pr(sha: object = SHA, full_name: object = "fork/r") -> dict[str, Any]:
    return {"number": 42, "head": {"sha": sha, "repo": {"full_name": full_name}}}


def _check(
    *,
    repository: str = "o/r",
    result_sha: str = SHA,
    repo: str = "o/r",
    pr: object = DELETE,
) -> str | None:
    """check_result on a matching result, run, repo and PR, with the given parts changed."""
    pr_value = cast("dict[str, Any] | None", _pr() if pr is DELETE else pr)
    return publish.check_result(_result(repository, result_sha), EXPECTED_RUN, repo, pr_value)


def test_check_result_accepts_a_matching_result():
    assert _check() is None


@pytest.mark.parametrize(
    "repository, head_sha, reason",
    [
        ("o/r", SHA, None),
        ("x/r", SHA, R1),
        ("o/r", OTHER_SHA, R2),
        ("x/r", OTHER_SHA, R1),  # the repository is checked first
    ],
)
def test_result_mismatch_checks_repository_then_commit(repository, head_sha, reason):
    result = _result(repository, head_sha)
    assert publish.result_mismatch(result, EXPECTED_RUN, "o/r") == reason


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"repository": "x/r"}, R1),
        ({"repository": "O/R"}, R1),
        ({"repo": "o/other"}, R1),
        ({"result_sha": OTHER_SHA}, R2),
        ({"pr": None}, R3),
        ({"pr": _pr(sha=OTHER_SHA)}, None),
        ({"pr": _pr(full_name="o/r")}, R5),
        ({"pr": _pr(full_name="FORK/R")}, R5),
    ],
    ids=[
        "other-repo",
        "repo-case-differs",
        "event-repo-differs",
        "other-commit",
        "pr-unreadable",
        "pr-moved-is-not-a-rejection",
        "pr-from-another-repo",
        "pr-repo-case-differs",
    ],
)
def test_check_result_reasons(change, reason):
    assert _check(**change) == reason


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"repository": "x/r", "result_sha": OTHER_SHA, "pr": None}, R1),
        ({"result_sha": OTHER_SHA, "pr": None}, R2),
        ({"result_sha": OTHER_SHA, "pr": _pr(OTHER_SHA, "x/y")}, R2),
        ({"pr": _pr(OTHER_SHA, "x/y")}, R5),
    ],
    ids=["repo-first", "commit-before-pr-read", "commit-before-pr-head", "moved-and-other-repo"],
)
def test_check_result_reports_the_first_failing_check(change, reason):
    assert _check(**change) == reason


def test_check_result_names_the_result_pr_number():
    result = EvaluationResult("o/r", 7, SHA, Report(layers=[]))
    assert (
        publish.check_result(result, EXPECTED_RUN, "o/r", None)
        == "pull request #7 could not be read"
    )


def test_check_result_compares_the_pr_repo_with_the_run_repo():
    run = dataclasses.replace(EXPECTED_RUN, head_repository="o/r")
    assert publish.check_result(_result(), run, "o/r", _pr(full_name="o/r")) is None


def test_an_empty_pr_object_is_not_treated_as_unreadable():
    assert _check(pr={}) == R5


@pytest.mark.parametrize(
    "pr",
    [
        {"number": 42},
        {"head": None},
        {"head": "x"},
        {"head": {}},
        {"head": {"sha": None, "repo": {"full_name": "fork/r"}}},
        {"head": {"sha": 1, "repo": {"full_name": "fork/r"}}},
    ],
    ids=["no-head", "head-null", "head-string", "head-empty", "sha-null", "sha-int"],
)
def test_head_moved_treats_a_malformed_pr_head_as_moved(pr):
    assert publish.head_moved(pr, EXPECTED_RUN) is True


@pytest.mark.parametrize(
    "sha, moved", [(SHA, False), (OTHER_SHA, True), (SHA.upper(), True)], ids=str
)
def test_head_moved_compares_the_pr_head_with_the_run_commit(sha, moved):
    assert publish.head_moved(_pr(sha=sha), EXPECTED_RUN) is moved


def test_head_moved_treats_an_unreadable_pr_as_moved():
    assert publish.head_moved(None, EXPECTED_RUN) is True


@pytest.mark.parametrize(
    "head",
    [
        {"sha": SHA},
        {"sha": SHA, "repo": None},
        {"sha": SHA, "repo": "fork/r"},
        {"sha": SHA, "repo": {}},
        {"sha": SHA, "repo": {"full_name": None}},
    ],
    ids=["no-repo", "repo-null-deleted-fork", "repo-string", "repo-empty", "full-name-null"],
)
def test_check_result_treats_a_malformed_pr_repo_as_another_repo(head):
    assert _check(pr={"head": head}) == R5


FORGED = "@victim ::error::pwned"


@pytest.mark.parametrize(
    "result, reason",
    [
        (EvaluationResult(FORGED, 42, SHA, Report(layers=[])), R1),
        (EvaluationResult("o/r", 42, FORGED, Report(layers=[])), R2),
    ],
    ids=["forged-repository", "forged-head-sha"],
)
def test_check_result_reason_never_quotes_the_artifact(result, reason):
    assert publish.check_result(result, EXPECTED_RUN, "o/r", _pr()) == reason


# --- user_role --------------------------------------------------------------------


@pytest.fixture
def api(monkeypatch) -> MagicMock:
    """Replace src.publish.try_get_json; returns None (an API failure) unless told otherwise."""
    mock = MagicMock(return_value=None)
    monkeypatch.setattr(publish, "try_get_json", mock)
    return mock


def _url(login: str, repo: str = "o/r") -> str:
    return f"{API}/repos/{repo}/collaborators/{login}/permission"


def _login_of(url: str) -> str:
    return url.split("/")[-2]


def _by_login(responses: dict[str, dict[str, Any] | None]):
    """A try_get_json stand-in that answers per login; an unknown login is an API failure."""

    def fake(_session, url):
        return responses.get(_login_of(url))

    return fake


def test_user_role_calls_the_permission_endpoint(api):
    api.return_value = {"role_name": "write", "permission": "write"}
    publish.user_role(SESSION, "own/repo", "alice")
    api.assert_called_once_with(SESSION, _url("alice", "own/repo"))


@pytest.mark.parametrize("role", ROLE_ORDER)
def test_role_name_is_used(api, role):
    # role_name wins over a legacy permission that names another base role.
    api.return_value = {"role_name": role, "permission": "read"}
    assert publish.user_role(SESSION, "o/r", "a") == role


def test_custom_role_uses_the_legacy_permission(api):
    api.return_value = {"role_name": "reviewer", "permission": "write"}
    assert publish.user_role(SESSION, "o/r", "a") == "write"


@pytest.mark.parametrize("role_name", [*ROLE_ORDER, "none", "reviewer"])
def test_permission_none_is_no_role(api, role_name):
    # A legacy permission of "none" means no access, whatever role_name says.
    api.return_value = {"role_name": role_name, "permission": "none"}
    assert publish.user_role(SESSION, "o/r", "a") is None


def test_triage_role_name_wins_over_legacy_read(api):
    api.return_value = {"role_name": "triage", "permission": "read"}
    assert publish.user_role(SESSION, "o/r", "a") == "triage"


@pytest.mark.parametrize(
    "response, role",
    [
        ({"role_name": "reviewer", "permission": "admin"}, "admin"),
        ({"role_name": "reviewer", "permission": "read"}, "read"),
        ({"permission": "write"}, "write"),
        ({"role_name": None, "permission": "admin"}, "admin"),
        ({"role_name": "", "permission": "read"}, "read"),
        ({"role_name": "Admin", "permission": "read"}, "read"),
        ({"role_name": ["admin"], "permission": "read"}, "read"),
        ({"role_name": "none", "permission": "write"}, "write"),
    ],
    ids=[
        "admin",
        "read",
        "no-role-name",
        "role-name-null",
        "role-name-empty",
        "role-name-case-differs",
        "role-name-list",
        "role-name-none",
    ],
)
def test_legacy_permission_is_the_fallback(api, response, role):
    api.return_value = response
    assert publish.user_role(SESSION, "o/r", "a") == role


@pytest.mark.parametrize(
    "response",
    [
        {"role_name": "reviewer", "permission": "maintain"},
        {"role_name": "reviewer", "permission": "triage"},
        {"role_name": "reviewer", "permission": "ADMIN"},
        {"role_name": "reviewer", "permission": None},
        {"role_name": "reviewer", "permission": ["write"]},
        {"role_name": "reviewer"},
        {},
    ],
    ids=["maintain", "triage", "case-differs", "null", "list", "missing", "empty-object"],
)
def test_unknown_legacy_permission_is_no_role(api, response):
    # The legacy field only reports admin, write, read and none.
    api.return_value = response
    assert publish.user_role(SESSION, "o/r", "a") is None


def test_api_failure_is_no_role(api):
    assert publish.user_role(SESSION, "o/r", "a") is None


# --- ai_block_reason --------------------------------------------------------------


def _role(name: str) -> dict[str, Any]:
    return {"role_name": name, "permission": "read"}


def _called_logins(api: MagicMock) -> list[str]:
    return [_login_of(c.args[1]) for c in api.call_args_list]


def test_both_users_meet_the_role(api):
    api.side_effect = _by_login({"a": _role("write"), "p": _role("triage")})
    assert publish.ai_block_reason(SESSION, "o/r", ["a", "p"], "triage") is None
    assert api.call_args_list == [call(SESSION, _url("a")), call(SESSION, _url("p"))]


def test_author_below_the_role(api):
    api.side_effect = _by_login({"a": _role("read"), "p": _role("admin")})
    assert publish.ai_block_reason(SESSION, "o/r", ["a", "p"], "triage") == (
        "AI not run: @a's role is below triage"
    )


def test_pusher_below_the_role(api):
    api.side_effect = _by_login({"a": _role("admin"), "p": _role("read")})
    assert publish.ai_block_reason(SESSION, "o/r", ["a", "p"], "triage") == (
        "AI not run: @p's role is below triage"
    )


def test_pusher_unreadable(api):
    api.side_effect = _by_login({"a": _role("admin")})
    assert publish.ai_block_reason(SESSION, "o/r", ["a", "p"], "triage") == (
        "AI not run: could not read @p's role"
    )


def test_author_unreadable(api):
    api.side_effect = _by_login({"p": _role("admin")})
    assert publish.ai_block_reason(SESSION, "o/r", ["a", "p"], "triage") == (
        "AI not run: could not read @a's role"
    )


def test_permission_none_reads_as_could_not_read(api):
    api.side_effect = _by_login({"a": {"role_name": "none", "permission": "none"}})
    assert publish.ai_block_reason(SESSION, "o/r", ["a"], "read") == (
        "AI not run: could not read @a's role"
    )


def test_first_failing_login_is_reported_and_the_rest_are_not_checked(api):
    api.side_effect = _by_login({"p": _role("read"), "a": _role("read")})
    assert publish.ai_block_reason(SESSION, "o/r", ["p", "a"], "triage") == (
        "AI not run: @p's role is below triage"
    )
    assert _called_logins(api) == ["p"]


def test_role_check_uses_the_given_repository(api):
    api.side_effect = _by_login({"a": _role("admin")})
    publish.ai_block_reason(SESSION, "own/repo", ["a"], "triage")
    api.assert_called_once_with(SESSION, _url("a", "own/repo"))


def test_same_user_is_checked_once(api):
    api.side_effect = _by_login({"a": _role("write")})
    assert publish.ai_block_reason(SESSION, "o/r", ["a", "a"], "triage") is None
    assert api.call_count == 1


def test_repeated_users_are_checked_once_in_first_seen_order(api):
    api.side_effect = _by_login({"a": _role("write"), "p": _role("write")})
    assert publish.ai_block_reason(SESSION, "o/r", ["a", "p", "a", "p"], "triage") is None
    assert _called_logins(api) == ["a", "p"]


def test_logins_differing_only_in_case_are_checked_separately(api):
    api.side_effect = _by_login({"Alice": _role("write"), "alice": _role("read")})
    assert publish.ai_block_reason(SESSION, "o/r", ["Alice", "alice"], "triage") == (
        "AI not run: @alice's role is below triage"
    )
    assert _called_logins(api) == ["Alice", "alice"]


def test_no_logins_is_no_block(api):
    assert publish.ai_block_reason(SESSION, "o/r", [], "admin") is None
    api.assert_not_called()


# Lowest first, written out here so a reordered ROLE_ORDER fails this table.
_LOW_TO_HIGH = ("read", "triage", "write", "maintain", "admin")
_ORDER_CASES = [
    (min_role, role, _LOW_TO_HIGH.index(role) >= _LOW_TO_HIGH.index(min_role))
    for min_role in _LOW_TO_HIGH
    for role in _LOW_TO_HIGH
]


@pytest.mark.parametrize(
    "min_role, role, ok",
    _ORDER_CASES,
    ids=[f"{r}-vs-min-{m}" for m, r, _ in _ORDER_CASES],
)
def test_role_order(api, min_role, role, ok):
    api.side_effect = _by_login({"a": _role(role)})
    expected = None if ok else f"AI not run: @a's role is below {min_role}"
    assert publish.ai_block_reason(SESSION, "o/r", ["a"], min_role) == expected


def test_custom_role_meets_triage_through_the_legacy_permission(api):
    api.side_effect = _by_login({"a": {"role_name": "reviewer", "permission": "write"}})
    assert publish.ai_block_reason(SESSION, "o/r", ["a"], "triage") is None


# --- pr_author --------------------------------------------------------------------


def test_pr_author_is_the_login_of_the_pr_user():
    assert publish.pr_author({"user": {"login": "alice", "id": 3}, "number": 7}) == "alice"


def test_pr_author_keeps_a_login_as_written():
    assert publish.pr_author({"user": {"login": "Alice-Bot[bot]"}}) == "Alice-Bot[bot]"


def test_pr_author_of_an_empty_object_is_none():
    assert publish.pr_author({}) is None


@pytest.mark.parametrize(
    "user",
    [
        None,
        "alice",
        7,
        True,
        ["alice"],
        [{"login": "alice"}],
    ],
    ids=["null", "string", "int", "bool", "list-of-str", "list-of-object"],
)
def test_pr_author_is_none_when_user_is_not_an_object(user):
    assert publish.pr_author({"user": user}) is None


def test_pr_author_is_none_when_user_has_no_login():
    assert publish.pr_author({"user": {"id": 3}}) is None


@pytest.mark.parametrize(
    "login",
    [None, 7, 1.5, True, ["alice"], {"name": "alice"}],
    ids=["null", "int", "float", "bool", "list", "object"],
)
def test_pr_author_is_none_when_login_is_not_a_string(login):
    assert publish.pr_author({"user": {"login": login}}) is None


def test_pr_author_does_not_read_the_head_user():
    # Only the author of the pull request counts, not the owner of the head repository.
    pr = {"head": {"user": {"login": "forker"}}, "user": None}
    assert publish.pr_author(pr) is None


def test_pr_author_does_not_change_the_pr():
    pr = {"user": {"login": "alice"}}
    publish.pr_author(pr)
    assert pr == {"user": {"login": "alice"}}
