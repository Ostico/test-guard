# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Tests for the sticky PR comment: marker, lookup, compare, update, publish, report_to_github.

The module is used through the `github_client` namespace (not `from ... import`) so a
missing name fails each test individually instead of breaking collection of the file.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from src import github_client
from src.models import FileVerdict, LayerResult, Report, Verdict

OLD = "a" * 40
NEW = "b" * 40
BOT = {"login": "github-actions[bot]", "type": "Bot"}
HUMAN = {"login": "alice", "type": "User"}
COMMENTS_URL = "https://api.github.com/repos/o/r/issues/7/comments"
TRUNCATION_TAIL = "See the job log for the full report.*"


def _marker(sha: str) -> str:
    return f"<!-- test-guard:report sha={sha} -->"


def _comment(comment_id, body, user=BOT):
    return {"id": comment_id, "user": user, "body": body}


def _marked(comment_id, sha, user=BOT):
    return _comment(comment_id, f"{_marker(sha)}\n## report", user)


def _arg(mock, index, name):
    """Read a call argument whether the code passed it positionally or by keyword."""
    args, kwargs = mock.call_args
    return args[index] if len(args) > index else kwargs[name]


def _response(*, ok=True, status_code=200, payload=None, text=""):
    resp = MagicMock()
    resp.ok = ok
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = payload if payload is not None else {}
    if not ok:
        resp.raise_for_status.side_effect = requests.HTTPError(f"{status_code}")
    return resp


def _warning_report() -> Report:
    return Report(
        layers=[
            LayerResult(
                "layer3",
                Verdict.WARNING,
                "AI verdict: warning (confidence: 82%)",
                [FileVerdict("src/billing.py", Verdict.WARNING, "weak test", "layer3")],
                False,
            )
        ]
    )


@pytest.fixture
def gh():
    """Patch the four collaborators of publish_comment; default to no comments."""
    with (
        patch("src.github_client.get_paginated") as get_paginated,
        patch("src.github_client.post_comment") as post_comment,
        patch("src.github_client.update_comment") as update_comment,
        patch("src.github_client.compare_status") as compare_status,
    ):
        get_paginated.return_value = []
        update_comment.return_value = True
        yield SimpleNamespace(
            get_paginated=get_paginated,
            post_comment=post_comment,
            update_comment=update_comment,
            compare_status=compare_status,
        )


# ---------------------------------------------------------------------------
# report_marker
# ---------------------------------------------------------------------------


class TestReportMarker:
    def test_marker_embeds_the_full_head_sha(self):
        assert github_client.report_marker(NEW) == f"<!-- test-guard:report sha={NEW} -->"

    def test_marker_is_a_single_line_html_comment(self):
        marker = github_client.report_marker(NEW)
        assert "\n" not in marker
        assert marker.startswith("<!--") and marker.endswith("-->")


# ---------------------------------------------------------------------------
# find_report_comment
# ---------------------------------------------------------------------------


class TestFindReportComment:
    def test_returns_id_and_sha_of_the_bot_comment_carrying_the_marker(self, gh):
        gh.get_paginated.return_value = [_marked(11, OLD)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (11, OLD)

    def test_returns_none_when_there_are_no_comments(self, gh):
        gh.get_paginated.return_value = []
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_returns_none_when_only_human_comments_exist(self, gh):
        gh.get_paginated.return_value = [
            _comment(1, "looks good", HUMAN),
            _comment(2, "please add a test", HUMAN),
        ]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_ignores_marker_in_human_comment(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD, user=HUMAN)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_accepts_marker_from_a_github_app_bot(self, gh):
        """A github-token minted for a GitHub App posts as '<app-slug>[bot]'."""
        app_bot = {"login": "test-guard[bot]", "type": "Bot"}
        gh.get_paginated.return_value = [_marked(1, OLD, user=app_bot)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (1, OLD)

    def test_ignores_user_named_like_the_bot(self, gh):
        user = {"login": "github-actions[bot]", "type": "User"}
        gh.get_paginated.return_value = [_marked(1, OLD, user=user)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_ignores_author_without_a_type(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD, user={"login": "github-actions[bot]"})]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_ignores_bot_comment_without_marker(self, gh):
        gh.get_paginated.return_value = [_comment(1, "## Some other bot report")]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_marker_requires_full_sha(self, gh):
        gh.get_paginated.return_value = [_comment(1, _marker("abc1234"))]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_marker_with_uppercase_hex_does_not_match(self, gh):
        gh.get_paginated.return_value = [_comment(1, _marker("A" * 40))]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_marker_with_39_hex_chars_does_not_match(self, gh):
        gh.get_paginated.return_value = [_comment(1, _marker("a" * 39))]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_marker_with_41_hex_chars_does_not_match(self, gh):
        gh.get_paginated.return_value = [_comment(1, _marker("a" * 41))]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_marker_with_non_hex_chars_does_not_match(self, gh):
        gh.get_paginated.return_value = [_comment(1, _marker("g" * 40))]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_marker_not_on_first_line_does_not_match(self, gh):
        body = f"intro line\n\n{_marker(OLD)}\n## report"
        gh.get_paginated.return_value = [_comment(5, body)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_comment_without_id_is_ignored(self, gh):
        comment = _marked(5, OLD)
        del comment["id"]
        gh.get_paginated.return_value = [comment]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_uses_most_recent_marked_comment(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD), _marked(2, NEW)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (2, NEW)

    def test_last_in_api_order_wins_even_when_its_id_is_smaller(self, gh):
        gh.get_paginated.return_value = [_marked(9, OLD), _marked(3, NEW)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (3, NEW)

    def test_later_human_marker_does_not_hide_the_bot_comment(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD), _marked(2, NEW, user=HUMAN)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (1, OLD)

    def test_comment_from_deleted_account_is_ignored_without_crashing(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD), _marked(2, NEW, user=None)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (1, OLD)

    def test_only_comment_from_deleted_account_yields_none(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD, user=None)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) is None

    def test_comment_with_null_body_is_ignored_without_crashing(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD), _comment(2, None)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (1, OLD)

    def test_comment_missing_user_and_body_keys_is_ignored(self, gh):
        gh.get_paginated.return_value = [{"id": 1}, _marked(2, OLD)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (2, OLD)

    def test_find_uses_paginated_listing(self, gh):
        session = MagicMock()
        github_client.find_report_comment(session, "o/r", 7)
        gh.get_paginated.assert_called_once()
        assert _arg(gh.get_paginated, 0, "session") is session
        assert _arg(gh.get_paginated, 1, "url") == COMMENTS_URL

    def test_listing_url_uses_the_given_repo_and_pr_number(self, gh):
        github_client.find_report_comment(MagicMock(), "acme/widgets", 123)
        assert _arg(gh.get_paginated, 1, "url") == (
            "https://api.github.com/repos/acme/widgets/issues/123/comments"
        )

    def test_finds_comment_on_a_later_page_with_the_real_paginator(self):
        page1 = MagicMock()
        page1.json.return_value = [_comment(1, "human chatter", HUMAN)]
        page1.links = {"next": {"url": COMMENTS_URL + "?page=2"}}
        page2 = MagicMock()
        page2.json.return_value = [_marked(150, OLD)]
        page2.links = {}
        session = MagicMock()
        session.get.side_effect = [page1, page2]

        assert github_client.find_report_comment(session, "o/r", 7) == (150, OLD)
        assert session.get.call_count == 2


# ---------------------------------------------------------------------------
# compare_status
# ---------------------------------------------------------------------------


class TestCompareStatus:
    @pytest.mark.parametrize("status", ["identical", "ahead", "behind", "diverged"])
    def test_returns_the_status_field(self, status):
        session = MagicMock()
        session.get.return_value = _response(payload={"status": status})
        assert github_client.compare_status(session, "o/r", OLD, NEW) == status

    def test_requests_the_compare_url_with_one_commit_per_page(self):
        session = MagicMock()
        session.get.return_value = _response(payload={"status": "ahead"})
        github_client.compare_status(session, "o/r", OLD, NEW)
        args, kwargs = session.get.call_args
        assert args[0] == f"https://api.github.com/repos/o/r/compare/{OLD}...{NEW}"
        assert kwargs["params"] == {"per_page": 1}

    def test_old_sha_comes_first_in_the_range(self):
        session = MagicMock()
        session.get.return_value = _response(payload={"status": "ahead"})
        github_client.compare_status(session, "o/r", OLD, NEW)
        url = session.get.call_args[0][0]
        assert url.endswith(f"{OLD}...{NEW}")

    @pytest.mark.parametrize("status_code", [404, 500, 403])
    def test_returns_none_on_a_non_ok_response(self, status_code):
        session = MagicMock()
        session.get.return_value = _response(ok=False, status_code=status_code)
        assert github_client.compare_status(session, "o/r", OLD, NEW) is None


# ---------------------------------------------------------------------------
# update_comment
# ---------------------------------------------------------------------------


class TestUpdateComment:
    @patch("src.github_client.patch_json")
    def test_patches_the_comment_endpoint_with_the_new_body(self, mock_patch_json):
        mock_patch_json.return_value = MagicMock(ok=True, status_code=200, text="")
        session = MagicMock()
        github_client.update_comment(session, "o/r", 42, "new body")
        mock_patch_json.assert_called_once()
        args = mock_patch_json.call_args[0]
        assert args[0] is session
        assert args[1] == "https://api.github.com/repos/o/r/issues/comments/42"
        assert args[2] == {"body": "new body"}

    @patch("src.github_client.patch_json")
    def test_returns_true_on_success(self, mock_patch_json):
        mock_patch_json.return_value = MagicMock(ok=True, status_code=200, text="")
        assert github_client.update_comment(MagicMock(), "o/r", 42, "x") is True

    @patch("src.github_client.patch_json")
    def test_returns_false_and_warns_on_failure(self, mock_patch_json, capsys):
        mock_patch_json.return_value = MagicMock(ok=False, status_code=404, text="Not Found")
        assert github_client.update_comment(MagicMock(), "o/r", 42, "x") is False
        out = capsys.readouterr().out
        assert "::warning::" in out
        assert "404" in out

    @patch("src.github_client.patch_json")
    def test_does_not_raise_on_failure(self, mock_patch_json):
        mock_patch_json.return_value = MagicMock(ok=False, status_code=500, text="boom")
        github_client.update_comment(MagicMock(), "o/r", 42, "x")

    @patch("src.github_client.patch_json")
    def test_redacts_token_on_update_warning(self, mock_patch_json, capsys):
        mock_patch_json.return_value = MagicMock(
            ok=False,
            status_code=400,
            text="bad token ghp_ABC123 and Bearer secret-token",
        )
        github_client.update_comment(MagicMock(), "o/r", 42, "x")
        out = capsys.readouterr().out
        assert "ghp_ABC123" not in out
        assert "secret-token" not in out
        assert "[REDACTED]" in out

    @patch("src.github_client.patch_json")
    def test_does_not_post_a_new_comment(self, mock_patch_json):
        mock_patch_json.return_value = MagicMock(ok=True, status_code=200, text="")
        with patch("src.github_client.post_json") as mock_post_json:
            github_client.update_comment(MagicMock(), "o/r", 42, "x")
        mock_post_json.assert_not_called()


# ---------------------------------------------------------------------------
# publish_comment
# ---------------------------------------------------------------------------


class TestStickyComment:
    def _publish(self, session=None, body="BODY"):
        github_client.publish_comment(session or MagicMock(), "o/r", 7, NEW, body)

    def test_posts_when_no_marked_comment(self, gh):
        self._publish()
        gh.post_comment.assert_called_once()
        gh.update_comment.assert_not_called()

    def test_posted_comment_carries_the_given_body_and_target(self, gh):
        session = MagicMock()
        self._publish(session, body="THE BODY")
        assert _arg(gh.post_comment, 0, "session") is session
        assert _arg(gh.post_comment, 1, "repo") == "o/r"
        assert _arg(gh.post_comment, 2, "pr_number") == 7
        assert _arg(gh.post_comment, 3, "body") == "THE BODY"

    def test_no_compare_call_when_there_is_nothing_to_compare(self, gh):
        self._publish()
        gh.compare_status.assert_not_called()

    def test_ignores_marker_in_human_comment(self, gh):
        gh.get_paginated.return_value = [_marked(1, NEW, user=HUMAN)]
        self._publish()
        gh.post_comment.assert_called_once()
        gh.update_comment.assert_not_called()

    def test_ignores_bot_comment_without_marker(self, gh):
        gh.get_paginated.return_value = [_comment(1, "plain bot text")]
        self._publish()
        gh.post_comment.assert_called_once()
        gh.update_comment.assert_not_called()

    def test_marker_requires_full_sha(self, gh):
        gh.get_paginated.return_value = [_comment(1, _marker("abc1234"))]
        self._publish()
        gh.post_comment.assert_called_once()
        gh.update_comment.assert_not_called()

    def test_uses_most_recent_marked_comment(self, gh):
        gh.get_paginated.return_value = [_marked(1, NEW), _marked(2, NEW)]
        self._publish()
        gh.update_comment.assert_called_once()
        assert _arg(gh.update_comment, 2, "comment_id") == 2

    def test_compares_against_the_most_recent_marked_comment_sha(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD), _marked(2, NEW)]
        self._publish()
        gh.compare_status.assert_not_called()
        assert _arg(gh.update_comment, 2, "comment_id") == 2

    def test_find_uses_paginated_listing(self, gh):
        self._publish()
        assert _arg(gh.get_paginated, 1, "url") == COMMENTS_URL

    def test_patches_same_sha_without_compare(self, gh):
        gh.get_paginated.return_value = [_marked(5, NEW)]
        self._publish()
        gh.update_comment.assert_called_once()
        gh.compare_status.assert_not_called()
        gh.post_comment.assert_not_called()

    def test_update_receives_session_repo_comment_id_and_body(self, gh):
        gh.get_paginated.return_value = [_marked(5, NEW)]
        session = MagicMock()
        self._publish(session, body="THE BODY")
        assert _arg(gh.update_comment, 0, "session") is session
        assert _arg(gh.update_comment, 1, "repo") == "o/r"
        assert _arg(gh.update_comment, 2, "comment_id") == 5
        assert _arg(gh.update_comment, 3, "body") == "THE BODY"

    def test_patches_when_ahead(self, gh):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = "ahead"
        session = MagicMock()
        self._publish(session)
        gh.compare_status.assert_called_once_with(session, "o/r", OLD, NEW)
        gh.update_comment.assert_called_once()
        gh.post_comment.assert_not_called()

    def test_patches_when_identical(self, gh):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = "identical"
        self._publish()
        gh.update_comment.assert_called_once()
        gh.post_comment.assert_not_called()

    def test_skips_when_behind(self, gh, capsys):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = "behind"
        self._publish()
        gh.update_comment.assert_not_called()
        gh.post_comment.assert_not_called()
        assert "::notice::" in capsys.readouterr().out

    def test_behind_prints_exactly_one_notice_line(self, gh, capsys):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = "behind"
        self._publish()
        notices = [ln for ln in capsys.readouterr().out.splitlines() if "::notice::" in ln]
        assert len(notices) == 1

    def test_posts_when_diverged(self, gh):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = "diverged"
        self._publish()
        gh.post_comment.assert_called_once()
        gh.update_comment.assert_not_called()

    def test_posts_when_compare_fails(self, gh):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = None
        self._publish()
        gh.post_comment.assert_called_once()
        gh.update_comment.assert_not_called()

    def test_posts_when_compare_status_is_unknown(self, gh):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = "something-new"
        self._publish()
        gh.post_comment.assert_called_once()
        gh.update_comment.assert_not_called()

    def test_posts_when_patch_fails(self, gh):
        gh.get_paginated.return_value = [_marked(5, NEW)]
        gh.update_comment.return_value = False
        self._publish()
        gh.update_comment.assert_called_once()
        gh.post_comment.assert_called_once()

    def test_failed_patch_after_ahead_falls_back_to_one_post(self, gh):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = "ahead"
        gh.update_comment.return_value = False
        self._publish(body="THE BODY")
        gh.post_comment.assert_called_once()
        assert _arg(gh.post_comment, 3, "body") == "THE BODY"

    def test_successful_patch_does_not_post(self, gh):
        gh.get_paginated.return_value = [_marked(5, NEW)]
        gh.update_comment.return_value = True
        self._publish()
        gh.post_comment.assert_not_called()

    def test_behind_does_not_print_a_warning(self, gh, capsys):
        gh.get_paginated.return_value = [_marked(5, OLD)]
        gh.compare_status.return_value = "behind"
        self._publish()
        assert "::warning::" not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# report_to_github
# ---------------------------------------------------------------------------


class TestReportToGitHubSticky:
    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_comment_body_starts_with_marker(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        mock_publish.assert_called_once()
        body = _arg(mock_publish, 4, "body")
        assert body.startswith(github_client.report_marker(NEW) + "\n")
        assert body.startswith(_marker(NEW) + "\n")

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_publish_receives_session_repo_pr_and_head_sha(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        session = MagicMock()
        mock_create_session.return_value = session
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        assert _arg(mock_publish, 0, "session") is session
        assert _arg(mock_publish, 1, "repo") == "o/r"
        assert _arg(mock_publish, 2, "pr_number") == 7
        assert _arg(mock_publish, 3, "head_sha") == NEW

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_comment_is_the_check_run_text_with_title_and_footer(
        self, mock_create_session, mock_post_check_run, mock_publish, monkeypatch
    ):
        from src.report_render import format_comment

        monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
        monkeypatch.setenv("GITHUB_RUN_ID", "42")
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        comment_body = _arg(mock_publish, 4, "body")
        check_summary = mock_post_check_run.call_args[0][5]
        assert comment_body == _marker(NEW) + "\n" + format_comment(
            check_summary, "https://github.com/o/r/actions/runs/42"
        )

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_comment_links_the_run_on_a_github_enterprise_server(
        self, mock_create_session, mock_post_check_run, mock_publish, monkeypatch
    ):
        monkeypatch.setenv("GITHUB_SERVER_URL", "https://ghe.example.com")
        monkeypatch.setenv("GITHUB_RUN_ID", "7001")
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        body = _arg(mock_publish, 4, "body")
        assert "(https://ghe.example.com/o/r/actions/runs/7001)" in body

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_comment_has_no_job_log_link_outside_actions(
        self, mock_create_session, mock_post_check_run, mock_publish, monkeypatch
    ):
        monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        body = _arg(mock_publish, 4, "body")
        assert "job log" not in body
        assert "/actions/runs/" not in body

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_check_run_summary_has_no_comment_title_or_footer(
        self, mock_create_session, mock_post_check_run, mock_publish, monkeypatch
    ):
        """The check run already carries the Test-Guard name; only the comment is branded."""
        monkeypatch.setenv("GITHUB_RUN_ID", "42")
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        summary = mock_post_check_run.call_args[0][5]
        assert "Powered by" not in summary
        assert not summary.startswith("## ")

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_check_run_summary_is_the_verdict_report_without_marker(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        from src.report_render import format_verdict_report, truncate_body

        mock_create_session.return_value = MagicMock()
        report = _warning_report()
        github_client.report_to_github(report, "ghp_fake", "o/r", 7, NEW)
        summary = mock_post_check_run.call_args[0][5]
        assert summary == truncate_body(format_verdict_report(report, NEW))
        assert "test-guard:report" not in summary

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_check_run_summary_has_no_result_line_or_full_report_header(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        summary = mock_post_check_run.call_args[0][5]
        assert "**Result:" not in summary
        assert "## 🧪 Test-Guard Report" not in summary

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_check_run_is_created_before_the_comment(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        mock_create_session.return_value = MagicMock()
        order: list[str] = []
        mock_post_check_run.side_effect = lambda *a, **k: order.append("check_run")
        mock_publish.side_effect = lambda *a, **k: order.append("comment")
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        assert order == ["check_run", "comment"]

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_no_comment_when_pr_number_is_none(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", None, NEW)
        mock_post_check_run.assert_called_once()
        mock_publish.assert_not_called()

    @patch("src.github_client.get_paginated")
    @patch("src.github_client.post_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_pr_number_none_neither_lists_nor_posts_comments(
        self, mock_create_session, mock_post_check_run, mock_post_comment, mock_get_paginated
    ):
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", None, NEW)
        mock_get_paginated.assert_not_called()
        mock_post_comment.assert_not_called()

    @patch("src.github_client.compare_status")
    @patch("src.github_client.update_comment")
    @patch("src.github_client.post_comment")
    @patch("src.github_client.get_paginated")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_check_run_posted_when_comment_listing_fails(
        self,
        mock_create_session,
        mock_post_check_run,
        mock_get_paginated,
        mock_post_comment,
        mock_update_comment,
        mock_compare,
        capsys,
    ):
        mock_create_session.return_value = MagicMock()
        mock_get_paginated.side_effect = requests.HTTPError("403 Forbidden")
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        mock_post_check_run.assert_called_once()
        assert "::warning::" in capsys.readouterr().out

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_publish_failure_never_escapes_and_keeps_the_check_run(
        self, mock_create_session, mock_post_check_run, mock_publish, capsys
    ):
        mock_create_session.return_value = MagicMock()
        mock_publish.side_effect = RuntimeError("Bearer ghp_LEAK exploded")
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        mock_post_check_run.assert_called_once()
        out = capsys.readouterr().out
        assert "ghp_LEAK" not in out
        assert "[REDACTED]" in out

    @patch("src.github_client.compare_status")
    @patch("src.github_client.update_comment")
    @patch("src.github_client.post_comment")
    @patch("src.github_client.get_paginated")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_behind_still_posts_check_run(
        self,
        mock_create_session,
        mock_post_check_run,
        mock_get_paginated,
        mock_post_comment,
        mock_update_comment,
        mock_compare,
    ):
        mock_create_session.return_value = MagicMock()
        mock_get_paginated.return_value = [_marked(5, OLD)]
        mock_compare.return_value = "behind"
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        mock_post_check_run.assert_called_once()
        mock_post_comment.assert_not_called()
        mock_update_comment.assert_not_called()

    @patch("src.github_client.compare_status")
    @patch("src.github_client.update_comment")
    @patch("src.github_client.post_comment")
    @patch("src.github_client.get_paginated")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_behind_check_run_is_for_the_runs_own_sha(
        self,
        mock_create_session,
        mock_post_check_run,
        mock_get_paginated,
        mock_post_comment,
        mock_update_comment,
        mock_compare,
    ):
        mock_create_session.return_value = MagicMock()
        mock_get_paginated.return_value = [_marked(5, NEW)]
        mock_compare.return_value = "behind"
        older = "c" * 40
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, older)
        assert mock_post_check_run.call_args[0][2] == older

    @patch("src.github_client.compare_status")
    @patch("src.github_client.update_comment")
    @patch("src.github_client.post_comment")
    @patch("src.github_client.get_paginated")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_rerun_on_same_sha_updates_the_existing_comment_in_place(
        self,
        mock_create_session,
        mock_post_check_run,
        mock_get_paginated,
        mock_post_comment,
        mock_update_comment,
        mock_compare,
    ):
        mock_create_session.return_value = MagicMock()
        mock_get_paginated.return_value = [_marked(5, NEW)]
        mock_update_comment.return_value = True
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        mock_update_comment.assert_called_once()
        mock_post_comment.assert_not_called()
        body = _arg(mock_update_comment, 3, "body")
        assert body.startswith(_marker(NEW) + "\n")

    @patch("src.github_client.compare_status")
    @patch("src.github_client.update_comment")
    @patch("src.github_client.post_comment")
    @patch("src.github_client.get_paginated")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_new_commit_updates_the_comment_and_moves_the_marker_to_the_new_sha(
        self,
        mock_create_session,
        mock_post_check_run,
        mock_get_paginated,
        mock_post_comment,
        mock_update_comment,
        mock_compare,
    ):
        mock_create_session.return_value = MagicMock()
        mock_get_paginated.return_value = [_marked(5, OLD)]
        mock_compare.return_value = "ahead"
        mock_update_comment.return_value = True
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        body = _arg(mock_update_comment, 3, "body")
        assert body.startswith(_marker(NEW) + "\n")
        assert _marker(OLD) not in body

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_oversized_report_is_truncated_for_check_run_and_comment(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        mock_create_session.return_value = MagicMock()
        rows = [FileVerdict(f"src/f{i}.py", Verdict.FAIL, "x" * 80, "layer3") for i in range(2_000)]
        report = Report(
            layers=[LayerResult("layer3", Verdict.FAIL, "AI verdict: fail", rows, False)]
        )
        github_client.report_to_github(report, "ghp_fake", "o/r", 7, NEW)
        summary = mock_post_check_run.call_args[0][5]
        comment_body = _arg(mock_publish, 4, "body")
        assert len(summary) <= 60_000
        assert summary.endswith(TRUNCATION_TAIL)
        # The footer follows the truncation notice, so its links survive the cut.
        assert f"{TRUNCATION_TAIL}\n\n<sub>" in comment_body
        assert comment_body.endswith("</sub>")
        assert len(comment_body) <= 65_536
        assert comment_body.startswith(_marker(NEW) + "\n")


# ---------------------------------------------------------------------------
# Failure paths found in review: retries exhausted, bad JSON, force push back
# ---------------------------------------------------------------------------


class TestCompareStatusFailures:
    @pytest.mark.parametrize(
        "error",
        [
            requests.exceptions.RetryError("500"),
            requests.ConnectionError("down"),
            requests.Timeout("slow"),
        ],
    )
    def test_returns_none_when_the_request_raises(self, error):
        session = MagicMock()
        session.get.side_effect = error
        assert github_client.compare_status(session, "o/r", OLD, NEW) is None

    def test_returns_none_on_a_non_json_200(self):
        session = MagicMock()
        session.get.return_value = _response()
        session.get.return_value.json.side_effect = ValueError("not json")
        assert github_client.compare_status(session, "o/r", OLD, NEW) is None

    @pytest.mark.parametrize("payload", [["ahead"], {"status": 3}, {}])
    def test_returns_none_on_an_unexpected_payload(self, payload):
        session = MagicMock()
        session.get.return_value = _response()
        session.get.return_value.json.return_value = payload
        assert github_client.compare_status(session, "o/r", OLD, NEW) is None


class TestPrHeadSha:
    def test_returns_the_head_sha(self):
        session = MagicMock()
        session.get.return_value = _response(payload={"head": {"sha": NEW}})
        assert github_client.pr_head_sha(session, "o/r", 7) == NEW
        assert session.get.call_args[0][0] == "https://api.github.com/repos/o/r/pulls/7"

    @pytest.mark.parametrize("payload", [{}, {"head": None}, {"head": {"sha": 5}}])
    def test_returns_none_on_an_unexpected_payload(self, payload):
        session = MagicMock()
        session.get.return_value = _response(payload=payload)
        assert github_client.pr_head_sha(session, "o/r", 7) is None

    def test_returns_none_on_failure(self):
        session = MagicMock()
        session.get.side_effect = requests.exceptions.RetryError("502")
        assert github_client.pr_head_sha(session, "o/r", 7) is None


class TestUpdateCommentRaises:
    @patch("src.github_client.patch_json")
    def test_returns_false_and_warns_redacted_when_patch_raises(self, mock_patch_json, capsys):
        mock_patch_json.side_effect = requests.exceptions.RetryError(
            "too many 502 ghs_abcdef123456"
        )
        assert github_client.update_comment(MagicMock(), "o/r", 99, "body") is False
        out = capsys.readouterr().out
        assert "::warning::" in out
        assert "ghs_abcdef123456" not in out

    def test_patch_failure_after_retries_falls_back_to_one_post(self):
        session = MagicMock()
        session.patch.side_effect = requests.exceptions.RetryError("502")
        with (
            patch("src.github_client.get_paginated", return_value=[_marked(4, NEW)]),
            patch("src.github_client.post_comment") as post_comment,
        ):
            github_client.publish_comment(session, "o/r", 7, NEW, "BODY")
        post_comment.assert_called_once()


class TestForcePushBackToAnOlderCommit:
    def test_behind_but_still_the_pr_head_updates_in_place(self, gh):
        gh.get_paginated.return_value = [_marked(4, OLD)]
        gh.compare_status.return_value = "behind"
        with patch("src.github_client.pr_head_sha", return_value=NEW):
            github_client.publish_comment(MagicMock(), "o/r", 7, NEW, "BODY")
        gh.update_comment.assert_called_once()
        gh.post_comment.assert_not_called()

    def test_behind_and_no_longer_the_pr_head_leaves_the_comment(self, gh, capsys):
        gh.get_paginated.return_value = [_marked(4, OLD)]
        gh.compare_status.return_value = "behind"
        with patch("src.github_client.pr_head_sha", return_value=OLD):
            github_client.publish_comment(MagicMock(), "o/r", 7, NEW, "BODY")
        gh.update_comment.assert_not_called()
        gh.post_comment.assert_not_called()
        assert capsys.readouterr().out.count("::notice::") == 1

    def test_behind_and_head_unreadable_leaves_the_comment(self, gh):
        gh.get_paginated.return_value = [_marked(4, OLD)]
        gh.compare_status.return_value = "behind"
        with patch("src.github_client.pr_head_sha", return_value=None):
            github_client.publish_comment(MagicMock(), "o/r", 7, NEW, "BODY")
        gh.update_comment.assert_not_called()
        gh.post_comment.assert_not_called()

    def test_head_is_read_only_when_behind(self, gh):
        gh.get_paginated.return_value = [_marked(4, OLD)]
        gh.compare_status.return_value = "ahead"
        with patch("src.github_client.pr_head_sha") as head:
            github_client.publish_comment(MagicMock(), "o/r", 7, NEW, "BODY")
        head.assert_not_called()


class TestRedactsActionsToken:
    def test_ghs_token_is_redacted(self):
        assert "ghs_" not in github_client._redact_response_text("bad token ghs_AbC123xyz")


class TestStaleRunOnDivergedHistory:
    """A slow run that finishes after a force push must not post its old verdict."""

    @pytest.mark.parametrize("status", ["diverged", None, "something-new"])
    def test_stale_run_leaves_the_comment_alone(self, gh, capsys, status):
        gh.get_paginated.return_value = [_marked(4, OLD)]
        gh.compare_status.return_value = status
        with patch("src.github_client.pr_head_sha", return_value=OLD):
            github_client.publish_comment(MagicMock(), "o/r", 7, NEW, "BODY")
        gh.post_comment.assert_not_called()
        gh.update_comment.assert_not_called()
        assert capsys.readouterr().out.count("::notice::") == 1

    @pytest.mark.parametrize("head", [NEW, None])
    @pytest.mark.parametrize("status", ["diverged", None])
    def test_current_or_unknown_head_posts_a_new_comment(self, gh, status, head):
        gh.get_paginated.return_value = [_marked(4, OLD)]
        gh.compare_status.return_value = status
        with patch("src.github_client.pr_head_sha", return_value=head):
            github_client.publish_comment(MagicMock(), "o/r", 7, NEW, "BODY")
        gh.post_comment.assert_called_once()
        gh.update_comment.assert_not_called()

    def test_head_is_not_read_when_ahead_or_identical(self, gh):
        for status in ("ahead", "identical"):
            gh.get_paginated.return_value = [_marked(4, OLD)]
            gh.compare_status.return_value = status
            with patch("src.github_client.pr_head_sha") as head:
                github_client.publish_comment(MagicMock(), "o/r", 7, NEW, "BODY")
            head.assert_not_called()


# ---------------------------------------------------------------------------
# Comment author pinned to the app that created the check run
# ---------------------------------------------------------------------------

APP_BOT = {"login": "test-guard[bot]", "type": "Bot"}


class TestPostCheckRunReportsAppSlug:
    @patch("src.github_client.post_json")
    def test_returns_the_app_slug_of_the_created_check_run(self, mock_post_json):
        mock_post_json.return_value = _response(
            status_code=201, payload={"id": 1, "app": {"slug": "test-guard"}}
        )
        slug = github_client.post_check_run(MagicMock(), "o/r", NEW, "success", "t", "s")
        assert slug == "test-guard"

    @patch("src.github_client.post_json")
    def test_returns_none_when_the_check_run_fails(self, mock_post_json):
        mock_post_json.return_value = _response(ok=False, status_code=403, text="denied")
        assert github_client.post_check_run(MagicMock(), "o/r", NEW, "success", "t", "s") is None

    @patch("src.github_client.post_json")
    def test_returns_none_when_the_response_names_no_app(self, mock_post_json):
        mock_post_json.return_value = _response(status_code=201, payload={"id": 1})
        assert github_client.post_check_run(MagicMock(), "o/r", NEW, "success", "t", "s") is None

    @patch("src.github_client.post_json")
    def test_returns_none_when_the_body_is_not_json(self, mock_post_json):
        resp = _response(status_code=201)
        resp.json.side_effect = ValueError("not json")
        mock_post_json.return_value = resp
        assert github_client.post_check_run(MagicMock(), "o/r", NEW, "success", "t", "s") is None


class TestFindReportCommentByAuthor:
    def test_only_the_named_bot_counts(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD), _marked(2, NEW, user=APP_BOT)]
        found = github_client.find_report_comment(
            MagicMock(), "o/r", 7, author="github-actions[bot]"
        )
        assert found == (1, OLD)

    def test_a_person_with_the_bot_login_does_not_count(self, gh):
        person = {"login": "test-guard[bot]", "type": "User"}
        gh.get_paginated.return_value = [_marked(1, OLD, user=person)]
        found = github_client.find_report_comment(MagicMock(), "o/r", 7, author="test-guard[bot]")
        assert found is None

    def test_after_switching_to_an_app_token_the_old_comment_is_not_reused(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD)]
        found = github_client.find_report_comment(MagicMock(), "o/r", 7, author="test-guard[bot]")
        assert found is None

    def test_without_an_author_any_bot_counts(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD, user=APP_BOT)]
        assert github_client.find_report_comment(MagicMock(), "o/r", 7) == (1, OLD)


class TestPublishCommentByAuthor:
    def test_a_comment_from_another_bot_is_left_alone_and_a_new_one_posted(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD)]
        github_client.publish_comment(
            MagicMock(), "o/r", 7, NEW, "body", author="test-guard[bot]"
        )
        gh.update_comment.assert_not_called()
        gh.compare_status.assert_not_called()
        gh.post_comment.assert_called_once()

    def test_the_named_bot_comment_is_updated(self, gh):
        gh.get_paginated.return_value = [_marked(1, OLD, user=APP_BOT)]
        gh.compare_status.return_value = "ahead"
        github_client.publish_comment(
            MagicMock(), "o/r", 7, NEW, "body", author="test-guard[bot]"
        )
        assert _arg(gh.update_comment, 2, "comment_id") == 1
        gh.post_comment.assert_not_called()


class TestReportToGitHubAuthor:
    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_comment_author_is_the_bot_of_the_check_run_app(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        mock_create_session.return_value = MagicMock()
        mock_post_check_run.return_value = "test-guard"
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        assert mock_publish.call_args.kwargs["author"] == "test-guard[bot]"

    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_no_author_when_the_check_run_failed(
        self, mock_create_session, mock_post_check_run, mock_publish
    ):
        mock_create_session.return_value = MagicMock()
        mock_post_check_run.return_value = None
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        assert mock_publish.call_args.kwargs["author"] is None


class TestRunUrl:
    @patch("src.github_client.publish_comment")
    @patch("src.github_client.post_check_run")
    @patch("src.github_client.create_session")
    def test_defaults_to_github_com_when_the_server_url_is_unset(
        self, mock_create_session, mock_post_check_run, mock_publish, monkeypatch
    ):
        monkeypatch.setenv("GITHUB_RUN_ID", "5")
        monkeypatch.delenv("GITHUB_SERVER_URL", raising=False)
        mock_create_session.return_value = MagicMock()
        github_client.report_to_github(_warning_report(), "ghp_fake", "o/r", 7, NEW)
        assert "(https://github.com/o/r/actions/runs/5)" in _arg(mock_publish, 4, "body")
