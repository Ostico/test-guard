"""Tests for local_patches: the hunks of `git diff origin/<base>...HEAD` on the checkout."""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# ruff: noqa: S603, S607

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from src.diff_utils import added_lines
from src.git_diff import local_patches

_SUFFIX = "; it uses GitHub's patches, whose line numbers follow the PR head"

_GIT_ENV_NAMES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_EXTERNAL_DIFF",
    "GIT_DIFF_OPTS",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
)


def _warning(reason: str, base: str = "develop") -> str:
    return f"::warning::Layer 0 could not diff against origin/{base}: {reason}{_SUFFIX}\n"


# --- Real repositories ------------------------------------------------------


class _Repo:
    """A git working tree in tmp_path, driven by the git binary."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def git(self, *args: str) -> str:
        done = subprocess.run(["git", *args], cwd=self.path, capture_output=True, check=True)
        return done.stdout.decode()

    def write(self, name: str, content: str | bytes) -> None:
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_bytes(content.encode())

    def commit(self, message: str = "change") -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "--no-verify", "-m", message)

    def identify(self) -> None:
        self.git("config", "user.name", "Test Guard")
        self.git("config", "user.email", "test-guard@example.invalid")


@pytest.fixture
def git_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty global git config: the user's own config never reaches a test."""
    config = tmp_path / "gitconfig"
    config.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in _GIT_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    return config


@pytest.fixture
def make_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_config: Path
) -> Callable[[dict[str, str | bytes]], tuple[_Repo, _Repo]]:
    """Build an upstream repo on main with base_files and a clone on branch feature.

    The clone is the checkout: its origin is the upstream and the test runs inside it.
    """

    def build(base_files: dict[str, str | bytes]) -> tuple[_Repo, _Repo]:
        upstream = _Repo(tmp_path / "upstream")
        upstream.path.mkdir()
        upstream.git("init", "-q", "-b", "main")
        upstream.identify()
        for name, content in base_files.items():
            upstream.write(name, content)
        upstream.commit("base")
        checkout = _Repo(tmp_path / "checkout")
        subprocess.run(
            ["git", "clone", "-q", str(upstream.path), str(checkout.path)],
            capture_output=True,
            check=True,
        )
        checkout.identify()
        checkout.git("checkout", "-q", "-b", "feature")
        monkeypatch.chdir(checkout.path)
        return upstream, checkout

    return build


def _lines(count: int) -> str:
    return "".join(f"line{n}\n" for n in range(1, count + 1))


class TestLocalPatchesOnRealRepositories:
    def test_added_file_maps_every_line_by_its_path(self, make_pr):
        _, checkout = make_pr({"README": "readme\n"})
        checkout.write("src/pkg/new.py", "a = 1\nb = 2\nc = 3\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert list(local) == ["src/pkg/new.py"]
        assert added_lines(local["src/pkg/new.py"]) == {1, 2, 3}

    def test_changed_lines_are_numbered_as_the_new_file(self, make_pr):
        _, checkout = make_pr({"f.py": _lines(6)})
        checkout.write("f.py", "line1\nTWO\nline3\nFOUR\nline5\nline6\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert list(local) == ["f.py"]
        assert added_lines(local["f.py"]) == {2, 4}

    def test_each_changed_file_gets_its_own_entry(self, make_pr):
        _, checkout = make_pr({"a.py": _lines(3), "b.py": _lines(3), "c.py": _lines(3)})
        checkout.write("a.py", "line1\nA\nline3\n")
        checkout.write("c.py", "line1\nline2\nline3\nC1\nC2\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert {path: added_lines(patch) for path, patch in local.items()} == {
            "a.py": {2},
            "c.py": {4, 5},
        }

    def test_merge_commit_checkout_numbers_lines_as_the_merge_commit(self, make_pr):
        """The base branch moved above the PR's line: the number follows the merge commit."""
        upstream, checkout = make_pr({"f.py": _lines(5)})
        checkout.write("f.py", "line1\nline2\nCHANGED\nline4\nline5\n")
        checkout.commit("pr")
        upstream.write("f.py", "top1\ntop2\nline1\nline2\nline3\nline4\n")
        upstream.commit("base moves")
        checkout.git("fetch", "-q", "origin")
        checkout.git("checkout", "-q", "--detach", "origin/main")
        checkout.git("merge", "-q", "--no-ff", "--no-edit", "feature")

        local = local_patches("main")

        assert local is not None
        assert list(local) == ["f.py"]
        assert added_lines(local["f.py"]) == {5}

    def test_head_checkout_numbers_lines_as_the_head_from_the_merge_base(self, make_pr):
        """On the PR head the diff starts at the fork point, not at the moved base tip."""
        upstream, checkout = make_pr({"f.py": _lines(5)})
        checkout.write("f.py", "line1\nline2\nCHANGED\nline4\nline5\n")
        checkout.commit("pr")
        upstream.write("f.py", "top1\ntop2\nline1\nline2\nline3\nline4\n")
        upstream.commit("base moves")
        checkout.git("fetch", "-q", "origin")

        local = local_patches("main")

        assert local is not None
        assert list(local) == ["f.py"]
        assert added_lines(local["f.py"]) == {3}

    def test_renamed_file_with_an_edit_maps_only_the_edited_line_by_its_new_path(self, make_pr):
        _, checkout = make_pr({"old.py": _lines(10)})
        checkout.git("mv", "old.py", "new.py")
        checkout.write("new.py", _lines(10).replace("line4\n", "EDITED\n"))
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert list(local) == ["new.py"]
        assert added_lines(local["new.py"]) == {4}

    def test_pure_rename_has_no_entry(self, make_pr):
        _, checkout = make_pr({"old.py": _lines(10)})
        checkout.git("mv", "old.py", "new.py")
        checkout.commit()

        assert local_patches("main") == {}

    def test_binary_file_has_no_entry(self, make_pr):
        _, checkout = make_pr({"README": "readme\n"})
        checkout.write("blob.bin", b"\x00\x01\x02\x03binary\x00")
        checkout.commit()

        assert local_patches("main") == {}

    def test_deleted_file_has_no_entry(self, make_pr):
        _, checkout = make_pr({"gone.py": _lines(3), "README": "readme\n"})
        checkout.git("rm", "-q", "gone.py")
        checkout.commit()

        assert local_patches("main") == {}

    def test_mode_only_change_has_no_entry(self, make_pr):
        _, checkout = make_pr({"tool.py": _lines(3)})
        checkout.git("update-index", "--chmod=+x", "tool.py")
        checkout.git("commit", "-q", "--no-verify", "-m", "chmod")

        assert local_patches("main") == {}

    def test_empty_added_file_has_no_entry(self, make_pr):
        _, checkout = make_pr({"README": "readme\n"})
        checkout.write("empty.py", "")
        checkout.commit()

        assert local_patches("main") == {}

    def test_file_with_only_removed_lines_has_an_entry_without_added_lines(self, make_pr):
        _, checkout = make_pr({"f.py": _lines(3)})
        checkout.write("f.py", "line1\nline3\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert list(local) == ["f.py"]
        assert added_lines(local["f.py"]) == set()

    def test_branch_without_changes_gives_an_empty_dict(self, make_pr):
        make_pr({"f.py": _lines(3)})

        assert local_patches("main") == {}

    def test_added_line_starting_with_plus_plus_space_stays_a_hunk_line(self, make_pr):
        """`++ b/other.py` shows as `+++ b/other.py` inside the hunk: it is no file header."""
        _, checkout = make_pr({"f.py": "a\n"})
        checkout.write("f.py", "a\n++ b/other.py\nb\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert list(local) == ["f.py"]
        assert added_lines(local["f.py"]) == {2, 3}

    @pytest.mark.parametrize("separator", ["\r", "\x0c", "\x1c", "\x85", "\u2028"])
    def test_line_separators_inside_a_line_do_not_shift_the_numbers(self, make_pr, separator):
        """git ends a line at \\n only; any other separator stays inside the line."""
        _, checkout = make_pr({"f.py": "one\n"})
        checkout.write("f.py", f"x{separator} y\nz\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert added_lines(local["f.py"]) == {1, 2}

    def test_crlf_lines_keep_their_numbers(self, make_pr):
        _, checkout = make_pr({"f.py": "a\r\nb\r\n"})
        checkout.write("f.py", "a\r\nNEW\r\nb\r\nEND\r\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert added_lines(local["f.py"]) == {2, 4}

    @pytest.mark.parametrize(
        "name",
        [
            'quo"te.py',
            "back\\slash.py",
            "tab\there.py",
            "café.py",
            "with space.py",
            "space and\ttab.py",
        ],
        ids=["quote", "backslash", "tab", "non-ascii", "space", "space-and-tab"],
    )
    def test_unusual_path_is_the_key_as_written(self, make_pr, name):
        _, checkout = make_pr({"README": "readme\n"})
        checkout.write(f"dir/{name}", "x = 1\ny = 2\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert list(local) == [f"dir/{name}"]
        assert added_lines(local[f"dir/{name}"]) == {1, 2}

    def test_user_prefix_config_does_not_change_the_keys(self, make_pr, git_config):
        git_config.write_text("[diff]\n\tnoprefix = true\n\tmnemonicPrefix = true\n")
        _, checkout = make_pr({"f.py": _lines(3)})
        checkout.write("f.py", "line1\nNEW\nline3\n")
        checkout.write("g.py", "g = 1\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert {path: added_lines(patch) for path, patch in local.items()} == {
            "f.py": {2},
            "g.py": {1},
        }

    def test_user_color_external_diff_and_textconv_config_do_not_change_the_hunks(
        self, make_pr, git_config, tmp_path
    ):
        injector = tmp_path / "inject.sh"
        injector.write_text('#!/bin/sh\necho INJECTED\necho INJECTED\ncat "$1"\n')
        injector.chmod(0o755)
        git_config.write_text(
            "[color]\n\tui = always\n\tdiff = always\n"
            f"[diff]\n\texternal = {injector}\n"
            f'[diff "inject"]\n\ttextconv = {injector}\n'
        )
        _, checkout = make_pr({"f.py": _lines(3)})
        (checkout.path / ".git" / "info").mkdir(exist_ok=True)
        (checkout.path / ".git" / "info" / "attributes").write_text("*.py diff=inject\n")
        checkout.write("f.py", "line1\nNEW\nline3\n")
        checkout.commit()

        local = local_patches("main")

        assert local is not None
        assert list(local) == ["f.py"]
        assert added_lines(local["f.py"]) == {2}

    def test_success_prints_nothing(self, make_pr, capsys):
        _, checkout = make_pr({"f.py": _lines(3)})
        checkout.write("f.py", "line1\nNEW\nline3\n")
        checkout.commit()

        local_patches("main")

        assert capsys.readouterr().out == ""

    def test_missing_base_ref_returns_none(self, make_pr):
        make_pr({"f.py": _lines(3)})

        assert local_patches("nope") is None

    def test_missing_base_ref_warns_with_git_reason(self, make_pr, capsys):
        make_pr({"f.py": _lines(3)})

        local_patches("nope")

        out = capsys.readouterr().out
        prefix = "::warning::Layer 0 could not diff against origin/nope: "
        assert out.startswith(prefix)
        assert out.endswith(_SUFFIX + "\n")
        assert out.count("\n") == 1
        reason = out[len(prefix) : -len(_SUFFIX + "\n")]
        assert reason == "fatal: bad revision 'origin/nope...HEAD'"


# --- Patched subprocess.run ---------------------------------------------------


def _fake_run(stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0) -> Callable[..., Any]:
    """Stand-in for subprocess.run that hands back what the real one would.

    Bytes unless the caller asks for text; in text mode it decodes and translates
    newlines as subprocess does, so a text-mode caller sees what it really would.
    """

    def run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        text = any(kwargs.get(k) for k in ("text", "universal_newlines", "encoding", "errors"))

        def out(data: bytes) -> bytes | str:
            if not text:
                return data
            encoding = kwargs.get("encoding") or "utf-8"
            decoded = data.decode(encoding, kwargs.get("errors") or "strict")
            return decoded.replace("\r\n", "\n").replace("\r", "\n")

        return subprocess.CompletedProcess(cmd, returncode, out(stdout), out(stderr))

    return run


def _patched(stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0) -> Any:
    return patch("src.git_diff.subprocess.run", side_effect=_fake_run(stdout, stderr, returncode))


_X_SECTION = (
    b"diff --git a/x.py b/x.py\n"
    b"index 1111111..2222222 100644\n"
    b"--- a/x.py\n"
    b"+++ b/x.py\n"
    b"@@ -1 +1 @@\n"
    b"-a\n"
    b"+b\n"
)


class TestGitCall:
    def test_runs_git_diff_with_exact_arguments(self):
        with _patched() as run:
            local_patches("develop")

        run.assert_called_once()
        assert run.call_args.args[0] == [
            "git",
            "-c",
            "core.quotePath=false",
            "diff",
            "--unified=0",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--find-renames",
            "--diff-filter=AMR",
            "origin/develop...HEAD",
            "--",
        ]

    def test_captures_output(self):
        with _patched() as run:
            local_patches("develop")

        assert run.call_args.kwargs["capture_output"] is True

    def test_times_out_after_60_seconds(self):
        with _patched() as run:
            local_patches("develop")

        assert run.call_args.kwargs["timeout"] == 60

    def test_empty_base_ref_returns_none(self):
        with _patched(_X_SECTION):
            assert local_patches("") is None

    def test_empty_base_ref_runs_no_git(self):
        with _patched(_X_SECTION) as run:
            local_patches("")

        run.assert_not_called()

    def test_empty_base_ref_prints_nothing(self, capsys):
        with _patched(_X_SECTION):
            local_patches("")

        assert capsys.readouterr() == ("", "")


class TestFailures:
    def test_non_zero_exit_returns_none_even_with_output(self):
        with _patched(_X_SECTION, b"fatal: bad\n", returncode=1):
            assert local_patches("develop") is None

    def test_warning_names_the_last_non_empty_stderr_line(self, capsys):
        stderr = b"fatal: first problem\nfatal: middle problem\nfatal: last problem\n\n"
        with _patched(stderr=stderr, returncode=128):
            local_patches("develop")

        assert capsys.readouterr().out == _warning("fatal: last problem")

    def test_warning_names_the_base_ref(self, capsys):
        with _patched(stderr=b"fatal: bad revision\n", returncode=128):
            local_patches("release/2.x")

        assert capsys.readouterr().out == _warning("fatal: bad revision", base="release/2.x")

    def test_warning_encodes_a_percent_in_the_base_ref(self, capsys):
        # git allows "%" in a branch name; a workflow command would decode "%0A" in it.
        with _patched(stderr=b"fatal: bad revision\n", returncode=128):
            local_patches("fix/100%0A")

        assert capsys.readouterr().out == _warning("fatal: bad revision", base="fix/100%250A")

    @pytest.mark.parametrize("returncode", [1, 128])
    def test_warning_names_the_exit_code_when_stderr_is_empty(self, capsys, returncode):
        with _patched(returncode=returncode):
            local_patches("develop")

        assert capsys.readouterr().out == _warning(f"exit code {returncode}")

    def test_warning_names_the_exit_code_when_stderr_has_only_empty_lines(self, capsys):
        with _patched(stderr=b"\n\n", returncode=2):
            local_patches("develop")

        assert capsys.readouterr().out == _warning("exit code 2")

    def test_missing_git_returns_none(self):
        missing = FileNotFoundError(2, "No such file or directory", "git")
        with patch("src.git_diff.subprocess.run", side_effect=missing):
            assert local_patches("develop") is None

    def test_missing_git_warning_names_the_exception(self, capsys):
        missing = FileNotFoundError(2, "No such file or directory", "git")
        with patch("src.git_diff.subprocess.run", side_effect=missing):
            local_patches("develop")

        assert capsys.readouterr().out == _warning("[Errno 2] No such file or directory: 'git'")

    def test_git_that_cannot_run_warns_with_the_exception(self, capsys):
        denied = PermissionError(13, "Permission denied", "git")
        with patch("src.git_diff.subprocess.run", side_effect=denied):
            assert local_patches("develop") is None

        assert capsys.readouterr().out == _warning("[Errno 13] Permission denied: 'git'")

    def test_timeout_returns_none(self):
        expired = subprocess.TimeoutExpired(cmd="git diff", timeout=60)
        with patch("src.git_diff.subprocess.run", side_effect=expired):
            assert local_patches("develop") is None

    def test_timeout_warning_names_the_exception(self, capsys):
        expired = subprocess.TimeoutExpired(cmd="git diff", timeout=60)
        with patch("src.git_diff.subprocess.run", side_effect=expired):
            local_patches("develop")

        assert capsys.readouterr().out == _warning("Command 'git diff' timed out after 60 seconds")

    @pytest.mark.parametrize(
        ("text", "encoded"),
        [
            ("100% gone", "100%25 gone"),
            ("a\rb", "a%0Db"),
            ("a\nb", "a%0Ab"),
            ("a\r\nb", "a%0D%0Ab"),
            ("%0A", "%250A"),
        ],
        ids=["percent", "cr", "lf", "crlf", "percent-first"],
    )
    def test_exception_reason_is_encoded_as_workflow_command_data(self, capsys, text, encoded):
        with patch("src.git_diff.subprocess.run", side_effect=FileNotFoundError(text)):
            local_patches("develop")

        assert capsys.readouterr().out == _warning(encoded)

    def test_stderr_reason_is_encoded_as_workflow_command_data(self, capsys):
        with _patched(stderr=b"fatal: 100% wrong\n", returncode=128):
            local_patches("develop")

        assert capsys.readouterr().out == _warning("fatal: 100%25 wrong")

    def test_stderr_reason_with_invalid_utf8_shows_a_replacement_character(self, capsys):
        with _patched(stderr=b"fatal: bad \xff name\n", returncode=128):
            local_patches("develop")

        assert capsys.readouterr().out == _warning("fatal: bad \ufffd name")


class TestSplitting:
    def test_value_is_the_hunk_text_from_the_first_hunk_header(self):
        stdout = (
            b"diff --git a/x.py b/x.py\n"
            b"index 1111111..2222222 100644\n"
            b"--- a/x.py\n"
            b"+++ b/x.py\n"
            b"@@ -1 +1 @@\n"
            b"-a\n"
            b"+b\n"
            b"@@ -5,0 +6,2 @@ def f():\n"
            b"+c\n"
            b"+d\n"
            b"\\ No newline at end of file\n"
            b"diff --git a/y.py b/y.py\n"
            b"--- a/y.py\n"
            b"+++ b/y.py\n"
            b"@@ -0,0 +1 @@\n"
            b"+y\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert local["x.py"].rstrip("\n") == (
            "@@ -1 +1 @@\n-a\n+b\n@@ -5,0 +6,2 @@ def f():\n+c\n+d\n\\ No newline at end of file"
        )

    def test_several_files_each_get_their_own_hunks(self):
        stdout = (
            _X_SECTION
            + b"diff --git a/y.py b/y.py\n"
            b"new file mode 100644\n"
            b"index 0000000..3333333\n"
            b"--- /dev/null\n"
            b"+++ b/y.py\n"
            b"@@ -0,0 +1,3 @@\n"
            b"+1\n"
            b"+2\n"
            b"+3\n"
            b"diff --git a/z.py b/z.py\n"
            b"--- a/z.py\n"
            b"+++ b/z.py\n"
            b"@@ -7,0 +8 @@\n"
            b"+z\n"
            b"@@ -20 +21 @@\n"
            b"-q\n"
            b"+Q\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert {path: added_lines(patch) for path, patch in local.items()} == {
            "x.py": {1},
            "y.py": {1, 2, 3},
            "z.py": {8, 21},
        }

    def test_empty_output_gives_an_empty_dict(self):
        with _patched(b""):
            assert local_patches("develop") == {}

    def test_plus_plus_plus_inside_a_hunk_is_no_file_header(self):
        stdout = (
            b"diff --git a/x.py b/x.py\n"
            b"--- a/x.py\n"
            b"+++ b/x.py\n"
            b"@@ -0,0 +1,3 @@\n"
            b"+++ b/fake.py\n"
            b"+ok\n"
            b"+++ /dev/null\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["x.py"]
        assert added_lines(local["x.py"]) == {1, 2, 3}

    def test_deleted_file_with_dev_null_target_has_no_entry(self):
        stdout = (
            b"diff --git a/gone.py b/gone.py\n"
            b"deleted file mode 100644\n"
            b"index 1111111..0000000\n"
            b"--- a/gone.py\n"
            b"+++ /dev/null\n"
            b"@@ -1,2 +0,0 @@\n"
            b"-x\n"
            b"-y\n" + _X_SECTION
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["x.py"]
        assert added_lines(local["x.py"]) == {1}

    def test_binary_file_section_has_no_entry(self):
        stdout = (
            b"diff --git a/img.png b/img.png\n"
            b"new file mode 100644\n"
            b"index 0000000..4444444\n"
            b"Binary files /dev/null and b/img.png differ\n" + _X_SECTION
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["x.py"]

    def test_section_without_hunks_has_no_entry(self):
        stdout = (
            b"diff --git a/old.py b/new.py\n"
            b"similarity index 100%\n"
            b"rename from old.py\n"
            b"rename to new.py\n"
            b"diff --git a/tool.py b/tool.py\n"
            b"old mode 100644\n"
            b"new mode 100755\n" + _X_SECTION
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["x.py"]

    def test_header_after_the_hunks_of_a_previous_file_starts_a_new_file(self):
        """A section without hunks must not borrow the next file's hunks or path."""
        stdout = (
            _X_SECTION + b"diff --git a/img.png b/img.png\n"
            b"Binary files a/img.png and b/img.png differ\n"
            b"diff --git a/w.py b/w.py\n"
            b"--- a/w.py\n"
            b"+++ b/w.py\n"
            b"@@ -3,0 +4 @@\n"
            b"+w\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert {path: added_lines(patch) for path, patch in local.items()} == {
            "x.py": {1},
            "w.py": {4},
        }

    def test_crlf_content_keeps_the_line_numbers(self):
        stdout = (
            b"diff --git a/x.py b/x.py\n"
            b"--- a/x.py\n"
            b"+++ b/x.py\n"
            b"@@ -1 +1,2 @@\n"
            b"-a\r\n"
            b"+b\r\n"
            b"+c\r\n"
            b"@@ -9,0 +11 @@\n"
            b"+d\r\n"
            b"diff --git a/y.py b/y.py\n"
            b"--- a/y.py\n"
            b"+++ b/y.py\n"
            b"@@ -0,0 +1 @@\n"
            b"+y\r\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert {path: added_lines(patch) for path, patch in local.items()} == {
            "x.py": {1, 2, 11},
            "y.py": {1},
        }

    def test_bare_carriage_return_inside_a_line_does_not_split_it(self):
        stdout = (
            b"diff --git a/x.py b/x.py\n"
            b"--- a/x.py\n"
            b"+++ b/x.py\n"
            b"@@ -0,0 +1,2 @@\n"
            b"+a\r+b\n"
            b"+c\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert added_lines(local["x.py"]) == {1, 2}

    def test_path_with_a_space_drops_the_trailing_tab_git_adds(self):
        stdout = (
            b"diff --git a/my file.py b/my file.py\n"
            b"--- a/my file.py\t\n"
            b"+++ b/my file.py\t\n"
            b"@@ -0,0 +1 @@\n"
            b"+x\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["my file.py"]

    @pytest.mark.parametrize(
        ("quoted", "name"),
        [
            (b'\\"', '"'),
            (b"\\\\", "\\"),
            (b"\\t", "\t"),
            (b"\\n", "\n"),
            (b"\\r", "\r"),
            (b"\\a", "\a"),
            (b"\\b", "\b"),
            (b"\\f", "\f"),
            (b"\\v", "\v"),
            (b"\\001", "\x01"),
            (b"\\177", "\x7f"),
            (b"\\303\\251", "é"),
            (b"\\342\\202\\254", "€"),
            (b"\\377", "\udcff"),
        ],
        ids=[
            "quote",
            "backslash",
            "tab",
            "newline",
            "cr",
            "bell",
            "backspace",
            "formfeed",
            "vtab",
            "octal-control",
            "octal-del",
            "octal-utf8-2-bytes",
            "octal-utf8-3-bytes",
            "octal-invalid-utf8",
        ],
    )
    def test_quoted_path_is_unquoted(self, quoted, name):
        path = b"n" + quoted + b"e.py"
        stdout = (
            b'diff --git "a/' + path + b'" "b/' + path + b'"\n'
            b'--- "a/' + path + b'"\n'
            b'+++ "b/' + path + b'"\n'
            b"@@ -0,0 +1 @@\n"
            b"+x\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == [f"n{name}e.py"]
        assert added_lines(local[f"n{name}e.py"]) == {1}

    def test_quoted_path_with_a_space_drops_the_trailing_tab(self):
        stdout = (
            b'diff --git "a/sp a\\tb.py" "b/sp a\\tb.py"\n'
            b"--- /dev/null\n"
            b'+++ "b/sp a\\tb.py"\t\n'
            b"@@ -0,0 +1 @@\n"
            b"+x\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["sp a\tb.py"]

    def test_quoted_path_keeps_raw_non_utf8_bytes(self):
        stdout = (
            b'diff --git "a/t\\tb\xff.py" "b/t\\tb\xff.py"\n'
            b"--- /dev/null\n"
            b'+++ "b/t\\tb\xff.py"\n'
            b"@@ -0,0 +1 @@\n"
            b"+x\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["t\tb\udcff.py"]

    def test_raw_non_utf8_path_bytes_decode_with_surrogateescape(self):
        stdout = (
            b"diff --git a/bad\xff.py b/bad\xff.py\n"
            b"--- a/bad\xff.py\n"
            b"+++ b/bad\xff.py\n"
            b"@@ -0,0 +1 @@\n"
            b"+\xfe\n"
        )
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["bad\udcff.py"]
        assert added_lines(local["bad\udcff.py"]) == {1}

    def test_raw_utf8_path_decodes_as_utf8(self):
        stdout = (
            "diff --git a/café.py b/café.py\n"
            "--- a/café.py\n"
            "+++ b/café.py\n"
            "@@ -0,0 +1 @@\n"
            "+é\n"
        ).encode()
        with _patched(stdout):
            local = local_patches("develop")

        assert local is not None
        assert list(local) == ["café.py"]
