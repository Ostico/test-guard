"""Tests for scripts/mutation/infection.sh: a temporary git repository, fake tools on PATH.

Each test copies a small git repository (branch `main`, then a branch `feature` checked out),
changes it, and runs the script with `bash` in an environment built from scratch. The fake
`php`, `curl` and Infection binary are Python scripts that append one JSON line per call to a
log: their arguments, working directory, GIT_CONFIG_* variables and, for the engines, the files
of the repository when they started and what their own `git` reads for `diff.renames`.
"""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# ruff: noqa: S603

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the mutation scripts are bash")

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "mutation" / "infection.sh"

BASH = shutil.which("bash") or "/bin/bash"
REAL_GIT = shutil.which("git") or "/usr/bin/git"

VERSION = "0.35.15"
PHAR_NAME = f"infection-{VERSION}.phar"
PHAR_URL = f"https://github.com/infection/infection/releases/download/{VERSION}/infection.phar"
FAKE_PHAR = b"<?php // the bytes the fake curl downloads\n"
SHA_LINE = re.compile(r'^INFECTION_SHA256="[0-9a-f]{64}"$', re.MULTILINE)
FLAGS = ["--git-diff-lines", "--git-diff-base=main", "--only-covering-test-cases"]

CALCULATOR = """<?php

final class Calculator
{
    public function add(int $a, int $b): int
    {
        return $a + $b;
    }
}
"""
OTHER = """<?php

final class Other
{
}
"""
ADDED = "function double(int $a): int { return $a * 2; }\n"

_FAKE_BODY = """
import json, os, subprocess, sys

args = sys.argv[1:]
entry = {
    "tool": CONFIG["name"],
    "argv0": sys.argv[0],
    "argv": args,
    "cwd": os.getcwd(),
    "env": {
        k: v
        for k, v in os.environ.items()
        if k == "GIT_CONFIG_COUNT" or k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    },
}
if CONFIG["engine"]:
    files = []
    for top, dirs, names in os.walk("."):
        dirs[:] = [d for d in dirs if d != ".git"]
        files += [os.path.normpath(os.path.join(top, n)) for n in names]
    entry["files"] = sorted(files)
    done = subprocess.run(
        [CONFIG["git"], "config", "--get", "diff.renames"], capture_output=True, text=True
    )
    entry["diff_renames"] = done.stdout.strip()
if CONFIG["payload"] is not None and "-o" in args:
    with open(args[args.index("-o") + 1], "wb") as out:
        out.write(bytes.fromhex(CONFIG["payload"]))
with open(CONFIG["log"], "a", encoding="utf-8") as log:
    log.write(json.dumps(entry) + "\\n")
print(CONFIG["name"] + " ran")
sys.exit(CONFIG["exit"])
"""


def _git_env(home: Path) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test Guard",
        "GIT_AUTHOR_EMAIL": "test-guard@example.invalid",
        "GIT_COMMITTER_NAME": "Test Guard",
        "GIT_COMMITTER_EMAIL": "test-guard@example.invalid",
    }


def _git(repo: Path, home: Path, *args: str) -> str:
    done = subprocess.run(
        [REAL_GIT, *args], cwd=repo, env=_git_env(home), capture_output=True, text=True, check=True
    )
    return done.stdout


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="session")
def template_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`main` holds src/, lib/, tests/ and a README; `feature` starts at main and is checked out."""
    base = tmp_path_factory.mktemp("template")
    home = base / "home"
    home.mkdir()
    repo = base / "repo"
    repo.mkdir()
    _git(repo, home, "init", "-q", "-b", "main")
    for name, text in {
        "src/Calculator.php": CALCULATOR,
        "lib/Other.php": OTHER,
        "tests/CalculatorTest.php": "<?php\n",
        "README.md": "# demo\n",
    }.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, home, "add", "-A")
    _git(repo, home, "commit", "-q", "--no-verify", "-m", "base")
    _git(repo, home, "checkout", "-q", "-b", "feature")
    return repo


class Sandbox:
    """A copy of the template repository, a fake-tool bin directory and the call log."""

    def __init__(self, root: Path, template: Path) -> None:
        self.root = root
        self.repo = root / "repo"
        shutil.copytree(template, self.repo, symlinks=True)
        self.home = root / "home"
        self.home.mkdir()
        self.bin = root / "bin"
        self.bin.mkdir()
        self.log = root / "calls.jsonl"
        self.engine = root / "engine" / "infection"
        self.phar_dir = self.repo / "vendor" / "infection-phar"
        self.fake("php", engine=True)
        self.fake("curl", payload=FAKE_PHAR)
        self.fake(self.engine, engine=True)

    # --- the repository ------------------------------------------------------

    def git(self, *args: str) -> str:
        return _git(self.repo, self.home, *args)

    def write(self, name: str, text: str) -> None:
        target = self.repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def append(self, name: str, text: str = ADDED) -> None:
        with (self.repo / name).open("a") as handle:
            handle.write(text)

    def commit(self, message: str = "change") -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "--no-verify", "--allow-empty", "-m", message)

    # --- fake tools ------------------------------------------------------------

    def fake(
        self,
        target: str | Path,
        *,
        exit_code: int = 0,
        payload: bytes | None = None,
        engine: bool = False,
    ) -> Path:
        """Write a fake tool: `target` is a name in the bin directory or a full path."""
        path = self.bin / target if isinstance(target, str) else target
        path.parent.mkdir(parents=True, exist_ok=True)
        config = {
            "name": path.name,
            "log": str(self.log),
            "exit": exit_code,
            "payload": None if payload is None else payload.hex(),
            "engine": engine,
            "git": REAL_GIT,
        }
        path.write_text(f"#!{sys.executable} -I\nCONFIG = {config!r}\n{_FAKE_BODY}")
        path.chmod(0o755)
        return path

    def fake_git_version(self, version_line: str) -> None:
        """A `git` first on PATH that reports `version_line` and runs the real git otherwise."""
        path = self.bin / "git"
        path.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ] || [ "$1" = "version" ]; then\n'
            f"    echo '{version_line}'\n"
            "    exit 0\n"
            "fi\n"
            f'exec "{REAL_GIT}" "$@"\n'
        )
        path.chmod(0o755)

    def calls(self, tool: str | None = None) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        entries = [json.loads(line) for line in self.log.read_text().splitlines() if line]
        return [e for e in entries if tool is None or e["tool"] == tool]

    def engine_call(self, tool: str = "infection") -> dict[str, Any]:
        found = self.calls(tool)
        assert len(found) == 1, f"expected one {tool} call, got {found}"
        return found[0]

    # --- running the script ----------------------------------------------------

    def env(self, **overrides: str | None) -> dict[str, str]:
        env: dict[str, str | None] = {
            "PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
            "HOME": str(self.home),
            "GIT_CONFIG_NOSYSTEM": "1",
            "MUTATION_BASE": "main",
            "INFECTION_BIN": str(self.engine),
        }
        env.update(overrides)
        return {k: v for k, v in env.items() if v is not None}

    def run(
        self,
        *args: str,
        cwd: Path | None = None,
        script: Path = SCRIPT,
        **env: str | None,
    ) -> subprocess.CompletedProcess[str]:
        # Without this, bash's own failure on a missing file would pass the tests that
        # expect the script to stop.
        assert script.is_file(), f"{script} does not exist"
        return subprocess.run(
            [BASH, str(script), *args],
            cwd=cwd or self.repo,
            env=self.env(**env),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def script_with_sha(self, sha: str) -> Path:
        """A copy of the script, outside the repository, that pins `sha` as the PHAR's SHA-256."""
        text, count = SHA_LINE.subn(f'INFECTION_SHA256="{sha}"', SCRIPT.read_text())
        assert count == 1
        copy = self.root / "pinned" / "infection.sh"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(text)
        copy.chmod(0o755)
        return copy

    def run_phar(
        self, *args: str, sha: bytes = FAKE_PHAR, **env: str | None
    ) -> subprocess.CompletedProcess[str]:
        """Run without INFECTION_BIN, with a copy of the script that pins the SHA-256 of `sha`."""
        script = self.script_with_sha(_sha256(sha))
        return self.run(*args, script=script, INFECTION_BIN=None, **env)

    def phar_dir_entries(self) -> list[Path]:
        return list(self.phar_dir.iterdir()) if self.phar_dir.exists() else []

    def tools_without_hashers(self, *keep: str) -> str:
        """A PATH with the fakes and the tools the script needs, but only the hashers in `keep`."""
        tools = self.root / "tools"
        tools.mkdir()
        for name in ("git", "awk", "cut", "rm", "mkdir", "mktemp", "mv", *keep):
            found = shutil.which(name)
            assert found, f"{name} is not on PATH"
            (tools / name).symlink_to(found)
        return f"{self.bin}{os.pathsep}{tools}"

    def pwned(self) -> list[Path]:
        return list(self.root.rglob("PWNED"))


@pytest.fixture
def sb(tmp_path: Path, template_repo: Path) -> Sandbox:
    return Sandbox(tmp_path, template_repo)


def _same_path(cwd: str, path: str, expected: Path) -> bool:
    return (Path(cwd) / path).resolve() == expected.resolve()


# --- change scenarios ------------------------------------------------------------

Scenario = Callable[[Sandbox], None]


def _no_commit(sb: Sandbox) -> None:
    pass


def _delete_line(sb: Sandbox) -> None:
    sb.write("src/Calculator.php", CALCULATOR.replace("        return $a + $b;\n", ""))


def _committed_deletion(sb: Sandbox) -> None:
    _delete_line(sb)
    sb.commit()


def _deleted_file(sb: Sandbox) -> None:
    sb.git("rm", "-q", "src/Calculator.php")
    sb.commit()


def _python_file_under_src(sb: Sandbox) -> None:
    sb.write("src/tool.py", "VALUE = 1\n")
    sb.commit()


def _php_file_outside_src(sb: Sandbox) -> None:
    sb.append("lib/Other.php")
    sb.commit()


def _php_file_under_a_nested_src(sb: Sandbox) -> None:
    sb.write("other/src/Nested.php", "<?php\n" + ADDED)
    sb.commit()


def _backup_of_a_php_file(sb: Sandbox) -> None:
    sb.write("src/Calculator.php.bak", CALCULATOR + ADDED)
    sb.commit()


def _committed_line(sb: Sandbox) -> None:
    sb.append("src/Calculator.php")
    sb.commit()


def _uncommitted_line(sb: Sandbox) -> None:
    sb.append("src/Calculator.php")


def _staged_new_file(sb: Sandbox) -> None:
    sb.write("src/Fresh.php", "<?php\n" + ADDED)
    sb.git("add", "src/Fresh.php")


def _nested_file_under_src(sb: Sandbox) -> None:
    sb.write("src/Sub/Deep.php", "<?php\n" + ADDED)
    sb.commit()


def _modified_line(sb: Sandbox) -> None:
    sb.write("src/Calculator.php", CALCULATOR.replace("$a + $b", "$b + $a"))
    sb.commit()


def _line_of_plus_signs(sb: Sandbox) -> None:
    # The diff shows this line as "+++$i;", which looks like a file header.
    sb.append("src/Calculator.php", "++$i;\n")
    sb.commit()


def _moved_unchanged(sb: Sandbox) -> None:
    (sb.repo / "src" / "Math").mkdir()
    sb.git("mv", "src/Calculator.php", "src/Math/Calculator.php")
    sb.commit()


NOTHING_TO_MUTATE: list[Any] = [
    pytest.param(_no_commit, id="no-change"),
    pytest.param(_committed_deletion, id="deleted-line"),
    pytest.param(_delete_line, id="uncommitted-deleted-line"),
    pytest.param(_deleted_file, id="deleted-file"),
    pytest.param(_python_file_under_src, id="python-file-under-src"),
    pytest.param(_php_file_outside_src, id="php-file-outside-src"),
    pytest.param(_php_file_under_a_nested_src, id="php-file-under-other-src"),
    pytest.param(_backup_of_a_php_file, id="php-bak-file-under-src"),
]

SOMETHING_TO_MUTATE: list[Any] = [
    pytest.param(_committed_line, id="committed-line"),
    pytest.param(_uncommitted_line, id="uncommitted-line"),
    pytest.param(_staged_new_file, id="staged-new-file"),
    pytest.param(_nested_file_under_src, id="nested-file-under-src"),
    pytest.param(_modified_line, id="modified-line"),
    pytest.param(_line_of_plus_signs, id="line-starting-with-plus"),
]


# --- tests -------------------------------------------------------------------------


class TestScriptText:
    """Contract 1 and 2: the file itself."""

    def test_first_line_is_the_env_bash_shebang(self):
        assert SCRIPT.read_text().splitlines()[0] == "#!/usr/bin/env bash"

    def test_second_line_carries_the_script_version(self):
        assert (
            SCRIPT.read_text().splitlines()[1]
            == "# test-guard mutation script: infection.sh, version 1"
        )

    def test_script_is_executable(self):
        assert SCRIPT.stat().st_mode & stat.S_IXUSR

    def test_script_sets_strict_mode(self):
        assert re.search(r"^set -euo pipefail$", SCRIPT.read_text(), re.MULTILINE)

    def test_script_turns_rename_detection_off_in_its_diff(self):
        assert re.search(r"\$\(git diff --no-renames ", SCRIPT.read_text())

    def test_script_never_evaluates_text_as_code(self):
        assert re.search(r"\beval\b", SCRIPT.read_text()) is None

    def test_script_uses_no_bash4_array_reader(self):
        # macOS ships bash 3.2, which has neither builtin.
        assert re.search(r"\b(mapfile|readarray)\b", SCRIPT.read_text()) is None

    def test_script_pins_the_infection_version(self):
        assert re.search(r'^INFECTION_VERSION="0\.35\.15"$', SCRIPT.read_text(), re.MULTILINE)

    def test_script_pins_one_sha256_for_the_phar(self):
        assert len(SHA_LINE.findall(SCRIPT.read_text())) == 1


class TestNothingToMutate:
    """Contract 4 and 7: no PHP line added under the source directories."""

    @pytest.mark.parametrize("change", NOTHING_TO_MUTATE)
    def test_exits_zero_says_so_and_runs_or_downloads_nothing(self, sb: Sandbox, change: Scenario):
        change(sb)
        done = sb.run(INFECTION_BIN=None)
        lines = done.stdout.splitlines()
        assert (done.returncode, len(lines), sb.calls()) == (0, 1, [])
        assert "nothing to mutate" in lines[0]

    def test_writes_no_report(self, sb: Sandbox):
        done = sb.run()
        assert (done.returncode, (sb.repo / "infection.json").exists()) == (0, False)

    def test_deletes_a_committed_report(self, sb: Sandbox):
        sb.write("infection.json", '{"stale": true}\n')
        sb.commit()
        done = sb.run()
        assert (done.returncode, (sb.repo / "infection.json").exists()) == (0, False)

    def test_deletes_a_committed_report_when_the_base_is_missing(self, sb: Sandbox):
        # A push event has no GITHUB_BASE_REF; with continue-on-error, a stale report left
        # behind would reach Test-Guard as this run's.
        sb.write("infection.json", '{"stale": true}\n')
        sb.commit()
        done = sb.run(MUTATION_BASE=None)
        assert (done.returncode, (sb.repo / "infection.json").exists()) == (1, False)

    def test_a_line_removed_on_the_base_after_the_branch_point_is_not_added(self, sb: Sandbox):
        # Diffed against main's tip, the line main removed would read as added by the branch.
        sb.git("checkout", "-q", "main")
        _committed_deletion(sb)
        sb.git("checkout", "-q", "feature")
        done = sb.run()
        assert (done.returncode, sb.calls()) == (0, [])


class TestSomethingToMutate:
    """Contract 6, 7 and 9: a hunk adds a PHP line under the source directories."""

    @pytest.mark.parametrize("change", SOMETHING_TO_MUTATE)
    def test_runs_the_engine_once(self, sb: Sandbox, change: Scenario):
        change(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert ("nothing to mutate" in done.stdout, len(sb.calls("infection"))) == (False, 1)

    def test_a_moved_file_without_edits_is_mutated(self, sb: Sandbox):
        # With rename detection off, the moved file is a new file: all its lines are added.
        _moved_unchanged(sb)
        sb.run()
        assert len(sb.calls("infection")) == 1

    def test_a_base_with_unrelated_history_is_diffed_directly(self, sb: Sandbox):
        sb.git("checkout", "-q", "--orphan", "unrelated")
        sb.git("rm", "-rqf", ".")
        sb.write("README.md", "# elsewhere\n")
        sb.commit("unrelated")
        sb.git("checkout", "-q", "feature")
        done = sb.run(MUTATION_BASE="unrelated")
        assert done.returncode == 0, done.stderr
        assert "--git-diff-base=unrelated" in sb.engine_call()["argv"]

    def test_deletes_the_old_report_before_the_engine_starts(self, sb: Sandbox):
        sb.write("infection.json", '{"stale": true}\n')
        sb.commit()
        _committed_line(sb)
        sb.run()
        assert "infection.json" not in sb.engine_call()["files"]


class TestBase:
    """Contract 3, 6 and 8: where the diff starts."""

    def test_without_any_base_the_script_stops(self, sb: Sandbox):
        _committed_line(sb)
        assert sb.run(MUTATION_BASE=None).returncode != 0

    def test_without_any_base_the_error_names_mutation_base(self, sb: Sandbox):
        _committed_line(sb)
        assert "MUTATION_BASE" in sb.run(MUTATION_BASE=None).stderr

    def test_without_any_base_the_engine_does_not_start(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(MUTATION_BASE=None)
        assert sb.calls() == []

    def test_without_any_base_nothing_to_mutate_is_still_an_error(self, sb: Sandbox):
        assert sb.run(MUTATION_BASE=None).returncode != 0

    def test_an_empty_github_base_ref_is_not_a_base(self, sb: Sandbox):
        # Push events set GITHUB_BASE_REF to an empty string.
        _committed_line(sb)
        done = sb.run(MUTATION_BASE=None, GITHUB_BASE_REF="")
        assert (done.returncode != 0, sb.calls()) == (True, [])

    def test_github_base_ref_names_the_origin_branch(self, sb: Sandbox):
        sb.git("update-ref", "refs/remotes/origin/main", "main")
        _committed_line(sb)
        done = sb.run(MUTATION_BASE=None, GITHUB_BASE_REF="main")
        assert done.returncode == 0, done.stderr
        assert "--git-diff-base=origin/main" in sb.engine_call()["argv"]

    def test_mutation_base_wins_over_github_base_ref(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(GITHUB_BASE_REF="no-such-branch")
        assert "--git-diff-base=main" in sb.engine_call()["argv"]

    def test_engine_gets_the_base_as_given_not_the_merge_base(self, sb: Sandbox):
        sb.git("checkout", "-q", "main")
        sb.append("README.md", "more\n")
        sb.commit("main moves on")
        sb.git("checkout", "-q", "feature")
        _committed_line(sb)
        sb.run()
        assert "--git-diff-base=main" in sb.engine_call()["argv"]

    def test_a_commit_sha_base_is_passed_unchanged(self, sb: Sandbox):
        sha = sb.git("rev-parse", "main").strip()
        _committed_line(sb)
        sb.run(MUTATION_BASE=sha)
        assert f"--git-diff-base={sha}" in sb.engine_call()["argv"]

    def test_an_unknown_base_stops_the_script(self, sb: Sandbox):
        _committed_line(sb)
        assert sb.run(MUTATION_BASE="no-such-ref").returncode != 0

    def test_an_unknown_base_does_not_start_the_engine(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(MUTATION_BASE="no-such-ref")
        assert sb.calls() == []

    def test_an_unknown_base_never_reads_as_nothing_to_mutate(self, sb: Sandbox):
        done = sb.run(MUTATION_BASE="no-such-ref")
        assert (done.returncode != 0, "nothing to mutate" in done.stdout) == (True, False)


class TestGitVersion:
    """Contract 5: GIT_CONFIG_COUNT needs git 2.31."""

    @pytest.mark.parametrize(
        "version", ["git version 2.30.9", "git version 2.9.5", "git version 1.99.0"]
    )
    def test_older_git_stops_the_script(self, sb: Sandbox, version: str):
        sb.fake_git_version(version)
        _committed_line(sb)
        assert sb.run().returncode != 0

    def test_older_git_error_names_the_required_version(self, sb: Sandbox):
        sb.fake_git_version("git version 2.30.9")
        _committed_line(sb)
        assert "2.31" in sb.run().stderr

    def test_older_git_does_not_start_the_engine(self, sb: Sandbox):
        sb.fake_git_version("git version 2.30.9")
        _committed_line(sb)
        sb.run()
        assert sb.calls() == []

    def test_older_git_with_nothing_to_mutate_is_still_an_error(self, sb: Sandbox):
        sb.fake_git_version("git version 2.30.9")
        assert sb.run().returncode != 0

    @pytest.mark.parametrize(
        "version",
        [
            "git version 2.31.0",
            "git version 2.100.0",
            "git version 3.0.0",
            "git version 2.39.3 (Apple Git-146)",
            "git version 2.45.1.windows.1",
        ],
    )
    def test_git_2_31_or_later_runs_the_engine(self, sb: Sandbox, version: str):
        sb.fake_git_version(version)
        _committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert len(sb.calls("infection")) == 1


class TestEngineCommand:
    """Contract 8: the engine's arguments, working directory and exit code."""

    def test_infection_bin_gets_the_fixed_flags(self, sb: Sandbox):
        _committed_line(sb)
        sb.run()
        assert sb.engine_call()["argv"] == FLAGS

    def test_infection_bin_is_run_as_given(self, sb: Sandbox):
        _committed_line(sb)
        sb.run()
        assert sb.engine_call()["argv0"] == str(sb.engine)

    def test_user_arguments_follow_the_fixed_flags_unchanged(self, sb: Sandbox):
        _committed_line(sb)
        user = ["--threads=4", "--filter=src/A B.php", "a;b", "$(touch PWNED)", "`id`", "*"]
        sb.run(*user)
        assert sb.engine_call()["argv"] == FLAGS + user

    def test_user_arguments_run_no_shell_code(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run("$(touch PWNED)", "`touch PWNED`", "; touch PWNED")
        assert (done.returncode, sb.pwned()) == (0, [])

    def test_infection_bin_path_with_a_space(self, sb: Sandbox):
        engine = sb.fake(sb.root / "my tools" / "infection", engine=True)
        _committed_line(sb)
        sb.run(INFECTION_BIN=str(engine))
        assert sb.engine_call()["argv0"] == str(engine)

    def test_relative_infection_bin_is_found_from_the_repository_root(self, sb: Sandbox):
        sb.fake(sb.repo / "vendor" / "bin" / "infection", engine=True)
        _committed_line(sb)
        done = sb.run(cwd=sb.repo / "src", INFECTION_BIN="vendor/bin/infection")
        assert done.returncode == 0, done.stderr
        assert len(sb.calls("infection")) == 1

    def test_engine_runs_in_the_repository_root(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(cwd=sb.repo / "src")
        assert _same_path(sb.engine_call()["cwd"], ".", sb.repo)

    @pytest.mark.parametrize("code", [0, 1, 3])
    def test_script_exits_with_the_engine_exit_code(self, sb: Sandbox, code: int):
        sb.fake(sb.engine, engine=True, exit_code=code)
        _committed_line(sb)
        assert sb.run().returncode == code

    def test_engine_output_reaches_stdout(self, sb: Sandbox):
        _committed_line(sb)
        assert "infection ran" in sb.run().stdout

    def test_infection_bin_skips_php_and_the_download(self, sb: Sandbox):
        _committed_line(sb)
        sb.run()
        assert ([c["tool"] for c in sb.calls()], sb.phar_dir.exists()) == (["infection"], False)


class TestEngineGitConfig:
    """Contract 8: rename detection off for the git commands the engine runs."""

    def test_sets_one_config_entry_when_none_is_set(self, sb: Sandbox):
        _committed_line(sb)
        sb.run()
        assert sb.engine_call()["env"] == {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "diff.renames",
            "GIT_CONFIG_VALUE_0": "false",
        }

    def test_appends_after_entries_the_user_set(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.foo", GIT_CONFIG_VALUE_0="bar")
        assert sb.engine_call()["env"] == {
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": "core.foo",
            "GIT_CONFIG_VALUE_0": "bar",
            "GIT_CONFIG_KEY_1": "diff.renames",
            "GIT_CONFIG_VALUE_1": "false",
        }

    def test_appends_at_the_index_the_user_count_names(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(
            GIT_CONFIG_COUNT="2",
            GIT_CONFIG_KEY_0="core.foo",
            GIT_CONFIG_VALUE_0="bar",
            GIT_CONFIG_KEY_1="core.baz",
            GIT_CONFIG_VALUE_1="qux",
        )
        env = sb.engine_call()["env"]
        assert (env["GIT_CONFIG_COUNT"], env["GIT_CONFIG_KEY_2"], env["GIT_CONFIG_VALUE_2"]) == (
            "3",
            "diff.renames",
            "false",
        )

    def test_engine_git_reads_renames_off(self, sb: Sandbox):
        _committed_line(sb)
        sb.run()
        assert sb.engine_call()["diff_renames"] == "false"

    def test_engine_git_reads_renames_off_over_a_user_entry_turning_them_on(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="diff.renames", GIT_CONFIG_VALUE_0="true")
        assert sb.engine_call()["diff_renames"] == "false"


class TestPhar:
    """Contract 8 and 10: without INFECTION_BIN, a pinned PHAR checked by SHA-256 runs."""

    def test_download_uses_the_pinned_release_url(self, sb: Sandbox):
        _committed_line(sb)
        sb.run_phar()
        args = sb.calls("curl")[0]["argv"]
        assert (args[:2], args[3:]) == (["-fsSL", "-o"], [PHAR_URL])

    def test_download_goes_to_a_file_in_the_phar_dir(self, sb: Sandbox):
        _committed_line(sb)
        sb.run_phar()
        call = sb.calls("curl")[0]
        assert (Path(call["cwd"]) / call["argv"][2]).resolve().parent == sb.phar_dir.resolve()

    def test_a_matching_download_is_kept_under_the_versioned_name(self, sb: Sandbox):
        _committed_line(sb)
        sb.run_phar()
        assert [p.name for p in sb.phar_dir.iterdir()] == [PHAR_NAME]
        assert (sb.phar_dir / PHAR_NAME).read_bytes() == FAKE_PHAR

    def test_a_matching_download_is_run_with_php(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run_phar()
        assert done.returncode == 0, done.stderr
        call = sb.engine_call("php")
        assert _same_path(call["cwd"], call["argv"][0], sb.phar_dir / PHAR_NAME)
        assert call["argv"][1:] == FLAGS

    def test_php_gets_user_arguments_unchanged(self, sb: Sandbox):
        _committed_line(sb)
        user = ["--threads=4", "--filter=src/A B.php", "a;b"]
        sb.run_phar(*user)
        assert sb.engine_call("php")["argv"][1:] == FLAGS + user

    @pytest.mark.parametrize("code", [0, 2])
    def test_script_exits_with_the_php_exit_code(self, sb: Sandbox, code: int):
        sb.fake("php", engine=True, exit_code=code)
        _committed_line(sb)
        done = sb.run_phar()
        assert done.returncode == code

    def test_a_download_whose_sha_does_not_match_stops_the_script(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run(INFECTION_BIN=None)
        assert done.returncode != 0
        assert "SHA-256" in done.stderr

    def test_a_download_whose_sha_does_not_match_is_not_run(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(INFECTION_BIN=None)
        assert (len(sb.calls("curl")), sb.calls("php")) == (1, [])

    def test_a_download_whose_sha_does_not_match_is_deleted(self, sb: Sandbox):
        _committed_line(sb)
        sb.run(INFECTION_BIN=None)
        assert sb.phar_dir_entries() == []

    def test_a_cached_phar_with_the_pinned_sha_is_not_downloaded_again(self, sb: Sandbox):
        sb.phar_dir.mkdir(parents=True)
        (sb.phar_dir / PHAR_NAME).write_bytes(b"cached phar\n")
        _committed_line(sb)
        done = sb.run_phar(sha=b"cached phar\n")
        assert done.returncode == 0, done.stderr
        assert ([c["tool"] for c in sb.calls()], sb.calls("php")[0]["argv"][1:]) == (
            ["php"],
            FLAGS,
        )

    def test_a_cached_phar_with_another_sha_is_downloaded_again(self, sb: Sandbox):
        sb.phar_dir.mkdir(parents=True)
        (sb.phar_dir / PHAR_NAME).write_bytes(b"tampered\n")
        _committed_line(sb)
        done = sb.run_phar()
        assert done.returncode == 0, done.stderr
        assert (len(sb.calls("curl")), (sb.phar_dir / PHAR_NAME).read_bytes()) == (1, FAKE_PHAR)

    def test_a_cached_phar_with_another_sha_is_deleted_when_the_download_fails_too(
        self, sb: Sandbox
    ):
        sb.phar_dir.mkdir(parents=True)
        (sb.phar_dir / PHAR_NAME).write_bytes(b"tampered\n")
        _committed_line(sb)
        done = sb.run(INFECTION_BIN=None)
        assert (done.returncode, sb.phar_dir_entries(), sb.calls("php")) == (1, [], [])

    @pytest.mark.parametrize("hasher", ["sha256sum", "shasum"])
    def test_either_hasher_checks_the_phar(self, sb: Sandbox, hasher: str):
        if shutil.which(hasher) is None:
            pytest.skip(f"{hasher} is not installed")
        _committed_line(sb)
        done = sb.run_phar(PATH=sb.tools_without_hashers(hasher))
        assert done.returncode == 0, done.stderr
        assert len(sb.calls("php")) == 1

    def test_without_a_hasher_the_script_stops_before_the_download(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run_phar(PATH=sb.tools_without_hashers())
        assert (done.returncode, sb.calls()) == (1, [])
        assert "sha256sum or shasum is needed" in done.stderr

    def test_a_failed_download_stops_before_php(self, sb: Sandbox):
        sb.fake("curl", exit_code=22)
        _committed_line(sb)
        done = sb.run_phar()
        assert (done.returncode != 0, sb.calls("php")) == (True, [])

    def test_a_failed_download_leaves_no_file_in_the_phar_dir(self, sb: Sandbox):
        sb.fake("curl", exit_code=22)
        _committed_line(sb)
        sb.run_phar()
        assert sb.phar_dir_entries() == []

    def test_infection_phar_dir_sets_where_the_phar_is_kept(self, sb: Sandbox):
        phar_dir = sb.root / "phar cache"
        _committed_line(sb)
        done = sb.run_phar(INFECTION_PHAR_DIR=str(phar_dir))
        assert done.returncode == 0, done.stderr
        assert ((phar_dir / PHAR_NAME).read_bytes(), sb.phar_dir.exists()) == (FAKE_PHAR, False)

    def test_default_phar_dir_is_under_the_repository_root_from_a_subdirectory(self, sb: Sandbox):
        _committed_line(sb)
        sb.run_phar(cwd=sb.repo / "src")
        assert (sb.phar_dir / PHAR_NAME).read_bytes() == FAKE_PHAR


class TestReport:
    """Contract 3 and 4: MUTATION_REPORT is deleted, relative to the repository root."""

    def test_a_custom_report_path_is_deleted(self, sb: Sandbox):
        sb.write("build/logs/mutation.json", "{}\n")
        sb.write("infection.json", "{}\n")
        sb.run(MUTATION_REPORT="build/logs/mutation.json")
        assert (
            (sb.repo / "build/logs/mutation.json").exists(),
            (sb.repo / "infection.json").exists(),
        ) == (False, True)

    def test_the_report_path_is_relative_to_the_repository_root(self, sb: Sandbox):
        sb.write("infection.json", "{}\n")
        sb.write("src/infection.json", "{}\n")
        sb.run(cwd=sb.repo / "src")
        assert (
            (sb.repo / "infection.json").exists(),
            (sb.repo / "src/infection.json").exists(),
        ) == (False, True)

    def test_a_missing_report_is_not_an_error(self, sb: Sandbox):
        assert sb.run(MUTATION_REPORT="no/such/report.json").returncode == 0


class TestShellSafety:
    """Contract 3 and 11: values from the environment are text, never shell code."""

    @pytest.mark.parametrize("path", ["src/Calculator.php", "lib/Other.php"])
    def test_every_source_directory_is_diffed(self, sb: Sandbox, path: str):
        sb.append(path)
        sb.commit()
        sb.run(MUTATION_SOURCE="src lib")
        assert len(sb.calls("infection")) == 1

    def test_source_directories_split_on_any_run_of_spaces(self, sb: Sandbox):
        _php_file_outside_src(sb)
        sb.run(MUTATION_SOURCE="  src   lib ")
        assert len(sb.calls("infection")) == 1

    @pytest.mark.parametrize("source", ["src\nlib", "src\tlib", "\nsrc\n\nlib\n"])
    def test_source_directories_split_on_newlines_and_tabs(self, sb: Sandbox, source: str):
        # A YAML block scalar gives one directory per line.
        _php_file_outside_src(sb)
        sb.run(MUTATION_SOURCE=source)
        assert len(sb.calls("infection")) == 1

    def test_a_source_list_of_only_spaces_is_refused(self, sb: Sandbox):
        # Bash 3.2 would also stop on the empty array, as an unbound variable; the
        # message is what tells the user which setting is wrong.
        _committed_line(sb)
        done = sb.run(MUTATION_SOURCE="   ")
        assert (done.returncode, sb.calls()) == (1, [])
        assert "MUTATION_SOURCE names no directory" in done.stderr

    def test_a_source_directory_list_without_src_ignores_src(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run(MUTATION_SOURCE="lib")
        assert (done.returncode, sb.calls()) == (0, [])

    @pytest.mark.parametrize(
        "source", ["src $(touch PWNED)", "src `touch PWNED`", "src ;touch PWNED"]
    )
    def test_shell_code_in_the_source_list_is_not_run(self, sb: Sandbox, source: str):
        _committed_line(sb)
        done = sb.run(MUTATION_SOURCE=source)
        assert (done.returncode, sb.pwned()) == (0, [])
        assert len(sb.calls("infection")) == 1

    def test_a_glob_in_the_source_list_is_not_expanded_by_the_shell(self, sb: Sandbox):
        # Expanded by the shell, `*` lists the visible top-level entries and misses
        # .hidden; kept as text, git's pathspec `*/*.php` matches .hidden/Foo.php.
        sb.write(".hidden/Foo.php", "<?php\n" + ADDED)
        sb.commit()
        sb.run(MUTATION_SOURCE="*")
        assert len(sb.calls("infection")) == 1

    @pytest.mark.parametrize(
        "value", ["$(touch PWNED)", "`touch PWNED`", "main; touch PWNED", "main && touch PWNED"]
    )
    def test_shell_code_in_mutation_base_is_not_run(self, sb: Sandbox, value: str):
        _committed_line(sb)
        done = sb.run(MUTATION_BASE=value)
        assert (done.returncode != 0, sb.pwned(), sb.calls()) == (True, [], [])

    def test_a_base_that_reads_as_a_git_option_is_refused(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run(MUTATION_BASE="--output=written-by-git")
        assert (done.returncode, sb.calls()) == (1, [])
        assert "MUTATION_BASE" in done.stderr
        assert not (sb.repo / "written-by-git").exists()

    def test_shell_code_in_github_base_ref_is_not_run(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run(MUTATION_BASE=None, GITHUB_BASE_REF="$(touch PWNED)")
        assert (done.returncode != 0, sb.pwned(), sb.calls()) == (True, [], [])

    @pytest.mark.parametrize("change", [_no_commit, _committed_line], ids=["nothing", "engine"])
    def test_a_report_name_with_a_space_deletes_only_that_file(self, sb: Sandbox, change: Scenario):
        for name in ("my report.json", "my", "report.json"):
            sb.write(name, "{}\n")
        change(sb)
        sb.run(MUTATION_REPORT="my report.json")
        assert [(sb.repo / n).exists() for n in ("my report.json", "my", "report.json")] == [
            False,
            True,
            True,
        ]

    def test_a_glob_in_the_report_name_deletes_nothing_else(self, sb: Sandbox):
        sb.write("a.json", "{}\n")
        sb.write("b.json", "{}\n")
        done = sb.run(MUTATION_REPORT="*.json")
        assert (done.returncode, (sb.repo / "a.json").exists(), (sb.repo / "b.json").exists()) == (
            0,
            True,
            True,
        )

    def test_shell_code_in_the_report_name_is_not_run(self, sb: Sandbox):
        done = sb.run(MUTATION_REPORT="$(touch PWNED)")
        assert (done.returncode, sb.pwned()) == (0, [])

    def test_shell_code_in_the_phar_dir_is_not_run(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run_phar(INFECTION_PHAR_DIR="cache/$(touch PWNED)")
        assert (done.returncode, sb.pwned()) == (0, [])


class TestLocation:
    """Contract 1: the repository is the one around the working directory."""

    def test_runs_from_a_subdirectory_of_the_repository(self, sb: Sandbox):
        _committed_line(sb)
        done = sb.run(cwd=sb.repo / "src")
        assert done.returncode == 0, done.stderr
        assert len(sb.calls("infection")) == 1

    def test_a_copy_outside_any_repository_works_on_the_working_directory(self, sb: Sandbox):
        copy = sb.root / "elsewhere" / "infection.sh"
        copy.parent.mkdir()
        shutil.copy2(SCRIPT, copy)
        _committed_line(sb)
        done = sb.run(script=copy)
        assert done.returncode == 0, done.stderr
        assert _same_path(sb.engine_call()["cwd"], ".", sb.repo)

    def test_outside_a_git_repository_the_script_stops(self, sb: Sandbox):
        outside = sb.root / "not-a-repo"
        outside.mkdir()
        done = sb.run(cwd=outside, GIT_CEILING_DIRECTORIES=str(sb.root))
        assert (done.returncode != 0, sb.calls()) == (True, [])
