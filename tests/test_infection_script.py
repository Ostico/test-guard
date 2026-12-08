"""Tests of scripts/mutation/infection.sh only: the PHAR, git's version, the engine command.

The shared contract runs in tests/test_mutation_scripts.py; the harness is in
tests/mutation_script_harness.py. Here the fake `php`, `curl` and Infection binary also record
what their own `git` reads for `diff.renames`.
"""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import re
import shutil
import sys
from pathlib import Path

import pytest

from tests.mutation_script_harness import (
    FAKE_PHAR,
    FLAGS,
    INFECTION,
    PHAR_NAME,
    PHAR_URL,
    SHA_LINE,
    Sandbox,
    ScriptSpec,
    committed_line,
    same_path,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the mutation scripts are bash")

SCRIPT = INFECTION.script


@pytest.fixture
def spec() -> ScriptSpec:
    return INFECTION


class TestInfectionScriptText:
    """Contract 10: the pinned release."""

    def test_script_pins_the_infection_version(self):
        assert re.search(r'^INFECTION_VERSION="0\.35\.15"$', SCRIPT.read_text(), re.MULTILINE)

    def test_script_pins_one_sha256_for_the_phar(self):
        assert len(SHA_LINE.findall(SCRIPT.read_text())) == 1


class TestInfectionBase:
    """Contract 3 and 8: the base Infection gets."""

    def test_github_base_ref_names_the_origin_branch(self, sb: Sandbox):
        sb.git("update-ref", "refs/remotes/origin/main", "main")
        committed_line(sb)
        done = sb.run(MUTATION_BASE=None, GITHUB_BASE_REF="main")
        assert done.returncode == 0, done.stderr
        assert "--git-diff-base=origin/main" in sb.engine_call()["argv"]

    def test_mutation_base_wins_over_github_base_ref(self, sb: Sandbox):
        committed_line(sb)
        sb.run(GITHUB_BASE_REF="no-such-branch")
        assert "--git-diff-base=main" in sb.engine_call()["argv"]

    def test_engine_gets_the_base_as_given_not_the_merge_base(self, sb: Sandbox):
        sb.git("checkout", "-q", "main")
        sb.append("README.md", "more\n")
        sb.commit("main moves on")
        sb.git("checkout", "-q", "feature")
        committed_line(sb)
        sb.run()
        assert "--git-diff-base=main" in sb.engine_call()["argv"]

    def test_a_commit_sha_base_is_passed_unchanged(self, sb: Sandbox):
        sha = sb.git("rev-parse", "main").strip()
        committed_line(sb)
        sb.run(MUTATION_BASE=sha)
        assert f"--git-diff-base={sha}" in sb.engine_call()["argv"]

    def test_a_base_with_unrelated_history_is_passed_unchanged(self, sb: Sandbox):
        sb.git("checkout", "-q", "--orphan", "unrelated")
        sb.git("rm", "-rqf", ".")
        sb.write("README.md", "# elsewhere\n")
        sb.commit("unrelated")
        sb.git("checkout", "-q", "feature")
        done = sb.run(MUTATION_BASE="unrelated")
        assert done.returncode == 0, done.stderr
        assert "--git-diff-base=unrelated" in sb.engine_call()["argv"]


class TestGitVersion:
    """Contract 5: GIT_CONFIG_COUNT needs git 2.31."""

    @pytest.mark.parametrize(
        "version", ["git version 2.30.9", "git version 2.9.5", "git version 1.99.0"]
    )
    def test_older_git_stops_the_script(self, sb: Sandbox, version: str):
        sb.fake_git_version(version)
        committed_line(sb)
        assert sb.run().returncode != 0

    def test_older_git_error_names_the_required_version(self, sb: Sandbox):
        sb.fake_git_version("git version 2.30.9")
        committed_line(sb)
        assert "2.31" in sb.run().stderr

    def test_older_git_does_not_start_the_engine(self, sb: Sandbox):
        sb.fake_git_version("git version 2.30.9")
        committed_line(sb)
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
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert len(sb.calls("infection")) == 1


class TestEngineCommand:
    """Contract 8: the engine's arguments, working directory and exit code."""

    def test_infection_bin_gets_the_fixed_flags(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert sb.engine_call()["argv"] == FLAGS

    def test_infection_bin_is_run_as_given(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert sb.engine_call()["argv0"] == str(sb.engine)

    def test_user_arguments_follow_the_fixed_flags_unchanged(self, sb: Sandbox):
        committed_line(sb)
        user = ["--threads=4", "--filter=src/A B.php", "a;b", "$(touch PWNED)", "`id`", "*"]
        sb.run(*user)
        assert sb.engine_call()["argv"] == FLAGS + user

    def test_user_arguments_run_no_shell_code(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run("$(touch PWNED)", "`touch PWNED`", "; touch PWNED")
        assert (done.returncode, sb.pwned()) == (0, [])

    def test_infection_bin_path_with_a_space(self, sb: Sandbox):
        engine = sb.fake(sb.root / "my tools" / "infection", engine=True)
        committed_line(sb)
        sb.run(INFECTION_BIN=str(engine))
        assert sb.engine_call()["argv0"] == str(engine)

    def test_relative_infection_bin_is_found_from_the_repository_root(self, sb: Sandbox):
        sb.fake(sb.repo / "vendor" / "bin" / "infection", engine=True)
        committed_line(sb)
        done = sb.run(cwd=sb.repo / "src", INFECTION_BIN="vendor/bin/infection")
        assert done.returncode == 0, done.stderr
        assert len(sb.calls("infection")) == 1

    def test_engine_runs_in_the_repository_root(self, sb: Sandbox):
        committed_line(sb)
        sb.run(cwd=sb.repo / "src")
        assert same_path(sb.engine_call()["cwd"], ".", sb.repo)

    @pytest.mark.parametrize("code", [0, 1, 3])
    def test_script_exits_with_the_engine_exit_code(self, sb: Sandbox, code: int):
        sb.fake(sb.engine, engine=True, exit_code=code)
        committed_line(sb)
        assert sb.run().returncode == code

    def test_engine_output_reaches_stdout(self, sb: Sandbox):
        committed_line(sb)
        assert "infection ran" in sb.run().stdout

    def test_infection_bin_skips_php_and_the_download(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert ([c["tool"] for c in sb.calls()], sb.phar_dir.exists()) == (["infection"], False)


class TestEngineGitConfig:
    """Contract 8: rename detection off for the git commands the engine runs."""

    def test_sets_one_config_entry_when_none_is_set(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert sb.engine_call()["env"] == {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "diff.renames",
            "GIT_CONFIG_VALUE_0": "false",
        }

    def test_appends_after_entries_the_user_set(self, sb: Sandbox):
        committed_line(sb)
        sb.run(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.foo", GIT_CONFIG_VALUE_0="bar")
        assert sb.engine_call()["env"] == {
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": "core.foo",
            "GIT_CONFIG_VALUE_0": "bar",
            "GIT_CONFIG_KEY_1": "diff.renames",
            "GIT_CONFIG_VALUE_1": "false",
        }

    def test_appends_at_the_index_the_user_count_names(self, sb: Sandbox):
        committed_line(sb)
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
        committed_line(sb)
        sb.run()
        assert sb.engine_call()["diff_renames"] == "false"

    def test_engine_git_reads_renames_off_over_a_user_entry_turning_them_on(self, sb: Sandbox):
        committed_line(sb)
        sb.run(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="diff.renames", GIT_CONFIG_VALUE_0="true")
        assert sb.engine_call()["diff_renames"] == "false"


class TestPhar:
    """Contract 8 and 10: without INFECTION_BIN, a pinned PHAR checked by SHA-256 runs."""

    def test_download_uses_the_pinned_release_url(self, sb: Sandbox):
        committed_line(sb)
        sb.run_phar()
        args = sb.calls("curl")[0]["argv"]
        assert (args[:2], args[3:]) == (["-fsSL", "-o"], [PHAR_URL])

    def test_download_goes_to_a_file_in_the_phar_dir(self, sb: Sandbox):
        committed_line(sb)
        sb.run_phar()
        call = sb.calls("curl")[0]
        assert (Path(call["cwd"]) / call["argv"][2]).resolve().parent == sb.phar_dir.resolve()

    def test_a_matching_download_is_kept_under_the_versioned_name(self, sb: Sandbox):
        committed_line(sb)
        sb.run_phar()
        assert [p.name for p in sb.phar_dir.iterdir()] == [PHAR_NAME]
        assert (sb.phar_dir / PHAR_NAME).read_bytes() == FAKE_PHAR

    def test_a_matching_download_is_run_with_php(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run_phar()
        assert done.returncode == 0, done.stderr
        call = sb.engine_call("php")
        assert same_path(call["cwd"], call["argv"][0], sb.phar_dir / PHAR_NAME)
        assert call["argv"][1:] == FLAGS

    def test_php_gets_user_arguments_unchanged(self, sb: Sandbox):
        committed_line(sb)
        user = ["--threads=4", "--filter=src/A B.php", "a;b"]
        sb.run_phar(*user)
        assert sb.engine_call("php")["argv"][1:] == FLAGS + user

    @pytest.mark.parametrize("code", [0, 2])
    def test_script_exits_with_the_php_exit_code(self, sb: Sandbox, code: int):
        sb.fake("php", engine=True, exit_code=code)
        committed_line(sb)
        done = sb.run_phar()
        assert done.returncode == code

    def test_a_download_whose_sha_does_not_match_stops_the_script(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(INFECTION_BIN=None)
        assert done.returncode != 0
        assert "SHA-256" in done.stderr

    def test_a_download_whose_sha_does_not_match_is_not_run(self, sb: Sandbox):
        committed_line(sb)
        sb.run(INFECTION_BIN=None)
        assert (len(sb.calls("curl")), sb.calls("php")) == (1, [])

    def test_a_download_whose_sha_does_not_match_is_deleted(self, sb: Sandbox):
        committed_line(sb)
        sb.run(INFECTION_BIN=None)
        assert sb.phar_dir_entries() == []

    def test_a_cached_phar_with_the_pinned_sha_is_not_downloaded_again(self, sb: Sandbox):
        sb.phar_dir.mkdir(parents=True)
        (sb.phar_dir / PHAR_NAME).write_bytes(b"cached phar\n")
        committed_line(sb)
        done = sb.run_phar(sha=b"cached phar\n")
        assert done.returncode == 0, done.stderr
        assert ([c["tool"] for c in sb.calls()], sb.calls("php")[0]["argv"][1:]) == (
            ["php"],
            FLAGS,
        )

    def test_a_cached_phar_with_another_sha_is_downloaded_again(self, sb: Sandbox):
        sb.phar_dir.mkdir(parents=True)
        (sb.phar_dir / PHAR_NAME).write_bytes(b"tampered\n")
        committed_line(sb)
        done = sb.run_phar()
        assert done.returncode == 0, done.stderr
        assert (len(sb.calls("curl")), (sb.phar_dir / PHAR_NAME).read_bytes()) == (1, FAKE_PHAR)

    def test_a_cached_phar_with_another_sha_is_deleted_when_the_download_fails_too(
        self, sb: Sandbox
    ):
        sb.phar_dir.mkdir(parents=True)
        (sb.phar_dir / PHAR_NAME).write_bytes(b"tampered\n")
        committed_line(sb)
        done = sb.run(INFECTION_BIN=None)
        assert (done.returncode, sb.phar_dir_entries(), sb.calls("php")) == (1, [], [])

    @pytest.mark.parametrize("hasher", ["sha256sum", "shasum"])
    def test_either_hasher_checks_the_phar(self, sb: Sandbox, hasher: str):
        if shutil.which(hasher) is None:
            pytest.skip(f"{hasher} is not installed")
        committed_line(sb)
        done = sb.run_phar(PATH=sb.path_without(*{"sha256sum", "shasum"} - {hasher}))
        assert done.returncode == 0, done.stderr
        assert len(sb.calls("php")) == 1

    def test_without_a_hasher_the_script_stops_before_the_download(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run_phar(PATH=sb.path_without("sha256sum", "shasum"))
        assert (done.returncode, sb.calls()) == (1, [])
        assert "sha256sum or shasum is needed" in done.stderr

    def test_a_failed_download_stops_before_php(self, sb: Sandbox):
        sb.fake("curl", exit_code=22)
        committed_line(sb)
        done = sb.run_phar()
        assert (done.returncode != 0, sb.calls("php")) == (True, [])

    def test_a_failed_download_leaves_no_file_in_the_phar_dir(self, sb: Sandbox):
        sb.fake("curl", exit_code=22)
        committed_line(sb)
        sb.run_phar()
        assert sb.phar_dir_entries() == []

    def test_infection_phar_dir_sets_where_the_phar_is_kept(self, sb: Sandbox):
        phar_dir = sb.root / "phar cache"
        committed_line(sb)
        done = sb.run_phar(INFECTION_PHAR_DIR=str(phar_dir))
        assert done.returncode == 0, done.stderr
        assert ((phar_dir / PHAR_NAME).read_bytes(), sb.phar_dir.exists()) == (FAKE_PHAR, False)

    def test_default_phar_dir_is_under_the_repository_root_from_a_subdirectory(self, sb: Sandbox):
        committed_line(sb)
        sb.run_phar(cwd=sb.repo / "src")
        assert (sb.phar_dir / PHAR_NAME).read_bytes() == FAKE_PHAR


class TestInfectionShellSafety:
    """Contract 11: the PHAR directory is text, never shell code."""

    def test_shell_code_in_the_phar_dir_is_not_run(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run_phar(INFECTION_PHAR_DIR="cache/$(touch PWNED)")
        assert (done.returncode, sb.pwned()) == (0, [])
