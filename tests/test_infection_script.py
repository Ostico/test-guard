"""Tests of scripts/mutation/infection.sh only: the PHAR, git's version, the engine command.

The shared contract runs in tests/test_mutation_scripts.py; the harness is in
tests/mutation_script_harness.py. Here the fake `php`, `curl` and Infection binary also record
what their own `git` reads for `diff.renames`.
"""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from src.layer0_mutation import run_layer0
from src.models import Verdict
from src.mutation_normalizer import MutationReport, load_mutation_reports
from tests.mutation_script_harness import (
    ADDED,
    EMPTY_REPORT,
    ENGINE_REPORT,
    FAKE_PHAR,
    FLAGS,
    INFECTION,
    PHAR_NAME,
    PHAR_URL,
    SHA_LINE,
    Sandbox,
    ScriptSpec,
    assert_nothing_to_mutate,
    committed_line,
    same_path,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the mutation scripts are bash")

SCRIPT = INFECTION.script


@pytest.fixture
def spec() -> ScriptSpec:
    return INFECTION


def _forced(sb: Sandbox, report: str = INFECTION.report) -> str:
    """The --logger-json the script appends: MUTATION_REPORT made absolute from the root."""
    path = report if report.startswith("/") else str(sb.repo.resolve() / report)
    return f"--logger-json={path}"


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

    def test_infection_bin_gets_the_fixed_flags_and_the_report_path(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert sb.engine_call()["argv"] == [*FLAGS, _forced(sb)]

    def test_infection_bin_is_run_as_given(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert sb.engine_call()["argv0"] == str(sb.engine)

    def test_user_arguments_follow_the_fixed_flags_unchanged(self, sb: Sandbox):
        committed_line(sb)
        user = ["--threads=4", "--filter=src/A B.php", "a;b", "$(touch PWNED)", "`id`", "*"]
        sb.run(*user)
        assert sb.engine_call()["argv"] == [*FLAGS, *user, _forced(sb)]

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
        assert call["argv"][1:] == [*FLAGS, _forced(sb)]

    def test_php_gets_user_arguments_unchanged(self, sb: Sandbox):
        committed_line(sb)
        user = ["--threads=4", "--filter=src/A B.php", "a;b"]
        sb.run_phar(*user)
        assert sb.engine_call("php")["argv"][1:] == [*FLAGS, *user, _forced(sb)]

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
            [*FLAGS, _forced(sb)],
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


# --- version 2: the report when Infection writes none, and the argument checks ----------

NO_REPORT_LINE = "Infection wrote no report"


def _no_report_lines(done: subprocess.CompletedProcess[str]) -> list[str]:
    """The stdout lines that say the script wrote the empty report."""
    return [line for line in done.stdout.splitlines() if NO_REPORT_LINE in line]


def _outside(sb: Sandbox) -> Path:
    """A report path outside the repository, like MateCat's /ci-out/infection/infection.json."""
    return sb.root / "ci-out" / "infection" / "infection.json"


def _report_setting(sb: Sandbox, where: str) -> str | None:
    """MUTATION_REPORT for `where`: unset, in a directory not made yet, or absolute."""
    return {
        "default": None,
        "new-directory": "build/mut/infection.json",
        "absolute": str(_outside(sb)),
    }[where]


def _report_file(sb: Sandbox, setting: str | None) -> Path:
    """The file a MUTATION_REPORT setting names, relative to the repository root."""
    return sb.repo / (setting or INFECTION.report)


def _empty_report_run(sb: Sandbox, *args: str, **env: str | None) -> Path:
    """Run with a PHP line added and the fake Infection writing no report: the report path."""
    committed_line(sb)
    done = sb.run(*args, **env)
    assert done.returncode == 0, done.stderr
    return sb.repo / INFECTION.report


# Where the empty report goes, and whether Infection is the PHAR run with php.
WHERE = [
    pytest.param("default", False, id="default"),
    pytest.param("new-directory", False, id="new-directory"),
    pytest.param("absolute", False, id="absolute-outside-the-repository"),
    pytest.param("default", True, id="phar"),
]


class TestEmptyReport:
    """Infection 0.35.15 exits 0 and writes no log when its source filter leaves nothing: the
    script writes an empty report there, so Test-Guard never reads "report missing"."""

    @pytest.mark.parametrize(("where", "phar"), WHERE)
    def test_writes_the_empty_report_when_infection_exits_zero_without_one(
        self, sb: Sandbox, where: str, phar: bool
    ):
        setting = _report_setting(sb, where)
        committed_line(sb)
        done = (sb.run_phar if phar else sb.run)(MUTATION_REPORT=setting)
        assert (done.returncode, _report_file(sb, setting).read_text()) == (0, EMPTY_REPORT)

    @pytest.mark.parametrize(("where", "phar"), WHERE)
    def test_prints_one_line_that_names_the_empty_report(self, sb: Sandbox, where: str, phar: bool):
        setting = _report_setting(sb, where)
        committed_line(sb)
        lines = _no_report_lines((sb.run_phar if phar else sb.run)(MUTATION_REPORT=setting))
        assert len(lines) == 1
        assert ((setting or INFECTION.report) in lines[0], "empty" in lines[0]) == (True, True)

    def test_the_empty_report_line_follows_the_infection_output(self, sb: Sandbox):
        committed_line(sb)
        lines = sb.run().stdout.splitlines()
        notice = [i for i, line in enumerate(lines) if NO_REPORT_LINE in line]
        assert notice and lines.index("infection ran") < notice[0]

    def test_infection_runs_once(self, sb: Sandbox):
        _empty_report_run(sb)
        assert len(sb.calls("infection")) == 1

    def test_the_empty_report_replaces_a_stale_one(self, sb: Sandbox):
        stale = sb.plant_report()
        sb.commit()
        _empty_report_run(sb)
        assert stale.read_text() == EMPTY_REPORT

    def test_infection_does_not_see_the_empty_report(self, sb: Sandbox):
        # Written after Infection: written before, it would stand in for Infection's own.
        _empty_report_run(sb)
        assert "infection.json" not in sb.engine_call()["files"]

    def test_the_report_path_is_relative_to_the_repository_root(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(cwd=sb.repo / "src")
        assert done.returncode == 0, done.stderr
        assert (
            (sb.repo / "infection.json").read_text(),
            (sb.repo / "src/infection.json").exists(),
        ) == (EMPTY_REPORT, False)

    def test_an_empty_report_setting_means_the_default_path(self, sb: Sandbox):
        assert _empty_report_run(sb, MUTATION_REPORT="").read_text() == EMPTY_REPORT

    def test_a_report_name_with_a_space_gets_the_empty_report(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(MUTATION_REPORT="my report.json")
        assert done.returncode == 0, done.stderr
        assert ((sb.repo / "my report.json").read_text(), (sb.repo / "my").exists()) == (
            EMPTY_REPORT,
            False,
        )

    @pytest.mark.skipif(
        sys.platform == "win32" or os.geteuid() == 0, reason="root writes to read-only directories"
    )
    def test_a_report_it_cannot_write_is_an_error(self, sb: Sandbox):
        # An exit 0 with no report would bring back the false "report missing" FAIL.
        locked = sb.root / "locked"
        locked.mkdir()
        locked.chmod(0o555)
        try:
            committed_line(sb)
            done = sb.run(MUTATION_REPORT=str(locked / "infection.json"))
        finally:
            locked.chmod(0o755)
        assert done.returncode != 0
        assert not (locked / "infection.json").exists()

    def test_a_report_path_that_is_a_directory_stops_before_infection(self, sb: Sandbox):
        (sb.repo / "infection.json").mkdir()
        (sb.repo / "infection.json" / "keep.txt").write_text("keep\n")
        committed_line(sb)
        done = sb.run()
        assert (done.returncode != 0, sb.calls()) == (True, [])
        assert sb.files(sb.repo / "infection.json") == ["keep.txt"]


class TestEmptyReportReadByTestGuard:
    """The empty report is a valid report with no mutant, so Layer 0 never FAILs on it."""

    def test_the_mutation_report_loader_reads_it_as_a_report_with_no_mutant(self, sb: Sandbox):
        report = str(_empty_report_run(sb))
        assert load_mutation_reports([report], [INFECTION.main]) == [MutationReport(report, [])]

    def test_layer0_skips_on_it(self, sb: Sandbox):
        report = str(_empty_report_run(sb))
        patch = f"@@ -9,0 +10 @@\n+{ADDED}"
        result = run_layer0([report], 80, {INFECTION.main: patch})
        assert result.verdict == Verdict.SKIP

    def test_layer0_with_mutation_paths_skips_on_it(self, sb: Sandbox):
        # With mutation-paths set and a PHP line added, a missing report is a FAIL.
        report = str(_empty_report_run(sb))
        patch = f"@@ -9,0 +10 @@\n+{ADDED}"
        result = run_layer0([report], 80, {INFECTION.main: patch}, ["src/**/*.php"])
        assert result.verdict == Verdict.SKIP


class TestForcedReportPath:
    """Infection gets --logger-json with MUTATION_REPORT made absolute, as its last argument:
    Infection takes a relative log path from its configuration file's directory."""

    def test_a_relative_report_path_is_made_absolute_from_the_repository_root(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(cwd=sb.repo / "src", MUTATION_REPORT="build/mut/infection.json")
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv"][-1] == _forced(sb, "build/mut/infection.json")

    def test_an_absolute_report_path_is_passed_as_given(self, sb: Sandbox):
        report = str(_outside(sb))
        committed_line(sb)
        sb.run(MUTATION_REPORT=report)
        assert sb.engine_call()["argv"][-1] == f"--logger-json={report}"

    def test_an_empty_report_setting_passes_the_default_path(self, sb: Sandbox):
        committed_line(sb)
        sb.run(MUTATION_REPORT="")
        assert sb.engine_call()["argv"][-1] == _forced(sb)

    def test_a_report_name_with_a_space_stays_one_argument(self, sb: Sandbox):
        committed_line(sb)
        sb.run(MUTATION_REPORT="my report.json")
        assert sb.engine_call()["argv"] == [*FLAGS, _forced(sb, "my report.json")]


class TestInfectionOutcome:
    """A report Infection wrote, and Infection's exit code, reach Test-Guard unchanged."""

    def test_a_report_infection_wrote_is_left_untouched(self, sb: Sandbox):
        sb.fake(sb.engine, engine=True, writes_report=True)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, (sb.repo / "infection.json").read_text()) == (0, ENGINE_REPORT)

    def test_a_report_infection_wrote_prints_no_empty_report_line(self, sb: Sandbox):
        sb.fake(sb.engine, engine=True, writes_report=True)
        committed_line(sb)
        assert _no_report_lines(sb.run()) == []

    def test_a_report_infection_wrote_at_an_absolute_path_is_left_untouched(self, sb: Sandbox):
        report = _outside(sb)
        sb.fake(sb.engine, engine=True, writes_report=True)
        committed_line(sb)
        done = sb.run(MUTATION_REPORT=str(report))
        assert (done.returncode, report.read_text()) == (0, ENGINE_REPORT)

    def test_a_config_that_logs_elsewhere_still_gives_the_report_at_mutation_report(
        self, sb: Sandbox
    ):
        # infection.json5 names another logs.json: the --logger-json the script adds wins.
        sb.fake(sb.engine, engine=True, writes_report=True, config_log="build/logs/infection.json")
        committed_line(sb)
        done = sb.run()
        assert (
            done.returncode,
            (sb.repo / "infection.json").read_text(),
            (sb.repo / "build").exists(),
            _no_report_lines(done),
        ) == (0, ENGINE_REPORT, False, [])

    @pytest.mark.parametrize("code", [1, 2, 3])
    def test_a_failing_infection_keeps_its_exit_code_and_gets_no_report(
        self, sb: Sandbox, code: int
    ):
        sb.fake(sb.engine, engine=True, exit_code=code)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, (sb.repo / "infection.json").exists()) == (code, False)

    def test_a_failing_infection_prints_no_empty_report_line(self, sb: Sandbox):
        sb.fake(sb.engine, engine=True, exit_code=2)
        committed_line(sb)
        assert _no_report_lines(sb.run()) == []

    def test_a_failing_infection_leaves_no_stale_report_behind(self, sb: Sandbox):
        stale = sb.plant_report()
        sb.commit()
        sb.fake(sb.engine, engine=True, exit_code=2)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, stale.exists()) == (2, False)

    def test_a_failing_infection_gets_no_report_in_a_new_directory(self, sb: Sandbox):
        sb.fake(sb.engine, engine=True, exit_code=2)
        committed_line(sb)
        done = sb.run(MUTATION_REPORT="build/mut/infection.json")
        assert (done.returncode, (sb.repo / "build").exists()) == (2, False)

    def test_a_report_written_by_a_failing_infection_stays_and_the_code_is_kept(self, sb: Sandbox):
        sb.fake(sb.engine, engine=True, exit_code=2, writes_report=True)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, (sb.repo / "infection.json").read_text()) == (2, ENGINE_REPORT)

    def test_a_failing_phar_keeps_its_exit_code_and_gets_no_report(self, sb: Sandbox):
        sb.fake("php", engine=True, exit_code=2)
        committed_line(sb)
        done = sb.run_phar()
        assert (done.returncode, (sb.repo / "infection.json").exists()) == (2, False)


class TestNothingToMutateWritesNoReport:
    """No PHP line added: the early exit stays, with no report and no Infection run."""

    @pytest.mark.parametrize("report", ["infection.json", "build/mut/infection.json"])
    def test_no_report_is_written(self, sb: Sandbox, report: str):
        done = sb.run(MUTATION_REPORT=report)
        assert_nothing_to_mutate(sb, done)
        assert ((sb.repo / report).exists(), (sb.repo / "build").exists()) == (False, False)

    def test_no_report_is_written_at_an_absolute_path(self, sb: Sandbox):
        done = sb.run(MUTATION_REPORT=str(_outside(sb)))
        assert_nothing_to_mutate(sb, done)
        assert (sb.root / "ci-out").exists() is False


def _refused(sb: Sandbox, done: subprocess.CompletedProcess[str]) -> None:
    """The script stopped with exit 1 and its own message, and ran no tool."""
    assert (done.returncode, sb.calls()) == (1, []), done.stderr
    assert done.stderr.startswith("infection.sh:"), done.stderr


def _option(name: str, form: str, value: str) -> list[str]:
    """`name` with `value`, after "=" or as the next argument."""
    return [f"{name}={value}"] if form == "equals" else [name, value]


FORMS = ["equals", "two-arguments"]


class TestLoggerJsonArgument:
    """--logger-json must name MUTATION_REPORT: elsewhere, Test-Guard would read no report."""

    @pytest.mark.parametrize("form", FORMS)
    def test_another_path_is_refused_before_infection_runs(self, sb: Sandbox, form: str):
        committed_line(sb)
        _refused(sb, sb.run(*_option("--logger-json", form, "other.json")))

    @pytest.mark.parametrize("form", FORMS)
    def test_the_message_names_both_paths_and_mutation_report(self, sb: Sandbox, form: str):
        committed_line(sb)
        stderr = sb.run(*_option("--logger-json", form, "other.json")).stderr
        assert (
            "other.json" in stderr,
            "infection.json" in stderr,
            "MUTATION_REPORT" in stderr,
        ) == (True, True, True)

    def test_the_message_names_a_custom_report_path(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run("--logger-json=other.json", MUTATION_REPORT="build/mut/infection.json")
        _refused(sb, done)
        assert "build/mut/infection.json" in done.stderr

    def test_another_path_with_the_phar_is_refused_before_php_runs(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run_phar("--logger-json=other.json")
        assert (done.returncode, sb.calls("php")) == (1, [])
        assert done.stderr.startswith("infection.sh:"), done.stderr

    @pytest.mark.parametrize("form", FORMS)
    def test_the_report_path_is_accepted_and_passed_unchanged(self, sb: Sandbox, form: str):
        user = _option("--logger-json", form, "infection.json")
        committed_line(sb)
        done = sb.run(*user)
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv"] == [*FLAGS, *user, _forced(sb)]

    @pytest.mark.parametrize("form", FORMS)
    def test_the_absolute_path_of_the_report_in_the_repository_is_accepted(
        self, sb: Sandbox, form: str
    ):
        user = _option("--logger-json", form, str(sb.repo.resolve() / "infection.json"))
        committed_line(sb)
        done = sb.run(*user)
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv"] == [*FLAGS, *user, _forced(sb)]

    def test_the_forced_report_path_follows_the_users_own_logger_json(self, sb: Sandbox):
        committed_line(sb)
        user = ["--logger-json", "infection.json", "--threads=4"]
        done = sb.run(*user)
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv"] == [*FLAGS, *user, _forced(sb)]

    def test_a_custom_report_path_is_accepted(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run("--logger-json=build/x.json", MUTATION_REPORT="build/x.json")
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv"] == [
            *FLAGS,
            "--logger-json=build/x.json",
            _forced(sb, "build/x.json"),
        ]

    def test_an_absolute_report_path_is_accepted(self, sb: Sandbox):
        report = str(_outside(sb))
        committed_line(sb)
        done = sb.run("--logger-json", report, MUTATION_REPORT=report)
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv"] == [*FLAGS, "--logger-json", report, _forced(sb, report)]

    def test_an_empty_report_setting_compares_with_the_default_path(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run("--logger-json=infection.json", MUTATION_REPORT="")
        assert (done.returncode, len(sb.calls("infection"))) == (0, 1), done.stderr

    def test_the_paths_are_compared_as_text(self, sb: Sandbox):
        # ./infection.json is the same file, but the script does not resolve paths.
        committed_line(sb)
        _refused(sb, sb.run("--logger-json=./infection.json"))

    def test_an_empty_value_is_refused(self, sb: Sandbox):
        committed_line(sb)
        _refused(sb, sb.run("--logger-json="))

    def test_the_option_as_the_last_argument_without_a_value_is_refused(self, sb: Sandbox):
        committed_line(sb)
        _refused(sb, sb.run("--threads=4", "--logger-json"))

    def test_a_second_logger_json_with_another_path_is_refused(self, sb: Sandbox):
        committed_line(sb)
        _refused(sb, sb.run("--logger-json=infection.json", "--logger-json=other.json"))

    def test_the_option_text_inside_another_argument_is_not_checked(self, sb: Sandbox):
        committed_line(sb)
        user = ["--filter=--logger-json=other.json"]
        done = sb.run(*user)
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv"] == [*FLAGS, *user, _forced(sb)]

    def test_a_refused_run_still_deletes_a_stale_report(self, sb: Sandbox):
        stale = sb.plant_report()
        sb.commit()
        committed_line(sb)
        done = sb.run("--logger-json=other.json")
        assert (done.returncode, stale.exists()) == (1, False)

    def test_a_refused_run_writes_no_empty_report(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run("--logger-json=other.json")
        assert (
            (sb.repo / "infection.json").exists(),
            (sb.repo / "other.json").exists(),
            _no_report_lines(done),
        ) == (False, False, [])

    def test_infection_writing_the_accepted_report_keeps_it(self, sb: Sandbox):
        sb.fake(sb.engine, engine=True, writes_report=True)
        committed_line(sb)
        done = sb.run("--logger-json=infection.json")
        assert (done.returncode, (sb.repo / "infection.json").read_text()) == (0, ENGINE_REPORT)


class TestLogVerbosityArgument:
    """Only the --log-verbosity values that keep the JSON log pass. Infection 0.35.15 casts an
    unknown value with (int) and reads 3 as none, so "3", "03" and "3x" turn the log off."""

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("value", ["none", "3", "03", "3x", "", "verbose"])
    def test_a_value_that_may_turn_the_log_off_is_refused(self, sb: Sandbox, value: str, form: str):
        committed_line(sb)
        done = sb.run(*_option("--log-verbosity", form, value))
        _refused(sb, done)
        assert "no JSON report" in done.stderr

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("value", ["all", "default", "1", "2"])
    def test_a_value_that_keeps_the_log_is_accepted_and_passed_unchanged(
        self, sb: Sandbox, value: str, form: str
    ):
        user = _option("--log-verbosity", form, value)
        committed_line(sb)
        done = sb.run(*user)
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv"] == [*FLAGS, *user, _forced(sb)]

    def test_the_option_as_the_last_argument_without_a_value_is_refused(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run("--threads=4", "--log-verbosity")
        _refused(sb, done)
        assert "--log-verbosity needs a value" in done.stderr

    def test_a_refused_run_still_deletes_a_stale_report(self, sb: Sandbox):
        stale = sb.plant_report()
        sb.commit()
        committed_line(sb)
        done = sb.run("--log-verbosity=none")
        assert (done.returncode, stale.exists()) == (1, False)

    def test_a_refused_run_writes_no_empty_report(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run("--log-verbosity", "none")
        assert ((sb.repo / "infection.json").exists(), _no_report_lines(done)) == (False, [])
