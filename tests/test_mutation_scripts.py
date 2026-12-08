"""The contract every scripts/mutation/*.sh script shares, run for each script.

The harness (tests/mutation_script_harness.py) builds a temporary git repository and fake
tools; a `ScriptSpec` holds what differs between the scripts. The tests of one script only
live in tests/test_infection_script.py, tests/test_mutmut_script.py and
tests/test_stryker_script.py.
"""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import re
import shutil
import stat
import sys

import pytest

from tests.mutation_script_harness import (
    EMPTY_REPORT,
    INFECTION,
    NOTHING_TO_MUTATE,
    SOMETHING_TO_MUTATE,
    SPECS,
    Sandbox,
    Scenario,
    ScriptSpec,
    assert_nothing_to_mutate,
    committed_deletion,
    committed_line,
    file_outside_src,
    moved_unchanged,
    no_commit,
    same_path,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the mutation scripts are bash")


@pytest.fixture(params=SPECS, ids=str)
def spec(request: pytest.FixtureRequest) -> ScriptSpec:
    return request.param


class TestScriptText:
    """Contract 1 and 2: the file itself."""

    def test_first_line_is_the_env_bash_shebang(self, spec: ScriptSpec):
        assert spec.script.read_text().splitlines()[0] == "#!/usr/bin/env bash"

    def test_second_line_carries_the_script_version(self, spec: ScriptSpec):
        assert spec.script.read_text().splitlines()[1] == spec.version_line

    def test_script_is_executable(self, spec: ScriptSpec):
        assert spec.script.stat().st_mode & stat.S_IXUSR

    def test_script_sets_strict_mode(self, spec: ScriptSpec):
        assert re.search(r"^set -euo pipefail$", spec.script.read_text(), re.MULTILINE)

    def test_script_turns_rename_detection_off_in_its_diff(self, spec: ScriptSpec):
        assert re.search(r"\$\(git diff --no-renames ", spec.script.read_text())

    def test_script_never_evaluates_text_as_code(self, spec: ScriptSpec):
        assert re.search(r"\beval\b", spec.script.read_text()) is None

    def test_script_uses_no_bash4_array_reader(self, spec: ScriptSpec):
        # macOS ships bash 3.2, which has neither builtin.
        assert re.search(r"\b(mapfile|readarray)\b", spec.script.read_text()) is None


class TestNothingToMutate:
    """Contract 4 and 7: no line of the engine's language added under the source directories."""

    @pytest.mark.parametrize("change", NOTHING_TO_MUTATE)
    def test_exits_zero_says_so_and_runs_or_downloads_nothing(
        self, sb: Sandbox, spec: ScriptSpec, change: Scenario
    ):
        change(sb)
        assert_nothing_to_mutate(sb, sb.run(**spec.bare_env))

    def test_writes_no_report(self, sb: Sandbox, spec: ScriptSpec):
        done = sb.run()
        assert (done.returncode, (sb.repo / spec.report).exists()) == (0, False)

    def test_deletes_a_committed_report(self, sb: Sandbox):
        report = sb.plant_report()
        sb.commit()
        done = sb.run()
        assert (done.returncode, report.exists()) == (0, False)

    def test_deletes_a_committed_report_when_the_base_is_missing(self, sb: Sandbox):
        # A push event has no GITHUB_BASE_REF; with continue-on-error, a stale report left
        # behind would reach Test-Guard as this run's.
        report = sb.plant_report()
        sb.commit()
        done = sb.run(MUTATION_BASE=None)
        assert (done.returncode, report.exists()) == (1, False)

    def test_a_line_removed_on_the_base_after_the_branch_point_is_not_added(self, sb: Sandbox):
        # Diffed against main's tip, the line main removed would read as added by the branch.
        sb.git("checkout", "-q", "main")
        committed_deletion(sb)
        sb.git("checkout", "-q", "feature")
        done = sb.run()
        assert (done.returncode, sb.calls()) == (0, [])


class TestSomethingToMutate:
    """Contract 6, 7 and 9: a hunk adds a line of the engine's language under the sources."""

    @pytest.mark.parametrize("change", SOMETHING_TO_MUTATE)
    def test_runs_the_engine_once(self, sb: Sandbox, change: Scenario):
        change(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert ("nothing to mutate" in done.stdout, len(sb.run_calls())) == (False, 1)

    def test_a_moved_file_without_edits_is_mutated(self, sb: Sandbox):
        # With rename detection off, the moved file is a new file: all its lines are added.
        moved_unchanged(sb)
        sb.run()
        assert len(sb.run_calls()) == 1

    def test_a_base_with_unrelated_history_is_diffed_directly(self, sb: Sandbox):
        sb.git("checkout", "-q", "--orphan", "unrelated")
        sb.git("rm", "-rqf", ".")
        sb.write("README.md", "# elsewhere\n")
        sb.commit("unrelated")
        sb.git("checkout", "-q", "feature")
        done = sb.run(MUTATION_BASE="unrelated")
        assert done.returncode == 0, done.stderr
        assert len(sb.run_calls()) == 1

    def test_deletes_the_old_report_before_the_engine_starts(self, sb: Sandbox, spec: ScriptSpec):
        sb.plant_report()
        sb.commit()
        committed_line(sb)
        sb.run()
        files = sb.engine_call()["files"]
        assert [f for f in files if f == spec.report or f.startswith(spec.report + "/")] == []


class TestBase:
    """Contract 3, 6 and 8: where the diff starts."""

    def test_without_any_base_the_script_stops(self, sb: Sandbox):
        committed_line(sb)
        assert sb.run(MUTATION_BASE=None).returncode == 1

    def test_without_any_base_the_error_names_mutation_base(self, sb: Sandbox):
        committed_line(sb)
        assert "MUTATION_BASE" in sb.run(MUTATION_BASE=None).stderr

    def test_without_any_base_the_engine_does_not_start(self, sb: Sandbox):
        committed_line(sb)
        sb.run(MUTATION_BASE=None)
        assert sb.calls() == []

    def test_without_any_base_nothing_to_mutate_is_still_an_error(self, sb: Sandbox):
        assert sb.run(MUTATION_BASE=None).returncode == 1

    def test_an_empty_github_base_ref_is_not_a_base(self, sb: Sandbox):
        # Push events set GITHUB_BASE_REF to an empty string.
        committed_line(sb)
        done = sb.run(MUTATION_BASE=None, GITHUB_BASE_REF="")
        assert (done.returncode, sb.calls()) == (1, [])

    def test_github_base_ref_names_the_origin_branch(self, sb: Sandbox):
        # Only origin/main exists: a script that diffed against plain "main" would fail.
        sb.git("update-ref", "refs/remotes/origin/main", "main")
        sb.git("branch", "-q", "-D", "main")
        committed_line(sb)
        done = sb.run(MUTATION_BASE=None, GITHUB_BASE_REF="main")
        assert done.returncode == 0, done.stderr
        assert len(sb.run_calls()) == 1

    def test_mutation_base_wins_over_github_base_ref(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(GITHUB_BASE_REF="no-such-branch")
        assert done.returncode == 0, done.stderr
        assert len(sb.run_calls()) == 1

    def test_a_commit_sha_base_is_accepted(self, sb: Sandbox):
        sha = sb.git("rev-parse", "main").strip()
        committed_line(sb)
        done = sb.run(MUTATION_BASE=sha)
        assert done.returncode == 0, done.stderr
        assert len(sb.run_calls()) == 1

    def test_an_unknown_base_stops_the_script(self, sb: Sandbox):
        committed_line(sb)
        assert sb.run(MUTATION_BASE="no-such-ref").returncode == 1

    def test_an_unknown_base_does_not_start_the_engine(self, sb: Sandbox):
        committed_line(sb)
        sb.run(MUTATION_BASE="no-such-ref")
        assert sb.calls() == []

    def test_an_unknown_base_never_reads_as_nothing_to_mutate(self, sb: Sandbox):
        done = sb.run(MUTATION_BASE="no-such-ref")
        assert (done.returncode, "nothing to mutate" in done.stdout) == (1, False)


class TestReport:
    """Contract 3 and 4: MUTATION_REPORT is deleted, relative to the repository root."""

    def test_a_custom_report_path_is_deleted(self, sb: Sandbox, spec: ScriptSpec):
        custom = sb.plant_report("build/logs/mutation.json")
        default = sb.plant_report()
        sb.run(MUTATION_REPORT="build/logs/mutation.json")
        assert (custom.exists(), default.exists()) == (False, True)

    def test_an_empty_report_setting_means_the_default(self, sb: Sandbox):
        report = sb.plant_report()
        done = sb.run(MUTATION_REPORT="")
        assert (done.returncode, report.exists()) == (0, False)

    def test_the_report_path_is_relative_to_the_repository_root(
        self, sb: Sandbox, spec: ScriptSpec
    ):
        at_root = sb.plant_report()
        in_src = sb.plant_report(f"src/{spec.report}")
        sb.run(cwd=sb.repo / "src")
        assert (at_root.exists(), in_src.exists()) == (False, True)

    def test_a_missing_report_is_not_an_error(self, sb: Sandbox):
        assert sb.run(MUTATION_REPORT="no/such/report.json").returncode == 0


class TestShellSafety:
    """Contract 3 and 11: values from the environment are text, never shell code."""

    @pytest.mark.parametrize("which", ["main", "other_dir_file"])
    def test_every_source_directory_is_diffed(self, sb: Sandbox, spec: ScriptSpec, which: str):
        sb.append(getattr(spec, which))
        sb.commit()
        sb.run(MUTATION_SOURCE="src lib")
        assert len(sb.run_calls()) == 1

    def test_source_directories_split_on_any_run_of_spaces(self, sb: Sandbox):
        file_outside_src(sb)
        sb.run(MUTATION_SOURCE="  src   lib ")
        assert len(sb.run_calls()) == 1

    @pytest.mark.parametrize("source", ["src\nlib", "src\tlib", "\nsrc\n\nlib\n"])
    def test_source_directories_split_on_newlines_and_tabs(self, sb: Sandbox, source: str):
        # A YAML block scalar gives one directory per line.
        file_outside_src(sb)
        sb.run(MUTATION_SOURCE=source)
        assert len(sb.run_calls()) == 1

    def test_a_trailing_slash_on_a_source_directory_is_ignored(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(MUTATION_SOURCE="src/")
        assert done.returncode == 0, done.stderr
        assert len(sb.run_calls()) == 1

    def test_a_source_list_of_only_spaces_is_refused(self, sb: Sandbox):
        # Bash 3.2 would also stop on the empty array, as an unbound variable; the
        # message is what tells the user which setting is wrong.
        committed_line(sb)
        done = sb.run(MUTATION_SOURCE="   ")
        assert (done.returncode, sb.calls()) == (1, [])
        assert "MUTATION_SOURCE names no directory" in done.stderr

    def test_a_source_directory_list_without_src_ignores_src(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(MUTATION_SOURCE="lib")
        assert (done.returncode, sb.calls()) == (0, [])

    @pytest.mark.parametrize(
        "source", ["src $(touch PWNED)", "src `touch PWNED`", "src ;touch PWNED"]
    )
    def test_shell_code_in_the_source_list_is_not_run(self, sb: Sandbox, source: str):
        committed_line(sb)
        done = sb.run(MUTATION_SOURCE=source)
        assert (done.returncode, sb.pwned()) == (0, [])
        assert len(sb.run_calls()) == 1

    def test_a_glob_in_the_source_list_is_not_expanded_by_the_shell(
        self, sb: Sandbox, spec: ScriptSpec
    ):
        # Expanded by the shell, `*` lists the visible top-level entries and misses
        # .hidden; kept as text, git's pathspec `*/*.<ext>` matches .hidden/Foo.<ext>.
        sb.write(f".hidden/Foo.{spec.ext}", spec.new_file())
        sb.commit()
        sb.run(MUTATION_SOURCE="*")
        assert len(sb.run_calls()) == 1

    @pytest.mark.parametrize(
        "value", ["$(touch PWNED)", "`touch PWNED`", "main; touch PWNED", "main && touch PWNED"]
    )
    def test_shell_code_in_mutation_base_is_not_run(self, sb: Sandbox, value: str):
        committed_line(sb)
        done = sb.run(MUTATION_BASE=value)
        assert (done.returncode, sb.pwned(), sb.calls()) == (1, [], [])

    def test_a_base_that_reads_as_a_git_option_is_refused(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(MUTATION_BASE="--output=written-by-git")
        assert (done.returncode, sb.calls()) == (1, [])
        assert "MUTATION_BASE" in done.stderr
        assert not (sb.repo / "written-by-git").exists()

    def test_a_base_that_reads_as_a_git_option_is_refused_with_nothing_to_mutate(self, sb: Sandbox):
        done = sb.run(MUTATION_BASE="-x")
        assert (done.returncode, "nothing to mutate" in done.stdout) == (1, False)

    def test_shell_code_in_github_base_ref_is_not_run(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(MUTATION_BASE=None, GITHUB_BASE_REF="$(touch PWNED)")
        assert (done.returncode, sb.pwned(), sb.calls()) == (1, [], [])

    @pytest.mark.parametrize("change", [no_commit, committed_line], ids=["nothing", "engine"])
    def test_a_report_name_with_a_space_deletes_only_that_report(
        self, sb: Sandbox, spec: ScriptSpec, change: Scenario
    ):
        report = sb.plant_report("my report.json")
        sb.write("my", "{}\n")
        sb.write("report.json", "{}\n")
        change(sb)
        sb.run(MUTATION_REPORT="my report.json")
        # The fake Infection writes no report, so infection.sh writes its empty one there.
        expected = EMPTY_REPORT if spec is INFECTION and change is committed_line else None
        assert [
            report.read_text() if report.exists() else None,
            (sb.repo / "my").exists(),
            (sb.repo / "report.json").exists(),
        ] == [expected, True, True]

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


class TestLocation:
    """Contract 1: the repository is the one around the working directory."""

    def test_runs_from_a_subdirectory_of_the_repository(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(cwd=sb.repo / "src")
        assert done.returncode == 0, done.stderr
        assert len(sb.run_calls()) == 1

    def test_the_engine_runs_in_the_repository_root(self, sb: Sandbox):
        committed_line(sb)
        sb.run(cwd=sb.repo / "src")
        assert same_path(sb.engine_call()["cwd"], ".", sb.repo)

    def test_a_copy_outside_any_repository_works_on_the_working_directory(
        self, sb: Sandbox, spec: ScriptSpec
    ):
        copy = sb.root / "elsewhere" / spec.name
        copy.parent.mkdir()
        shutil.copy2(spec.script, copy)
        committed_line(sb)
        done = sb.run(script=copy)
        assert done.returncode == 0, done.stderr
        assert same_path(sb.engine_call()["cwd"], ".", sb.repo)

    def test_outside_a_git_repository_the_script_stops(self, sb: Sandbox):
        outside = sb.root / "not-a-repo"
        outside.mkdir()
        # A report in the working directory: the script must stop before it deletes anything.
        stale = sb.plant_report(under=outside)
        done = sb.run(cwd=outside, GIT_CEILING_DIRECTORIES=str(sb.root))
        assert (done.returncode, sb.calls(), stale.exists()) == (1, [], True)
        assert "run it inside a git repository" in done.stderr
