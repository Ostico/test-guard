"""Tests of scripts/mutation/mutmut.sh only: the version check, the pyproject.toml edit, the
mutmut command, its output filter and the empty .meta.

The shared contract runs in tests/test_mutation_scripts.py; the harness is in
tests/mutation_script_harness.py. The fake mutmut records, for each call, its arguments and
the pyproject.toml it sees; `run` can print spinner records, create .meta files and fail.
"""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import fnmatch
import os
import sys
import tomllib
from typing import Any

import pytest

from tests.mutation_script_harness import (
    MUTMUT,
    PYPROJECT,
    Sandbox,
    ScriptSpec,
    committed_line,
    delete_line,
    frames,
    moved_unchanged,
    no_commit,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the mutation scripts are bash")

HEADER = "[tool.mutmut]\n"
ONLY_CALC = 'only_mutate = ["src/calc.py"]\n'

# Names git quotes in its default diff output, or that TOML must escape.
AWKWARD_NAMES = [
    pytest.param("src/my calc.py", id="space"),
    pytest.param("src/it's.py", id="single-quote"),
    pytest.param('src/say "hi".py', id="double-quote"),
    pytest.param("src/back\\slash.py", id="backslash"),
    pytest.param("src/café.py", id="non-ascii"),
    # JSON's ASCII escape writes this as a surrogate pair, which TOML rejects.
    pytest.param("src/emoji_\U0001f600.py", id="outside-the-bmp"),
]


@pytest.fixture
def spec() -> ScriptSpec:
    return MUTMUT


def _pyproject(sb: Sandbox) -> bytes:
    return (sb.repo / "pyproject.toml").read_bytes()


def _set_pyproject(sb: Sandbox, text: str) -> None:
    (sb.repo / "pyproject.toml").write_bytes(text.encode())


def _seen(sb: Sandbox) -> str:
    """The pyproject.toml text the fake mutmut saw when it was run."""
    seen = sb.engine_call()["pyproject"]
    assert seen is not None, "mutmut ran without a pyproject.toml"
    return seen


def _seen_toml(sb: Sandbox) -> dict[str, Any]:
    return tomllib.loads(_seen(sb))


def _only_mutate(sb: Sandbox) -> list[str]:
    return _seen_toml(sb)["tool"]["mutmut"]["only_mutate"]


def _add_file(sb: Sandbox, name: str) -> None:
    sb.write(name, MUTMUT.added)
    sb.commit()


def _argvs(sb: Sandbox) -> list[list[str]]:
    return [c["argv"] for c in sb.calls("mutmut")]


def _frames_printed(stdout: str) -> list[str]:
    """The spinner records printed, and any empty line: the filter must never print one."""
    return [line for line in stdout.splitlines() if line.startswith("frame ") or not line]


def _metas(sb: Sandbox) -> list[str]:
    return sorted(p.relative_to(sb.repo).as_posix() for p in sb.repo.rglob("*.meta"))


class TestMutmutVersion:
    """mutmut 3.9 or later must be on PATH, checked only when there is something to mutate."""

    def test_version_is_checked_before_the_run(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert _argvs(sb) == [["--version"], ["run"]]

    @pytest.mark.parametrize(
        "version",
        [
            "mutmut, version 3.9.0\n",
            "mutmut, version 3.9\n",
            "mutmut, version 3.9.1\n",
            "mutmut, version 3.10.0\n",
            "mutmut, version 3.12.4\n",
            "mutmut, version 4.0.0\n",
            "mutmut, version 10.1.0\n",
        ],
    )
    def test_mutmut_3_9_or_later_runs(self, sb: Sandbox, version: str):
        sb.fake_mutmut(version=version)
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert len(sb.run_calls()) == 1

    @pytest.mark.parametrize(
        "version",
        [
            "mutmut, version 3.8.2\n",
            "mutmut, version 3.8.99\n",
            "mutmut, version 3.0.0\n",
            "mutmut, version 2.4.4\n",
            "mutmut, version 2.10.0\n",
            "mutmut, version 1.9.0\n",
            "mutmut, version 0.9.0\n",
            "mutmut\n",
            "mutmut, version x.y\n",
            "",
        ],
    )
    def test_older_or_unreadable_version_stops_before_the_run(self, sb: Sandbox, version: str):
        sb.fake_mutmut(version=version)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, _argvs(sb)) == (1, [["--version"]])
        assert "mutmut 3.9 or later" in done.stderr

    def test_a_failing_version_command_stops_before_the_run(self, sb: Sandbox):
        sb.fake_mutmut(version_exit=1)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, _argvs(sb)) == (1, [["--version"]])
        assert "mutmut 3.9 or later" in done.stderr

    def test_missing_mutmut_stops_the_script(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(PATH=sb.path_without("mutmut"))
        assert (done.returncode, sb.calls()) == (1, [])
        assert "mutmut 3.9 or later" in done.stderr

    def test_missing_mutmut_with_nothing_to_mutate_is_not_an_error(self, sb: Sandbox):
        done = sb.run(PATH=sb.path_without("mutmut"))
        assert done.returncode == 0, done.stderr
        assert "nothing to mutate" in done.stdout

    def test_an_older_version_leaves_pyproject_untouched(self, sb: Sandbox):
        sb.fake_mutmut(version="mutmut, version 3.8.2\n")
        committed_line(sb)
        sb.run()
        assert _pyproject(sb) == PYPROJECT.encode()

    def test_an_older_version_creates_no_pyproject(self, sb: Sandbox):
        (sb.repo / "pyproject.toml").unlink()
        sb.fake_mutmut(version="mutmut, version 3.8.2\n")
        committed_line(sb)
        sb.run()
        assert not (sb.repo / "pyproject.toml").exists()

    def test_an_older_version_still_deletes_the_old_report(self, sb: Sandbox):
        report = sb.plant_report()
        sb.fake_mutmut(version="mutmut, version 3.8.2\n")
        committed_line(sb)
        sb.run()
        assert (report.exists(), _metas(sb)) == (False, [])


class TestChangedFiles:
    """only_mutate lists the .py files under the sources with an added line, in git's order."""

    def test_a_committed_line(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert _only_mutate(sb) == ["src/calc.py"]

    def test_an_uncommitted_line(self, sb: Sandbox):
        sb.append("src/calc.py")
        sb.run()
        assert _only_mutate(sb) == ["src/calc.py"]

    def test_files_come_in_git_order(self, sb: Sandbox):
        # Byte order puts "Z" before "a"; a locale-aware sort would not.
        _add_file(sb, "src/alpha.py")
        _add_file(sb, "src/Zeta.py")
        sb.run()
        assert _only_mutate(sb) == ["src/Zeta.py", "src/alpha.py"]

    @pytest.mark.parametrize("source", ["src lib", "lib src"])
    def test_files_of_every_source_directory_in_git_order(self, sb: Sandbox, source: str):
        sb.append("src/calc.py")
        sb.append("lib/other.py")
        sb.commit()
        sb.run(MUTATION_SOURCE=source)
        assert _only_mutate(sb) == ["lib/other.py", "src/calc.py"]

    def test_a_file_with_only_deleted_lines_is_left_out(self, sb: Sandbox):
        delete_line(sb)
        _add_file(sb, "src/added.py")
        sb.run()
        assert _only_mutate(sb) == ["src/added.py"]

    def test_a_binary_file_is_left_out(self, sb: Sandbox):
        (sb.repo / "src/blob.py").write_bytes(b"\x00\x01binary\x00\n")
        committed_line(sb)
        sb.run()
        assert _only_mutate(sb) == ["src/calc.py"]

    def test_a_file_outside_the_sources_is_left_out(self, sb: Sandbox):
        sb.append("lib/other.py")
        committed_line(sb)
        sb.run()
        assert _only_mutate(sb) == ["src/calc.py"]

    def test_a_file_of_another_language_under_the_sources_is_left_out(self, sb: Sandbox):
        sb.write("src/calc.pyi", "def add(a: int, b: int) -> int: ...\n")
        sb.write("src/notes.txt", "notes\n")
        committed_line(sb)
        sb.run()
        assert _only_mutate(sb) == ["src/calc.py"]

    def test_a_nested_file_keeps_its_path_from_the_root(self, sb: Sandbox):
        _add_file(sb, "src/sub/deep.py")
        sb.run()
        assert _only_mutate(sb) == ["src/sub/deep.py"]

    def test_paths_are_from_the_root_when_run_from_a_subdirectory(self, sb: Sandbox):
        committed_line(sb)
        sb.run(cwd=sb.repo / "src")
        assert _only_mutate(sb) == ["src/calc.py"]

    def test_a_moved_file_is_listed_under_its_new_path(self, sb: Sandbox):
        moved_unchanged(sb)
        sb.run()
        assert _only_mutate(sb) == ["src/Math/calc.py"]

    def test_files_changed_on_the_base_after_the_branch_point_are_left_out(self, sb: Sandbox):
        # Diffed against main's tip, the line main removed from calc.py would read as added.
        sb.git("checkout", "-q", "main")
        delete_line(sb)
        sb.commit("main moves on")
        sb.git("checkout", "-q", "feature")
        _add_file(sb, "src/new.py")
        sb.run()
        assert _only_mutate(sb) == ["src/new.py"]

    @pytest.mark.parametrize("name", AWKWARD_NAMES)
    def test_an_awkward_name_is_written_as_a_toml_string(self, sb: Sandbox, name: str):
        _add_file(sb, name)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert _only_mutate(sb) == [name]

    @pytest.mark.parametrize(
        ("name", "pattern"),
        [
            pytest.param("src/a[b].py", "src/a[[]b].py", id="bracket"),
            pytest.param("src/star*.py", "src/star[*].py", id="star"),
            pytest.param("src/q?.py", "src/q[?].py", id="question-mark"),
            pytest.param("src/[*?].py", "src/[[][*][?]].py", id="all-three"),
        ],
    )
    def test_glob_characters_are_escaped(self, sb: Sandbox, name: str, pattern: str):
        # mutmut matches only_mutate with fnmatch: an unescaped "[b]" would match "src/ab.py"
        # and never the file itself.
        _add_file(sb, name)
        sb.run()
        assert _only_mutate(sb) == [pattern]
        assert fnmatch.fnmatch(name, pattern)


class TestPyprojectEdit:
    """The pyproject.toml mutmut sees: only_mutate first under [tool.mutmut], and only one."""

    def test_only_mutate_is_the_first_key_under_the_header(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert _seen(sb) == PYPROJECT.replace(HEADER, HEADER + ONLY_CALC, 1)

    def test_several_files_are_one_array(self, sb: Sandbox):
        _add_file(sb, "src/alpha.py")
        _add_file(sb, "src/beta.py")
        sb.run()
        assert _seen(sb) == PYPROJECT.replace(
            HEADER, HEADER + 'only_mutate = ["src/alpha.py", "src/beta.py"]\n', 1
        )

    @pytest.mark.parametrize(
        "existing",
        [
            pytest.param('only_mutate = ["src/old.py"]\n', id="single-line"),
            pytest.param('only_mutate=["src/old.py"]\n', id="no-spaces"),
            pytest.param(
                'only_mutate = [\n    "src/old.py",\n    "src/older.py",\n]\n', id="multi-line"
            ),
        ],
    )
    def test_an_existing_only_mutate_is_replaced(self, sb: Sandbox, existing: str):
        _set_pyproject(
            sb,
            '[project]\nname = "demo"\n\n'
            f'{HEADER}paths_to_mutate = ["src/"]\n{existing}do_not_mutate = ["src/skip.py"]\n'
            '\n[tool.other]\nkey = "value"\n',
        )
        committed_line(sb)
        sb.run()
        assert _seen(sb) == (
            '[project]\nname = "demo"\n\n'
            f'{HEADER}{ONLY_CALC}paths_to_mutate = ["src/"]\ndo_not_mutate = ["src/skip.py"]\n'
            '\n[tool.other]\nkey = "value"\n'
        )

    @pytest.mark.parametrize(
        "header", ["[ tool.mutmut ]\n", "[tool . mutmut]\n", "[tool.mutmut]  # mutation\n"]
    )
    def test_a_header_with_spaces_or_a_comment_is_the_table(self, sb: Sandbox, header: str):
        # TOML allows both; appending a second [tool.mutmut] table would be a TOML error.
        _set_pyproject(sb, f'{header}only_mutate = ["src/old.py"]\npaths_to_mutate = ["src/"]\n')
        committed_line(sb)
        sb.run()
        assert _seen(sb) == f'{header}{ONLY_CALC}paths_to_mutate = ["src/"]\n'

    def test_an_existing_only_mutate_as_first_key_is_replaced(self, sb: Sandbox):
        _set_pyproject(sb, f'{HEADER}only_mutate = ["src/old.py"]\npaths_to_mutate = ["src/"]\n')
        committed_line(sb)
        sb.run()
        assert _seen(sb) == f'{HEADER}{ONLY_CALC}paths_to_mutate = ["src/"]\n'

    def test_a_replaced_only_mutate_leaves_one_key_and_keeps_the_others(self, sb: Sandbox):
        _set_pyproject(
            sb,
            f'{HEADER}paths_to_mutate = ["src/"]\n'
            'only_mutate = [\n    "src/old.py",\n]\ndo_not_mutate = ["src/skip.py"]\n',
        )
        committed_line(sb)
        sb.run()
        assert _seen_toml(sb) == {
            "tool": {
                "mutmut": {
                    "only_mutate": ["src/calc.py"],
                    "paths_to_mutate": ["src/"],
                    "do_not_mutate": ["src/skip.py"],
                }
            }
        }

    def test_a_comment_about_only_mutate_is_kept(self, sb: Sandbox):
        text = f'{HEADER}# only_mutate = ["src/x.py"] is set per run\npaths_to_mutate = ["src/"]\n'
        _set_pyproject(sb, text)
        committed_line(sb)
        sb.run()
        assert _seen(sb) == text.replace(HEADER, HEADER + ONLY_CALC, 1)

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(
                f'[tool.other]\nonly_mutate = ["keep.py"]\n\n{HEADER}paths_to_mutate = ["src/"]\n',
                id="other-table-first",
            ),
            pytest.param(
                f'{HEADER}paths_to_mutate = ["src/"]\n\n[tool.other]\nonly_mutate = ["keep.py"]\n',
                id="other-table-last",
            ),
        ],
    )
    def test_only_mutate_of_another_table_is_left_alone(self, sb: Sandbox, text: str):
        _set_pyproject(sb, text)
        committed_line(sb)
        sb.run()
        assert _seen(sb) == text.replace(HEADER, HEADER + ONLY_CALC, 1)

    @pytest.mark.parametrize(
        ("text", "appended"),
        [
            pytest.param(
                '[project]\nname = "demo"\n', "\n" + HEADER + ONLY_CALC, id="final-newline"
            ),
            pytest.param(
                '[project]\nname = "demo"', "\n\n" + HEADER + ONLY_CALC, id="no-final-newline"
            ),
            pytest.param("", HEADER + ONLY_CALC, id="empty-file"),
        ],
    )
    def test_without_a_mutmut_table_one_is_appended(self, sb: Sandbox, text: str, appended: str):
        _set_pyproject(sb, text)
        committed_line(sb)
        sb.run()
        assert _seen(sb) == text + appended

    def test_without_a_pyproject_one_is_written_for_the_run(self, sb: Sandbox):
        (sb.repo / "pyproject.toml").unlink()
        committed_line(sb)
        sb.run()
        assert _seen(sb) == HEADER + ONLY_CALC

    def test_the_pyproject_of_the_root_is_edited_from_a_subdirectory(self, sb: Sandbox):
        sb.write("src/pyproject.toml", PYPROJECT)
        committed_line(sb)
        sb.run(cwd=sb.repo / "src")
        assert (_seen(sb), (sb.repo / "src/pyproject.toml").read_text()) == (
            PYPROJECT.replace(HEADER, HEADER + ONLY_CALC, 1),
            PYPROJECT,
        )


RESTORED_TEXTS = [
    pytest.param(PYPROJECT, id="template"),
    pytest.param('[project]\nname = "demo"\n\n' + HEADER + "paths_to_mutate = []", id="no-newline"),
    pytest.param(PYPROJECT + "\n\n\n", id="trailing-blank-lines"),
    pytest.param('[project]\nname = "demo"\n', id="no-mutmut-table"),
    pytest.param(f'{HEADER}only_mutate = [\n    "src/old.py",\n]\n', id="existing-only-mutate"),
]


class TestPyprojectRestore:
    """pyproject.toml is back byte for byte when the script ends, however it ends."""

    @pytest.mark.parametrize("text", RESTORED_TEXTS)
    def test_restored_after_a_run_that_succeeded(self, sb: Sandbox, text: str):
        _set_pyproject(sb, text)
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert _pyproject(sb) == text.encode()

    @pytest.mark.parametrize("text", RESTORED_TEXTS)
    def test_restored_after_a_run_that_failed(self, sb: Sandbox, text: str):
        _set_pyproject(sb, text)
        sb.fake_mutmut(exit_code=1)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, _pyproject(sb)) == (1, text.encode())

    @pytest.mark.parametrize("code", [0, 1])
    def test_a_pyproject_written_for_the_run_is_removed(self, sb: Sandbox, code: int):
        (sb.repo / "pyproject.toml").unlink()
        sb.fake_mutmut(exit_code=code)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, (sb.repo / "pyproject.toml").exists()) == (code, False)

    @pytest.mark.parametrize("code", [0, 1])
    def test_no_other_file_is_left_behind(self, sb: Sandbox, code: int):
        sb.fake_mutmut(exit_code=code)
        committed_line(sb)
        before = sb.files()
        sb.run()
        assert [f for f in sb.files() if not f.startswith("mutants/")] == before

    def test_restored_when_the_script_is_terminated(self, sb: Sandbox):
        started = sb.root / "started"
        sb.fake_mutmut(started=started)
        committed_line(sb)
        code = sb.run_terminated(started)
        assert (code in (143, -15), _pyproject(sb)) == (True, PYPROJECT.encode())

    def test_a_pyproject_written_for_the_run_is_removed_when_terminated(self, sb: Sandbox):
        (sb.repo / "pyproject.toml").unlink()
        started = sb.root / "started"
        sb.fake_mutmut(started=started)
        committed_line(sb)
        code = sb.run_terminated(started)
        assert (code in (143, -15), (sb.repo / "pyproject.toml").exists()) == (True, False)

    @pytest.mark.parametrize("code", [0, 1])
    def test_no_temporary_file_is_left_behind(self, sb: Sandbox, code: int):
        tmp = sb.root / "tmp"
        tmp.mkdir()
        sb.fake_mutmut(exit_code=code)
        committed_line(sb)
        done = sb.run(TMPDIR=str(tmp))
        assert (done.returncode, sorted(tmp.iterdir())) == (code, [])

    @pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file without read permission")
    def test_no_temporary_file_is_left_behind_when_the_backup_fails(self, sb: Sandbox):
        tmp = sb.root / "tmp"
        tmp.mkdir()
        committed_line(sb)
        (sb.repo / "pyproject.toml").chmod(0)
        try:
            done = sb.run(TMPDIR=str(tmp))
        finally:
            (sb.repo / "pyproject.toml").chmod(0o644)
        # The version check passed, so the script stopped at the backup, after mktemp.
        assert (done.returncode != 0, _argvs(sb), sorted(tmp.iterdir())) == (
            True,
            [["--version"]],
            [],
        )
        assert _pyproject(sb) == PYPROJECT.encode()

    def test_untouched_when_there_is_nothing_to_mutate(self, sb: Sandbox):
        text = PYPROJECT + "# no newline at the end"
        _set_pyproject(sb, text)
        sb.run()
        assert _pyproject(sb) == text.encode()


class TestMutmutCommand:
    """`mutmut run [--max-children N] "$@"` in the repository root."""

    def test_runs_mutmut_run_without_options_by_default(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert sb.engine_call()["argv"] == ["run"]

    def test_max_children_is_passed_as_one_argument(self, sb: Sandbox):
        committed_line(sb)
        sb.run(MUTMUT_MAX_CHILDREN="4")
        assert sb.engine_call()["argv"] == ["run", "--max-children", "4"]

    def test_an_empty_max_children_is_not_passed(self, sb: Sandbox):
        committed_line(sb)
        sb.run(MUTMUT_MAX_CHILDREN="")
        assert sb.engine_call()["argv"] == ["run"]

    def test_max_children_is_text_not_shell_code(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run(MUTMUT_MAX_CHILDREN="4 $(touch PWNED) `touch PWNED`")
        assert (done.returncode, sb.pwned()) == (0, [])
        assert sb.engine_call()["argv"] == [
            "run",
            "--max-children",
            "4 $(touch PWNED) `touch PWNED`",
        ]

    def test_user_arguments_follow_unchanged(self, sb: Sandbox):
        committed_line(sb)
        user = ["src.calc.x_add__mutmut_1", "a b", "a;b", "$(touch PWNED)", "`id`", "*"]
        sb.run(*user)
        assert sb.engine_call()["argv"] == ["run", *user]

    def test_user_arguments_follow_max_children(self, sb: Sandbox):
        committed_line(sb)
        user = ["a b", "--flag"]
        sb.run(*user, MUTMUT_MAX_CHILDREN="2")
        assert sb.engine_call()["argv"] == ["run", "--max-children", "2", *user]

    def test_user_arguments_run_no_shell_code(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run("$(touch PWNED)", "`touch PWNED`", "; touch PWNED")
        assert (done.returncode, sb.pwned()) == (0, [])

    @pytest.mark.parametrize("code", [0, 1, 3])
    def test_script_exits_with_the_mutmut_exit_code(self, sb: Sandbox, code: int):
        sb.fake_mutmut(exit_code=code)
        committed_line(sb)
        assert sb.run().returncode == code

    def test_sets_no_git_config(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert sb.engine_call()["env"] == {}

    def test_does_not_check_the_git_version(self, sb: Sandbox):
        sb.fake_git_version("git version 2.30.9")
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert len(sb.run_calls()) == 1


class TestOutputFilter:
    """Records 1, 101, 201... then the last two, each once; the full output too on failure."""

    @pytest.mark.parametrize(
        ("count", "expected"),
        [
            (1, [1]),
            (2, [1, 2]),
            (3, [1, 2, 3]),
            (100, [1, 99, 100]),
            (101, [1, 101, 100]),
            (102, [1, 101, 102]),
            (250, [1, 101, 201, 249, 250]),
        ],
    )
    def test_prints_every_hundredth_record_and_the_last_two(
        self, sb: Sandbox, count: int, expected: list[int]
    ):
        sb.fake_mutmut(records=frames(count))
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert _frames_printed(done.stdout) == [f"frame {i}" for i in expected]

    @pytest.mark.parametrize(
        ("sep", "end"),
        [
            pytest.param("\n", "\n", id="newlines"),
            pytest.param("\r", "\r", id="carriage-returns"),
            pytest.param("\r\n", "\r\n", id="crlf"),
            pytest.param("\r\r\n", "\n", id="runs-of-separators"),
        ],
    )
    def test_records_split_on_any_run_of_newlines_and_carriage_returns(
        self, sb: Sandbox, sep: str, end: str
    ):
        sb.fake_mutmut(records=frames(250), sep=sep, end=end)
        committed_line(sb)
        done = sb.run()
        assert _frames_printed(done.stdout) == [
            "frame 1",
            "frame 101",
            "frame 201",
            "frame 249",
            "frame 250",
        ]

    def test_mutmut_stderr_is_filtered_to_stdout_too(self, sb: Sandbox):
        sb.fake_mutmut(records=frames(250), stream="stderr")
        committed_line(sb)
        done = sb.run()
        assert (_frames_printed(done.stdout), _frames_printed(done.stderr)) == (
            ["frame 1", "frame 101", "frame 201", "frame 249", "frame 250"],
            [],
        )

    @pytest.mark.parametrize(("count", "code"), [(3, 1), (250, 3)])
    def test_on_failure_the_full_output_follows_the_filtered_one(
        self, sb: Sandbox, count: int, code: int
    ):
        sb.fake_mutmut(records=frames(count), sep="\r", end="\n", exit_code=code)
        committed_line(sb)
        done = sb.run()
        filtered = {3: [1, 2, 3], 250: [1, 101, 201, 249, 250]}[count]
        assert done.returncode == code
        assert _frames_printed(done.stdout) == [f"frame {i}" for i in filtered] + frames(count)


class TestEmptyMeta:
    """After a run that succeeded with no *.py.meta in the report, one empty .meta is written."""

    def test_written_for_the_changed_file(self, sb: Sandbox):
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert sb.files(sb.repo / "mutants") == ["src/calc.py.meta"]
        assert (sb.repo / "mutants/src/calc.py.meta").read_bytes() == b""

    def test_written_for_the_first_changed_file_in_git_order(self, sb: Sandbox):
        _add_file(sb, "src/alpha.py")
        _add_file(sb, "src/Zeta.py")
        sb.run()
        assert sb.files(sb.repo / "mutants") == ["src/Zeta.py.meta"]

    def test_written_under_a_custom_report_directory(self, sb: Sandbox):
        committed_line(sb)
        sb.run(MUTATION_REPORT="build/mut")
        assert (sb.files(sb.repo / "build/mut"), (sb.repo / "mutants").exists()) == (
            ["src/calc.py.meta"],
            False,
        )

    def test_written_under_the_root_from_a_subdirectory(self, sb: Sandbox):
        committed_line(sb)
        sb.run(cwd=sb.repo / "src")
        assert _metas(sb) == ["mutants/src/calc.py.meta"]

    def test_replaces_an_old_report(self, sb: Sandbox):
        sb.plant_report()
        committed_line(sb)
        sb.run()
        assert sb.files(sb.repo / "mutants") == ["src/calc.py.meta"]

    @pytest.mark.parametrize("name", AWKWARD_NAMES)
    def test_written_for_an_awkward_name(self, sb: Sandbox, name: str):
        _add_file(sb, name)
        sb.run()
        assert sb.files(sb.repo / "mutants") == [f"{name}.meta"]

    def test_not_written_when_mutmut_wrote_one(self, sb: Sandbox):
        sb.fake_mutmut(metas=("mutants/src/calc.py.meta",))
        committed_line(sb)
        sb.run()
        assert (sb.repo / "mutants/src/calc.py.meta").read_text() == "meta\n"
        assert sb.files(sb.repo / "mutants") == ["src/calc.py.meta"]

    def test_not_written_when_one_is_deeper_in_the_report(self, sb: Sandbox):
        sb.fake_mutmut(metas=("mutants/src/sub/deep.py.meta",))
        committed_line(sb)
        sb.run()
        assert sb.files(sb.repo / "mutants") == ["src/sub/deep.py.meta"]

    def test_written_when_the_report_holds_only_other_files(self, sb: Sandbox):
        sb.fake_mutmut(metas=("mutants/notes.meta", "mutants/src/calc.py"))
        committed_line(sb)
        sb.run()
        assert sb.files(sb.repo / "mutants") == ["notes.meta", "src/calc.py", "src/calc.py.meta"]

    @pytest.mark.parametrize("code", [1, 3])
    def test_never_written_after_a_failed_run(self, sb: Sandbox, code: int):
        sb.fake_mutmut(exit_code=code)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, _metas(sb)) == (code, [])

    @pytest.mark.parametrize("change", [no_commit, committed_line], ids=["nothing", "engine"])
    def test_never_written_when_mutmut_did_not_run(self, sb: Sandbox, change: Any):
        sb.fake_mutmut(version="mutmut, version 3.8.2\n")
        change(sb)
        sb.run()
        assert _metas(sb) == []


REFUSED_REPORTS = [
    pytest.param("ABSOLUTE", id="absolute"),
    pytest.param(".", id="dot"),
    pytest.param("..", id="dot-dot"),
    pytest.param("../outside", id="leading-dot-dot"),
    pytest.param("mutants/../src", id="inner-dot-dot"),
    pytest.param("mutants/..", id="trailing-dot-dot"),
    # rm and find would read it as an option.
    pytest.param("-mutants", id="leading-dash"),
]


class TestReportPath:
    """MUTATION_REPORT is removed recursively: a path that reaches past it is refused."""

    def _decoys(self, sb: Sandbox) -> list[bool]:
        return [
            (sb.root / "absolute/keep.txt").exists(),
            (sb.root / "outside/keep.txt").exists(),
            (sb.repo / "README.md").exists(),
            (sb.repo / "src/calc.py").exists(),
        ]

    def _refuse(self, sb: Sandbox, value: str, **env: str | None):
        for decoy in ("absolute", "outside"):
            (sb.root / decoy).mkdir()
            (sb.root / decoy / "keep.txt").write_text("keep\n")
        if value == "ABSOLUTE":
            value = str(sb.root / "absolute")
        return sb.run(MUTATION_REPORT=value, **env)

    @pytest.mark.parametrize("value", REFUSED_REPORTS)
    def test_refused_and_nothing_deleted(self, sb: Sandbox, value: str):
        committed_line(sb)
        done = self._refuse(sb, value)
        assert (done.returncode, sb.calls(), self._decoys(sb)) == (1, [], [True] * 4)
        assert "MUTATION_REPORT" in done.stderr

    @pytest.mark.parametrize("value", REFUSED_REPORTS)
    def test_refused_with_nothing_to_mutate(self, sb: Sandbox, value: str):
        done = self._refuse(sb, value)
        assert (done.returncode, "nothing to mutate" in done.stdout) == (1, False)

    def test_refused_before_the_base_is_checked(self, sb: Sandbox):
        done = self._refuse(sb, "..", MUTATION_BASE=None)
        assert (done.returncode, "MUTATION_REPORT" in done.stderr) == (1, True)

    @pytest.mark.parametrize("value", ["..mutants", "out/..mutants", "mutants..", "./mutants"])
    def test_dots_inside_a_name_are_accepted(self, sb: Sandbox, value: str):
        sb.plant_report(value)
        committed_line(sb)
        done = sb.run(MUTATION_REPORT=value)
        assert done.returncode == 0, done.stderr
        assert (sb.files(sb.repo / value), len(sb.run_calls())) == (["src/calc.py.meta"], 1)
