"""Tests of scripts/mutation/stryker.sh only: the Stryker binary, the files and line ranges in
`--mutate`, the reporters and the command.

The shared contract runs in tests/test_mutation_scripts.py; the harness is in
tests/mutation_script_harness.py. The fake Stryker sits at node_modules/.bin/stryker inside the
sandbox repository and records its arguments.

StrykerJS mutation ranges (https://stryker-mutator.io/docs/stryker-js/configuration/#mutate-string,
docs/configuration.md in stryker-mutator/stryker-js): "It is possible to specify exactly which
code blocks to mutate by means of a _mutation range_. This can be done postfixing your file with
`:startLine[:startColumn]-endLine[:endColumn]`." and "`"src/app.js:1-11"` will mutate lines 1
through 11 inside app.js." Lines count from 1 and the end line is included, so a hunk that adds
lines c to c+n-1 gives `file:c-(c+n-1)`, and one added line c gives `file:c-c`.
"""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import sys

import pytest

from tests.mutation_script_harness import (
    ADDED_JS,
    CALC_JS,
    STRYKER,
    Sandbox,
    ScriptSpec,
    assert_nothing_to_mutate,
    binary_source_file,
    committed_deletion,
    committed_line,
    delete_line,
    deleted_file,
    file_outside_src,
    file_under_a_nested_src,
    modified_line,
    moved_unchanged,
    nested_file_under_src,
    no_commit,
    same_path,
    uncommitted_line,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the mutation scripts are bash")

REPORTERS = "json,clear-text"
PACKAGE = "@stryker-mutator/core"
# The range of the line committed_line appends to the seven lines of src/calc.js.
APPENDED = "src/calc.js:8-8"
EXTENSIONS = ["js", "cjs", "mjs", "jsx", "ts", "cts", "mts", "tsx", "vue", "svelte"]

# Names git quotes in its default diff output, or that a shell would read as code or a glob.
AWKWARD_NAMES = [
    pytest.param("src/my calc.js", id="space"),
    pytest.param("src/it's.js", id="single-quote"),
    pytest.param('src/say "hi".js', id="double-quote"),
    pytest.param("src/tab\there.js", id="tab"),
    pytest.param("src/café.js", id="non-ascii"),
    pytest.param("src/emoji_\U0001f600.ts", id="emoji"),
    pytest.param("src/`touch PWNED`.js", id="backticks"),
    pytest.param("src/a;touch PWNED.js", id="semicolon"),
    pytest.param("src/-rf.js", id="leading-dash"),
    pytest.param("src/a:1-2.js", id="colon-range"),
    pytest.param("src/a!b+c@d#e.js", id="extglob-signs-without-parentheses"),
    pytest.param("src/dir with space/deep.ts", id="space-in-directory"),
]


@pytest.fixture
def spec() -> ScriptSpec:
    return STRYKER


def _lines(count: int, start: int = 1) -> str:
    return "".join(f"export const v{i} = {i};\n" for i in range(start, start + count))


def _base_here(sb: Sandbox) -> str:
    """Commit what is there and give the commit: a test diffs against it as MUTATION_BASE."""
    sb.commit("base")
    return sb.git("rev-parse", "HEAD").strip()


def _argv(sb: Sandbox) -> list[str]:
    return sb.engine_call()["argv"]


def _mutate(sb: Sandbox) -> str:
    argv = _argv(sb)
    assert argv[:2] == ["run", "--mutate"], argv
    return argv[2]


def _ran(sb: Sandbox, done, mutate: str) -> None:
    assert done.returncode == 0, done.stderr
    assert _mutate(sb) == mutate


def _git_config(key: str, value: str) -> dict[str, str]:
    return {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": key, "GIT_CONFIG_VALUE_0": value}


def _insert_after(text: str, *rows: int, line: str = ADDED_JS) -> str:
    """`text` with `line` inserted after each of its (1-based) rows."""
    out = []
    for number, row in enumerate(text.splitlines(keepends=True), start=1):
        out.append(row)
        if number in rows:
            out.append(line)
    return "".join(out)


class TestStrykerBinary:
    """STRYKER_BIN, default node_modules/.bin/stryker from the root; never npx."""

    @pytest.mark.parametrize(
        ("where", "env"),
        [("", {}), ("src", {}), ("", {"STRYKER_BIN": ""})],
        ids=["from-the-root", "from-a-subdirectory", "empty-stryker-bin"],
    )
    def test_default_binary_is_node_modules_bin_stryker_of_the_root(
        self, sb: Sandbox, where: str, env: dict[str, str]
    ):
        committed_line(sb)
        done = sb.run(cwd=sb.repo / where, **env)
        assert done.returncode == 0, done.stderr
        call = sb.engine_call()
        assert same_path(call["cwd"], call["argv0"], sb.engine)

    def test_stryker_bin_replaces_the_default(self, sb: Sandbox):
        engine = sb.fake(sb.root / "my tools" / "stryker", engine=True)
        committed_line(sb)
        done = sb.run(STRYKER_BIN=str(engine))
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv0"] == str(engine)

    def test_stryker_bin_is_used_even_when_the_default_is_missing(self, sb: Sandbox):
        engine = sb.fake(sb.root / "elsewhere" / "stryker", engine=True)
        sb.engine.unlink()
        committed_line(sb)
        done = sb.run(STRYKER_BIN=str(engine))
        assert done.returncode == 0, done.stderr
        assert sb.engine_call()["argv0"] == str(engine)

    def test_a_relative_stryker_bin_is_found_from_the_repository_root(self, sb: Sandbox):
        sb.fake(sb.repo / "tools" / "stryker", engine=True)
        committed_line(sb)
        done = sb.run(cwd=sb.repo / "src", STRYKER_BIN="tools/stryker")
        assert done.returncode == 0, done.stderr
        call = sb.engine_call()
        assert same_path(call["cwd"], call["argv0"], sb.repo / "tools" / "stryker")

    def test_a_stryker_bin_without_a_slash_is_looked_up_on_path(self, sb: Sandbox):
        # As INFECTION_BIN, the value is a command: bash finds a bare name on PATH.
        on_path = sb.fake("stryker", engine=True)
        committed_line(sb)
        done = sb.run(STRYKER_BIN="stryker")
        assert done.returncode == 0, done.stderr
        call = sb.engine_call()
        assert same_path(call["cwd"], call["argv0"], on_path)

    @pytest.mark.parametrize(
        "value", ["{root}/no/stryker", "no-such-stryker"], ids=["path", "bare-name"]
    )
    def test_a_missing_stryker_bin_stops_the_script(self, sb: Sandbox, value: str):
        committed_line(sb)
        done = sb.run(STRYKER_BIN=value.format(root=sb.root))
        assert (done.returncode, sb.calls()) == (1, [])
        assert PACKAGE in done.stderr

    def test_a_binary_that_is_not_executable_counts_as_missing(self, sb: Sandbox):
        sb.engine.chmod(0o644)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, sb.calls()) == (1, [])
        assert PACKAGE in done.stderr

    def test_a_directory_in_place_of_the_binary_counts_as_missing(self, sb: Sandbox):
        sb.engine.unlink()
        sb.engine.mkdir()
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, sb.calls()) == (1, [])
        assert PACKAGE in done.stderr

    def test_neither_npx_nor_a_stryker_on_path_stands_in_for_a_missing_binary(self, sb: Sandbox):
        sb.fake("npx", engine=True)
        sb.fake("stryker", engine=True)
        sb.engine.unlink()
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, sb.calls()) == (1, [])
        assert PACKAGE in done.stderr

    def test_npx_is_never_called(self, sb: Sandbox):
        sb.fake("npx", engine=True)
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert [c["tool"] for c in sb.calls()] == ["stryker"]

    def test_a_missing_binary_with_nothing_to_mutate_is_not_an_error(self, sb: Sandbox):
        # As mutmut.sh: the engine is needed only when there is something to mutate.
        sb.engine.unlink()
        assert_nothing_to_mutate(sb, sb.run())

    def test_a_missing_binary_still_deletes_the_old_report(self, sb: Sandbox):
        report = sb.plant_report()
        sb.engine.unlink()
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, report.exists()) == (1, False)


class TestFileSelection:
    """The default StrykerJS extensions under MUTATION_SOURCE, without test files."""

    def test_all_default_extensions_together_in_git_order(self, sb: Sandbox):
        names = [f"src/new.{ext}" for ext in EXTENSIONS]
        for name in names:
            sb.write(name, ADDED_JS)
        sb.commit()
        _ran(sb, sb.run(), ",".join(f"{name}:1-1" for name in sorted(names)))

    def test_a_declaration_file_ends_in_ts_and_is_mutated(self, sb: Sandbox):
        # StrykerJS's default mutate pattern matches "*.d.ts" too; the contract lists "ts".
        sb.add("src/types.d.ts", "export declare const x: number;\n")
        _ran(sb, sb.run(), "src/types.d.ts:1-1")

    @pytest.mark.parametrize(
        "name",
        [
            "src/data.json",
            "src/style.css",
            "src/notes.md",
            # StrykerJS's default also mutates .html; the contract leaves it out.
            "src/page.html",
            "src/Upper.JS",
            "src/Upper.Ts",
            "src/calc.js.map",
            "src/conf.jsonc",
            "src/calc.ts.orig",
            "src/script.coffee",
            "src/noext",
            "src/js",
        ],
    )
    def test_another_extension_is_not_mutated(self, sb: Sandbox, name: str):
        sb.add(name, "x\n")
        assert_nothing_to_mutate(sb, sb.run())

    def test_another_extension_next_to_a_source_file_is_left_out(self, sb: Sandbox):
        sb.write("src/data.json", "{}\n")
        sb.write("src/page.html", "<p></p>\n")
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    def test_a_file_outside_the_sources_is_left_out(self, sb: Sandbox):
        file_outside_src(sb)
        sb.append("tests/calc.test.js")
        file_under_a_nested_src(sb)
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    @pytest.mark.parametrize("source", ["src lib", "lib src", "lib\nsrc", "src/ lib/"])
    def test_files_of_every_source_directory_in_git_order(self, sb: Sandbox, source: str):
        sb.append("src/calc.js")
        sb.append("lib/other.js")
        sb.commit()
        _ran(sb, sb.run(MUTATION_SOURCE=source), f"lib/other.js:2-2,{APPENDED}")

    def test_overlapping_source_directories_give_a_file_once(self, sb: Sandbox):
        nested_file_under_src(sb)
        _ran(sb, sb.run(MUTATION_SOURCE="src src/Sub"), "src/Sub/Deep.js:1-1")

    def test_files_come_in_git_order(self, sb: Sandbox):
        # Byte order puts "Z" before "a"; a locale-aware sort would not.
        sb.write("src/alpha.js", ADDED_JS)
        sb.write("src/Zeta.js", ADDED_JS)
        sb.write("src/sub/b.js", ADDED_JS)
        sb.commit()
        _ran(sb, sb.run(), "src/Zeta.js:1-1,src/alpha.js:1-1,src/sub/b.js:1-1")

    def test_paths_are_from_the_root_when_run_from_a_subdirectory(self, sb: Sandbox):
        committed_line(sb)
        _ran(sb, sb.run(cwd=sb.repo / "src"), APPENDED)

    def test_an_untracked_file_is_left_out(self, sb: Sandbox):
        committed_line(sb)
        sb.write("src/untracked.js", ADDED_JS)
        _ran(sb, sb.run(), APPENDED)

    def test_a_binary_file_is_left_out(self, sb: Sandbox):
        binary_source_file(sb)
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    def test_an_empty_new_file_is_nothing_to_mutate(self, sb: Sandbox):
        sb.add("src/empty.js", "")
        assert_nothing_to_mutate(sb, sb.run())

    @pytest.mark.parametrize(
        "name",
        [
            "src/calc.spec.js",
            "src/calc.Spec.ts",
            "src/calc.test.mjs",
            "src/calc.Test.tsx",
            "src/calc.spec.cjs",
            "src/calc.test.cts",
            "src/calc.spec.mts",
            "src/calc.test.jsx",
            "src/calc.test.vue",
            "src/calc.Spec.svelte",
            "src/a.b.spec.js",
            "src/deep/er/calc.test.ts",
            "src/__tests__/calc.js",
            "src/__tests__/calc.spec.js",
            "src/a/__tests__/b/c.ts",
            "src/a/b/__tests__/c.vue",
        ],
    )
    def test_a_test_file_is_not_mutated(self, sb: Sandbox, name: str):
        sb.add(name)
        assert_nothing_to_mutate(sb, sb.run())

    def test_a_tests_directory_at_the_root_is_left_out(self, sb: Sandbox):
        # With the root as the source, the path starts with "__tests__/", no "/" before it.
        sb.write("__tests__/a.js", ADDED_JS)
        sb.write("index.spec.js", ADDED_JS)
        sb.write("index.js", ADDED_JS)
        sb.commit()
        _ran(sb, sb.run(MUTATION_SOURCE="."), "index.js:1-1")

    def test_a_test_file_next_to_a_source_file_is_left_out(self, sb: Sandbox):
        sb.write("src/calc.spec.js", ADDED_JS)
        sb.write("src/__tests__/calc.js", ADDED_JS)
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    @pytest.mark.parametrize(
        "name",
        [
            # No dot before "spec" or "test": a name, not a test marker.
            "src/inspect.js",
            "src/contest.ts",
            "src/spec.js",
            "src/test.js",
            "src/latest.mjs",
            "src/a_spec.js",
            "src/a-test.js",
            # "spec" or "test" not at the end of the name.
            "src/a.spec-helper.js",
            "src/a.specs.js",
            "src/a.tests.js",
            "src/a.testing.js",
            "src/a.spec.b.js",
            # Only the first letter may be upper case.
            "src/a.SPEC.js",
            "src/a.TEST.js",
            "src/a.sPec.js",
            "src/a.tEst.js",
            # __tests__ must be a whole directory name.
            "src/__tests__.js",
            "src/my__tests__/a.js",
            "src/__tests__x/a.js",
            "src/__TESTS__/a.js",
            "src/__test__/a.js",
            # A directory name is not the file name.
            "src/a.spec/b.js",
            "src/a.test/b.ts",
        ],
    )
    def test_a_name_that_only_looks_like_a_test_is_mutated(self, sb: Sandbox, name: str):
        sb.add(name)
        _ran(sb, sb.run(), f"{name}:1-1")


class TestRanges:
    """One `file:start-end` per hunk of `git diff -U0` that adds lines, in one value."""

    def test_one_added_line_gives_a_one_line_range(self, sb: Sandbox):
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    def test_an_uncommitted_line(self, sb: Sandbox):
        uncommitted_line(sb)
        _ran(sb, sb.run(), APPENDED)

    def test_a_staged_new_file(self, sb: Sandbox):
        sb.write("src/Fresh.js", _lines(3))
        sb.git("add", "src/Fresh.js")
        _ran(sb, sb.run(), "src/Fresh.js:1-3")

    def test_several_added_lines_give_one_range(self, sb: Sandbox):
        sb.add("src/calc.js", CALC_JS + _lines(3))
        _ran(sb, sb.run(), "src/calc.js:8-10")

    @pytest.mark.parametrize("count", [4, 12])
    def test_a_new_file_gives_all_its_lines(self, sb: Sandbox, count: int):
        sb.add("src/Fresh.js", _lines(count))
        _ran(sb, sb.run(), f"src/Fresh.js:1-{count}")

    def test_a_new_file_without_a_final_newline(self, sb: Sandbox):
        sb.add("src/Fresh.js", "const a = 1;\nconst b = 2;")
        _ran(sb, sb.run(), "src/Fresh.js:1-2")

    def test_numbers_of_several_digits(self, sb: Sandbox):
        sb.write("src/big.js", _lines(12))
        base = _base_here(sb)
        sb.add("src/big.js", _lines(23))
        _ran(sb, sb.run(MUTATION_BASE=base), "src/big.js:13-23")

    def test_a_pure_deletion_hunk_gives_no_range(self, sb: Sandbox):
        # Line 6 goes, and a line is appended: the file has six lines, then the new one.
        delete_line(sb)
        sb.append("src/calc.js")
        sb.commit()
        _ran(sb, sb.run(), "src/calc.js:7-7")

    def test_a_modified_line_gives_its_new_line(self, sb: Sandbox):
        modified_line(sb)
        _ran(sb, sb.run(), "src/calc.js:2-2")

    def test_two_lines_replaced_by_three_give_the_three(self, sb: Sandbox):
        text = CALC_JS.replace(
            "export function sub(a, b) {\n  return a - b;\n",
            "// one\n// two\n// three\n",
        )
        sb.add("src/calc.js", text)
        _ran(sb, sb.run(), "src/calc.js:5-7")

    def test_two_lines_replaced_by_one_give_the_one(self, sb: Sandbox):
        text = CALC_JS.replace("export function sub(a, b) {\n  return a - b;\n", "// one\n")
        sb.add("src/calc.js", text)
        _ran(sb, sb.run(), "src/calc.js:5-5")

    def test_several_hunks_in_one_file_in_line_order(self, sb: Sandbox):
        sb.add("src/calc.js", ADDED_JS + CALC_JS + ADDED_JS)
        _ran(sb, sb.run(), "src/calc.js:1-1,src/calc.js:9-9")

    def test_hunks_one_unchanged_line_apart_stay_apart(self, sb: Sandbox):
        # With any context, git would merge the two into one hunk over the line between.
        sb.add("src/calc.js", _insert_after(CALC_JS, 1, 2))
        _ran(sb, sb.run(), "src/calc.js:2-2,src/calc.js:4-4")

    def test_hunks_of_several_lines_each(self, sb: Sandbox):
        rows = CALC_JS.splitlines(keepends=True)
        text = "".join([*rows[:2], _lines(2), *rows[2:5], _lines(3, start=10), *rows[5:]])
        sb.add("src/calc.js", text)
        _ran(sb, sb.run(), "src/calc.js:3-4,src/calc.js:8-10")

    def test_several_files(self, sb: Sandbox):
        sb.append("src/calc.js")
        sb.write("src/b.js", _lines(2))
        sb.commit()
        _ran(sb, sb.run(), f"src/b.js:1-2,{APPENDED}")

    def test_a_file_with_only_deleted_lines_is_left_out(self, sb: Sandbox):
        delete_line(sb)
        sb.add("src/added.js")
        _ran(sb, sb.run(), "src/added.js:1-1")

    def test_a_deleted_file_is_left_out(self, sb: Sandbox):
        deleted_file(sb)
        sb.add("src/added.js")
        _ran(sb, sb.run(), "src/added.js:1-1")

    def test_a_moved_and_edited_file_gives_all_its_lines_under_the_new_path(self, sb: Sandbox):
        # Rename detection off: the new path is a new file, the old one is deleted.
        moved_unchanged(sb)
        sb.append("src/Math/calc.js")
        sb.commit()
        _ran(sb, sb.run(), "src/Math/calc.js:1-8")

    def test_a_moved_file_without_edits_gives_all_its_lines_under_the_new_path(self, sb: Sandbox):
        # The shared contract mutates it; Test-Guard, with rename detection on, sees no added
        # line, so the extra mutants are never counted.
        moved_unchanged(sb)
        _ran(sb, sb.run(), "src/Math/calc.js:1-7")

    def test_a_file_moved_out_of_the_sources_is_nothing_to_mutate(self, sb: Sandbox):
        sb.git("mv", "src/calc.js", "lib/calc.js")
        sb.commit()
        assert_nothing_to_mutate(sb, sb.run())

    def test_lines_main_removed_after_the_branch_point_are_not_ranges(self, sb: Sandbox):
        # Diffed against main's tip, line 6, which main removed, would read as added.
        sb.git("checkout", "-q", "main")
        committed_deletion(sb)
        sb.git("checkout", "-q", "feature")
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    def test_a_line_main_also_added_after_the_branch_point_is_still_a_range(self, sb: Sandbox):
        # The pull request diff starts at the merge base. Diffed against main's tip, a file
        # both sides changed the same way shows no change, and its range would be lost.
        sb.git("checkout", "-q", "main")
        sb.append(STRYKER.main)
        # Another message, or the two commits would be one and the same.
        sb.commit("main adds the same line")
        sb.git("checkout", "-q", "feature")
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    def test_a_line_that_starts_with_plus_signs(self, sb: Sandbox):
        # Shown as "+++ b/evil.js": a parser of file headers would take it for one.
        sb.add("src/calc.js", CALC_JS + "++ b/evil.js\n")
        _ran(sb, sb.run(), APPENDED)

    def test_an_added_line_that_looks_like_a_hunk_header(self, sb: Sandbox):
        sb.add("src/calc.js", CALC_JS + "@@ -1 +50,3 @@\n")
        _ran(sb, sb.run(), APPENDED)

    def test_a_function_context_that_looks_like_a_hunk_header(self, sb: Sandbox):
        # git puts the nearest line that starts with a letter after the hunk header:
        # "@@ -3,0 +4 @@ export const s = "@@ -1 +90,9 @@";".
        sb.write("src/ctx.js", 'export const s = "@@ -1 +90,9 @@";\n  // a\n  // b\n')
        base = _base_here(sb)
        sb.append("src/ctx.js", "  // c\n")
        sb.commit()
        _ran(sb, sb.run(MUTATION_BASE=base), "src/ctx.js:4-4")

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("color.diff", "always"),
            ("color.ui", "always"),
            ("diff.noprefix", "true"),
            ("diff.mnemonicPrefix", "true"),
            ("diff.interHunkContext", "10"),
            ("diff.context", "5"),
            ("diff.external", "touch PWNED"),
        ],
    )
    def test_the_user_git_config_does_not_change_the_ranges(
        self, sb: Sandbox, key: str, value: str
    ):
        sb.add("src/calc.js", _insert_after(CALC_JS, 1, 3))
        done = sb.run(**_git_config(key, value))
        _ran(sb, done, "src/calc.js:2-2,src/calc.js:5-5")
        assert sb.pwned() == []

    def test_a_textconv_filter_does_not_change_the_ranges(self, sb: Sandbox):
        # A textconv filter that doubles every line would move the hunks to lines 3-4 and 9-10.
        sb.write(".git/info/attributes", "*.js diff=double\n")
        sb.add("src/calc.js", _insert_after(CALC_JS, 1, 3))
        done = sb.run(**_git_config("diff.double.textconv", "sed p"))
        _ran(sb, done, "src/calc.js:2-2,src/calc.js:5-5")

    @pytest.mark.parametrize("name", AWKWARD_NAMES)
    def test_an_awkward_path_is_passed_exactly(self, sb: Sandbox, name: str):
        sb.add(name, _lines(2))
        _ran(sb, sb.run(), f"{name}:1-2")
        assert sb.pwned() == []

    @pytest.mark.parametrize(
        ("name", "sent"),
        [
            ("src/*.js", "src/[*].js"),
            ("src/?.js", "src/[?].js"),
            ("src/[ab].js", "src/[[]ab[]].js"),
            ("src/a].js", "src/a[]].js"),
            ("src/[id]/page.tsx", "src/[[]id[]]/page.tsx"),
            ("src/[...slug]/page.tsx", "src/[[]...slug[]]/page.tsx"),
            ("src/(group)/page.tsx", "src/[(]group[)]/page.tsx"),
            ("src/{x}.js", "src/[{]x[}].js"),
            ("src/{1..3}.js", "src/[{]1..3[}].js"),
            ("src/!(a).js", "src/![(]a[)].js"),
            ("src/:(glob)a.js", "src/:[(]glob[)]a.js"),
            ("src/$(touch PWNED).js", "src/$[(]touch PWNED[)].js"),
        ],
        ids=str,
    )
    def test_a_path_with_glob_characters_gives_only_its_own_lines(
        self, sb: Sandbox, name: str, sent: str
    ):
        # As a git pathspec, the name would also match src/a.js and take its hunks; as a
        # StrykerJS glob, it would too, and StrykerJS refuses a range on a glob. Each glob
        # character goes in a class of its own, which minimatch reads as that character.
        sb.write(name, ADDED_JS)
        sb.write("src/a.js", _lines(2))
        sb.commit()
        ranges = {name: f"{sent}:1-1", "src/a.js": "src/a.js:1-2"}
        _ran(sb, sb.run(), ",".join(ranges[path] for path in sorted(ranges)))
        assert sb.pwned() == []

    @pytest.mark.parametrize(
        ("name", "sent"), [("!a.js", "./!a.js"), ("!(a).js", "./![(]a[)].js")], ids=str
    )
    def test_a_path_that_starts_with_a_bang_goes_behind_dot_slash(
        self, sb: Sandbox, name: str, sent: str
    ):
        # A mutate entry that starts with "!" is an exclusion for StrykerJS.
        sb.add(name, ADDED_JS)
        _ran(sb, sb.run(MUTATION_SOURCE="."), f"{sent}:1-1")


class TestComma:
    """--mutate splits on commas, and StrykerJS reads a backslash as "/": a path with either
    that would go in --mutate stops the script."""

    @pytest.mark.parametrize("name", ["src/a,b.js", "src/x,y/a.ts", "src/,.js"])
    def test_a_changed_path_with_a_comma_stops_the_script(self, sb: Sandbox, name: str):
        # Without the binary: the comma stops the script before it is looked for.
        sb.engine.unlink()
        sb.add(name)
        done = sb.run()
        assert (done.returncode, sb.calls()) == (1, [])
        assert name in done.stderr
        assert "comma" in done.stderr.lower()

    def test_a_comma_stops_the_script_next_to_other_ranges(self, sb: Sandbox):
        sb.write("src/a,b.js", ADDED_JS)
        committed_line(sb)
        done = sb.run()
        assert (done.returncode, sb.calls()) == (1, [])
        assert "src/a,b.js" in done.stderr

    @pytest.mark.parametrize("name", ["src/back\\slash.js", "src/a\\*.js", "src/x\\y/a.ts"])
    def test_a_changed_path_with_a_backslash_stops_the_script(self, sb: Sandbox, name: str):
        sb.engine.unlink()
        sb.add(name)
        done = sb.run()
        assert (done.returncode, sb.calls()) == (1, [])
        assert name in done.stderr
        assert "backslash" in done.stderr

    def test_a_backslash_in_a_path_that_is_not_mutated_is_ignored(self, sb: Sandbox):
        sb.write("src/a\\b.spec.js", ADDED_JS)
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    def test_a_comma_still_deletes_the_old_report(self, sb: Sandbox):
        report = sb.plant_report()
        sb.add("src/a,b.js")
        assert (sb.run().returncode, report.exists()) == (1, False)

    @pytest.mark.parametrize(
        "name",
        ["src/a,b.spec.js", "src/__tests__/a,b.js", "src/a,b.json", "lib/a,b.js", "x,y/a.js"],
    )
    def test_a_comma_in_a_path_that_is_not_mutated_is_ignored(self, sb: Sandbox, name: str):
        sb.write(name, ADDED_JS)
        committed_line(sb)
        _ran(sb, sb.run(), APPENDED)

    def test_a_comma_in_a_file_with_only_deleted_lines_is_ignored(self, sb: Sandbox):
        sb.write("src/a,b.js", _lines(2))
        base = _base_here(sb)
        sb.add("src/a,b.js", _lines(1))
        committed_line(sb)
        _ran(sb, sb.run(MUTATION_BASE=base), APPENDED)

    def test_a_comma_in_a_deleted_file_is_ignored(self, sb: Sandbox):
        sb.write("src/a,b.js", _lines(2))
        base = _base_here(sb)
        sb.git("rm", "-q", "src/a,b.js")
        committed_line(sb)
        _ran(sb, sb.run(MUTATION_BASE=base), APPENDED)


class TestReporters:
    """--reporters "$STRYKER_REPORTERS", default json,clear-text."""

    @pytest.mark.parametrize(
        ("env", "expected"),
        [
            pytest.param({}, REPORTERS, id="default"),
            pytest.param({"STRYKER_REPORTERS": ""}, REPORTERS, id="empty-means-default"),
            pytest.param({"STRYKER_REPORTERS": "json"}, "json", id="json"),
            pytest.param(
                {"STRYKER_REPORTERS": "json,html,progress"}, "json,html,progress", id="several"
            ),
            pytest.param({"STRYKER_REPORTERS": " json , dots "}, " json , dots ", id="spaces"),
        ],
    )
    def test_stryker_reporters_is_passed_verbatim(
        self, sb: Sandbox, env: dict[str, str], expected: str
    ):
        committed_line(sb)
        sb.run(**env)
        assert _argv(sb)[3:5] == ["--reporters", expected]

    def test_stryker_reporters_is_text_not_shell_code(self, sb: Sandbox):
        value = "json $(touch PWNED) `touch PWNED` ; touch PWNED *"
        committed_line(sb)
        done = sb.run(STRYKER_REPORTERS=value)
        assert (done.returncode, sb.pwned()) == (0, [])
        assert _argv(sb)[3:5] == ["--reporters", value]


class TestStrykerCommand:
    """`"$STRYKER_BIN" run --mutate <ranges> --reporters <reporters> "$@"` in the root."""

    def test_the_full_command(self, sb: Sandbox):
        committed_line(sb)
        sb.run()
        assert _argv(sb) == ["run", "--mutate", APPENDED, "--reporters", REPORTERS]

    def test_the_full_command_with_several_ranges_and_reporters(self, sb: Sandbox):
        sb.write("src/b.js", _lines(2))
        committed_line(sb)
        sb.run(STRYKER_REPORTERS="json")
        assert _argv(sb) == [
            "run",
            "--mutate",
            f"src/b.js:1-2,{APPENDED}",
            "--reporters",
            "json",
        ]

    def test_user_arguments_follow_unchanged_and_last(self, sb: Sandbox):
        committed_line(sb)
        user = [
            "--concurrency",
            "2",
            "a b",
            "a; touch PWNED",
            "$(touch PWNED)",
            "`touch PWNED`",
            "*",
            "",
            "-m",
            "x",
        ]
        done = sb.run(*user)
        assert (done.returncode, sb.pwned()) == (0, [])
        assert _argv(sb) == ["run", "--mutate", APPENDED, "--reporters", REPORTERS, *user]

    @pytest.mark.parametrize("code", [0, 1, 3, 125])
    def test_script_exits_with_the_stryker_exit_code(self, sb: Sandbox, code: int):
        sb.fake(sb.engine, engine=True, exit_code=code)
        committed_line(sb)
        assert sb.run().returncode == code

    def test_stryker_output_reaches_stdout_and_stderr_as_it_is(self, sb: Sandbox):
        sb.engine.write_text("#!/bin/sh\necho 'to stdout'\necho 'to stderr' >&2\nexit 0\n")
        committed_line(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert ("to stdout" in done.stdout, "to stderr" in done.stdout) == (True, False)
        assert ("to stderr" in done.stderr, "to stdout" in done.stderr) == (True, False)

    def test_stryker_runs_in_the_repository_root_with_stryker_bin(self, sb: Sandbox):
        engine = sb.fake(sb.root / "my tools" / "stryker", engine=True)
        committed_line(sb)
        sb.run(cwd=sb.repo / "src", STRYKER_BIN=str(engine))
        assert same_path(sb.engine_call()["cwd"], ".", sb.repo)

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


class TestStrykerReport:
    """MUTATION_REPORT, default reports/mutation/mutation.json: deleted, never written."""

    def test_other_files_next_to_the_report_are_kept(self, sb: Sandbox):
        html = sb.repo / "reports" / "mutation" / "mutation.html"
        sb.plant_report()
        sb.write("reports/mutation/mutation.html", "<html></html>\n")
        committed_line(sb)
        sb.run()
        assert sb.files(sb.repo / "reports") == ["mutation/mutation.html"]
        assert html.read_text() == "<html></html>\n"

    @pytest.mark.parametrize("change", [no_commit, committed_line], ids=["nothing", "engine"])
    def test_the_script_never_writes_a_report(self, sb: Sandbox, change):
        change(sb)
        done = sb.run()
        assert done.returncode == 0, done.stderr
        assert (sb.repo / "reports").exists() is False

    def test_mutation_report_replaces_the_default(self, sb: Sandbox):
        custom = sb.plant_report("out/stryker.json")
        default = sb.plant_report()
        committed_line(sb)
        sb.run(MUTATION_REPORT="out/stryker.json")
        assert (custom.exists(), default.exists()) == (False, True)

    def test_a_report_name_that_reads_as_an_option_is_deleted(self, sb: Sandbox):
        report = sb.plant_report("-f")
        done = sb.run(MUTATION_REPORT="-f")
        assert (done.returncode, report.exists(), (sb.repo / "README.md").exists()) == (
            0,
            False,
            True,
        )


class TestStrykerShellSafety:
    """STRYKER_BIN is a command name, never shell code."""

    @pytest.mark.parametrize(
        "value", ["$(touch PWNED)", "`touch PWNED`", "x; touch PWNED", "x && touch PWNED"]
    )
    def test_shell_code_in_stryker_bin_is_not_run(self, sb: Sandbox, value: str):
        committed_line(sb)
        done = sb.run(STRYKER_BIN=value)
        assert (done.returncode, sb.pwned(), sb.calls()) == (1, [], [])
        assert PACKAGE in done.stderr

    def test_a_glob_in_stryker_bin_is_not_expanded(self, sb: Sandbox):
        # Expanded, "node_modules/.bin/stryk*" would name the fake and run it.
        committed_line(sb)
        done = sb.run(STRYKER_BIN="node_modules/.bin/stryk*")
        assert (done.returncode, sb.calls()) == (1, [])
