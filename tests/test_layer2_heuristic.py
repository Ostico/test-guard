# pyright: reportPrivateUsage=false
"""Tests for Layer 2 — file-matching heuristic."""

import pytest

from src.config import _DEFAULT_TEST_PATTERNS
from src.layer2_heuristic import (
    _is_excluded,
    _is_test_file,
    _match_test_file,
    _match_test_files,
    _matches_source_pattern,
    run_layer2,
)
from src.models import Verdict

_PY_PATTERNS = {
    "python": {"src_pattern": "**/*.py", "test_template": "tests/test_{name}.py"},
}


class TestIsExcluded:
    def test_markdown_excluded(self):
        assert _is_excluded("README.md", ["*.md", "docs/**"]) is True

    def test_migration_excluded(self):
        assert _is_excluded("migrations/001_init.sql", ["migrations/**"]) is True

    def test_source_not_excluded(self):
        assert _is_excluded("src/auth.py", ["*.md", "docs/**"]) is False

    def test_empty_patterns(self):
        assert _is_excluded("anything.py", []) is False


class TestMatchTestFile:
    def test_python_convention(self):
        result = _match_test_file(
            "src/auth.py",
            all_repo_files=["tests/test_auth.py", "src/auth.py"],
            patterns=_PY_PATTERNS,
        )
        assert result == "tests/test_auth.py"

    def test_php_convention(self):
        result = _match_test_file(
            "lib/Model/User.php",
            all_repo_files=["tests/Model/UserTest.php", "lib/Model/User.php"],
            patterns={"php": {"src_pattern": "**/*.php", "test_template": "**/{name}Test.php"}},
        )
        assert result == "tests/Model/UserTest.php"

    def test_no_match_found(self):
        result = _match_test_file(
            "src/billing.py",
            all_repo_files=["src/billing.py", "tests/test_auth.py"],
            patterns=_PY_PATTERNS,
        )
        assert result is None

    def test_test_file_is_not_matched_against_itself(self):
        result = _match_test_file(
            "tests/test_auth.py",
            all_repo_files=["tests/test_auth.py"],
            patterns=_PY_PATTERNS,
        )
        assert result is None

    def test_returns_none_when_source_matches_no_language_pattern(self):
        result = _match_test_file(
            "src/custom.xyz",
            all_repo_files=["src/custom.xyz", "tests/test_custom.xyz"],
            patterns=_PY_PATTERNS,
        )
        assert result is None


class TestMatchTestFiles:
    def test_returns_all_matching_tests(self):
        # A source with a unit + integration test, matched by a glob template.
        repo = [
            "src/Foo.php",
            "tests/FooTest.php",
            "tests/FooIntegrationTest.php",
        ]
        patterns = {"php": {"src_pattern": "**/*.php",
                            "test_template": "**/{name}*Test.php"}}
        result = _match_test_files("src/Foo.php", repo, patterns)
        assert "tests/FooTest.php" in result
        assert "tests/FooIntegrationTest.php" in result
        assert len(result) == 2

    def test_singular_wrapper_returns_first_match(self):
        repo = ["src/Foo.php", "tests/FooTest.php", "tests/FooIntegrationTest.php"]
        patterns = {"php": {"src_pattern": "**/*.php",
                            "test_template": "**/{name}*Test.php"}}
        result = _match_test_file("src/Foo.php", repo, patterns)
        assert result == _match_test_files("src/Foo.php", repo, patterns)[0]

    def test_no_match_returns_empty(self):
        patterns = {"php": {"src_pattern": "**/*.php",
                            "test_template": "**/{name}Test.php"}}
        assert _match_test_files("src/foo.php", ["src/foo.php"], patterns) == []


class TestIsTestFile:
    def test_detects_tests_suffix_for_dotnet(self):
        patterns = {
            "csharp": {"src_pattern": "**/*.cs", "test_template": "tests/{name}Tests.cs"},
        }
        assert _is_test_file("src/AuthTests.cs", patterns) is True

    def test_detects_dot_test_pattern(self):
        patterns = {
            "typescript": {"src_pattern": "**/*.ts", "test_template": "**/{name}.test.tsx"},
        }
        assert _is_test_file("src/Auth.test.tsx", patterns) is True

    def test_detects_dot_spec_pattern(self):
        patterns = {
            "typescript": {"src_pattern": "**/*.ts", "test_template": "**/{name}.spec.ts"},
        }
        assert _is_test_file("src/Auth.spec.ts", patterns) is True

    def test_detects_underscore_test_suffix(self):
        patterns = {
            "go": {"src_pattern": "**/*.go", "test_template": "**/{name}_test.go"},
        }
        assert _is_test_file("src/auth_test.go", patterns) is True

    def test_detects_underscore_spec_suffix(self):
        patterns = {
            "ruby": {"src_pattern": "**/*.rb", "test_template": "spec/{name}_spec.rb"},
        }
        assert _is_test_file("lib/auth_spec.rb", patterns) is True

    def test_detects_spec_suffix_for_scala(self):
        patterns = {
            "scala": {"src_pattern": "**/*.scala", "test_template": "**/{name}Spec.scala"},
        }
        assert _is_test_file("src/AuthSpec.scala", patterns) is True

    def test_detects_dunder_tests_directory(self):
        patterns = {
            "javascript": {"src_pattern": "**/*.js", "test_template": "__tests__/{name}.js"},
        }
        assert _is_test_file("__tests__/Auth.js", patterns) is True


class TestMatchesSourcePattern:
    """Files whose extension is not in any supported language should not be analyzed."""

    def test_python_file_matches(self):
        assert _matches_source_pattern("src/auth.py", _PY_PATTERNS) is True

    def test_php_file_matches(self):
        php = {"php": {"src_pattern": "**/*.php", "test_template": "**/{name}Test.php"}}
        assert _matches_source_pattern("lib/Model/User.php", php) is True

    def test_neon_file_does_not_match(self):
        assert _matches_source_pattern("phpstan.neon", _PY_PATTERNS) is False

    def test_file_without_extension_does_not_match(self):
        assert _matches_source_pattern("docker", _PY_PATTERNS) is False

    def test_dockerfile_does_not_match(self):
        assert _matches_source_pattern("docker/Dockerfile", _PY_PATTERNS) is False

    def test_neon_baseline_does_not_match(self):
        assert _matches_source_pattern("phpstan-baseline.neon", _PY_PATTERNS) is False


class TestRunLayer2:
    def test_all_files_covered(self):
        result = run_layer2(
            changed_files=["src/auth.py", "tests/test_auth.py"],
            all_repo_files=["src/auth.py", "tests/test_auth.py"],
            patterns=_PY_PATTERNS,
            exclude_patterns=["*.md"],
        )
        assert result.verdict == Verdict.PASS
        assert len(result.file_verdicts) == 1
        assert result.file_verdicts[0].matched_test == "tests/test_auth.py"

    def test_missing_test_file(self):
        result = run_layer2(
            changed_files=["src/billing.py"],
            all_repo_files=["src/billing.py"],
            patterns=_PY_PATTERNS,
            exclude_patterns=["*.md"],
        )
        assert result.verdict == Verdict.FAIL
        assert len(result.file_verdicts) == 1
        assert result.file_verdicts[0].file == "src/billing.py"
        assert result.file_verdicts[0].matched_test is None

    def test_excluded_files_skip(self):
        result = run_layer2(
            changed_files=["README.md", "migrations/001.sql"],
            all_repo_files=["README.md", "migrations/001.sql"],
            patterns=_PY_PATTERNS,
            exclude_patterns=["*.md", "migrations/**"],
        )
        assert result.verdict == Verdict.PASS

    def test_mixed_covered_and_missing(self):
        result = run_layer2(
            changed_files=["src/auth.py", "src/billing.py", "tests/test_auth.py"],
            all_repo_files=["src/auth.py", "src/billing.py", "tests/test_auth.py"],
            patterns=_PY_PATTERNS,
            exclude_patterns=[],
        )
        assert result.verdict == Verdict.FAIL
        verdicts_by_file = {fv.file: fv.verdict for fv in result.file_verdicts}
        assert verdicts_by_file["src/auth.py"] == Verdict.PASS
        assert verdicts_by_file["src/billing.py"] == Verdict.FAIL

    def test_unrecognized_extensions_are_silently_skipped(self):
        result = run_layer2(
            changed_files=["phpstan.neon", "docker", "src/auth.py"],
            all_repo_files=["phpstan.neon", "docker", "src/auth.py"],
            patterns=_PY_PATTERNS,
            exclude_patterns=[],
        )
        # Only auth.py (recognized .py source) should appear in verdicts
        assert len(result.file_verdicts) == 1
        assert result.file_verdicts[0].file == "src/auth.py"

    def test_config_js_excluded_by_default_patterns(self):
        from src.config import _DEFAULT_EXCLUDE

        default_patterns = [p.strip() for p in _DEFAULT_EXCLUDE.split(",") if p.strip()]
        js_patterns = {
            "js": {"src_pattern": "**/*.js", "test_template": "**/{name}.test.js"},
        }
        result = run_layer2(
            changed_files=["jest.config.js", "src/app.js"],
            all_repo_files=["jest.config.js", "src/app.js"],
            patterns=js_patterns,
            exclude_patterns=default_patterns,
        )
        # jest.config.js should be excluded, only app.js in verdicts
        assert len(result.file_verdicts) == 1
        assert result.file_verdicts[0].file == "src/app.js"

    def test_python_config_files_excluded_by_default_patterns(self):
        from src.config import _DEFAULT_EXCLUDE

        default_patterns = [p.strip() for p in _DEFAULT_EXCLUDE.split(",") if p.strip()]
        result = run_layer2(
            changed_files=["conftest.py", "setup.py", "src/auth.py"],
            all_repo_files=["conftest.py", "setup.py", "src/auth.py"],
            patterns=_PY_PATTERNS,
            exclude_patterns=default_patterns,
        )
        # conftest.py and setup.py should be excluded
        assert len(result.file_verdicts) == 1
        assert result.file_verdicts[0].file == "src/auth.py"

    def test_rust_build_script_excluded_by_default_patterns(self):
        from src.config import _DEFAULT_EXCLUDE

        default_patterns = [p.strip() for p in _DEFAULT_EXCLUDE.split(",") if p.strip()]
        rs_patterns = {
            "rust": {"src_pattern": "**/*.rs", "test_template": "tests/{name}.rs"},
        }
        result = run_layer2(
            changed_files=["build.rs", "src/lib.rs"],
            all_repo_files=["build.rs", "src/lib.rs"],
            patterns=rs_patterns,
            exclude_patterns=default_patterns,
        )
        assert len(result.file_verdicts) == 1
        assert result.file_verdicts[0].file == "src/lib.rs"

    def test_ambiguous_files_collected(self):
        result = run_layer2(
            changed_files=["src/auth.py"],
            all_repo_files=["src/auth.py", "tests/test_auth.py"],
            patterns=_PY_PATTERNS,
            exclude_patterns=[],
        )
        assert result.file_verdicts[0].verdict == Verdict.WARNING
        assert result.file_verdicts[0].matched_test == "tests/test_auth.py"


class TestExclusionByFilenameOnly:
    def test_bare_filename_pattern_excludes_the_file_in_any_directory(self):
        assert _is_excluded("tests/unit/conftest.py", ["conftest.py"]) is True

    def test_bare_filename_pattern_does_not_exclude_a_different_file(self):
        assert _is_excluded("tests/unit/helpers.py", ["conftest.py"]) is False


# (marker in the test template, template, a file that follows that convention)
_CONVENTIONS: list[tuple[str, str, str]] = [
    ("test_{name}", "tests/test_{name}.py", "tests/test_auth.py"),
    ("{name}Test", "**/{name}Test.java", "src/AuthTest.java"),
    ("{name}Tests", "**/{name}Tests.cs", "src/AuthTests.cs"),
    ("{name}.test", "**/{name}.test.js", "src/auth.test.js"),
    ("{name}.spec", "**/{name}.spec.ts", "src/auth.spec.ts"),
    ("{name}_test", "**/{name}_test.go", "src/auth_test.go"),
    ("{name}_spec", "**/{name}_spec.rb", "lib/auth_spec.rb"),
    ("{name}Spec", "**/{name}Spec.scala", "src/AuthSpec.scala"),
    ("__tests__/", "**/__tests__/{name}.js", "src/__tests__/auth.js"),
]
_IDS = [c[0] for c in _CONVENTIONS]
_NO_CONVENTION: dict[str, dict[str, str]] = {
    "other": {"src_pattern": "**/*", "test_template": "**/{name}.zzz"}
}


class TestTestFileRecognition:
    @pytest.mark.parametrize(("marker", "template", "path"), _CONVENTIONS, ids=_IDS)
    def test_file_following_a_configured_convention_is_a_test_file(
        self, marker: str, template: str, path: str
    ):
        patterns = {"lang": {"src_pattern": "**/*", "test_template": template}}
        assert _is_test_file(path, patterns) is True

    @pytest.mark.parametrize(("marker", "template", "path"), _CONVENTIONS, ids=_IDS)
    def test_ordinary_source_file_is_not_a_test_file(
        self, marker: str, template: str, path: str
    ):
        patterns = {"lang": {"src_pattern": "**/*", "test_template": template}}
        assert _is_test_file("src/Plain.ext", patterns) is False

    @pytest.mark.parametrize(("marker", "template", "path"), _CONVENTIONS, ids=_IDS)
    def test_convention_is_ignored_when_no_pattern_declares_it(
        self, marker: str, template: str, path: str
    ):
        assert _is_test_file(path, _NO_CONVENTION) is False


class TestMatchingScansEveryLanguage:
    def test_a_non_matching_language_listed_first_does_not_hide_a_later_match(self):
        patterns = {
            "js": {"src_pattern": "**/*.js", "test_template": "**/{name}.test.js"},
            "python": {"src_pattern": "**/*.py", "test_template": "tests/test_{name}.py"},
        }
        repo = ["src/auth.py", "tests/test_auth.py"]
        assert _match_test_files("src/auth.py", repo, patterns) == ["tests/test_auth.py"]


class TestRunLayer2Scanning:
    def test_files_after_a_test_file_in_the_change_list_are_still_checked(self):
        result = run_layer2(
            changed_files=["tests/test_a.py", "src/b.py"],
            all_repo_files=["tests/test_a.py", "src/b.py"],
            patterns=_PY_PATTERNS,
            exclude_patterns=[],
        )
        assert [fv.file for fv in result.file_verdicts] == ["src/b.py"]
        assert result.verdict == Verdict.FAIL


class TestRunLayer2Rows:
    def test_source_without_a_test_gets_a_failing_row_attributed_to_layer2(self):
        result = run_layer2(["src/billing.py"], ["src/billing.py"], _PY_PATTERNS, [])
        (fv,) = result.file_verdicts
        assert fv.verdict == Verdict.FAIL
        assert fv.reason == "No matching test file found"
        assert fv.layer == "layer2"
        assert fv.matched_test is None

    def test_modified_test_gets_a_passing_row_naming_the_test(self):
        repo = ["src/auth.py", "tests/test_auth.py"]
        result = run_layer2(["src/auth.py", "tests/test_auth.py"], repo, _PY_PATTERNS, [])
        (fv,) = result.file_verdicts
        assert fv.verdict == Verdict.PASS
        assert fv.reason == "Test file modified in PR: tests/test_auth.py"
        assert fv.layer == "layer2"
        assert fv.matched_tests == ("tests/test_auth.py",)

    def test_untouched_test_gets_a_warning_row_naming_the_test(self):
        repo = ["src/auth.py", "tests/test_auth.py"]
        result = run_layer2(["src/auth.py"], repo, _PY_PATTERNS, [])
        (fv,) = result.file_verdicts
        assert fv.file == "src/auth.py"
        assert fv.verdict == Verdict.WARNING
        assert fv.reason == (
            "Test file exists (tests/test_auth.py) but was not modified in this PR"
        )
        assert fv.layer == "layer2"
        assert fv.matched_tests == ("tests/test_auth.py",)

    def test_every_matched_test_is_carried_when_a_source_has_several(self):
        patterns = {
            "php": {"src_pattern": "**/*.php", "test_template": "**/{name}*Test.php"},
        }
        repo = ["src/Foo.php", "tests/FooTest.php", "tests/FooIntegrationTest.php"]
        result = run_layer2(["src/Foo.php", "tests/FooIntegrationTest.php"], repo, patterns, [])
        fv = next(f for f in result.file_verdicts if f.file == "src/Foo.php")
        assert fv.matched_test == "tests/FooIntegrationTest.php"
        assert set(fv.matched_tests) == {"tests/FooTest.php", "tests/FooIntegrationTest.php"}


class TestRunLayer2Summary:
    def test_only_untouched_tests_make_the_layer_a_warning_that_does_not_short_circuit(self):
        repo = ["src/auth.py", "tests/test_auth.py"]
        result = run_layer2(["src/auth.py"], repo, _PY_PATTERNS, [])
        assert result.layer == "layer2"
        assert result.verdict == Verdict.WARNING
        assert result.short_circuit is False
        assert result.details == "File matching: 1 warning"

    def test_all_files_covered_short_circuits_with_a_pass_count(self):
        repo = ["src/auth.py", "tests/test_auth.py"]
        result = run_layer2(["src/auth.py", "tests/test_auth.py"], repo, _PY_PATTERNS, [])
        assert result.layer == "layer2"
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
        assert result.details == "File matching: 1 pass"

    def test_a_missing_test_fails_the_layer_without_short_circuit(self):
        result = run_layer2(["src/billing.py"], ["src/billing.py"], _PY_PATTERNS, [])
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is False
        assert result.details == "File matching: 1 fail"

    def test_mixed_outcomes_are_counted_pass_then_warning_then_fail(self):
        repo = [
            "src/a.py", "tests/test_a.py",  # modified test: pass
            "src/b.py", "tests/test_b.py",  # untouched test: warning
            "src/c.py",  # no test: fail
        ]
        result = run_layer2(
            ["src/a.py", "tests/test_a.py", "src/b.py", "src/c.py"], repo, _PY_PATTERNS, []
        )
        assert result.verdict == Verdict.FAIL
        assert result.details == "File matching: 1 pass, 1 warning, 1 fail"

    def test_nothing_to_check_passes_and_says_so(self):
        result = run_layer2(["README.md"], ["README.md"], _PY_PATTERNS, ["*.md"])
        assert result.layer == "layer2"
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
        assert result.details == "No source files to check"
        assert result.file_verdicts == []


# A whole-segment `**/` in a user glob also matches zero directories, as in mutation-paths.
_PHP_SRC_DIR = {
    "php": {"src_pattern": "src/**/*.php", "test_template": "tests/**/{name}Test.php"},
}


class TestSourcePatternDoubleStarMatchesZeroDirectories:
    def test_file_directly_in_the_source_dir_is_source(self):
        assert _matches_source_pattern("src/Foo.php", _PHP_SRC_DIR) is True

    def test_default_patterns_treat_a_root_python_file_as_source(self):
        assert _matches_source_pattern("main.py", _DEFAULT_TEST_PATTERNS) is True

    def test_default_patterns_treat_a_root_php_file_as_source(self):
        assert _matches_source_pattern("Foo.php", _DEFAULT_TEST_PATTERNS) is True

    def test_file_outside_the_source_dir_is_still_not_source(self):
        assert _matches_source_pattern("lib/Foo.php", _PHP_SRC_DIR) is False


class TestTestTemplateDoubleStarMatchesZeroDirectories:
    def test_finds_a_test_directly_in_the_tests_dir(self):
        repo = ["src/Foo.php", "tests/FooTest.php"]
        assert _match_test_files("src/Foo.php", repo, _PHP_SRC_DIR) == ["tests/FooTest.php"]

    def test_finds_a_root_go_test_with_the_default_go_template(self):
        go = {"go": _DEFAULT_TEST_PATTERNS["go"]}
        repo = ["foo.go", "foo_test.go"]
        assert _match_test_files("foo.go", repo, go) == ["foo_test.go"]


class TestExcludeDoubleStarMatchesZeroDirectories:
    def test_leading_double_star_excludes_a_root_directory(self):
        assert _is_excluded("generated/x.py", ["**/generated/**"]) is True

    def test_leading_double_star_excludes_a_nested_directory(self):
        assert _is_excluded("a/generated/x.py", ["**/generated/**"]) is True

    def test_leading_double_star_does_not_exclude_a_longer_directory_name(self):
        assert _is_excluded("notgenerated/x.py", ["**/generated/**"]) is False

    def test_extension_pattern_still_excludes_a_nested_file(self):
        assert _is_excluded("docs/guide/intro.md", ["*.md"]) is True

    def test_basename_pattern_still_excludes_a_nested_file(self):
        # "README.*" cannot match the full path; only the basename check matches it.
        assert _is_excluded("docs/README.md", ["README.*"]) is True


class TestRunLayer2ChecksFilesDirectlyInTheSourceDir:
    def test_source_directly_in_the_source_dir_without_a_test_fails(self):
        result = run_layer2(["src/Foo.php"], ["src/Foo.php"], _PHP_SRC_DIR, [])
        assert [(fv.file, fv.verdict) for fv in result.file_verdicts] == [
            ("src/Foo.php", Verdict.FAIL)
        ]

    def test_root_source_without_a_test_fails_with_the_default_patterns(self):
        result = run_layer2(["main.py"], ["main.py"], _DEFAULT_TEST_PATTERNS, [])
        assert [(fv.file, fv.verdict) for fv in result.file_verdicts] == [
            ("main.py", Verdict.FAIL)
        ]


class TestRootConfigFilesExcludedByDefault:
    """Root files now match the default source patterns, so root config files need excludes."""

    @pytest.mark.parametrize(
        "config_file",
        [
            "gulpfile.js",
            "gruntfile.js",
            "Gulpfile.js",
            ".eslintrc.js",
            ".prettierrc.cjs",
            ".mocharc.mjs",
            "karma.conf.js",
            "next-env.d.ts",
            "src/types/global.d.ts",
            "packages/web/.eslintrc.js",
        ],
    )
    def test_a_config_file_gets_no_verdict_with_the_default_lists(self, config_file: str):
        from src.config import _DEFAULT_EXCLUDE

        defaults = [p.strip() for p in _DEFAULT_EXCLUDE.split(",") if p.strip()]
        result = run_layer2([config_file], [config_file], _DEFAULT_TEST_PATTERNS, defaults)
        assert result.file_verdicts == []

    @pytest.mark.parametrize(
        "source_file", ["app.js", "src/rc.js", "src/conf.ts", "index.ts", ".github/actions/src.js"]
    )
    def test_a_root_or_plain_source_file_is_still_checked(self, source_file: str):
        from src.config import _DEFAULT_EXCLUDE

        defaults = [p.strip() for p in _DEFAULT_EXCLUDE.split(",") if p.strip()]
        result = run_layer2([source_file], [source_file], _DEFAULT_TEST_PATTERNS, defaults)
        assert [fv.file for fv in result.file_verdicts] == [source_file]


class TestExcludeLeadingDoubleStarWithBasename:
    def test_a_leading_double_star_file_pattern_excludes_a_root_file(self):
        assert _is_excluded("schema.gen.py", ["**/*.gen.py"]) is True

    def test_a_leading_double_star_file_pattern_excludes_a_nested_file(self):
        assert _is_excluded("a/b/schema.gen.py", ["**/*.gen.py"]) is True

    def test_a_leading_double_star_file_pattern_leaves_other_files(self):
        assert _is_excluded("a/b/schema.py", ["**/*.gen.py"]) is False
