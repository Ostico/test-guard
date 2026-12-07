# pyright: reportPrivateUsage=false
"""Layer 2 behaviour that mutation testing showed the main suite leaves unpinned.

Covers test-file recognition per naming convention, filename-only exclusion
patterns, scanning past test files and non-matching languages, and the
per-file rows and layer summary that reach the PR comment.
"""

import pytest

from src.layer2_heuristic import _is_excluded, _is_test_file, _match_test_files, run_layer2
from src.models import Verdict

_PY = {"python": {"src_pattern": "**/*.py", "test_template": "tests/test_{name}.py"}}


class TestExclusionByFilenameOnly:
    def test_bare_filename_pattern_excludes_the_file_in_any_directory(self):
        assert _is_excluded("tests/unit/conftest.py", ["conftest.py"]) is True

    def test_bare_filename_pattern_does_not_exclude_a_different_file(self):
        assert _is_excluded("tests/unit/helpers.py", ["conftest.py"]) is False


# (marker in the test template, template, a file that follows that convention)
_CONVENTIONS = [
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
_NO_CONVENTION = {"other": {"src_pattern": "**/*", "test_template": "**/{name}.zzz"}}


class TestTestFileRecognition:
    @pytest.mark.parametrize(("marker", "template", "path"), _CONVENTIONS, ids=_IDS)
    def test_file_following_a_configured_convention_is_a_test_file(self, marker, template, path):
        patterns = {"lang": {"src_pattern": "**/*", "test_template": template}}
        assert _is_test_file(path, patterns) is True

    @pytest.mark.parametrize(("marker", "template", "path"), _CONVENTIONS, ids=_IDS)
    def test_ordinary_source_file_is_not_a_test_file(self, marker, template, path):
        patterns = {"lang": {"src_pattern": "**/*", "test_template": template}}
        assert _is_test_file("src/Plain.ext", patterns) is False

    @pytest.mark.parametrize(("marker", "template", "path"), _CONVENTIONS, ids=_IDS)
    def test_convention_is_ignored_when_no_pattern_declares_it(self, marker, template, path):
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
            patterns=_PY,
            exclude_patterns=[],
        )
        assert [fv.file for fv in result.file_verdicts] == ["src/b.py"]
        assert result.verdict == Verdict.FAIL


class TestRunLayer2Rows:
    def test_source_without_a_test_gets_a_failing_row_attributed_to_layer2(self):
        result = run_layer2(["src/billing.py"], ["src/billing.py"], _PY, [])
        (fv,) = result.file_verdicts
        assert fv.verdict == Verdict.FAIL
        assert fv.reason == "No matching test file found"
        assert fv.layer == "layer2"
        assert fv.matched_test is None

    def test_modified_test_gets_a_passing_row_naming_the_test(self):
        repo = ["src/auth.py", "tests/test_auth.py"]
        result = run_layer2(["src/auth.py", "tests/test_auth.py"], repo, _PY, [])
        (fv,) = result.file_verdicts
        assert fv.verdict == Verdict.PASS
        assert fv.reason == "Test file modified in PR: tests/test_auth.py"
        assert fv.layer == "layer2"
        assert fv.matched_tests == ("tests/test_auth.py",)

    def test_untouched_test_gets_a_warning_row_naming_the_test(self):
        repo = ["src/auth.py", "tests/test_auth.py"]
        result = run_layer2(["src/auth.py"], repo, _PY, [])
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
        result = run_layer2(["src/auth.py"], repo, _PY, [])
        assert result.layer == "layer2"
        assert result.verdict == Verdict.WARNING
        assert result.short_circuit is False
        assert result.details == "File matching: 1 warning"

    def test_all_files_covered_short_circuits_with_a_pass_count(self):
        repo = ["src/auth.py", "tests/test_auth.py"]
        result = run_layer2(["src/auth.py", "tests/test_auth.py"], repo, _PY, [])
        assert result.layer == "layer2"
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
        assert result.details == "File matching: 1 pass"

    def test_a_missing_test_fails_the_layer_without_short_circuit(self):
        result = run_layer2(["src/billing.py"], ["src/billing.py"], _PY, [])
        assert result.verdict == Verdict.FAIL
        assert result.short_circuit is False
        assert result.details == "File matching: 1 fail"

    def test_mixed_outcomes_are_counted_pass_then_warning_then_fail(self):
        repo = [
            "src/a.py", "tests/test_a.py",  # modified test: pass
            "src/b.py", "tests/test_b.py",  # untouched test: warning
            "src/c.py",  # no test: fail
        ]
        result = run_layer2(["src/a.py", "tests/test_a.py", "src/b.py", "src/c.py"], repo, _PY, [])
        assert result.verdict == Verdict.FAIL
        assert result.details == "File matching: 1 pass, 1 warning, 1 fail"

    def test_nothing_to_check_passes_and_says_so(self):
        result = run_layer2(["README.md"], ["README.md"], _PY, ["*.md"])
        assert result.layer == "layer2"
        assert result.verdict == Verdict.PASS
        assert result.short_circuit is True
        assert result.details == "No source files to check"
        assert result.file_verdicts == []
