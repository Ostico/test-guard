"""Tests for the user-glob matcher shared by every Test-Guard input that takes globs.

fnmatch rules, case-sensitive, so ``*`` also crosses ``/``; but a whole-segment ``**/``
also matches zero directories.
"""

import fnmatch

import pytest

from src.globs import matches_any_glob, matches_glob


class TestMatchesAnyGlob:
    """fnmatch semantics (`*` crosses "/"), except that `**/` also matches zero directories."""

    def test_double_star_inside_a_segment_never_matches_zero_directories(self):
        assert matches_any_glob("src/foox.php", ["src/foo**/x.php"]) is False
        assert matches_any_glob("src/foo/x.php", ["src/foo**/x.php"]) is True

    @pytest.mark.parametrize(
        ("path", "expected"),
        [("x.php", True), ("a/x.php", True), ("a/b/c/x.php", True), ("x.py", False)],
    )
    def test_many_double_star_segments_in_a_row_match_like_one(self, path: str, expected: bool):
        # Without collapsing, 40 segments would mean 2**40 variants.
        pattern = "**/" * 40 + "x.php"
        assert matches_any_glob(path, [pattern]) is expected

    def test_a_double_star_run_inside_a_segment_is_not_collapsed(self):
        assert matches_any_glob("ax.php", ["a**/**/x.php"]) is False
        assert matches_any_glob("a/x.php", ["a**/**/x.php"]) is True

    def test_a_segment_double_star_after_an_inner_one_still_matches_zero_directories(self):
        assert matches_any_glob("a/b/c.py", ["a**/b/**/c.py"]) is True
        assert matches_any_glob("ab/c.py", ["a**/b/**/c.py"]) is False

    @pytest.mark.parametrize(
        ("path", "pattern"),
        [
            ("src/Foo.php", "src/**/*.php"),  # top level: `**/` matches zero directories
            ("src/a/Foo.php", "src/**/*.php"),
            ("src/a/b/Foo.php", "src/**/*.php"),
            ("src/a/Foo.php", "src/*.php"),  # `*` crosses "/"
            ("foo.py", "**/*.py"),  # leading `**/` matches zero directories
            ("a/b/foo.py", "**/*.py"),
            ("src/x/a.py", "src/**/x/**/*.py"),  # both `**/` match zero directories
            ("src/q/x/r/a.py", "src/**/x/**/*.py"),  # both match one directory
            ("src/q/x/a.py", "src/**/x/**/*.py"),  # the first matches one, the second none
            ("src/x/r/a.py", "src/**/x/**/*.py"),  # the first matches none, the second one
            ("a/b.py", "a/**/b.py"),
            ("src/a.py", "src/?.py"),
            ("src/a.py", "src/[ab].py"),
            ("src/a/b/c.py", "src/**"),
        ],
    )
    def test_path_matches_the_pattern(self, path: str, pattern: str):
        assert matches_any_glob(path, [pattern]) is True

    @pytest.mark.parametrize(
        ("path", "pattern"),
        [
            ("lib/Foo.php", "src/**/*.php"),
            ("src/Foo.py", "src/**/*.php"),
            ("xsrc/Foo.php", "src/**/*.php"),
            ("src.php", "src/**/*.php"),
            ("SRC/Foo.php", "src/**/*.php"),  # case-sensitive
            ("src/Foo.PHP", "src/**/*.php"),
            ("ab.py", "a/**/b.py"),
            ("src/q/y/a.py", "src/**/x/**/*.py"),
            ("src/ab.py", "src/?.py"),
            ("src/c.py", "src/[ab].py"),
            ("lib/src/Foo.php", "src/*.php"),  # anchored at the start
        ],
    )
    def test_path_does_not_match_the_pattern(self, path: str, pattern: str):
        assert matches_any_glob(path, [pattern]) is False

    def test_true_when_any_of_several_patterns_matches(self):
        patterns = ["lib/**/*.php", "src/**/*.php", "app/*.php"]
        assert matches_any_glob("src/Foo.php", patterns) is True

    def test_true_when_only_the_last_pattern_matches(self):
        patterns = ["lib/**/*.php", "app/*.php", "src/**/*.php"]
        assert matches_any_glob("src/Foo.php", patterns) is True

    def test_true_when_only_the_first_pattern_matches(self):
        patterns = ["src/**/*.php", "lib/**/*.php", "app/*.php"]
        assert matches_any_glob("src/Foo.php", patterns) is True

    def test_false_when_no_pattern_of_several_matches(self):
        patterns = ["lib/**/*.php", "app/*.php"]
        assert matches_any_glob("src/Foo.php", patterns) is False

    def test_false_for_an_empty_pattern_list(self):
        assert matches_any_glob("src/Foo.php", []) is False

    def test_accepts_a_tuple_of_patterns(self):
        assert matches_any_glob("src/Foo.php", ("src/**/*.php",)) is True

    def test_accepts_a_generator_of_patterns(self):
        patterns = (p for p in ["lib/**/*.php", "src/**/*.php"])
        assert matches_any_glob("src/Foo.php", patterns) is True


class TestMatchesGlobDoubleStarDirectories:
    """A whole-segment `**/` matches zero, one or many directories."""

    def test_middle_double_star_matches_zero_directories(self):
        # Fails if the zero-directory variant is dropped.
        assert matches_glob("src/Foo.php", "src/**/*.php") is True

    def test_middle_double_star_matches_one_directory(self):
        # Fails if every `**/` is always dropped: "a/b.py" does not match "a/x/b.py".
        assert matches_glob("a/x/b.py", "a/**/b.py") is True

    def test_middle_double_star_matches_many_directories(self):
        assert matches_glob("a/x/y/z/b.py", "a/**/b.py") is True

    def test_middle_double_star_matches_no_directory_without_the_separator(self):
        assert matches_glob("ab.py", "a/**/b.py") is False

    def test_leading_double_star_matches_a_root_file(self):
        assert matches_glob("main.py", "**/*.py") is True

    def test_leading_double_star_matches_a_file_one_directory_down(self):
        # Fails if every `**/` is always dropped: "b.py" does not match "x/b.py".
        assert matches_glob("x/b.py", "**/b.py") is True

    def test_leading_double_star_matches_a_file_many_directories_down(self):
        assert matches_glob("x/y/z/b.py", "**/b.py") is True

    def test_leading_double_star_still_needs_the_rest_of_the_pattern(self):
        assert matches_glob("main.py", "**/*.php") is False

    def test_leading_and_trailing_double_star_match_a_root_directory(self):
        assert matches_glob("generated/x.py", "**/generated/**") is True

    def test_leading_and_trailing_double_star_match_a_nested_directory(self):
        assert matches_glob("a/generated/x.py", "**/generated/**") is True

    def test_leading_double_star_does_not_match_a_longer_directory_name(self):
        assert matches_glob("notgenerated/x.py", "**/generated/**") is False

    def test_trailing_double_star_does_not_match_the_directory_itself(self):
        assert matches_glob("src", "src/**") is False

    def test_a_run_of_double_star_segments_matches_zero_directories(self):
        assert matches_glob("a/b.py", "a/**/**/b.py") is True

    def test_a_run_of_double_star_segments_matches_one_directory(self):
        assert matches_glob("a/x/b.py", "a/**/**/b.py") is True

    def test_template_with_double_star_finds_a_test_directly_in_the_tests_dir(self):
        assert matches_glob("tests/FooTest.php", "tests/**/FooTest.php") is True


class TestMatchesGlobInsideASegment:
    """`foo**/` is not a whole segment, so it never matches zero directories."""

    def test_does_not_match_with_the_segment_joined_to_the_next(self):
        # Fails if the inner `**/` is dropped like a whole-segment one.
        assert matches_glob("src/foox.php", "src/foo**/x.php") is False

    def test_matches_the_segment_prefix_as_a_directory(self):
        assert matches_glob("src/foo/x.php", "src/foo**/x.php") is True

    def test_matches_a_longer_directory_with_the_prefix(self):
        assert matches_glob("src/foobar/x.php", "src/foo**/x.php") is True


class TestMatchesGlobFnmatchRules:
    def test_star_crosses_a_slash(self):
        assert matches_glob("src/a/b/Foo.php", "src/*.php") is True

    def test_is_anchored_at_the_start(self):
        assert matches_glob("lib/src/Foo.php", "src/*.php") is False

    def test_is_case_sensitive_in_the_directory(self):
        assert matches_glob("SRC/Foo.php", "src/**/*.php") is False

    def test_is_case_sensitive_in_the_extension(self):
        assert matches_glob("src/Foo.PHP", "src/**/*.php") is False

    def test_question_mark_matches_one_character(self):
        assert matches_glob("src/a.py", "src/?.py") is True

    def test_question_mark_does_not_match_two_characters(self):
        assert matches_glob("src/ab.py", "src/?.py") is False

    def test_bracket_set_matches_a_listed_character(self):
        assert matches_glob("src/b.py", "src/[ab].py") is True

    def test_bracket_set_does_not_match_an_unlisted_character(self):
        assert matches_glob("src/c.py", "src/[ab].py") is False

    def test_negated_bracket_set_rejects_a_listed_character(self):
        assert matches_glob("src/a.py", "src/[!ab].py") is False

    def test_question_mark_works_after_a_zero_directory_double_star(self):
        assert matches_glob("src/a.py", "src/**/?.py") is True

    @pytest.mark.parametrize(
        ("path", "pattern"),
        [
            ("src/Foo.php", "src/*.php"),
            ("src/a/Foo.php", "src/*.php"),
            ("lib/Foo.php", "src/*.php"),
            ("Foo.php", "*.php"),
            ("docs/a/b.md", "docs/*"),
            ("docs/a/b.md", "docs/**"),
            ("docs", "docs/**"),
            ("SRC/Foo.php", "src/*.php"),
            ("src/a.py", "src/?.py"),
            ("src/c.py", "src/[ab].py"),
            ("src/foox.php", "src/foo**x.php"),
            ("conftest.py", "conftest.py"),
            ("a/conftest.py", "conftest.py"),
        ],
    )
    def test_pattern_without_double_star_slash_behaves_like_fnmatchcase(
        self, path: str, pattern: str
    ):
        assert matches_glob(path, pattern) is fnmatch.fnmatchcase(path, pattern)


class TestMatchesGlobBracketExpressions:
    """A ``**/`` inside a bracket expression is a set of characters, as in fnmatch."""

    @pytest.mark.parametrize(
        ("path", "pattern"),
        [
            # The set holds "/", "*" and "[": it matches one of them, never a directory.
            ("[a]", "?[/**/[ab]]"),
            ("*x.py", "[**/]x.py"),
            ("x.py", "[**/]x.py"),
            ("/x.py", "[**/]x.py"),
            # "]" right after "[" or "[!" is a member, so the set still holds "**/".
            ("]x", "[]**/]x"),
            ("*x", "[]**/]x"),
            ("ax", "[!]**/]x"),
            ("*x", "[!]**/]x"),
        ],
    )
    def test_double_star_slash_in_a_bracket_set_behaves_like_fnmatchcase(
        self, path: str, pattern: str
    ):
        assert matches_glob(path, pattern) is fnmatch.fnmatchcase(path, pattern)

    def test_a_bracket_set_before_a_segment_double_star_keeps_the_zero_directory_match(self):
        assert matches_glob("a/x.py", "[ab]/**/x.py") is True
        assert matches_glob("a/b/x.py", "[ab]/**/x.py") is True

    def test_a_bracket_set_after_a_segment_double_star_keeps_the_zero_directory_match(self):
        assert matches_glob("a.py", "**/[ab].py") is True
        assert matches_glob("c.py", "**/[ab].py") is False

    def test_an_unclosed_bracket_is_a_literal_and_the_segment_double_star_still_counts(self):
        assert matches_glob("[/x.py", "[/**/x.py") is True
        assert matches_glob("[/a/x.py", "[/**/x.py") is True


class TestTranslateFormatGuard:
    def test_an_unexpected_translate_output_fails_loudly(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(fnmatch, "translate", lambda pattern: f"^{pattern}$")
        with pytest.raises(RuntimeError, match=r"unexpected fnmatch\.translate output"):
            matches_glob("a.py", "a.py")

    @pytest.mark.parametrize("wrapped", ["(?s:a)", "a)\\Z"])
    def test_either_half_of_the_wrapper_missing_fails(
        self, monkeypatch: pytest.MonkeyPatch, wrapped: str
    ):
        monkeypatch.setattr(fnmatch, "translate", lambda pattern: wrapped)
        with pytest.raises(RuntimeError):
            matches_glob("a", "a")


class TestBracketScanningBoundaries:
    """Where a bracket expression ends decides whether a following ``/**/`` is a segment."""

    @pytest.mark.parametrize(
        ("path", "pattern"),
        [
            # "]" first in the set is a member: the set runs to the last "]".
            ("/x", "[]/**/]x"),
            ("*x", "[]/**/]x"),
            ("]x", "[]/**/]x"),
            # "!" then "]" first: a negated set holding "]", "/", "*".
            ("ax", "[!]/**/]x"),
            ("/x", "[!]/**/]x"),
            # "!" first without "]": a negated set holding "/", "*".
            ("ax", "[!/**/]x"),
            ("*x", "[!/**/]x"),
            # A set right after a set: the second one is read whole as well.
            ("a/x", "[a][/**/]x"),
            ("a*x", "[a][/**/]x"),
            ("ab/x", "[ab][/**/]x"),
        ],
    )
    def test_a_double_star_slash_inside_the_set_is_never_a_segment(self, path: str, pattern: str):
        assert matches_glob(path, pattern) is fnmatch.fnmatchcase(path, pattern)

    @pytest.mark.parametrize(
        ("path", "pattern", "expected"),
        [
            # "[]]" is a set holding "]"; the "/**/" after it is a segment.
            ("]/]x", "[]]/**/]x", True),
            ("]/a/]x", "[]]/**/]x", True),
            # "[[]" is a set holding "["; the "/**/" after it is a segment.
            ("[/]x", "[[]/**/]x", True),
            ("[/a/b/]x", "[[]/**/]x", True),
            # "[!]]" is a set of anything but "]"; the "/**/" after it is a segment.
            ("a/]x", "[!]]/**/]x", True),
            ("]/]x", "[!]]/**/]x", False),
        ],
    )
    def test_a_double_star_slash_after_the_set_is_a_segment(
        self, path: str, pattern: str, expected: bool
    ):
        assert matches_glob(path, pattern) is expected
