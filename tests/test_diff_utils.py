# pyright: reportPrivateUsage=false
"""Tests for shared diff-analysis helpers."""

from src import diff_utils
from src.diff_utils import is_trivial_diff


class TestIsTrivialDiff:
    def test_whitespace_only_is_trivial(self):
        diff = "+   \n+\n-  \n- "
        assert is_trivial_diff(diff) is True

    def test_comment_lines_are_trivial(self):
        diff = (
            "+ # add a comment\n- // old comment\n+ /* block comment */"
            "\n+ * middle\n+ -- sql comment"
        )
        assert is_trivial_diff(diff) is True

    def test_mixed_whitespace_and_comments_is_trivial(self):
        diff = "+\n+ # comment\n-   \n- // removed comment"
        assert is_trivial_diff(diff) is True

    def test_real_code_is_not_trivial(self):
        diff = "+ def new_function():\n+     return True"
        assert is_trivial_diff(diff) is False

    def test_import_is_not_trivial(self):
        diff = "+ import os"
        assert is_trivial_diff(diff) is False

    def test_python_from_import_is_not_trivial(self):
        diff = "+ from .signals import *"
        assert is_trivial_diff(diff) is False

    def test_js_require_is_not_trivial(self):
        diff = '+ const x = require("./polyfills")'
        assert is_trivial_diff(diff) is False

    def test_php_include_is_not_trivial(self):
        diff = '+ include "bootstrap.php";'
        assert is_trivial_diff(diff) is False

    def test_cpp_include_is_not_trivial(self):
        diff = '+ #include <stdio.h>'
        assert is_trivial_diff(diff) is False

    def test_empty_diff_is_trivial(self):
        assert is_trivial_diff("") is True

    def test_context_lines_ignored(self):
        diff = " unchanged line\n+ # just a comment\n  another context"
        assert is_trivial_diff(diff) is True

    def test_mixed_trivial_and_code_is_not_trivial(self):
        diff = "+ # comment\n+ real_code = True"
        assert is_trivial_diff(diff) is False

    def test_triple_slash_comment_is_trivial(self):
        diff = "+ /// doc comment\n- /// old doc"
        assert is_trivial_diff(diff) is True

    def test_javadoc_comment_is_trivial(self):
        diff = "+ /** start\n+  * middle\n+  */ end"
        assert is_trivial_diff(diff) is True

    def test_use_statement_is_not_trivial(self):
        diff = "+ use App\\Models\\User;"
        assert is_trivial_diff(diff) is False


class TestAddedLines:
    """added_lines() maps a GitHub patch (hunks only) to new-file line numbers."""

    def test_counts_new_file_lines(self):
        patch = "@@ -1,3 +1,4 @@\n a\n-b\n+B\n+C\n d"
        assert diff_utils.added_lines(patch) == {2, 3}

    def test_multiple_hunks_keep_lines_of_every_hunk(self):
        patch = (
            "@@ -1,3 +1,4 @@\n a\n-b\n+B\n+C\n d"
            "\n@@ -10,2 +11,3 @@\n ctx\n+new\n tail"
        )
        assert diff_utils.added_lines(patch) == {2, 3, 12}

    def test_no_newline_marker_ignored(self):
        patch = "@@ -1,2 +1,3 @@\n-a\n\\ No newline at end of file\n+b\n+c"
        assert diff_utils.added_lines(patch) == {1, 2}

    def test_no_newline_marker_after_context_does_not_shift_numbering(self):
        patch = "@@ -1,2 +1,2 @@\n a\n\\ No newline at end of file\n+b"
        assert diff_utils.added_lines(patch) == {2}

    def test_empty_patch(self):
        assert diff_utils.added_lines("") == set()

    def test_hunk_header_without_count(self):
        patch = "@@ -1 +1 @@\n-a\n+b"
        assert diff_utils.added_lines(patch) == {1}

    def test_hunk_starting_past_line_one(self):
        patch = "@@ -5,2 +7,3 @@\n x\n+y\n z"
        assert diff_utils.added_lines(patch) == {8}

    def test_removed_lines_do_not_advance_new_file_counter(self):
        patch = "@@ -1,4 +1,2 @@\n-a\n-b\n-c\n d\n+e"
        assert diff_utils.added_lines(patch) == {2}

    def test_pure_deletion_has_no_added_lines(self):
        patch = "@@ -1,3 +1,1 @@\n a\n-b\n-c"
        assert diff_utils.added_lines(patch) == set()

    def test_new_file_patch(self):
        patch = "@@ -0,0 +1,3 @@\n+a\n+b\n+c"
        assert diff_utils.added_lines(patch) == {1, 2, 3}

    def test_hunk_header_with_trailing_context_text(self):
        patch = "@@ -3,2 +3,3 @@ def foo():\n a\n+b\n c"
        assert diff_utils.added_lines(patch) == {4}

    def test_added_line_starting_with_plus_signs_is_still_added(self):
        patch = "@@ -1 +1,2 @@\n a\n+++ b"
        assert diff_utils.added_lines(patch) == {2}

    def test_removed_line_starting_with_dashes_is_not_a_header(self):
        patch = "@@ -1,2 +1,2 @@\n--- a\n+b\n c"
        assert diff_utils.added_lines(patch) == {1}

    def test_form_feed_inside_a_line_does_not_split_it(self):
        patch = "@@ -1,2 +1,3 @@\n a\n \x0c\n+c"
        assert diff_utils.added_lines(patch) == {3}

    def test_lone_carriage_return_inside_a_line_does_not_split_it(self):
        patch = "@@ -1 +1,2 @@\n a\rb\n+c"
        assert diff_utils.added_lines(patch) == {2}

    def test_unicode_line_separator_does_not_add_a_line(self):
        patch = "@@ -1 +1,2 @@\n a\u2028+x\n+c"
        assert diff_utils.added_lines(patch) == {2}

    def test_crlf_patch(self):
        patch = "@@ -1 +1,2 @@\r\n a\r\n+b\r\n"
        assert diff_utils.added_lines(patch) == {2}


class TestRemovedLines:
    def test_removing_real_code_is_not_trivial(self):
        assert is_trivial_diff("-    return compute()\n") is False

    def test_removing_a_comment_is_trivial(self):
        assert is_trivial_diff("-    # obsolete note\n") is True

    def test_removing_an_import_is_not_trivial(self):
        assert is_trivial_diff("-import os\n") is False


class TestWholeDiffIsScanned:
    def test_hunk_header_and_context_lines_do_not_end_the_scan(self):
        diff = "@@ -1,3 +1,3 @@\n context line\n+    return compute()\n"
        assert is_trivial_diff(diff) is False

    def test_blank_added_line_does_not_end_the_scan(self):
        assert is_trivial_diff("+\n+    return compute()\n") is False

    def test_comment_line_does_not_end_the_scan(self):
        assert is_trivial_diff("+# note\n+    return compute()\n") is False

    def test_diff_with_only_headers_and_context_is_trivial(self):
        assert is_trivial_diff("@@ -1 +1 @@\n context only\n") is True


class TestCommentDetectionIgnoresDiffMarker:
    def test_comment_marker_directly_after_the_plus_is_a_comment(self):
        assert is_trivial_diff("+#comment\n") is True

    def test_comment_marker_directly_after_the_minus_is_a_comment(self):
        assert is_trivial_diff("-//comment\n") is True

    def test_two_character_comment_marker_directly_after_the_plus_is_a_comment(self):
        assert is_trivial_diff("+--comment\n") is True
