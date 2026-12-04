"""Triviality detection behaviour that mutation testing showed is not pinned yet."""

from src.diff_utils import is_trivial_diff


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
