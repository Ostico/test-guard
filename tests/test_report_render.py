# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Tests for the report renderer: full report, deciding layers, verdict report, truncation."""

import pytest

from src import report_render
from src.models import FileVerdict, LayerResult, Report, Verdict
from src.report_render import (
    BODY_BUDGET,
    LAYER_DISPLAY_NAMES,
    TLDR_MESSAGES,
    VERDICT_EMOJI,
    format_report,
    format_verdict_report,
    truncate_body,
)

HEAD_SHA = "abc1234" + "0" * 33
TRUNCATION_NOTICE = (
    "\n\n---\n*Report truncated due to GitHub API limits. See the job log for the full report.*"
)


def _fv(name: str, verdict: Verdict, reason: str = "r", layer: str = "layer3") -> FileVerdict:
    return FileVerdict(name, verdict, reason, layer)


def _layer_names(layers: list[LayerResult]) -> list[str]:
    return [lr.layer for lr in layers]


# ---------------------------------------------------------------------------
# Moved constants
# ---------------------------------------------------------------------------


class TestConstants:
    def test_verdict_emoji_values_are_unchanged(self):
        assert VERDICT_EMOJI == {
            Verdict.PASS: "✅",
            Verdict.FAIL: "❌",
            Verdict.WARNING: "⚠️",
            Verdict.SKIP: "⏭️",
        }

    def test_layer_display_names_are_unchanged(self):
        assert LAYER_DISPLAY_NAMES == {
            "layer1": "Coverage Analysis",
            "layer2": "Test File Matching",
            "layer3": "Per-File Evaluation",
        }

    def test_tldr_messages_cover_every_verdict(self):
        assert set(TLDR_MESSAGES) == set(Verdict)

    def test_tldr_pass_message_is_unchanged(self):
        assert TLDR_MESSAGES[Verdict.PASS] == (
            "All changed source files have adequate test coverage."
        )

    def test_body_budget_is_60000(self):
        assert BODY_BUDGET == 60_000


# ---------------------------------------------------------------------------
# Full report (job log), moved unchanged from tests/test_github_client.py
# ---------------------------------------------------------------------------


class TestFormatReport:
    def test_short_circuit_report(self, sample_report):
        md = format_report(sample_report)
        assert "## 🧪 Test-Guard Report" in md
        assert "Coverage Analysis" in md
        assert "92%" in md
        assert "✅" in md

    def test_full_report_with_all_layers(self, full_report):
        md = format_report(full_report)
        assert "Coverage Analysis" in md
        assert "Test File Matching" in md
        assert "Per-File Evaluation" in md
        assert "src/billing.py" in md
        assert "WARNING" in md or "⚠️" in md

    def test_layer2_advisory_when_layer3_present(self, full_report):
        md = format_report(full_report)
        assert "(advisory)" not in md
        l2_line = next(line for line in md.splitlines() if "Test File Matching" in line)
        assert "(advisory)" not in l2_line

    def test_layer2_not_advisory_without_layer3(self):
        report = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
                LayerResult("layer2", Verdict.FAIL, "1 fail", [], False),
            ]
        )
        md = format_report(report)
        l2_line = next(line for line in md.splitlines() if "Test File Matching" in line)
        assert "(advisory)" not in l2_line

    def test_full_report_keeps_every_layer_and_every_file_row(self, full_report):
        # The job log is the debugging view: nothing is filtered out of it.
        md = format_report(full_report)
        assert "src/auth.py" in md
        assert "src/billing.py" in md
        assert "Changed lines: 45%" in md

    def test_full_report_keeps_result_line(self, full_report):
        md = format_report(full_report)
        assert md.splitlines()[-1].startswith("**Result:")


class TestTLDR:
    def test_tldr_pass(self):
        """PASS report has TL;DR as first content line after header."""
        r = Report(layers=[LayerResult("layer3", Verdict.PASS, "ok", [])])
        md = format_report(r)
        lines = md.strip().splitlines()
        assert lines[0] == "## 🧪 Test-Guard Report"
        # line 1 is blank, line 2 is TL;DR
        assert "✅" in lines[2] and "PASS" in lines[2], (
            f"Expected TL;DR PASS at line 2, got: {lines[2]}"
        )
        assert "adequate test coverage" in lines[2]

    def test_tldr_fail(self):
        """FAIL report has TL;DR with FAIL message."""
        r = Report(layers=[LayerResult("layer1", Verdict.FAIL, "bad", [])])
        md = format_report(r)
        lines = md.strip().splitlines()
        assert "❌" in lines[2] and "FAIL" in lines[2], (
            f"Expected TL;DR FAIL at line 2, got: {lines[2]}"
        )
        assert "lack adequate" in lines[2]

    def test_tldr_warning(self):
        """WARNING report has TL;DR with WARNING message."""
        r = Report(layers=[LayerResult("layer3", Verdict.WARNING, "warn", [])])
        md = format_report(r)
        lines = md.strip().splitlines()
        assert "⚠️" in lines[2] and "WARNING" in lines[2], (
            f"Expected TL;DR WARNING at line 2, got: {lines[2]}"
        )
        assert "gaps" in lines[2] or "review" in lines[2].lower()

    def test_tldr_skip(self):
        """SKIP report has TL;DR with SKIP message."""
        r = Report(layers=[LayerResult("layer1", Verdict.SKIP, "skip", [])])
        md = format_report(r)
        lines = md.strip().splitlines()
        assert "⏭️" in lines[2] and "SKIP" in lines[2], (
            f"Expected TL;DR SKIP at line 2, got: {lines[2]}"
        )


# ---------------------------------------------------------------------------
# deciding_layers
# ---------------------------------------------------------------------------


class TestDecidingLayers:
    def test_deciding_layers_l3_authoritative(self, full_report):
        assert [lr.layer for lr in full_report.deciding_layers()] == ["layer3"]

    def test_deciding_layers_l1_short_circuit(self, sample_report):
        assert [lr.layer for lr in sample_report.deciding_layers()] == ["layer1"]

    def test_deciding_layers_ai_disabled(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.FAIL, "45%", [], False),
                LayerResult("layer2", Verdict.PASS, "ok", [], True),
            ]
        )
        assert [lr.layer for lr in r.deciding_layers()] == ["layer1", "layer2"]

    def test_deciding_layers_l3_all_skip(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.PASS, "ok", [], False),
                LayerResult("layer2", Verdict.FAIL, "bad", [], False),
                LayerResult("layer3", Verdict.SKIP, "AI unavailable", [], False),
            ]
        )
        assert [lr.layer for lr in r.deciding_layers()] == ["layer1", "layer2"]

    def test_empty_report_has_no_deciding_layers(self):
        assert Report().deciding_layers() == []

    def test_only_layer3_present_decides(self):
        l3 = LayerResult("layer3", Verdict.FAIL, "bad", [], False)
        assert Report(layers=[l3]).deciding_layers() == [l3]

    def test_only_skipped_layer3_present_leaves_nothing_to_decide(self):
        r = Report(layers=[LayerResult("layer3", Verdict.SKIP, "skipped", [], False)])
        assert r.deciding_layers() == []

    def test_last_layer3_result_wins_like_overall_verdict(self):
        first = LayerResult("layer3", Verdict.FAIL, "first", [], False)
        last = LayerResult("layer3", Verdict.PASS, "last", [], False)
        r = Report(layers=[first, last])
        result = r.deciding_layers()
        assert len(result) == 1
        assert result[0] is last

    def test_skipped_last_layer3_falls_back_to_other_layers(self):
        l1 = LayerResult("layer1", Verdict.PASS, "ok", [], False)
        earlier_l3 = LayerResult("layer3", Verdict.FAIL, "ignored", [], False)
        last_l3 = LayerResult("layer3", Verdict.SKIP, "skipped", [], False)
        r = Report(layers=[l1, earlier_l3, last_l3])
        assert r.deciding_layers() == [l1]

    def test_layer3_pass_overrides_failing_lower_layers(self):
        # The MateCat contradiction: L1 and L2 FAIL, L3 PASS, overall PASS.
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.FAIL, "low", [], False),
                LayerResult("layer2", Verdict.FAIL, "none", [], False),
                LayerResult("layer3", Verdict.PASS, "ok", [], False),
            ]
        )
        assert _layer_names(r.deciding_layers()) == ["layer3"]

    def test_lower_layers_keep_report_order(self):
        l1 = LayerResult("layer1", Verdict.SKIP, "a", [], False)
        l2 = LayerResult("layer2", Verdict.PASS, "b", [], False)
        assert Report(layers=[l1, l2]).deciding_layers() == [l1, l2]

    @pytest.mark.parametrize(
        "verdicts",
        [
            (Verdict.FAIL, Verdict.PASS, Verdict.WARNING),
            (Verdict.PASS, Verdict.FAIL, Verdict.PASS),
            (Verdict.WARNING, Verdict.WARNING, Verdict.SKIP),
            (Verdict.PASS, Verdict.PASS, Verdict.PASS),
            (Verdict.FAIL, Verdict.SKIP, Verdict.SKIP),
            (Verdict.SKIP, Verdict.SKIP, Verdict.SKIP),
        ],
    )
    def test_deciding_layers_agree_with_overall_verdict(self, verdicts):
        r = Report(
            layers=[
                LayerResult("layer1", verdicts[0], "d1", [], False),
                LayerResult("layer2", verdicts[1], "d2", [], False),
                LayerResult("layer3", verdicts[2], "d3", [], False),
            ]
        )
        decided = {lr.verdict for lr in r.deciding_layers()}
        assert r.overall_verdict in decided


# ---------------------------------------------------------------------------
# format_verdict_report: PASS
# ---------------------------------------------------------------------------


class TestVerdictReportPass:
    def test_pass_is_one_line(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer3",
                    Verdict.PASS,
                    "ok",
                    [_fv("a.py", Verdict.PASS), _fv("b.py", Verdict.PASS)],
                    False,
                )
            ]
        )
        assert format_verdict_report(r, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): 2 changed files checked by "
            "Per-File Evaluation, no issues."
        )

    def test_pass_counts_distinct_files(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer1", Verdict.PASS, "ok", [_fv("src/a.py", Verdict.PASS, layer="layer1")],
                    False,
                ),
                LayerResult(
                    "layer2", Verdict.PASS, "ok", [_fv("src/a.py", Verdict.PASS, layer="layer2")],
                    True,
                ),
            ]
        )
        assert format_verdict_report(r, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): 1 changed file checked by "
            "Coverage Analysis and Test File Matching, no issues."
        )

    def test_pass_without_file_verdicts(self):
        r = Report(layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)])
        assert format_verdict_report(r, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): checked by Coverage Analysis, no issues."
        )

    def test_pass_names_only_passing_deciding_layers(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "No coverage files provided", [], False),
                LayerResult(
                    "layer2",
                    Verdict.PASS,
                    "ok",
                    [
                        _fv("a.py", Verdict.PASS, layer="layer2"),
                        _fv("b.py", Verdict.PASS, layer="layer2"),
                        _fv("c.py", Verdict.PASS, layer="layer2"),
                    ],
                    False,
                ),
            ]
        )
        assert format_verdict_report(r, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): 3 changed files checked by "
            "Test File Matching, no issues."
        )

    def test_pass_ignores_non_deciding_layers(self):
        # L1 and L2 fail, L3 passes and is authoritative: the PASS line must not
        # mention them or count their files.
        r = Report(
            layers=[
                LayerResult(
                    "layer1", Verdict.FAIL, "low", [_fv("x.py", Verdict.FAIL, layer="layer1")],
                    False,
                ),
                LayerResult(
                    "layer2", Verdict.FAIL, "none", [_fv("y.py", Verdict.FAIL, layer="layer2")],
                    False,
                ),
                LayerResult("layer3", Verdict.PASS, "ok", [_fv("a.py", Verdict.PASS)], False),
            ]
        )
        assert format_verdict_report(r, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): 1 changed file checked by "
            "Per-File Evaluation, no issues."
        )

    def test_pass_reports_skipped_rows_separately(self):
        # A PASS layer can carry SKIP rows (trivial change, AI unavailable). Those files
        # were not checked, so they must not count as "no issues".
        r = Report(
            layers=[
                LayerResult(
                    "layer3",
                    Verdict.PASS,
                    "ok",
                    [_fv("a.py", Verdict.PASS), _fv("b.py", Verdict.SKIP)],
                    False,
                )
            ]
        )
        assert format_verdict_report(r, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): 1 changed file checked by "
            "Per-File Evaluation, no issues; 1 skipped."
        )

    def test_pass_with_only_skipped_rows(self):
        r = Report(
            layers=[LayerResult("layer3", Verdict.PASS, "ok", [_fv("b.py", Verdict.SKIP)], False)]
        )
        assert format_verdict_report(r, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): checked by Per-File Evaluation, no issues; 1 skipped."
        )

    def test_pass_file_skipped_by_one_layer_checked_by_another_counts_as_checked(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.PASS, "ok", [_fv("a.py", Verdict.SKIP)], True),
                LayerResult("layer2", Verdict.PASS, "ok", [_fv("a.py", Verdict.PASS)], True),
            ]
        )
        assert format_verdict_report(r, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): 1 changed file checked by "
            "Coverage Analysis and Test File Matching, no issues."
        )

    def test_skip_line_collapses_multiline_reasons(self):
        r = Report(
            layers=[LayerResult("layer1", Verdict.SKIP, "AI failed:\n  boom\n", [], False)]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert body == "**⏭️ SKIP** (commit abc1234): AI failed: boom"

    def test_pass_stays_one_line_with_many_files(self):
        rows = [_fv(f"f{i}.py", Verdict.PASS) for i in range(31)]
        r = Report(layers=[LayerResult("layer3", Verdict.PASS, "ok", rows, False)])
        body = format_verdict_report(r, HEAD_SHA)
        assert "\n" not in body
        assert "31 changed files" in body

    def test_pass_has_no_table_or_heading(self, full_report):
        full_report.layers[-1] = LayerResult(
            "layer3", Verdict.PASS, "ok", [_fv("a.py", Verdict.PASS)], False
        )
        body = format_verdict_report(full_report, HEAD_SHA)
        assert "|" not in body
        assert "###" not in body

    def test_pass_stays_one_line_even_if_summary_is_set(self):
        r = Report(
            layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)],
            summary="**Why this?**",
        )
        assert "\n" not in format_verdict_report(r, HEAD_SHA)


# ---------------------------------------------------------------------------
# format_verdict_report: SKIP
# ---------------------------------------------------------------------------


class TestVerdictReportSkip:
    def test_skip_is_one_line_with_reasons(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "No coverage files provided", [], False),
                LayerResult("layer2", Verdict.SKIP, "nothing", [], False),
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert body.startswith("**⏭️ SKIP** (commit abc1234): ")
        assert "No coverage files provided" in body and "nothing" in body
        assert "\n" not in body

    def test_skip_joins_reasons_with_semicolon_in_layer_order(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "No coverage files provided", [], False),
                LayerResult("layer2", Verdict.SKIP, "nothing", [], False),
            ]
        )
        assert format_verdict_report(r, HEAD_SHA) == (
            "**⏭️ SKIP** (commit abc1234): No coverage files provided; nothing"
        )

    def test_skip_lists_identical_reasons_once(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "same reason", [], False),
                LayerResult("layer2", Verdict.SKIP, "same reason", [], False),
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert body.count("same reason") == 1

    def test_skip_includes_layer3_reason(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "no coverage", [], False),
                LayerResult("layer2", Verdict.SKIP, "no tests", [], False),
                LayerResult("layer3", Verdict.SKIP, "AI unavailable", [], False),
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "AI unavailable" in body
        assert "no coverage" in body and "no tests" in body

    def test_skip_has_no_table_or_heading(self):
        r = Report(layers=[LayerResult("layer1", Verdict.SKIP, "no coverage", [], False)])
        body = format_verdict_report(r, HEAD_SHA)
        assert "###" not in body and "|" not in body

    def test_empty_report_renders_as_a_skip_line_without_crashing(self):
        body = format_verdict_report(Report(), HEAD_SHA)
        assert body.startswith("**⏭️ SKIP** (commit abc1234)")
        assert "\n" not in body


# ---------------------------------------------------------------------------
# format_verdict_report: FAIL and WARNING
# ---------------------------------------------------------------------------


class TestVerdictReportFailAndWarning:
    def test_warning_shows_only_deciding_layer(self, full_report):
        body = format_verdict_report(full_report, HEAD_SHA)
        assert body.splitlines()[0].startswith("**⚠️ WARNING** (commit abc1234): ")
        assert "### Per-File Evaluation: ⚠️ WARNING" in body
        assert "`src/billing.py`" in body
        assert "Coverage Analysis" not in body and "Test File Matching" not in body
        assert "src/auth.py" not in body
        assert "Result:" not in body

    def test_fail_hides_pass_and_skip_rows(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer3",
                    Verdict.FAIL,
                    "AI verdict: fail",
                    [
                        _fv("a.py", Verdict.PASS, "fine"),
                        _fv("b.py", Verdict.FAIL, "missing edge case"),
                        _fv("c.py", Verdict.SKIP, "trivial"),
                    ],
                    False,
                )
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "`b.py`" in body
        assert "`a.py`" not in body
        assert "`c.py`" not in body

    def test_ai_disabled_shows_failing_layer_only(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer1",
                    Verdict.FAIL,
                    "Changed lines: 45% covered (threshold: 80%)",
                    [],
                    False,
                ),
                LayerResult(
                    "layer2", Verdict.PASS, "ok", [_fv("a.py", Verdict.PASS, layer="layer2")], True
                ),
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "### Coverage Analysis: ❌ FAIL" in body
        assert "Changed lines: 45% covered" in body
        assert "Test File Matching" not in body

    @pytest.mark.parametrize("verdict", [Verdict.FAIL, Verdict.WARNING])
    def test_first_line_is_verdict_commit_and_tldr(self, verdict):
        r = Report(layers=[LayerResult("layer3", verdict, "details", [], False)])
        emoji = VERDICT_EMOJI[verdict]
        first = format_verdict_report(r, HEAD_SHA).splitlines()[0]
        assert first == (
            f"**{emoji} {verdict.value.upper()}** (commit abc1234): {TLDR_MESSAGES[verdict]}"
        )

    def test_layer_block_layout_is_blank_heading_details(self):
        r = Report(
            layers=[LayerResult("layer3", Verdict.FAIL, "AI verdict: fail (82%)", [], False)]
        )
        lines = format_verdict_report(r, HEAD_SHA).splitlines()
        assert lines[1] == ""
        assert lines[2] == "### Per-File Evaluation: ❌ FAIL"
        assert lines[3] == "AI verdict: fail (82%)"

    def test_deciding_layer_fail_without_rows_still_shows_heading_and_details(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.FAIL, "Changed lines: 45% covered", [], True)
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "### Coverage Analysis: ❌ FAIL" in body
        assert "Changed lines: 45% covered" in body
        assert "| File | Verdict | Reason |" not in body

    def test_layer_with_only_pass_rows_shows_no_table(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer3", Verdict.FAIL, "AI verdict: fail", [_fv("a.py", Verdict.PASS)], False
                )
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "### Per-File Evaluation: ❌ FAIL" in body
        assert "| File | Verdict | Reason |" not in body
        assert "`a.py`" not in body

    def test_table_has_header_separator_and_row_in_todays_format(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer3",
                    Verdict.FAIL,
                    "AI verdict: fail",
                    [_fv("src/billing.py", Verdict.FAIL, "No edge case test for negatives")],
                    False,
                )
            ]
        )
        lines = format_verdict_report(r, HEAD_SHA).splitlines()
        header = lines.index("| File | Verdict | Reason |")
        assert lines[header + 1] == "|---|---|---|"
        assert lines[header + 2] == (
            "| `src/billing.py` | ❌ fail | No edge case test for negatives |"
        )
        assert lines[header - 1] == ""

    def test_warning_rows_are_shown_alongside_fail_rows(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer3",
                    Verdict.FAIL,
                    "AI verdict: fail",
                    [
                        _fv("a.py", Verdict.FAIL, "no test"),
                        _fv("b.py", Verdict.WARNING, "weak test"),
                        _fv("c.py", Verdict.PASS, "fine"),
                    ],
                    False,
                )
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "| `a.py` | ❌ fail | no test |" in body
        assert "| `b.py` | ⚠️ warning | weak test |" in body
        assert "`c.py`" not in body

    def test_rows_keep_report_order(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer3",
                    Verdict.FAIL,
                    "AI verdict: fail",
                    [_fv("z.py", Verdict.FAIL), _fv("a.py", Verdict.FAIL)],
                    False,
                )
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert body.index("`z.py`") < body.index("`a.py`")

    def test_non_deciding_failing_layers_are_never_shown(self):
        r = Report(
            layers=[
                LayerResult(
                    "layer1", Verdict.FAIL, "Changed lines: 10%", [_fv("x.py", Verdict.FAIL)], False
                ),
                LayerResult(
                    "layer2", Verdict.FAIL, "File matching: 1 fail", [_fv("y.py", Verdict.FAIL)],
                    False,
                ),
                LayerResult(
                    "layer3", Verdict.FAIL, "AI verdict: fail", [_fv("z.py", Verdict.FAIL)], False
                ),
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "### Per-File Evaluation: ❌ FAIL" in body
        assert body.count("###") == 1
        assert "Coverage Analysis" not in body and "Test File Matching" not in body
        assert "Changed lines: 10%" not in body
        assert "`x.py`" not in body and "`y.py`" not in body

    def test_ai_disabled_two_problem_layers_are_both_shown_in_order(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.FAIL, "Changed lines: 45%", [], False),
                LayerResult(
                    "layer2",
                    Verdict.WARNING,
                    "File matching: 1 warning",
                    [_fv("w.py", Verdict.WARNING, "weak", layer="layer2")],
                    False,
                ),
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert body.splitlines()[0].startswith("**❌ FAIL**")
        assert body.index("### Coverage Analysis: ❌ FAIL") < body.index(
            "### Test File Matching: ⚠️ WARNING"
        )
        assert "`w.py`" in body

    def test_deciding_layer_with_pass_or_skip_verdict_is_not_shown_in_a_fail_report(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.SKIP, "No coverage files provided", [], False),
                LayerResult(
                    "layer2", Verdict.FAIL, "File matching: 1 fail",
                    [_fv("y.py", Verdict.FAIL, layer="layer2")], False,
                ),
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "Coverage Analysis" not in body
        assert "No coverage files provided" not in body
        assert "### Test File Matching: ❌ FAIL" in body

    def test_l3_skip_falls_back_and_hides_layer3(self):
        r = Report(
            layers=[
                LayerResult("layer1", Verdict.FAIL, "Changed lines: 45%", [], False),
                LayerResult("layer2", Verdict.PASS, "ok", [], False),
                LayerResult("layer3", Verdict.SKIP, "AI unavailable, not evaluated", [], False),
            ]
        )
        body = format_verdict_report(r, HEAD_SHA)
        assert "### Coverage Analysis: ❌ FAIL" in body
        assert "Per-File Evaluation" not in body
        assert "AI unavailable" not in body

    def test_no_result_line_for_any_verdict(self):
        for verdict in Verdict:
            r = Report(
                layers=[
                    LayerResult(
                        "layer3", verdict, "details", [_fv("a.py", Verdict.FAIL)], False
                    )
                ]
            )
            assert "**Result:" not in format_verdict_report(r, HEAD_SHA), verdict

    def test_no_full_report_header(self, full_report):
        assert "## 🧪 Test-Guard Report" not in format_verdict_report(full_report, HEAD_SHA)

    def test_no_collapsible_details_element(self, full_report):
        assert "<details>" not in format_verdict_report(full_report, HEAD_SHA)


# ---------------------------------------------------------------------------
# format_verdict_report: summary and SHA
# ---------------------------------------------------------------------------


class TestVerdictReportSummaryAndSha:
    def test_summary_appended_after_rule(self, full_report):
        full_report.summary = "**Why this WARNING?**"
        assert format_verdict_report(full_report, HEAD_SHA).endswith(
            "---\n\n**Why this WARNING?**"
        )

    def test_summary_is_separated_from_the_table_by_a_blank_line_and_rule(self, full_report):
        full_report.summary = "**Why this WARNING?**"
        body = format_verdict_report(full_report, HEAD_SHA)
        assert "\n\n---\n\n**Why this WARNING?**" in body

    def test_summary_keeps_multiline_markdown_verbatim(self, full_report):
        full_report.summary = "**Why this WARNING?**\n- Coverage config issue.\n- Second point."
        assert format_verdict_report(full_report, HEAD_SHA).endswith(full_report.summary)

    def test_no_rule_when_summary_is_none(self, full_report):
        full_report.summary = None
        body = format_verdict_report(full_report, HEAD_SHA)
        assert "\n---\n" not in body

    def test_no_rule_when_summary_is_empty(self, full_report):
        full_report.summary = ""
        body = format_verdict_report(full_report, HEAD_SHA)
        assert "\n---\n" not in body

    def test_summary_is_not_added_to_a_skip_line(self):
        r = Report(
            layers=[LayerResult("layer1", Verdict.SKIP, "no coverage", [], False)],
            summary="**Why?**",
        )
        assert "\n" not in format_verdict_report(r, HEAD_SHA)

    def test_head_sha_is_shortened_to_seven_chars(self):
        r = Report(layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)])
        body = format_verdict_report(r, "0123456789abcdef" * 2 + "01234567")
        assert "(commit 0123456)" in body
        assert "01234567)" not in body
        assert "0123456789" not in body

    @pytest.mark.parametrize("verdict", list(Verdict))
    def test_every_verdict_shows_the_short_sha_on_the_first_line(self, verdict):
        r = Report(layers=[LayerResult("layer3", verdict, "details", [], False)])
        assert "(commit abc1234)" in format_verdict_report(r, HEAD_SHA).splitlines()[0]

    def test_short_sha_input_is_shown_as_is(self):
        r = Report(layers=[LayerResult("layer1", Verdict.PASS, "ok", [], True)])
        assert "(commit abc123)" in format_verdict_report(r, "abc123")

    def test_verdict_line_uses_overall_verdict_emoji(self):
        cases = {
            Verdict.PASS: "**✅ PASS**",
            Verdict.SKIP: "**⏭️ SKIP**",
            Verdict.FAIL: "**❌ FAIL**",
            Verdict.WARNING: "**⚠️ WARNING**",
        }
        for verdict, prefix in cases.items():
            r = Report(layers=[LayerResult("layer3", verdict, "details", [], False)])
            assert format_verdict_report(r, HEAD_SHA).startswith(prefix), verdict


# ---------------------------------------------------------------------------
# truncate_body
# ---------------------------------------------------------------------------


class TestTruncateBody:
    def test_truncate_body(self):
        assert truncate_body("short") == "short"
        out = truncate_body("x" * 70_000)
        assert len(out) <= 60_000
        assert out.endswith("See the job log for the full report.*")

    def test_body_under_budget_is_unchanged(self):
        body = "y" * (BODY_BUDGET - 1)
        assert truncate_body(body) == body

    def test_body_exactly_at_budget_is_unchanged(self):
        body = "y" * BODY_BUDGET
        assert truncate_body(body) == body

    def test_body_one_over_budget_is_truncated_within_budget(self):
        out = truncate_body("y" * (BODY_BUDGET + 1))
        assert len(out) <= BODY_BUDGET
        assert out.endswith(TRUNCATION_NOTICE)

    def test_truncation_notice_points_to_the_job_log_not_the_pr_comment(self):
        out = truncate_body("y" * 70_000)
        assert out.endswith(TRUNCATION_NOTICE)
        assert "PR comment" not in out

    def test_truncation_keeps_the_start_of_the_body(self):
        out = truncate_body("HEAD" + "y" * 70_000)
        assert out.startswith("HEADyyyy")

    def test_custom_budget_is_honoured(self):
        out = truncate_body("z" * 1_000, budget=300)
        assert len(out) <= 300
        assert out.endswith(TRUNCATION_NOTICE)

    def test_custom_budget_leaves_smaller_body_alone(self):
        assert truncate_body("z" * 300, budget=300) == "z" * 300

    def test_default_budget_is_body_budget(self):
        body = "q" * (BODY_BUDGET + 500)
        assert truncate_body(body) == truncate_body(body, BODY_BUDGET)

    def test_truncated_real_report_stays_within_budget(self):
        rows = [_fv(f"src/f{i}.py", Verdict.FAIL, "x" * 80) for i in range(2_000)]
        r = Report(layers=[LayerResult("layer3", Verdict.FAIL, "AI verdict: fail", rows, False)])
        body = format_verdict_report(r, HEAD_SHA)
        assert len(body) > BODY_BUDGET
        out = truncate_body(body)
        assert len(out) <= BODY_BUDGET
        assert out.startswith("**❌ FAIL** (commit abc1234)")



class TestVerdictReportEdgeWording:
    def test_empty_report_gives_a_reason_instead_of_a_dangling_colon(self):
        out = format_verdict_report(Report(layers=[]), "1234567" + "0" * 33)
        assert out == (
            "**\u23ed\ufe0f SKIP** (commit 1234567): "
            "Unable to evaluate; no layers produced a verdict."
        )

    def test_no_em_dash_in_any_verdict_message(self):
        assert all("\u2014" not in msg for msg in report_render.TLDR_MESSAGES.values())


class TestFormatComment:
    RUN_URL = "https://github.com/o/r/actions/runs/42"
    VERDICT = "**\u2705 PASS** (commit abc1234): 2 changed files checked, no issues."

    def test_opens_with_the_test_guard_title(self):
        out = report_render.format_comment(self.VERDICT, self.RUN_URL)
        assert out.splitlines()[0] == "## \U0001f9ea Test-Guard"

    def test_keeps_the_verdict_report_verbatim_after_the_title(self):
        out = report_render.format_comment(self.VERDICT, self.RUN_URL)
        assert out.splitlines()[2] == self.VERDICT

    def test_footer_links_the_job_log_and_the_project(self):
        out = report_render.format_comment(self.VERDICT, self.RUN_URL)
        footer = out.splitlines()[-1]
        assert footer.startswith("<sub>") and footer.endswith("</sub>")
        assert f"[job log]({self.RUN_URL})" in footer
        assert "Powered by [Test-Guard](https://github.com/Ostico/test-guard)" in footer

    def test_footer_without_a_run_url_still_names_the_project(self):
        out = report_render.format_comment(self.VERDICT, None)
        footer = out.splitlines()[-1]
        assert "job log" not in footer
        assert "Powered by [Test-Guard](https://github.com/Ostico/test-guard)" in footer

    def test_multiline_verdict_report_sits_between_title_and_footer(self):
        body = "**\u274c FAIL** (commit abc1234): x\n\n| File | Verdict | Reason |"
        out = report_render.format_comment(body, self.RUN_URL)
        assert f"\n\n{body}\n\n<sub>" in out

    def test_no_em_dash_in_title_or_footer(self):
        assert "\u2014" not in report_render.format_comment("x", self.RUN_URL)
