# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Tests for the report renderer: full report, deciding layers, verdict report, truncation."""

import re
from collections.abc import Callable

import pytest

from src import report_render
from src.models import (
    FileVerdict,
    LayerResult,
    Mutant,
    MutantStatus,
    MutationFileStats,
    Report,
    Verdict,
)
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
        # Layer 0 adds its own name (TestLayer0Constants); Layers 1 to 3 keep theirs.
        assert {k: v for k, v in LAYER_DISPLAY_NAMES.items() if k != "layer0"} == {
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


# ---------------------------------------------------------------------------
# Layer 0 rendering and escaping of untrusted text
# ---------------------------------------------------------------------------

ZWSP = "\u200b"
MORE_RE = re.compile(r"\.\.\. and (\d+) more survived mutants?")
MUT_DIFF = "--- Original\n+++ New\n@@ @@\n-    return $a > $b;\n+    return $a >= $b;\n"


def _survivor(file: str, line: int, mutator: str = "GreaterThan", diff: str = MUT_DIFF) -> Mutant:
    return Mutant(file, line, mutator, MutantStatus.SURVIVED, diff)


def _fstats(file: str, killed: int, survivors: list[Mutant]) -> MutationFileStats:
    return MutationFileStats(file, killed, len(survivors), tuple(survivors))


def _l0(
    verdict: Verdict, stats: list[MutationFileStats], file_verdicts: dict[str, Verdict]
) -> LayerResult:
    """A Layer 0 result shaped like run_layer0's: one FileVerdict per stats entry."""
    killed = sum(s.killed for s in stats)
    survived = sum(s.survived for s in stats)
    fvs = [
        FileVerdict(
            s.file,
            file_verdicts[s.file],
            f"covered MSI {s.msi:.1f}% ({s.killed} killed, {s.survived} survived)",
            "layer0",
        )
        for s in stats
    ]
    return LayerResult(
        "layer0",
        verdict,
        f"Covered MSI on the changed lines (threshold 80%): {killed} killed, {survived} survived",
        fvs,
        short_circuit=verdict == Verdict.FAIL,
        mutation_stats=stats,
    )


def _diff_of_length(n: int) -> str:
    """A two-line diff of exactly n characters."""
    k = (n - 3) // 2
    diff = "-" + "a" * k + "\n" + "+" + "b" * (n - k - 4) + "\n"
    assert len(diff) == n
    return diff


def _big_stats(files: int = 5, per_file: int = 100, diff_len: int = 300) -> list[MutationFileStats]:
    return [
        _fstats(
            f"src/mod{i}.py",
            0,
            [
                _survivor(f"src/mod{i}.py", j, diff=_diff_of_length(diff_len))
                for j in range(1, per_file + 1)
            ],
        )
        for i in range(files)
    ]


def _big_l0_report() -> Report:
    stats = _big_stats()
    return Report(layers=[_l0(Verdict.FAIL, stats, {s.file: Verdict.FAIL for s in stats})])


def _all_survivors(stats: list[MutationFileStats]) -> list[Mutant]:
    return [m for s in stats for m in s.survivors]


def _shown(text: str, survivors: list[Mutant]) -> int:
    """How many survivors appear as a `path:line` code span in text."""
    return sum(1 for m in survivors if report_render.code_span(f"{m.file}:{m.line}") in text)


def _gfm_code_span_content(span: str) -> str:
    """Parse one GFM code span; return the text a reader sees.

    Fails if the closing run does not match the opening run, or if a run of the same
    length inside would close the span early.
    """
    opening = re.match(r"`+", span)
    assert opening, span
    n = len(opening.group())
    assert span.endswith("`" * n) and span[-n - 1] != "`", span
    content = span[n:-n]
    assert all(len(run) != n for run in re.findall(r"`+", content)), span
    if content.startswith(" ") and content.endswith(" ") and content.strip(" "):
        content = content[1:-1]
    return content


def _fence_len(text: str) -> int:
    opening = re.match(r"`+", text)
    assert opening, text
    return len(opening.group())


def _fenced_blocks(text: str) -> list[tuple[str, str, bool]]:
    """CommonMark backtick fences in text as (info, content, closed)."""
    blocks: list[tuple[str, str, bool]] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        opening = re.fullmatch(r"(`{3,})([^`]*)", lines[i])
        if not opening:
            i += 1
            continue
        n = len(opening.group(1))
        body: list[str] = []
        i += 1
        closed = False
        while i < len(lines):
            if re.fullmatch(rf"`{{{n},}}\s*", lines[i]):
                closed = True
                i += 1
                break
            body.append(lines[i])
            i += 1
        blocks.append((opening.group(2).strip(), "\n".join(body), closed))
    return blocks


def _unescaped_pipes(line: str) -> int:
    return len(re.findall(r"(?<!\\)\|", line))


def _outside_code_spans(line: str) -> str:
    return re.sub(r"(`+).*?\1", "", line)


# "**bold** @x" as plain text: every * escaped, the mention broken.
BOLD_MENTION_ESCAPED = "\\*\\*bold\\*\\* @" + ZWSP + "x"


class TestLayer0Constants:
    def test_layer0_display_name_is_mutation_evidence(self):
        assert LAYER_DISPLAY_NAMES["layer0"] == "Mutation Evidence"

    def test_mutation_detail_budget_is_40000(self):
        assert report_render.MUTATION_DETAIL_BUDGET == 40_000

    def test_mutation_detail_budget_fits_inside_the_body_budget(self):
        assert report_render.MUTATION_DETAIL_BUDGET < BODY_BUDGET

    def test_summary_context_names_layer0_mutation_evidence(self):
        from src.summary import _build_summary_context

        stats = [_fstats("src/a.py", 1, [_survivor("src/a.py", 3)])]
        report = Report(layers=[_l0(Verdict.FAIL, stats, {"src/a.py": Verdict.FAIL})])
        ctx = _build_summary_context(report, ["src/a.py"], [], False)
        assert "### Mutation Evidence: FAIL" in ctx


class TestEscapeCell:
    def test_pipe_is_backslash_escaped(self):
        assert report_render.escape_cell("a|b") == "a\\|b"

    def test_every_pipe_is_escaped(self):
        assert report_render.escape_cell("a|b|c") == "a\\|b\\|c"

    def test_crlf_lf_mix_becomes_single_spaces(self):
        assert report_render.escape_cell("x\r\ny\nz") == "x y z"

    def test_crlf_is_one_space_not_two(self):
        assert report_render.escape_cell("a\r\nb") == "a b"

    def test_lone_cr_becomes_one_space(self):
        assert report_render.escape_cell("a\rb") == "a b"

    def test_lf_becomes_one_space(self):
        assert report_render.escape_cell("a\nb") == "a b"

    def test_mention_gets_a_zero_width_space(self):
        assert report_render.escape_cell("@octocat") == "@\u200boctocat"

    def test_every_mention_is_broken(self):
        assert report_render.escape_cell("@a and @b") == f"@{ZWSP}a and @{ZWSP}b"

    def test_empty_string_stays_empty(self):
        assert report_render.escape_cell("") == ""

    def test_text_without_special_characters_is_unchanged(self):
        text = "covered MSI 75.0% (3 killed, 1 survived) in src/foo.py"
        assert report_render.escape_cell(text) == text

    def test_already_escaped_pipe_still_has_a_backslash_before_it(self):
        out = report_render.escape_cell("a\\|b")
        assert out.count("|") == 1
        assert "\\|" in out

    def test_output_has_no_line_break(self):
        out = report_render.escape_cell("a\r\n\r\nb\n\nc\rd")
        assert "\n" not in out and "\r" not in out


class TestCodeSpan:
    def test_plain_text_uses_single_backticks(self):
        assert report_render.code_span("x") == "`x`"

    def test_one_backtick_inside_uses_a_longer_run(self):
        out = report_render.code_span("a`b")
        assert out.startswith("``")
        assert "a`b" in out

    def test_one_backtick_inside_reads_back_as_the_original(self):
        assert _gfm_code_span_content(report_render.code_span("a`b")) == "a`b"

    def test_run_of_two_inside_reads_back_as_the_original(self):
        out = report_render.code_span("a``b")
        assert _fence_len(out) > 2
        assert _gfm_code_span_content(out) == "a``b"

    def test_run_of_three_inside_reads_back_as_the_original(self):
        out = report_render.code_span("a```b")
        assert _fence_len(out) > 3
        assert _gfm_code_span_content(out) == "a```b"

    def test_mixed_runs_use_a_run_longer_than_the_longest(self):
        out = report_render.code_span("a`b``c")
        assert _fence_len(out) > 2
        assert _gfm_code_span_content(out) == "a`b``c"

    def test_leading_backtick_is_padded_with_spaces(self):
        out = report_render.code_span("`x")
        fence = "`" * _fence_len(out)
        assert out.startswith(fence + " ") and out.endswith(" " + fence)
        assert _gfm_code_span_content(out) == "`x"

    def test_trailing_backtick_is_padded_with_spaces(self):
        out = report_render.code_span("x`")
        fence = "`" * _fence_len(out)
        assert out.startswith(fence + " ") and out.endswith(" " + fence)
        assert _gfm_code_span_content(out) == "x`"

    def test_mention_in_path_stays_inside_the_span(self):
        out = report_render.code_span("src/@team/a.py")
        assert _gfm_code_span_content(out) == "src/@team/a.py"


class TestCodeBlock:
    def test_triple_backticks_inside_give_a_fence_of_four(self):
        out = report_render.code_block("a\n```\nb")
        assert out.split("\n")[0] == "````"

    def test_plain_text_fence_is_at_least_three_backticks(self):
        first = report_render.code_block("x").split("\n")[0]
        assert re.fullmatch(r"`{3,}", first)

    def test_fence_is_longer_than_a_run_of_six(self):
        first = report_render.code_block("a `````` b").split("\n")[0]
        assert len(first) > 6

    def test_lang_comes_right_after_the_opening_fence(self):
        first = report_render.code_block("x", "diff").split("\n")[0]
        assert re.fullmatch(r"`{3,}diff", first)

    def test_no_lang_leaves_the_opening_fence_bare(self):
        first = report_render.code_block("x").split("\n")[0]
        assert set(first) == {"`"}

    def test_text_without_final_newline_closes_on_its_own_line(self):
        out = report_render.code_block("x", "diff")
        assert re.fullmatch(r"`{3,}", out.split("\n")[-1])

    def test_text_with_final_newline_closes_on_its_own_line(self):
        out = report_render.code_block("x\n", "diff")
        assert re.fullmatch(r"`{3,}", out.rstrip("\n").split("\n")[-1])

    def test_closing_fence_is_at_least_as_long_as_the_opening_fence(self):
        out = report_render.code_block("a\n```\nb", "diff")
        lines = out.rstrip("\n").split("\n")
        assert len(lines[-1]) >= _fence_len(lines[0])

    def test_content_reads_back_as_one_closed_block(self):
        text = "-a\n+b"
        blocks = _fenced_blocks(report_render.code_block(text, "diff"))
        assert blocks == [("diff", text, True)]

    def test_inner_fence_with_info_string_cannot_close_or_open_a_block(self):
        text = "```diff\n-a\n```\n+@user"
        blocks = _fenced_blocks(report_render.code_block(text, "diff"))
        assert blocks == [("diff", text, True)]


@pytest.mark.parametrize(
    "render",
    [format_report, lambda r: format_verdict_report(r, HEAD_SHA)],
    ids=["job_log", "verdict_report"],
)
class TestRowEscaping:
    @staticmethod
    def _report(file: str, reason: str) -> Report:
        rows = [_fv(file, Verdict.FAIL, reason)]
        return Report(layers=[LayerResult("layer3", Verdict.FAIL, "AI", rows)])

    def test_row_with_pipe_and_newline_stays_one_line(self, render):
        body = render(self._report("src/a|b.py", "line1\n@team"))
        rows = [line for line in body.splitlines() if "line1" in line]
        assert len(rows) == 1
        assert "src/a" in rows[0] and "team" in rows[0]

    def test_pipe_in_file_is_escaped(self, render):
        body = render(self._report("src/a|b.py", "line1\n@team"))
        row = next(line for line in body.splitlines() if "line1" in line)
        assert "a\\|b.py" in row

    def test_mention_in_reason_is_broken(self, render):
        body = render(self._report("src/a|b.py", "line1\n@team"))
        row = next(line for line in body.splitlines() if "line1" in line)
        assert f"@{ZWSP}team" in row

    def test_row_keeps_three_cells(self, render):
        body = render(self._report("src/a|b.py", "x|y\n@team"))
        row = next(line for line in body.splitlines() if "src/a" in line)
        assert _unescaped_pipes(row) == 4

    def test_pipe_in_reason_is_escaped(self, render):
        body = render(self._report("src/a.py", "x|y"))
        row = next(line for line in body.splitlines() if "src/a.py" in line)
        assert "x\\|y" in row

    def test_crlf_in_reason_stays_one_line(self, render):
        body = render(self._report("src/a.py", "first\r\nsecond\rthird"))
        rows = [line for line in body.splitlines() if "first" in line]
        assert len(rows) == 1
        assert "second" in rows[0] and "third" in rows[0]

    def test_newline_in_file_stays_one_line(self, render):
        body = render(self._report("src/a\nb.py", "reason"))
        rows = [line for line in body.splitlines() if "reason" in line]
        assert len(rows) == 1
        assert "src/a" in rows[0] and "b.py" in rows[0]

    def test_mention_in_file_pings_nobody(self, render):
        body = render(self._report("src/@team/a.py", "reason"))
        row = next(line for line in body.splitlines() if "reason" in line)
        assert "@team" not in _outside_code_spans(row)

    def test_backtick_in_file_keeps_the_path_in_one_code_span(self, render):
        body = render(self._report("src/we`ird.py", "reason"))
        row = next(line for line in body.splitlines() if "reason" in line)
        assert report_render.code_span("src/we`ird.py") in row


class TestReasonIsPlainText:
    """The verdict report shows a reason as text: in split mode a fork PR can forge it."""

    FORGED = "[x](http://e) ![i](http://e/p.png) <img src=x> <!-- **b** &#64;a"

    @staticmethod
    def _row(render: Callable[[Report], str], reason: str) -> str:
        rows = [_fv("src/a.py", Verdict.FAIL, reason)]
        report = Report(layers=[LayerResult("layer2", Verdict.FAIL, "x", rows)])
        return next(line for line in render(report).splitlines() if "src/a.py" in line)

    def test_reason_is_plain_text(self):
        row = self._row(lambda r: format_verdict_report(r, HEAD_SHA), self.FORGED)
        assert "\\[x\\](http://e)" in row
        assert "!\\[i\\](http://e/p.png)" in row
        assert "\\<img src=x\\>" in row
        assert "\\<!--" in row
        assert "\\*\\*b\\*\\*" in row
        assert "\\&" in row

    def test_issue_reference_in_reason_links_nothing(self):
        row = self._row(lambda r: format_verdict_report(r, HEAD_SHA), "see #12, o/r#3, not #x")
        assert f"see \\#{ZWSP}12, o/r\\#{ZWSP}3, not \\#x" in row

    def test_job_log_keeps_the_reason_readable(self):
        # Nobody renders the job log: it only stays one line, with no column break.
        shown = self.FORGED.replace("@", f"@{ZWSP}")
        assert f"| {shown} |" in self._row(format_report, self.FORGED)


class TestPlainTextEscape:
    """Mutator names are plain text: each Markdown character gets a backslash."""

    @staticmethod
    def _render(mutator: str) -> str:
        stats = [_fstats("src/a.py", 0, [_survivor("src/a.py", 3, mutator)])]
        return "\n".join(report_render.format_mutation_details(stats, {"src/a.py"}, None))

    @pytest.mark.parametrize("char", list("\\`*_[]<>#|~&"))
    def test_markdown_character_gets_a_backslash(self, char):
        out = self._render(f"a{char}b")
        assert f"a\\{char}b" in out

    def test_mention_gets_a_zero_width_space(self):
        out = self._render("a@b")
        assert f"a@{ZWSP}b" in out

    def test_issue_number_gets_a_zero_width_space(self):
        out = self._render("a#1")
        assert f"a\\#{ZWSP}1" in out

    def test_html_entity_is_shown_not_decoded(self):
        out = self._render("&#64;x")
        assert f"\\&\\#{ZWSP}64;x" in out

    def test_plain_mutator_is_unchanged(self):
        assert "ArithmeticOperator" in self._render("ArithmeticOperator")

    def test_bold_and_mention_are_both_escaped(self):
        out = self._render("**bold** @x")
        assert BOLD_MENTION_ESCAPED in out
        assert "**bold**" not in out

    def test_html_tag_is_escaped(self):
        out = self._render("<img src=x>")
        assert not re.search(r"(?<!\\)<img", out)
        assert "\\<img src=x\\>" in out


class TestFormatMutationDetails:
    def test_returns_a_list_of_strings(self):
        stats = [_fstats("src/a.py", 1, [_survivor("src/a.py", 3)])]
        out = report_render.format_mutation_details(stats, {"src/a.py"}, None)
        assert isinstance(out, list) and all(isinstance(x, str) for x in out)

    def test_lists_only_threshold_files(self):
        stats = [
            _fstats("src/a.py", 1, [_survivor("src/a.py", 3)]),
            _fstats("src/b.py", 9, [_survivor("src/b.py", 5)]),
        ]
        out = "\n".join(report_render.format_mutation_details(stats, {"src/a.py"}, None))
        assert "src/a.py" in out
        assert "src/b.py" not in out

    def test_empty_threshold_set_lists_no_file(self):
        stats = [_fstats("src/a.py", 1, [_survivor("src/a.py", 3)])]
        out = "\n".join(report_render.format_mutation_details(stats, set(), None))
        assert "src/a.py" not in out

    def test_file_line_has_path_span_msi_and_counts(self):
        survivors = [_survivor("src/a.py", n) for n in (3, 4, 5, 6)]
        stats = [_fstats("src/a.py", 13, survivors)]  # 17 counted, MSI 76.47%
        out = report_render.format_mutation_details(stats, {"src/a.py"}, None)
        span = report_render.code_span("src/a.py")
        line = next(x for x in "\n".join(out).split("\n") if span in x)
        assert "76" in line
        for n in (17, 13, 4):
            assert re.search(rf"(?<![\d.]){n}(?!\d)", line), (n, line)

    def test_file_line_comes_before_its_survivors(self):
        stats = [_fstats("src/a.py", 1, [_survivor("src/a.py", 3)])]
        out = "\n".join(report_render.format_mutation_details(stats, {"src/a.py"}, None))
        file_at = out.index(report_render.code_span("src/a.py"))
        assert file_at < out.index(report_render.code_span("src/a.py:3"))

    def test_survivor_line_is_path_line_span_then_escaped_mutator(self):
        stats = [_fstats("src/a.py", 1, [_survivor("src/a.py", 3, "Greater_Than")])]
        out = "\n".join(report_render.format_mutation_details(stats, {"src/a.py"}, None))
        span = report_render.code_span("src/a.py:3")
        line = next(x for x in out.split("\n") if span in x)
        assert line.index(span) < line.index("Greater\\_Than")

    def test_backtick_in_survivor_path_stays_in_one_span(self):
        path = "src/we`ird.py"
        stats = [_fstats(path, 1, [_survivor(path, 3)])]
        out = "\n".join(report_render.format_mutation_details(stats, {path}, None))
        assert report_render.code_span(f"{path}:3") in out

    def test_each_survivor_diff_is_one_diff_block(self):
        diffs = ["-a\n+b\n", "-c\n+d\n"]
        survivors = [_survivor("src/a.py", i + 1, diff=d) for i, d in enumerate(diffs)]
        stats = [_fstats("src/a.py", 1, survivors)]
        out = "\n".join(report_render.format_mutation_details(stats, {"src/a.py"}, None))
        blocks = _fenced_blocks(out)
        assert [(info, closed) for info, _, closed in blocks] == [("diff", True)] * 2
        assert [c.rstrip("\n") for _, c, _ in blocks] == [d.rstrip("\n") for d in diffs]

    def test_diff_with_triple_backticks_stays_in_one_block(self):
        diff = "-a\n+```\n+@user\n"
        stats = [_fstats("src/a.py", 1, [_survivor("src/a.py", 3, diff=diff)])]
        out = "\n".join(report_render.format_mutation_details(stats, {"src/a.py"}, None))
        blocks = _fenced_blocks(out)
        assert len(blocks) == 1
        assert blocks[0][1].rstrip("\n") == diff.rstrip("\n") and blocks[0][2]

    def test_survivor_without_diff_is_still_listed(self):
        stats = [_fstats("src/a.py", 1, [_survivor("src/a.py", 3, diff="")])]
        out = "\n".join(report_render.format_mutation_details(stats, {"src/a.py"}, None))
        assert report_render.code_span("src/a.py:3") in out

    def test_files_and_survivors_keep_report_order(self):
        stats = [
            _fstats("src/b.py", 1, [_survivor("src/b.py", 9), _survivor("src/b.py", 2)]),
            _fstats("src/a.py", 1, [_survivor("src/a.py", 1)]),
        ]
        files = {"src/a.py", "src/b.py"}
        out = "\n".join(report_render.format_mutation_details(stats, files, None))
        keys = ["src/b.py:9", "src/b.py:2", "src/a.py:1"]
        positions = [out.index(report_render.code_span(k)) for k in keys]
        assert positions == sorted(positions)

    def test_no_budget_lists_all_500(self):
        stats = _big_stats()
        files = {s.file for s in stats}
        out = "\n".join(report_render.format_mutation_details(stats, files, None))
        assert _shown(out, _all_survivors(stats)) == 500

    def test_no_budget_has_no_more_line(self):
        stats = _big_stats()
        files = {s.file for s in stats}
        out = "\n".join(report_render.format_mutation_details(stats, files, None))
        assert not MORE_RE.search(out)

    def test_budget_above_the_full_size_has_no_more_line(self):
        stats = _big_stats(files=2, per_file=3)
        files = {s.file for s in stats}
        full = report_render.format_mutation_details(stats, files, None)
        budget = len("\n".join(full)) + len(full) + 10
        out = "\n".join(report_render.format_mutation_details(stats, files, budget))
        assert not MORE_RE.search(out)
        assert _shown(out, _all_survivors(stats)) == 6

    @staticmethod
    def _cut() -> tuple[list[str], list[Mutant], int]:
        """Three files of ten survivors, cut by half the full section's size."""
        stats = _big_stats(files=3, per_file=10, diff_len=200)
        files = {s.file for s in stats}
        full = report_render.format_mutation_details(stats, files, None)
        budget = len("\n".join(full)) // 2
        out = report_render.format_mutation_details(stats, files, budget)
        return out, _all_survivors(stats), budget

    def test_budget_cut_ends_with_the_more_line(self):
        out, _, _ = self._cut()
        last = [x for x in "\n".join(out).split("\n") if x.strip()][-1]
        assert MORE_RE.fullmatch(last.strip())

    def test_budget_cut_shows_some_but_not_all(self):
        out, survivors, _ = self._cut()
        assert 0 < _shown("\n".join(out), survivors) < len(survivors)

    def test_budget_cut_counts_every_hidden_survivor(self):
        out, survivors, _ = self._cut()
        joined = "\n".join(out)
        match = MORE_RE.search(joined)
        assert match
        assert int(match.group(1)) + _shown(joined, survivors) == len(survivors)

    def test_budget_cut_section_fits_the_budget(self):
        out, _, budget = self._cut()
        shown_part = "\n".join(x for x in out if not MORE_RE.search(x))
        assert len(shown_part) <= budget

    def test_budget_cut_leaves_no_block_open(self):
        out, _, _ = self._cut()
        assert all(closed for _, _, closed in _fenced_blocks("\n".join(out)))

    def test_budget_cut_keeps_each_shown_diff_whole(self):
        out, survivors, _ = self._cut()
        joined = "\n".join(out)
        blocks = _fenced_blocks(joined)
        assert len(blocks) == _shown(joined, survivors)
        assert {c.rstrip("\n") for _, c, _ in blocks} == {survivors[0].diff.rstrip("\n")}

    def test_tiny_budget_hides_every_survivor(self):
        stats = _big_stats(files=2, per_file=3)
        files = {s.file for s in stats}
        out = "\n".join(report_render.format_mutation_details(stats, files, 1))
        match = MORE_RE.search(out)
        assert match and int(match.group(1)) == 6


class TestLayer0Verdict:
    FILE = "src/a.py"

    def _fail_report(self, mutator: str = "GreaterThan", diff: str = MUT_DIFF) -> Report:
        survivors = [_survivor(self.FILE, n, mutator, diff) for n in (3, 4, 5, 6)]
        stats = [_fstats(self.FILE, 13, survivors)]  # 17 counted, MSI 76.47%
        return Report(layers=[_l0(Verdict.FAIL, stats, {self.FILE: Verdict.FAIL})])

    @staticmethod
    def _warning_plus_l3_pass() -> Report:
        stats = [
            _fstats("src/weak.py", 1, [_survivor("src/weak.py", 7)]),
            _fstats("src/strong.py", 4, [_survivor("src/strong.py", 9)]),  # 80%: at threshold
        ]
        l0 = _l0(
            Verdict.WARNING,
            stats,
            {"src/weak.py": Verdict.WARNING, "src/strong.py": Verdict.PASS},
        )
        l1 = LayerResult("layer1", Verdict.FAIL, "Changed lines: 45% covered", [], False)
        l3 = LayerResult(
            "layer3", Verdict.PASS, "AI verdict: pass", [_fv("src/weak.py", Verdict.PASS)], False
        )
        return Report(layers=[l0, l1, l3])

    def test_fail_report_starts_with_the_fail_badge_line(self):
        body = format_verdict_report(self._fail_report(), HEAD_SHA)
        assert body.splitlines()[0].startswith("**\u274c FAIL** (commit abc1234): ")

    def test_fail_report_heading_is_mutation_evidence(self):
        lines = format_verdict_report(self._fail_report(), HEAD_SHA).splitlines()
        assert lines[2] == "### Mutation Evidence: \u274c FAIL"

    def test_fail_report_has_a_file_line_with_msi_and_counts(self):
        body = format_verdict_report(self._fail_report(), HEAD_SHA)
        span = report_render.code_span(self.FILE)
        line = next(x for x in body.splitlines() if span in x and not x.startswith("|"))
        assert "76" in line
        for n in (17, 13, 4):
            assert re.search(rf"(?<![\d.]){n}(?!\d)", line), (n, line)

    def test_fail_report_lists_each_survivor_then_its_mutator(self):
        body = format_verdict_report(self._fail_report(), HEAD_SHA)
        for n in (3, 4, 5, 6):
            span = report_render.code_span(f"{self.FILE}:{n}")
            line = next(x for x in body.splitlines() if span in x)
            assert line.index(span) < line.index("GreaterThan")

    def test_fail_report_shows_each_survivor_diff_in_a_diff_block(self):
        body = format_verdict_report(self._fail_report(), HEAD_SHA)
        blocks = _fenced_blocks(body)
        assert [info for info, _, _ in blocks] == ["diff"] * 4
        expected = MUT_DIFF.rstrip("\n")
        assert all(closed and c.rstrip("\n") == expected for _, c, closed in blocks)

    def test_fail_report_survivors_come_after_the_layer0_table(self):
        lines = format_verdict_report(self._fail_report(), HEAD_SHA).splitlines()
        last_row = max(i for i, x in enumerate(lines) if x.startswith("|"))
        span = report_render.code_span(f"{self.FILE}:3")
        first_survivor = next(i for i, x in enumerate(lines) if span in x)
        assert last_row < first_survivor

    def test_report_problem_without_stats_shows_no_survivor_section(self):
        details = "Mutation report problem: no file matches x.json"
        l0 = LayerResult("layer0", Verdict.FAIL, details, [], True)
        body = format_verdict_report(Report(layers=[l0]), HEAD_SHA)
        assert "### Mutation Evidence: \u274c FAIL" in body
        assert details in body
        assert _fenced_blocks(body) == []
        assert not MORE_RE.search(body)

    def test_small_report_has_no_more_line(self):
        assert not MORE_RE.search(format_verdict_report(self._fail_report(), HEAD_SHA))

    def test_warning_plus_l3_pass_is_a_warning(self):
        body = format_verdict_report(self._warning_plus_l3_pass(), HEAD_SHA)
        assert body.splitlines()[0].startswith("**\u26a0\ufe0f WARNING** (commit abc1234): ")

    def test_warning_plus_l3_pass_puts_mutation_evidence_first(self):
        body = format_verdict_report(self._warning_plus_l3_pass(), HEAD_SHA)
        headings = [x for x in body.splitlines() if x.startswith("### ")]
        assert headings[0] == "### Mutation Evidence: \u26a0\ufe0f WARNING"

    def test_warning_plus_l3_pass_lists_the_weak_file_survivor(self):
        body = format_verdict_report(self._warning_plus_l3_pass(), HEAD_SHA)
        assert report_render.code_span("src/weak.py:7") in body

    def test_file_at_threshold_gets_no_survivor_list_in_verdict_report(self):
        body = format_verdict_report(self._warning_plus_l3_pass(), HEAD_SHA)
        assert "src/strong.py:9" not in body

    def test_file_at_threshold_gets_no_survivor_list_in_job_log(self):
        body = format_report(self._warning_plus_l3_pass())
        assert "src/strong.py:9" not in body
        assert report_render.code_span("src/weak.py:7") in body

    def test_l0_warning_comes_before_l1_fail(self):
        stats = [_fstats("src/weak.py", 1, [_survivor("src/weak.py", 7)])]
        l0 = _l0(Verdict.WARNING, stats, {"src/weak.py": Verdict.WARNING})
        l1 = LayerResult("layer1", Verdict.FAIL, "Changed lines: 45% covered", [], False)
        body = format_verdict_report(Report(layers=[l0, l1]), HEAD_SHA)
        assert body.index("### Mutation Evidence:") < body.index("### Coverage Analysis:")

    def test_mutator_markdown_is_escaped(self):
        body = format_verdict_report(self._fail_report(mutator="**bold** @x"), HEAD_SHA)
        assert BOLD_MENTION_ESCAPED in body
        assert "**bold**" not in body

    def test_mutator_mention_pings_nobody(self):
        body = format_verdict_report(self._fail_report(mutator="**bold** @x"), HEAD_SHA)
        assert f"@{ZWSP}x" in body
        assert "@x" not in body

    def test_diff_with_triple_backticks_stays_in_one_block(self):
        diff = "-a\n+```\n+@user hello\n"
        body = format_verdict_report(self._fail_report(diff=diff), HEAD_SHA)
        blocks = _fenced_blocks(body)
        assert len(blocks) == 4
        expected = diff.rstrip("\n")
        assert all(closed and c.rstrip("\n") == expected for _, c, closed in blocks)

    def test_500_survivors_fit_the_body_budget(self):
        body = format_verdict_report(_big_l0_report(), HEAD_SHA)
        assert len(body) <= BODY_BUDGET

    def test_500_survivors_end_the_l0_section_with_the_more_line(self):
        body = format_verdict_report(_big_l0_report(), HEAD_SHA)
        last = [x for x in body.splitlines() if x.strip()][-1]
        assert MORE_RE.fullmatch(last.strip())

    def test_500_survivors_more_count_plus_shown_is_500(self):
        report = _big_l0_report()
        body = format_verdict_report(report, HEAD_SHA)
        match = MORE_RE.search(body)
        assert match
        shown = _shown(body, _all_survivors(report.layers[0].mutation_stats))
        assert int(match.group(1)) + shown == 500

    def test_500_survivors_still_show_some(self):
        report = _big_l0_report()
        body = format_verdict_report(report, HEAD_SHA)
        assert _shown(body, _all_survivors(report.layers[0].mutation_stats)) > 0

    def test_500_survivors_leave_no_block_open(self):
        body = format_verdict_report(_big_l0_report(), HEAD_SHA)
        assert all(closed for _, _, closed in _fenced_blocks(body))

    def test_job_log_lists_all_500(self):
        report = _big_l0_report()
        body = format_report(report)
        assert _shown(body, _all_survivors(report.layers[0].mutation_stats)) == 500

    def test_job_log_has_no_more_line(self):
        assert not MORE_RE.search(format_report(_big_l0_report()))

    def test_job_log_heading_is_mutation_evidence(self):
        assert "### Mutation Evidence: \u274c FAIL" in format_report(self._fail_report())

    def test_job_log_survivors_come_after_the_l0_table_and_before_the_next_layer(self):
        stats = [_fstats("src/weak.py", 1, [_survivor("src/weak.py", 7)])]
        l0 = _l0(Verdict.WARNING, stats, {"src/weak.py": Verdict.WARNING})
        l1 = LayerResult("layer1", Verdict.PASS, "Changed lines: 95% covered", [], False)
        lines = format_report(Report(layers=[l0, l1])).splitlines()
        row = next(i for i, x in enumerate(lines) if x.startswith("| `src/weak.py`"))
        span = report_render.code_span("src/weak.py:7")
        survivor = next(i for i, x in enumerate(lines) if span in x)
        l1_heading = next(i for i, x in enumerate(lines) if x.startswith("### Coverage Analysis"))
        assert row < survivor < l1_heading

    def test_job_log_l0_pass_lists_no_survivors(self):
        stats = [_fstats("src/a.py", 4, [_survivor("src/a.py", 9)])]  # 80%: at threshold
        l0 = _l0(Verdict.PASS, stats, {"src/a.py": Verdict.PASS})
        body = format_report(Report(layers=[l0]))
        assert "### Mutation Evidence: \u2705 PASS" in body
        assert "src/a.py:9" not in body


class TestLayer0Pass:
    @staticmethod
    def _report(other: str) -> Report:
        stats = [_fstats("src/a.py", 4, [_survivor("src/a.py", 9)])]  # 80%: at threshold
        l0 = _l0(Verdict.PASS, stats, {"src/a.py": Verdict.PASS})
        other_layer = LayerResult(
            other, Verdict.PASS, "ok", [_fv("src/a.py", Verdict.PASS, layer=other)], False
        )
        return Report(layers=[l0, other_layer])

    def test_l0_pass_plus_l1_pass_is_one_line(self):
        out = format_verdict_report(self._report("layer1"), HEAD_SHA)
        assert "\n" not in out

    def test_l0_pass_plus_l1_pass_names_both_layers(self):
        out = format_verdict_report(self._report("layer1"), HEAD_SHA)
        assert out.startswith("**\u2705 PASS** (commit abc1234): ")
        assert "Mutation Evidence and Coverage Analysis" in out

    def test_l0_pass_plus_l3_pass_names_both_layers(self):
        out = format_verdict_report(self._report("layer3"), HEAD_SHA)
        assert "Mutation Evidence and Per-File Evaluation" in out

    def test_l0_pass_lists_no_survivor(self):
        out = format_verdict_report(self._report("layer1"), HEAD_SHA)
        assert "src/a.py:9" not in out


class TestMsiAndUntrustedText:
    """One MSI rule for the table and the survivor list; details and summary stay inert."""

    @staticmethod
    def _judged(killed: int, survived: int) -> Report:
        from src.layer0_mutation import _judge

        path = "src/a.py"
        survivors = tuple(_survivor(path, n) for n in range(1, survived + 1))
        return Report(layers=[_judge([MutationFileStats(path, killed, survived, survivors)], 80)])

    def test_table_and_survivor_list_show_the_same_msi(self):
        # 2 / 3 = 66.67%: a failing score shows 66.6% everywhere, never 66.7% in one place.
        body = format_verdict_report(self._judged(2, 1), HEAD_SHA)
        assert body.count("66.6%") == 3  # details, table reason, survivor heading
        assert "66.7%" not in body

    def test_score_just_below_the_threshold_is_never_shown_at_it(self):
        body = format_verdict_report(self._judged(1999, 501), HEAD_SHA)
        assert "79.9%" in body
        assert "80.0%" not in body

    def test_mention_in_details_pings_nobody(self):
        l0 = LayerResult("layer0", Verdict.FAIL, "Mutation report problem: @team/x.json", [], True)
        report = Report(layers=[l0])
        for body in (format_verdict_report(report, HEAD_SHA), format_report(report)):
            assert f"@{ZWSP}team/x.json" in body
            assert "@team" not in body

    def test_multiline_details_stay_on_the_details_line(self):
        l0 = LayerResult("layer0", Verdict.FAIL, "problem:\n# injected heading", [], True)
        body = format_verdict_report(Report(layers=[l0]), HEAD_SHA)
        assert "# injected heading" in body
        assert not any(line.startswith("# injected") for line in body.splitlines())

    def test_mention_in_skip_details_pings_nobody(self):
        l0 = LayerResult("layer0", Verdict.SKIP, "nothing for @team", [], False)
        body = format_verdict_report(Report(layers=[l0]), HEAD_SHA)
        assert f"@{ZWSP}team" in body
        assert "@team" not in body

    def test_mention_in_ai_summary_pings_nobody_and_markdown_stays(self):
        l3 = LayerResult("layer3", Verdict.FAIL, "AI", [_fv("src/a.py", Verdict.FAIL)])
        report = Report(layers=[l3], summary="**Ask @octocat** to add tests.")
        for body in (format_verdict_report(report, HEAD_SHA), format_report(report)):
            assert f"**Ask @{ZWSP}octocat** to add tests." in body
            assert "@octocat" not in body

    def test_code_span_keeps_a_newline_in_the_path_on_one_line(self):
        assert report_render.code_span("src/a\nb.py") == "`src/a b.py`"

    def test_details_are_plain_text_in_the_verdict_report(self):
        details = "Mutation report problem: <!-- [x](https://e.test) *y*"
        l0 = LayerResult("layer0", Verdict.FAIL, details, [], True)
        body = format_verdict_report(Report(layers=[l0]), HEAD_SHA)
        assert "\\<!-- \\[x\\](https://e.test) \\*y\\*" in body
        assert "<!--" not in body.replace("\\<!--", "")

    def test_skip_details_are_plain_text_in_the_verdict_report(self):
        l0 = LayerResult("layer0", Verdict.SKIP, "nothing <!-- here", [], False)
        body = format_verdict_report(Report(layers=[l0]), HEAD_SHA)
        assert "nothing \\<!-- here" in body

    def test_job_log_keeps_details_unescaped(self):
        l0 = LayerResult("layer0", Verdict.FAIL, "bad src/a_b.py *", [], True)
        assert "bad src/a_b.py *" in format_report(Report(layers=[l0]))


class TestMutationSectionFitsTheBody:
    """The survivor list shrinks so the whole comment fits GitHub's body limit."""

    @staticmethod
    def _many_failing_files(count: int) -> Report:
        diff = "--- Original\n+++ New\n@@ @@\n-" + "x" * 140 + "\n+" + "y" * 140 + "\n"
        paths = [f"src/module_{n:03}.py" for n in range(count)]
        stats = [_fstats(p, 1, [_survivor(p, 3, diff=diff)]) for p in paths]
        reason = "covered MSI 50.0% (1 killed, 1 survived) " + "r" * 100
        l0 = _l0(Verdict.FAIL, stats, dict.fromkeys(paths, Verdict.FAIL))
        l0.file_verdicts = [_fv(p, Verdict.FAIL, reason, "layer0") for p in paths]
        return Report(layers=[l0], summary="s" * 5_000)

    def test_comment_fits_the_body_budget_without_truncation(self):
        body = format_verdict_report(self._many_failing_files(300), HEAD_SHA)
        comment = report_render.format_comment(body, "https://github.com/o/r/actions/runs/1")
        assert len(comment) <= report_render.BODY_BUDGET
        assert report_render.truncate_body(comment) == comment
        assert MORE_RE.search(body)
        assert all(closed for _, _, closed in _fenced_blocks(body))

    def test_no_room_left_shows_only_the_count(self):
        body = format_verdict_report(self._many_failing_files(700), HEAD_SHA)
        match = MORE_RE.search(body)
        assert match and int(match.group(1)) == 700
        assert "```diff" not in body

    def test_small_report_keeps_the_fixed_budget(self):
        body = format_verdict_report(self._many_failing_files(3), HEAD_SHA)
        assert not MORE_RE.search(body)
        assert body.count("```diff") == 3

    def test_later_deciding_layers_keep_every_problem_row(self):
        # Layer 0 renders first; its survivors must not push Layer 3's FAIL rows out.
        stats = [_fstats("src/weak.py", 1, [_survivor("src/weak.py", n) for n in range(2000)])]
        l0 = _l0(Verdict.WARNING, stats, {"src/weak.py": Verdict.WARNING})
        rows = [_fv(f"src/l3_{n:03}.py", Verdict.FAIL, "r" * 150) for n in range(150)]
        l3 = LayerResult("layer3", Verdict.FAIL, "AI verdict: fail", rows, False)
        body = format_verdict_report(Report(layers=[l0, l3]), HEAD_SHA)
        assert len(body) <= report_render.BODY_BUDGET
        assert all(f"`src/l3_{n:03}.py`" in body for n in range(150))
        assert body.index("### Per-File Evaluation") > body.index("### Mutation Evidence")
        assert MORE_RE.search(body)
        assert all(closed for _, _, closed in _fenced_blocks(body))


class TestMutationDetailsWording:
    def test_one_left_out_survivor_is_singular(self):
        stats = [_fstats("src/a.py", 0, [_survivor("src/a.py", 1), _survivor("src/a.py", 2)])]
        full = report_render.format_mutation_details(stats, {"src/a.py"}, None)
        budget = len("\n".join(full)) - 1
        out = report_render.format_mutation_details(stats, {"src/a.py"}, budget)
        assert out[-1] == "... and 1 more survived mutant"

    def test_job_log_keeps_mutator_names_raw(self):
        stats = [_fstats("src/a.py", 0, [_survivor("src/a.py", 1, "operator_swap @x")])]
        l0 = _l0(Verdict.FAIL, stats, {"src/a.py": Verdict.FAIL})
        log = format_report(Report(layers=[l0]))
        assert f"`src/a.py:1` operator_swap @{ZWSP}x" in log
        rendered = format_verdict_report(Report(layers=[l0]), HEAD_SHA)
        assert f"`src/a.py:1` operator\\_swap @{ZWSP}x" in rendered


class TestNotes:
    """Report.notes: facts the verdict does not show, such as why Layer 3 did not run.

    The verdict report puts a blank line, then each escaped note on its own line, after
    every verdict part and before the summary. The job log puts a blank line, then each
    note on one line with no mention, right after the result line and before the summary.
    """

    NOTE = "AI not run: @bob's role is below triage"
    NOTE_SHOWN = f"AI not run: @{ZWSP}bob's role is below triage"

    @staticmethod
    def _layer1(verdict: Verdict, short_circuit: bool = False) -> LayerResult:
        return LayerResult("layer1", verdict, "Changed lines: 45%", [], short_circuit)

    def test_notes_follow_the_verdict_escaped(self):
        # "@x" gets the zero-width space; "|", "`", "_", "[" and "]" get a backslash.
        report = Report(layers=[self._layer1(Verdict.FAIL)], notes=["@x a|b `c` _d_ [e]"])
        assert format_verdict_report(report, HEAD_SHA) == (
            "**❌ FAIL** (commit abc1234): Some changed source files lack adequate tests.\n"
            "\n"
            "### Coverage Analysis: ❌ FAIL\n"
            "Changed lines: 45%\n"
            "\n"
            f"@{ZWSP}x a\\|b \\`c\\` \\_d\\_ \\[e\\]"
        )

    def test_warning_verdict_shows_the_notes(self):
        report = Report(layers=[self._layer1(Verdict.WARNING)], notes=[self.NOTE])
        assert format_verdict_report(report, HEAD_SHA) == (
            "**⚠️ WARNING** (commit abc1234): Tests have minor gaps; review recommended.\n"
            "\n"
            "### Coverage Analysis: ⚠️ WARNING\n"
            "Changed lines: 45%\n"
            "\n" + self.NOTE_SHOWN
        )

    def test_pass_verdict_shows_the_notes(self):
        report = Report(layers=[self._layer1(Verdict.PASS, True)], notes=[self.NOTE])
        assert format_verdict_report(report, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): checked by Coverage Analysis, no issues.\n\n"
            + self.NOTE_SHOWN
        )

    def test_skip_verdict_shows_no_notes(self):
        # A SKIP verdict already lists every layer's details.
        layers = [LayerResult("layer1", Verdict.SKIP, "no coverage", [], False)]
        report = Report(layers=layers, notes=[self.NOTE])
        assert format_verdict_report(report, HEAD_SHA) == (
            "**⏭️ SKIP** (commit abc1234): no coverage"
        )

    @pytest.mark.parametrize("verdict", [Verdict.FAIL, Verdict.WARNING])
    def test_problem_verdict_report_has_no_trailing_blank_line_without_notes(self, verdict):
        body = format_verdict_report(Report(layers=[self._layer1(verdict)]), HEAD_SHA)
        assert not body.endswith("\n")

    def test_every_note_gets_its_own_line_in_order(self):
        report = Report(layers=[self._layer1(Verdict.FAIL)], notes=["first", "second", "third"])
        assert format_verdict_report(report, HEAD_SHA).splitlines()[-4:] == [
            "",
            "first",
            "second",
            "third",
        ]

    def test_pass_report_lists_every_note_in_order(self):
        report = Report(layers=[self._layer1(Verdict.PASS, True)], notes=["first", "second"])
        assert format_verdict_report(report, HEAD_SHA).splitlines()[1:] == [
            "",
            "first",
            "second",
        ]

    def test_a_multiline_note_stays_on_one_line(self):
        report = Report(layers=[self._layer1(Verdict.FAIL)], notes=["one\ntwo\r\nthree\rfour"])
        assert format_verdict_report(report, HEAD_SHA).splitlines()[-1] == "one two three four"

    def test_notes_come_before_the_summary(self):
        report = Report(
            layers=[self._layer1(Verdict.FAIL)], notes=[self.NOTE], summary="**Why?** @team"
        )
        assert format_verdict_report(report, HEAD_SHA) == (
            "**❌ FAIL** (commit abc1234): Some changed source files lack adequate tests.\n"
            "\n"
            "### Coverage Analysis: ❌ FAIL\n"
            "Changed lines: 45%\n"
            "\n"
            f"{self.NOTE_SHOWN}\n"
            "\n"
            "---\n"
            "\n"
            f"**Why?** @{ZWSP}team"
        )

    def test_notes_come_after_the_mutation_survivors(self):
        stats = [_fstats("src/a.py", 0, [_survivor("src/a.py", 3)])]
        l0 = _l0(Verdict.FAIL, stats, {"src/a.py": Verdict.FAIL})
        body = format_verdict_report(Report(layers=[l0], notes=["the note"]), HEAD_SHA)
        lines = body.splitlines()
        assert lines[-3:] == ["```", "", "the note"]
        assert body.index("```diff") < body.index("the note")

    def test_notes_count_against_the_body_budget(self):
        report = _big_l0_report()
        report.notes = ["n" * 25_000]
        body = format_verdict_report(report, HEAD_SHA)
        comment = report_render.format_comment(body, "https://github.com/o/r/actions/runs/1")
        assert len(comment) <= report_render.BODY_BUDGET
        assert MORE_RE.search(body)
        assert body.splitlines()[-1] == "n" * 25_000

    def test_job_log_lists_notes(self):
        layers = [self._layer1(Verdict.PASS, True)]
        plain = format_report(Report(layers=layers))
        noted = format_report(Report(layers=layers, notes=["first @a", "second"]))
        assert noted == plain + f"\n\nfirst @{ZWSP}a\nsecond"

    def test_job_log_notes_are_plain_text_on_one_line(self):
        layers = [self._layer1(Verdict.PASS, True)]
        noted = format_report(Report(layers=layers, notes=["x @y\nz | `c` _d_ *e*\r\nf"]))
        assert noted.endswith(f"\n\nx @{ZWSP}y z | `c` _d_ *e* f")

    def test_job_log_notes_come_between_the_result_line_and_the_summary(self):
        layers = [self._layer1(Verdict.PASS, True)]
        plain = format_report(Report(layers=layers))
        noted = format_report(Report(layers=layers, notes=["the note"], summary="the summary"))
        assert noted == plain + "\n\nthe note\n\n---\n\nthe summary"

    def test_job_log_ends_with_the_result_without_notes(self):
        layers = [self._layer1(Verdict.PASS, True)]
        assert format_report(Report(layers=layers)).splitlines()[-1].startswith("**Result:")

    def test_job_log_shows_notes_for_a_skip_verdict(self):
        layers = [LayerResult("layer1", Verdict.SKIP, "no coverage", [], False)]
        plain = format_report(Report(layers=layers))
        assert format_report(Report(layers=layers, notes=["the note"])) == plain + "\n\nthe note"


class TestExactOutput:
    """Whole rendered strings, so a change to any separator, count or default shows."""

    def test_job_log_report_is_rendered_exactly(self):
        survivor = Mutant("src/a.py", 3, "GreaterThan", MutantStatus.SURVIVED, "-a\n+b\n")
        layer0 = LayerResult(
            "layer0",
            Verdict.WARNING,
            "MSI 50%",
            [FileVerdict("src/a.py", Verdict.WARNING, "covered MSI 50.0%", "layer0")],
            False,
            mutation_stats=[MutationFileStats("src/a.py", 1, 1, (survivor,))],
        )
        layer2 = LayerResult(
            "layer2",
            Verdict.FAIL,
            "1 fail",
            [
                FileVerdict("src/a.py", Verdict.PASS, "matched", "layer2"),
                FileVerdict("src/b.py", Verdict.FAIL, "no test", "layer2"),
                FileVerdict("src/c.py", Verdict.PASS, "matched", "layer2"),
            ],
            False,
        )
        expected = (
            "## 🧪 Test-Guard Report\n\n"
            "**❌ FAIL** \u2014 Some changed source files lack adequate tests.\n\n"
            "### Mutation Evidence: ⚠️ WARNING\nMSI 50%\n\n"
            "<details><summary>📋 1 files: 1 ⚠️ warning</summary>\n\n"
            "| File | Verdict | Reason |\n|---|---|---|\n"
            "| `src/a.py` | ⚠️ warning | covered MSI 50.0% |\n\n</details>\n\n\n"
            "`src/a.py`: covered MSI 50.0% (2 counted: 1 killed, 1 survived)\n\n"
            "`src/a.py:3` GreaterThan\n```diff\n-a\n+b\n```\n\n"
            "### Test File Matching: ❌ FAIL\n1 fail\n\n"
            "<details><summary>📋 3 files: 1 ❌ fail, 2 ✅ pass</summary>\n\n"
            "| File | Verdict | Reason |\n|---|---|---|\n"
            "| `src/a.py` | ✅ pass | matched |\n"
            "| `src/b.py` | ❌ fail | no test |\n"
            "| `src/c.py` | ✅ pass | matched |\n\n</details>\n\n"
            "**Result: ❌ FAIL**"
        )
        assert format_report(Report(layers=[layer0, layer2])) == expected

    def test_pass_names_an_unknown_layer_by_its_id(self):
        report = Report(layers=[LayerResult("layer9", Verdict.PASS, "ok", [], True)])
        assert format_verdict_report(report, HEAD_SHA) == (
            "**✅ PASS** (commit abc1234): checked by layer9, no issues."
        )

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (" a ", "`  a  `"),
            (" ", "` `"),
            (" \t ", "`  \t  `"),
            (" X ", "`  X  `"),
            ("ab`", "`` ab` ``"),
            ("a`", "`` a` ``"),
        ],
    )
    def test_code_span_pads_exactly(self, text, expected):
        assert report_render.code_span(text) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [("x\n", "```\nx\n```"), ("\nx", "```\n\nx\n```")],
    )
    def test_code_block_is_rendered_exactly(self, text, expected):
        assert report_render.code_block(text) == expected
