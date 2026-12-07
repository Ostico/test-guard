"""Tests for shared data models."""

import dataclasses

import pytest

from src.models import (
    FileVerdict,
    LayerResult,
    Mutant,
    MutantStatus,
    MutationFileStats,
    Report,
    Verdict,
    shown_msi,
)


class TestFileVerdict:
    def test_create_covered(self):
        fv = FileVerdict(
            file="src/auth.py",
            verdict=Verdict.PASS,
            reason="Test file exists and was modified",
            layer="layer2",
        )
        assert fv.file == "src/auth.py"
        assert fv.verdict == Verdict.PASS
        assert fv.layer == "layer2"

    def test_create_no_test(self):
        fv = FileVerdict(
            file="src/billing.py",
            verdict=Verdict.FAIL,
            reason="No matching test file found",
            layer="layer2",
        )
        assert fv.verdict == Verdict.FAIL

    def test_matched_test_defaults_to_none(self):
        fv = FileVerdict(
            file="src/payments.py",
            verdict=Verdict.PASS,
            reason="Matched by convention",
            layer="layer2",
        )
        assert fv.matched_test is None


class TestLayerResult:
    def test_pass_result_short_circuits(self):
        lr = LayerResult(
            layer="layer1",
            verdict=Verdict.PASS,
            details="Changed lines: 92% covered (threshold: 80%)",
            file_verdicts=[],
            short_circuit=True,
        )
        assert lr.short_circuit is True

    def test_fail_result_continues(self):
        lr = LayerResult(
            layer="layer1",
            verdict=Verdict.FAIL,
            details="Changed lines: 45% covered (threshold: 80%)",
            file_verdicts=[],
            short_circuit=False,
        )
        assert lr.short_circuit is False


class TestLayerResultError:
    """LayerResult.error: why the layer could not finish when an external call failed."""

    def test_error_defaults_to_none(self):
        assert LayerResult("layer3", Verdict.PASS, "ok", []).error is None

    def test_error_is_the_last_field(self):
        assert dataclasses.fields(LayerResult)[-1].name == "error"

    def test_error_keeps_the_message_given(self):
        lr = LayerResult("layer3", Verdict.SKIP, "AI failed", [], error="503 UNAVAILABLE")
        assert lr.error == "503 UNAVAILABLE"

    def test_error_does_not_change_the_verdict(self):
        layers = [
            LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
            LayerResult("layer2", Verdict.FAIL, "Missing", [], False),
            LayerResult("layer3", Verdict.SKIP, "AI failed", [], False, error="503"),
        ]
        assert Report(layers=layers).overall_verdict == Verdict.FAIL


class TestReport:
    def test_overall_verdict_pass_when_all_pass(self):
        layers = [
            LayerResult("layer1", Verdict.PASS, "OK", [], True),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.PASS

    def test_overall_verdict_fail_when_any_fail(self):
        layers = [
            LayerResult("layer1", Verdict.FAIL, "Low", [], False),
            LayerResult(
                "layer2",
                Verdict.FAIL,
                "Missing",
                [
                    FileVerdict("src/x.py", Verdict.FAIL, "No test", "layer2"),
                ],
                False,
            ),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.FAIL

    def test_overall_verdict_warning_when_warning_present(self):
        layers = [
            LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
            LayerResult("layer2", Verdict.PASS, "OK", [], False),
            LayerResult("layer3", Verdict.WARNING, "Uncertain", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.WARNING

    def test_overall_verdict_skip_when_all_layers_skip(self):
        layers = [
            LayerResult("layer1", Verdict.SKIP, "No coverage data", [], False),
            LayerResult("layer2", Verdict.SKIP, "No relevant files", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.SKIP


class TestReportNotes:
    def test_notes_default_to_an_empty_list(self):
        assert Report().notes == []

    def test_each_report_gets_its_own_notes_list(self):
        first, second = Report(), Report()
        first.notes.append("a note")
        assert second.notes == []

    def test_notes_are_kept_as_given(self):
        assert Report(notes=["one", "two"]).notes == ["one", "two"]

    def test_notes_do_not_change_the_verdict(self):
        layers = [LayerResult("layer1", Verdict.PASS, "OK", [], True)]
        assert Report(layers=layers, notes=["x"]).overall_verdict == Verdict.PASS


class TestLayerResultCoverageDetails:
    def test_coverage_details_defaults_to_none(self):
        lr = LayerResult(
            layer="layer1",
            verdict=Verdict.PASS,
            details="OK",
            file_verdicts=[],
        )
        assert lr.coverage_details is None

    def test_coverage_details_stores_per_file_data(self):
        details = {"src/auth.py": 92.5, "src/billing.py": 18.0}
        lr = LayerResult(
            layer="layer1",
            verdict=Verdict.FAIL,
            details="Mixed coverage",
            file_verdicts=[],
            coverage_details=details,
        )
        assert lr.coverage_details == {"src/auth.py": 92.5, "src/billing.py": 18.0}

    def test_coverage_details_empty_dict(self):
        lr = LayerResult(
            layer="layer1",
            verdict=Verdict.SKIP,
            details="No data",
            file_verdicts=[],
            coverage_details={},
        )
        assert lr.coverage_details == {}


class TestReportOverallVerdictLayer3Override:
    def test_layer3_pass_overrides_layer2_fail(self):
        layers = [
            LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
            LayerResult("layer2", Verdict.FAIL, "No name-matched test", [], False),
            LayerResult("layer3", Verdict.PASS, "AI confirmed tests exist", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.PASS

    def test_layer3_fail_overrides_layer1_pass_and_layer2_pass(self):
        layers = [
            LayerResult("layer1", Verdict.PASS, "Coverage OK", [], True),
            LayerResult("layer2", Verdict.PASS, "Tests matched", [], False),
            LayerResult("layer3", Verdict.FAIL, "AI found untested logic", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.FAIL

    def test_layer3_warning_overrides_other_passes(self):
        layers = [
            LayerResult("layer1", Verdict.PASS, "OK", [], True),
            LayerResult("layer2", Verdict.PASS, "OK", [], False),
            LayerResult("layer3", Verdict.WARNING, "Marginal coverage", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.WARNING

    def test_layer3_skip_falls_back_to_l1_l2_worst_wins(self):
        layers = [
            LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
            LayerResult("layer2", Verdict.FAIL, "No test matched", [], False),
            LayerResult("layer3", Verdict.SKIP, "AI API failed", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.FAIL

    def test_layer3_skip_falls_back_to_l1_l2_pass(self):
        layers = [
            LayerResult("layer1", Verdict.PASS, "Coverage OK", [], True),
            LayerResult("layer2", Verdict.PASS, "Tests matched", [], False),
            LayerResult("layer3", Verdict.SKIP, "AI API failed", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.PASS

    def test_layer3_skip_falls_back_l1_pass_l2_warning(self):
        layers = [
            LayerResult("layer1", Verdict.PASS, "OK", [], True),
            LayerResult("layer2", Verdict.WARNING, "Partial match", [], False),
            LayerResult("layer3", Verdict.SKIP, "AI API failed", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.WARNING

    def test_no_layer3_uses_original_worst_wins(self):
        layers = [
            LayerResult("layer1", Verdict.PASS, "OK", [], True),
            LayerResult("layer2", Verdict.FAIL, "Missing test", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.FAIL

    def test_layer3_pass_overrides_despite_l1_fail(self):
        layers = [
            LayerResult("layer1", Verdict.FAIL, "Low coverage", [], False),
            LayerResult("layer2", Verdict.FAIL, "No match", [], False),
            LayerResult("layer3", Verdict.PASS, "AI confirmed adequate", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.PASS

    def test_all_three_layers_skip(self):
        layers = [
            LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
            LayerResult("layer2", Verdict.SKIP, "No files", [], False),
            LayerResult("layer3", Verdict.SKIP, "API down", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.SKIP

    def test_layer3_skip_fallback_all_non_l3_skip(self):
        layers = [
            LayerResult("layer1", Verdict.SKIP, "No coverage", [], False),
            LayerResult("layer2", Verdict.SKIP, "No files", [], False),
            LayerResult("layer3", Verdict.SKIP, "API down", [], False),
        ]
        report = Report(layers=layers)
        assert report.overall_verdict == Verdict.SKIP


def _layer(layer: str, verdict: Verdict) -> LayerResult:
    return LayerResult(layer, verdict, f"{layer} {verdict.value}", [])


class TestDecidingLayersLayer0:
    def test_layer0_kept_when_layer3_decides(self):
        l0 = _layer("layer0", Verdict.WARNING)
        l1 = _layer("layer1", Verdict.PASS)
        l3 = _layer("layer3", Verdict.PASS)
        report = Report(layers=[l0, l1, l3])
        assert report.deciding_layers() == [l0, l3]
        assert report.overall_verdict == Verdict.WARNING

    def test_layer0_fail_alone(self):
        report = Report(layers=[_layer("layer0", Verdict.FAIL)])
        assert report.overall_verdict == Verdict.FAIL

    def test_layer0_fail_is_kept_even_when_layer3_passes(self):
        l0 = _layer("layer0", Verdict.FAIL)
        l3 = _layer("layer3", Verdict.PASS)
        report = Report(layers=[l0, l3])
        assert report.deciding_layers() == [l0, l3]
        assert report.overall_verdict == Verdict.FAIL

    def test_layer0_skip_does_not_change_pass(self):
        report = Report(layers=[_layer("layer0", Verdict.SKIP), _layer("layer1", Verdict.PASS)])
        assert report.overall_verdict == Verdict.PASS

    def test_layer0_skip_does_not_change_layer3_pass(self):
        layers = [
            _layer("layer0", Verdict.SKIP),
            _layer("layer1", Verdict.SKIP),
            _layer("layer3", Verdict.PASS),
        ]
        assert Report(layers=layers).overall_verdict == Verdict.PASS

    def test_layer0_skip_does_not_change_a_later_fail(self):
        layers = [_layer("layer0", Verdict.SKIP), _layer("layer1", Verdict.FAIL)]
        assert Report(layers=layers).overall_verdict == Verdict.FAIL

    def test_layer0_skip_alone_is_skip(self):
        assert Report(layers=[_layer("layer0", Verdict.SKIP)]).overall_verdict == Verdict.SKIP

    def test_layer0_pass_and_layer3_fail(self):
        layers = [
            _layer("layer0", Verdict.PASS),
            _layer("layer1", Verdict.PASS),
            _layer("layer3", Verdict.FAIL),
        ]
        assert Report(layers=layers).overall_verdict == Verdict.FAIL

    def test_layer0_pass_and_layer3_pass_ignores_a_failing_layer1(self):
        l0 = _layer("layer0", Verdict.PASS)
        l1 = _layer("layer1", Verdict.FAIL)
        l3 = _layer("layer3", Verdict.PASS)
        report = Report(layers=[l0, l1, l3])
        assert report.deciding_layers() == [l0, l3]
        assert report.overall_verdict == Verdict.PASS

    def test_layer0_warning_is_not_hidden_by_a_later_pass(self):
        layers = [_layer("layer0", Verdict.WARNING), _layer("layer1", Verdict.PASS)]
        assert Report(layers=layers).overall_verdict == Verdict.WARNING

    def test_layer3_skip_keeps_every_non_layer3_layer_including_layer0(self):
        l0 = _layer("layer0", Verdict.PASS)
        l1 = _layer("layer1", Verdict.PASS)
        l2 = _layer("layer2", Verdict.FAIL)
        l3 = _layer("layer3", Verdict.SKIP)
        report = Report(layers=[l0, l1, l2, l3])
        assert report.deciding_layers() == [l0, l1, l2]
        assert report.overall_verdict == Verdict.FAIL

    def test_no_layer3_keeps_every_layer_in_order(self):
        l0 = _layer("layer0", Verdict.PASS)
        l1 = _layer("layer1", Verdict.PASS)
        report = Report(layers=[l0, l1])
        assert report.deciding_layers() == [l0, l1]

    def test_layer0_is_kept_even_when_listed_after_layer3(self):
        l3 = _layer("layer3", Verdict.PASS)
        l0 = _layer("layer0", Verdict.WARNING)
        report = Report(layers=[l3, l0])
        assert report.deciding_layers() == [l3, l0]  # report order
        assert report.overall_verdict == Verdict.WARNING

    def test_every_layer0_result_is_kept_when_layer3_decides(self):
        l0a = _layer("layer0", Verdict.PASS)
        l0b = _layer("layer0", Verdict.WARNING)
        l3 = _layer("layer3", Verdict.PASS)
        report = Report(layers=[l0a, l0b, l3])
        assert report.deciding_layers() == [l0a, l0b, l3]
        assert report.overall_verdict == Verdict.WARNING

    def test_without_layer0_layer3_still_decides_alone(self):
        l1 = _layer("layer1", Verdict.FAIL)
        l3 = _layer("layer3", Verdict.PASS)
        report = Report(layers=[l1, l3])
        assert report.deciding_layers() == [l3]
        assert report.overall_verdict == Verdict.PASS


class TestMutantKeyField:
    def test_key_defaults_to_empty_string(self):
        m = Mutant(file="a.php", line=1, mutator="Plus", status=MutantStatus.KILLED)
        assert m.key == ""

    def test_key_is_the_last_field(self):
        names = [field.name for field in dataclasses.fields(Mutant)]
        assert names == ["file", "line", "mutator", "status", "diff", "key"]

    def test_key_is_the_sixth_positional_argument(self):
        m = Mutant("a.php", 1, "Plus", MutantStatus.KILLED, "-a\n+b", "10:2:15:a - b")
        assert (m.diff, m.key) == ("-a\n+b", "10:2:15:a - b")

    def test_mutants_that_differ_only_in_key_are_not_equal(self):
        first = Mutant("a.php", 1, "Plus", MutantStatus.KILLED, key="a")
        second = Mutant("a.php", 1, "Plus", MutantStatus.KILLED, key="b")
        assert first != second


class TestMutationFileStats:
    def test_counted_is_killed_plus_survived(self):
        stats = MutationFileStats(file="src/a.py", killed=2, survived=1, survivors=())
        assert stats.counted == 3

    def test_msi_is_the_killed_share_of_counted(self):
        stats = MutationFileStats(file="src/a.py", killed=2, survived=1, survivors=())
        assert round(stats.msi, 1) == 66.7

    def test_msi_is_100_when_nothing_survived(self):
        stats = MutationFileStats(file="src/a.py", killed=4, survived=0, survivors=())
        assert stats.msi == 100.0

    def test_msi_is_0_when_everything_survived(self):
        stats = MutationFileStats(file="src/a.py", killed=0, survived=3, survivors=())
        assert stats.msi == 0.0

    def test_msi_is_exact_for_a_whole_percent(self):
        # killed / counted * 100 gives 56.99999999999999 here; 100.0 * killed / counted is 57.0.
        stats = MutationFileStats(file="src/a.py", killed=57, survived=43, survivors=())
        assert stats.msi == 57.0

    def test_keeps_the_survivors_it_was_given(self):
        survivor = Mutant("src/a.py", 7, "Plus", MutantStatus.SURVIVED, "-a\n+b")
        stats = MutationFileStats(file="src/a.py", killed=1, survived=1, survivors=(survivor,))
        assert stats.survivors == (survivor,)
        assert stats.file == "src/a.py"

    def test_is_frozen(self):
        stats = MutationFileStats(file="src/a.py", killed=1, survived=0, survivors=())
        with pytest.raises(dataclasses.FrozenInstanceError):
            stats.killed = 5  # type: ignore[misc]

    def test_layer_result_mutation_stats_defaults_to_empty_list(self):
        lr = LayerResult("layer0", Verdict.SKIP, "none", [])
        assert lr.mutation_stats == []

    def test_layer_result_mutation_stats_is_not_shared_between_instances(self):
        first = LayerResult("layer0", Verdict.SKIP, "none", [])
        second = LayerResult("layer0", Verdict.SKIP, "none", [])
        assert first.mutation_stats is not second.mutation_stats

    def test_layer_result_accepts_mutation_stats(self):
        stats = MutationFileStats(file="src/a.py", killed=1, survived=0, survivors=())
        lr = LayerResult("layer0", Verdict.PASS, "ok", [], mutation_stats=[stats])
        assert lr.mutation_stats == [stats]


class TestShownMsi:
    def test_below_is_rounded_down(self):
        assert shown_msi(2, 3, below=True) == "66.6%"

    def test_not_below_is_rounded_half_up(self):
        assert shown_msi(2, 3, below=False) == "66.7%"

    def test_just_under_eighty_never_shows_eighty_when_below(self):
        assert shown_msi(1999, 2500, below=True) == "79.9%"

    def test_exact_values_are_exact_either_way(self):
        # 7 / 10: 7000 // 10 is exact; a float floor of 70.0 * 10 could drift to 69.9.
        assert shown_msi(7, 10, below=True) == "70.0%"
        assert shown_msi(7, 10, below=False) == "70.0%"

    def test_half_rounds_up(self):
        # 1 / 16 = 6.25% exactly: half up gives 6.3%.
        assert shown_msi(1, 16, below=False) == "6.3%"

    def test_zero_and_full(self):
        assert shown_msi(0, 5, below=True) == "0.0%"
        assert shown_msi(5, 5, below=False) == "100.0%"

    def test_always_one_decimal(self):
        assert shown_msi(1, 3, below=True) == "33.3%"
        assert shown_msi(1, 100, below=True) == "1.0%"


# mutmut does not mutate @property methods, so Report.overall_verdict never
# shows up in its report. These cases come from a manual mutation review of
# that property instead.
def _bare_layer(name: str, verdict: Verdict) -> LayerResult:
    return LayerResult(layer=name, verdict=verdict, details="", file_verdicts=[])


class TestOverallVerdictAggregation:
    def test_report_without_layers_is_skip(self):
        assert Report().overall_verdict == Verdict.SKIP

    def test_fail_beats_warning_when_layer3_did_not_decide(self):
        report = Report(
            layers=[_bare_layer("layer1", Verdict.WARNING), _bare_layer("layer2", Verdict.FAIL)]
        )
        assert report.overall_verdict == Verdict.FAIL

    def test_warning_beats_pass_when_layer3_did_not_decide(self):
        report = Report(
            layers=[_bare_layer("layer1", Verdict.PASS), _bare_layer("layer2", Verdict.WARNING)]
        )
        assert report.overall_verdict == Verdict.WARNING

    def test_skipped_layer_does_not_dilute_a_failing_one(self):
        report = Report(
            layers=[_bare_layer("layer1", Verdict.SKIP), _bare_layer("layer2", Verdict.FAIL)]
        )
        assert report.overall_verdict == Verdict.FAIL

    def test_skipped_layer_does_not_hide_a_passing_one(self):
        report = Report(
            layers=[_bare_layer("layer1", Verdict.SKIP), _bare_layer("layer2", Verdict.PASS)]
        )
        assert report.overall_verdict == Verdict.PASS

    def test_latest_layer3_result_is_the_authority(self):
        report = Report(
            layers=[
                _bare_layer("layer3", Verdict.FAIL),
                _bare_layer("layer1", Verdict.FAIL),
                _bare_layer("layer3", Verdict.PASS),
            ]
        )
        assert report.overall_verdict == Verdict.PASS

    def test_layer3_skip_with_nothing_else_decided_is_skip(self):
        report = Report(
            layers=[_bare_layer("layer3", Verdict.SKIP), _bare_layer("layer1", Verdict.SKIP)]
        )
        assert report.overall_verdict == Verdict.SKIP


class TestModelDefaults:
    def test_report_summary_is_empty_by_default(self):
        assert Report().summary is None

    def test_layer_results_do_not_share_their_unmeasurable_files_set(self):
        first = _bare_layer("layer1", Verdict.PASS)
        second = _bare_layer("layer1", Verdict.PASS)
        first.unmeasurable_files.add("src/a.py")
        assert second.unmeasurable_files == set()

    def test_reports_do_not_share_their_layer_list(self):
        first = Report()
        second = Report()
        first.layers.append(_bare_layer("layer1", Verdict.FAIL))
        assert second.layers == []
