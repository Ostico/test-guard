"""Report verdict aggregation edge cases.

mutmut does not mutate @property methods, so Report.overall_verdict never shows
up in its report. These cases come from a manual mutation review of that
property instead.
"""

from src.models import LayerResult, Report, Verdict


def _layer(name: str, verdict: Verdict) -> LayerResult:
    return LayerResult(layer=name, verdict=verdict, details="", file_verdicts=[])


class TestOverallVerdictAggregation:
    def test_report_without_layers_is_skip(self):
        assert Report().overall_verdict == Verdict.SKIP

    def test_fail_beats_warning_when_layer3_did_not_decide(self):
        report = Report(
            layers=[_layer("layer1", Verdict.WARNING), _layer("layer2", Verdict.FAIL)]
        )
        assert report.overall_verdict == Verdict.FAIL

    def test_warning_beats_pass_when_layer3_did_not_decide(self):
        report = Report(
            layers=[_layer("layer1", Verdict.PASS), _layer("layer2", Verdict.WARNING)]
        )
        assert report.overall_verdict == Verdict.WARNING

    def test_skipped_layer_does_not_dilute_a_failing_one(self):
        report = Report(
            layers=[_layer("layer1", Verdict.SKIP), _layer("layer2", Verdict.FAIL)]
        )
        assert report.overall_verdict == Verdict.FAIL

    def test_skipped_layer_does_not_hide_a_passing_one(self):
        report = Report(
            layers=[_layer("layer1", Verdict.SKIP), _layer("layer2", Verdict.PASS)]
        )
        assert report.overall_verdict == Verdict.PASS

    def test_latest_layer3_result_is_the_authority(self):
        report = Report(
            layers=[
                _layer("layer3", Verdict.FAIL),
                _layer("layer1", Verdict.FAIL),
                _layer("layer3", Verdict.PASS),
            ]
        )
        assert report.overall_verdict == Verdict.PASS

    def test_layer3_skip_with_nothing_else_decided_is_skip(self):
        report = Report(layers=[_layer("layer3", Verdict.SKIP), _layer("layer1", Verdict.SKIP)])
        assert report.overall_verdict == Verdict.SKIP


class TestModelDefaults:
    def test_report_summary_is_empty_by_default(self):
        assert Report().summary is None

    def test_layer_results_do_not_share_their_unmeasurable_files_set(self):
        first = _layer("layer1", Verdict.PASS)
        second = _layer("layer1", Verdict.PASS)
        first.unmeasurable_files.add("src/a.py")
        assert second.unmeasurable_files == set()

    def test_reports_do_not_share_their_layer_list(self):
        first = Report()
        second = Report()
        first.layers.append(_layer("layer1", Verdict.FAIL))
        assert second.layers == []
