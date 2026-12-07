"""Main orchestrator: runs the layer pipeline.

L0 (mutation evidence, optional) runs first and its FAIL is final.

L1 and L2 are data providers that feed L3 (the actual evaluator when AI is
enabled). L1 extracts coverage_details, L2 extracts matched_test mappings
and provides file classification helpers. Both retain independent gating
for the AI-disabled fallback path.

Mode `all` runs every layer and posts the report. Mode `evaluate` runs L0 to
L2 and writes them to the result artifact instead; it posts nothing. Mode
`publish` runs on workflow_run: it checks that artifact, adds Layer 3 for
trusted users, and posts the report.
"""

from __future__ import annotations

# pyright: reportUnknownMemberType=false, reportPrivateUsage=false
# Suppress type checking for requests library (dynamic attributes) and private usage.
import os
import sys
import traceback
import uuid
from dataclasses import replace
from typing import Literal, NamedTuple

import requests

from src.config import Config, parse_config
from src.diff_utils import is_trivial_diff
from src.git_diff import local_patches
from src.github_api import GITHUB_API_URL, create_session, get_json, get_paginated, try_get_json
from src.github_client import post_check_run, report_to_github
from src.layer0_mutation import run_layer0
from src.layer1_coverage import run_layer1
from src.layer2_heuristic import _is_excluded, _is_test_file, _matches_source_pattern, run_layer2
from src.layer3_ai import run_layer3
from src.models import LayerResult, Report, Verdict
from src.publish import (
    WorkflowRun,
    ai_block_reason,
    check_result,
    head_moved,
    pr_author,
    read_workflow_run,
    result_mismatch,
)
from src.report_render import SHORT_SHA_LEN, format_report
from src.result_artifact import EvaluationResult, ResultError, read_result, write_result
from src.summary import generate_summary


class PrContext(NamedTuple):
    """What the PR changed, as GitHub reports it.

    - changed_files: List of modified/added files in the PR.
    - all_repo_files: All files in the repo (for test file lookup).
    - head_sha: Commit SHA of the PR head.
    - file_diffs: Dict mapping filepath → unified diff patch.
    - deleted_files: Set of files removed in the PR.
    """

    changed_files: list[str]
    all_repo_files: list[str]
    head_sha: str
    file_diffs: dict[str, str]
    deleted_files: set[str]


# The AI step after Layers 0 to 2: Layer 3 with its summary, or the summary alone.
type AiStep = Literal["judge", "summary"]

_REJECTED = "Test-Guard result rejected"

# The one layer of a stale run's result: it holds no verdict, publish skips it.
_STALE_DETAILS = "Not evaluated: the pull request moved past this commit"


def _get_pr_context(config: Config, session: requests.Session) -> PrContext:
    """Fetch PR context from GitHub API."""
    pr_url = f"{GITHUB_API_URL}/repos/{config.repo}/pulls/{config.pr_number}/files"
    pr_files = get_paginated(session, pr_url)

    changed_files = [f["filename"] for f in pr_files]
    # GitHub omits "patch" (or sends null) for binary and very large files.
    file_diffs = {f["filename"]: f.get("patch") or "" for f in pr_files}
    deleted_files = {f["filename"] for f in pr_files if f.get("status") == "removed"}

    pr_detail_url = f"{GITHUB_API_URL}/repos/{config.repo}/pulls/{config.pr_number}"
    pr_detail = get_json(session, pr_detail_url)
    head_sha = pr_detail["head"]["sha"]

    tree_url = f"{GITHUB_API_URL}/repos/{config.repo}/git/trees/{head_sha}?recursive=1"
    tree_resp = get_json(session, tree_url)
    all_repo_files = [item["path"] for item in tree_resp.get("tree", []) if item["type"] == "blob"]

    return PrContext(changed_files, all_repo_files, head_sha, file_diffs, deleted_files)


def _fetch_context(config: Config, session: requests.Session | None = None) -> PrContext:
    if session is None:
        session = create_session(config.github_token)
    # _get_pr_context returns a PrContext; the wrap keeps a test mock's plain tuple working.
    return PrContext(*_get_pr_context(config, session))


def run_pipeline(config: Config) -> Report | None:
    """Mode all: Layers 0 to 2, then Layer 3 or the summary if no earlier layer decided; post.

    Returns None, posting nothing, when the PR head moved past the run's commit.
    """
    ctx = _fetch_context(config)
    stale_sha = _stale_event_sha(config, ctx)
    if stale_sha is not None:
        _skip_stale(config.pr_number, stale_sha, ctx.head_sha)
        return None
    report = _evaluate(config, ctx)
    step = _ai_step(report, config)
    if step == "judge":
        _judge(report, config, ctx)
    elif step == "summary":
        _summarize(report, config, ctx)
    return _publish(report, config, ctx.head_sha)


def run_evaluate(config: Config) -> Report | None:
    """Mode evaluate: Layers 0 to 2, written to the result artifact; nothing is posted.

    Returns None when the PR head moved past the run's commit. The result written then
    judges nothing: it names the run's commit, so the publish run, which reads the head
    from the PR API, posts nothing instead of failing a check for a missing result.
    """
    assert config.pr_number is not None  # main() exits before evaluate when it is None
    ctx = _fetch_context(config)
    stale_sha = _stale_event_sha(config, ctx)
    if stale_sha is not None:
        _skip_stale(config.pr_number, stale_sha, ctx.head_sha)
        stale = Report([LayerResult("layer1", Verdict.SKIP, _STALE_DETAILS, [])])
        write_result(
            config.result_dir, EvaluationResult(config.repo, config.pr_number, stale_sha, stale)
        )
        return None
    report = _evaluate(config, ctx)
    write_result(
        config.result_dir,
        EvaluationResult(config.repo, config.pr_number, ctx.head_sha, report),
    )
    return report


def _stale_event_sha(config: Config, ctx: PrContext) -> str | None:
    """The commit the event names, when the PR head is no longer that commit.

    A rerun of an old run checks out its old commit while the PR API reports the
    current head: judging the one with the other's files and publishing under the
    head's SHA would overwrite the current verdict. None when the event names no
    commit or names the head.
    """
    event_sha = config.event_head_sha
    return event_sha if event_sha is not None and event_sha != ctx.head_sha else None


def _skip_stale(pr_number: int | None, event_sha: str, head_sha: str) -> None:
    """Log that the run posts nothing: the pull request moved past the event's commit."""
    head = head_sha[:SHORT_SHA_LEN]
    print(
        f"::notice::Test-Guard skipped: pull request #{pr_number} moved past "
        f"{event_sha[:SHORT_SHA_LEN]} to {head}; "
        f"only a run for {head} can report on the pull request."
    )


def run_publish(config: Config, run: WorkflowRun) -> Report | None:
    """Mode publish: check the evaluation result, add Layer 3 for trusted users, post.

    Returns the posted report, or None when nothing was posted to the pull request.
    """
    if run.event != "pull_request":
        print("::notice::Test-Guard publish skipped: the run was not for a pull request.")
        return None
    try:
        result = read_result(config.result_dir)
    except ResultError as err:
        _fail_check(
            config, run, _REJECTED, f"The test-guard-result artifact is not valid: {err}"
        )
        return None
    if result is None:
        _fail_check(
            config,
            run,
            "Test-Guard evaluation produced no result",
            "The evaluation run uploaded no test-guard-result artifact",
        )
        return None

    # A result for another repository or commit is rejected before any API call.
    mismatch = result_mismatch(result, run, config.repo)
    if mismatch is not None:
        _fail_check(config, run, _REJECTED, mismatch)
        return None
    session = create_session(config.github_token)
    pr = try_get_json(session, f"{GITHUB_API_URL}/repos/{config.repo}/pulls/{result.pr_number}")
    reason = check_result(result, run, config.repo, pr)
    if reason is not None:
        _fail_check(config, run, _REJECTED, reason)
        return None
    if head_moved(pr, run):
        _skip_moved(result.pr_number, run)
        return None

    config = replace(config, pr_number=result.pr_number)
    report = result.report
    # Layer 3 and the summary read both layers; an artifact may lack them (_layers allows it).
    if _layer3_due(report) and not {"layer1", "layer2"} <= {lr.layer for lr in report.layers}:
        _fail_check(
            config, run, _REJECTED, "The evaluation result lacks the Layer 1 or Layer 2 result"
        )
        return None
    # Without a key no AI step can run, so the role lookups would be wasted calls.
    step = _ai_step(report, config) if config.ai_api_key else None
    if step is not None and not _add_ai(report, config, run, session, pr_author(pr), step):
        return None
    return _publish(report, config, run.head_sha)


def _add_ai(
    report: Report,
    config: Config,
    run: WorkflowRun,
    session: requests.Session,
    author: str | None,
    step: AiStep,
) -> bool:
    """Run step, as mode all does, when the author and the pusher both hold ai_min_role.

    When a role check blocks it, Layer 3 is recorded as skipped with the reason. False when
    the pull request moved past the run: only a run for its current head publishes.
    """
    if author is None:
        blocked = "AI not run: could not read the pull request author"
    else:
        logins = [author, run.actor, run.triggering_actor]
        blocked = ai_block_reason(session, config.repo, logins, config.ai_min_role)
    if blocked is not None:
        if step == "judge":
            # The note carries the reason into the comment, which shows no SKIP layer's details.
            report.layers.append(LayerResult("layer3", Verdict.SKIP, blocked, []))
            report.notes.append(blocked)
        return True

    ctx = _fetch_context(config, session)
    if ctx.head_sha != run.head_sha:
        _skip_moved(config.pr_number, run)
        return False
    if step == "judge":
        _judge(report, config, ctx)
    else:
        _summarize(report, config, ctx)
    return True


def _skip_moved(pr_number: int | None, run: WorkflowRun) -> None:
    """Log that publish posts nothing: the pull request moved past the run's commit."""
    print(
        f"::notice::Test-Guard publish skipped: pull request #{pr_number} moved "
        f"past {run.head_sha[:SHORT_SHA_LEN]}; only a run for its current head publishes."
    )


class _CheckNotPostedError(Exception):
    """The failure check run could not be created."""


def _fail_check(config: Config, run: WorkflowRun, title: str, reason: str) -> None:
    """Post a failed Test-Guard check run on the run's commit, linking the evaluation run.

    Raises:
        _CheckNotPostedError: GitHub did not create it.
    """
    session = create_session(config.github_token)
    summary = f"{reason}. Evaluation run: {run.html_url}"
    if post_check_run(session, config.repo, run.head_sha, "failure", title, summary) is None:
        raise _CheckNotPostedError


def _ai_step(report: Report, config: Config) -> AiStep | None:
    """The AI step after Layers 0 to 2: Layer 3 with its summary, the summary alone, or none."""
    if not _layer3_due(report):
        return None
    if config.ai_enabled:
        return "judge"
    # The summary explains a WARNING or a FAIL only; see _summarize.
    if report.overall_verdict in (Verdict.PASS, Verdict.SKIP):
        return None
    return None if _layer(report, "layer2").short_circuit else "summary"


def _layer3_due(report: Report) -> bool:
    """True unless Layer 0 or Layer 1 already decided the verdict."""
    return not any(
        layer.short_circuit for layer in report.layers if layer.layer in ("layer0", "layer1")
    )


def _layer(report: Report, name: str) -> LayerResult:
    """The named layer; the caller knows the report holds it (_layer3_due is true)."""
    return next(layer for layer in report.layers if layer.layer == name)


def _evaluate(config: Config, ctx: PrContext) -> Report:
    """Layers 0 to 2. Stops after a Layer 0 or Layer 1 short-circuit."""
    report = Report()

    # Files removed in the PR no longer exist at HEAD: they have no lines to
    # cover and no test to match, so they must not count toward the L1/L2
    # gates. Left in, L1 FAILs them as "not in coverage report" and L2 as
    # "no matching test file", blocking a PR whose live files are tested.
    # L3 still gets them (via file_diffs + deleted_files) and resolves them
    # with its own deleted-file shortcut.
    live_files = [f for f in ctx.changed_files if f not in ctx.deleted_files]

    # Pre-filter changed_files for L0 and L1: only pass real source files.
    # Reuses the same filter functions as the L3 diff splitter.
    source_files = [
        f for f in live_files
        if not _is_excluded(f, config.exclude_patterns)
        and not _is_test_file(f, config.test_patterns)
        and _matches_source_pattern(f, config.test_patterns)
    ]

    # === Layer 0: Mutation Evidence ===
    # Runs only when mutation reports are configured. It measured the tests
    # directly, so a FAIL is final; any other verdict lets the pipeline go on
    # and still counts toward the overall verdict (Report.deciding_layers).
    # Its line numbers come from the local diff, as the engine's report was written
    # on this checkout; a file the local diff lacks keeps GitHub's patch.
    if config.mutation_reports:
        local = local_patches(os.environ.get("GITHUB_BASE_REF", "").strip()) or {}
        l0 = run_layer0(
            config.mutation_reports,
            config.mutation_threshold,
            {f: local.get(f, ctx.file_diffs.get(f, "")) for f in source_files},
            config.mutation_paths,
        )
        report.layers.append(l0)
        if l0.short_circuit:
            return report

    # === Layer 1: Coverage Gate ===
    # L1 can short-circuit the entire pipeline if all files meet the coverage
    # threshold. Otherwise L2 runs (and, in mode all, L3 or the summary after it).
    # Source files whose changed lines are all trivial (whitespace/comments)
    # have nothing to cover; tell Layer 1 so it doesn't FAIL them as
    # "not in coverage report" (they never appear in diff-cover's src_stats).
    trivial_files = {
        f for f in source_files if f in ctx.file_diffs and is_trivial_diff(ctx.file_diffs[f])
    }
    l1 = run_layer1(
        config.coverage_files, config.coverage_threshold, source_files, trivial_files
    )
    report.layers.append(l1)
    if l1.short_circuit:
        return report

    # === Layer 2: File-Matching Heuristic ===
    # L2 provides matched-test hints for L3 and acts as a fallback gate when AI is disabled.
    # Its short_circuit stays as run_layer2 set it; _judge clears it before Layer 3.
    l2 = run_layer2(live_files, ctx.all_repo_files, config.test_patterns, config.exclude_patterns)
    report.layers.append(l2)
    return report


def _judge(report: Report, config: Config, ctx: PrContext) -> None:
    """Layer 3 on a report that holds Layers 1 and 2, then the summary."""
    l1, l2 = _layer(report, "layer1"), _layer(report, "layer2")
    l2.short_circuit = False  # Advisory mode: L2 hints feed L3 but don't gate

    # === Layer 3: AI Judgment ===
    # L3 is the authoritative evaluator when AI is enabled. It uses L1 coverage data
    # and L2 matched-test hints as inputs, plus its own triviality detection and AI.
    # Split changed files into source and test diffs for L3 analysis.
    # L3 uses source diffs for evaluation and test diffs for relevance matching.
    source_diffs: dict[str, str] = {}
    test_diffs: dict[str, str] = {}
    for filepath, diff in ctx.file_diffs.items():
        if _is_excluded(filepath, config.exclude_patterns):
            continue
        if _is_test_file(filepath, config.test_patterns):
            test_diffs[filepath] = diff
        elif _matches_source_pattern(filepath, config.test_patterns):
            source_diffs[filepath] = diff

    # Extract matched-test mappings from L2 verdicts for L3 to use in test
    # relevance computation. A source can match several test files (unit +
    # integration + …), so pass the full list; fall back to the canonical one.
    l2_matched_tests: dict[str, list[str]] = {
        fv.file: (list(fv.matched_tests)
                  or ([fv.matched_test] if fv.matched_test else []))
        for fv in l2.file_verdicts
    }

    l3 = run_layer3(
        source_diffs=source_diffs,
        deleted_files=ctx.deleted_files,
        test_diffs=test_diffs,
        l2_matched_tests=l2_matched_tests,
        coverage_details=l1.coverage_details,
        coverage_threshold=config.coverage_threshold,
        model=config.ai_model,
        token=config.ai_api_key,
        base_url=config.ai_base_url,
        reasoning_effort=config.ai_reasoning_effort,
        temperature=config.ai_temperature,
        max_output_tokens=config.ai_max_output_tokens,
        max_input_tokens=config.ai_max_input_tokens,
        confidence_threshold=config.ai_confidence_threshold,
        # L1 proved these are instrumented but contributed no executable changed
        # lines, so Gate 2 skips them instead of Gate 4 failing them at 0%.
        unmeasurable_files=l1.unmeasurable_files,
    )
    report.layers.append(l3)
    # The comment lists a WARNING or FAIL Layer 3 with its details, which name the error,
    # and an all-SKIP comment lists every layer's details. Otherwise a SKIP or PASS Layer 3
    # is not listed, so a note says why the AI judged nothing or less.
    if l3.error is not None and l3.verdict not in (Verdict.WARNING, Verdict.FAIL):
        outcome = (
            "the other layers decided the verdict"
            if l3.verdict == Verdict.SKIP
            else "some files were not judged by the AI"
        )
        report.notes.append(f"AI unavailable: {l3.error}; {outcome}.")
    _summarize(report, config, ctx)


def _publish(report: Report, config: Config, head_sha: str) -> Report:
    """Post the report to the PR and return it: the one exit of run_pipeline and run_publish."""
    report_to_github(report, config.github_token, config.repo, config.pr_number, head_sha)
    return report


def _summarize(report: Report, config: Config, ctx: PrContext) -> None:
    """Generate and attach summary to report if verdict is WARNING/FAIL."""
    if report.overall_verdict in (Verdict.PASS, Verdict.SKIP):
        return
    if not config.ai_api_key:
        return

    report.summary = generate_summary(
        report=report,
        changed_files=ctx.changed_files,
        test_files_in_pr=[f for f in ctx.changed_files if _is_test_file(f, config.test_patterns)],
        # Publish gets no coverage file; Layer 1's details show whether evaluate had one.
        coverage_files_provided=bool(config.coverage_files)
        or _layer(report, "layer1").coverage_details is not None,
        model=config.ai_model,
        token=config.ai_api_key,
        base_url=config.ai_base_url,
    )
    if report.summary is None:
        # generate_summary prints why to the job log only.
        report.notes.append("AI summary unavailable; see the job log.")


def _print_full_report(report: Report) -> None:
    """Every layer and every file; the PR comment shows only what decided the verdict.

    File names, layer details and the AI summary come from the PR or the model: stop
    GitHub from running any "::command::" line inside them while they are printed.
    """
    resume_token = uuid.uuid4().hex
    print("::group::Test-Guard full report")
    print(f"::stop-commands::{resume_token}")
    print(format_report(report))
    print(f"::{resume_token}::")
    print("::endgroup::")


def main() -> None:
    """Entry point for the GitHub Action."""
    try:
        config = parse_config()
    except Exception:
        print("::error::Failed to parse configuration.")
        traceback.print_exc()
        sys.exit(1)

    # Publish runs on workflow_run, not pull_request: it must not reach the checks below.
    if config.mode == "publish":
        _main_publish(config)
        return

    if config.event_name != "pull_request":
        print("::notice::test-guard only runs on pull_request events. Skipping.")
        return

    if config.pr_number is None:
        print(
            "::error::Could not determine the PR number from either the event payload "
            "at GITHUB_EVENT_PATH or GITHUB_REF. Nothing was measured, so this is not a "
            "test-adequacy verdict."
        )
        sys.exit(1)

    evaluate = config.mode == "evaluate"
    try:
        report = run_evaluate(config) if evaluate else run_pipeline(config)
    except ResultError as err:
        print(f"::error::Test-Guard could not write the evaluation result: {err}")
        sys.exit(1)
    except Exception:
        print("::error::Pipeline failed with an unexpected error.")
        traceback.print_exc()
        sys.exit(1)

    if report is None:
        return  # Stale run: the notice is printed, the current head's run reports.

    _print_full_report(report)

    if evaluate:
        # The verdict is not this job's to enforce: the publish job's check run carries it.
        print(
            f"::notice::Test-Guard evaluation verdict: {report.overall_verdict.name}. "
            "The Test-Guard check run publishes it."
        )
        return

    if report.overall_verdict == Verdict.FAIL:
        print("::error::Test adequacy check FAILED.")
        sys.exit(1)  # Exit code 1 blocks the PR
    if report.overall_verdict == Verdict.WARNING:
        print("::warning::Test adequacy warnings found (non-blocking).")
    else:
        print("::notice::Test adequacy check passed.")


def _main_publish(config: Config) -> None:
    """main() for mode publish: exit 0 whatever the verdict, 1 when publish cannot run."""
    if config.event_name != "workflow_run":
        print("::notice::Test-Guard publish skipped: mode publish runs on workflow_run events.")
        return
    run = read_workflow_run(os.environ.get("GITHUB_EVENT_PATH"))
    if run is None:
        print("::error::Test-Guard publish could not read the workflow_run event.")
        sys.exit(1)
    try:
        report = run_publish(config, run)
    except _CheckNotPostedError:
        # The check run carries the verdict: a job that posted none must not end green.
        print("::error::Test-Guard could not post the failure check run.")
        sys.exit(1)
    except Exception:
        print("::error::Publish failed with an unexpected error.")
        traceback.print_exc()
        # A required check must never stay green because publish crashed.
        try:
            _fail_check(
                config,
                run,
                "Test-Guard publish failed",
                "Publishing crashed; see the publish run log",
            )
        except Exception:
            print("::warning::Test-Guard could not post the failure check run.")
        sys.exit(1)
    if report is not None:
        _print_full_report(report)


if __name__ == "__main__":
    main()
