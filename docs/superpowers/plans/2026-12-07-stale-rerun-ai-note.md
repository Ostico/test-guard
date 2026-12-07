# Stale rerun guard and AI-unavailable note

**Goal:** a rerun of an old pull_request run must not publish onto the current PR head, and an AI outage must show in the PR comment.

**Branch:** `fix/stale-rerun-ai-note`, from `main` at `a2ee99b`.

**Bar:** 100% line and branch coverage of changed `src/` code; mutation kill rate above 90% on changed `src/` files (mutmut, see `[tool.mutmut]` in `pyproject.toml`).

## Evidence

PR #16: run 47847692557 (commit `1aeb226`) was rerun at attempt 7 after `0909114` was pushed and passed.

- The checkout and `coverage.xml` came from `1aeb226`.
- `_get_pr_context` (`src/main.py`) took `head_sha`, the changed files and the repo tree from the PR API at run time, so from `0909114`.
- The run posted "FAIL (commit 0909114)", overwrote the sticky comment (same SHA in the marker), and set the `Test-Guard` check run on `0909114` to failure.
- Gemini answered 503 on Layer 3 and on the summary. Only the job log said so: Layer 3's details are hidden in the comment because Layer 3 was SKIP, and the summary failure is a `::warning::` only.

## Task 1: skip a run whose commit is no longer the PR head (modes all and evaluate)

**Files:** `src/config.py`, `src/main.py`, `tests/test_config.py`, `tests/test_main.py`.

- `src/config.py`
  - Read the event payload once in a helper shared by `_pr_number_from_event` and a new `_head_sha_from_event() -> str | None`.
  - `_head_sha_from_event` returns `pull_request.head.sha` when it is a string of exactly 40 lowercase hex characters, else `None` (no `GITHUB_EVENT_PATH`, unreadable file, invalid JSON, payload not an object, no `pull_request` object, no `head` object, `sha` missing, not a string, wrong length or not hex).
  - `Config` gets `event_head_sha: str | None = None` as its last field; `parse_config` fills it from `_head_sha_from_event()`.
- `src/main.py`
  - `run_pipeline` and `run_evaluate` return `Report | None`.
  - After `_fetch_context`, when `config.event_head_sha is not None` and `ctx.head_sha != config.event_head_sha`, print
    `::notice::Test-Guard skipped: pull request #{pr} moved past {event[:7]} to {head[:7]}; the run for {head[:7]} reports.`
    and return `None` before any layer runs. Nothing is posted (no comment, no check run). Evaluate still writes a result for the event's commit, with one Layer 1 SKIP whose details are `Not evaluated: the pull request moved past this commit`, so the publish run reaches its own `head_moved` check instead of failing a check for a missing artifact.
  - When `config.event_head_sha` is `None`, behaviour is unchanged.
  - `main()`: a `None` report exits 0 without printing the full report or a verdict line.
  - Mode publish is unchanged: it already skips a moved head (`head_moved`, `_skip_moved`), and the PR API it reads decides; the artifact stays untrusted.

## Task 2: say in the comment when the AI was unavailable

**Files:** `src/models.py`, `src/layer3_ai.py`, `src/main.py`, `tests/test_models.py`, `tests/test_layer3_ai.py`, `tests/test_main.py`.

- `LayerResult` gets `error: str | None = None` as its last field: why the layer could not finish, when an external call failed. Not serialized in the result artifact (Layer 3 never runs in evaluate).
- `run_layer3` sets `error` when its execution status is `ERROR`: the error message, or `"Unknown AI error"` when the message is empty. `error` stays `None` otherwise.
- `_judge` (`src/main.py`), after `run_layer3`, when `l3.error is not None`, appends to `report.notes`:
  - Layer 3 verdict SKIP: `f"AI unavailable: {error[:200]}; the other layers decided the verdict."`
  - otherwise: `f"AI unavailable: {error[:200]}; some files were not judged by the AI."`
- `_summarize`, when it calls `generate_summary` and gets `None`, appends `"AI summary unavailable; see the job log."` to `report.notes`. When it returns early (PASS, SKIP, no key) it adds nothing.
- `format_verdict_report` already renders `report.notes` for PASS, WARNING and FAIL; for SKIP it lists every layer's details, which include Layer 3's error.

## Review focus

1. A rerun of the current head (event SHA equals PR head) still runs and publishes.
2. A payload without `pull_request.head.sha` (local runs, tests) keeps today's behaviour.
3. Evaluate mode on a moved head writes only the stale result above and exits 0; publish then posts nothing.
4. An AI error message with Markdown or `@mentions` is escaped in the comment (notes go through `_escape_text`).
5. A Layer 3 success followed by a summary failure shows only the summary note.

## Changes made during review

- `src/summary.py`: `generate_summary` prints a `::warning::` on every path that returns no summary, so the note's "see the job log" always holds.
- `src/models.py`: `FULL_SHA` is the one full-SHA regex, used by `src/config.py` and `src/result_artifact.py`.
- `tests/conftest.py`: a shared `write_event` fixture, also used by `tests/test_publish.py`.
- `src/main.py`: a stale evaluate run writes a result with one Layer 1 SKIP for the event's commit, so publish skips it through `head_moved` instead of failing a check on the old commit.
- `src/main.py`: the AI error in the note has `config.ai_api_key` replaced by `***` before it is cut to 200 characters; a provider that echoes the key would otherwise publish it.
- `README.md`: documents the re-run skip, the notes and the `cancel-in-progress` caveat.
- The event payload is read by one shared helper (`_event_pull_request`), once per reader.

## Follow-ups (`fix/review-followups`)

Minor points left open by the PR #17 review. Some replace behaviour described above.

- `src/layer3_ai.py`: `run_layer3` masks the AI key in its error before cutting it to `_ERROR_CAP` (200) characters. Layer 3's details and `LayerResult.error` both use that text, so `src/main.py` no longer masks or cuts.
- `src/main.py`: `_judge` adds the `AI unavailable` note only for a SKIP or PASS Layer 3. A WARNING or FAIL Layer 3 is listed in the comment with its details, which already name the error.
- `src/main.py`: `_moved_past_event` is split into `_stale_event_sha` (pure) and `_skip_stale` (prints). The notices no longer promise that a newer run exists: "only a run for <head> can report on the pull request."
- `src/config.py`: `parse_config` reads the event's `pull_request` once and passes it to `_pr_number_from_event` and `_head_sha_from_event`.
- `.github/workflows/dogfood.yml` and `README.md`: `cancel-in-progress: ${{ github.run_attempt == '1' }}`, so a re-run of an older commit cannot cancel the newest commit's run.
- Still open: right after a push, the PR API may still report the previous head, so a fresh run could skip itself as stale. Not seen in practice.
