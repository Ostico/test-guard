# Split Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `mode` input that splits Test-Guard into an `evaluate` job (runs PR code, read-only token, no secrets, uploads a JSON result) and a `publish` job (`workflow_run`, no checkout, validates the result, runs Layer 3 for trusted users, posts the comment and the `Test-Guard` check run).

**Architecture:** `mode: all` keeps today's `run_pipeline`. `src/main.py` is split into helpers shared by the three modes: Layers 0 to 2 (`_evaluate`) and Layer 3 plus the summary (`_judge`). A new `src/result_artifact.py` turns a `Report` into capped JSON and reads it back as untrusted input. A new `src/publish.py` holds the `workflow_run` checks: the event, the result against the event and the API, and the role check. `src/main.py` dispatches on the mode. `action.yml` uploads the result in `evaluate` and downloads it in `publish`, both actions pinned by SHA.

**Tech Stack:** Python 3.12, requests, pytest, pytest-cov, ruff, pyright, mutmut 3.10.0; GitHub composite action.

**Spec:** `docs/superpowers/specs/2026-12-04-split-mode-design.md`

## Global Constraints

- `mode`: `all` (default, today's single job, unchanged), `evaluate`, `publish`.
- `ai-min-role`: one of `admin`, `maintain`, `write`, `triage`, `read`; default `triage`.
- `evaluate`: Layers 0, 1, 2 exactly as today; never Layer 3; needs no AI key; prints the full report to the job log; exit 0 whenever a result was produced, whatever the verdict; non-zero only when it could not produce one.
- The artifact is named `test-guard-result` and holds `test-guard-result.json`. It carries structured data only, no rendered markdown.
- `publish` never checks out or runs PR code; it reads only `test-guard-result.json`, with a size cap, from a directory outside the workspace.
- The legacy `permission` field is a fallback only for custom roles (`role_name` not one of the five).
- Every artifact string reaches Markdown only through the existing `report_render` escaping; check-run reasons never quote artifact content.
- `actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2`, `actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333 # v8.0.2`.
- Quality target per task: 100% line and branch coverage on changed modules; mutation score above 90 (mutmut 3.10.0, `sh /Users/hashashiyyin/.claude/jobs/71c5eb64/tmp/mutrun.sh <files>`).
- Patches in `tests/test_main.py` target `src.main.*`: keep orchestration and the names they patch in `src/main.py`.
- No em-dash characters in anything written.

## Review Focus

1. A `test-guard-result.json` that is a symlink, a directory, or larger than the cap: rejected without reading past the cap (Task 2, `test_symlink_is_rejected`, `test_oversized_file_is_rejected`).
2. JSON with `NaN`, `Infinity`, a `true` where an int goes, or an unknown key: rejected; Python's `json` accepts `NaN` by default (Task 2, `test_non_finite_numbers_are_rejected`).
3. The PR gets a new push between the validation and the diff fetch for Layer 3: publish stops with a notice and posts nothing, because a newer evaluate run will publish (Task 5, `test_head_moved_during_publish_posts_nothing`).
4. A custom repository role (`role_name: "reviewer"`, `permission: "write"`) meets `triage`; `role_name: "triage"` with legacy `permission: "read"` also meets `triage` (Task 4, `test_custom_role_uses_the_legacy_permission`, `test_triage_role_name_wins_over_legacy_read`).
5. Publish crashes after the run was identified: a best-effort FAIL check run on the run's head SHA, then exit 1, so a required check never stays green by accident (Task 5, `test_publish_crash_posts_a_failure_check`).

---

### Task 1: `mode`, `ai-min-role` and the result directory in the config

**Files:**
- Modify: `src/config.py` (`Config`, `parse_config`)
- Modify: `action.yml` (inputs and the env of "Run Test Guard")
- Test: `tests/test_config.py`

**Interfaces:**
- Produces, in `src/config.py`:
  - `MODES: tuple[str, ...] = ("all", "evaluate", "publish")`
  - `ROLE_ORDER: tuple[str, ...] = ("read", "triage", "write", "maintain", "admin")` (lowest first)
  - `Config.mode: str = "all"`, `Config.ai_min_role: str = "triage"`, `Config.result_dir: str` (default `os.path.join(tempfile.gettempdir(), "test-guard-result")`)

- [ ] **Step 1: Write the failing tests** in a new `class TestSplitModeConfig`:

```python
def test_defaults(self, monkeypatch):            # no INPUT_MODE / INPUT_AI-MIN-ROLE / TEST_GUARD_RESULT_DIR
    cfg = parse_config()
    assert (cfg.mode, cfg.ai_min_role) == ("all", "triage")
    assert cfg.result_dir == os.path.join(tempfile.gettempdir(), "test-guard-result")

@pytest.mark.parametrize("raw", ["evaluate", " Publish ", "ALL"])
def test_mode_is_trimmed_and_lowercased(self, monkeypatch, raw): ...   # cfg.mode == raw.strip().lower()

def test_unknown_mode_is_an_error(self, monkeypatch):    # INPUT_MODE=split
    with pytest.raises(ValueError, match=r"mode must be one of all, evaluate, publish, got: 'split'"): ...

@pytest.mark.parametrize("role", ["admin", "maintain", "write", "triage", "read"])
def test_each_role_is_accepted(self, monkeypatch, role): ...

def test_unknown_role_is_an_error(self, monkeypatch):    # INPUT_AI-MIN-ROLE=owner
    with pytest.raises(ValueError, match=r"ai-min-role must be one of read, triage, write, maintain, admin, got: 'owner'"): ...

def test_result_dir_from_env(self, monkeypatch):         # TEST_GUARD_RESULT_DIR=/r/t
    assert parse_config().result_dir == "/r/t"

def test_evaluate_mode_does_not_warn_about_a_missing_ai_key(self, monkeypatch, capsys):
    # INPUT_MODE=evaluate, INPUT_AI-ENABLED=true, no key: Layer 3 runs in publish, not here.
    parse_config()
    assert "ai-api-key is empty" not in capsys.readouterr().out
```

- [ ] **Step 2: Run** `$VENV/bin/pytest tests/test_config.py -k SplitMode -q`. Expected: FAIL (`Config` has no `mode`).
- [ ] **Step 3: Implement.** Read `_env("MODE", "all")` and `_env("AI-MIN-ROLE", "triage")`, normalize with `.strip().lower()`, validate against `MODES` and `ROLE_ORDER`, and read the result directory from `os.environ.get("TEST_GUARD_RESULT_DIR")`. In `evaluate` mode set `ai_enabled = False` before the missing-key warning (Layer 3 never runs there), so the warning is not printed. (Built: the role error lists `ROLE_ORDER` lowest first, like the constant.) Document the three fields in the `Config` docstring.
- [ ] **Step 4: Update `action.yml`.** Add the inputs `mode` (default `'all'`; description lists the three modes and points to the README section "Split mode") and `ai-min-role` (default `'triage'`; description: lowest repository role of both the PR author and the pusher that unlocks Layer 3 in `publish` mode). Add to the env of "Run Test Guard": `INPUT_MODE`, `INPUT_AI-MIN-ROLE`, `TEST_GUARD_RESULT_DIR: ${{ runner.temp }}/test-guard-result`.
- [ ] **Step 5: Run** the full suite, `ruff check src tests`, and `pyright --pythonpath $VENV/bin/python src/config.py` (no new errors beyond the 8 known ones). Expected: PASS.
- [ ] **Step 6: Commit** `feat(split): mode and ai-min-role inputs`.

---

### Task 2: The result artifact: capped JSON out, validated JSON in

**Files:**
- Create: `src/result_artifact.py`
- Test: `tests/test_result_artifact.py`

**Interfaces:**
- Consumes: `Report`, `LayerResult`, `FileVerdict`, `MutationFileStats`, `Mutant`, `Verdict`, `MutantStatus` from `src/models.py`.
- Produces:
  - `RESULT_FILE = "test-guard-result.json"`, `SCHEMA_VERSION = 1`, `MAX_RESULT_BYTES = 4 * 1024 * 1024`
  - `class ResultError(Exception)`: its message never quotes artifact content, only a field path such as `layers[1].file_verdicts[3].verdict`.
  - `@dataclass(frozen=True) class EvaluationResult: repository: str; pr_number: int; head_sha: str; report: Report`
  - `dump_result(result: EvaluationResult) -> str`
  - `write_result(directory: str, result: EvaluationResult) -> str` (returns the path written; creates the directory)
  - `parse_result(text: str) -> EvaluationResult`
  - `read_result(directory: str) -> EvaluationResult | None` (None when the file does not exist)

**Format** (keys exactly these; `report.summary` is not carried, the summary is made in `publish`):

```json
{"schema": 1, "repository": "o/r", "pr_number": 7, "head_sha": "<40 hex>",
 "layers": [{"layer": "layer1", "verdict": "fail", "details": "...", "short_circuit": false,
   "file_verdicts": [{"file": "a.py", "verdict": "fail", "reason": "...", "layer": "layer1",
                      "matched_test": null, "matched_tests": []}],
   "coverage_details": {"a.py": 50.0}, "unmeasurable_files": ["b.py"],
   "mutation_stats": [{"file": "a.py", "killed": 3, "survived": 1,
     "survivors": [{"file": "a.py", "line": 4, "mutator": "...", "status": "Survived",
                    "diff": "...", "key": "..."}]}]}]}
```

**Caps** (constants in the module, used by both `dump_result` and `parse_result`): a path is at most 1024 characters; `reason`, `details`, `mutator` and `key` at most 4000; `diff` at most 4000. Per layer, at most 2000 entries each in `file_verdicts`, `mutation_stats`, `coverage_details` and `unmeasurable_files`. At most 20 `matched_tests`. At most 20 survivors per file and 400 across the report. `dump_result` cuts strings to their cap and drops list entries past their cap: survivors in report order, files first to last. It raises `ResultError("the result is larger than 4 MiB")` if the text is still over `MAX_RESULT_BYTES`.

**Validation rules** (`parse_result`; any failure raises `ResultError`):
- JSON is parsed with `parse_constant` raising, so `NaN`, `Infinity` and `-Infinity` are rejected. The top level is an object with exactly the keys above.
- `schema == 1`. `repository` matches `^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$`, at most 200 characters. `pr_number` is an int (not a bool) of at least 1. `head_sha` matches `^[0-9a-f]{40}$`.
- `layers` holds 1 to 3 entries, `layer` values in strictly rising order within `layer0`, `layer1`, `layer2` (a `layer3` entry is rejected). `verdict` values come from `Verdict`, `status` values from `MutantStatus`.
- Each `file_verdicts[].layer` equals its layer's `layer`. Ints (`line` at least 1; `killed` and `survived` at least 0) are not bools. Coverage values are finite numbers, not bools, from 0 to 100. Strings and lists respect the caps.
- `read_result` rejects, without opening the target, a path that is a symlink or not a regular file (`os.lstat` plus `stat.S_ISREG`). It reads at most `MAX_RESULT_BYTES + 1` bytes and rejects more. It decodes UTF-8 strictly and rejects bad bytes.

- [ ] **Step 1: Write the failing tests.** Use a `_report()` helper that builds a Report with all three layers, a survivor, coverage details and an unmeasurable file.

```python
def test_round_trip_keeps_every_field():
    # _report() has no summary; matched_tests come back as a tuple, unmeasurable_files as a set.
    result = EvaluationResult("o/r", 7, "a" * 40, _report())
    assert parse_result(dump_result(result)) == result

def test_write_then_read(tmp_path): ...                 # read_result(dir) == the written result
def test_missing_file_reads_as_none(tmp_path): assert read_result(str(tmp_path)) is None
def test_symlink_is_rejected(tmp_path): ...             # link to a valid file elsewhere: ResultError
def test_directory_is_rejected(tmp_path): ...           # RESULT_FILE is a directory: ResultError
def test_oversized_file_is_rejected(tmp_path): ...      # MAX_RESULT_BYTES + 1 bytes: ResultError
def test_invalid_utf8_is_rejected(tmp_path): ...
def test_non_finite_numbers_are_rejected(): ...         # NaN, Infinity, -Infinity in coverage_details
@pytest.mark.parametrize("path, value", [...])          # one case per rule: schema 2, bad repo, pr 0,
def test_invalid_field_is_rejected(path, value): ...    # pr True, short sha, uppercase sha, layer3,
                                                        # layers out of order or repeated, 0 layers,
                                                        # unknown verdict, unknown status, line 0,
                                                        # killed -1, killed True, coverage 101, coverage
                                                        # True, fv.layer of another layer, unknown key,
                                                        # missing key, string over its cap, list over its cap
def test_error_names_the_field_not_its_content(): ...   # a forged reason "@x ::error::" never in str(err)
def test_dump_cuts_long_strings_to_their_cap(): ...
def test_dump_keeps_20_survivors_per_file_and_400_in_all(): ...
def test_dump_of_a_huge_result_is_an_error(): ...       # 2000 file verdicts with 4000-char reasons
def test_summary_is_not_carried(): ...
```

- [ ] **Step 2: Run** `$VENV/bin/pytest tests/test_result_artifact.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the module per the rules above. Keep one small validator per type (`_text`, `_int`, `_number`, `_list`, `_object`), each taking the field path. (Built: errors read `<path>: <problem>`, the root is `result`, coverage entries are named by position (`coverage_details[1].key`); duplicate JSON keys and deep nesting are "the result is not valid JSON"; a string with a lone surrogate (a JSON escape such as `\ud800`) is `<path>: not valid UTF-8`, and `dump_result` replaces one with `?` so evaluate still writes; `coverage_details` may be `null`; `unmeasurable_files` is dumped sorted.)
- [ ] **Step 4: Run** the tests with coverage (`--cov=src/result_artifact.py --cov-branch`), ruff, and pyright on the module. Expected: PASS, 100%.
- [ ] **Step 5: Mutation run** on `src/result_artifact.py`. Expected: score above 90. Kill survivors with tests; list the equivalent ones in the commit message.
- [ ] **Step 6: Commit** `feat(split): evaluation result artifact`.

---

### Task 3: `evaluate` mode

**Files:**
- Modify: `src/main.py`
- Modify: `action.yml` (upload step)
- Test: `tests/test_main.py`, `tests/test_action_manifest.py` (new; text checks, no YAML dependency)

**Interfaces:**
- Consumes: Task 1 `Config.mode`, `Config.result_dir`; Task 2 `EvaluationResult`, `write_result`, `ResultError`.
- Produces, in `src/main.py`:
  - `class PrContext(NamedTuple): changed_files: list[str]; all_repo_files: list[str]; head_sha: str; file_diffs: dict[str, str]; deleted_files: set[str]`. `_get_pr_context` returns it; callers wrap with `PrContext(*_get_pr_context(...))` so existing mocks that return plain tuples keep working.
  - `_evaluate(config: Config, ctx: PrContext) -> Report`: Layers 0, 1 and 2 exactly as `run_pipeline` runs them today. It stops after a Layer 0 or Layer 1 that short-circuits, and leaves `l2.short_circuit` as `run_layer2` set it.
  - `_layer3_due(report: Report) -> bool`: no Layer 0 or Layer 1 result has `short_circuit`.
  - `_judge(report: Report, config: Config, ctx: PrContext) -> None`: today's Layer 3 block (diff split, matched tests, `run_layer3`) plus `_attach_summary`.
  - `run_pipeline(config) -> Report`: same behaviour as today, rebuilt on the three helpers.
  - `run_evaluate(config: Config) -> Report`: fetch the context, `_evaluate`, then `write_result(config.result_dir, EvaluationResult(config.repo, config.pr_number, ctx.head_sha, report))`. Never calls `report_to_github`.

- [ ] **Step 1: Write the failing tests.**

```python
class TestEvaluateMode:
    def test_writes_the_result_and_posts_nothing(...):     # report_to_github not called; read_result(dir) has
                                                           # repo, pr, head sha and the L1 and L2 layers
    def test_never_runs_layer3(...):                       # ai_enabled=True with a key: run_layer3 not called
    def test_layer2_short_circuit_is_kept(...):            # recorded as run_layer2 set it
    def test_stops_after_a_layer0_fail(...):               # artifact has layer0 only
    def test_exit_0_on_a_fail_verdict(...):                # main(): no SystemExit; ::notice:: names the verdict
                                                           # and says the Test-Guard check run publishes it
    def test_full_report_printed_in_log_group(...):        # same group markers as mode all
    def test_crash_exits_1(...):                           # run_evaluate raises: SystemExit(1)
    def test_result_too_large_exits_1(...):                # write_result raises ResultError: SystemExit(1), ::error::
    def test_non_pr_event_returns(...):                    # same notice as mode all
class TestActionManifest:
    def test_upload_step_is_pinned_and_always_runs(): ...  # action.yml text has the pinned upload SHA,
                                                           # "if: always() && inputs.mode == 'evaluate'",
                                                           # "name: test-guard-result", "if-no-files-found: ignore"
```

All existing `TestRunPipeline`, `TestLayer0Pipeline` and `TestMainEntryPoint` tests stay unchanged and must keep passing.

- [ ] **Step 2: Run** `$VENV/bin/pytest tests/test_main.py tests/test_action_manifest.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the helpers and `run_evaluate`. Make `main()` dispatch on `config.mode`: `all` runs today's path, `evaluate` the path above, `publish` comes in Task 5 (until then, exit 1 with `::error::mode publish is not available yet`; Task 5 removes it). Move the full-report printing into `_print_full_report(report)` so every mode shares it. (Built: `_judge` clears `l2.short_circuit` itself (advisory mode), so callers only call it; `_attach_summary` became `_summarize(report, config, ctx)`, which derives the PR's test files from `ctx`; `_layer(report, name)` finds a layer by name and assumes it is there; `_fetch_context(config)` is session plus `PrContext(*_get_pr_context(...))`. The publish guard runs before the `pull_request` and PR-number checks. Evaluate prints `::notice::Test-Guard evaluation verdict: <VERDICT>. The Test-Guard check run publishes it.`; a `ResultError` prints `::error::Test-Guard could not write the evaluation result: <reason>`, and `write_result` turns an `OSError` into `ResultError("cannot write test-guard-result.json: <strerror>")`. For Tasks 4 and 5: `_layers` accepts a report with no layer1 or layer2, so publish must reject one before `_judge`/`_layer` (else `StopIteration`); a result can be uploaded by an evaluate job that then failed (the upload step runs on `always()`); the upload `if:` compares `inputs.mode` untrimmed, so `mode: ' evaluate'` evaluates but uploads nothing.)
- [ ] **Step 4: Add the upload step** to `action.yml`, after "Run Test Guard":

```yaml
    - name: Upload Test-Guard result
      if: always() && inputs.mode == 'evaluate'
      uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2
      with:
        name: test-guard-result
        path: ${{ runner.temp }}/test-guard-result/test-guard-result.json
        if-no-files-found: ignore
        retention-days: 7
```

- [ ] **Step 5: Run** the full suite with coverage, ruff, and pyright on `src/main.py`. Expected: PASS, 100% on `src/main.py`.
- [ ] **Step 6: Mutation run** on `src/main.py`. Expected: above 90.
- [ ] **Step 7: Commit** `feat(split): evaluate mode writes the result artifact`.

---

### Task 4: `workflow_run` checks: event, result match, roles

**Files:**
- Create: `src/publish.py`
- Test: `tests/test_publish.py`

**Interfaces:**
- Consumes: Task 1 `ROLE_ORDER`; Task 2 `EvaluationResult`; `try_get_json`, `GITHUB_API_URL` from `src/github_api.py`.
- Produces:
  - `@dataclass(frozen=True) class WorkflowRun: id: int; event: str; head_sha: str; head_repository: str; triggering_actor: str; html_url: str`
  - `read_workflow_run(event_path: str | None) -> WorkflowRun | None`: None when the payload is missing, unreadable, or has no well-typed `workflow_run`. The fields come from `workflow_run.id`, `.event`, `.head_sha`, `.head_repository.full_name`, `.triggering_actor.login` and `.html_url`.
  - `check_result(result: EvaluationResult, run: WorkflowRun, repo: str, pr: dict[str, Any] | None) -> str | None`: the first failing reason, or None. Checks in this order, with these reasons (`{n}` is `result.pr_number`, `{sha}` is `run.head_sha[:7]`):
    1. `result.repository != repo`: `"the evaluation result names another repository"`
    2. `result.head_sha != run.head_sha`: `"the evaluation result is for another commit than the run that produced it"`
    3. `pr is None`: `"pull request #{n} could not be read"`
    4. `pr.head.sha != run.head_sha`: `"pull request #{n} is not at commit {sha} of the run that produced the result"`
    5. `pr.head.repo.full_name != run.head_repository`: `"pull request #{n} does not come from the repository the run built"`
  - `user_role(session: requests.Session, repo: str, login: str) -> str | None`: `GET {GITHUB_API_URL}/repos/{repo}/collaborators/{login}/permission`. Returns `role_name` when it is in `ROLE_ORDER`. Otherwise it maps the legacy `permission` (`admin`, `write`, `read`) to the same name. Returns None on an API failure or when `permission` is `none`.
  - `ai_block_reason(session: requests.Session, repo: str, logins: list[str], min_role: str) -> str | None`: checks each distinct login in order, and returns the first of `"AI not run: could not read @{login}'s role"` or `"AI not run: @{login}'s role is below {min_role}"`, or None when all meet `min_role`.

- [ ] **Step 1: Write the failing tests** (mock `src.publish.try_get_json`):

```python
def test_read_workflow_run_from_payload(tmp_path): ...       # all six fields
@pytest.mark.parametrize("payload", [None, "not json", [], {}, {"workflow_run": {"id": "1"}}, ...])
def test_read_workflow_run_rejects_bad_payloads(...): ...    # None; each field missing or mistyped once
def test_check_result_accepts_a_matching_result(): ...
@pytest.mark.parametrize("change, reason", [...])            # each of the five reasons, in order
def test_check_result_reasons(change, reason): ...
def test_check_result_reason_never_quotes_the_artifact(): ...
@pytest.mark.parametrize("role", ROLE_ORDER)
def test_role_name_is_used(role): ...
def test_custom_role_uses_the_legacy_permission(): ...       # {"role_name": "reviewer", "permission": "write"} -> "write"
def test_triage_role_name_wins_over_legacy_read(): ...       # {"role_name": "triage", "permission": "read"} -> "triage"
def test_permission_none_is_no_role(): ...
def test_api_failure_is_no_role(): ...                       # try_get_json returns None
def test_both_users_meet_the_role(): ...                     # None
def test_author_below_the_role(): ...                        # "AI not run: @a's role is below triage"
def test_pusher_unreadable(): ...                            # "AI not run: could not read @p's role"
def test_same_user_is_checked_once(): ...                    # one API call
@pytest.mark.parametrize("min_role, role, ok", [...])        # every boundary of ROLE_ORDER
def test_role_order(min_role, role, ok): ...
```

- [ ] **Step 2: Run** `$VENV/bin/pytest tests/test_publish.py -q`. Expected: FAIL (module missing).
- [x] **Step 3: Implement** `src/publish.py`. (Built: `read_workflow_run` reads each field with `_typed(value, kind, *keys)`, which needs the exact type, so a bool is not an `id`; `_dig` walks nested objects and gives None at the first non-object. `user_role` fails closed: a legacy `permission` of `none` returns None whatever `role_name` says. Login dedupe is case-sensitive. The short SHA uses `report_render.SHORT_SHA_LEN`. For Task 5: run the local checks (repository, result SHA against the run) before fetching the PR, and fetch it with `try_get_json(session, f"{GITHUB_API_URL}/repos/{repo}/pulls/{n}")` as `github_client.pr_head_sha` does, with no new fetch wrapper; read `GITHUB_EVENT_PATH` through `read_workflow_run`, and do not add a third event-payload reader next to `config._pr_number_from_event` (a shared loader is the right later step); reject a report with no layer1 or layer2 before `_judge`/`_layer`.)
- [x] **Step 4: Run** with coverage, ruff, and pyright. Expected: PASS, 100%.
- [x] **Step 5: Mutation run** on `src/publish.py`. Expected: above 90. (169 killed; 2 equivalent survivors, both the type argument of a `cast`.)
- [x] **Step 6: Commit** `feat(split): workflow_run, result and role checks`.

---

### Task 5: `publish` mode

**Files:**
- Modify: `src/main.py`, `src/models.py` (`Report.notes`), `src/report_render.py` (render notes)
- Modify: `action.yml` (download step)
- Test: `tests/test_main.py`, `tests/test_report_render.py`, `tests/test_action_manifest.py`

**Interfaces:**
- Consumes: Tasks 1 to 4.
- Produces:
  - `Report.notes: list[str]` (default empty). `format_verdict_report` renders each note escaped with `_escape_text`, on its own line after the verdict parts and before the summary tail, for PASS, FAIL and WARNING. A SKIP verdict already lists every layer's details, so it shows no notes. `format_report` (job log) lists notes after the result line, using `_no_mention(_one_line(note))`.
  - `run_publish(config: Config, run: WorkflowRun) -> Report | None` in `src/main.py`.
  - `_fail_check(config: Config, run: WorkflowRun, title: str, reason: str) -> None`: `post_check_run(session, config.repo, run.head_sha, "failure", title, f"{reason}. Evaluation run: {run.html_url}")`.

**`run_publish` behaviour, in order:**
1. `run.event != "pull_request"`: print `::notice::Test-Guard publish skipped: the run was not for a pull request.` and return None.
2. `read_result(config.result_dir)`. None: `_fail_check(..., "Test-Guard evaluation produced no result", "The evaluation run uploaded no test-guard-result artifact")`. `ResultError` as `err`: `_fail_check(..., "Test-Guard result rejected", f"The test-guard-result artifact is not valid: {err}")`. Either way, return None.
3. `pr = try_get_json(session, f"{GITHUB_API_URL}/repos/{config.repo}/pulls/{result.pr_number}")`. `check_result(...)` returns a reason: `_fail_check(..., "Test-Guard result rejected", reason)` and return None. Post no comment.
4. `report = result.report`. If `_layer3_due(report)` is false, go to step 7.
5. When `config.ai_api_key` is set, `blocked = ai_block_reason(session, config.repo, [pr["user"]["login"], run.triggering_actor], config.ai_min_role)`.
   - If `config.ai_enabled` and `blocked`: append `LayerResult("layer3", Verdict.SKIP, blocked, [])`, add `blocked` to `report.notes`, go to step 7.
   - If `config.ai_enabled` and not blocked: `ctx = PrContext(*_get_pr_context(replace(config, pr_number=result.pr_number), session))`. If `ctx.head_sha != run.head_sha`, print `::notice::Test-Guard publish skipped: pull request #{n} moved past {sha7}; a newer run publishes.` and return None. Otherwise call `_judge(report, config, ctx)` (it clears `l2.short_circuit`).
   - AI disabled, L2 not short-circuited, key set, not blocked: `_summarize(report, config, ctx)` with `ctx` from `_get_pr_context` (same head check).
6. No key: nothing more (no Layer 3, no summary), as in mode `all`.
7. `report_to_github(report, config.github_token, config.repo, result.pr_number, run.head_sha)`; return the report.

**`main()` for `publish`:** event other than `workflow_run`: notice and return. `read_workflow_run(os.environ.get("GITHUB_EVENT_PATH"))` returns None: `::error::` and exit 1. Otherwise call `run_publish`; print the full report when one came back; exit 0 whatever the verdict. An exception escaping `run_publish`: print the traceback, then best effort `_fail_check(config, run, "Test-Guard publish failed", "Publishing crashed; see the publish run log")` inside its own `try` (a second failure only prints a `::warning::`), then exit 1.

- [x] **Step 1: Write the failing tests.**

```python
class TestPublishMode:
    def test_non_pr_run_is_skipped(...): ...
    def test_missing_artifact_posts_a_failure_check(...): ...     # post_check_run(..., "failure", "Test-Guard evaluation produced no result", ...)
    def test_invalid_artifact_posts_a_failure_check(...): ...
    def test_mismatch_posts_a_failure_check_and_no_comment(...): ...   # report_to_github not called
    def test_trusted_users_get_layer3_from_api_diffs(...): ...    # run_layer3 gets the diffs of _get_pr_context, the L1
                                                                  # coverage details and the L2 matched tests of the artifact
    def test_untrusted_user_gets_layer3_skip_and_a_note(...): ... # no run_layer3, no generate_summary; the L2 verdict decides
    def test_no_key_runs_no_ai(...): ...
    def test_short_circuit_in_artifact_skips_the_role_check(...): ...  # a Layer 1 pass: no API role call
    def test_head_moved_during_publish_posts_nothing(...): ...
    def test_publishes_on_the_run_head_sha(...): ...              # report_to_github(..., result.pr_number, run.head_sha)
    def test_exit_0_on_a_fail_verdict(...): ...
    def test_publish_crash_posts_a_failure_check(...): ...        # SystemExit(1) and _fail_check called
    def test_crash_while_posting_the_failure_check_still_exits_1(...): ...
    def test_unreadable_event_exits_1(...): ...
    def test_non_workflow_run_event_returns(...): ...
class TestNotes:                                                  # in tests/test_report_render.py
    def test_notes_follow_the_verdict_escaped(...): ...           # "@x" rendered with the zero-width space, "|" and "`" escaped
    def test_skip_verdict_shows_no_notes(...): ...
    def test_job_log_lists_notes(...): ...
class TestActionManifest:
    def test_download_step_is_pinned_and_tolerates_no_artifact(): ...  # pinned download SHA, "continue-on-error: true",
                                                                       # "run-id: ${{ github.event.workflow_run.id }}",
                                                                       # path under runner.temp, step before "Run Test Guard"
```

- [x] **Step 2: Run** the new tests. Expected: FAIL.
- [x] **Step 3: Implement** `Report.notes`, the rendering, `_fail_check`, `run_publish`, and the `publish` branch of `main()`. Remove the placeholder error from Task 3. (Built: `result_mismatch(result, run, repo)` in `src/publish.py` holds the checks that need no API call (repository, result SHA against the run); publish runs it before it fetches the PR, and `check_result` calls it first. `pr_author(pr)` reads the author; a missing one blocks Layer 3 with "AI not run: could not read the pull request author". `_ai_step(report, config)` is the one AI decision of modes all and publish: `judge` when `ai_enabled`; `summary` when AI is disabled, the verdict is WARNING or FAIL and Layer 2 did not short-circuit; otherwise none. Publish checks roles only when a step is due and a key is set, so a PASS with AI disabled is posted without role calls. The result's `pr_number` replaces the config's right after the checks, and `_publish` is the one exit of both modes. `_fetch_context(config, session)` reuses the publish session. A result without layer1 or layer2 is rejected only when Layer 3 is due. Left for later: move that shape rule into `result_artifact._layers`; skip the recursive tree fetch, which publish does not use; a `mode` with spaces skips the download step, as it skips the upload.)
- [x] **Step 4: Add the download step** to `action.yml`, before "Run Test Guard":

```yaml
    - name: Download Test-Guard result
      if: inputs.mode == 'publish' && github.event_name == 'workflow_run' && github.event.workflow_run.event == 'pull_request'
      continue-on-error: true
      uses: actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333 # v8.0.2
      with:
        name: test-guard-result
        run-id: ${{ github.event.workflow_run.id }}
        github-token: ${{ inputs.github-token }}
        path: ${{ runner.temp }}/test-guard-result
```

- [x] **Step 5: Run** the full suite with coverage, ruff, and pyright on the changed modules. Expected: PASS, 100% on `src/main.py`, `src/report_render.py`, `src/models.py`, `src/publish.py`, `src/result_artifact.py`.
- [x] **Step 6: Mutation run** on `src/main.py src/report_render.py`. Expected: above 90. (`main.py` 649/649; `report_render.py` 335/346, 96.8%, all 11 survivors on lines older than this task; `publish.py` 186/188, the 2 equivalent `cast` survivors of Task 4.)
- [ ] **Step 7: Commit** `feat(split): publish mode`.

---

### Task 6: README: split mode and threat model

**Files:**
- Modify: `README.md`
- Test: `tests/test_action_manifest.py` (README mentions every `action.yml` input)

- [x] **Step 1: Write the failing test** `test_readme_documents_every_input`: for each `inputs:` key read from `action.yml` (the two-space-indented `name:` lines between `inputs:` and `runs:`), the README contains `` `<name>` ``.
- [x] **Step 2: Run** it. Expected: FAIL on `mode` and `ai-min-role`.
- [x] **Step 3: Write the README section "Split mode"**: (Built: the test checks for a row of the inputs table, not any mention; `TestReadmeSplitMode` checks the two workflows, their permissions and the threat model. GitHub now labels the setting "Require approval for all external contributors". The section also says: set `coverage-threshold`, `test-patterns`, `exclude-patterns` and `extra-exclude-patterns` on both workflows, since Layer 3 reads them in publish and the artifact carries no configuration; a GitHub App token needs **Actions: read** in split mode, for the download; failed tests before the action mean no artifact and a failed `Test-Guard` check run. The review found that publish's summary said "no coverage files" because publish has none: `_summarize` now also counts Layer 1's `coverage_details`, in its own `fix(split)` commit.)
  - When to use it: any repository that accepts fork PRs.
  - The trade-off of `mode: all`: PR code runs in the job that holds a write token and the AI key, which is fine only for repositories that never accept fork PRs.
  - The copy-paste pair of workflows. Evaluate runs on `pull_request` with `permissions: contents: read, pull-requests: read`. Its steps are checkout, tests with coverage, then the action with `mode: evaluate` and no `ai-api-key`. Publish runs on `workflow_run` (`workflows: [<evaluate name>]`, `types: [completed]`) with `permissions: pull-requests: write, checks: write, actions: read, contents: read`. It has no checkout, and runs the action with `mode: publish`, `ai-api-key` from a secret, and `ai-min-role`.
  - Make the `Test-Guard` check run the required check, not the evaluate job.
  - Threat model, from the spec's five bullets. A fork PR can forge evidence; review workflow and test changes before approving a fork run; recommend "Require approval for all outside collaborators". Layer 3 runs only for users at or above `ai-min-role`; recommend a spend cap at the provider. A forged same-name workflow is rejected by the result checks. `workflow_run` fires only for workflows on the default branch, so split mode starts after the publish workflow is merged.
  - Rows for `mode` and `ai-min-role` in the inputs table.
  - Note: `pull-requests: read` in evaluate is needed to list a private repository's PR files, beyond the spec's `contents: read`.
- [x] **Step 4: Run** the full suite and ruff; check for em-dashes in the diff (`git diff --output=.../x.diff`, then `grep '^+' x.diff | grep -c $'\u2014'` prints 0).
- [x] **Step 5: Commit** `docs(split): split mode and its threat model`.

---

## Final review (review-work, 5 reviewers)

Goal and QA failed on one point; the code, security and context reviews passed with findings. Fixed in `fix(split): final review`:

- **Reasons rendered as Markdown (blocking).** Spec step 6 says every artifact string is escaped, but `_row` only escaped `|`, line breaks and `@`. The verdict report now escapes a reason with `_escape_text`; the job log keeps `escape_cell`, since nobody renders it. `_escape_text` also escapes `&` (an entity like `&#64;` stays text) and puts a zero-width space between `#` and a digit, so `#12` or `owner/repo#12` links no issue.
- **A failure check on a commit another PR shares.** A check run belongs to a commit. A fork could open a PR at another PR's head commit, push again during evaluate, and the "not at commit" rejection turned the other PR's check red. `check_result` no longer rejects a moved head; `head_moved(pr, run)` makes publish print the same "moved past" notice as during Layer 3 and post nothing. This changes spec step 3 ("any failure: a FAIL check run") for that one case; the spec now says so.
- **The pusher.** Spec step 4 names `triggering_actor` as the pusher, but on a re-run that is whoever re-ran it. `WorkflowRun.actor` (the user whose push or PR event started the run) is read too, and the role check covers the author, the actor and the triggering actor.
- **A forged count that divides by zero.** An artifact with `survived: 0` and a listed survivor passed parsing and raised `ZeroDivisionError` while rendering, which `report_to_github` swallowed: no check run. `_stats` now rejects more listed survivors than `survived`. Evaluate writes `survived = len(survivors)`, so its own results always pass.
- **Writer and reader agree.** `dump_result` runs `parse_result` on its own text, so evaluate fails in its log (exit 1) instead of uploading a result publish rejects (a NaN coverage, a count out of range).
- **Read errors.** `read_result` maps any `OSError` (permission, not a directory) to `ResultError`, so it ends as "result rejected", not as a crash.
- **A rejection with no check run.** `_fail_check` raises `_CheckNotPostedError` when GitHub creates no check run; `_main_publish` exits 1, so a token without `checks: write` no longer ends green.
- **`action.yml`**: the upload step has `overwrite: true`, so a re-run of evaluate replaces its artifact instead of failing on the name.
- **README**: the publish workflow gets a `concurrency` group keyed on the run's head repository and branch (`github.event.pull_request` is empty on `workflow_run`) and an `if:` for pull request runs; one evaluate job per PR; name the calling workflow when Test-Guard runs in a reusable one; do not set `ai-min-role: read` in a public repository; the same-commit bullet in the threat model.

Mutation after the fixes: main.py 676/676, publish.py 198/200 (two equivalent `cast` mutants), report_render.py 347/358 (96.9%, survivors on older lines), result_artifact.py 826/833 (99.2%, `"utf-8"` vs `"UTF-8"` and other equivalents). config.py is 360/429 (83.9%): its two survivors on new lines are equivalent (`_env("mode")` and `_env("ai-min-role")` with another case, since `_env` uppercases), the rest are on lines older than this plan.

Not fixed, noted: the action's `actions/setup-python@v5` is pinned by tag (older than this plan); a zip bomb in the artifact can fill a runner's disk (fails closed); the verdict check run is still dropped silently when `report_to_github` fails; troubleshooting rows for split mode; switching dogfood to split mode after merge.

---

## Builder calls (the spec left these open)

- Artifact schema, caps and retention: the format, caps and 7-day retention above.
- Check-run titles and reasons, and the "AI not run" lines: the exact strings above.
- `upload-artifact` v7.0.2 and `download-artifact` v8.0.2, pinned by SHA.
- Code sharing between `all` and `evaluate`: `_evaluate`, `_layer3_due` and `_judge` in `src/main.py`.
- The "AI not run" reason also goes on the comment as a note, because a skipped Layer 3 does not decide and would otherwise be hidden.
- A `publish` run whose PR moved on during Layer 3 posts nothing; the newer evaluate run publishes.
- The repository's own dogfood workflow stays on `mode: all`. Split mode only works once the publish workflow is on the default branch, so switching dogfood is a follow-up after merge.
