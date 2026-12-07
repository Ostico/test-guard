# Mutation Engines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Layer 0 reads every engine that writes the mutation testing report schema (StrykerJS, Stryker.NET, Stryker4s, Mull, Muter, butcher, lmut), plus PIT `mutations.xml` and mutmut `.meta` files, and merges reports that cover the same file.

**Architecture:** `src/mutation_normalizer.py` stays the one reader, like `coverage_normalizer.py` holds every coverage format. It now returns one `MutationReport` per configured report, carrying the mutants and the notes (problems that must reach the job log but do not break the report). `_load_report` picks the reader from the input: a directory or `.meta` files go to mutmut, content starting with `<` goes to PIT, the rest is JSON as before. `src/layer0_mutation.py` prints each note as a `::warning::` and merges mutants that several reports share before judging.

**Tech Stack:** Python 3.12, stdlib `json`, `glob`, `re`, `xml.etree.ElementTree.iterparse`, pytest, ruff. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-04-mutation-engines-design.md` (part 3 of 4). Builds on part 2 (`2026-12-04-mutation-l0-design.md`, plan `2026-12-04-mutation-l0.md`, branch `feat/mutation-l0`, draft PR #11).

## Global Constraints

- Metric, verdicts, thresholds and the report rendering of part 2 do not change.
- A broken or missing report never passes: it is a Layer 0 FAIL that stops the pipeline. A problem that only hides some mutants is a note (`::warning::`), never silent.
- Statuses outside the eight schema statuses (`BuildError`, `Skipped`, ...) are excluded from the metric with a note. This replaces part 2's "unknown mutant status" error: update that test.
- Report strings (paths, statuses, mutator names, descriptions, mutmut keys) are untrusted: every `::warning::` line goes through `_command_data`; Markdown escaping is already done by `report_render`.
- Part 4 (split evaluate and publish jobs) comes later: keep `MutationReport` a plain frozen dataclass (a path, a list of `Mutant`, a tuple of note strings) so it can be serialized.
- Tools: `VENV=/Users/hashashiyyin/.claude/jobs/71c5eb64/tmp/venv`; run `$VENV/bin/pytest -q`, `$VENV/bin/ruff check src tests`, `pyright --pythonpath $VENV/bin/python <changed files>`.
- Quality target for every task: 100% line and branch coverage of the changed source modules (`$VENV/bin/pytest -q --cov=src --cov-branch --cov-report=term-missing`), and a mutation score above 90% on them (`sh /Users/hashashiyyin/.claude/jobs/71c5eb64/tmp/mutrun.sh <src files>`: mutmut 3.10.0 on a scratch copy; score = (killed + timeout) / (killed + timeout + survived)). Each surviving mutant is either killed by a new test or named in the task report as equivalent, with the reason.
- Never write the em-dash character in code, comments, docs or commit messages (`git diff | grep '^+' | grep -c $'\u2014'` prints 0).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Push with `git push -q origin feat/mutation-engines` (never a bare `git push`).
- Fixtures copied from upstream keep their source in `tests/fixtures/mutation/SOURCES.md` (URL, commit or version, license). Fixtures built by hand say which engine source they follow.

## Review Focus

1. **Stryker.NET on a Windows runner:** a Windows `projectRoot` (`C:\a\repo\svc`) with backslash relative keys must match git paths (`svc/src/Foo.cs`). Test in Task 1.
2. **The same file in two reports** (unit and integration runs): a mutant survived in one and killed in the other counts once, as killed; it never counts twice. Test in Task 2.
3. **PIT multi-module build with the same class name in two modules:** each mutant lands on its own module's file; when the file cannot be told apart, the mutants are named in a note, never put on the wrong file. Test in Task 3.
4. **A mutmut run over a large project:** thousands of `.meta` files for unchanged files give one report and at most one warning, and an empty `.meta` file does not fail the run. Test in Task 4.
5. **A PIT HTML report configured** (`target/pit-reports/index.html`): FAIL with a message that says to add `XML` to `outputFormats`. Test in Task 3.

---

### Task 1: Schema reader for every schema engine, and report notes

**Files:**
- Modify: `src/mutation_normalizer.py`, `src/layer0_mutation.py`, `README.md` (Mutation evidence section), `action.yml` (`mutation-report` description)
- Create fixtures, real: `tests/fixtures/mutation/stryker_net.json` (MTE `packages/elements/testResources/csharp-example/mutation-report.json`), `tests/fixtures/mutation/stryker4s.json` (MTE `scala-example/mutation-report.json`); copies are in `/Users/hashashiyyin/.claude/jobs/71c5eb64/tmp/upstream/`
- Create fixtures, built: `tests/fixtures/mutation/strykerjs_project_root.json`, `mull.json`, `muter.json`, `butcher.json`, `lmut.json`; `tests/fixtures/mutation/SOURCES.md`
- Test: `tests/test_mutation_normalizer.py`, `tests/test_layer0_mutation.py`

**Interfaces:**
- Produces, in `src/mutation_normalizer.py`:
  ```python
  class ParseResult(NamedTuple):
      mutants: list[Mutant]
      notes: list[str]

  @dataclass(frozen=True)
  class MutationReport:
      path: str                 # the report path, or the pattern for a mutmut report
      mutants: list[Mutant]
      notes: tuple[str, ...] = ()
  ```
  - `parse_stryker(data: dict[str, Any]) -> ParseResult`, `parse_infection(data: dict[str, Any]) -> ParseResult` (no notes).
  - `load_mutation_reports(patterns: list[str], changed_files: Sequence[str] = ()) -> list[MutationReport]`.
  - Unknown-status note, exact text: `f"not counted: {n} mutants with unknown status ({', '.join(sorted(names))})"`.
- Layer 0 prints each note as `f"::warning::Mutation report {_command_data(report.path)}: {_command_data(note)}"`.

- [ ] **Step 1: Build the fixtures**

Copy the two MTE reports as is (Stryker.NET: `schemaVersion` `"1"`, integer ids, `BuildError` and `Skipped` statuses, Windows `projectRoot`, mixed relative and absolute backslash keys; Stryker4s: `schemaVersion` `"1"`, string ids, relative `projectRoot` `src/main/scala/stryker4s` while keys already start with it, 162 Killed and 69 Survived). Build one small report per other engine from its JSON writer source (StrykerJS `projectRoot` absolute with keys relative to it; Mull `mull-project/mull` Elements reporter; Muter `muter-mutation-testing/muter` stryker format; butcher on pub.dev; lmut), each with that engine's `schemaVersion` form, key form (absolute or relative), id type and at least one `Killed` and one `Survived` mutant. Record each in `SOURCES.md`.

- [ ] **Step 2: Write the failing tests**

`tests/test_mutation_normalizer.py`, class `TestSchemaReader`:
- `test_schema_versions_accepted`, parametrized over `"1"`, `"1.0"`, `"1.7"`, `"2"`, `"2.0"`, `1`, `2`, `1.7`: parses.
- `test_schema_version_rejected`, parametrized over `"3"`, `""`, `"v2"`, `True`, `None`: `MutationReportError` matching `unsupported schemaVersion`.
- `test_integer_and_string_ids_parse`.
- `test_unknown_status_is_excluded_with_a_note`: mutants `Killed`, `BuildError`, `Skipped` give one mutant and `notes == ["not counted: 2 mutants with unknown status (BuildError, Skipped)"]`.
- `test_missing_or_non_string_status_is_an_error`.
- `test_relative_keys_join_an_absolute_project_root`: `projectRoot` `/home/runner/work/app/app/packages/web`, key `src/a.ts`, changed `["packages/web/src/a.ts"]` gives file `packages/web/src/a.ts`.
- `test_windows_project_root_and_backslash_keys`: `projectRoot` `C:\\a\\repo\\svc`, key `src\\Foo.cs`, changed `["svc/src/Foo.cs"]` gives `svc/src/Foo.cs`.
- `test_relative_project_root_is_ignored` and `test_absolute_key_ignores_project_root`.
- `test_stryker4s_real_report`: 162 Killed, 69 Survived, keys unchanged.
- `test_stryker_net_real_report`: `BuildError` and `Skipped` mutants excluded, one note, every key uses `/`.
- `test_built_engine_reports`, parametrized over `strykerjs_project_root`, `mull`, `muter`, `butcher`, `lmut`: loads through `load_mutation_reports` with the fixture's changed file and gives at least one Killed and one Survived on it.
- Update the existing tests that unpack `(path, mutants)` or expect the unknown-status error.

`tests/test_layer0_mutation.py`, class `TestReportNotes`:
- `test_note_is_a_warning`: a report with one `BuildError` mutant prints `::warning::Mutation report <path>: not counted: 1 mutants with unknown status (BuildError)`.
- `test_note_cannot_start_a_workflow_command`: a status `"X\n::error::boom"` is printed as `X%0A::error::boom` on the same line.

- [ ] **Step 3: Run the tests to verify they fail**

Run: `$VENV/bin/pytest -q tests/test_mutation_normalizer.py tests/test_layer0_mutation.py`
Expected: FAIL (`ParseResult`, `MutationReport` not defined; unknown status still raises).

- [ ] **Step 4: Implement**

In `parse_stryker`: read `schemaVersion` as text (`str(value)` for `int` and `float`, never `bool`) and require `re.fullmatch(r"[12](\.\d+){0,2}", text)`, else `MutationReportError(f"unsupported schemaVersion {value!r}; Test-Guard reads schema versions 1 and 2")`. (Built: the value is shown as JSON, `json.dumps(value)`, so the message reads `"3"`, `true` or `null` as the report wrote it.) Turn backslashes to `/` in every key and in `projectRoot`; when `projectRoot` is absolute (`/...` or a drive `X:/`) and a key is not, the key becomes `projectRoot.rstrip("/") + "/" + key`; `normalize_mutant_paths` then strips the checkout prefix as today. Keep using `source` only for the diff. A string status outside `MutantStatus` is counted for the note and skipped. Layer 0 iterates `MutationReport`s and prints notes before judging.

README, Mutation evidence section: replace the engine list with a table: language, engine and version, the flag or setting that writes the report and its default path, maturity (stable: StrykerJS, Stryker.NET, Stryker4s, Mull, Infection; experimental: Muter, butcher and the other Dart engines, lmut). Notes: never point Layer 0 at a Mull `--dry-run` report (it marks every mutant Killed); Muter's `stryker` format exists only on master after release 17 and needs macOS; lmut shows untested lines as Survived and mutate4dart writes no mutant for them; statuses outside the schema are not counted and named in a warning; Infection with `--log-verbosity=none` writes no JSON log, so the missing-report FAIL applies. `action.yml` and the README Inputs row: the `mutation-report` description names the schema engines and Infection (Tasks 3 and 4 add PIT and mutmut when they work).

- [ ] **Step 5: Run the tests, ruff and pyright; commit**

```bash
git add src/mutation_normalizer.py src/layer0_mutation.py README.md action.yml tests/fixtures/mutation tests/test_mutation_normalizer.py tests/test_layer0_mutation.py
git commit -m "feat(mutation): read every schema engine and warn about unknown statuses"
```

---

### Task 2: Merge reports that cover the same mutants

**Files:**
- Modify: `src/models.py` (`Mutant.key`), `src/mutation_normalizer.py` (keys), `src/layer0_mutation.py` (merge), `README.md`
- Test: `tests/test_layer0_mutation.py`, `tests/test_mutation_normalizer.py`, `tests/test_models.py`

**Interfaces:**
- Consumes: `MutationReport` (Task 1).
- Produces: `Mutant.key: str = ""`, a new last field: what tells two mutants on the same line with the same mutator apart, for the same engine. Stryker: `f"{start_col}:{end_line}:{end_col}:{replacement}"` (`replacement` `""` when absent). Infection: the `diff` text. PIT and mutmut set theirs in Tasks 3 and 4.
- Produces, in `src/layer0_mutation.py`: `_merge(reports: list[MutationReport]) -> list[Mutant]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_layer0_mutation.py`, class `TestMergedReports` (two report files, same changed line):
- `test_killed_in_one_report_counts_as_killed`: Survived in A, Killed in B: `1 killed, 0 survived`, PASS.
- `test_same_mutant_in_two_reports_counts_once`: Survived in both: `0 killed, 1 survived`.
- `test_duplicates_inside_one_report_are_kept`: A has two identical Survived, B has one Killed: `1 killed, 1 survived`.
- `test_different_keys_are_different_mutants`: same line and mutator, different key, one per report: both counted.
- `test_survived_beats_no_coverage`: Survived in A, NoCoverage in B: `0 killed, 1 survived`.
- `test_single_report_is_unchanged`: one report, mutants and order as parsed.

`tests/test_mutation_normalizer.py`: `test_stryker_key` (fixture `stryker.json` survived mutant: key `"10:2:15:a - b"`), `test_infection_key_is_the_diff`.

- [ ] **Step 2: Run them to verify they fail**

Run: `$VENV/bin/pytest -q tests/test_layer0_mutation.py::TestMergedReports tests/test_mutation_normalizer.py -k "key or Merged"`
Expected: FAIL.

- [ ] **Step 3: Implement `_merge`**

Identity is `(file, line, mutator, key)`. Status rank, best first: Killed, Timeout, Survived, then every other status. One report: return its mutants unchanged. Several:

```text
for each identity, per report: the occurrences, sorted best status first
merged occurrence i = the best of the i-th occurrences across the reports that have one
merged list = all merged occurrences, in first-seen order of identity
```

So a report never merges with itself, and a mutant killed in any report counts as killed. Layer 0 still runs the "matches none of the changed files" check per report, before merging. README: one sentence on how several reports for the same file are merged.

- [ ] **Step 4: Run the tests, ruff and pyright; commit**

```bash
git add src/models.py src/mutation_normalizer.py src/layer0_mutation.py README.md tests/test_layer0_mutation.py tests/test_mutation_normalizer.py tests/test_models.py
git commit -m "feat(mutation): count a mutant once across reports, killed if any report killed it"
```

---

### Task 3: PIT adapter (Java)

**Files:**
- Modify: `src/mutation_normalizer.py`, `README.md`
- Create: `tests/fixtures/mutation/pit/mutations.xml` (real: `hcoles/pitest` `pitest-aggregator/src/test/resources/full-data/mutations.xml`, copy in the job tmp `upstream/pit_mutations.xml`), `tests/fixtures/mutation/pit/multi_module.xml` (built: every status, two packages, old `<index>` and new `<indexes>` forms)
- Test: `tests/test_mutation_normalizer.py`, `tests/test_layer0_mutation.py`

**Interfaces:**
- Consumes: `ParseResult`, `MutationReport` (Task 1), `Mutant.key` (Task 2).
- Produces: `parse_pit(path: str, changed_files: Sequence[str]) -> ParseResult`. `_load_report(path: str, changed_files: Sequence[str]) -> ParseResult` sniffs the first 1024 bytes (after a BOM and whitespace): starting with `<` is XML, else JSON as before.
- Status map: `KILLED` Killed; `SURVIVED` Survived; `NO_COVERAGE` NoCoverage; `TIMED_OUT` Timeout; `NON_VIABLE` CompileError; `RUN_ERROR`, `MEMORY_ERROR` RuntimeError; `EQUIVALENT` Ignored; `NOT_STARTED`, `STARTED` Pending. Any other status: excluded with the Task 1 note. The `detected` attribute is ignored.
- Mutant: `mutator` = `mutator.rpartition(".")[2]`; `diff` = `description`; `key` = `f"{mutatedMethod}{methodDescription}:{indexes}"`, indexes being the `<index>` texts joined by `,` (under `<indexes>` or bare).

- [ ] **Step 1: Write the failing tests**

`tests/test_mutation_normalizer.py`, class `TestPit`:
- `test_real_report`: changed `["src/main/java/com/mycompany/OrderedWeightedValueSampler.java"]` gives 2 mutants on that file: line 77 Killed `MathMutator` diff `Replaced long multiplication with division`; line 202 NoCoverage `ReturnValsMutator`.
- `test_status_map`, parametrized over the ten statuses; `test_unknown_status_is_excluded_with_a_note`.
- `test_same_class_name_in_two_modules`: changed `a/src/main/java/com/x/Foo.java`, `b/src/main/java/com/y/Foo.java`; `com.x.Foo` and `com.y.Foo` each land on their own file.
- `test_basename_fallback`: changed `src/Foo.java`, `com.x.Foo` lands on `src/Foo.java`.
- `test_fallback_skips_a_file_claimed_by_package`: changed `src/main/java/com/x/Foo.java`; `com.y.Foo` stays `com/y/Foo.java`, no note.
- `test_ambiguous_basename_is_a_note`: changed `a/Foo.java`, `b/Foo.java`; `com.x.Foo` stays `com/x/Foo.java` and the note is `not placed: 1 mutants of Foo.java match several changed files (a/Foo.java, b/Foo.java)`.
- `test_default_package_and_inner_class`: `Foo` gives `Foo.java`; `com.x.Foo$1` gives `com/x/Foo.java`.
- `test_key_from_indexes_old_and_new_form`.
- `test_html_report_is_an_error`: a file starting `<!DOCTYPE html>` raises matching `add XML to outputFormats`.
- `test_other_xml_root_is_an_error` (matching `not a PIT mutations.xml`), `test_malformed_xml_is_an_error` (matching `cannot read`), `test_missing_line_number_is_an_error`.
- `test_one_report_per_module`: glob `**/target/pit-reports/mutations.xml` over two modules loads two reports.

`tests/test_layer0_mutation.py`: `test_pit_report_is_judged` (one Killed, one Survived on added lines, threshold 50: PASS, details `1 killed, 1 survived`).

- [ ] **Step 2: Run them to verify they fail**

Run: `$VENV/bin/pytest -q tests/test_mutation_normalizer.py::TestPit tests/test_layer0_mutation.py -k pit`
Expected: FAIL (`parse_pit` not defined).

- [ ] **Step 3: Implement `parse_pit`**

Stream with `ET.iterparse(path, events=("start", "end"))` (`# noqa: S314` as in `coverage_normalizer`; Python 3.12's expat refuses entity expansion attacks and ElementTree never fetches external entities), check the root is `mutations`, read each `<mutation>` on its `end` event and `clear()` it. Errors, each a `MutationReportError`: an HTML head (`<html` or `<!doctype html`): `f"{path}: an HTML report; for PIT, add XML to outputFormats and point mutation-report at mutations.xml"`; another root: `f"{path}: not a PIT mutations.xml (root <{tag}>)"`; `ET.ParseError`: `f"{path}: cannot read the XML report ({err})"` (built as `cannot read an XML mutation report`, matching the JSON reader's `cannot read a JSON mutation report`); a mutation without `sourceFile`, `mutatedClass` or a valid `lineNumber`: `"a <mutation> has no valid sourceFile, mutatedClass or lineNumber"`.

Paths are resolved against the PR's changed files only (Layer 0 judges nothing else, and this does not depend on the working directory), in two passes:

```text
candidate = package of mutatedClass (text before the last ".") as directories + "/" + sourceFile
            (just sourceFile in the default package)
pass 1: changed files equal to candidate or ending with "/" + candidate
        exactly one: that file; it is now claimed
pass 2 (mutants pass 1 did not place): changed files, not claimed, whose basename is sourceFile
        exactly one: that file
otherwise the file stays candidate; when pass 1 or 2 found several files, add the note
        f"not placed: {n} mutants of {sourceFile} match several changed files ({', '.join(sorted(files))})"
```

`action.yml` and the README Inputs row name PIT. README: PIT row (`outputFormats` must include `XML`; one `mutations.xml` per module, a glob such as `**/target/pit-reports/mutations.xml` reads them all).

- [ ] **Step 4: Run the tests, ruff and pyright; commit**

```bash
git add src/mutation_normalizer.py README.md tests/fixtures/mutation/pit tests/fixtures/mutation/SOURCES.md tests/test_mutation_normalizer.py tests/test_layer0_mutation.py
git commit -m "feat(mutation): read PIT mutations.xml"
```

---

### Task 4: mutmut adapter (Python)

**Files:**
- Modify: `src/mutation_normalizer.py`, `README.md`
- Create: `tests/fixtures/mutation/mutmut/mutants/src/calc.py.meta` (and any other `.meta` of the run), from a real run
- Test: `tests/test_mutation_normalizer.py`, `tests/test_layer0_mutation.py`

**Interfaces:**
- Consumes: `ParseResult`, `MutationReport` (Task 1), `Mutant.key` (Task 2).
- Produces: `parse_mutmut(meta_files: list[str]) -> ParseResult`. In `load_mutation_reports`: a pattern that is a directory reads every `**/*.meta` under it, sorted, as one report named after the pattern (none: `f"{pattern}: a directory with no mutmut .meta files"`); the `.meta` files one glob matches form one report named after the pattern; other matched files stay one report each.
- Mutant: `file` = the `.meta` path with `\` turned to `/`, its first `mutants` directory component removed and `.meta` dropped (`mutants/src/calc.py.meta` gives `src/calc.py`; `packages/api/mutants/src/x.py.meta` gives `packages/api/src/x.py`); `line` = `source_span_by_key[key][0]`; `mutator` = `"mutmut"`; `diff` = `f"mutmut show {key}"` (the report then shows the command that prints the mutant); `key` = the mutant key.
- Status from `exit_code_by_key`: `1`, `3` Killed; `0` Survived; `36`, `24`, `-24`, `152`, `255` Timeout; `33`, `5` NoCoverage; `37` CompileError; `34` Ignored; `2` and `null` Pending; any other integer RuntimeError (as mutmut's own `status_by_exit_code`, which calls them suspicious or segfault).

- [ ] **Step 1: Make the real fixture**

In the job tmp directory, make a venv with `mutmut==3.10.0` and pytest, a two-function sample project (`src/calc.py`, `tests/test_calc.py`) whose tests kill some mutants and miss others, and run `mutmut run`. Copy `mutants/**/*.meta` into `tests/fixtures/mutation/mutmut/` keeping the `mutants/` directory, and note the version in `SOURCES.md`. Check that `source_span_by_key[key][0]` is the 1-based line of the mutated code; if it is not, stop and report, because this plan assumes it.

- [ ] **Step 2: Write the failing tests**

`tests/test_mutation_normalizer.py`, class `TestMutmut`:
- `test_real_run`: the fixture directory gives mutants on `tests/fixtures/mutation/mutmut/src/calc.py` with the statuses and lines the run showed (`mutmut results` output kept in the test as the expected values).
- `test_exit_code_map`, parametrized over every listed code plus `-11`, `-9`, `35`, `99` (RuntimeError) and `None` (Pending); `test_non_integer_exit_code_is_an_error` (`"1"`, `True`).
- `test_directory_and_glob_give_one_report_each`: pattern `<tmp>/mutants` and pattern `<tmp>/mutants/**/*.meta` each give one `MutationReport` whose `path` is the pattern.
- `test_monorepo_path`: `packages/api/mutants/src/x.py.meta` gives `packages/api/src/x.py`.
- `test_meta_outside_mutants_is_an_error` (matching `outside a mutants/ directory`).
- `test_old_mutmut_is_an_error`: a `.meta` with `exit_code_by_key` but no `source_span_by_key` raises matching `mutmut >= 3.9.0 is required`.
- `test_key_without_span_is_a_note`: the mutant is dropped and the note is `not placed: 1 mutants without a source line (<key>)`.
- `test_empty_meta_is_skipped`: a 0-byte `.meta` and one with an empty `exit_code_by_key` give no mutant and no error.
- `test_directory_without_meta_is_an_error`, `test_broken_meta_names_the_file`.
- `test_mutator_diff_and_key`.

`tests/test_layer0_mutation.py`: `test_mutmut_report_for_unchanged_files_warns_once`: 50 `.meta` files, none for a changed file: exactly one `matches none of the changed files` warning.

- [ ] **Step 3: Run them to verify they fail**

Run: `$VENV/bin/pytest -q tests/test_mutation_normalizer.py::TestMutmut tests/test_layer0_mutation.py -k mutmut`
Expected: FAIL (`parse_mutmut` not defined).

- [ ] **Step 4: Implement `parse_mutmut` and the pattern grouping**

Each `.meta` is read with `json`; a non-object or unreadable file is a `MutationReportError` naming it. Skip a 0-byte file or one whose `exit_code_by_key` is absent or empty. `realpath` dedup covers `.meta` files too. A `.meta` whose source file is gone (stale cache) is not checked against the working directory: its mutants sit on a path no PR adds lines to, so they never count. `action.yml` and the README Inputs row name mutmut. README: mutmut row (`>= 3.9.0`; point `mutation-report` at the `mutants` directory; an uploaded artifact must keep the `mutants/` directory in its paths; the report shows `mutmut show <key>` for each survivor).

- [ ] **Step 5: Run the tests, ruff and pyright; commit**

```bash
git add src/mutation_normalizer.py README.md tests/fixtures/mutation/mutmut tests/fixtures/mutation/SOURCES.md tests/test_mutation_normalizer.py tests/test_layer0_mutation.py
git commit -m "feat(mutation): read mutmut .meta files"
```

---

### Task 5: Roadmap and final pass

**Files:**
- Modify: `README.md`, the module docstring of `src/mutation_normalizer.py`

- [ ] **Step 1: README roadmap**

Add the roadmap rows from the spec (Kotlin through PIT plus Arcmutate, Go Gremlins, Elixir muex, Rust cargo-mutants, Ruby mutant) under the engine table, marked "not read yet". Keep the MSI difference with Infection.

- [ ] **Step 2: Docstring**

`mutation_normalizer` docstring: how to add an engine. A JSON engine is a `parse_<engine>()`, a `MutationFormat` member with its `detect_mutation_format()` branch and a `_PARSERS` entry; another file type is a branch in `_load_report`.

- [ ] **Step 3: Full check; commit and push**

Run: `$VENV/bin/pytest -q`, `$VENV/bin/ruff check src tests`, pyright on the changed source files, the em-dash check. Expected: all pass, 0 em-dashes.

```bash
git add README.md src/mutation_normalizer.py
git commit -m "docs(mutation): engine roadmap and how to add an engine"
git push -q origin feat/mutation-engines
```
