# Mutation setup Implementation Plan

**Goal:** a missing mutation report is SKIP when the PR changes no line under `mutation-paths`, and
PHP, Python, JavaScript and TypeScript users get a ready-made script to run the engine.

**Spec:** `docs/superpowers/specs/2026-12-07-mutation-setup-design.md` (approved 2026-12-07).

**Branch:** `feat/mutation-paths`, from `docs/mutation-setup-spec` (main at `79fe179` plus the spec).

**Process (owner's words):** an agent writes the RED tests first with the most coverage possible;
then GREEN, `/simplify` and `/omc-review` after each task; `/review-work` at the end.

## Global Constraints

- 100% line coverage of changed `src/` code; covered mutation score above 90% and at most 100% on
  changed lines (mutmut, `[tool.mutmut]` in `pyproject.toml`).
- No `typing.cast` in `src/`. `src/config.py` must not import `src/publish.py`.
- English text, no em-dash character.
- Without `mutation-paths`, every verdict is as today.

## Review Focus

1. `src/Foo.php` (top level) under `src/**/*.php`: must count as under the paths.
2. A PR that adds a line under the paths and has no report: FAIL, never SKIP.
3. Overlapping report patterns, one missing: the present one is still read once.
4. A new empty `__init__.py` under the paths with no report: SKIP with a `::warning::`.
5. A value with spaces or `$(...)` in a script's environment variable: taken as text.

---

### Task 1: `mutation-paths` in the core

**Files:** `action.yml`, `src/config.py`, `src/mutation_normalizer.py`, `src/layer0_mutation.py`,
`src/main.py`; tests in `tests/test_config.py`, `tests/test_mutation_normalizer.py`,
`tests/test_layer0_mutation.py`, `tests/test_main.py` (and any test that checks `action.yml`
inputs against the README).

**Interfaces:**
- `src/mutation_normalizer.py`:
  - `class MissingMutationReportError(MutationReportError)`: raised where `_report_paths` raises
    today for "matches nothing" and "a directory with no mutmut .meta files". Message unchanged.
  - `load_present_mutation_reports(patterns: list[str], changed_files: Sequence[str] = ()) ->
    tuple[list[MutationReport], list[str]]`: like `load_mutation_reports`, but a missing pattern is
    returned in the second list (in pattern order) instead of raising. Every other error still
    raises. `load_mutation_reports` keeps its signature and behaviour.
- `src/layer0_mutation.py`:
  - `matches_mutation_paths(path: str, patterns: Sequence[str]) -> bool`: `fnmatch.fnmatchcase`
    semantics (`*` crosses `/`), except that `**/` also matches zero directories.
  - `run_layer0(report_patterns: list[str], threshold: int, file_diffs: dict[str, str],
    mutation_paths: Sequence[str] = ()) -> LayerResult`.
    - No paths: as today.
    - Paths, no missing report: as today.
    - Paths, a missing report, and some file in `file_diffs` under the paths with a non-empty
      `added_lines`: FAIL, `short_circuit=True`; details name the missing pattern and one such file.
    - Otherwise the missing patterns are dropped. Each file under the paths whose patch is empty
      gets `::warning::<file> is under mutation-paths but has no diff ..., so it counts as
      unchanged` (wording free, must name the file). The present reports are judged as today.
      With none present: SKIP, details `No mutation report, and the pull request changes no line
      under <paths joined by ", ">`.
- `src/config.py`: `Config.mutation_paths: list[str]` (default empty), parsed from
  `INPUT_MUTATION-PATHS` with `_split_paths`. When set without `mutation-report`, prints
  `::warning::` saying Layer 0 does not run.
- `src/main.py`: passes `config.mutation_paths` to `run_layer0`.
- `action.yml`: input `mutation-paths`, default `''`, env `INPUT_MUTATION-PATHS`.

### Task 2: `scripts/mutation/infection.sh`

**Files:** `scripts/mutation/infection.sh`, `tests/test_mutation_scripts.py`.
Contract: spec, Part 2 "Shared contract" and "`infection.sh`". Tests: spec, Part 2 "Tests", with a
temporary git repository and a fake `php`/`infection`/`curl` on `PATH`. CI also runs this file on
`macos-latest` with `/bin/bash` (3.2).

### Task 3: `scripts/mutation/mutmut.sh` and dogfood

**Files:** `scripts/mutation/mutmut.sh`, `tests/test_mutation_scripts.py`,
`.github/workflows/dogfood.yml` (uses the script and `mutation-paths: 'src/*.py'`).
Contract: spec, Part 2 "`mutmut.sh`".

### Task 3b: `scripts/mutation/stryker.sh`

**Files:** `scripts/mutation/stryker.sh`, `tests/test_mutation_scripts.py`.
Contract: spec, Part 2 "Shared contract" and "`stryker.sh`". Tests: a fake `stryker` binary that
records its arguments, as for the other scripts. Key cases: one `file:start-end` range per hunk
that adds lines; `.spec`/`.test`/`__tests__` files left out; missing `STRYKER_BIN`; a changed path
with a comma; `STRYKER_REPORTERS`.

### Task 4: README

**Files:** `README.md`. Content: spec, Part 3. A test checks that every download URL in the README
names a 40-character commit SHA, not a tag or `main`.

## After merge

1. Re-pin the README download URLs to the merge commit on `main` (it holds the scripts), in a
   follow-up commit; `test_the_pinned_commit_holds_the_current_scripts` checks the pin.
2. Tag `v2.3.0` on that commit and move the floating `v2` tag to it.
3. Release notes: the new `mutation-paths` input, and the three scripts with their version
   line (`infection.sh`, `mutmut.sh`, `stryker.sh`, each version 1).
4. MateCat and matecat-icu-intl: set `mutation-paths`, and switch to the scripts at the pinned
   SHA.
