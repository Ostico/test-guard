# Mutation engines: which reports Test-Guard reads

Status: approved design (short). Part 3 of 4 of the mutation-evidence work. Builds on
`2026-12-04-mutation-l0-design.md` (Layer 0, metric, verdicts), which this document does not change.

## Why

Test-Guard supports 19 languages. Each mutation engine writes its own report; Test-Guard reads one
common shape, the open mutation testing report schema (`stryker-mutator/mutation-testing-elements`),
and converts the rest with small adapters. Engines that already write the schema cost almost nothing
to support, so all of them come in now. Adapters cost real work, so only the most used languages get
one in this round.

## Scope

| Language | Engine | Report Test-Guard reads | How | In this round |
|---|---|---|---|---|
| JS, JSX, TS, TSX | StrykerJS 10.1.1 | `reports/mutation/mutation.json` (`--reporters json`) | schema | yes |
| C# | Stryker.NET 5.2.0 | `<output>/reports/mutation-report.json` (`-r json`) | schema | yes |
| Scala | Stryker4s 1.1.1 | `target/stryker4s-report/<ms>/report.json` (`reporters: ["json"]`) | schema | yes |
| C, C++ | Mull 0.39.1 | `<report-dir>/<report-name>.json` (`--reporters=Elements`) | schema | yes |
| Swift | Muter (master, after release 17) | `--format stryker --output <file>` | schema | yes |
| Dart | butcher 0.3.0 (also mutate4dart, dart_mutant) | `mutation-report.json` | schema | yes |
| Lua | lmut 0.0.7 | `--report-format stryker --report-output <file>` | schema | yes |
| PHP | Infection 0.35.15 | `infection.json` (`logs.json`) | adapter | yes (part 2) |
| Java | PIT 1.30.2 | `mutations.xml` (`outputFormats` must include `XML`) | adapter | yes |
| Python | mutmut >= 3.9.0 | `mutants/**/*.meta` | adapter | yes |
| Kotlin | PIT + Arcmutate Kotlin plugin (paid, free for OSS) | `mutations.xml` | adapter (as Java) | roadmap |
| Go | Gremlins 0.7.0 | JSON (`-o FILE`) | adapter S | roadmap |
| Elixir | muex 0.13.1 | JSON (`--format json --output`) | adapter S | roadmap |
| Rust | cargo-mutants 27.1.0 | `mutants.out/outcomes.json` | adapter M | roadmap |
| Ruby | mutant 0.17.1 | `.mutant/results/<uuid>.json.gz` | adapter M, lossy | roadmap |

Versions are the latest seen on 2026-12-04. Sources: one research report per engine family, with
permalinks, produced in the brainstorming session of 2026-12-04 (summary stored in project memory).

## Design

### Schema reader (one, shared)

- `schemaVersion` is read as a string; accept every 1.x and 2.x form seen in the wild:
  `"1"`, `"1.0"`, `"1.7"`, `"2"`, `"2.0"`.
- `id` may be an integer or a string. Unknown fields are ignored.
- Statuses: the eight schema statuses. Legacy or unknown ones (`BuildError`, `Skipped`, ...) are
  excluded from the metric, like `CompileError`.
- Lines are 1-based; only `location.start.line` is used (part 2 rule).
- Path normalization, in this order:
  1. backslashes to `/`;
  2. absolute keys (Stryker.NET, Mull, container prefixes): strip the checkout root or the detected
     container prefix (reuse `detect_path_prefix()`);
  3. relative keys whose base is not the repo root (StrykerJS cwd, Stryker4s module `baseDir`, Muter
     project root): prefix with `projectRoot` made relative to the checkout, when `projectRoot` is
     present and absolute;
  4. a key that still matches no repo file is reported (part 2 rule: never silent).
- Ignore the embedded `source` of each file; it can be large.

### Engine-specific notes for the schema reader

- **Mull:** a report produced with `--dry-run` marks every mutant `Killed`. Reject it with a clear
  reason if it can be detected (to verify on a real report); otherwise document it. Mull reports
  crashed mutants as `RuntimeError`, which the metric excludes.
- **Muter:** the `stryker` format exists only on master after release 17 and needs macOS; documented
  as experimental.
- **Dart, Lua:** engines are a few months old with one maintainer each; documented as experimental.
- **lmut, mutate4dart:** no coverage routing; untested lines show as `Survived` (lmut) or produce no
  mutant (mutate4dart). Documented.

### Infection adapter (part 2, corrections from verification)

- Status by list: `killed`, `killedByStaticAnalysis` to Killed; `escaped` to Survived; `uncovered` to
  NoCoverage (empty unless `--with-uncovered`); `timeouted` to Timeout; `syntaxErrors` to
  CompileError; `errored` to RuntimeError; `ignored` to Ignored. Skipped mutants are in no list.
- All keys optional (older versions unverified). Drop `originalSourceCode` and `mutatedSourceCode`
  early. `id` is not unique; do not key on it.
- `--log-verbosity=none` writes no file: the missing-report rule (FAIL) applies.

### PIT adapter (Java)

- Input: every `mutations.xml` given (multi-module builds give one per module). Stream-parse
  (`iterparse`); reports can be large. If only PIT HTML is found, fail with a message saying to add
  `XML` to `outputFormats`.
- Per `<mutation>`: `status`, `sourceFile`, `mutatedClass`, `lineNumber`, `mutator`, `description`.
- Status: `KILLED` Killed; `SURVIVED` Survived; `NO_COVERAGE` NoCoverage; `TIMED_OUT` Timeout;
  `NON_VIABLE` CompileError; `RUN_ERROR`, `MEMORY_ERROR` RuntimeError; `EQUIVALENT` Ignored;
  `NOT_STARTED`, `STARTED` Pending. Do not use the `detected` attribute.
- Path: `sourceFile` is a basename. Candidate = package of `mutatedClass` (up to the last `.`, as
  directories) + `sourceFile`, tried under each source root that exists in the repo (`src/main/java`
  and any `*/src/main/java` of a module). Fallback: a unique basename match among the PR's changed
  files. Unresolved mutants are reported, never dropped silently.
- `mutatorName`: the simple class name of `mutator`; the diff shown in the report is `description`
  (PIT has no replacement text).

### mutmut adapter (Python)

- Input: a directory or glob of `*.meta` files under `mutants/` (the CI uploads `mutants/**/*.meta`).
- File path: the `.meta` path minus the `mutants/` prefix and the `.meta` suffix. Never derive it
  from the mutant key.
- Line: `source_span_by_key[key][0]` (1-based). Missing `source_span_by_key`: fail with "mutmut
  >= 3.9.0 is required". A key without a span is reported as unplaceable.
- Status from `exit_code_by_key`: `1`, `3` Killed; `0` Survived; `36`, `24`, `-24`, `152`, `255`
  Timeout; `33`, `5` NoCoverage; `37` CompileError; `-11`, `-9`, `35` and any other code RuntimeError;
  `34` Ignored; `2`, `null` Pending.
- `mutatorName`: `mutmut` (the `.meta` has no operator name). Skip empty `.meta` files and `.meta`
  files whose source is not in the repo (stale cache).
- Parse with plain `json`; the format is undocumented, so fixtures are pinned per supported version.

### Fixtures and tests

- One fixture per engine under `tests/fixtures/mutation/`, from a real report when one exists
  (MateCat `infection.json`; PIT `pitest-aggregator` test resource; mutmut run on a sample project;
  MTE `scala-example` and `csharp-example`). Where no real report exists (current Stryker.NET, Mull,
  Muter, lmut), the fixture is built from the engine's serializer source and marked as such in the
  test.

### README

- The table above, with the CI recipe per engine (flag that produces the file, default path), the
  maturity of each (stable / experimental), and the roadmap rows.
- The MSI difference with Infection (see part 2).

## Approaches considered

- **All schema engines now, adapters for PHP, Java, Python (chosen).** Schema engines share one
  reader; adapters go where users are.
- **Only StrykerJS among schema engines.** Rejected: the others cost the same reader plus a fixture.
- **Wmaarts PIT plugin (writes the schema).** Rejected: file keys are `package/Basename`, not paths,
  locations are whole lines, and it adds a third-party plugin to the user's build.
- **Infection schema extracted from `infection.html`.** Rejected: scraping, paths relative to the
  longest common base, approximated columns.
- **cosmic-ray instead of mutmut.** Rejected for now: every mutant runs the full test command and
  timeouts are not a distinct outcome. Second Python adapter on the roadmap. `pytest-gremlins`
  reportedly writes the schema natively (unverified); worth checking later.

## Left to the builder

- Format detection rules (file extension, root element, top-level keys).
- How multiple reports for the same file are merged (modules, shards, targets): a mutant killed in
  any report counts as killed.
