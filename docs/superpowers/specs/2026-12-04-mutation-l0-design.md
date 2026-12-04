# Mutation evidence: Layer 0

Status: approved design (short). Part 2 of 4 of the mutation-evidence work (source:
`docs/handoff-mutation-testing.md` in the main checkout). Part 1 (sticky comment, one verdict) is
`2026-12-04-pr-report-design.md` and is a prerequisite.

## Why

Coverage proves a changed line ran, not that a test checks it. A test that calls new code and asserts
nothing reaches 100% diff coverage and passes today. Mutation testing changes the code and checks that
some test fails; a mutant no test notices (escaped, "survived") marks a line that is executed but not
checked. If the tests are weak, nothing else Test-Guard measures matters, so mutation evidence comes
first and its failure is final.

MateCat (matecat/MateCat PR #5129) runs Infection as a separate gate next to Test-Guard; this design
lets Test-Guard replace that gate.

## Goals

- Read a mutation report the project already produces and judge the PR on its changed lines.
- Fail fast: weak tests stop the pipeline with one clear verdict.
- Make weak files visible even when the PR as a whole passes.

## Non-goals

- Running, installing or configuring a mutation engine (the project runs it, like coverage).
- AI judgment of equivalent mutants (see Approaches). Equivalent mutants are excluded on the engine
  side (Infection `@infection-ignore-all` or `ignoreSourceCodeByRegex`, Stryker `// Stryker disable`);
  the README documents this.
- Engines other than Infection and native Stryker-schema emitters (part 3).
- Split-mode publishing (part 4).

## Anti-goals

- A broken or missing report must never pass.
- An AI outage must never change the mutation verdict (no AI is involved).

## Design

### Inputs (`action.yml`, `src/config.py`)

- `mutation-report`: one or more paths or globs, comma-separated or multiline, like `coverage-file`.
  Not set: Layer 0 does not exist and every current verdict is unchanged.
- `mutation-threshold`: minimum covered MSI (0-100), default `'80'`. Parsed and validated exactly like
  `coverage-threshold` (integer, 0-100, clear `ValueError` otherwise).

### Formats

- The open mutation testing report schema (`stryker-mutator/mutation-testing-elements`), read as is.
- Infection's `--logger-json` (`infection.json`), through an adapter that converts it to that schema.
  Facts from MateCat run 47183636740 (`infection-report` artifact):
  - top-level lists `escaped`, `timeouted`, `killed`, `killedByStaticAnalysis`, `errored`,
    `syntaxErrors`, `uncovered`, `ignored`; the list a mutant is in is its status;
  - each mutant has `mutator.mutatorName`, `mutator.originalFilePath` (absolute, container prefix
    `/var/www/matecat/`), `mutator.originalStartLine` (start line only) and `diff`;
  - each mutant also carries the whole original and mutated file (127837 bytes for 9 mutants).
  - Infection writes the Stryker schema only embedded in `infection.html`; scraping it was rejected.
- Format detection is automatic, like `detect_format()` in `src/coverage_normalizer.py`. The adapter
  lives next to it (e.g. `src/mutation_normalizer.py`).
- Paths are normalized like coverage paths (reuse `detect_path_prefix()`). A report that matches no
  changed file emits a visible warning, never silence.

### What counts

- Only mutants whose start line is a line the PR adds or changes. Projects may run the engine on the
  diff or on everything; the verdict is the same.
- Covered MSI = (killed + timed out) / (killed + timed out + survived). Killed by static analysis counts
  as killed. Not counted: no coverage (Layer 1 judges those lines), compile/runtime errors, ignored,
  pending.
- This follows the Stryker schema definition, not Infection's: Infection's `coveredCodeMsi` counts
  `errored` and `syntaxErrors` as detected. When a run has such mutants the two numbers differ; the
  README says so.

### Verdict (Layer 0 runs before Layer 1)

| Situation | Layer 0 verdict | Pipeline |
|---|---|---|
| PR covered MSI < `mutation-threshold` | FAIL | stops; Layer 0 decides alone |
| PR covered MSI >= threshold, some file's own covered MSI < threshold | WARNING | continues |
| PR covered MSI >= threshold, every file >= threshold | PASS | continues |
| No counted mutant on changed lines | SKIP | continues |
| Configured report missing or unparseable | FAIL, reason states the problem | stops |
| Valid report with no mutants | SKIP | continues |

- The threshold applies to the PR as a whole (sum over all changed files), as MateCat's
  `minCoveredMsi: 80` does today. Per-file results only produce the WARNING.
- Final verdict when Layer 0 does not stop the pipeline: the worst of Layer 0 and the layer that
  decides afterwards (`Report.overall_verdict()` rules). A Layer 0 WARNING is never hidden by a later
  PASS.
- The README shows the minimal empty valid report, for wrappers that skip the engine.

### Report (follows part 1)

- FAIL or WARNING: Layer 0 is shown prominently at the top. For each file below threshold: mutants,
  killed, survived, covered MSI, then every survived mutant as `path:line mutator` with its diff.
- Mutation report strings (paths, mutator names, diffs) are untrusted: escape them when rendering
  markdown.
- Size: a character budget (not only a count; long changed lines make large diffs) with an
  "... and N more" line, within GitHub's 65536-character body limit. MateCat used 30 mutants and
  50000 characters.

## Approaches considered

- **Layer 0, authoritative on FAIL (chosen).** Simplest flow: weak tests end the run with one verdict.
  Layer 0 can only block, never promote: a file without tests has no covered mutants, so Layer 1 must
  still judge it.
- **Inside Layer 1** (coverage and mutation per file). Rejected: mixes two verdicts in one layer, less
  clear than a dedicated first gate.
- **A new non-authoritative layer.** Rejected: one more short-circuit in `main.py` for the same result.
- **Only in Layer 3 Gate 3** (as the handoff proposed). Rejected: Layer 1 can short-circuit before
  Layer 3 runs, and with AI disabled Layer 3 never runs.
- **Per-file threshold.** Rejected: files with few mutants are brittle (3 mutants, 1 equivalent:
  66%, FAIL). Per-file results drive the WARNING instead.
- **AI judgment of equivalent mutants.** Rejected for now: for safety it could only turn FAIL into
  WARNING (PR authors control the code the AI reads), the PR-level threshold already absorbs isolated
  equivalents, it costs tokens and varies on every run, while an engine annotation is permanent and
  reviewable. No data shows equivalents are a problem (MateCat dogfood: 15 mutants, 0 survived).
  Revisit if they become frequent.

## Left to the builder

- Wording of reasons and of the WARNING banner.
- Exact character budget, within the 65536 limit and the part 1 truncation safety net.
- Whether the adapter keeps Infection's per-mutant full sources in memory or drops them on load.
