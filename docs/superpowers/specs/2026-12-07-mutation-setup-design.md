# Mutation setup: less work for the user

Status: approved by the owner on 2026-12-07. Builds on `2026-12-04-mutation-l0-design.md` (Layer 0) and
`2026-12-04-mutation-engines-design.md` (which reports are read). It changes one Layer 0 verdict
and adds files; it does not change the metric or the adapters.

## Why

To turn on Layer 0 today, a user must write shell code around the mutation engine. Three
repositories show the same work done by hand:

| Repository | What the user wrote |
|---|---|
| `matecat` | `dev-tools/infection/infection.sh` (73 lines), a step that writes an empty report, a YAML expression that blanks `mutation-report` when a label skips the engine |
| `matecat-icu-intl` | `dev-tools/infection/infection.sh` (88 lines, a near copy), the same expression |
| `test-guard` (dogfood) | a Python heredoc that injects `only_mutate` into `pyproject.toml`, an `awk` filter for the mutmut log, an empty `.meta` file |

The work falls into two kinds:

1. **The empty report.** Layer 0 fails when a configured report is missing, so a PR that changes
   no source file needs a hand-written empty report. The logic around it must not hide a real
   engine crash, which makes it easy to get wrong.
2. **The engine wrapper.** Run the engine only on the lines the PR changes, against the right base
   commit, with a pinned engine version, and stop cleanly when there is nothing to mutate.

## Goals

- A PR with nothing to mutate needs no empty report.
- A PHP, Python, JavaScript or TypeScript user sets up mutation testing with one script of ours
  and one workflow step.
  The script is either downloaded at a pinned commit on each run, or copied once and committed.
- Mutation engines still run in the user's CI, started by the user's workflow.

## Non-goals

- Companion actions that run an engine (`ostico/test-guard/engines/...`). Rejected, see Approaches.
- A label input that skips Layer 0. May come later.
- Scripts for engines other than Infection, mutmut and StrykerJS.
- Moving `matecat` and `matecat-icu-intl` to the new scripts. That is follow-up work in those
  repositories.

## Anti-goals

- The main action must never start a mutation engine. The decision of 2026-12-03 stands.
- A crashed engine on a PR that changes source lines must never read as SKIP or PASS.
- No documented setup may download a script from `main`, or from a tag without an integrity
  check. A tag can be moved; a commit SHA in the URL, or a SHA-256 check of the file, cannot.

## Approaches

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | New input `mutation-paths`: a missing report is SKIP when the PR changes no line under those paths | Small core change. Works for every engine and inside Docker. Does not remove the wrapper | **Chosen** |
| B | Companion composite actions that run the engine | Shortest workflow. But our repository would run engines, PR code could share a job with secrets, our inputs become a shell-injection surface, and the floating `v2` tag changes engine code for every user at once. Cannot run inside a container (`matecat`) | Rejected |
| S1 | Scripts of ours, downloaded on each run from a URL that names a commit SHA | Two workflow lines, no file in the user's repository, content cannot change under the user. But the run needs `raw.githubusercontent.com`, the user's reviewers see a URL and not the code, and Dependabot does not update the SHA | **Chosen**, with A: the quick way |
| S2 | The same scripts, copied once and committed | The user reviews and owns the script. No network at run time. Works in Docker and locally. Updates do not arrive on their own | **Chosen**, with A: for Docker setups and for users who want no download |
| W | The workflow downloads the script from `main`, or from a tag with no check | Shortest to write. But the content can change under the user, and one bad commit of ours breaks every user's CI | Rejected |

The user chose A with the scripts on 2026-12-07, and asked for both S1 and S2 to be documented.

## Part 1: the `mutation-paths` input

### Behaviour

`mutation-paths` is a new optional input: glob patterns, comma-separated or one per line.
Example: `src/**/*.php`.

Matching is `fnmatch`, as for `src_pattern` in `test-patterns`, with one difference: `**/` also
matches zero directories. So `src/**/*.php` matches `src/Foo.php` and `src/a/b/Foo.php`. Plain
`fnmatch` needs at least one directory there, and a user who writes the natural pattern would
get SKIP for a crashed engine on a PR that changes only `src/Foo.php`. `test-patterns` keeps its
matching: this document does not change it.

It names the files the engine mutates. It changes only what a **missing** report means:

| `mutation-paths` | Report | PR adds or changes a line in a judged file under the paths | Layer 0 |
|---|---|---|---|
| not set | missing | (not looked at) | FAIL, as today |
| set | missing | no | **SKIP** |
| set | missing | yes | FAIL, as today |
| set or not | present | (not looked at) | judged as today |

- "Missing" means a `mutation-report` pattern matches no file, or names a directory with no
  `.meta` file: the two cases where `_report_paths` in `src/mutation_normalizer.py` raises today.
  An unreadable or malformed report still fails.
- "A judged file" is a file Layer 0 already receives: a changed source file after
  `exclude-patterns` and `test-patterns`. "Adds or changes a line" uses `added_lines` on the same
  patch Layer 0 judges with (the local `git diff`, or GitHub's patch as the fallback).
- A changed file under the paths that has no patch (a new empty file such as `__init__.py`, a
  mode-only change, a pure rename, a binary file, a file too large for GitHub's patch) counts as
  **unchanged**: it has no added line. With a report present such a file never adds to the
  verdict either, so the result equals the one an empty report gives today. When the SKIP rests
  on such a file, a `::warning::` names it.
- With several report patterns, each missing one is dropped under the rule above. The present
  ones are judged as today. When every pattern is dropped, Layer 0 returns SKIP.
- The SKIP reason names the cause, for example:
  `No mutation report, and the pull request changes no line under src/**/*.php`.
- The FAIL reason for a missing report gains a hint when `mutation-paths` is set, naming one
  changed file under the paths, so the user sees why SKIP did not apply.
- `mutation-paths` without `mutation-report` does nothing: Layer 0 still runs only when a report
  is configured. `parse_config` prints a `::warning::` for that combination.

### Why this is safe

This rests on one premise: **the paths cover every file the engine mutates.** Layer 0 counts
mutants on the added lines of every judged file, so a path list narrower than the engine's
sources can turn a crash into SKIP. The README says the paths must cover the engine's sources.

Under that premise, the engine can only produce counted mutants on lines the PR adds or changes
under the paths. When there are none, a report could hold no counted mutant, and Layer 0 would
return SKIP anyway. So SKIP
without a report gives the same verdict as SKIP with an empty one, whether the engine was skipped,
wrote nothing, or crashed.

### Where it lands

- `action.yml`: the input and its `INPUT_MUTATION-PATHS` env line.
- `src/config.py`: `Config.mutation_paths: list[str]`, parsed with the helper that splits
  `mutation-report`.
- `src/layer0_mutation.py` and `src/mutation_normalizer.py`: the rule above. The builder decides
  how the "missing" case is told apart from the other `MutationReportError` causes (for example a
  subclass); string matching on the message is not acceptable.
- `src/main.py`: passes `config.mutation_paths` to `run_layer0`.
- Split mode needs nothing new: Layer 0 runs in the evaluate job, where the input is read.

## Part 2: template scripts

Three scripts live in this repository under `scripts/mutation/`. A user's workflow step either
downloads one at a pinned commit and runs it, or runs a copy committed in the user's repository.
The script is the same in both cases and must not depend on where it is stored: it finds the
repository root with `git rev-parse --show-toplevel`, not from its own path. This repository's CI and README are the
only places that refer to them; the action never reads them.

### Shared contract

- Bash, `set -euo pipefail`, runs on Linux and macOS (no GNU-only flags). macOS ships bash 3.2:
  no `mapfile`, and an empty array is expanded as `${arr[@]+"${arr[@]}"}`, because `set -u`
  aborts on a plain empty `"${arr[@]}"` there.
- Rename detection is off in the script's own diff (`git diff --no-renames`), in every script.
  Test-Guard diffs with rename detection on, so a moved and edited file has added lines for
  Test-Guard; the script must see it as changed too, or the two disagree.
- Settings come from environment variables, never from edits to the script. Arguments are passed
  to the engine unchanged.
- `MUTATION_BASE`: the commit or ref the PR diff starts from. Default: `origin/$GITHUB_BASE_REF`
  when that variable is set; otherwise the script stops with a message that asks for it.
- `MUTATION_SOURCE`: the source directories, separated by spaces, tabs or newlines (a YAML block
  gives one per line). Default: `src`. It is split with `read -r -a`, which never expands a name
  in it as a glob.
- The script computes the merge base of `MUTATION_BASE` and `HEAD`. When the diff adds no line
  to a file of the engine's language under `MUTATION_SOURCE`, it prints one line that says so and
  exits 0 **without a report**. `mutation-paths` turns that into SKIP.
- It deletes the old report first, right after it finds the repository root and checks the
  report path, before any other check that can stop it, so a committed file never stands in for a
  run: not on a PR with nothing to mutate, and not on a run that stops on a missing setting.
- A failing `git diff` (unknown base, broken checkout) stops the script with an error. It must
  never read as "nothing to mutate".
- No value from the environment is ever evaluated as shell code: every expansion is quoted, and
  no `eval`.
- The line after the shebang carries a version, for example `# test-guard mutation script:
  infection.sh, version 1`. The version changes when the script's behaviour changes, and the
  release notes name it, so a user can tell when their copy is behind.

### `infection.sh` (PHP)

Generalized from `matecat-icu-intl/dev-tools/infection/infection.sh`.

- Engine binary: `INFECTION_BIN` when set (for example `vendor/bin/infection`). Otherwise the
  script downloads the PHAR of a pinned release into `INFECTION_PHAR_DIR` (default
  `vendor/infection-phar`) and checks its SHA-256 before running it. `INFECTION_VERSION` and
  `INFECTION_SHA256` are constants at the top of the script, changed together.
- Turns git rename detection off for the git commands Infection runs too, so a moved file that
  also changed is mutated. `GIT_CONFIG_COUNT` does this but needs git 2.31 or later, and older
  git ignores it without a word: the script checks the git version and stops with a message
  when it is older.
- Runs `--git-diff-lines --git-diff-base=<base> --only-covering-test-cases "$@"`, where `<base>`
  is `MUTATION_BASE` or its default.
- The report path stays in the user's `infection.json5` (`logs.json`). To delete the old report,
  the script needs that path: `MUTATION_REPORT`, default `infection.json`.

### `mutmut.sh` (Python)

Generalized from the "Run mutmut on the changed source files" step of `.github/workflows/dogfood.yml`.

- Requires mutmut 3.9 or later on `PATH` (the user's dev requirements install it). The script
  checks the version and stops with a message when it is older or missing. It checks only when
  there is something to mutate, so a PR with no Python change passes without mutmut installed.
  `python3` is needed too, for the `pyproject.toml` edit.
- Mutates only the changed `.py` files under `MUTATION_SOURCE`. Today the dogfood step does this
  by adding `only_mutate` under `[tool.mutmut]` in `pyproject.toml`. The script does the same and
  restores `pyproject.toml` when it exits, on success or failure. mutmut 3.10 has no flag or
  environment variable for this (`only_mutate` is read only from the config), so the edit
  stays. It must handle a `pyproject.toml` with no `[tool.mutmut]` table, and one that already
  has `only_mutate`: a second key would be a TOML error, so the existing one is replaced for
  the run. `only_mutate` goes in as the first key under the table header, and mutmut matches
  it with `fnmatch`, so `[`, `*` and `?` in a path are escaped as `[[]`, `[*]`, `[?]`. The edit
  works line by line, without a TOML parser (Python 3.11's `tomllib` cannot write): an
  `only_mutate` array that holds a comment with `]`, a nested array in `[tool.mutmut]`, or
  dotted `mutmut` keys under `[tool]` give a file mutmut cannot read, and the run fails.
- After a run that succeeded, when `mutants` holds no `.py.meta` file (every changed file is in
  `do_not_mutate`), the script writes one empty `.meta`, as the dogfood step does today, at
  `<report>/<first changed file>.meta`. Layer 0 reads it as a report with no mutants. It is never
  written after a failed run.
- Deletes the `mutants` directory before the run (`MUTATION_REPORT`, default `mutants`). When
  `pyproject.toml` sets `mutants_dir`, `MUTATION_REPORT` must name the same directory. The
  directory is deleted recursively, so a path that could reach past it is refused before
  anything is deleted: an absolute path, `.`, a path with a `..` segment, and a path that starts
  with `-` (which `rm` would read as an option).
- Passes `MUTMUT_MAX_CHILDREN` as `--max-children` when set.
- Off a terminal, mutmut prints each spinner frame as a line. The script prints every 100th frame
  and the last two lines; on failure it prints the full output. This is the dogfood `awk` filter.
  mutmut's stderr goes through the same filter, and the script exits with mutmut's exit code.

### `stryker.sh` (JavaScript, TypeScript)

Added at the owner's request on 2026-12-07. Written from the StrykerJS documentation; no
existing wrapper to generalize.

- Engine binary: `STRYKER_BIN`, default `node_modules/.bin/stryker` (the user's
  `@stryker-mutator/core` dev dependency). Never `npx`, which can download a package at run time.
  When the binary is missing, the script stops with a message that names the package. It
  checks only when there is something to mutate, as `mutmut.sh` does. The check is
  `command -v`, so a bare name in `STRYKER_BIN` is looked up on `PATH`, and a file that is not
  executable counts as missing.
- Files: the extensions StrykerJS mutates by default (`js`, `cjs`, `mjs`, `jsx`, `ts`, `cts`,
  `mts`, `tsx`, `vue`, `svelte`) under `MUTATION_SOURCE`. Test files are left out the way the
  StrykerJS default `mutate` leaves them out: a name ending in `.spec` or `.test` before the
  extension (first letter in either case), or a file under a `__tests__` directory. An explicit
  `--mutate` replaces that default, so the script must apply it itself. A `.d.ts` file ends in
  `.ts` and is mutated, as the StrykerJS default glob does; `.html`, which that glob also takes,
  is not in the list. Upper-case extensions are not mutated.
- Mutates only the added lines, as Infection's `--git-diff-lines` does: one StrykerJS mutation
  range `file:start-end` for each hunk that adds lines, all in one comma-separated `--mutate`
  value. A changed path that contains a comma stops the script with a message, because
  `--mutate` splits on commas; so does one with a backslash, which StrykerJS turns into `/`;
  only a path that gives a range counts. StrykerJS reads the path of a range as a minimatch
  glob and refuses a range on a glob ("Cannot combine a glob expression with a mutation
  range"), so each of `*?[]{}()` goes in a one-character class: `app/[id]/page.tsx` is sent as
  `app/[[]id[]]/page.tsx`, which matches only itself. A path that starts with `!`, which
  StrykerJS reads as an exclusion, is sent behind `./`. Checked against StrykerJS 10.1.1. A
  range is `file:start-end`, lines from 1, end included (StrykerJS docs, "mutate"). The hunks
  come from
  `git diff -U0 --inter-hunk-context=0 --no-color --no-ext-diff --no-textconv` with a literal
  pathspec per file, so neither the user's git config nor a `textconv` filter in
  `.gitattributes` changes them. Ranges are in `git diff` order, then line order. Linux limits
  one argument to 128 KiB, so some thousands of hunks make the run fail with "Argument list too
  long"; the script header says so, and nothing merges ranges to stay under it.
- Reporters: `--reporters "$STRYKER_REPORTERS"`, default `json,clear-text`, also when the
  variable is empty. On the command line this replaces the reporters of the config file, so
  the JSON report is written whenever the value names `json`, as the default does.
- The report path stays in the user's config (`jsonReporter.fileName`, which has no command line
  flag). To delete the old report, the script needs that path: `MUTATION_REPORT`, default
  `reports/mutation/mutation.json`.
- Runs `"$STRYKER_BIN" run --mutate "<ranges>" --reporters "$STRYKER_REPORTERS" "$@"` from the
  repository root, with `exec`, so the exit code and the output are Stryker's.

### Tests

The scripts are not Python, so the coverage and mutation gates of `src/` do not measure them.
They are tested through `pytest` instead: each test builds a temporary git repository, puts fake
engine tools (`php`, `infection`, `mutmut`, `stryker`) and a fake `curl` on `PATH` that record
their arguments, runs the script, and checks the exit code, the output and the files. Cases to cover for each script:

- no line added under the source directories: exit 0, no report, engine not started;
- a line added: engine started with the expected arguments;
- unknown base: error, engine not started;
- an old report present: deleted before the engine starts;
- a value with spaces or shell characters in an environment variable: taken as text.

For `infection.sh` also: a PHAR whose SHA-256 does not match, downloaded or cached, is deleted
and not run; without `sha256sum` or `shasum` the script stops before the download;
`INFECTION_BIN` skips the download. For `mutmut.sh` also: `pyproject.toml` is restored after a
failing run; a `pyproject.toml` without `[tool.mutmut]`, and one with `only_mutate` already
set; a run whose changed files are all in `do_not_mutate`. For `stryker.sh` also: one range per
added hunk, test files left out, a missing binary, a path with a comma, `STRYKER_REPORTERS`.

The dogfood workflow replaces its inline step with `scripts/mutation/mutmut.sh` and sets
`mutation-paths: 'src/*.py'`, so every PR of this repository exercises both parts.

## Part 3: README

The "Mutation evidence (Layer 0)" section gains a "Set up" subsection before "Engines", with one
block per language. Each block has three steps:

1. Get the script, in one of two ways. Both are shown, the download first:
   - **Download on each run.** A `curl -fsSL` line whose URL names the commit SHA of a release
     (`raw.githubusercontent.com/Ostico/test-guard/<sha>/scripts/mutation/infection.sh`), piped
     to no shell: the file is saved, then run. The README gives the SHA of the current release
     and says to change it by hand to upgrade.
   - **Copy and commit.** The same `curl` line run once on the user's machine, then
     `git add`. For setups where tests run inside a container, or that want no download in CI.
2. Add the engine's own configuration (`infection.json5` with `logs.json`, `[tool.mutmut]`, or
   `stryker.config.json` with its test runner).
3. Add the workflow step and the two inputs:

```yaml
- name: Mutation tests
  env:
    MUTATION_BASE: ${{ github.event.pull_request.base.sha }}
    MUTATION_SOURCE: src
  run: |
    curl -fsSL -o "$RUNNER_TEMP/infection.sh" \
      https://raw.githubusercontent.com/Ostico/test-guard/<sha>/scripts/mutation/infection.sh
    bash "$RUNNER_TEMP/infection.sh"

- uses: ostico/test-guard@v2
  with:
    mutation-report: infection.json
    mutation-paths: 'src/**/*.php'
```

The subsection also says:

- Run the engine in a job that holds no secret and no write token: the engine runs the PR's
  tests, which is code the PR controls. The example workflow uses a separate job and passes the
  report as an artifact.
- The script also works locally, with `MUTATION_BASE` set by hand.

"Always produce the report" is rewritten: set `mutation-paths`, and keep the empty-report recipe
only for users who cannot. The example at the end of the section loses its empty-report lines.

## Constraints

- 100% line coverage of changed `src/` code; covered mutation score above 90% on changed lines.
- No `typing.cast` in `src/`. `src/config.py` must not import `src/publish.py`.
- Text in English, without the em-dash character.
- The new input is backwards compatible: without it, every verdict is as today.

## Release

A minor release (`v2.3.0`): a new input and new files, no behaviour change for existing users.
The README download URLs name the full commit SHA of that release, not the tag (see Open risks).

## Left to the builder

- How the "missing report" case is represented between `mutation_normalizer` and `layer0_mutation`.
- The exact wording of the SKIP and FAIL reasons and of the script messages.
- Whether the script tests share one fixture for the temporary repository and the fake engine.

## Open risks

- The script and Test-Guard each decide on their own whether the PR adds lines. If they disagree
  (the script says no, Test-Guard says yes), the result is a FAIL with a missing report. That is
  the safe direction, but it would confuse the user. The script's check must therefore be at
  least as wide as Test-Guard's: with rename detection off it sees more added lines, not fewer.
- `MUTATION_SOURCE` and `mutation-paths` say the same thing in two places. A mismatch can only
  cause a FAIL (paths wider than the source) or an unneeded engine run, never a false SKIP on
  lines the engine would have mutated, unless the paths are narrower than the source. The README
  says the paths must cover the source.
- Copies of the scripts, and pinned SHAs in download URLs, will fall behind. The version line and
  the release notes are the only signal.
- The README must name a commit SHA that already holds the scripts, so the SHA is known only
  after the scripts are merged. The release steps therefore update the README SHA in a second
  commit, and a test checks that the README's SHA is a full 40-character one, not a tag.

## Decided by the owner (2026-12-07)

Both questions came from the builder check.

1. In `mutation-paths`, `**/` also matches zero directories.
2. A changed file under the paths that has no patch counts as unchanged, with a `::warning::`.
3. A third script, `stryker.sh`, for StrykerJS (asked after the spec was approved).
