# Layer 0 reads changed lines from the local git diff

> **For agentic workers:** steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Layer 0 takes the lines a PR adds from `git diff origin/<base>...HEAD` on the checkout, as Layer 1
(diff-cover) does, instead of from GitHub's `pulls/N/files` patches.

**Why:** a mutation engine runs on the commit the workflow checked out. On `pull_request` that is the merge
commit. GitHub's patches number lines as in the PR head. When the base branch changed lines above the PR's
lines in the same file, the two numberings differ and Layer 0 judges the wrong mutants, or none. GitHub also
sends no patch for large files, which Layer 0 then cannot judge. The local diff numbers lines as the
checkout (merge commit or head, whichever the workflow chose) and has no size limit, so it matches any
report the engine wrote on that checkout. Found while moving MateCat's Infection gate into Test-Guard.

**Tech stack:** Python 3.12, `subprocess` to `git`, pytest.

## Constraints

- Layers 1, 2 and 3 keep GitHub's patches; only Layer 0 changes.
- No new dependency. No em-dash in anything written.
- 100% line and branch coverage of the changed code; mutation score above 90 on the new lines.

## Task 1: `src/git_diff.py`

**Interface:**

```python
def local_patches(base_ref: str) -> dict[str, str] | None:
    """Hunks of each file `git diff origin/<base_ref>...HEAD` adds or changes, by new path.

    None when base_ref is empty (not a pull request event: nothing to diff against), and None with a
    ::warning:: naming the reason when git cannot produce the diff (no git, a shallow clone without
    the base, a timeout).
    """
```

- Command, run in the current directory (the checkout), `capture_output=True`, timeout 60 s:
  `git -c core.quotePath=false diff --unified=0 --no-color --no-ext-diff --no-textconv
  --src-prefix=a/ --dst-prefix=b/ --find-renames --diff-filter=AMR origin/<base_ref>...HEAD --`.
  The final `--` makes a missing base fail with `bad revision`, not with git's path-or-revision usage text.
  Explicit prefixes and `--no-ext-diff`/`--no-textconv` keep a user's git config from changing the output.
  Decode stdout as UTF-8 with `errors="surrogateescape"`.
- Three dots: the diff starts at the merge base. On a merge commit that is the base tip, so the diff is the
  PR's change numbered as the merge commit; on the PR head it is the fork point, numbered as the head.
- Failure (non-zero exit, `OSError` such as a missing or non-executable git, `subprocess.TimeoutExpired`): print
  `::warning::Layer 0 could not diff against origin/<base>: <reason>; it uses GitHub's patches, whose line numbers follow the PR head`
  and return None. `<reason>` is the last non-empty stderr line, or `exit code N`, or the exception text.
  Pass it and `<base>` through the same `%`, `\r`, `\n` encoding Layer 0 uses for workflow command data:
  `command_data`, moved from `src/layer0_mutation.py` to the new `src/workflow_commands.py` so both use it.
- Splitting, key = the path after `b/` on the `+++ ` header line:
  - a file section starts at a line beginning with `diff --git `; its header ends at the first `@@` line;
  - only a header `+++ ` line names the file: inside hunks, an added line whose content starts with `++ `
    also begins with `+++ ` and must stay a hunk line;
  - `+++ /dev/null`, a binary file (`Binary files ... differ`), a pure rename and a mode-only change have
    no hunks or no `+++ ` line: no entry;
  - a quoted path (`+++ "b/a\"b.py"`, git C-quoting for `"`, `\`, control characters, octal `\ooo` bytes)
    is unquoted; octal escapes are bytes decoded as UTF-8 with `surrogateescape`;
  - the value is the hunk text from the first `@@` line to the end of the section, lines joined by `\n`,
    which `diff_utils.added_lines` reads unchanged.

Tests, `tests/test_git_diff.py`: build real repositories in `tmp_path` (`git init`, commits, a bare or local
`origin` remote, `git fetch`), `chdir` into them with `monkeypatch.chdir`, and assert on
`added_lines(local_patches(...)[path])`. Cover at least: an added file; a changed line; base moved above the
PR's line in the same file on a merge-commit checkout (the line number follows the merge commit, not the
head); a head checkout (numbered as head); a rename with an edit (only the edited line); a pure rename, a
binary file and a deleted file (no entry); an added line whose text starts with `++ `; a path with a quote,
a backslash, a tab and a non-ASCII name; `base_ref` empty (None, no git call, no output); missing base ref
(None, the warning names the reason); `git` missing (`FileNotFoundError`, patched `subprocess.run`); a
timeout (patched); a user config with `diff.noprefix=true` and `diff.mnemonicPrefix=true` (still parsed).
Unit tests of the splitter on literal text are welcome too.

## Task 2: `src/main.py`

- In `_evaluate`, only when `config.mutation_reports` is set: `local = local_patches(base_ref)` with
  `base_ref = os.environ.get("GITHUB_BASE_REF", "").strip()`, imported so tests patch
  `src.main.local_patches`.
- Layer 0 gets, for each file in `source_files`: `local[f]` when `local` is not None and holds `f`;
  otherwise GitHub's patch, `ctx.file_diffs.get(f, "")` (today's behaviour). A file the local diff lacks
  (pure rename, mode change, binary) keeps GitHub's patch.
- No git call when `mutation_reports` is empty.

Tests in `tests/test_main.py`, class `TestLayer0Pipeline`: the local patch wins over GitHub's; a file missing
from the local diff keeps GitHub's patch; `local_patches` returning None keeps every GitHub patch;
`local_patches` gets `GITHUB_BASE_REF` stripped; it is not called without mutation reports; Layers 1 to 3
still get GitHub's patches. Add `GITHUB_BASE_REF` to the autouse `_no_split_mode_env` fixture in
`tests/conftest.py`, so a CI runner's value never reaches a test; existing tests keep passing.

## Task 3: README

- "Mutation evidence (Layer 0)", "What counts": Layer 0 takes the changed lines from `git diff
  origin/<base>...HEAD` on the checkout, so the engine must run on the same commit Test-Guard checks out
  (on `pull_request` both default to the merge commit) and the checkout needs the base branch
  (`fetch-depth: 0`, as for Layer 1). Without it Layer 0 falls back to GitHub's patches with a warning.
- "Verdict": the sentence about a file with no diff from GitHub (binary or too large) now applies only to
  that fallback.

## Release

`v2.2.1`, then move `v2`. MateCat can then drop its "Check Infection's exit code" step.
