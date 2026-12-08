<p align="center">
  <img src="docs/assets/logo.svg" width="128" alt="Test-Guard logo: a test tube on a shield">
</p>

# 🧪 Test-Guard

![Unique views](https://tallyviews.ostico.dev/c/C5oIMk2HNRydbttW)
[![CI](https://github.com/Ostico/test-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/Ostico/test-guard/actions/workflows/ci.yml)


**The only GitHub Action that answers _"Does this PR have adequate tests?"_ — not just _"What's the coverage number?"_**

Test-Guard combines mutation evidence (optional), diff coverage, heuristic test-file matching across 19 languages, and AI-powered per-file evaluation into a single pass/fail gate. Coverage-only tools tell you a percentage. Test-Guard tells you whether your changes are actually tested.

## How It Works

Test-Guard evaluates every source file in your PR independently. When you give it a mutation report, Layer 0 runs first and checks that the tests catch changes to the new lines; if they do not, the PR fails there. Layer 1 and Layer 2 extract data (coverage percentages, test-file matches); Layer 3 combines that data with its own analysis to produce the authoritative verdict:

```mermaid
flowchart TD
    A[PR Opened] --> L0["Layer 0: Mutation Evidence<br/>(only when mutation-report is set)"]
    L0 -->|covered MSI below threshold,<br/>or report missing and not<br/>excused by mutation-paths| X(["❌ FAIL: done"])
    L0 --> B["Layer 1: Diff Coverage"]
    B -->|all files ≥ threshold| Z(["✅ PASS: done<br/>(⚠️ WARNING if Layer 0 warned)"])
    B --> C["Layer 2: File Matching<br/>(advisory hints for Layer 3;<br/>short-circuits only when AI is disabled)"]
    C --> D["Layer 3: Per-File Analysis"]
    D --> E["Gates 1–8: deterministic shortcuts<br/>(coverage + test relevance + triviality)<br/>resolve most files without AI"]
    E -->|ambiguous file remains| F["AI fallthrough: only unresolved files"]
    F --> G(["Layer 3 verdict overrides Layers 1 & 2"])
    E -->|fully resolved| G

    style X fill:#cf222e,color:#fff,stroke:#a40e26
    style Z fill:#2ea44f,color:#fff,stroke:#22863a
    style G fill:#0969da,color:#fff,stroke:#054594
```

**Key design principle:** Layer 3 performs a from-scratch per-file evaluation. It doesn't inherit Layer 2's verdicts — it uses L1 coverage data and L2 matched-test hints as inputs alongside test diffs and triviality detection to reach its own conclusions.

---

## The Pipeline

### Layer 0: Mutation Evidence (optional, final on FAIL)

Reads the mutation report your workflow already produces and judges the mutants on lines the PR adds or changes. It runs only when `mutation-report` is set. A FAIL ends the run; any other verdict lets the pipeline go on and still counts toward the final verdict. See [Mutation evidence (Layer 0)](#mutation-evidence-layer-0).

### Layer 1: Diff Coverage (data provider + fast exit)

Calculates the percentage of changed lines covered by existing tests, per file.

- **Mechanism:** Runs `diff-cover` against your coverage report (XML or LCOV).
- **Short-circuit:** PASS when **every** source file meets or exceeds the threshold.
- **Output:** Per-file coverage percentages forwarded to Layer 3 for use in shortcuts.
- **SKIP:** No coverage file provided or diff-cover fails. Pipeline continues.

### Layer 2: File-Matching Heuristic (data provider + fallback gate)

Matches each modified source file to a corresponding test file using naming conventions across 19 languages.

- **Silently skips:** Excluded files, test files themselves, unrecognized extensions.
- **Per-file verdicts:**
  - **PASS:** Matching test file found and modified in this PR.
  - **WARNING:** Matching test file exists in the repo but wasn't modified.
  - **FAIL:** No matching test file found.
- **Advisory mode (AI enabled):** Layer 2 never short-circuits. Its matched-test hints feed into Layer 3 but don't determine the final verdict.
- **Gate mode (AI disabled):** Layer 2 short-circuits on all-PASS, and its verdict is final.

### Layer 3: Per-File Evaluator (authoritative)

Combines coverage data from L1 and test-match hints from L2 with its own triviality detection and AI analysis. Evaluates each source file through deterministic shortcuts first, falling back to AI only for files that can't be resolved.

**Deterministic shortcuts (Gates 1–8):**

Each source file is evaluated against these gates in order. The first matching gate produces a verdict and skips AI for that file:

| Gate | Condition | Verdict | Rationale |
|:-----|:----------|:--------|:----------|
| 1 | File was deleted | SKIP | No remaining code to test |
| 2 | Nothing testable changed — trivial diff (whitespace/comments), **or** the file is in the coverage report with no executable changed lines | SKIP | There is nothing a test could cover |
| 3 | Coverage ≥ threshold (any test relevance) | PASS | Existing tests already cover the changes |
| 4 | No relevant tests in PR + no/low coverage | FAIL | No evidence of test coverage at all |
| 5 | Coverage < threshold + relevant tests exist (YES) | FAIL | Tests exist but don't cover enough |
| 6 | Coverage < threshold + ambiguous test relevance (UNKNOWN) | → AI | AI determines if changed tests actually target this file |
| 7 | No coverage data + relevant tests exist (YES) | → AI | AI cross-references test diffs against source diffs |
| 8 | No coverage data + ambiguous test relevance (UNKNOWN) | → AI | Most uncertain case — AI judges both relevance and adequacy |

**Test relevance** is a tri-state (YES / NO / UNKNOWN):
- **YES:** Layer 2 matched a test, or a changed test file's name/content references the source file.
- **NO:** No test files were changed in this PR at all.
- **UNKNOWN:** Test files were changed but none could be linked to this source file.

**AI fallthrough:** Only files reaching Gates 6–8 are sent to the AI. The prompt includes source diffs, all changed test diffs (with matched/candidate annotations), per-file coverage data, and Layer 2 hints. AI returns a per-file verdict with a confidence score — FAIL verdicts below the confidence threshold are downgraded to WARNING.

**AI failure handling:** If the API call fails and no file was resolved by a shortcut, Layer 3 returns SKIP, and the final verdict falls back to Layer 1 + Layer 2 worst-wins (degraded strict mode). If some files were resolved by shortcuts, Layer 3 still decides; the files the AI could not judge are listed as skipped ("AI unavailable, not evaluated"). Either way the comment names the error once: in Layer 3's details when Layer 3 warns or fails or when every layer skipped, otherwise in a note such as `AI unavailable: 503 Service Unavailable; the other layers decided the verdict.` The AI key is replaced by `***` and the error is cut to 200 characters. When the AI summary cannot be generated, the comment says `AI summary unavailable; see the job log.` and the job log has the reason.

---

## Verdict System

Layer 3's verdict is authoritative when it runs:

| Scenario | Final Verdict |
|:---------|:-------------|
| Layer 3 returns PASS/FAIL/WARNING | Layer 3's verdict (overrides L1 and L2) |
| Layer 3 returns SKIP (AI failure) | Worst of Layer 1 + Layer 2 (fallback) |
| AI disabled (no Layer 3) | Worst of Layer 1 + Layer 2 |
| Layer 0 returns FAIL | FAIL; no later layer runs |
| Layer 0 returns PASS, WARNING or SKIP | Worst of Layer 0 and the verdict above (a Layer 0 WARNING is never hidden by a later PASS) |

Priority within a layer: **FAIL > WARNING > PASS > SKIP**.

| Verdict | Meaning | Exit Code | Status Check |
|:--------|:--------|:----------|:-------------|
| **PASS** | All changes adequately tested | 0 | ✅ Success |
| **FAIL** | Tests missing or inadequate — blocks the PR | 1 | ❌ Failure |
| **WARNING** | Minor gaps or low-confidence AI result — non-blocking | 0 | ✅ Success |
| **SKIP** | All layers skipped (no coverage file, AI disabled, etc.) | 0 | ✅ Success |

---

## Quick Start

Layer 3 calls any OpenAI-compatible inference endpoint, so it needs one provider API key.

> **Breaking change (v2).** Test-Guard used to reach GitHub Models with your `GITHUB_TOKEN` and no external key. [GitHub retired GitHub Models on 30 July 2026](https://github.blog/changelog/2026-07-30-github-models-is-now-retired/) — the playground, catalog, and inference API are gone for all customers, and a `GITHUB_TOKEN` no longer authenticates any model endpoint. Set `ai-api-key` (and `ai-base-url` if you are not on OpenAI). Without a key, Layer 3 is skipped and the gate runs on Layer 1 + Layer 2.

```yaml
name: Test-Guard
on:
  pull_request:
    types: [opened, synchronize]

permissions:
  contents: read
  pull-requests: write
  checks: write

jobs:
  test-guard:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Run tests with coverage
        run: pytest --cov --cov-report=xml  # your test command

      - name: Test-Guard
        uses: ostico/test-guard@v2
        with:
          coverage-file: coverage.xml
          ai-api-key: ${{ secrets.OPENAI_API_KEY }}
```

> No special GitHub permission is needed for AI analysis — the old `models: read` scope only ever gated GitHub Models and is now inert. What Layer 3 needs is `ai-api-key`. Set `ai-enabled: 'false'` to run Layers 1–2 only.

> Accepting pull requests from forks? Use [Split mode](#split-mode).

### Provider settings at a glance

Every AI input in one place. Copy the column for your provider.

| Setting | OpenAI (default) | Google Gemini | Azure AI Foundry | Groq (free) |
|:--------|:-----------------|:--------------|:-----------------|:------------|
| `ai-base-url` | `https://api.openai.com/v1` | `https://generativelanguage.googleapis.com/v1beta/openai/` | `https://<resource>.services.ai.azure.com/openai/v1` | `https://api.groq.com/openai/v1` |
| `ai-model` | `gpt-4.1-mini` | `gemini-3.1-flash-lite` | your deployment name | `openai/gpt-oss-120b` |
| `ai-api-key` | `OPENAI_API_KEY` | `GEMINI_API_KEY` | Foundry key | `GROQ_API_KEY` |
| `ai-reasoning-effort` | `none` (stripped automatically) | `low` | depends on model | `low` |
| `ai-temperature` | `0.1` | **`1.0`** | `0.1` | `0.1` |
| `ai-max-output-tokens` | `8192` | `8192` | `8192` | `8192` |
| `ai-max-input-tokens` | `8000` | `32000` | `32000` | **`8000`** |
| Strict `json_schema` | yes | yes | yes | gpt-oss only |

Why the non-obvious values:

- **Gemini `ai-temperature: '1.0'`** — Google documents its default as strongly recommended and warns that lowering it causes looping or degraded reasoning. The `0.1` default suits OpenAI-style models and is actively wrong here.
- **Gemini `ai-max-input-tokens: '32000'`** — a 1M-token context window makes the `8000` default needlessly tight, and a shed test diff produces false warnings (see below).
- **Groq stays at `8000`** — its free tier allows only 8K tokens *per minute*, so a larger prompt trips 429s, and Layer 3 has no 429 backoff.
- **OpenAI `ai-reasoning-effort`** — `gpt-4.1` rejects the parameter with a 400; Layer 3 detects that, retries once without it, and remembers the endpoint/model pair.

### Pointing at another provider

`ai-base-url` takes any OpenAI-compatible `/v1` endpoint. Use the model ID *that provider* expects.

| Provider | `ai-base-url` | `ai-model` |
|:---------|:--------------|:-----------|
| OpenAI (default) | `https://api.openai.com/v1` | `gpt-4.1-mini` |
| Azure AI Foundry | `https://<resource>.services.ai.azure.com/openai/v1` | your deployment name |
| OpenRouter | `https://openrouter.ai/api/v1` | `openai/gpt-4.1-mini` |

Migrating from a pre-retirement config? Drop the `openai/` prefix from `ai-model` unless your new provider namespaces by publisher (OpenRouter does; OpenAI and Azure do not).

### Free options for open-source repos

GitHub no longer offers free inference. Copilot Pro remains [free for verified open-source maintainers, students and teachers](https://docs.github.com/en/copilot/how-tos/manage-your-account/getting-free-access-to-copilot-pro-as-a-student-teacher-or-maintainer), but that is an IDE/CLI entitlement — it exposes no OpenAI-compatible endpoint, so this action cannot use it. Azure AI Foundry, the official migration target, needs an Azure subscription and bills per token.

Third-party free tiers do work here:

**Layer 3 requires strict structured output.** It sends `response_format=json_schema` with `strict: true`. A model that does not support strict constrained decoding rejects the request, and because Layer 3 only retries on 413 and only falls back on 403, the batch is abandoned with a `::warning::` and those files defer to Layer 1 + Layer 2 — a working gate with no AI analysis. Check strict support before picking a free model.

| Provider | `ai-base-url` | `ai-model` | Free-tier limits |
|:---------|:--------------|:-----------|:-----------------|
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-3.1-flash-lite` | Per-model quotas are shown in [AI Studio](https://aistudio.google.com/rate-limit); token/min is roomy |
| Groq | `https://api.groq.com/openai/v1` | `openai/gpt-oss-120b` | 30 RPM, 1,000 req/day, **8K tokens/min**, 200K tokens/day |

Notes that decide whether these actually work:

- **On Groq, only `openai/gpt-oss-20b` and `openai/gpt-oss-120b` support `strict: true`.** Other Groq models — including `moonshotai/kimi-k2-instruct-0905` — offer best-effort JSON or tool-use only, and will fail Layer 3's strict call.
- **Groq's 8K tokens/minute free cap is tight for this workload.** Layer 3 budgets up to 8K input tokens per request, so one full-size batch can consume the entire per-minute allowance and the next batch 429s. Layer 3 has no 429 backoff, so a large PR degrades to L1+L2. Fine for small PRs; unreliable for big ones.
- **Model IDs go stale — verify before trusting one.** Gemini 2.5 was shut down ahead of its documented October 2026 date, and a retired ID returns a generic `404 models/<id> is not found for API version v1beta`, which reads like a URL bug. List what your key can actually reach: `curl "https://generativelanguage.googleapis.com/v1beta/models?key=$GEMINI_API_KEY"`.
- **Gemini 3.x cannot disable thinking — and you should not want to.** `minimal` is the floor and only "matches the no-thinking setting for most queries". Published intelligence scores for these models are *reasoning-enabled*: `gemini-3.1-flash-lite` scores 25 on the Artificial Analysis Intelligence Index versus 15 for `gpt-4.1-mini`, the baseline this prompt was tuned on — but that figure does not describe a minimal-thinking run, and Google recommends thinking for code reasoning specifically. Layer 3 is code judgment, so prefer `low` or higher and give it room via `ai-max-output-tokens` rather than flooring the effort.
- **Budget output tokens for the thought trace.** The verdict JSON is a few hundred tokens, but thought tokens count as output and truncated JSON parses as SKIP at confidence 0.0. `ai-max-output-tokens` defaults to `8192`; raise it if you raise `ai-reasoning-effort`. Gemini 3.x permits up to 65,536 output tokens, so the model is not the constraint — free-tier tokens/minute is.
- **Gemini 3.x wants `ai-temperature: '1.0'`.** Google documents its default as strongly recommended and warns that lowering temperature can cause looping or degraded reasoning. The action default of `0.1` suits OpenAI-style models but is actively wrong here.
- **Superseded guidance, kept for context: `gemini-2.5-flash` over `flash-lite`.** Layer 3 is a judgment task — map changed behaviours to test assertions across four dimensions, then calibrate confidence to evidence quality. On Artificial Analysis, Gemini 2.5 Flash without reasoning scores 14 on the Intelligence Index against 15 for `gpt-4.1-mini`, the model this action was tuned on, so it is close to parity. Flash-Lite without reasoning scores 7. The risk with a weaker model is not missed problems — those fail open to L1+L2 — but *confidently wrong* FAILs: `ai-confidence-threshold` only softens a FAIL to a WARNING when the model reports low confidence, and weak models tend to report high confidence regardless. Weaker models also more often omit a file from the response, which discards the whole batch (`_validate_batch_verdicts`). If you do run Flash-Lite, raise `ai-confidence-threshold` to around `0.8`.
- **Thinking is disabled by default.** Layer 3 sends `reasoning_effort: none`, which switches thinking off on Gemini 2.5 models and Groq's gpt-oss. This matters because Layer 3 caps `max_output_tokens` at 2048 and thought tokens count as output, so an unbounded thought trace can truncate the JSON — which parses as SKIP at confidence 0.0. Both `gemini-2.5-flash` and `gemini-2.5-flash-lite` are safe with this default. Raise it via `ai-reasoning-effort` if you want the model to think; note that thinking cannot be disabled at all on `gemini-2.5-pro` or the Gemini 3.x models.
- **Providers that reject the parameter are handled automatically.** OpenAI's `gpt-4.1` family returns a 400 for `reasoning_effort`. Layer 3 detects that specific rejection, retries once without the parameter, and remembers the endpoint/model pair — so the default OpenAI setup costs one extra request per run, not per batch.
- **Free tiers generally train on submitted prompts.** Layer 3 sends source and test diffs. Check the provider's data-use terms before pointing this at a private repository.

---

## Split mode

Use split mode in any repository that accepts pull requests from forks.

The default, `mode: all`, runs everything in one `pull_request` job. That job runs the PR's code (your tests) and also holds a token that writes the comment and the check run, and the AI key. That is fine for a repository that never accepts fork PRs. On a fork PR, GitHub gives that job a read-only token and no secrets, so the comment, the check run and Layer 3 do not work.

Split mode uses two workflows:

1. **Evaluate** runs on `pull_request` with a read-only token and no secrets. It runs your tests, then Layers 0 to 2, and uploads the result as the `test-guard-result` artifact. It posts nothing.
2. **Publish** runs on `workflow_run` when evaluate completes. It has write access, but it never checks out or runs the PR's code. It checks the artifact against the run that produced it and against the pull request as GitHub reports it, runs Layer 3 for trusted users, and posts the comment and the `Test-Guard` check run.

`.github/workflows/test-guard-evaluate.yml`:

```yaml
name: Test-Guard evaluate
on:
  pull_request:
    types: [opened, synchronize]

permissions:
  contents: read
  pull-requests: read

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Run tests with coverage
        run: pytest --cov --cov-report=xml  # your test command

      - name: Test-Guard
        uses: ostico/test-guard@v2
        with:
          mode: evaluate
          coverage-file: coverage.xml
```

`.github/workflows/test-guard-publish.yml`:

```yaml
name: Test-Guard publish
on:
  workflow_run:
    workflows: [Test-Guard evaluate]
    types: [completed]

permissions:
  pull-requests: write
  checks: write
  actions: read
  contents: read

concurrency:
  group: test-guard-publish-${{ github.event.workflow_run.head_repository.full_name }}-${{ github.event.workflow_run.head_branch }}

jobs:
  publish:
    if: github.event.workflow_run.event == 'pull_request'
    runs-on: ubuntu-latest
    steps:
      - name: Test-Guard
        uses: ostico/test-guard@v2
        with:
          mode: publish
          ai-api-key: ${{ secrets.OPENAI_API_KEY }}
          ai-min-role: triage
```

- `workflows:` must match the evaluate workflow's `name:` exactly. If Test-Guard runs in a reusable workflow, name the workflow that calls it.
- Run Test-Guard in one evaluate job per pull request, not in a matrix: the artifact has one fixed name. A re-run replaces it.
- The `concurrency` group keeps two publish runs for one branch from posting at once. `github.event.pull_request` is empty on `workflow_run`, so the group uses the run's head branch.
- Evaluate needs `pull-requests: read` to list the files of a pull request in a private repository. Publish needs `actions: read` to download the artifact.
- Put the Layer 0 to 2 inputs (`coverage-file`, `mutation-report`, `mutation-threshold`) on evaluate and the `ai-*` inputs on publish. Set `coverage-threshold`, `test-patterns`, `exclude-patterns` and `extra-exclude-patterns` on both: Layer 3 reads them too. The artifact carries no configuration on purpose, because a fork PR controls it; publish takes its own from its workflow file on the default branch.
- `github-token` can stay at its default on both. To post under your own bot name, set it on publish; see [Post as your own bot](#post-as-your-own-bot). Publish also downloads the artifact with that token, so give the App **Actions: read** too.
- Make the `Test-Guard` check run the required check in branch protection, not the evaluate job. Evaluate exits 0 whatever the verdict, and 1 when it cannot finish: a bad input, an unwritable result or an unexpected error.
- If a step before Test-Guard fails, for example your tests, evaluate uploads no result, and publish posts a failed `Test-Guard` check run saying so.

### Threat model

- **A fork PR can forge its own evidence.** The evidence comes from running the PR's code (see [Trust boundary](#trust-boundary)), and on a fork PR the evaluate workflow file itself comes from the PR. Review changes to workflows and tests before you approve a fork run. Set the repository option "Require approval for all external contributors": the options for first-time contributors are bypassed by any account with one merged PR.
- **AI spending.** Layer 3 and the AI summary run only when the PR author, the user who pushed and the user who started the run (a re-run) all hold at least `ai-min-role`. Otherwise Layers 0 to 2 decide; with `ai-enabled` on, the comment says why Layer 3 did not run. Set a spend cap on the key at your provider.
- Do not set `ai-min-role: read` in a public repository: every GitHub user can read it, so anyone could spend the key.
- **A forged workflow with the same name.** A fork PR can add a workflow named like evaluate, to trigger publish with an artifact of its own. Publish rejects a result whose repository, commit or pull request does not match the triggering run and the pull request as GitHub reports it, and posts a failed `Test-Guard` check run instead of a comment.
- **Another pull request at the same commit.** A check run belongs to a commit, not to a pull request, so every pull request at the same commit shows the same `Test-Guard` check. A fork can open a pull request at another pull request's head commit and post a check from forged evidence there; approving fork runs is the defence. When a pull request moved past its run, publish posts nothing: only a run for its current head publishes.
- **Default branch only.** `workflow_run` fires only for workflow files on the default branch, so split mode starts working once the publish workflow is merged. Until then, pull requests get no `Test-Guard` check run.

---

## Inputs

| Input | Default | Description |
|:------|:--------|:------------|
| `coverage-file` | _(none)_ | Path(s) to coverage report(s) — Cobertura, Clover, JaCoCo, or LCOV. Comma-separated or multiline for multiple files. Layer 1 skips if omitted. |
| `coverage-threshold` | `80` | Minimum diff-coverage % to auto-pass. Integer, `0`–`100`; other values fail the run. |
| `mutation-report` | _(none)_ | Path(s) or glob(s) of mutation report(s): mutation testing report schema JSON (StrykerJS, Stryker.NET, Stryker4s, Mull, Muter, butcher, lmut), Infection JSON, PIT `mutations.xml` or a mutmut `mutants` directory. Comma-separated or multiline. Layer 0 runs only when set. See [Mutation evidence (Layer 0)](#mutation-evidence-layer-0). |
| `mutation-threshold` | `80` | Minimum covered MSI % on the changed lines. Integer, `0`–`100`; other values fail the run. A PR below it fails. |
| `mutation-paths` | _(empty)_ | Globs of the files the mutation engine mutates, comma-separated or multiline, for example `src/**/*.php` (`**/` also matches no directory). Relative to the repository root and case-sensitive: write `src/**`, not `src/` or `./src`. When set, a missing `mutation-report` is SKIP if the PR adds no line under them, instead of FAIL. They must cover every file the engine mutates. |
| `test-patterns` | `auto` | Source-to-test mapping. `auto` auto-detects 19 languages, or pass a JSON object to add/override patterns — see [Custom test patterns](#custom-test-patterns). |
| `exclude-patterns` | _(see below)_ | Comma-separated glob patterns to skip (`**/` also matches no directory). Setting this **replaces** the default list. See [Excluding files](#excluding-files). |
| `extra-exclude-patterns` | _(empty)_ | Comma-separated glob patterns to exclude **in addition** to `exclude-patterns` (unioned, deduped). Add repo-specific excludes here without re-listing the defaults. |
| `ai-enabled` | `true` | Enable Layer 3 AI analysis. Truthy values: `true`, `1`, `yes` (case-insensitive); anything else disables it. |
| `ai-model` | `gpt-4.1-mini` | Model ID, exactly as `ai-base-url` expects it. |
| `ai-base-url` | `https://api.openai.com/v1` | OpenAI-compatible inference endpoint. |
| `ai-api-key` | _(empty)_ | API key for `ai-base-url`; pass it as a secret. Layer 3 is skipped when empty. |
| `ai-reasoning-effort` | `none` | Thinking budget for reasoning models: `none`, `minimal`, `low`, `medium`, `high`. Empty omits the parameter. Gemini 3.x has no `none` — use `minimal` or above. |
| `ai-temperature` | `0.1` | Sampling temperature. Gemini 3.x wants `1.0`; lowering it there causes looping per Google's docs. |
| `ai-max-output-tokens` | `8192` | Output cap per request. Raise alongside `ai-reasoning-effort`. |
| `ai-max-input-tokens` | `8000` | Prompt budget: drives batching and how much diff evidence survives. Raise on large-context providers. |
| `ai-confidence-threshold` | `0.7` | AI FAIL verdicts below this confidence become WARNING. Float, `0.0`–`1.0`; other values fail the run. |
| `mode` | `all` | `all`, `evaluate` or `publish`. `all` runs every layer in one job; the other two split it for fork PRs. See [Split mode](#split-mode). |
| `ai-min-role` | `triage` | In `publish` mode, the lowest repository role (`read`, `triage`, `write`, `maintain`, `admin`) that the PR author, the user who pushed and the user who started the run all need for Layer 3. Not `read` in a public repository. |
| `github-token` | `github.token` | Token for the GitHub API (PR data, comment, check run). Pass a GitHub App token to post under your own bot name; see [Post as your own bot](#post-as-your-own-bot). |

**Default exclude patterns:**

```text
*.json, *.yml, *.yaml, *.md, *.txt, *.lock, *.toml, *.cfg, *.ini, *.sql,
migrations/**, docs/**,
*.config.js, *.config.ts, *.config.mjs, *.config.cjs, Gruntfile.js, Gulpfile.js,
gruntfile.js, gulpfile.js, *.conf.js, *.d.ts,
.eslintrc.*, .prettierrc.*, .babelrc.*, .mocharc.*, .stylelintrc.*, .lintstagedrc.*,
conftest.py, setup.py, manage.py, noxfile.py, fabfile.py,
build.rs
```

### Excluding files

Two independent knobs:

- **`extra-exclude-patterns`** (usually what you want) — unioned **on top of** the defaults, so you add your own without re-listing anything. Deduped against the base.
  ```yaml
  extra-exclude-patterns: 'benchmarks/**,fixtures/**'
  ```
- **`exclude-patterns`** — a full **override** of the default list. Reach for this only when you need to *un-exclude* a default (e.g. analyze a `*.config.js` that's actually real source); you then own the whole list.

The two compose: the final exclude set is `exclude-patterns ∪ extra-exclude-patterns`. Files matched by either are dropped before any layer runs, so they never affect the verdict.

> The defaults stay deliberately conservative — a test-adequacy gate should never *silently* skip a whole tree of code for you. Repo-specific skips (benchmark harnesses, fixture generators) belong in `extra-exclude-patterns`, not in the shipped defaults.

**Keep `exclude-patterns` in sync with your coverage tool's own exclusions.** These are two independent lists. A changed source file that your coverage tool excludes (e.g. via `.coveragerc`, Jest `coveragePathIgnorePatterns`) is absent from the coverage report, but if Test-Guard still considers it a source file, Layer 1 fails it with **"not in coverage report."** To avoid this, add the same file to `exclude-patterns` so Test-Guard skips it too. Files with non-source extensions (`.json`, `.md`, `.yml`, `.ini`, …) are ignored automatically and need no entry. Files the PR deletes need no entry either: Layers 1 and 2 ignore them, and Layer 3 skips them.

**You do *not* need an exclude for declaration-only changes.** diff-cover reports coverage for changed **executable** lines, so a file whose diff touches only type declarations, interface members, or doc comments never shows up in its output — even at 100% coverage. Test-Guard resolves that ambiguity by reading the coverage report directly (Clover, Cobertura, JaCoCo, LCOV):

| Situation | Verdict |
|:----------|:--------|
| File **is** in the coverage report, absent from diff-cover's output | ✅ pass — *"in coverage report, but no executable lines changed"* |
| File is **not** in the coverage report at all | ❌ fail — *"not in coverage report"* (a real instrumentation gap) |

So a PR that only adds fields to a TypeScript `interface` passes without weakening the gate: add real logic to that same file later and its executable lines are measured and gated as usual.

For Clover reports, diff-cover matches paths exactly. If the report mentions a changed file only under a longer or shorter path (a second container root, or a path relative to a subdirectory), the file still passes as above, but Test-Guard emits a `::warning::Coverage path mismatch` annotation: its changed lines were not actually measured.

### Custom test patterns

`test-patterns` defaults to `auto`, which uses the built-in mappings for 19 languages. To teach Test-Guard a project-specific test layout, pass a **JSON object**. Each entry maps an arbitrary id to a `src_pattern` (glob identifying a source file) and a `test_template` (glob for the expected test, with a `{name}` placeholder for the source file's stem):

```yaml
- uses: ostico/test-guard@v2
  with:
    test-patterns: |
      {
        "components": {"src_pattern": "src/**/*.tsx", "test_template": "src/**/__tests__/{name}.test.tsx"},
        "services":   {"src_pattern": "app/**/*.rb",  "test_template": "spec/**/{name}_spec.rb"}
      }
```

How it resolves — for a changed file `src/ui/Button.tsx`, the `components` entry expands `{name}` to `Button` and looks for any repo file matching `src/**/__tests__/Button.test.tsx`:

- test file exists **and** changed in this PR → **PASS**
- test file exists but **not** changed in this PR → **WARNING**
- no matching test file → **FAIL**

Rules:

- Custom entries are **merged on top of** the built-in defaults — you keep auto-detection for every other language. Reusing a default id (e.g. `python`) overrides just that entry.
- `test_template` **must** contain the `{name}` placeholder, and both fields must be strings — otherwise the run fails with a configuration error.
- Globs use `fnmatch` semantics, case-sensitive (`*` matches path separators too), with one addition: a whole-segment `**/` also matches no directory, so `src/**/*.php` matches `src/Foo.php` and `tests/**/{name}Test.php` finds `tests/FooTest.php`. `exclude-patterns`, `extra-exclude-patterns` and `mutation-paths` match the same way.

**Variant and multiple test files.** Put a `*` next to `{name}` to match qualifier-suffixed test names, and note that a source can bind to **several** test files at once (unit + integration + e2e) — all matched tests are reviewed together:

```yaml
test-patterns: |
  {
    "php": {"src_pattern": "lib/**/*.php", "test_template": "tests/**/{name}*Test.php"}
  }
```

For `GetSearchController.php` this matches **both** `GetSearchControllerTest.php` and `GetSearchControllerReplaceUndoIntegrationTest.php`. This is how you cover non-standard names (e.g. `…UnitTest`, `…IntegrationTest`, `…RealSqlTest`) that the exact-match defaults miss — either widen the template with `*`, or add a precise entry per convention. Names that encode no source at all (Rust `#[cfg(test)]`, feature-named suites) can't be matched by any template; those stay unmatched and are size-bounded automatically.

---

## Mutation evidence (Layer 0)

Coverage proves that a changed line ran, not that a test checks it: a test that calls new code and asserts nothing still reaches 100% diff coverage. A mutation engine changes the code (a `>` becomes `>=`, a `+ 1` disappears) and runs the tests again. If some test fails, the mutant is **killed**; if every test still passes, it **survived**, and it marks a line that runs but that no test checks. Layer 0 reads the report of that run and judges the PR on its changed lines.

Test-Guard does not run the engine. Your workflow runs it, like it runs your tests for coverage, and passes the report to `mutation-report`. How you run it is up to you; the helper scripts below are optional.

### Set up

Layer 0 needs one thing: the report of a mutation run on the PR. If you already run a mutation engine, or prefer to set it up your own way, keep doing that and give Test-Guard the report:

1. Run your engine in the workflow so that it writes a report in a format of the [Engines](#engines) table.
2. Set `mutation-report` to the path of that report.
3. Set `mutation-paths` to the files the engine mutates.

```yaml
- run: npx stryker run --reporters json
- uses: ostico/test-guard@v2
  if: ${{ !cancelled() }}
  with:
    mutation-report: reports/mutation/mutation.json
    mutation-paths: 'src/**/*.js'
```

Two things are then yours to handle:

- **A run that writes no report.** Some engines write nothing when the PR leaves them nothing to mutate, and a missing report is a FAIL unless `mutation-paths` shows that the PR adds no line under them. See [Verdict](#verdict) and [Always produce the report](#always-produce-the-report).
- **Speed.** A run on the whole project gives the same verdict as a run on the diff (see [What counts](#what-counts)), but it takes longer on a large repository. Infection (`--git-diff-lines`) and StrykerJS (`--mutate file:start-end`) can mutate the changed lines only.

The engine runs the PR's tests, so read [The workflow](#the-workflow) for where to run it, whichever way you produce the report.

#### Helper scripts (optional)

If you would rather not write the diff run yourself, three scripts in [`scripts/mutation/`](scripts/mutation/) do it for PHP, Python and JavaScript or TypeScript. Each runs its engine on what a PR adds and leaves the report where Test-Guard reads it. Each one deletes the old report first, so a committed or stale file never stands in for the run. When the PR adds no line the engine would mutate, the script prints one line and exits 0 without a report; set `mutation-paths`, and Layer 0 reads that as SKIP.

| Language | Script | It runs | Engine needed | `mutation-report` | `mutation-paths` |
|---|---|---|---|---|---|
| PHP | `infection.sh` | Infection with `--git-diff-lines` on the added lines | none: it downloads the Infection PHAR of a pinned release and checks its SHA-256, or set `INFECTION_BIN` | `infection.json` | `src/**/*.php` |
| Python | `mutmut.sh` | mutmut on the `.py` files the PR adds lines to | mutmut 3.9 or later and `python3` on `PATH` | `mutants` | `src/**/*.py` |
| JavaScript, TypeScript | `stryker.sh` | StrykerJS on the added lines, one mutation range per hunk | the `@stryker-mutator/core` dev dependency (`node_modules/.bin/stryker`), or set `STRYKER_BIN` | `reports/mutation/mutation.json` | `src/**/*.js`, `src/**/*.ts` (one per extension you use) |

All three read the same settings from the environment, and pass their arguments to the engine unchanged:

- `MUTATION_BASE`: the commit or ref the PR starts from. Default: `origin/$GITHUB_BASE_REF`. In a workflow, `${{ github.event.pull_request.base.sha }}` needs no fetch of the base branch beyond `fetch-depth: 0`.
- `MUTATION_SOURCE`: the source directories, separated by spaces. Default: `src`. `mutation-paths` must cover every file the engine mutates under them: when the engine fails and writes no report, a changed file the globs miss reads as SKIP instead of FAIL.
- `MUTATION_REPORT`: the report path, when your engine configuration changes it.

Each script's header lists its own extra settings (`INFECTION_BIN`, `MUTMUT_MAX_CHILDREN`, `STRYKER_REPORTERS`, ...). The scripts need bash 3.2 or later and git 2.31 or later, so they also run on macOS: run one locally with `MUTATION_BASE` set by hand, for example `MUTATION_BASE=origin/main bash infection.sh`.

**1. Get the script**, in one of two ways:

- **Download it on each run.** A `curl` line saves the script to a file and runs that file; nothing is piped to a shell. The URL names a fixed commit, so the script cannot change under you. To upgrade, change the commit by hand to the one a newer release names. Take the line for your engine:

  ```bash
  curl -fsSL -o "$RUNNER_TEMP/infection.sh" \
    https://raw.githubusercontent.com/Ostico/test-guard/40f4031dcc4ea6ee8063dd806689716d593509cc/scripts/mutation/infection.sh
  curl -fsSL -o "$RUNNER_TEMP/mutmut.sh" \
    https://raw.githubusercontent.com/Ostico/test-guard/40f4031dcc4ea6ee8063dd806689716d593509cc/scripts/mutation/mutmut.sh
  curl -fsSL -o "$RUNNER_TEMP/stryker.sh" \
    https://raw.githubusercontent.com/Ostico/test-guard/40f4031dcc4ea6ee8063dd806689716d593509cc/scripts/mutation/stryker.sh
  ```

- **Copy it into your repository.** Run the same `curl` once on your machine, saving to a path in your repository such as `scripts/infection.sh`, then `git add` it. Use this when your tests run inside a container, or when CI must download nothing. The second line of each script names its version, which the release notes mention when it changes.

**2. Configure the engine** as you would without the script:

- **PHP:** `infection.json5` with `"logs": {"json": "infection.json"}` and your source directories, and a coverage driver (Xdebug or PCOV) for PHPUnit. The script adds `--git-diff-lines`, `--git-diff-base` and `--only-covering-test-cases`, and `--logger-json` with the `MUTATION_REPORT` path, which replaces `logs.json` for that run. Infection exits 0 without a log when its filter leaves nothing to mutate: every changed file is in `excludes`, or no test runs a changed line. The script then writes an empty report and says so in the job log, so Layer 0 reads SKIP instead of a missing report. It stops before Infection runs when you pass `--logger-json` with another path, or a `--log-verbosity` other than `all` or `default`.
- **Python:** a `[tool.mutmut]` table in `pyproject.toml`. The script sets `only_mutate` for the run to the changed files and puts `pyproject.toml` back as it was when it exits.
- **JavaScript, TypeScript:** `stryker.config.json` (or `.mjs`) with your test runner and its plugin installed. The script passes `--mutate` and `--reporters json,clear-text`, which replace those keys of the configuration file: exclusions in its `mutate` key, such as `!src/**/*.module.ts`, no longer apply, so use a `// Stryker disable` comment instead. If you set `jsonReporter.fileName`, set `MUTATION_REPORT` to the same path.

#### The workflow

The engine runs the PR's tests, which is code the PR controls: run it in a job that holds no secret and only a read token, and pass the report on as an artifact. The example uses `infection.sh`; with your own setup, put your engine's command in the `Mutation tests` step. When the run writes no report there is no artifact and the download fails; Test-Guard then reads the missing report with `mutation-paths`. The `test-guard` job checks the PR out again, so it deletes the report path before the download: a report the PR commits never stands in for the artifact. It runs even when the engine fails, so a failed run on lines under `mutation-paths` reads as FAIL instead of a skipped job. The upload runs then too, so a report the engine wrote before it failed (on its own threshold, such as Infection's `minCoveredMsi`) still reaches Test-Guard, which lists the survivors. Run this on `pull_request`, never on `pull_request_target`: that trigger runs the PR's code with a write token and your secrets. For fork PRs, use [Split mode](#split-mode).

```yaml
on:
  pull_request:

jobs:
  mutation:
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
          persist-credentials: false
      - uses: shivammathur/setup-php@v2
        with:
          php-version: '8.3'
          coverage: pcov
      - run: composer install --no-progress
      - name: Mutation tests
        env:
          MUTATION_BASE: ${{ github.event.pull_request.base.sha }}
          MUTATION_SOURCE: src
        run: |
          curl -fsSL -o "$RUNNER_TEMP/infection.sh" \
            https://raw.githubusercontent.com/Ostico/test-guard/40f4031dcc4ea6ee8063dd806689716d593509cc/scripts/mutation/infection.sh
          bash "$RUNNER_TEMP/infection.sh"
      - uses: actions/upload-artifact@v4
        if: ${{ !cancelled() }}
        with:
          name: mutation-report
          path: infection.json
          if-no-files-found: ignore

  test-guard:
    needs: mutation
    if: ${{ !cancelled() }}
    runs-on: ubuntu-latest
    permissions:
      contents: read
      pull-requests: write
      checks: write
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - run: rm -rf infection.json
      - uses: actions/download-artifact@v4
        continue-on-error: true
        with:
          name: mutation-report
      - uses: ostico/test-guard@v2
        with:
          mutation-report: infection.json
          mutation-paths: 'src/**/*.php'
```

`upload-artifact` stores a single file or a single directory without the folders above it, so give the download a `path` that puts the report back where it was: for mutmut, upload `mutants`, run `rm -rf mutants` before the download, download it with `path: mutants` and set `mutation-report: mutants`; for StrykerJS, upload `reports/mutation/mutation.json`, run `rm -rf reports/mutation/mutation.json` before the download and download it with `path: reports/mutation`.

`mutation-paths` is one list for every report. With two engines in one repository (PHP and JavaScript, say), list the files of both; then a PR that adds PHP lines but no JavaScript line leaves the StrykerJS report missing while lines under the paths changed, and that fails. For that case, write an empty report for the engine that had nothing to do, as [Always produce the report](#always-produce-the-report) shows.

### Engines

| Language | Engine | How to write the report | Default path | Maturity |
|---|---|---|---|---|
| JavaScript, TypeScript | [StrykerJS](https://stryker-mutator.io/) 10.1 | `--reporters json` | `reports/mutation/mutation.json` | stable |
| Java | [PIT](https://pitest.org/) 1.30 | `outputFormats` must include `XML` | `target/pit-reports/mutations.xml` (one per module) | stable |
| C# | [Stryker.NET](https://stryker-mutator.io/docs/stryker-net/introduction/) 5.2 | `-r json` | `<output>/reports/mutation-report.json` | stable |
| Scala | [Stryker4s](https://stryker-mutator.io/docs/stryker4s/getting-started/) 1.1 | `reporters: ["json"]` | `target/stryker4s-report/<timestamp>/report.json` | stable |
| C, C++ | [Mull](https://github.com/mull-project/mull) 0.39 | `--reporters=Elements` | `<report-dir>/<report-name>.json` | stable |
| PHP | [Infection](https://infection.github.io/) 0.35 | `"logs": {"json": "infection.json"}` in `infection.json5` | the path you set | stable |
| Swift | [Muter](https://github.com/muter-mutation-testing/muter) (master) | `--format stryker --output <file>` | the path you set | experimental |
| Dart | [butcher](https://pub.dev/packages/butcher) 0.3 (also mutate4dart, dart_mutant) | its Stryker JSON output | `mutation-report.json` | experimental |
| Lua | [lmut](https://github.com/lua-mutation-test/lua-mutation-test) 0.0.7 | `--report-format stryker --report-output <file>` | the path you set | experimental |
| Python | [mutmut](https://github.com/boxed/mutmut) 3.9 or later | `mutmut run` writes them | `mutants/` (point `mutation-report` at it) | experimental (tested with 3.10.0) |

Every engine but Infection, PIT and mutmut writes the open [mutation testing report schema](https://github.com/stryker-mutator/mutation-testing-elements) (versions 1 and 2), which is read as is; Infection's JSON log, PIT's `mutations.xml` and mutmut's `.meta` files have adapters. The format is detected automatically.

- **Mull:** never pass a report made with `--dry-run`: it marks every mutant Killed.
- **Muter:** the `stryker` format exists only on master after release 17, and Muter needs macOS.
- **lmut and mutate4dart** do not route tests by coverage: lmut shows untested lines as Survived, and mutate4dart writes no mutant for them.
- **PIT** writes one `mutations.xml` per module: a glob such as `**/target/pit-reports/mutations.xml` reads them all. PIT names a class, not a path. Each mutant goes on the changed file whose path ends with the class's package path. Failing that, it goes on the only changed file with that file name, unless that file is under a Java source root (`src/<set>/java/`), where the path is the package. When several changed files fit, or two classes fit one file, a `::warning::` names them and those mutants are not judged. Two modules with a class of the same package and name both land on the changed file: their mutants on one line count as one, killed if either module killed it. An HTML report (`index.html`) fails with a message to add `XML`.
- **mutmut** 3.9.0 or later writes one `.meta` file per source file under `mutants/`. Point `mutation-report` at the `mutants` directory, or at a glob of `.meta` files: either is one report. The source path is read from where the `.meta` sits under `mutants/`, so an uploaded artifact must keep that directory; a folder above it, such as the one `download-artifact` creates for each of several artifacts, is fine. If you set `mutants_dir` in `[tool.mutmut]`, point `mutation-report` at that directory, not at a glob. Only `<file>.py.meta` files are read from a directory. mutmut writes no diff, so the report shows `mutmut show <key>` for each survivor.
- **Infection** with `--log-verbosity=none` writes no JSON log, so the missing-report FAIL applies. `infection.sh` refuses it.
- A status outside the schema (an old `BuildError` or `Skipped`) is not counted; a `::warning::` in the job log names it.

These engines are on the roadmap and not read yet:

| Language | Engine | Its report |
|---|---|---|
| Kotlin | PIT with the Arcmutate Kotlin plugin (paid, free for open source) | `mutations.xml` |
| Go | Gremlins 0.7 | JSON (`-o FILE`) |
| Elixir | muex 0.13 | JSON (`--format json --output`) |
| Rust | cargo-mutants 27.1 | `mutants.out/outcomes.json` |
| Ruby | mutant 0.17 | `.mutant/results/<uuid>.json.gz` (lossy) |

Container paths such as `/var/www/app/lib/Foo.php` are mapped to repository paths the same way as coverage reports. When a schema report gives an absolute `projectRoot` (StrykerJS, Stryker.NET, Stryker4s, Muter, lmut), its relative paths are read from there, so a report written inside a monorepo package still matches. A relative `projectRoot` is ignored (lmut writes the path given on its command line: pass an absolute one), and other relative paths must be relative to the repository root.

### What counts

- Only mutants that start on a line the PR adds or changes. Running the engine on the diff only (Infection `--git-diff-lines`) or on the whole project gives the same verdict; the diff run is just faster.
- The changed lines come from `git diff origin/<base>...HEAD` on the checkout, as for Layer 1. Run the engine on the commit Test-Guard checks out. On `pull_request`, `actions/checkout` checks out the merge commit, so a workflow that runs both in one job already does. Check out with `fetch-depth: 0`, so the base branch is there. When git cannot diff, a `::warning::` says why and Layer 0 uses GitHub's patches instead. Those number lines as the PR head and are empty for very large files.
- **Covered MSI** = (killed + timed out) / (killed + timed out + survived). A mutant killed by static analysis counts as killed.
- Not counted: mutants no test covers (Layer 1 judges those lines), compile and runtime errors, ignored and pending mutants.
- Several reports of one engine on the same file (a unit run and an integration run) count each mutant once, with its best result: killed in any report means killed. Two mutants are the same when file, line, mutator and the exact change match; identical mutants inside one report stay apart.
- This follows the schema's definition, not Infection's own `coveredCodeMsi`, which also counts `errored` and `syntaxErrors` mutants as detected. When your run has such mutants, the two numbers differ.

### Verdict

The threshold applies to the PR as a whole (all changed files together). Results per file only produce the WARNING.

| Situation | Layer 0 verdict | Pipeline |
|:----------|:----------------|:---------|
| PR covered MSI below `mutation-threshold` | FAIL | stops; Layer 0 decides alone |
| PR at or above the threshold, some file below it | WARNING | continues |
| PR and every file at or above the threshold | PASS | continues |
| No counted mutant on the changed lines | SKIP | continues |
| Configured report missing, `mutation-paths` set, and the PR adds no line under them | that report is left out; SKIP when no report is left | continues |
| Configured report missing in any other case, or unreadable | FAIL, the reason names the problem | stops |
| Valid report with no mutants | SKIP | continues |

A report that matches none of the changed files prints a `::warning::` in the job log and is named in the SKIP reason, so a path problem is never silent. So is a changed file that has mutants but no diff (a binary file, a pure rename, or a file too large for GitHub's patch when Layer 0 falls back to it): Layer 0 cannot judge it, and the job log says so.

On a FAIL or WARNING the report lists, for each file below the threshold, every survived mutant as `path:line` with its mutator and diff (see [Example Output](#example-output)). The PR comment keeps that list within a size budget and ends it with "... and N more survived mutants"; the job log lists them all. The list gets only the room the rest of the comment leaves, so the tables of the other deciding layers are never cut.

### Always produce the report

With `mutation-paths` set, a missing report is left out when the PR adds no line under it (see [Verdict](#verdict)). The [helper scripts](#helper-scripts-optional) rely on this, and so can a workflow that skips the engine on some PRs, for example with a `paths` filter.

When `mutation-paths` cannot say it (one list covers two engines, see [The workflow](#the-workflow)), write an empty valid report when the script exits 0 without one:

```bash
bash "$RUNNER_TEMP/stryker.sh"
if [ ! -f reports/mutation/mutation.json ]; then
  mkdir -p reports/mutation
  echo '{"schemaVersion": "2", "thresholds": {"high": 80, "low": 60}, "files": {}}' \
    > reports/mutation/mutation.json
fi
```

Layer 0 then returns SKIP for that report. Write it only after the script succeeds: GitHub runs a `run` step with `bash -e`, so a failed engine stops the step before the empty report exists, and the missing report reads as FAIL.

### Trust boundary

The report is evidence your own workflow produces, from code the PR controls: Test-Guard checks what the report says, not how it was made. A PR can commit a forged report or turn mutants off with engine annotations. Layers 1 and 3 still judge such a PR, but Layer 0 then proves nothing. To keep the evidence honest:

- Point `mutation-report` at the exact file the engine writes, not a broad glob such as `**/*.json`.
- Delete any existing report before the engine runs, so a committed file can never stand in for the run. The [helper scripts](#helper-scripts-optional) do.
- Review changes to the engine's configuration and ignore annotations like any other code.

### Equivalent mutants

Some mutants cannot be killed because they do not change behavior. Exclude them in the engine, where the reason stays visible in review:

- Infection: an `@infection-ignore-all` annotation, or `ignoreSourceCodeByRegex` in `infection.json5`.
- Stryker: a `// Stryker disable` comment.

### Example

In one job, for a repository whose PRs come only from people with write access (see [The workflow](#the-workflow) for the two-job form that keeps secrets away from the PR's tests):

```yaml
- name: Mutation tests
  env:
    MUTATION_BASE: ${{ github.event.pull_request.base.sha }}
  run: |
    curl -fsSL -o "$RUNNER_TEMP/infection.sh" \
      https://raw.githubusercontent.com/Ostico/test-guard/40f4031dcc4ea6ee8063dd806689716d593509cc/scripts/mutation/infection.sh
    bash "$RUNNER_TEMP/infection.sh"

- uses: ostico/test-guard@v2
  if: ${{ !cancelled() }}
  with:
    coverage-file: coverage.xml
    mutation-report: infection.json
    mutation-paths: 'src/**/*.php'
    mutation-threshold: '80'
```

---

## AI Provider Setup

Layer 3 calls an OpenAI-compatible inference endpoint over the `openai` Python SDK. It previously used GitHub Models, which GitHub retired on 30 July 2026; there is no `GITHUB_TOKEN`-authenticated replacement, so you now supply a provider key.

### Requirements

1. **`ai-api-key`** set to a provider key, passed as a repository or organization secret.
2. **`ai-base-url`** matching that provider (defaults to OpenAI). Azure AI Foundry is GitHub's own recommended destination for retired GitHub Models workloads.
3. **`ai-model`** using the ID that provider expects — see the provider table in Quick Start.

Batching still targets ~8K input tokens per request, which keeps per-run cost low on metered providers.

> Requests are billed by whichever provider you configure, not by GitHub. GitHub AI Credits apply to Copilot, and Copilot exposes no OpenAI-compatible endpoint this action can call.

### Troubleshooting

| Symptom | Cause | Fix |
|:--------|:------|:----|
| 410 `github_models_retirement_brownout` | Config still points at `models.github.ai` | Set `ai-base-url` + `ai-api-key`; that service was retired 30 Jul 2026 |
| Layer 3 skipped with an `ai-api-key` warning | No provider key configured | Set `ai-api-key` to a secret, or `ai-enabled: 'false'` to silence it |
| 401 / 403 "Incorrect API key" | Key does not match `ai-base-url`, or `GITHUB_TOKEN` was passed | Use a key issued by that provider |
| 404 "model does not exist" | Model ID carries the wrong prefix | OpenAI/Azure: `gpt-4.1-mini`. OpenRouter: `openai/gpt-4.1-mini` |
| 413 "Request body too large" | Diff exceeds model token limit | Automatic — smart batching handles this |
| Intermittent 429 errors | Rate limit exceeded | Reduce PR size or use `ai-enabled: 'false'` for low-priority PRs |

---

## AI Architecture

Layer 3 budgets each request to **8K input tokens**. A naive implementation hits that wall constantly on real PRs — Test-Guard avoids it with three layers working together: **compaction** (shrink each diff without losing signal), **batching** (group files so a call never exceeds the cap), and **matching** (only attach the test diffs that actually belong to this batch).

```mermaid
flowchart LR
    subgraph Per file
        A[Raw diff] --> B["Compact<br/>(unidiff: shed context lines,<br/>redact injection attempts)"]
        B --> C{Still too big?}
        C -->|yes| D["Priority truncate<br/>(keep signature/branch hunks<br/>+ highest-change hunks first)"]
        C -->|no| E[Compacted diff]
        D --> E
    end
    E --> F["Batch assembly<br/>(_batch_files: greedy pack by token cost)"]
    F --> G["Batch-scoped test filter<br/>(a matched test rides only<br/>its own source's batch)"]
    G --> H{"Assembled prompt<br/>&gt; token budget?"}
    H -->|yes| I["Hard ceiling<br/>(shed lowest-value test diffs,<br/>candidates before matches, largest first)"]
    H -->|no| J["Evidence banner<br/>(states what was omitted)"]
    I --> J
    J --> K["Call the model<br/>(≤ 8K tokens, guaranteed)"]

    style K fill:#0969da,color:#fff,stroke:#054594
```

### Diff Compaction

Every diff is compacted before it ever reaches a prompt (`src/layer3_ai.py`):

- **Context ladder:** context lines (unchanged code around a change) are the first thing dropped — 3 lines → 1 → 0 — before any *changed* line is touched. Changed lines are the actual signal; context is filler.
- **Priority truncation:** when hunks still don't fit, they aren't dropped in file order — hunks introducing a signature, branch, or the most changed lines are kept first; boilerplate goes first.
- **Test diffs get more room:** test files get a 1.6× larger character budget than source files, because judging test adequacy is the whole point of Layer 3.
- **Evidence-Completeness banner:** if anything was dropped, the prompt says so explicitly (`## ⚠️ Evidence Completeness` — N of M hunks shown, % of test hunks omitted) and tells the model to treat omitted code as unknown rather than assume it's fine.

Reproducible before/after numbers — including a real 29-file PR, both a raw-token axis and a signal-retention axis (to catch a "shrink" that just deletes everything) — live in [`benchmarks/`](benchmarks/README.md).

### Smart Batching

When a PR touches many files or has large diffs, Test-Guard splits work into batches that fit within a **hard-guaranteed** per-call token budget (~6.1K user-prompt tokens, real GPT tokens via `tiktoken` when installed).

- **Per-file cost:** compacted source diff + its matched test diffs + per-entry overhead.
- **Greedy packing:** files are packed into the current batch until adding the next file would exceed the budget, then a new batch starts.
- **Batch-scoped test matching:** a test file matched to a source (Layer 2) travels **only** with that source's own batch — it no longer rides every batch in the PR. Only genuinely unmatched tests (name doesn't correlate to any source) remain "candidates" attached everywhere, and even those are size-bounded.
- **Multi-test-per-source:** one source can match *several* test files at once — e.g. `FooTest` + `FooIntegrationTest` — all of them travel with that source's batch. Configure qualifier-tolerant patterns for this via [custom test patterns](#custom-test-patterns) if your defaults don't already cover it.
- **Hard ceiling (final guarantee):** after assembly, if a batch prompt still exceeds the token budget, the lowest-value test diffs are shed one at a time (unmatched candidates before matched tests, largest first) until it fits. This is the backstop that makes the 8K limit unbreakable regardless of language or naming convention.
- **Oversized single files:** a file that exceeds the budget alone gets its own batch — the retry path handles it with tighter diff truncation.

### Model Fallback Chain

When using the default model (`openai/gpt-4.1-mini`), Test-Guard automatically falls back to smaller models if the current model becomes unavailable:

```
openai/gpt-4.1-mini → openai/gpt-4.1-nano
```

- **403 (model forbidden):** Escalates to the next model in the chain. If all models are exhausted, remaining files get SKIP verdicts.
- **413 (request too large):** Retries the same model with tighter diff truncation (3K chars max). If still too large, reports the error for that batch.
- **Custom model:** When you set `ai-model` to a non-default value, no fallback chain is used — only your specified model is tried.

---

## Reporting

Test-Guard reports results in three places:

1. **PR Comment:** one comment per PR, updated in place on every run. Under a **Test-Guard** title it shows the verdict, the commit it judged, and only the layers that decided it, with their failing and warning files; a PASS is one line. A footer links the full report in the job log.
2. **Check Run:** a **Test-Guard** check in the PR's checks tab, with the verdict report of the comment (no title or footer). It can be set as a required status check to block merges.
3. **Job log:** the full report, every layer and every file, folded under the group **Test-Guard full report**.

How the comment is kept up to date:

- Each run edits the existing Test-Guard comment instead of posting a new one.
- An older run never replaces a newer verdict: if a slow run for an earlier commit finishes after the run for a later one, it leaves the comment alone and says so in the log.
- Re-running the run of a commit the PR has moved past judges nothing and posts nothing, no comment and no check run; its log names the newest commit, and only a run for that commit can report. To refresh the verdict, re-run the run of the newest commit. In [Split mode](#split-mode) the evaluate run uploads a result that judges nothing, and publish skips it.
- A force push that rewrites history starts a new comment; the old one stays as a record of the commits it judged. A force push that only drops commits from the top updates the existing comment.
- Comments posted by Test-Guard versions before this behavior are not reused: the first run after upgrading posts a new comment.
- Every Test-Guard job in a PR shares the one comment (and the one **Test-Guard** check run), so run Test-Guard once per PR, not once per matrix job or package.
- Two runs finishing at the same moment can still both post. Add a `concurrency` group keyed on the PR to your workflow to avoid it:

```yaml
concurrency:
  group: test-guard-${{ github.event.pull_request.number }}
  # A new push cancels the run in progress; a re-run waits for it instead.
  cancel-in-progress: ${{ github.run_attempt == '1' }}
```

A plain `cancel-in-progress: true` also lets a re-run cancel: re-running an older commit's run would cancel the newest commit's run still in progress, and the re-run then posts nothing. Re-run the newest commit's run to recover.

### Post as your own bot

With the default token, the comment and the check run come from **github-actions**. To post them as your own bot, with its name and avatar, create a GitHub App and pass its token:

1. Create a GitHub App (Settings, Developer settings, GitHub Apps), for example named `Test-Guard CI`. Give it these repository permissions: **Checks: write**, **Pull requests: write**, **Contents: read**, and **Actions: read** for [Split mode](#split-mode). No webhook is needed.
2. Generate a private key for the app and install the app on your repository.
3. Store the app's Client ID as the variable `TEST_GUARD_CLIENT_ID` and the private key as the secret `TEST_GUARD_PRIVATE_KEY`. The Client ID starts with `Iv` and is on the app's **General** page; it is not the numeric App ID. With the [GitHub CLI](https://cli.github.com/), as a repository admin:

   ```bash
   gh variable set TEST_GUARD_CLIENT_ID -R OWNER/REPO --body "Iv23liXXXXXXXXXXXXXX"
   # Read the key from the file, so it stays out of your shell history.
   gh secret set TEST_GUARD_PRIVATE_KEY -R OWNER/REPO < path/to/app.private-key.pem
   ```

   Then delete the downloaded `.pem`, or move it to a password manager. GitHub does not show it again; you can generate a new one at any time.
4. Mint a token in the workflow and pass it to Test-Guard:

```yaml
- uses: actions/create-github-app-token@v3
  id: app-token
  # Pull requests from forks and from Dependabot cannot read secrets, so this step
  # fails there; Test-Guard then falls back to the default token.
  continue-on-error: true
  with:
    client-id: ${{ vars.TEST_GUARD_CLIENT_ID }}
    private-key: ${{ secrets.TEST_GUARD_PRIVATE_KEY }}

- uses: ostico/test-guard@v2
  with:
    github-token: ${{ steps.app-token.outputs.token || github.token }}
```

The comment and the check run then come from the app's bot (`test-guard-ci[bot]` for the example name). Test-Guard recognizes its comment by the hidden marker and by the bot that holds the token, never a person. After you switch tokens, each open PR gets a new comment from the app; the old **github-actions** comment stays as a record.

If branch protection requires the **Test-Guard** check from a specific source (GitHub Actions), change that source to your app after switching, or the required check waits forever.

### Example Output

A warning, decided by Layer 3 (the AI evaluator):

```markdown
## 🧪 Test-Guard

**⚠️ WARNING** (commit 3f2a9c1): Tests have minor gaps; review recommended.

### Per-File Evaluation: ⚠️ WARNING
Evaluated 3 files: 1 via AI (1 batch), 2 via shortcuts.

| File | Verdict | Reason |
|---|---|---|
| `src/billing.py` | ⚠️ warning | AI: discount logic partially covered (confidence: 62%) |

<sub>Full report in the [job log](https://github.com/owner/repo/actions/runs/123) · Powered by [Test-Guard](https://github.com/Ostico/test-guard)</sub>
```

A failure decided by Layer 0 (mutation evidence), listing the survived mutants:

````markdown
## 🧪 Test-Guard

**❌ FAIL** (commit 3f2a9c1): Some changed source files lack adequate tests.

### Mutation Evidence: ❌ FAIL
Covered MSI 71.4% on the changed lines of 1 file (threshold 80%): 5 killed, 2 survived

| File | Verdict | Reason |
|---|---|---|
| `lib/Utils/WordCounter.php` | ❌ fail | covered MSI 71.4% (5 killed, 2 survived) |

`lib/Utils/WordCounter.php`: covered MSI 71.4% (7 counted: 5 killed, 2 survived)

`lib/Utils/WordCounter.php:42` GreaterThan
```diff
--- Original
+++ New
@@ @@
-        if ($words > $limit) {
+        if ($words >= $limit) {
```

`lib/Utils/WordCounter.php:57` Plus
```diff
--- Original
+++ New
@@ @@
-        return $count + 1;
+        return $count - 1;
```

<sub>Full report in the [job log](https://github.com/owner/repo/actions/runs/123) · Powered by [Test-Guard](https://github.com/Ostico/test-guard)</sub>
````

A pass:

```markdown
## 🧪 Test-Guard

**✅ PASS** (commit 3f2a9c1): 3 changed files checked by Per-File Evaluation, no issues.

<sub>Full report in the [job log](https://github.com/owner/repo/actions/runs/123) · Powered by [Test-Guard](https://github.com/Ostico/test-guard)</sub>
```

---

## Supported Languages

Layer 2 auto-detects test files for 19 languages:

| Language | Test conventions |
|:---------|:----------------|
| Python | `tests/test_{name}.py`, `**/{name}_test.py` |
| JavaScript | `**/{name}.test.js`, `**/{name}.spec.js`, `**/__tests__/{name}.js` |
| JSX | `**/{name}.test.jsx`, `**/{name}.spec.jsx`, `**/__tests__/{name}.jsx` |
| TypeScript | `**/{name}.test.ts`, `**/{name}.spec.ts`, `**/__tests__/{name}.ts` |
| TSX | `**/{name}.test.tsx`, `**/{name}.spec.tsx`, `**/__tests__/{name}.tsx` |
| PHP | `tests/{name}Test.php` |
| Go | `**/{name}_test.go` |
| Java | `**/{name}Test.java` |
| Kotlin | `**/{name}Test.kt` |
| Ruby | `**/{name}_spec.rb`, `**/test_{name}.rb` |
| Rust | `tests/{name}.rs` |
| C# | `**/{name}Tests.cs`, `**/{name}Test.cs` |
| Swift | `**/{name}Tests.swift`, `**/{name}Test.swift` |
| Scala | `**/{name}Spec.scala`, `**/{name}Test.scala` |
| C | `**/test_{name}.c` |
| C++ | `**/test_{name}.cpp`, `**/test_{name}.cc`, `**/test_{name}.cxx` |
| Elixir | `test/**/{name}_test.exs` |
| Dart | `test/**/{name}_test.dart` |
| Lua | `**/test_{name}.lua`, `**/{name}_spec.lua` |

---

## Supported Coverage Formats

Layer 1 uses [diff-cover](https://github.com/Bachmann1234/diff-cover), which auto-detects:

| Format | Extension | Detection |
|:-------|:----------|:----------|
| Cobertura | `.xml` | `<coverage>` root with `<packages>` child |
| Clover | `.xml` | `<coverage>` root with `<project>` child |
| JaCoCo | `.xml` | `<report>` root with `<package>/<sourcefile>` structure |
| LCOV | `.info` | Any non-XML file |

### Docker / Container Path Support

When tests run inside a Docker container (or any environment with a different filesystem root), coverage XML files record container-internal absolute paths like `/var/www/app/lib/AuthCookie.php`. These paths don't exist on the GitHub Actions runner, causing diff-cover to find zero file matches.

**Test-Guard fixes this automatically.** Before invoking diff-cover, Layer 1 detects the coverage format and normalizes paths:

| Format | How it works |
|:-------|:-------------|
| **Clover** | Reads the absolute one of `<file name="...">` (PHPUnit) and `<file path="...">` (Jest, which keeps only the basename in `name`), suffix-matches against PR file list to detect the container prefix (e.g., `/var/www/app/`), rewrites paths to relative. |
| **Cobertura** | Checks `<class filename="...">` — if absolute, detects the prefix and rewrites to relative. If already relative (e.g., pytest-cov output), no action. |
| **JaCoCo** | Uses diff-cover's built-in `--src-roots` handling. |
| **LCOV** | No XML normalization possible — ensure paths are relative in your LCOV output. |

**Zero configuration required.** The prefix is auto-detected by matching coverage file paths against the PR's changed files. A `::warning::` annotation is emitted when normalization activates so you can verify it's working.

---

## Examples

### Coverage + heuristics + AI (default)
```yaml
- uses: ostico/test-guard@v2
  with:
    coverage-file: coverage.xml
```

### Heuristics + AI only (no coverage file)
```yaml
- uses: ostico/test-guard@v2
# Layer 1 skips, Layer 3 shortcuts use test relevance only
```

### Heuristics only (no AI)
```yaml
- uses: ostico/test-guard@v2
  with:
    ai-enabled: 'false'
# Layer 2 becomes the gate (short-circuits on all-PASS)
```

### Strict threshold with AI
```yaml
- uses: ostico/test-guard@v2
  with:
    coverage-file: coverage.xml
    coverage-threshold: '95'
    ai-confidence-threshold: '0.8'
```

### Multiple coverage files (e.g. PHP + JS)
```yaml
- uses: ostico/test-guard@v2
  with:
    coverage-file: |
      php-coverage.xml
      js-coverage.xml
```

Comma-separated also works: `coverage-file: 'php-coverage.xml,js-coverage.xml'`

### Mutation evidence + coverage + AI
See the [Layer 0 example](#example): run Infection on the changed lines with `infection.sh`, then pass its report with `mutation-report` and `mutation-paths`.

---

## Support

If Test-Guard is useful to you, consider supporting its development:

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-❤️-ea4aaa?logo=github)](https://github.com/sponsors/Ostico)
[![Donate via PayPal](https://img.shields.io/badge/PayPal-Donate-blue?logo=paypal)](https://paypal.me/Ostico)

---

## License

MIT
