# Split mode: publish without running PR code under a write token

Status: approved design (short). Part 4 of 4 of the mutation-evidence work (R8 in
`docs/handoff-mutation-testing.md`, main checkout). Builds on part 1 (sticky comment, one verdict),
part 2 (Layer 0) and part 3 (engines).

## Why

Test-Guard is a public Marketplace action: it must be safe for every adopter, including repositories
that receive pull requests from forks.

Today one job does everything. It runs the PR's tests (code the PR author wrote), then Test-Guard
posts the comment and the check run with a token that holds `pull-requests: write` and
`checks: write`, and calls the AI provider with the maintainer's key. An earlier step running PR code
can change the runner state that the Test-Guard step inherits (CodeRabbit on MateCat PR #5129).

Fork PRs get a read-only token and no secrets: the comment and the check run fail with a warning, and
Layer 3 never runs.

## Goals

- A mode in which no step that runs PR code holds a write token or a secret.
- Fork PRs get their comment and check run.
- Fork PRs from trusted people get the AI layer, without exposing the maintainer's key to token
  exhaustion by anyone who can open a PR.

## Non-goals

- AI for fork PRs from untrusted accounts (roadmap: label-triggered run).
- Preventing a fork from forging its own evidence. Coverage and mutation reports come from running
  the PR's code, and on a fork PR the evaluating workflow file itself comes from the PR. No design
  can prevent this; the README says so.

## Anti-goals

- The publishing job checks out or runs PR code.
- Artifact content rendered or trusted without validation.
- The AI key spent on a PR whose author or pusher is not trusted.

## Design

### One input, three modes (`action.yml`, `src/config.py`)

- `mode`: `all` (default: today's single job, unchanged), `evaluate`, `publish`.
- `ai-min-role`: lowest repository role that unlocks Layer 3 in `publish` mode. One of `admin`,
  `maintain`, `write`, `triage`, `read`; default `triage`.

### `evaluate` (event `pull_request`, permissions `contents: read`)

- Runs Layer 0, Layer 1 and Layer 2 exactly as today. Does not run Layer 3 and needs no AI key.
- Prints the full report to the job log (part 1 rule).
- Writes `test-guard-result.json` and uploads it as the artifact `test-guard-result`, from a
  composite step that uses `actions/upload-artifact` pinned by SHA and runs `if: always()`.
- Structured data only: schema version, repository, PR number, head SHA, per-layer verdicts and
  per-file verdicts (path, verdict, reason, numbers), Layer 1 coverage details and unmeasurable
  files, Layer 2 matched tests, Layer 0 per-file results and survived mutants. No rendered markdown.
- Exit code 0 whenever a result was produced, whatever the verdict. Non-zero only when it could not
  produce one (configuration error, crash). The verdict lives in one place: the check run created by
  `publish` (part 1: one verdict).

### `publish` (event `workflow_run`, types `completed`)

Permissions `pull-requests: write`, `checks: write`, `actions: read`, `contents: read`. No checkout.

1. Ignore runs whose `workflow_run.event` is not `pull_request`.
2. Download `test-guard-result` from `workflow_run.id` into a temporary directory outside the
   workspace; read only that one file, with a size cap. No artifact: create a FAIL check run on
   `workflow_run.head_sha` saying the evaluation produced no result, with the run link from the event.
3. Validate the artifact as untrusted input:
   - JSON schema: types, verdict enums, string lengths, list lengths;
   - repository equals `GITHUB_REPOSITORY`;
   - head SHA equals `workflow_run.head_sha` (the event is trusted, the artifact is not);
   - `GET /repos/{repo}/pulls/{n}` for the artifact's PR number: its `head.sha` equals
     `workflow_run.head_sha` and its `head.repo.full_name` equals
     `workflow_run.head_repository.full_name`. (`workflow_run.pull_requests` is empty for fork PRs,
     so the number has to come from the artifact and be checked.)
   Any failure: a FAIL check run on `workflow_run.head_sha` with the reason; no comment. One
   exception: a PR whose head moved past the run gets nothing, because a newer run publishes and a
   check run on the old commit would also show on any other PR at that commit.
4. Trust check for the AI layer. For the PR author (`pull_request.user.login`), the pusher
   (`workflow_run.actor.login`) and the user who started the run (`workflow_run.triggering_actor.login`,
   different on a re-run), call
   `GET /repos/{repo}/collaborators/{user}/permission` and read `role_name`. The legacy `permission`
   field reports `triage` as `read` and `maintain` as `write`, so it is used only as a fallback for
   custom roles. Every one of them must have a role at or above `ai-min-role`.
5. Layer 3, when AI is enabled and the trust check passes. Source and test diffs are fetched from the
   API, never taken from the artifact. Layer 1 coverage details and Layer 2 hints come from the
   artifact; they only feed the prompt, which already treats PR content as untrusted. Trust check
   fails: Layer 3 is SKIP with the reason (for example "AI not run: @user's role is below triage"),
   and the verdict falls back to Layers 1 and 2. The AI summary follows the same rule.
6. Publish with the part 1 rules: sticky comment, stale-run check, one verdict, deciding layers only.
   Every string from the artifact (paths, reasons, mutator names, diffs) is escaped; `@` mentions are
   neutralized so a fork cannot make the comment notify people.
7. Create the `Test-Guard` check run on `workflow_run.head_sha` with the final verdict. In split mode
   this check run is the gate; the README tells adopters to make it the required check.

### Single-job mode

`all` stays as it is today. The README states its trade-off: PR code runs in the job that holds a
write token and the AI key. It is fine for repositories that never accept fork PRs.

### README: threat model

- A fork PR can forge coverage, mutation and Layer 2 evidence. Maintainers must review changes to
  workflows and tests before approving a fork run. Recommend the repository setting "Require approval
  for all outside collaborators" (the default, "first-time contributors", is bypassed by any account
  with one merged PR).
- AI key spending: Layer 3 runs only for users at or above `ai-min-role`. Recommend a spend cap on the
  key at the provider.
- A fork PR can add a workflow with the same name to trigger `publish` with an artifact of its own;
  step 3 rejects anything that does not match the event and the API.
- `workflow_run` only fires for workflow files on the default branch: split mode starts working after
  the publish workflow is merged.
- A copy-paste pair of workflows (`evaluate`, `publish`).

## Approaches considered

- **`mode` input, Layer 3 in `publish` with a role check (chosen).** One action, trusted code holds
  the key, trusted people get AI on fork PRs.
- **Layer 3 in `evaluate`.** Rejected: fork PRs never get AI, and on a fork PR the evaluating job is
  under the PR author's control anyway.
- **Layer 3 in `publish` for every PR.** Rejected: anyone can drain the maintainer's key by opening
  PRs that change source files.
- **`author_association` as the trust signal.** Rejected: `MEMBER` depends on the visibility of the
  organization membership, and `CONTRIBUTOR` only means one merged commit.
- **Default `ai-min-role: write`.** Rejected: triage is granted explicitly by an admin, and the only
  exposure is spending, not the key. `read` is excluded because an organization's base permission can
  grant it to every member.
- **A separate publish sub-action.** Rejected: a second surface to version and document.
- **`pull_request_target`.** Rejected: secrets plus a checkout of PR code is the known "pwn request"
  pattern, and coverage needs the PR's code to run.

## Left to the builder

- Exact artifact schema, size caps and retention.
- Wording of the check-run reasons and of the "AI not run" line.
- The `upload-artifact` and `download-artifact` versions, pinned by SHA.
- How `mode: all` and `mode: evaluate` share code (they differ only in Layer 3 and in publishing).
