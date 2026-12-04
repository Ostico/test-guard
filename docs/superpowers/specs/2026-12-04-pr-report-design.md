# PR report: one sticky comment, one verdict

Status: approved design (short). Part 1 of 4 of the mutation-evidence work
(see `docs/handoff-mutation-testing.md` in the main checkout).

## Why

Two problems seen while using Test-Guard on MateCat:

1. **Comment pollution.** `post_comment()` (`src/github_client.py`) always POSTs a new comment, although
   its docstring says "Post or update". MateCat PR #5119 collected 7 Test-Guard comments in two days
   (the longest 13001 characters), PR #5129 collected 4.
2. **Contradictory verdicts.** The comment renders every layer. A PR whose authoritative verdict is PASS
   shows "PASS" at the top, then "Coverage Analysis: FAIL" and "Test File Matching: FAIL", then
   "Result: PASS". Readers cannot tell which line counts. The non-deciding layers carry no information
   for the PR author.

Mutation evidence (part 2) will make the report longer, so both must be fixed first.

## Goals

- One Test-Guard comment per PR, updated in place on every run.
- The comment and the check run state one verdict and show only what decided it.
- Full per-layer detail stays available for debugging, in the job log.

## Non-goals

- No notification on update. Failures are already notified by the failing CI check.
- No migration of comments posted before this change: they stay as they are.

## Design

### Sticky comment

- Every comment carries a hidden marker on its first line: `<!-- test-guard:report sha=<head_sha> -->`.
- On each run, list the PR's issue comments (all pages), keep only those authored by the token's
  bot and starting with the marker, and take the most recent one. The bot is `<app.slug>[bot]` from
  the check run this run just created: `github-actions[bot]` for the default token, or the app's
  bot for a GitHub App token passed as the `github-token` input. If the check run failed, any
  account of type `Bot` counts; only an app installed on the repository can comment as a bot.
- Compare its SHA with the current head SHA through `GET /repos/{repo}/compare/{old}...{new}`:
  - `identical` (re-run) or `ahead` (new commits on top): PATCH that comment.
  - `behind` (this run is older than the published one): do not publish; log one line.
  - `diverged`, or 404 because a force push removed the old commit: POST a new comment.
  - Refinement made while building it: for any result other than `identical` or `ahead`, read the
    PR's current head (`GET /repos/{repo}/pulls/{n}`). If this run's SHA is still the head, a
    `behind` run updates (a force push back to an older commit). If the head is known to be another
    commit, a `diverged` or failed comparison does not publish either (a stale run after a force
    push). An unreadable head keeps the rules above.
  - A server or network error on the compare call counts as a failed comparison, and a failed
    PATCH falls back to one POST.
- No marked comment found: POST.
- Fork PRs with a read-only token: keep today's behaviour (the write fails with a warning).

The author filter matters: the token holds write access and could edit a human's comment that
contains the marker, and a person's marker could make a run believe it is stale.

### Report content (PR comment and check run, same content)

The PR comment wraps the content below in a `## 🧪 Test-Guard` title and a footer:
`<sub>Full report in the [job log](<run URL>) · Powered by [Test-Guard](<project URL>)</sub>`
(added after the first real run, for branding; the job log link is omitted outside Actions). The
check run shows the content alone, since GitHub already names it Test-Guard.

- **PASS:** one line, e.g.
  `**✅ PASS** (commit 72ddee7): 31 changed files checked by Per-File Evaluation, no issues.`
- **SKIP:** one line with the reason.
- **FAIL / WARNING:** the verdict line, then, for each layer that decided the verdict, the layer name
  and a table of its FAIL (or WARNING) files only, with the reason. PASS and SKIP rows are not shown.
  The AI summary (`report.summary`, generated today only for FAIL and WARNING) follows.

"Layers that decided the verdict" follows `Report.overall_verdict()` (`src/models.py`):

| Case | Deciding layers |
|---|---|
| Layer 1 short-circuit | Layer 1 |
| AI enabled, Layer 3 verdict not SKIP | Layer 3 only |
| AI disabled | Layers 1 and 2 (worst wins) |
| AI enabled, Layer 3 all SKIP | Layers 1 and 2 (worst wins) |

- The full report, every layer and every file as rendered today, goes to the job log inside
  `::group::Test-Guard full report`.
- Layer 3 rows that read "deferred to Layer 2" are reworded to stand alone (e.g. "AI unavailable,
  not evaluated"), since Layer 2 may no longer be in the comment.
- The comment shows the short head SHA the verdict belongs to.

## Approaches considered

- **Edit in place (chosen).** One comment, no notification on update. Accepted: GitHub now lists
  newest comments first, and failures are notified by the CI check.
- **Delete and repost.** Notifies on every push, but loses reactions and replies. Rejected.
- **Parent SHA in the marker** to detect a newer run. Rejected: a push of several commits makes the
  parent differ from the commented SHA, so a second comment would appear without any force push.
- **Local `git merge-base --is-ancestor`.** Rejected: needs `fetch-depth: 0` from every adopter; the
  compare API works with any token.
- **Show only the last layer.** Rejected: with AI disabled, a Layer 1 FAIL decides the verdict while
  Layer 2 may pass, so the comment would say FAIL over an all-green table.

## Left to the builder

- Exact wording of the one-line PASS/SKIP messages and of the reworded Layer 3 reasons.
- How the posting account is identified, as long as the author filter holds. Built: the `app.slug`
  of the created check run, so a GitHub App token works without configuration.
- The existing `_CHECK_RUN_TRUNCATION_BUDGET` safety net stays.
