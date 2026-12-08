"""Text checks on the README section that sets up the Layer 0 mutation scripts."""

import functools
import re
import subprocess

import pytest

from tests.mutation_script_harness import REAL_GIT
from tests.test_action_manifest import ROOT, _readme

EM_DASH = chr(0x2014)
SHA = "0123456789abcdef0123456789abcdef01234567"
SCRIPT_NAMES = ["infection.sh", "mutmut.sh", "stryker.sh"]
# The Layer 0 subsections this branch writes or rewrites.
WRITTEN = ["Set up", "Verdict", "Always produce the report", "Trust boundary", "Example"]
BAD_REFS = [
    pytest.param("v2", id="tag-v2"),
    pytest.param("v2.3.0", id="tag-v2.3.0"),
    pytest.param("main", id="branch"),
    pytest.param(SHA[:7], id="short-sha"),
    pytest.param(SHA.upper(), id="uppercase"),
    pytest.param(SHA + "a", id="41-chars"),
    pytest.param(SHA[:-1], id="39-chars"),
    pytest.param("g" * 40, id="non-hex"),
]

# `raw.githubusercontent.com/Ostico/test-guard/<ref>/<path>`: the ref is the segment after the
# repository, the path runs to the next space, quote, backtick, bracket or angle bracket.
_RAW_URL = re.compile(
    r"https://raw\.githubusercontent\.com/Ostico/test-guard/([^/\s]+)/([^\s'\"`)\]>]+)"
)
# A download handed straight to a shell: piped into one, or read through process or command
# substitution.
_TO_A_SHELL = re.compile(r"\|\s*(sudo\s+)?(ba|z)?sh\b|[<$]\(\s*(curl|wget)\b")


def extract_raw_urls(text: str) -> list[tuple[str, str]]:
    """The (ref, path) pair of every raw.githubusercontent.com/Ostico/test-guard URL in `text`."""
    return _RAW_URL.findall(text)


def is_pinned_sha(ref: str) -> bool:
    """True for a full 40-character lowercase hex SHA, false for a tag, branch or short SHA."""
    return re.fullmatch(r"[0-9a-f]{40}", ref) is not None


def _shell_lines(text: str) -> list[str]:
    """The lines of `text`, with backslash continuations joined."""
    return re.sub(r"\\[ \t]*\n[ \t]*", " ", text).splitlines()


def _curl_lines_with_url(text: str) -> list[str]:
    return [line for line in _shell_lines(text) if "curl" in line and _RAW_URL.search(line)]


def _section(text: str, marker: str, title: str) -> str:
    """`text` from the `<marker><title>` heading to the next `<marker>` heading ('' if absent)."""
    return next((p for p in text.split(f"\n{marker}") if p.startswith(f"{title}\n")), "")


@functools.cache
def _layer0() -> str:
    return _section(_readme(), "## ", "Mutation evidence (Layer 0)")


def _subsection(title: str) -> str:
    return _section(_layer0(), "### ", title)


def _git(*args: str) -> int:
    command = [REAL_GIT, "-C", str(ROOT), *args]
    return subprocess.run(command, capture_output=True, check=False).returncode  # noqa: S603


class TestUrlHelpers:
    def test_extracts_ref_and_path_from_a_url(self):
        url = f"https://raw.githubusercontent.com/Ostico/test-guard/{SHA}/scripts/mutation/infection.sh"
        assert extract_raw_urls(f"curl -o x.sh {url}\n") == [(SHA, "scripts/mutation/infection.sh")]

    def test_extracts_every_url_of_a_text(self):
        base = "https://raw.githubusercontent.com/Ostico/test-guard"
        text = f"{base}/{SHA}/scripts/mutation/a.sh and `{base}/main/scripts/mutation/b.sh`"
        assert extract_raw_urls(text) == [
            (SHA, "scripts/mutation/a.sh"),
            ("main", "scripts/mutation/b.sh"),
        ]

    def test_extracts_nothing_from_text_without_a_url(self):
        assert extract_raw_urls("no link here, see https://github.com/Ostico/test-guard") == []

    def test_accepts_a_full_lowercase_sha(self):
        assert is_pinned_sha(SHA)

    @pytest.mark.parametrize("ref", [*BAD_REFS, pytest.param("", id="empty")])
    def test_rejects_a_ref_that_is_not_a_full_lowercase_sha(self, ref: str):
        assert not is_pinned_sha(ref)

    @pytest.mark.parametrize("ref", BAD_REFS)
    def test_extraction_keeps_a_bad_ref_so_the_check_can_reject_it(self, ref: str):
        url = f"https://raw.githubusercontent.com/Ostico/test-guard/{ref}/scripts/mutation/infection.sh"
        assert extract_raw_urls(url) == [(ref, "scripts/mutation/infection.sh")]

    def test_joins_a_backslash_continuation_into_one_shell_line(self):
        text = f"curl -fsSL -o f.sh \\\n  https://raw.githubusercontent.com/Ostico/test-guard/{SHA}/scripts/mutation/a.sh\n"
        (line,) = _curl_lines_with_url(text)
        assert line.startswith("curl -fsSL -o f.sh ")

    @pytest.mark.parametrize(
        "line",
        [
            "curl -fsSL https://x | bash",
            "curl -fsSL https://x | sudo sh",
            "curl -fsSL https://x |zsh",
            "bash <(curl -fsSL https://x)",
            "bash <( wget -qO- https://x)",
            'sh -c "$(curl -fsSL https://x)"',
        ],
    )
    def test_spots_a_download_handed_to_a_shell(self, line: str):
        assert _TO_A_SHELL.search(line)

    def test_a_download_saved_to_a_file_is_not_handed_to_a_shell(self):
        assert not _TO_A_SHELL.search('curl -fsSL -o "$RUNNER_TEMP/a.sh" https://x')


class TestReadmeSetUpSection:
    def test_set_up_comes_before_engines(self):
        headings = re.findall(r"^### (.+)$", _layer0(), flags=re.MULTILINE)
        assert headings.index("Set up") < headings.index("Engines")

    def test_set_up_sets_mutation_paths(self):
        assert "mutation-paths:" in _subsection("Set up")

    def test_test_guard_job_deletes_the_report_before_the_download(self):
        # The job checks the PR out again: a committed report would stand in for the artifact.
        steps = _subsection("Set up").split("  test-guard:\n", 1)[1]
        assert steps.index("- run: rm -rf infection.json") < steps.index("download-artifact")

    def test_test_guard_job_runs_when_the_engine_fails(self):
        job = _subsection("Set up").split("  test-guard:\n", 1)[1]
        assert "    if: ${{ !cancelled() }}\n" in job.split("steps:", 1)[0]

    def test_mutation_job_uploads_the_report_when_the_engine_fails(self):
        # An engine that fails on its own threshold still wrote the report Test-Guard must read.
        job = _subsection("Set up").split("  mutation:\n", 1)[1].split("  test-guard:\n", 1)[0]
        upload = job.split("- uses: actions/upload-artifact@v4\n", 1)[1]
        assert upload.startswith("        if: ${{ !cancelled() }}\n")

    def test_mutation_job_keeps_no_token_on_disk(self):
        job = _subsection("Set up").split("  mutation:\n", 1)[1].split("  test-guard:\n", 1)[0]
        assert "persist-credentials: false" in job

    def test_workflow_runs_on_pull_request_only(self):
        section = _subsection("Set up")
        assert "on:\n  pull_request:\n" in section
        assert "never on `pull_request_target`" in section

    def test_set_up_says_patterns_need_a_glob(self):
        assert "write `src/**`, not `src/`" in _readme()

    def test_one_job_example_runs_test_guard_when_the_engine_fails(self):
        example = _subsection("Example")
        step = example.split("- uses: ostico/test-guard@v2\n", 1)[1]
        assert step.startswith("  if: ${{ !cancelled() }}\n")

    def test_empty_report_is_written_only_after_the_script(self):
        section = _subsection("Always produce the report")
        assert section.index('bash "$RUNNER_TEMP/stryker.sh"') < section.index("schemaVersion")

    @pytest.mark.parametrize("title", WRITTEN)
    def test_written_subsection_has_no_em_dash(self, title: str):
        section = _subsection(title)
        assert section != ""
        assert EM_DASH not in section


class TestReadmeDownloadUrls:
    @pytest.mark.parametrize("name", SCRIPT_NAMES)
    def test_readme_downloads_each_script(self, name: str):
        paths = [path for _, path in extract_raw_urls(_readme())]
        assert f"scripts/mutation/{name}" in paths

    def test_every_url_names_a_full_commit_sha(self):
        urls = extract_raw_urls(_readme())
        assert urls
        assert [(ref, path) for ref, path in urls if not is_pinned_sha(ref)] == []

    def test_every_url_names_the_same_sha(self):
        refs = {ref for ref, _ in extract_raw_urls(_readme())}
        assert len(refs) == 1

    def test_every_url_names_a_script_of_the_repository(self):
        urls = extract_raw_urls(_readme())
        assert urls
        missing = [
            path
            for _, path in urls
            if not re.fullmatch(r"scripts/mutation/[a-z]+\.sh", path) or not (ROOT / path).is_file()
        ]
        assert missing == []

    def test_the_pinned_commit_holds_each_script(self):
        # Catches a well-formed but wrong SHA. A shallow clone, as in CI, lacks the commit.
        urls = extract_raw_urls(_readme())
        assert urls
        sha = urls[0][0]
        if _git("cat-file", "-e", f"{sha}^{{commit}}") != 0:
            pytest.skip(f"commit {sha} is not in this clone")
        assert [path for ref, path in urls if _git("cat-file", "-e", f"{ref}:{path}") != 0] == []

    def test_the_pinned_commit_holds_the_current_scripts(self):
        # A script change without a new pin would send users the old script.
        sha = extract_raw_urls(_readme())[0][0]
        if _git("cat-file", "-e", f"{sha}^{{commit}}") != 0:
            pytest.skip(f"commit {sha} is not in this clone")
        assert _git("diff", "--quiet", sha, "--", "scripts/mutation") == 0

    def test_every_test_guard_download_is_a_raw_url(self):
        # A github.com/.../raw/... or CDN URL would escape the SHA and shell checks.
        fetches = [
            line
            for line in _shell_lines(_readme())
            if re.search(r"\b(curl|wget)\b", line) and "ostico/test-guard" in line.lower()
        ]
        assert fetches
        assert [line for line in fetches if not _RAW_URL.search(line)] == []

    def test_no_download_is_handed_to_a_shell(self):
        lines = [line for line in _shell_lines(_readme()) if _RAW_URL.search(line)]
        assert lines
        assert [line for line in lines if _TO_A_SHELL.search(line)] == []

    @pytest.mark.parametrize("flag", [r"\s-o\s", r"\s-fsSL\b"], ids=["-o", "-fsSL"])
    def test_every_download_uses(self, flag: str):
        lines = _curl_lines_with_url(_readme())
        assert len(lines) >= len(SCRIPT_NAMES)
        assert [line for line in lines if not re.search(flag, line)] == []


class TestReadmeLayer0Docs:
    def test_example_does_not_write_an_empty_report(self):
        example = _subsection("Example")
        assert example != ""
        assert "schemaVersion" not in example

    def test_always_produce_the_report_mentions_mutation_paths(self):
        assert "mutation-paths" in _subsection("Always produce the report")

    def test_flowchart_fail_edge_names_mutation_paths(self):
        flowchart = _section(_readme(), "## ", "How It Works")
        (edge,) = [ln for ln in flowchart.splitlines() if "L0 -->" in ln and "FAIL" in ln]
        assert "mutation-paths" in edge

    def test_verdict_table_has_a_mutation_paths_skip_row(self):
        rows = [ln for ln in _subsection("Verdict").splitlines() if ln.startswith("|")]
        assert [r for r in rows if "mutation-paths" in r and "SKIP" in r] != []


class TestReadmeOwnReportFirst:
    def test_set_up_opens_with_the_own_report_path(self):
        section = _subsection("Set up")
        assert section.index("give Test-Guard the report") < section.index("#### Helper scripts")

    def test_helper_scripts_are_marked_optional(self):
        assert "\n#### Helper scripts (optional)\n" in _subsection("Set up")

    def test_scripts_come_before_the_workflow(self):
        section = _subsection("Set up")
        assert section.index("#### Helper scripts") < section.index("\n#### The workflow\n")

    def test_own_report_snippet_runs_test_guard_when_the_engine_fails(self):
        own = _subsection("Set up").split("#### Helper scripts", 1)[0]
        step = own.split("- uses: ostico/test-guard@v2\n", 1)[1]
        assert step.startswith("  if: ${{ !cancelled() }}\n")
