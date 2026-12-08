"""Shared harness for the scripts/mutation/*.sh tests: a temporary git repository, fake tools.

Each test copies a small git repository (branch `main`, then a branch `feature` checked out),
changes it, and runs a script with `bash` in an environment built from scratch. The fake tools
are Python scripts that append one JSON line per call to a log: their arguments, working
directory and GIT_CONFIG_* variables and, for the engines, the files of the repository when
they started. A `ScriptSpec` holds what differs between the scripts: the engine, the language
of the source files, the default report and how the engine is reached.
"""
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# ruff: noqa: S603

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts" / "mutation"

BASH = shutil.which("bash") or "/bin/bash"
REAL_GIT = shutil.which("git") or "/usr/bin/git"

# --- infection.sh --------------------------------------------------------------------

VERSION = "0.35.15"
PHAR_NAME = f"infection-{VERSION}.phar"
PHAR_URL = f"https://github.com/infection/infection/releases/download/{VERSION}/infection.phar"
FAKE_PHAR = b"<?php // the bytes the fake curl downloads\n"
SHA_LINE = re.compile(r'^INFECTION_SHA256="[0-9a-f]{64}"$', re.MULTILINE)
FLAGS = ["--git-diff-lines", "--git-diff-base=main", "--only-covering-test-cases"]
# What infection.sh writes when Infection exits 0 without a report: an empty report of the
# mutation testing report schema.
EMPTY_REPORT = '{"schemaVersion": "2", "thresholds": {"high": 80, "low": 60}, "files": {}}\n'
# What a fake engine writes as its report (see Sandbox.fake, writes_report).
ENGINE_REPORT = '{"stats": {"totalMutantsCount": 1}, "escaped": [], "killed": []}\n'

CALCULATOR = """<?php

final class Calculator
{
    public function add(int $a, int $b): int
    {
        return $a + $b;
    }
}
"""
OTHER = """<?php

final class Other
{
}
"""
ADDED = "function double(int $a): int { return $a * 2; }\n"

# --- mutmut.sh -----------------------------------------------------------------------

CALC_PY = """def add(a, b):
    return a + b


def sub(a, b):
    return a - b
"""
OTHER_PY = "VALUE = 1\n"
ADDED_PY = "DOUBLE = 2\n"
MUTMUT_VERSION = "mutmut, version 3.10.0\n"
# [tool.mutmut] sits between two other tables, so an edit that appends instead of inserting
# under the header, or that touches another table, shows in the text mutmut sees.
PYPROJECT = """[project]
name = "demo"

[tool.mutmut]
paths_to_mutate = ["src/"]

[tool.other]
key = "value"
"""

# --- stryker.sh ----------------------------------------------------------------------

# Seven lines: a line appended to it is line 8.
CALC_JS = """export function add(a, b) {
  return a + b;
}

export function sub(a, b) {
  return a - b;
}
"""
OTHER_JS = "export const value = 1;\n"
ADDED_JS = "export const double = (a) => a * 2;\n"
# Where the user's @stryker-mutator/core dev dependency puts the binary.
STRYKER_BIN = "node_modules/.bin/stryker"

# --- fake tools ------------------------------------------------------------------------

_LOG_ENTRY = """
import json, os, subprocess, sys, time

args = sys.argv[1:]
entry = {
    "tool": CONFIG["name"],
    "argv0": sys.argv[0],
    "argv": args,
    "cwd": os.getcwd(),
    "env": {
        k: v
        for k, v in os.environ.items()
        if k == "GIT_CONFIG_COUNT" or k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))
    },
}
if CONFIG["engine"]:
    files = []
    for top, dirs, names in os.walk("."):
        dirs[:] = [d for d in dirs if d != ".git"]
        files += [os.path.normpath(os.path.join(top, n)) for n in names]
    entry["files"] = sorted(files)
"""

_FAKE_BODY = (
    _LOG_ENTRY
    + """
    done = subprocess.run(
        [CONFIG["git"], "config", "--get", "diff.renames"], capture_output=True, text=True
    )
    entry["diff_renames"] = done.stdout.strip()
if CONFIG["payload"] is not None and "-o" in args:
    with open(args[args.index("-o") + 1], "wb") as out:
        out.write(bytes.fromhex(CONFIG["payload"]))
with open(CONFIG["log"], "a", encoding="utf-8") as log:
    log.write(json.dumps(entry) + "\\n")
# The engine writes its report where the last --logger-json names it (the last one wins, as in
# Symfony Console), else where its configuration names it: CONFIG["config_log"], or
# MUTATION_REPORT, or the default report.
if CONFIG["writes_report"]:
    report = CONFIG["config_log"] or os.environ.get("MUTATION_REPORT") or CONFIG["default_report"]
    for i, arg in enumerate(args):
        if arg.startswith("--logger-json="):
            report = arg.split("=", 1)[1]
        elif arg == "--logger-json" and i + 1 < len(args):
            report = args[i + 1]
    os.makedirs(os.path.dirname(report) or ".", exist_ok=True)
    with open(report, "w", encoding="utf-8") as out:
        out.write(CONFIG["report_text"])
print(CONFIG["name"] + " ran")
sys.exit(CONFIG["exit"])
"""
)

# The fake mutmut: `--version` prints CONFIG["version"]; `run` records the pyproject.toml it
# sees, creates its results directory (unless CONFIG["writes_report"] is false) and the .meta
# files CONFIG["metas"] names, optionally waits to be killed, then
# writes CONFIG["output"] (spinner records) to stdout or stderr and exits with CONFIG["exit"].
_MUTMUT_BODY = (
    _LOG_ENTRY
    + """
try:
    with open("pyproject.toml", encoding="utf-8", newline="") as handle:
        entry["pyproject"] = handle.read()
except FileNotFoundError:
    entry["pyproject"] = None
except PermissionError:
    # A test makes pyproject.toml unreadable so the script's backup fails; `--version`
    # must still answer, or the script stops before it gets there.
    entry["pyproject"] = "<unreadable>"
with open(CONFIG["log"], "a", encoding="utf-8") as log:
    log.write(json.dumps(entry) + "\\n")
if args == ["--version"]:
    sys.stdout.write(CONFIG["version"])
    sys.stdout.flush()
    sys.exit(CONFIG["version_exit"])
if args[:1] != ["run"]:
    sys.exit(2)
# mutmut copies the sources to its results directory on every run: the one MUTATION_REPORT
# names, when the user set mutants_dir to it.
if CONFIG["writes_report"]:
    os.makedirs(os.environ.get("MUTATION_REPORT") or "mutants", exist_ok=True)
for path in CONFIG["metas"]:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("meta\\n")
if CONFIG["started"]:
    open(CONFIG["started"], "w").close()
    time.sleep(60)
out = sys.stderr if CONFIG["stream"] == "stderr" else sys.stdout
out.write(CONFIG["output"])
out.flush()
sys.exit(CONFIG["exit"])
"""
)


def _git_env(home: Path) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test Guard",
        "GIT_AUTHOR_EMAIL": "test-guard@example.invalid",
        "GIT_COMMITTER_NAME": "Test Guard",
        "GIT_COMMITTER_EMAIL": "test-guard@example.invalid",
    }


def _git(repo: Path, home: Path, *args: str) -> str:
    done = subprocess.run(
        [REAL_GIT, *args], cwd=repo, env=_git_env(home), capture_output=True, text=True, check=True
    )
    return done.stdout


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def same_path(cwd: str, path: str, expected: Path) -> bool:
    return (Path(cwd) / path).resolve() == expected.resolve()


def frames(count: int) -> list[str]:
    """The spinner records the fake mutmut prints: `frame 1` to `frame <count>`."""
    return [f"frame {i}" for i in range(1, count + 1)]


# --- what differs between the scripts -----------------------------------------------------


def _no_env(sb: Sandbox) -> dict[str, str | None]:
    return {}


@dataclass(frozen=True)
class ScriptSpec:
    """One mutation script: its engine, its language and how a test reaches the engine."""

    name: str
    engine: str
    ext: str
    report: str
    report_is_dir: bool
    # The number on the script's second line.
    version: int
    template: Mapping[str, str]
    # A source file under src/, its text, a line of it, and a line to add to it.
    main: str
    main_text: str
    deleted_line: str
    modified: tuple[str, str]
    added: str
    plus_line: str
    # A source file under lib/, and a file of the other language under src/.
    other_dir_file: str
    foreign_file: str
    # Where the fake engine is (Sandbox.engine), and how install() puts the fakes in place.
    engine_path: Callable[[Sandbox], Path]
    install: Callable[[Sandbox], None]
    is_run: Callable[[dict[str, Any]], bool]
    # What a new source file starts with ("<?php\n" for PHP).
    header: str = ""
    # Overrides that take away any shortcut to the engine, so every tool call shows in the log.
    bare_env: Mapping[str, str | None] = field(default_factory=dict)
    engine_env: Callable[[Sandbox], dict[str, str | None]] = _no_env

    @property
    def script(self) -> Path:
        return SCRIPTS / self.name

    @property
    def version_line(self) -> str:
        return f"# test-guard mutation script: {self.name}, version {self.version}"

    def new_file(self) -> str:
        return self.header + self.added

    def __str__(self) -> str:
        return self.name


def _install_infection(sb: Sandbox) -> None:
    sb.fake("php", engine=True)
    sb.fake("curl", payload=FAKE_PHAR)
    sb.fake(sb.engine, engine=True)


def _install_mutmut(sb: Sandbox) -> None:
    sb.fake_mutmut(sb.engine)


def _install_stryker(sb: Sandbox) -> None:
    sb.fake(sb.engine, engine=True)


INFECTION = ScriptSpec(
    name="infection.sh",
    engine="infection",
    ext="php",
    report="infection.json",
    report_is_dir=False,
    version=2,
    template={
        "src/Calculator.php": CALCULATOR,
        "lib/Other.php": OTHER,
        "tests/CalculatorTest.php": "<?php\n",
        "README.md": "# demo\n",
    },
    main="src/Calculator.php",
    main_text=CALCULATOR,
    deleted_line="        return $a + $b;\n",
    modified=("$a + $b", "$b + $a"),
    added=ADDED,
    # The diff shows this line as "+++$i;", which looks like a file header.
    plus_line="++$i;\n",
    other_dir_file="lib/Other.php",
    foreign_file="src/tool.py",
    engine_path=lambda sb: sb.root / "engine" / "infection",
    install=_install_infection,
    is_run=lambda call: call["tool"] == "infection",
    header="<?php\n",
    bare_env={"INFECTION_BIN": None},
    engine_env=lambda sb: {"INFECTION_BIN": str(sb.engine)},
)

MUTMUT = ScriptSpec(
    name="mutmut.sh",
    engine="mutmut",
    ext="py",
    report="mutants",
    report_is_dir=True,
    version=1,
    template={
        "src/calc.py": CALC_PY,
        "lib/other.py": OTHER_PY,
        "tests/test_calc.py": "from src.calc import add\n",
        "README.md": "# demo\n",
        "pyproject.toml": PYPROJECT,
    },
    main="src/calc.py",
    main_text=CALC_PY,
    deleted_line="    return a - b\n",
    modified=("a + b", "b + a"),
    added=ADDED_PY,
    # The diff shows this line as "+++1", which looks like a file header.
    plus_line="++1\n",
    other_dir_file="lib/other.py",
    foreign_file="src/Tool.php",
    engine_path=lambda sb: sb.bin / "mutmut",
    install=_install_mutmut,
    is_run=lambda call: call["tool"] == "mutmut" and call["argv"][:1] == ["run"],
)

STRYKER = ScriptSpec(
    name="stryker.sh",
    engine="stryker",
    ext="js",
    report="reports/mutation/mutation.json",
    report_is_dir=False,
    version=1,
    template={
        "src/calc.js": CALC_JS,
        "lib/other.js": OTHER_JS,
        "tests/calc.test.js": "import { add } from '../src/calc.js';\n",
        "README.md": "# demo\n",
    },
    main="src/calc.js",
    main_text=CALC_JS,
    deleted_line="  return a - b;\n",
    modified=("a + b", "b + a"),
    added=ADDED_JS,
    # The diff shows this line as "+++i;", which looks like a file header.
    plus_line="++i;\n",
    other_dir_file="lib/other.js",
    foreign_file="src/tool.py",
    engine_path=lambda sb: sb.repo / STRYKER_BIN,
    install=_install_stryker,
    is_run=lambda call: call["tool"] == "stryker",
)

SPECS = [INFECTION, MUTMUT, STRYKER]


def build_template(base: Path, spec: ScriptSpec) -> Path:
    """`main` holds the spec's template files; `feature` starts at main and is checked out."""
    home = base / "home"
    home.mkdir()
    repo = base / "repo"
    repo.mkdir()
    _git(repo, home, "init", "-q", "-b", "main")
    for name, text in spec.template.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, home, "add", "-A")
    _git(repo, home, "commit", "-q", "--no-verify", "-m", "base")
    _git(repo, home, "checkout", "-q", "-b", "feature")
    return repo


class Sandbox:
    """A copy of the template repository, a fake-tool bin directory and the call log."""

    def __init__(self, root: Path, spec: ScriptSpec, template: Path) -> None:
        self.root = root
        self.spec = spec
        self.repo = root / "repo"
        shutil.copytree(template, self.repo, symlinks=True)
        self.home = root / "home"
        self.home.mkdir()
        self.bin = root / "bin"
        self.bin.mkdir()
        self.log = root / "calls.jsonl"
        self.engine = spec.engine_path(self)
        self.phar_dir = self.repo / "vendor" / "infection-phar"
        spec.install(self)

    # --- the repository ------------------------------------------------------

    def git(self, *args: str) -> str:
        return _git(self.repo, self.home, *args)

    def write(self, name: str, text: str) -> None:
        target = self.repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def append(self, name: str, text: str | None = None) -> None:
        with (self.repo / name).open("a") as handle:
            handle.write(self.spec.added if text is None else text)

    def commit(self, message: str = "change") -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "--no-verify", "--allow-empty", "-m", message)

    def add(self, name: str, text: str | None = None) -> None:
        """Write `name` (default text: the spec's added line) and commit it."""
        self.write(name, self.spec.added if text is None else text)
        self.commit()

    def plant_report(self, name: str | None = None, under: Path | None = None) -> Path:
        """A stale report at `name` (default: the spec's) under `under` (default: the
        repository): a file, or a directory with a file.

        Returns the stale file: a directory report is written again by a run that succeeds.
        """
        report = name or self.spec.report
        if self.spec.report_is_dir:
            report = f"{report}/src/stale.py.meta"
            text = "stale\n"
        else:
            text = '{"stale": true}\n'
        target = (under or self.repo) / report
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        return target

    def files(self, below: Path | None = None) -> list[str]:
        """Every file under `below` (default: the repository, without .git), sorted."""
        top = below or self.repo
        if not top.exists():
            return []
        return sorted(
            p.relative_to(top).as_posix()
            for p in top.rglob("*")
            if p.is_file() and ".git" not in p.relative_to(top).parts
        )

    # --- fake tools ------------------------------------------------------------

    def fake(
        self,
        target: str | Path,
        *,
        exit_code: int = 0,
        payload: bytes | None = None,
        engine: bool = False,
        writes_report: bool = False,
        config_log: str | None = None,
    ) -> Path:
        """Write a fake tool: `target` is a name in the bin directory or a full path.

        With `writes_report`, the tool writes ENGINE_REPORT, then exits with `exit_code`. It
        writes to the path of the last --logger-json argument it gets, in either form. Without
        one, it writes where its configuration would log: `config_log`, standing for logs.json
        in infection.json5, else MUTATION_REPORT, else the spec's report. A relative path is
        taken from the tool's working directory. The real Infection takes a relative log path
        from the directory of its configuration file instead, which is why infection.sh passes
        an absolute --logger-json.
        """
        path = self.bin / target if isinstance(target, str) else target
        path.parent.mkdir(parents=True, exist_ok=True)
        self._exclude(path)
        config = {
            "name": path.name,
            "log": str(self.log),
            "exit": exit_code,
            "payload": None if payload is None else payload.hex(),
            "engine": engine,
            "git": REAL_GIT,
            "writes_report": writes_report,
            "default_report": self.spec.report,
            "config_log": config_log,
            "report_text": ENGINE_REPORT,
        }
        path.write_text(f"#!{sys.executable} -I\nCONFIG = {config!r}\n{_FAKE_BODY}")
        path.chmod(0o755)
        return path

    def _exclude(self, path: Path) -> None:
        """Keep a fake inside the repository out of every commit: .git/info/exclude, unlike a
        .gitignore, also holds on a branch that does not track it, so `git add -A` never
        picks the fake up."""
        if not path.is_relative_to(self.repo):
            return
        exclude = self.repo / ".git" / "info" / "exclude"
        exclude.parent.mkdir(exist_ok=True)
        with exclude.open("a") as handle:
            handle.write(f"/{path.relative_to(self.repo).as_posix()}\n")

    def fake_mutmut(
        self,
        target: Path | None = None,
        *,
        version: str = MUTMUT_VERSION,
        version_exit: int = 0,
        exit_code: int = 0,
        records: list[str] | None = None,
        sep: str = "\n",
        end: str = "\n",
        stream: str = "stdout",
        metas: tuple[str, ...] = (),
        started: Path | None = None,
        writes_report: bool = True,
    ) -> Path:
        """Write the fake mutmut, by default in the bin directory (see _MUTMUT_BODY)."""
        path = target or self.bin / "mutmut"
        output = sep.join(["mutmut ran"] if records is None else records) + end
        config = {
            "name": "mutmut",
            "log": str(self.log),
            "engine": True,
            "version": version,
            "version_exit": version_exit,
            "exit": exit_code,
            "output": output,
            "stream": stream,
            "metas": list(metas),
            "started": None if started is None else str(started),
            "writes_report": writes_report,
        }
        path.write_text(f"#!{sys.executable} -I\nCONFIG = {config!r}\n{_MUTMUT_BODY}")
        path.chmod(0o755)
        return path

    def fake_git_version(self, version_line: str) -> None:
        """A `git` first on PATH that reports `version_line` and runs the real git otherwise."""
        path = self.bin / "git"
        path.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--version" ] || [ "$1" = "version" ]; then\n'
            f"    echo '{version_line}'\n"
            "    exit 0\n"
            "fi\n"
            f'exec "{REAL_GIT}" "$@"\n'
        )
        path.chmod(0o755)

    def path_without(self, *names: str) -> str:
        """A PATH with the bin directory and every tool of PATH except `names` (and no fake)."""
        for name in names:
            (self.bin / name).unlink(missing_ok=True)
        tools = self.root / "path-without"
        tools.mkdir()
        seen = set(names)
        for entry in os.environ.get("PATH", os.defpath).split(os.pathsep):
            folder = Path(entry or ".")
            if not folder.is_dir():
                continue
            for tool in sorted(folder.iterdir()):
                try:
                    runnable = tool.is_file() and os.access(tool, os.X_OK)
                except OSError:
                    runnable = False
                if tool.name in seen or not runnable:
                    continue
                seen.add(tool.name)
                (tools / tool.name).symlink_to(tool)
        return f"{self.bin}{os.pathsep}{tools}"

    def calls(self, tool: str | None = None) -> list[dict[str, Any]]:
        if not self.log.exists():
            return []
        entries = [json.loads(line) for line in self.log.read_text().splitlines() if line]
        return [e for e in entries if tool is None or e["tool"] == tool]

    def run_calls(self) -> list[dict[str, Any]]:
        """The calls that run the engine (not `mutmut --version`, not the download)."""
        return [c for c in self.calls() if self.spec.is_run(c)]

    def engine_call(self, tool: str | None = None) -> dict[str, Any]:
        found = self.run_calls() if tool is None else self.calls(tool)
        assert len(found) == 1, f"expected one {tool or self.spec.engine} run, got {found}"
        return found[0]

    # --- running the script ----------------------------------------------------

    def env(self, **overrides: str | None) -> dict[str, str]:
        env: dict[str, str | None] = {
            "PATH": f"{self.bin}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
            "HOME": str(self.home),
            "GIT_CONFIG_NOSYSTEM": "1",
            "MUTATION_BASE": "main",
            **self.spec.engine_env(self),
        }
        env.update(overrides)
        return {k: v for k, v in env.items() if v is not None}

    def run(
        self,
        *args: str,
        cwd: Path | None = None,
        script: Path | None = None,
        **env: str | None,
    ) -> subprocess.CompletedProcess[str]:
        script = script or self.spec.script
        # Without this, bash's own failure on a missing file would pass the tests that
        # expect the script to stop.
        assert script.is_file(), f"{script} does not exist"
        return subprocess.run(
            [BASH, str(script), *args],
            cwd=cwd or self.repo,
            env=self.env(**env),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def run_terminated(self, started: Path, **env: str | None) -> int:
        """Run the script, send SIGTERM to the script alone once the engine started, and give
        its exit code. The engine is killed afterwards, so it is the script's own trap that
        has to act on the signal."""
        script = self.spec.script
        assert script.is_file(), f"{script} does not exist"
        proc = subprocess.Popen(
            [BASH, str(script)],
            cwd=self.repo,
            env=self.env(**env),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 30
            while not started.exists():
                assert proc.poll() is None, "the script ended before the engine started"
                assert time.monotonic() < deadline, "the engine never started"
                time.sleep(0.05)
            os.kill(proc.pid, signal.SIGTERM)
            return proc.wait(timeout=30)
        finally:
            # The fake engine sleeps; never leave it behind, whatever the script did.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()

    def script_with_sha(self, sha: str) -> Path:
        """A copy of infection.sh, outside the repository, that pins `sha` as the PHAR's SHA-256."""
        text, count = SHA_LINE.subn(f'INFECTION_SHA256="{sha}"', INFECTION.script.read_text())
        assert count == 1
        copy = self.root / "pinned" / "infection.sh"
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(text)
        copy.chmod(0o755)
        return copy

    def run_phar(
        self, *args: str, sha: bytes = FAKE_PHAR, **env: str | None
    ) -> subprocess.CompletedProcess[str]:
        """Run without INFECTION_BIN, with a copy of the script that pins the SHA-256 of `sha`."""
        script = self.script_with_sha(sha256(sha))
        return self.run(*args, script=script, INFECTION_BIN=None, **env)

    def phar_dir_entries(self) -> list[Path]:
        return list(self.phar_dir.iterdir()) if self.phar_dir.exists() else []

    def pwned(self) -> list[Path]:
        return list(self.root.rglob("PWNED"))


def assert_nothing_to_mutate(sb: Sandbox, done: subprocess.CompletedProcess[str]) -> None:
    """The script exited 0 with one line, "nothing to mutate", and called no tool."""
    lines = done.stdout.splitlines()
    assert (done.returncode, len(lines), sb.calls()) == (0, 1, []), done.stderr
    assert "nothing to mutate" in lines[0]


# --- change scenarios ------------------------------------------------------------------

Scenario = Callable[[Sandbox], None]


def no_commit(sb: Sandbox) -> None:
    pass


def delete_line(sb: Sandbox) -> None:
    sb.write(sb.spec.main, sb.spec.main_text.replace(sb.spec.deleted_line, ""))


def committed_deletion(sb: Sandbox) -> None:
    delete_line(sb)
    sb.commit()


def deleted_file(sb: Sandbox) -> None:
    sb.git("rm", "-q", sb.spec.main)
    sb.commit()


def foreign_file_under_src(sb: Sandbox) -> None:
    sb.write(sb.spec.foreign_file, "VALUE = 1\n")
    sb.commit()


def file_outside_src(sb: Sandbox) -> None:
    sb.append(sb.spec.other_dir_file)
    sb.commit()


def file_under_a_nested_src(sb: Sandbox) -> None:
    sb.write(f"other/src/Nested.{sb.spec.ext}", sb.spec.new_file())
    sb.commit()


def backup_of_a_source_file(sb: Sandbox) -> None:
    sb.write(f"{sb.spec.main}.bak", sb.spec.main_text + sb.spec.added)
    sb.commit()


def binary_source_file(sb: Sandbox) -> None:
    # git counts no line in a binary file: numstat shows "-" for its added lines.
    (sb.repo / f"src/blob.{sb.spec.ext}").write_bytes(b"\x00\x01binary\x00\n")
    sb.commit()


def committed_line(sb: Sandbox) -> None:
    sb.append(sb.spec.main)
    sb.commit()


def uncommitted_line(sb: Sandbox) -> None:
    sb.append(sb.spec.main)


def staged_new_file(sb: Sandbox) -> None:
    name = f"src/Fresh.{sb.spec.ext}"
    sb.write(name, sb.spec.new_file())
    sb.git("add", name)


def nested_file_under_src(sb: Sandbox) -> None:
    sb.write(f"src/Sub/Deep.{sb.spec.ext}", sb.spec.new_file())
    sb.commit()


def modified_line(sb: Sandbox) -> None:
    sb.write(sb.spec.main, sb.spec.main_text.replace(*sb.spec.modified))
    sb.commit()


def line_of_plus_signs(sb: Sandbox) -> None:
    sb.append(sb.spec.main, sb.spec.plus_line)
    sb.commit()


def moved_unchanged(sb: Sandbox) -> None:
    (sb.repo / "src" / "Math").mkdir()
    sb.git("mv", sb.spec.main, f"src/Math/{Path(sb.spec.main).name}")
    sb.commit()


NOTHING_TO_MUTATE: list[Any] = [
    pytest.param(no_commit, id="no-change"),
    pytest.param(committed_deletion, id="deleted-line"),
    pytest.param(delete_line, id="uncommitted-deleted-line"),
    pytest.param(deleted_file, id="deleted-file"),
    pytest.param(foreign_file_under_src, id="other-language-file-under-src"),
    pytest.param(file_outside_src, id="source-file-outside-src"),
    pytest.param(file_under_a_nested_src, id="source-file-under-other-src"),
    pytest.param(backup_of_a_source_file, id="bak-file-under-src"),
    pytest.param(binary_source_file, id="binary-source-file-under-src"),
]

SOMETHING_TO_MUTATE: list[Any] = [
    pytest.param(committed_line, id="committed-line"),
    pytest.param(uncommitted_line, id="uncommitted-line"),
    pytest.param(staged_new_file, id="staged-new-file"),
    pytest.param(nested_file_under_src, id="nested-file-under-src"),
    pytest.param(modified_line, id="modified-line"),
    pytest.param(line_of_plus_signs, id="line-starting-with-plus"),
]
