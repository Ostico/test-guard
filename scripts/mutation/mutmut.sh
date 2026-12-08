#!/usr/bin/env bash
# test-guard mutation script: mutmut.sh, version 1
#
# Runs mutmut (Python mutation testing) on the Python files a pull request adds lines to, for the
# mutation-report input of Test-Guard (https://github.com/Ostico/test-guard). When the pull
# request adds no Python line under the source directories, it prints one line and exits 0
# without a report: set Test-Guard's mutation-paths input, and Layer 0 reads that as SKIP.
#
# Settings (environment variables; arguments go to `mutmut run` unchanged):
#   MUTATION_BASE         the commit or ref the pull request starts from.
#                         Default: origin/$GITHUB_BASE_REF when that is set.
#   MUTATION_SOURCE       source directories, separated by spaces, tabs or newlines. Default: src
#   MUTATION_REPORT       the directory mutmut writes its results to (mutants_dir in
#                         [tool.mutmut], when set), deleted before the run so a stale result never
#                         stands in for one. Default: mutants. The script stops before
#                         deleting anything when the path is absolute, starts with '-', is '.',
#                         holds a '..' or '.git' segment, holds a source directory, or leads out
#                         of the repository through a symlink.
#   MUTMUT_MAX_CHILDREN   passed to mutmut as --max-children when set.
#
# mutmut 3.9 or later must be on PATH, and python3 too. mutmut reads the files to mutate only
# from only_mutate in pyproject.toml's [tool.mutmut] table, so the script sets that key for the
# run and puts pyproject.toml back as it was when it exits. The edit works line by line: an
# only_mutate whose array holds a comment with "]", a nested array in [tool.mutmut], or a
# [tool] table with dotted mutmut keys gives a file mutmut cannot read, and the run fails.
#
# Paths are relative to the root of the git repository of the working directory.
set -euo pipefail

die() {
    echo "mutmut.sh: $*" >&2
    exit 1
}

root="$(git rev-parse --show-toplevel)" || die "git rev-parse failed; run it inside a git repository"
cd "$root"

# Split on spaces, tabs and newlines (a YAML block gives one name per line); read never
# expands a name such as "*".
source_list="${MUTATION_SOURCE:-src}"
read -r -a sources <<< "${source_list//$'\n'/ }"

# The path without its trailing "/" and leading "./", so "./src/" compares equal to "src".
plain_path() {
    plain="$1"
    while [[ "$plain" == */ && "$plain" != / ]]; do plain="${plain%/}"; done
    while [[ "$plain" == ./* ]]; do plain="${plain#./}"; done
}

# A committed or stale result must never stand in for this run, even when the run stops on a
# setting below or nothing is mutated. It is deleted recursively, so it must stay inside the
# repository and away from .git and the sources.
report="${MUTATION_REPORT:-mutants}"
[[ "$report" != /* ]] || die "MUTATION_REPORT must be a relative path: $report"
# A report that starts with "-" would reach rm and find as an option.
[[ "$report" != -* ]] || die "MUTATION_REPORT must not start with '-': $report"
[[ "/$report/" != */../* ]] || die "MUTATION_REPORT must not hold a '..' segment: $report"
[[ "/$report/" != */.git/* ]] || die "MUTATION_REPORT must not hold a '.git' segment: $report"
# A trailing "/" would make rm follow a symlink to a directory and empty it.
plain_path "$report"
[[ "$plain" != . ]] || die "MUTATION_REPORT must not be '.': $report"
report="$plain"
for dir in ${sources[@]+"${sources[@]}"}; do
    plain_path "$dir"
    [[ "$plain/" != "$report/"* ]] || die "MUTATION_REPORT must not hold the source directory $dir: $report"
done
# A symlinked directory on the way could lead the delete out of the repository.
parent="$(dirname -- "$report")"
if [[ -d "$parent" ]]; then
    [[ "$(cd -- "$parent" && pwd -P)/" == "$(pwd -P)/"* ]] \
        || die "MUTATION_REPORT leads out of the repository: $report"
fi
rm -rf -- "$report"

base="${MUTATION_BASE:-${GITHUB_BASE_REF:+origin/$GITHUB_BASE_REF}}"
[[ -n "$base" ]] || die "set MUTATION_BASE to the commit or ref the pull request starts from"
# A base that starts with "-" would reach git as an option.
[[ "$base" != -* ]] || die "MUTATION_BASE must not start with '-': $base"

((${#sources[@]} > 0)) || die "MUTATION_SOURCE names no directory"
pathspecs=()
for dir in "${sources[@]}"; do
    pathspecs+=("${dir%/}/*.py")
done

# Rename detection off: a moved file that also changed is a new file for mutmut, as it has
# added lines for Test-Guard. The merge base is the base itself when there is none.
merge_base="$(git merge-base "$base" HEAD 2> /dev/null || echo "$base")"
# -z leaves names with quotes, backslashes or non-ASCII letters as they are. A failing diff
# (unknown base, broken checkout) is an error, never "nothing to mutate".
numstat="$(git diff --no-renames -z --numstat "$merge_base" -- "${pathspecs[@]}" | tr '\0' '\n')" \
    || die "git diff against $base failed"
# Each line: added, deleted, path ("-" counts for a binary file).
changed=()
while IFS=$'\t' read -r added _ path; do
    [[ "$added" =~ ^[1-9] ]] && changed+=("$path")
done <<< "$numstat"
if ((${#changed[@]} == 0)); then
    echo "No Python line added under ${sources[*]} since $base: nothing to mutate."
    exit 0
fi

version="$(mutmut --version 2> /dev/null)" || die "mutmut 3.9 or later is needed on PATH"
# "mutmut, version 3.10.0" gives major 3, minor 10.
if [[ ! "$version" =~ version\ ([0-9]+)\.([0-9]+) ]] \
    || ((BASH_REMATCH[1] < 3 || (BASH_REMATCH[1] == 3 && BASH_REMATCH[2] < 9))); then
    die "mutmut 3.9 or later is needed, found: $version"
fi

backup="$(mktemp "${TMPDIR:-/tmp}/pyproject.XXXXXX")"
log="$(mktemp "${TMPDIR:-/tmp}/mutmut.log.XXXXXX")"
# Until the backup is taken, only the temporary files are removed on exit.
trap 'rm -f "$backup" "$log"' EXIT
had_pyproject=0
if [[ -f pyproject.toml ]]; then
    had_pyproject=1
    cp -p pyproject.toml "$backup"
fi
restore() {
    if ((had_pyproject)); then
        cp -p "$backup" pyproject.toml
    else
        rm -f pyproject.toml
    fi
    rm -f "$backup" "$log"
}
trap restore EXIT

# only_mutate becomes the first key of [tool.mutmut]; an only_mutate already there is dropped
# for the run, as a second one would be a TOML error. Without the table, it is appended.
# mutmut matches only_mutate with fnmatch, so [, * and ? in a path are escaped as [[], [*], [?].
# -I keeps a module in the repository root (a json.py, say) from being imported.
python3 -I - "${changed[@]}" << 'EOF'
import json
import re
import sys
from pathlib import Path

toml = Path("pyproject.toml")
text = toml.read_text(encoding="utf-8") if toml.exists() else ""
paths = ", ".join(
    json.dumps(re.sub(r"([\[*?])", r"[\1]", path), ensure_ascii=False) for path in sys.argv[1:]
)
key = f"only_mutate = [{paths}]\n"
table = re.compile(r"\[\s*tool\s*\.\s*mutmut\s*\]\s*(#.*)?")
out, inside, skipping, found = [], False, False, False
for line in text.splitlines(keepends=True):
    stripped = line.strip()
    if skipping:
        skipping = "]" not in stripped
        continue
    if stripped.startswith("["):
        inside = table.fullmatch(stripped) is not None
        out.append(line)
        if inside:
            found = True
            out.append(key)
        continue
    if inside and re.match(r"only_mutate\s*=", stripped):
        skipping = "]" not in stripped
        continue
    out.append(line)
result = "".join(out)
if not found:
    if result and not result.endswith("\n"):
        result += "\n"
    result += ("\n" if result else "") + "[tool.mutmut]\n" + key
toml.write_text(result, encoding="utf-8")
EOF

args=(run)
[[ -z "${MUTMUT_MAX_CHILDREN:-}" ]] || args+=(--max-children "$MUTMUT_MAX_CHILDREN")
# Off a terminal, each spinner frame is a line (about 1000 per run). Show every 100th frame as
# progress, then the last two lines: the final tally and the speed. On a failure, print the
# full output too.
status=0
mutmut "${args[@]}" "$@" 2>&1 | tee "$log" | awk -v RS='[\r\n]+' '
    NR % 100 == 1 { print; fflush() }
    { prev = last; last = $0 }
    END { if (NR > 1 && NR % 100 != 2) print prev; if (NR % 100 != 1) print last }' \
    || status=$?
if ((status != 0)); then
    cat "$log"
    exit "$status"
fi

# Every changed file is in do_not_mutate, or has nothing mutmut can mutate: an empty .meta,
# which Layer 0 reads as a report with no mutants. mutmut writes its results directory on every
# run, so without one MUTATION_REPORT names the wrong directory.
if [[ -z "$(find "$report" -name '*.py.meta' -print 2> /dev/null | head -n 1)" ]]; then
    [[ -d "$report" ]] \
        || die "mutmut wrote nothing under $report: set MUTATION_REPORT to mutmut's results directory"
    meta="$report/${changed[0]}.meta"
    echo "mutmut wrote no .py.meta file: writing an empty $meta, which Layer 0 reads as a report with no mutants."
    mkdir -p -- "$(dirname -- "$meta")"
    : > "$meta"
fi
