#! /bin/bash
#
# Compile each tutorial's requirements.in into the hash-pinned requirements.txt
# that pip installs. Every tracked requirements*.in file under tutorials/ is
# compiled into the .txt file of the same name next to it, for every platform.
# Current pins are kept unless the .in file no longer allows them. Dependabot
# runs the same compile when it updates a package, reading the options from the
# header of the compiled file.
#
# Usage:
#   brev/update-requirements.bash          Compile every requirements file.
#   brev/update-requirements.bash --check  Fail if a compiled file is missing or
#                                          out of date with its .in file.

set -eu -o pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO_ROOT}"

# Dependabot carries these options over from the header uv writes.
COMPILE_OPTIONS=(--universal --python-version 3.12 --generate-hashes)

CHECK=0
if [ "${1:-}" = "--check" ]; then
    CHECK=1
elif [ $# -gt 0 ]; then
    echo "Usage: $0 [--check]" >&2
    exit 2
fi

# Compile <directory>/<name>.in into <directory>/<name>.txt.
compile() {
    local directory=$1 name=$2
    (cd "${directory}" && uv pip compile --quiet "${name}.in" "${COMPILE_OPTIONS[@]}" --output-file "${name}.txt")
}

mapfile -t INPUTS < <(git ls-files -- 'tutorials/**/requirements*.in')
if [ "${#INPUTS[@]}" -eq 0 ]; then
    echo "No requirements*.in files found." >&2
    exit 1
fi

STATUS=0
for input in "${INPUTS[@]}"; do
    directory=$(dirname "${input}")
    name=$(basename "${input}" .in)
    output="${directory}/${name}.txt"

    if [ "${CHECK}" -eq 0 ]; then
        compile "${directory}" "${name}"
        echo "Updated ${output}"
        continue
    fi

    if [ ! -f "${output}" ]; then
        echo "✗ ${output} is missing; run: brev/update-requirements.bash" >&2
        STATUS=1
        continue
    fi
    # Compile a copy of the directory's requirements files, which the .in file
    # may reference with -r, and compare everything pip reads: requirements,
    # markers and hashes. Comments are skipped, since Dependabot may compile
    # with a uv version that words them differently.
    scratch=$(mktemp -d)
    cp "${directory}"/requirements*.in "${directory}"/requirements*.txt "${scratch}/"
    if compile "${scratch}" "${name}" \
        && diff -q <(grep -v '^ *#' "${output}") <(grep -v '^ *#' "${scratch}/${name}.txt") >/dev/null; then
        echo "✓ ${output}"
    else
        echo "✗ ${output} is out of date with ${input}; run: brev/update-requirements.bash" >&2
        STATUS=1
    fi
    rm -rf "${scratch}"
done

exit "${STATUS}"
