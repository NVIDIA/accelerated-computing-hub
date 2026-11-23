#! /bin/bash
#
# Keep each tutorial's pip requirements files in sync with its uv.lock.
#
# EXPORTS below lists every exported file and the `uv export` arguments that
# produce it. The list lives here rather than in the exported files, so the
# files are never executed and none can drop out of the check.
#
# Usage:
#   brev/update-lock-exports.bash          Regenerate the exported files.
#   brev/update-lock-exports.bash --check  Fail if a uv.lock is out of date with
#                                          its pyproject.toml, or an exported
#                                          file is out of date with its uv.lock.
#   brev/update-lock-exports.bash --list   Print the exported files, one per line.

set -eu -o pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO_ROOT}"

# Each entry is "<exported file>|<uv export arguments>". uv export runs from the
# exported file's directory, so relative --project paths resolve from there.
# Every tracked uv.lock must be the source of at least one entry.
EXPORTS=(
    "tutorials/accelerated-python/requirements.txt|--frozen --no-emit-project"
    "tutorials/cuda-cpp/requirements.txt|--frozen --no-emit-project"
    "tutorials/newton/notebooks/newton/requirements.lock.txt|--frozen --no-emit-project"
    "tutorials/nvmath-python/requirements.txt|--frozen --no-emit-project"
    "tutorials/sim2real-blogs/notebooks/mujoco/requirements.lock.txt|--frozen --no-emit-project"
    "tutorials/sim2real-blogs/brev/requirements.txt|--frozen --no-emit-project --project ../notebooks/mujoco --all-groups"
    "tutorials/warp/requirements.txt|--frozen --no-emit-project"
)

CHECK=0
if [ "${1:-}" = "--check" ]; then
    CHECK=1
elif [ "${1:-}" = "--list" ]; then
    for entry in "${EXPORTS[@]}"; do
        echo "${entry%%|*}"
    done
    exit 0
elif [ $# -gt 0 ]; then
    echo "Usage: $0 [--check | --list]" >&2
    exit 2
fi

STATUS=0

# The uv project an entry exports from, relative to the repository root.
export_project() {
    local directory=$1
    shift
    local project=${directory}
    while [ $# -gt 0 ]; do
        if [ "$1" = "--project" ]; then
            project=$(realpath --relative-to=. "${directory}/$2")
        fi
        shift
    done
    echo "${project}"
}

declare -A EXPORTED_PROJECTS=()
for entry in "${EXPORTS[@]}"; do
    file=${entry%%|*}
    read -r -a args <<< "${entry#*|}"
    EXPORTED_PROJECTS[$(export_project "$(dirname "${file}")" "${args[@]}")]=1
done

if [ "${CHECK}" -eq 1 ]; then
    while IFS= read -r lock; do
        project=$(dirname "${lock}")
        if [ -z "${EXPORTED_PROJECTS[${project}]:-}" ]; then
            echo "✗ ${lock} has no entry in EXPORTS in $0" >&2
            STATUS=1
        fi
        if ! uv lock --check --quiet --project "${project}"; then
            echo "✗ ${lock} is out of date with ${project}/pyproject.toml; run: (cd ${project} && uv lock)" >&2
            STATUS=1
        fi
    done < <(git ls-files -- '*/uv.lock')
fi

for entry in "${EXPORTS[@]}"; do
    file=${entry%%|*}
    read -r -a args <<< "${entry#*|}"
    directory=$(dirname "${file}")
    output=$(basename "${file}")

    if [ "${CHECK}" -eq 1 ]; then
        if [ ! -f "${file}" ]; then
            echo "✗ ${file} is missing; run: brev/update-lock-exports.bash" >&2
            STATUS=1
            continue
        fi
        expected=$(mktemp)
        (cd "${directory}" && uv export "${args[@]}" --quiet -o "${expected}")
        # uv records the command on line 2, including the temporary output path.
        # Put back the header a regular export writes, then compare every line,
        # so the checked-in file cannot carry anything the lock did not produce.
        header="#    uv export ${args[*]} -o ${output}"
        if ! diff -q "${file}" <(sed "2c\\${header}" "${expected}") >/dev/null; then
            echo "✗ ${file} is out of date with its uv.lock; run: brev/update-lock-exports.bash" >&2
            STATUS=1
        else
            echo "✓ ${file}"
        fi
        rm -f "${expected}"
    else
        (cd "${directory}" && uv export "${args[@]}" --quiet -o "${output}")
        echo "Updated ${file}"
    fi
done

exit "${STATUS}"
