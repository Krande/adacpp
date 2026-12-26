#!/usr/bin/env bash
# Run several commands at the same time, and print each one's output in one piece when all have ended. Exits 1 when any of
# them fails, after the others have run to their end too.
#
#   bash tools/side_by_side.sh [-j N] "bash tests/fea/run.sh" "bash tests/cad/run.sh -fsanitize=address,undefined"
#
# -j N: at most N of them at a time. Each command is a line of bash, run from the root of the repository.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

most=0
if [[ "${1:-}" == -j ]]; then
    most="${2:-}"
    [[ "$most" =~ ^[1-9][0-9]*$ ]] || { echo "-j takes a number, not '$most'" >&2; exit 2; }
    shift 2
fi
(($#)) || { echo "usage: $0 [-j N] '<command>'..." >&2; exit 2; }

logs=$(mktemp -d) || exit 1
trap 'rm -rf "$logs"' EXIT

for i in $(seq 1 $#); do
    while ((most && $(jobs -rp | wc -l) >= most)); do
        wait -n
    done
    (
        start=$SECONDS
        bash -c "${!i}" </dev/null
        # Written last: a command that was killed with this shell leaves none, and counts as failed.
        echo "$? $((SECONDS - start))" >"$logs/$i.end"
    ) >"$logs/$i" 2>&1 &
done
wait

failed=0
summary=()
for i in $(seq 1 $#); do
    code="" seconds="?"
    [[ -f "$logs/$i.end" ]] && read -r code seconds <"$logs/$i.end"
    if [[ "$code" == 0 ]]; then
        summary+=("ok      ${seconds} s  ${!i}")
        # GitHub folds a group in its log, so only what passed goes into one.
        echo "${GITHUB_ACTIONS:+::group::}${!i}"
        cat "$logs/$i"
        [[ -z "${GITHUB_ACTIONS:-}" ]] || echo "::endgroup::"
    else
        failed=1
        summary+=("FAILED  ${seconds} s  ${!i} (exit code ${code:-unknown})")
        echo "FAILED: ${!i}"
        cat "$logs/$i"
    fi
done
printf '%s\n' "${summary[@]}"
exit "$failed"
