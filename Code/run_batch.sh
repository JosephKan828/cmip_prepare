#!/usr/bin/env bash
# One independent Python process per configured CMIP run. Requires Bash 4.3+.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}
config="$here/models.json"
output=output/diagnostics
jobs=1
dry_run=0
filters=()
options=()

usage() {
    cat <<'EOF'
Usage: bash Code/run_batch.sh [options]
  --config FILE                  Default: Code/models.json
  --model ID --experiment ID --member ID  Optional exact filters, usable separately
  --years FIRST LAST             Override the inclusive analysis years
  --edge-days N                  Override filter edge trimming
  --save-prepared | --no-save-prepared
  --output-dir DIR               Parent for a new batch directory
  --jobs N                       Concurrent runs (default 1)
  --dry-run                      Check files and metadata without writing results
EOF
}

while (( $# )); do
    case "$1" in
        --config) config=${2:?Missing config file}; shift 2 ;;
        --output-dir) output=${2:?Missing output directory}; shift 2 ;;
        --jobs) jobs=${2:?Missing job count}; shift 2 ;;
        --model|--experiment|--member) filters+=("$1" "${2:?Missing identifier}"); shift 2 ;;
        --years) options+=("$1" "${2:?Missing first year}" "${3:?Missing last year}"); shift 3 ;;
        --edge-days) options+=("$1" "${2:?Missing edge length}"); shift 2 ;;
        --save-prepared|--no-save-prepared) options+=("$1"); shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ ! $jobs =~ ^[1-9][0-9]*$ ]]; then
    echo "--jobs must be a positive integer" >&2
    exit 2
fi

# Keep parallel jobs from each starting a full set of numerical threads.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
driver=("$python" -u "$here/run_diagnostics.py" --config "$config")
runs=$("${driver[@]}" --list-runs "${filters[@]}")
if (( dry_run )); then
    options+=(--dry-run)
else
    mkdir -p -- "$output"
    batch=$(mktemp -d "$output/batch_XXXXXXXX")
    mkdir -- "$batch/logs"
    options+=(--output-dir "$batch")
    echo "Batch directory: $batch"
fi

run_one() {
    local model=$1 experiment=$2 member=$3
    local key="${model}_${experiment}_${member}"
    local cmd=("${driver[@]}" --model "$model" --experiment "$experiment" --member "$member"
               "${options[@]}")
    echo "Starting $key"
    if (( dry_run )); then
        "${cmd[@]}" || { echo "Check failed: $key" >&2; return 1; }
    elif ! "${cmd[@]}" >"$batch/logs/$key.log" 2>&1; then
        echo "Failed $key (see $batch/logs/$key.log)" >&2
        return 1
    fi
    echo "Completed $key"
}

active=0
failed=0
total=0
wait_one() {
    if ! wait -n; then
        failed=$((failed + 1))
    fi
    active=$((active - 1))
}

while IFS=$'\t' read -r model experiment member; do
    run_one "$model" "$experiment" "$member" &
    active=$((active + 1))
    total=$((total + 1))
    if (( active >= jobs )); then wait_one; fi
done <<< "$runs"
while (( active )); do wait_one; done

echo "Completed $((total - failed)) of $total runs. Failed $failed."
if (( !dry_run && failed < total )); then
    printf 'Summarize successful runs with %q %q %q\n' "$python" "$here/summarize.py" "$batch"
fi
exit "$((failed > 0))"
