#!/usr/bin/env bash
# Run the four foreground experiments with optional data, output and device arguments.
set -euo pipefail

if (( $# > 3 )); then
    echo "bash scripts/reproduce.sh [data_root] [output_root] [device]" >&2
    exit 2
fi

data=${1:-./data}
outputs=${2:-./outputs}
device=${3:-cuda:0}
weights=()
if [[ -n ${SONATA_CHECKPOINT:-} ]]; then
    weights=(--checkpoint "$SONATA_CHECKPOINT")
fi

for dataset in scannet matterport; do
    inputs=(--dataset "$dataset" --data-root "$data")
    python -m raser3d extract "${inputs[@]}" --device "$device" "${weights[@]}"
    for unit in point superpoint; do
        echo "Running $dataset $unit"
        args=("${inputs[@]}" --unit "$unit" --output-root "$outputs")
        python -m raser3d build "${args[@]}"
        python -m raser3d resample "${args[@]}" --device "$device"
        python -m raser3d restore "${args[@]}" --device "$device" --split val
        python -m raser3d evaluate "${args[@]}" --device "$device" --split val \
            --output-json "$outputs/metrics/${dataset}_${unit}.json"
    done
done
