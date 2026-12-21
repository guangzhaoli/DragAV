#!/usr/bin/env bash
# Run all bundled examples or select one or more with --id.
set -euo pipefail
cd "$(dirname "$0")"
runner=(uv run python)
if [[ ${GPUS:-1} -gt 1 ]]; then
    runner=(uv run torchrun --standalone --nproc_per_node="$GPUS")
fi
exec "${runner[@]}" infer.py --demo --adapter weights/DragAV --output results/demo "$@"
