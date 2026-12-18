#!/usr/bin/env bash
# Run GEMV, GEMM, and stencil at eight L2 capacities (24 CPU simulations).
set -euo pipefail

if (( $# > 1 )); then
  echo "Usage: $0 [RESULTS_DIRECTORY]" >&2
  exit 2
fi
results=${1:-results}
sizes=(0.78125 1.5625 3.125 6.25 12.5 25 50 100)

# Keep this sweep separate from older three-point runs and partial results.
if [[ -e "$results" ]]; then
  echo "Output directory exists: $results. Use $0 RESULTS_DIRECTORY with a new directory." >&2
  exit 2
fi

# Check all inputs before starting.
for size in "${sizes[@]}"; do
  if [[ ! -f "configs/l2-${size}MiB.config" ]]; then
    echo "Missing configs/l2-${size}MiB.config. Copy the updated starter configs." >&2
    exit 2
  fi
done

for workload in gemv gemm stencil; do
  for size in "${sizes[@]}"; do
    echo "Running $workload with $size MiB L2..."
    ./run.sh "$workload" "configs/l2-${size}MiB.config" "$results/$workload-${size}MiB"
  done
done
echo "All 24 simulations completed. Results: $results/"
