#!/usr/bin/env bash
# Replay four traces with a fixed 3.125 MiB L2 and detailed DRAM model.
# Only the DRAM clock varies; core, interconnect, and L2 clocks stay fixed.
set -euo pipefail

if (( $# > 1 )); then
  echo "Usage: $0 [RESULTS_DIRECTORY]" >&2
  exit 2
fi
results=${1:-results-bandwidth}
factors=(0.25 0.5 1 1.5 2)

if [[ -e "$results" ]]; then
  echo "Output directory exists: $results. Choose a new directory." >&2
  exit 2
fi
for factor in "${factors[@]}"; do
  if [[ ! -f "configs/dram-${factor}x.config" ]]; then
    echo "Missing configs/dram-${factor}x.config. Copy the updated starter configs." >&2
    exit 2
  fi
done

for workload in gemv gemm stencil copy; do
  for factor in "${factors[@]}"; do
    echo "Running $workload at ${factor}x DRAM clock with 3.125 MiB L2..."
    ./run.sh "$workload" "configs/dram-${factor}x.config" \
      "$results/$workload-dram-${factor}x"
  done
done

python3 summarize.py "$results"/*/simulation.log > "$results/summary.csv"
cat "$results/summary.csv"
echo "All 20 simulations completed. Results: $results/summary.csv"
