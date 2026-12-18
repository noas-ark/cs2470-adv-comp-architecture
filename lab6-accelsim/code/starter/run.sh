#!/usr/bin/env bash
# Replay one prerecorded kernel on a CPU compute node.
set -euo pipefail
if [[ $# != 3 || ! "$1" =~ ^(gemv|gemm|stencil|copy|stencil-async|stencil-double)$ ]]; then
  echo "Usage: $0 {gemv|gemm|stencil|copy|stencil-async|stencil-double} CONFIG OUTPUT_DIRECTORY" >&2; exit 2
fi
: "${ACCEL_SIM_HOME:?Run source ~/169291/accel-sim/activate.sh first}"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo 'Start a compute shell first: srun -p general -c 4 --mem=16G --pty bash' >&2; exit 2
fi
config=$(realpath "$2")
case "$1" in
 gemv|gemm) trace_root=cache-bf16-v1 ;;
 copy) trace_root=copy-v1 ;;
 *) trace_root=stencil-v1 ;;
esac
trace=$(realpath "$ACCEL_SIM_HOME/traces/$trace_root/$1/kernelslist.g")
out=$3
if [[ -e "$out" ]]; then echo "Output exists: $out; choose a new directory." >&2; exit 2; fi
mkdir -p "$out"
cp "$config" "$out/gpgpusim.config"
cp configs/trace.config configs/config_hopper_islip.icnt "$out/"
printf '%s\n' "$trace" > "$out/trace-path.txt"
cd "$out"
start=$SECONDS
set +e
timeout --signal=TERM --kill-after=10s 1200s accel-sim -config gpgpusim.config -config trace.config -trace "$trace" > simulation.log 2>&1
status=$?
set -e
printf '%s\n' "$((SECONDS-start))" > host-seconds.txt
if [[ $status != 0 ]] || ! grep -q 'GPGPU-Sim: \*\*\* simulation thread exiting \*\*\*' simulation.log || grep -q 'break due to reaching the maximum' simulation.log || [[ $(grep -c '^kernel_name = ' simulation.log) != 1 ]]; then
 echo "Simulation incomplete (exit $status). Read $out/simulation.log." >&2; exit 1
fi
printf 'Complete; host elapsed seconds: %s\n' "$((SECONDS-start))"
grep -E '^gpu_tot_(sim_cycle|sim_insn|ipc)\s*=' simulation.log | tail -3
