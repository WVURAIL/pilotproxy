#!/bin/bash
# A/B timing of PilotProxy kernel core 4.2.0 (pilotproxy eb6be8b) against core 6.0.0 (pilotproxy main) on the
# local GPU, idle (no correlator load). Each block runs one core in its own process; blocks alternate A, B, A, B.
#   idle:  NB_IDLE blocks per core, each 10 measurements of 50 frames per form and 500 single calls per form
#   paced: NB_PACED blocks per core, each seq_stat/n16 once per 41.94 ms frame for 30 s
# Results in raw/, status and GPU state per block in status.txt.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HOME/miniconda3/envs/rail/bin/python}
A=${A:-$HOME/code/pilotproxy-wt-time420} B=${B:-$HOME/code/pilotproxy-wt-time600}   # worktrees at eb6be8b and main, cuda/ built
NB_IDLE=${NB_IDLE:-8} NB_PACED=${NB_PACED:-6}
mkdir -p "$HERE/raw" && cd "$HERE/raw"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$HERE/status.txt"; }
gpu(){ nvidia-smi --query-gpu=clocks.gr,clocks.mem,power.draw,temperature.gpu,utilization.gpu,pstate \
       --format=csv,noheader | tr -d '\n'; echo -n " | load $(cut -d' ' -f1-3 /proc/loadavg)"; }
run(){ # tag tree mode args...
  local tag=$1 tree=$2; shift 2
  log "$tag begin  $(gpu)"
  PYTHONPATH=$tree/src "$PY" "$HERE/core_timing.py" "$1" "$tree/cuda/libpilotproxy.so" "$tag.json" "${@:2}" \
    > "$tag.log" 2>&1
  log "$tag end rc=$?  $(gpu)"
}
log start
for b in $(seq 1 "$NB_IDLE"); do
  run "idle_b${b}_A420" "$A" idle 10 500
  run "idle_b${b}_B600" "$B" idle 10 500
done
for b in $(seq 1 "$NB_PACED"); do
  run "paced_b${b}_A420" "$A" paced 30
  run "paced_b${b}_B600" "$B" paced 30
done
log done
