#!/usr/bin/env bash
# Autonomous, Wi-Fi-disconnect-proof A100 campaign supervisor.
# Runs completely detached via `setsid nohup` on the remote host.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_XET_HIGH_PERFORMANCE=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

JOB2_PID="${1:-}"
ALLOW_NEG_GATE_FLAG=""
for ARG in "${@:2}"; do
  case "${ARG}" in
    --allow-negative-stage1-gate) ALLOW_NEG_GATE_FLAG="--allow-negative-stage1-gate" ;;
    *) echo "Unknown extra argument: ${ARG}" >&2; exit 2 ;;
  esac
done
mkdir -p results_raw_pc

log() {
  echo "[CHAIN $(date -u +%FT%TZ)] $*"
}

wait_for_pid() {
  local pid="$1"
  if [[ -n "${pid}" ]]; then
    log "Waiting for existing Job 2 PID=${pid} to exit cleanly..."
    while kill -0 "${pid}" 2>/dev/null; do
      sleep 30
    done
    log "PID=${pid} has exited."
  fi
}

wait_for_free_vram() {
  local need_mib="${1:-42000}"
  while true; do
    local free_mib
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    if [[ -n "${free_mib}" && "${free_mib}" -ge "${need_mib}" ]]; then
      log "GPU free VRAM=${free_mib} MiB >= ${need_mib} MiB required. Proceeding."
      return 0
    fi
    log "GPU free VRAM=${free_mib:-0} MiB < ${need_mib} MiB required; sleeping 60s..."
    sleep 60
  done
}

log "=== Autonomous CellGemma Campaign Supervisor Started (PID=$$) ==="
wait_for_pid "${JOB2_PID}"

if ! grep -q "JOB2_COMPLETE" results_raw_pc/job2_donors23_frozen.log 2>/dev/null &&
   [[ ! -f results_raw_pc/donor2_unseen_pinned/causal_calibrated_fold_local_op3_local/causal_control_summary.json ||
      ! -f results_raw_pc/donor3_unseen_pinned/causal_calibrated_fold_local_op3_local/causal_control_summary.json ]]; then
  log "Job 2 did not reach JOB2_COMPLETE; resuming run_job2_donors23_frozen.sh..."
  wait_for_free_vram 30000
  bash remote/run_job2_donors23_frozen.sh >> results_raw_pc/job2_donors23_frozen.log 2>&1
fi
log "Confirmed Job 2 completion."

run_qlora_job() {
  local number="$1" job="$2"
  local out="results_raw_pc/donor${number}_qlora_factorial"
  local summary="${out}/causal_eval_4bit_qlora_op3_local/causal_control_summary.json"
  if [[ -f "${summary}" && -f "${out}/.hf_push_complete" ]]; then
    log "[SKIP] Donor ${number} QLoRA factorial already complete."
    return
  fi
  log "=== Starting Job ${job}: Donor ${number} QLoRA + 2x2 Factorial ==="
  if [[ ! -f "${summary}" || ! -f "${out}/adapter/adapter/adapter_config.json" ||
        ! -f "${out}/adapter/qlora_provenance.json" ]]; then
    wait_for_free_vram 26000
  fi
  bash remote/run_qlora_donor.sh "Donor ${number}" "donor${number}" ${ALLOW_NEG_GATE_FLAG} 2>&1 |
    tee "results_raw_pc/job${job}_donor${number}_qlora.log"
}

# Job 6 FIRST (~38m): Donor 1 fresh pinned-SHA frozen replication (locks 100% uniform 3-donor frozen primary tables!)
JOB6_OUT="results_raw_pc/donor1_unseen_pinned"
JOB6_SUMMARY="${JOB6_OUT}/causal_calibrated_fold_local_op3_local/causal_control_summary.json"
if [[ ! -f "${JOB6_SUMMARY}" || ! -f "${JOB6_OUT}/.hf_push_complete" ]]; then
  log "=== Starting Job 6 (Priority 1): Donor 1 Pinned Frozen Replication ==="
  if [[ ! -f "${JOB6_SUMMARY}" ]]; then
    wait_for_free_vram 35000
  fi
  bash remote/run_job6_donor1_pinned.sh 2>&1 | tee results_raw_pc/job6_donor1_pinned.log
else
  log "[SKIP] Donor 1 Pinned Frozen Replication already complete."
fi

run_qlora_job 1 4
run_qlora_job 2 5a
run_qlora_job 3 5b

log "ALL_CAMPAIGN_COMPLETE" | tee results_raw_pc/ALL_CAMPAIGN_COMPLETE.txt
