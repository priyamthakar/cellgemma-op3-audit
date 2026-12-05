#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_XET_HIGH_PERFORMANCE=1
PY=.venv/bin/python
REV="6212145e0131d3744171739ea5232afc6aaa7c76"
BUNDLE="data/op3_raw_pc_pseudobulk"
DONOR="${1:-Donor 1}"
TAG="${2:-donor1}"
LOCAL_DEC="results_raw_pc/${TAG}_local_decoder_gt"
OUT="results_raw_pc/${TAG}_qlora_factorial"
REPO="${HF_SYNC_REPO:-unconfigured/cellgemma-op3-checkpoints}"
ALLOW_NEG_GATE="${ALLOW_NEG_GATE:-0}"
for ARG in "${@:3}"; do
  case "${ARG}" in
    --allow-negative-stage1-gate) ALLOW_NEG_GATE=1 ;;
    *) echo "Unknown extra argument: ${ARG}" >&2; exit 2 ;;
  esac
done

FROZEN_GATE="results_raw_pc/${TAG}_unseen_pinned/causal_calibrated_fold_local_tahoe/causal_control_summary.json"
if [[ ! -f "${FROZEN_GATE}" && "${TAG}" == "donor1" ]]; then
  FROZEN_GATE="results_raw_pc/donor1_unseen/causal_exactctrl_calibrated_fold_local_tahoe/causal_control_summary.json"
fi
if [[ ! -f "${FROZEN_GATE}" ]]; then
  echo "ERROR: Missing frozen gate summary: ${FROZEN_GATE}" >&2
  exit 1
fi
GATE_ARGS=(--frozen-gate-summary "${FROZEN_GATE}")
if [[ "${ALLOW_NEG_GATE}" == "1" ]]; then
  GATE_ARGS+=(--allow-negative-stage1-gate)
fi

mkdir -p "${OUT}"
ADAPTER_PATH="${OUT}/adapter/adapter"
ADAPTER_PROV="${OUT}/adapter/qlora_provenance.json"

if [[ ! -f "${ADAPTER_PATH}/adapter_config.json" && ! -f "${OUT}/adapter/checkpoint_latest/checkpoint_meta.json" ]]; then
  "${PY}" remote/hf_sync.py --repo-id "${REPO}" --local-dir "${OUT}" --path-in-repo "${OUT}" pull || true
fi

push_results() {
  rm -f "${OUT}/.hf_push_complete"
  "${PY}" remote/hf_sync.py \
    --repo-id "${REPO}" \
    --local-dir "${OUT}" \
    --path-in-repo "${OUT}" \
    --message "Add ${DONOR} 2x2 QLoRA x Local-Decoder factorial eval and causal gates" \
    push
  date -u +%FT%TZ > "${OUT}/.hf_push_complete"
}

if [[ -f "${ADAPTER_PATH}/adapter_config.json" && -f "${ADAPTER_PROV}" ]]; then
  "${PY}" - "${ADAPTER_PROV}" "${DONOR}" "${BUNDLE}" "${ADAPTER_PATH}" "${REV}" <<'PYTHON'
import json
import sys
from pathlib import Path
from src.cellgemma_client import sha256_file, validate_fold_artifact_provenance

path, expected_donor, bundle, adapter, rev = sys.argv[1:]
donor = json.loads(Path(path).read_text(encoding="utf-8-sig")).get("test_donor")
if donor != expected_donor:
    sys.exit(f"ERROR: Adapter donor mismatch: {donor!r}, expected {expected_donor!r}")
validate_fold_artifact_provenance(
    Path(adapter), "qlora", expected_donor, sha256_file(Path(bundle) / "op3_pseudobulk_bundle.npz"),
    expected_revision=rev,
)
PYTHON
  if [[ -f "${OUT}/causal_eval_4bit_qlora_op3_local/causal_control_summary.json" ]]; then
    push_results
    echo "JOB_QLORA_${TAG}_COMPLETE"
    exit 0
  fi
  echo "=== [${DONOR} QLoRA.1-3] Verified adapter exists at ${ADAPTER_PATH}; skipping training ==="
else
  rm -f "${OUT}/.hf_push_complete"
  if [[ ! -f "${OUT}/adapter/checkpoint_latest/checkpoint_meta.json" ]]; then
    echo "=== [${DONOR} QLoRA.1] Mandatory VRAM smoke test on longest example ==="
    "${PY}" scripts/02_train_op3_decoder_and_qlora.py \
      --mode qlora \
      --bundle-dir "${BUNDLE}" \
      --test-donor "${DONOR}" \
      --out-dir "${OUT}/smoke_test" \
      --revision "${REV}" \
      --epochs 2 --batch-size 1 --grad-accum 16 --lr 2e-4 --lora-r 16 \
      --min-abs-res 0.05 --max-target-genes 256 --max-seq-len 8192 \
      --seed 42 --vram-smoke-test "${GATE_ARGS[@]}"
  else
    echo "=== [${DONOR} QLoRA.1] Resuming from existing checkpoint_latest; skipping smoke test ==="
  fi

  echo "=== [${DONOR} QLoRA.2] 2-epoch 4-bit QLoRA training (every-step local + ~3-min HF resumable checkpoints) ==="
  "${PY}" scripts/02_train_op3_decoder_and_qlora.py \
    --mode qlora \
    --bundle-dir "${BUNDLE}" \
    --test-donor "${DONOR}" \
    --out-dir "${OUT}/adapter" \
    --revision "${REV}" \
    --epochs 2 --batch-size 1 --grad-accum 16 --lr 2e-4 --lora-r 16 \
    --min-abs-res 0.05 --max-target-genes 256 --max-seq-len 8192 \
    --checkpoint-every-steps "${CKPT_EVERY_STEPS:-1}" \
    --hf-push-every-steps "${HF_PUSH_EVERY_STEPS:-2}" \
    --resume-from-checkpoint \
    --hf-checkpoint-repo "${REPO}" --hf-checkpoint-prefix "${OUT}/adapter" \
    --seed 42 "${GATE_ARGS[@]}"

  echo "=== [${DONOR} QLoRA.3] Push trained adapter checkpoint immediately to private HF ==="
  "${PY}" remote/hf_sync.py \
    --repo-id "${REPO}" \
    --local-dir "${OUT}/adapter" \
    --path-in-repo "${OUT}/adapter" \
    --message "Add ${DONOR} 2-epoch 4-bit QLoRA Eq. M.8 adapter checkpoint" \
    push
fi

rm -f "${OUT}/.hf_push_complete"
echo "=== [${DONOR} QLoRA.4] Mandatory 4-bit base & 4-bit PEFT inference parity check ==="
CELLGEMMA_SDPA_MATH_ONLY="${INFER_SDPA_MATH_ONLY:-0}" "${PY}" scripts/00_verify_inference_parity.py \
  --bundle-dir "${BUNDLE}" \
  --revision "${REV}" \
  --n-steps 8 \
  --load-in-4bit \
  --out-json "${OUT}/parity_4bit_adapter_off.json"

CELLGEMMA_SDPA_MATH_ONLY="${INFER_SDPA_MATH_ONLY:-0}" "${PY}" scripts/00_verify_inference_parity.py \
  --bundle-dir "${BUNDLE}" \
  --revision "${REV}" \
  --n-steps 8 \
  --load-in-4bit \
  --lora-adapter "${ADAPTER_PATH}" \
  --out-json "${OUT}/parity_4bit_qlora_on.json"

echo "=== [${DONOR} QLoRA.5] 2x2 Factorial Eval: 4-bit Adapter-Off x {Tahoe, OP3-Local} ==="
CELLGEMMA_SDPA_MATH_ONLY="${INFER_SDPA_MATH_ONLY:-0}" "${PY}" scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "${BUNDLE}" \
  --out-dir "${OUT}/eval_4bit_off_tahoe" \
  --test-donor "${DONOR}" \
  --drug-subset unseen \
  --decoder tahoe \
  --mean-source fold_local \
  --revision "${REV}" \
  --load-in-4bit \
  --batch-size "${EVAL_BATCH_SIZE:-8}" \
  --max-new-tokens 2048 \
  --save-token-ids \
  --require-cuda \
  --hf-checkpoint-repo "${REPO}" \
  --hf-checkpoint-prefix "${OUT}/eval_4bit_off_tahoe" \
  --resume

CELLGEMMA_SDPA_MATH_ONLY="${INFER_SDPA_MATH_ONLY:-0}" "${PY}" scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "${BUNDLE}" \
  --out-dir "${OUT}/eval_4bit_off_op3_local" \
  --test-donor "${DONOR}" \
  --drug-subset unseen \
  --decoder custom \
  --custom-decoder-path "${LOCAL_DEC}" \
  --mean-source fold_local \
  --revision "${REV}" \
  --load-in-4bit \
  --reuse-stage1-jsonl "${OUT}/eval_4bit_off_tahoe/stage1_generations.jsonl" \
  --max-new-tokens 2048 \
  --save-token-ids \
  --overwrite

for ARM in eval_4bit_off_tahoe eval_4bit_off_op3_local; do
  "${PY}" remote/hf_sync.py \
    --repo-id "${REPO}" \
    --local-dir "${OUT}/${ARM}" \
    --path-in-repo "${OUT}/${ARM}" \
    --message "Add ${DONOR} factorial arm ${ARM}" \
    push
done

echo "=== [${DONOR} QLoRA.6] 2x2 Factorial Eval: 4-bit QLoRA-On x {Tahoe, OP3-Local} ==="
CELLGEMMA_SDPA_MATH_ONLY="${INFER_SDPA_MATH_ONLY:-0}" "${PY}" scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "${BUNDLE}" \
  --out-dir "${OUT}/eval_4bit_qlora_tahoe" \
  --test-donor "${DONOR}" \
  --drug-subset unseen \
  --decoder tahoe \
  --mean-source fold_local \
  --revision "${REV}" \
  --load-in-4bit \
  --lora-adapter "${ADAPTER_PATH}" \
  --batch-size "${EVAL_BATCH_SIZE:-8}" \
  --max-new-tokens 2048 \
  --save-token-ids \
  --require-cuda \
  --hf-checkpoint-repo "${REPO}" \
  --hf-checkpoint-prefix "${OUT}/eval_4bit_qlora_tahoe" \
  --resume

CELLGEMMA_SDPA_MATH_ONLY="${INFER_SDPA_MATH_ONLY:-0}" "${PY}" scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "${BUNDLE}" \
  --out-dir "${OUT}/eval_4bit_qlora_op3_local" \
  --test-donor "${DONOR}" \
  --drug-subset unseen \
  --decoder custom \
  --custom-decoder-path "${LOCAL_DEC}" \
  --mean-source fold_local \
  --revision "${REV}" \
  --load-in-4bit \
  --lora-adapter "${ADAPTER_PATH}" \
  --reuse-stage1-jsonl "${OUT}/eval_4bit_qlora_tahoe/stage1_generations.jsonl" \
  --max-new-tokens 2048 \
  --save-token-ids \
  --overwrite

for ARM in eval_4bit_qlora_tahoe eval_4bit_qlora_op3_local; do
  "${PY}" remote/hf_sync.py \
    --repo-id "${REPO}" \
    --local-dir "${OUT}/${ARM}" \
    --path-in-repo "${OUT}/${ARM}" \
    --message "Add ${DONOR} factorial arm ${ARM}" \
    push
done

echo "=== [${DONOR} QLoRA.7] Exact-control + 200-uniform Causal Gate on all 4 factorial cells ==="
for ARM in eval_4bit_off_tahoe eval_4bit_qlora_tahoe; do
  "${PY}" scripts/05_causal_control_and_baselines.py \
    --bundle-dir "${BUNDLE}" \
    --test-donor "${DONOR}" \
    --subset unseen_drugs \
    --pred-dir "${OUT}/${ARM}" \
    --decoder tahoe \
    --mean-source fold_local \
    --revision "${REV}" \
    --n-perms 20 --n-uniform-perms 200 --n-boot 1000 --seed 42 \
    --out-dir "${OUT}/causal_${ARM}"
done

for ARM in eval_4bit_off_op3_local eval_4bit_qlora_op3_local; do
  "${PY}" scripts/05_causal_control_and_baselines.py \
    --bundle-dir "${BUNDLE}" \
    --test-donor "${DONOR}" \
    --subset unseen_drugs \
    --pred-dir "${OUT}/${ARM}" \
    --decoder custom \
    --custom-decoder-path "${LOCAL_DEC}" \
    --mean-source fold_local \
    --revision "${REV}" \
    --n-perms 20 --n-uniform-perms 200 --n-boot 1000 --seed 42 \
    --out-dir "${OUT}/causal_${ARM}"
done

echo "=== [${DONOR} QLoRA.8] Push full factorial results to private HF repo ==="
push_results

echo "JOB_QLORA_${TAG}_COMPLETE"
