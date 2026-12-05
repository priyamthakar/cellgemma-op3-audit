#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_XET_HIGH_PERFORMANCE=1
PY=.venv/bin/python
REV="6212145e0131d3744171739ea5232afc6aaa7c76"
BUNDLE="data/op3_raw_pc_pseudobulk"
REPO="${HF_SYNC_REPO:-unconfigured/cellgemma-op3-checkpoints}"

run_donor_frozen() {
  local DONOR="$1"
  local TAG="$2"
  local LOCAL_DEC="results_raw_pc/${TAG}_local_decoder_gt"
  local OUT="results_raw_pc/${TAG}_unseen_pinned"
  mkdir -p "${OUT}"

  echo "=== [${DONOR}] Strict ZS Tahoe (unseen) ==="
  "${PY}" scripts/01_run_cellgemma_zeroshot.py \
    --bundle-dir "${BUNDLE}" \
    --out-dir "${OUT}/strict_zs_tahoe" \
    --test-donor "${DONOR}" \
    --drug-subset unseen \
    --decoder tahoe \
    --mean-source decoder_pretrained \
    --revision "${REV}" \
    --batch-size 16 \
    --max-new-tokens 2048 \
    --save-token-ids \
    --require-cuda \
    --resume

  echo "=== [${DONOR}] Calibrated Fold-Local Tahoe (unseen, generates Stage-1 once) ==="
  "${PY}" scripts/01_run_cellgemma_zeroshot.py \
    --bundle-dir "${BUNDLE}" \
    --out-dir "${OUT}/calibrated_fold_local_tahoe" \
    --test-donor "${DONOR}" \
    --drug-subset unseen \
    --decoder tahoe \
    --mean-source fold_local \
    --revision "${REV}" \
    --batch-size 16 \
    --max-new-tokens 2048 \
    --save-token-ids \
    --require-cuda \
    --resume

  local S1_CACHE="${OUT}/calibrated_fold_local_tahoe/stage1_generations.jsonl"

  echo "=== [${DONOR}] Decode Calibrated Fold-Local SciPlex, Parse, OP3-Local (reusing Stage-1) ==="
  for DEC in sciplex parse; do
    "${PY}" scripts/01_run_cellgemma_zeroshot.py \
      --bundle-dir "${BUNDLE}" \
      --out-dir "${OUT}/calibrated_fold_local_${DEC}" \
      --test-donor "${DONOR}" \
      --drug-subset unseen \
      --decoder "${DEC}" \
      --mean-source fold_local \
      --revision "${REV}" \
      --reuse-stage1-jsonl "${S1_CACHE}" \
      --max-new-tokens 2048 \
      --save-token-ids \
      --overwrite
  done

  "${PY}" scripts/01_run_cellgemma_zeroshot.py \
    --bundle-dir "${BUNDLE}" \
    --out-dir "${OUT}/calibrated_fold_local_op3_local" \
    --test-donor "${DONOR}" \
    --drug-subset unseen \
    --decoder custom \
    --custom-decoder-path "${LOCAL_DEC}" \
    --mean-source fold_local \
    --revision "${REV}" \
    --reuse-stage1-jsonl "${S1_CACHE}" \
    --max-new-tokens 2048 \
    --save-token-ids \
    --overwrite

  echo "=== [${DONOR}] Run exact-control + 200-uniform Causal Gate on all 5 arms ==="
  "${PY}" scripts/05_causal_control_and_baselines.py \
    --bundle-dir "${BUNDLE}" \
    --test-donor "${DONOR}" \
    --subset unseen_drugs \
    --pred-dir "${OUT}/strict_zs_tahoe" \
    --decoder tahoe \
    --mean-source decoder_pretrained \
    --revision "${REV}" \
    --n-perms 20 --n-uniform-perms 200 --n-boot 1000 --seed 42 \
    --out-dir "${OUT}/causal_strict_zs_tahoe"

  for DEC in tahoe sciplex parse; do
    "${PY}" scripts/05_causal_control_and_baselines.py \
      --bundle-dir "${BUNDLE}" \
      --test-donor "${DONOR}" \
      --subset unseen_drugs \
      --pred-dir "${OUT}/calibrated_fold_local_${DEC}" \
      --decoder "${DEC}" \
      --mean-source fold_local \
      --revision "${REV}" \
      --n-perms 20 --n-uniform-perms 200 --n-boot 1000 --seed 42 \
      --out-dir "${OUT}/causal_calibrated_fold_local_${DEC}"
  done

  "${PY}" scripts/05_causal_control_and_baselines.py \
    --bundle-dir "${BUNDLE}" \
    --test-donor "${DONOR}" \
    --subset unseen_drugs \
    --pred-dir "${OUT}/calibrated_fold_local_op3_local" \
    --decoder custom \
    --custom-decoder-path "${LOCAL_DEC}" \
    --mean-source fold_local \
    --revision "${REV}" \
    --n-perms 20 --n-uniform-perms 200 --n-boot 1000 --seed 42 \
    --out-dir "${OUT}/causal_calibrated_fold_local_op3_local"

  echo "=== [${DONOR}] Push to private HF repo ==="
  "${PY}" remote/hf_sync.py \
    --repo-id "${REPO}" \
    --local-dir "${OUT}" \
    --path-in-repo "${OUT}" \
    --message "Add pinned frozen unseen replication + causal gates for ${DONOR}" \
    push
}

run_donor_frozen "Donor 2" "donor2"
run_donor_frozen "Donor 3" "donor3"

echo "JOB2_COMPLETE"
