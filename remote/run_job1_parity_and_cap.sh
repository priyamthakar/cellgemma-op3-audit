#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_XET_HIGH_PERFORMANCE=1
PY=.venv/bin/python
REV="6212145e0131d3744171739ea5232afc6aaa7c76"
BUNDLE="data/op3_raw_pc_pseudobulk"
PILOT_IDS="${BUNDLE}/donor1_cap_pilot_strata.json"
OUT="results_raw_pc/job1_parity_and_cap"
REPO="${HF_SYNC_REPO:-unconfigured/cellgemma-op3-checkpoints}"

mkdir -p "${OUT}"
echo "=== [Job 1.1] Greedy KV-cache vs uncached inference parity check ==="
"${PY}" scripts/00_verify_inference_parity.py \
  --bundle-dir "${BUNDLE}" \
  --revision "${REV}" \
  --n-steps 8 \
  --out-json "${OUT}/bf16_parity.json"

echo "=== [Job 1.2] Paired 8192-cap pilot: Strict ZS Tahoe (16 strata) ==="
"${PY}" scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "${BUNDLE}" \
  --out-dir "${OUT}/strict_zs_tahoe_cap8192" \
  --test-donor "Donor 1" \
  --drug-subset unseen \
  --stratum-ids-file "${PILOT_IDS}" \
  --decoder tahoe \
  --mean-source decoder_pretrained \
  --revision "${REV}" \
  --batch-size 16 \
  --max-new-tokens 8192 \
  --save-token-ids \
  --require-cuda \
  --resume

echo "=== [Job 1.3] Paired 8192-cap pilot: Calibrated Fold-Local Tahoe (16 strata) ==="
"${PY}" scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "${BUNDLE}" \
  --out-dir "${OUT}/calibrated_fold_local_tahoe_cap8192" \
  --test-donor "Donor 1" \
  --drug-subset unseen \
  --stratum-ids-file "${PILOT_IDS}" \
  --decoder tahoe \
  --mean-source fold_local \
  --revision "${REV}" \
  --batch-size 16 \
  --max-new-tokens 8192 \
  --save-token-ids \
  --require-cuda \
  --resume

echo "=== [Job 1.4] Evaluate paired 2048/4096/8192 cap trajectories ==="
"${PY}" scripts/06_eval_cap_sensitivity.py \
  --bundle-dir "${BUNDLE}" \
  --stage1-jsonl "${OUT}/strict_zs_tahoe_cap8192/stage1_generations.jsonl" \
  --test-donor "Donor 1" \
  --stratum-ids-file "${PILOT_IDS}" \
  --revision "${REV}" \
  --decoder tahoe \
  --mean-source decoder_pretrained \
  --caps 2048 4096 8192 \
  --out-dir "${OUT}/eval_strict_zs_tahoe"

"${PY}" scripts/06_eval_cap_sensitivity.py \
  --bundle-dir "${BUNDLE}" \
  --stage1-jsonl "${OUT}/calibrated_fold_local_tahoe_cap8192/stage1_generations.jsonl" \
  --test-donor "Donor 1" \
  --stratum-ids-file "${PILOT_IDS}" \
  --revision "${REV}" \
  --decoder tahoe \
  --mean-source fold_local \
  --caps 2048 4096 8192 \
  --out-dir "${OUT}/eval_calibrated_fold_local_tahoe"

echo "=== [Job 1.5] Push Job 1 results to private HF repo ==="
"${PY}" remote/hf_sync.py \
  --repo-id "${REPO}" \
  --local-dir "${OUT}" \
  --path-in-repo "${OUT}" \
  --message "Add Job 1 BF16 parity check and paired 8192-cap pilot results" \
  push

echo "JOB1_COMPLETE"
