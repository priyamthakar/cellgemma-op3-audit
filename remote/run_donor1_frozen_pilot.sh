#!/usr/bin/env bash
# NOTE: Legacy pre-pinning script; superseded by run_job6_donor1_pinned.sh / run_job2_donors23_frozen.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .venv/bin/activate
export HF_XET_HIGH_PERFORMANCE=1

BUNDLE_DIR="${BUNDLE_DIR:-data/op3_raw_pc_pseudobulk}"
RESULTS_ROOT="${RESULTS_ROOT:-results_raw_pc}"
BATCH_SIZE="${BATCH_SIZE:-16}"
TEMPERATURE="${TEMPERATURE:-0.7}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
SEED="${SEED:-42}"
HF_SYNC_REPO="${HF_SYNC_REPO:-unconfigured/cellgemma-op3-checkpoints}"

sync_hf() {
  local msg="$1"
  if [[ -n "$HF_SYNC_REPO" ]]; then
    python remote/hf_sync.py push \
      --repo-id "$HF_SYNC_REPO" \
      --local-dir "$RESULTS_ROOT" \
      --path-in-repo "$RESULTS_ROOT" \
      --message "$msg" || echo "[hf_sync] WARNING: push failed for $msg (continuing)" >&2
  fi
}

OUT="$RESULTS_ROOT/donor1_unseen"
mkdir -p "$OUT"

echo "=== [1/4] Strict Zero-Shot (tahoe decoder + shipped tahoe mean, ZERO OP3 labels) ==="
python -u scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "$BUNDLE_DIR" \
  --out-dir "$OUT/strict_zs_tahoe" \
  --test-donor "Donor 1" \
  --split-role test \
  --drug-subset unseen \
  --decoder tahoe \
  --mean-source decoder_pretrained \
  --batch-size "$BATCH_SIZE" \
  --temperature "$TEMPERATURE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --seed "$SEED" \
  --require-cuda \
  --resume

sync_hf "Donor 1 unseen (104 strata): Strict Zero-Shot (tahoe) complete"

echo "=== [2/4] Causal Control Audit: Strict Zero-Shot (Matched vs 20-perm Reassigned) ==="
python -u scripts/05_causal_control_and_baselines.py \
  --bundle-dir "$BUNDLE_DIR" \
  --test-donor "Donor 1" \
  --subset unseen_drugs \
  --pred-dir "$OUT/strict_zs_tahoe" \
  --decoder tahoe \
  --mean-source decoder_pretrained \
  --n-perms 20 \
  --n-boot 1000 \
  --out-dir "$OUT/causal_strict_zs_tahoe"

sync_hf "Donor 1 unseen: Strict Zero-Shot causal control audit complete"

echo "=== [3/4] Target-Assay Calibrated (fold_local OP3 mean; generate Stage-1 ONCE, decode tahoe/sciplex/parse) ==="
python -u scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "$BUNDLE_DIR" \
  --out-dir "$OUT/calibrated_fold_local_tahoe" \
  --test-donor "Donor 1" \
  --split-role test \
  --drug-subset unseen \
  --decoder tahoe \
  --mean-source fold_local \
  --batch-size "$BATCH_SIZE" \
  --temperature "$TEMPERATURE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --seed "$SEED" \
  --require-cuda \
  --resume

for DEC in sciplex parse; do
  python -u scripts/01_run_cellgemma_zeroshot.py \
    --bundle-dir "$BUNDLE_DIR" \
    --out-dir "$OUT/calibrated_fold_local_${DEC}" \
    --test-donor "Donor 1" \
    --split-role test \
    --drug-subset unseen \
    --decoder "$DEC" \
    --mean-source fold_local \
    --reuse-stage1-jsonl "$OUT/calibrated_fold_local_tahoe/stage1_generations.jsonl" \
    --seed "$SEED"
done

sync_hf "Donor 1 unseen (104 strata): Target-Assay Calibrated (tahoe/sciplex/parse) complete"

echo "=== [4/4] Causal Control Audits: Target-Assay Calibrated (tahoe/sciplex/parse) ==="
for DEC in tahoe sciplex parse; do
  python -u scripts/05_causal_control_and_baselines.py \
    --bundle-dir "$BUNDLE_DIR" \
    --test-donor "Donor 1" \
    --subset unseen_drugs \
    --pred-dir "$OUT/calibrated_fold_local_${DEC}" \
    --decoder "$DEC" \
    --mean-source fold_local \
    --n-perms 20 \
    --n-boot 1000 \
    --out-dir "$OUT/causal_calibrated_fold_local_${DEC}"
done

sync_hf "Donor 1 unseen: ALL frozen pilot causal control audits complete"
echo "=== PILOT COMPLETE ==="
