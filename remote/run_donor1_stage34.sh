#!/usr/bin/env bash
# NOTE: Legacy pre-pinning script; superseded by run_job6_donor1_pinned.sh / run_job2_donors23_frozen.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .venv/bin/activate
export HF_XET_HIGH_PERFORMANCE=1

BUNDLE_DIR="data/op3_raw_pc_pseudobulk"
OUT="results_raw_pc/donor1_unseen"
mkdir -p "$OUT"

echo "=== [3/4] Target-Assay Calibrated (fold_local OP3 mean; generate Stage-1 ONCE, decode tahoe/sciplex/parse) ==="
python -u scripts/01_run_cellgemma_zeroshot.py \
  --bundle-dir "$BUNDLE_DIR" \
  --out-dir "$OUT/calibrated_fold_local_tahoe" \
  --test-donor "Donor 1" \
  --split-role test \
  --drug-subset unseen \
  --decoder tahoe \
  --mean-source fold_local \
  --batch-size 16 \
  --temperature 0.7 \
  --max-new-tokens 2048 \
  --seed 42 \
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
    --seed 42
done

REPO="${HF_SYNC_REPO:-unconfigured/cellgemma-op3-checkpoints}"
python remote/hf_sync.py push \
  --repo-id "$REPO" \
  --local-dir results_raw_pc \
  --path-in-repo results_raw_pc \
  --message "Donor 1 unseen: Target-Assay Calibrated (tahoe/sciplex/parse) complete"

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

python remote/hf_sync.py push \
  --repo-id "$REPO" \
  --local-dir results_raw_pc \
  --path-in-repo results_raw_pc \
  --message "Donor 1 unseen: ALL frozen pilot causal control audits complete"

echo "=== STAGES 3-4 COMPLETE ==="
