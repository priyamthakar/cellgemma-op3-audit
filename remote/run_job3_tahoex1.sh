#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_XET_HIGH_PERFORMANCE=1
PY_TX1=.venv_tahoex1/bin/python
PY_MAIN=.venv/bin/python
BUNDLE="data/op3_raw_pc_pseudobulk"
OUT="results_raw_pc/tahoex1_control"
EMB_CACHE="${OUT}/tx1_ctrl_embeddings.npz"
GENE_MAP="${OUT}/hgnc_to_ensembl.json"
REPO="${HF_SYNC_REPO:-unconfigured/cellgemma-op3-checkpoints}"

mkdir -p "${OUT}"

echo "=== [Job 3.1] Compute & cache 24 Tahoe-x1 Tx1-70M control embeddings once ==="
"${PY_TX1}" scripts/04_run_tahoex1_control.py \
  --bundle-dir "${BUNDLE}" \
  --out-dir "${OUT}/donor1_unseen_tx1" \
  --test-donor "Donor 1" \
  --mode tahoex1 \
  --feature-mode tx1_emb \
  --drug-subset unseen \
  --gene-map-json "${GENE_MAP}" \
  --save-ctrl-emb "${EMB_CACHE}" \
  --attn-impl auto \
  --batch-size 8

echo "=== [Job 3.2] Reuse cached Tx1-70M embeddings across Donors 1, 2, 3 (unseen & seen) ==="
for PAIR in "Donor 1:donor1" "Donor 2:donor2" "Donor 3:donor3"; do
  DONOR="${PAIR%%:*}"
  TAG="${PAIR##*:}"
  for SUB in unseen seen; do
    if [[ "${TAG}" == "donor1" && "${SUB}" == "unseen" ]]; then
      continue
    fi
    "${PY_TX1}" scripts/04_run_tahoex1_control.py \
      --bundle-dir "${BUNDLE}" \
      --out-dir "${OUT}/${TAG}_${SUB}_tx1" \
      --test-donor "${DONOR}" \
      --mode tahoex1 \
      --feature-mode tx1_emb \
      --drug-subset "${SUB}" \
      --gene-map-json "${GENE_MAP}" \
      --precomputed-ctrl-emb "${EMB_CACHE}"
  done
done

echo "=== [Job 3.3] Run matched raw-expression comparator across Donors 1, 2, 3 (unseen & seen) ==="
for PAIR in "Donor 1:donor1" "Donor 2:donor2" "Donor 3:donor3"; do
  DONOR="${PAIR%%:*}"
  TAG="${PAIR##*:}"
  for SUB in unseen seen; do
    "${PY_TX1}" scripts/04_run_tahoex1_control.py \
      --bundle-dir "${BUNDLE}" \
      --out-dir "${OUT}/${TAG}_${SUB}_expr_raw" \
      --test-donor "${DONOR}" \
      --mode tahoex1 \
      --feature-mode expr_pca_or_raw \
      --drug-subset "${SUB}"
  done
done

echo "=== [Job 3.4] Push Tahoe-x1 control results to private HF repo ==="
"${PY_MAIN}" remote/hf_sync.py \
  --repo-id "${REPO}" \
  --local-dir "${OUT}" \
  --path-in-repo "${OUT}" \
  --message "Add Phase 4 Tahoe-x1 Tx1-70M + matched raw-expr Ridge controls across Donors 1-3" \
  push

echo "JOB3_COMPLETE"
