#!/usr/bin/env bash
# NOTE: Legacy pre-pinning script; superseded by run_job6_donor1_pinned.sh / run_job2_donors23_frozen.sh.
set -euo pipefail
CELLGEMMA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CELLGEMMA_ROOT"
BUNDLE_DIR="${BUNDLE_DIR:-data/op3_pseudobulk}"
RESULTS_ROOT="${RESULTS_ROOT:-results}"
BATCH_SIZE="${BATCH_SIZE:-8}"
TEMPERATURE="${TEMPERATURE:-0.7}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8192}"
QLORA_EPOCHS="${QLORA_EPOCHS:-2}"
QLORA_BATCH_SIZE="${QLORA_BATCH_SIZE:-1}"
QLORA_GRAD_ACCUM="${QLORA_GRAD_ACCUM:-16}"
SEED="${SEED:-42}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-0}"
HF_SYNC_REPO="${HF_SYNC_REPO:-}"

sync_hf() {
  local msg="$1"
  if [[ -n "$HF_SYNC_REPO" ]]; then
    python remote/hf_sync.py push --repo-id "$HF_SYNC_REPO" --local-dir "$RESULTS_ROOT" --path-in-repo "$RESULTS_ROOT" --message "$msg" || echo "[hf_sync] WARNING: sync failed for $msg (continuing run)" >&2
  fi
}

run_fold() {
  local donor="$1" tag="$2" out="$RESULTS_ROOT/$2"
  mkdir -p "$out"
  local infer_extra=()
  if [[ "$LOAD_IN_4BIT" == "1" ]]; then
    infer_extra+=(--load-in-4bit)
  fi
  local infer=(python scripts/01_run_cellgemma_zeroshot.py --bundle-dir "$BUNDLE_DIR" --test-donor "$donor" --batch-size "$BATCH_SIZE" --temperature "$TEMPERATURE" --max-new-tokens "$MAX_NEW_TOKENS" --seed "$SEED" --require-cuda --resume "${infer_extra[@]}")
  local train=(python scripts/02_train_op3_decoder_and_qlora.py --bundle-dir "$BUNDLE_DIR" --test-donor "$donor" --seed "$SEED")
  local dirs=()

  # Phase 2A: 10-stratum smoke test + verification gate
  "${infer[@]}" --split-role test --decoder tahoe --mean-source fold_local --limit 10 --out-dir "$out/smoke"
  python - "$out/smoke" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
p = Path(sys.argv[1]); z = np.load(p/'predictions.npz', allow_pickle=False)
s = json.loads((p/'run_summary.json').read_text())
assert s['split_role'] == 'test' and s['n_strata'] == 10, 'Smoke requires 10 strata'
assert all(np.isfinite(z[k]).all() for k in ('pred_expr', 'pred_lfc', 'true_lfc')), 'Nonfinite smoke predictions'
assert (z['n_up_parsed']+z['n_down_parsed']).sum() > 0, 'No Stage-1 genes parsed'
print(f"10-stratum smoke passed | avg_sec={s['avg_sec_per_stratum']:.2f}s | mean_up={s['mean_up_parsed']:.1f} | mean_down={s['mean_down_parsed']:.1f} | peak_vram={s['peak_vram_gb']:.2f} GB")
PY
  python scripts/03_audit_vs_baselines.py --bundle-dir "$BUNDLE_DIR" --pred-dirs "$out/smoke" --allow-partial --n-boot 20 --out-dir "$out/smoke_audit"

  # Phase 2B: fold_local prompts are identical across decoders -> generate Stage-1 ONCE and reuse
  "${infer[@]}" --split-role test --decoder tahoe --mean-source fold_local --out-dir "$out/zs_tahoe_fold_local"
  dirs+=("$out/zs_tahoe_fold_local")
  local decoder
  for decoder in sciplex parse; do
    "${infer[@]}" --split-role test --decoder "$decoder" --mean-source fold_local \
      --reuse-stage1-jsonl "$out/zs_tahoe_fold_local/stage1_generations.jsonl" --out-dir "$out/zs_${decoder}_fold_local"
    dirs+=("$out/zs_${decoder}_fold_local")
  done

  # Optional pretrained-mean ablations (RUN_PRETRAINED_MEAN=1 by default on Donor 1 per PROTOCOL_LOCK)
  if [[ "${RUN_PRETRAINED_MEAN:-1}" == "1" ]]; then
    for decoder in tahoe sciplex parse; do
      "${infer[@]}" --split-role test --decoder "$decoder" --mean-source decoder_pretrained --out-dir "$out/zs_${decoder}_decoder_pretrained"
      dirs+=("$out/zs_${decoder}_decoder_pretrained")
    done
  fi
  sync_hf "${donor}: Phase 2B zero-shot complete"

  # Phase 3A: strictly fold-local Stage-1 train generation + Stage-2 ExpressionDecoder refit
  "${infer[@]}" --split-role train --decoder tahoe --mean-source fold_local --out-dir "$out/train_stage1_base"
  "${train[@]}" --mode decoder --train-stage1-jsonl "$out/train_stage1_base/stage1_generations.jsonl" --out-dir "$out/decoder_base"
  "${infer[@]}" --split-role test --decoder custom --custom-decoder-path "$out/decoder_base" --mean-source fold_local \
    --reuse-stage1-jsonl "$out/zs_tahoe_fold_local/stage1_generations.jsonl" --out-dir "$out/decoder_only"
  dirs+=("$out/decoder_only")
  sync_hf "${donor}: Phase 3A fold-local decoder complete"

  # Phase 3B: Stage-1 4-bit QLoRA + base/fixed-decoder ablations + refit Stage-2 decoder on QLoRA train outputs
  local frozen_gate="${FROZEN_GATE:-results_raw_pc/${tag}_unseen_pinned/causal_calibrated_fold_local_tahoe/causal_control_summary.json}"
  if [[ ! -f "$frozen_gate" && -f "$out/causal_calibrated_fold_local_tahoe/causal_control_summary.json" ]]; then
    frozen_gate="$out/causal_calibrated_fold_local_tahoe/causal_control_summary.json"
  fi
  if [[ ! -f "$frozen_gate" ]]; then
    echo "ERROR: Missing frozen causal gate summary: $frozen_gate" >&2
    exit 1
  fi
  local gate_args=(--frozen-gate-summary "$frozen_gate")
  if [[ "${ALLOW_NEGATIVE_STAGE1_GATE:-0}" == "1" ]]; then
    gate_args+=(--allow-negative-stage1-gate)
  fi
  "${train[@]}" --mode qlora --epochs "$QLORA_EPOCHS" --batch-size "$QLORA_BATCH_SIZE" --grad-accum "$QLORA_GRAD_ACCUM" --max-seq-len 8192 --out-dir "$out/qlora" "${gate_args[@]}"
  sync_hf "${donor}: Phase 3B QLoRA adapter checkpoints saved"
  "${infer[@]}" --split-role test --decoder tahoe --mean-source fold_local --lora-adapter "$out/qlora/adapter" --out-dir "$out/qlora_base_decoder"
  dirs+=("$out/qlora_base_decoder")
  "${infer[@]}" --split-role test --decoder custom --custom-decoder-path "$out/decoder_base" --mean-source fold_local \
    --lora-adapter "$out/qlora/adapter" --reuse-stage1-jsonl "$out/qlora_base_decoder/stage1_generations.jsonl" --out-dir "$out/qlora_fixed_fold_decoder"
  dirs+=("$out/qlora_fixed_fold_decoder")
  "${infer[@]}" --split-role train --decoder tahoe --mean-source fold_local --lora-adapter "$out/qlora/adapter" --out-dir "$out/train_stage1_qlora"
  "${train[@]}" --mode decoder --train-stage1-jsonl "$out/train_stage1_qlora/stage1_generations.jsonl" --out-dir "$out/decoder_qlora"
  "${infer[@]}" --split-role test --decoder custom --custom-decoder-path "$out/decoder_qlora" --mean-source fold_local \
    --lora-adapter "$out/qlora/adapter" --reuse-stage1-jsonl "$out/qlora_base_decoder/stage1_generations.jsonl" --out-dir "$out/qlora_refit_decoder"
  dirs+=("$out/qlora_refit_decoder")
  sync_hf "${donor}: Phase 3B QLoRA + refit decoder eval complete"

  # Optional Phase 4: Tahoe-x1 Tx1-70M Apache-2.0 control in isolated venv
  if [[ "${RUN_TAHOEX1:-0}" == "1" ]]; then
    .venv_tahoex1/bin/python scripts/04_run_tahoex1_control.py --bundle-dir "$BUNDLE_DIR" --test-donor "$donor" --out-dir "$out/tahoex1"
    dirs+=("$out/tahoex1")
    sync_hf "${donor}: Phase 4 Tahoe-x1 control complete"
  fi

  local baseline_args=()
  if [[ -n "${BASELINE_SUMMARY:-}" ]]; then baseline_args+=(--baseline-summary "$BASELINE_SUMMARY"); fi
  if [[ -n "${CHEMCPA_SUMMARY:-}" ]]; then baseline_args+=(--chemcpa-summary "$CHEMCPA_SUMMARY"); fi
  python scripts/03_audit_vs_baselines.py --bundle-dir "$BUNDLE_DIR" --pred-dirs "${dirs[@]}" "${baseline_args[@]}" --out-dir "$out/audit"
  sync_hf "${donor}: Audit tables complete"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  python remote/preflight.py --bundle-dir "$BUNDLE_DIR"
  run_fold 'Donor 1' donor1
  echo "Donor 1 audit complete. Review $RESULTS_ROOT/donor1/audit/audit_summary.csv before unlocking confirmation."
fi
