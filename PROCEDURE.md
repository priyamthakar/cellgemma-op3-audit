# Operational Execution Runbook (`E:\CellGemma`)

**Scope:** Local CPU bundle preparation/auditing plus remote 1× NVIDIA A100 80GB GPU execution.  
**Rule:** Keep `E:\Virtual Cell Paper` strictly read-only. Never commit credentials, SSH keys, or personal Hugging Face tokens. Set `HF_SYNC_REPO` in your environment when pushing/pulling remote checkpoints via [remote/hf_sync.py](file:///E:/CellGemma/remote/hf_sync.py).

---

## Phase 0 — Local CPU Verification & Canonical `raw/X` OP3 Bundle Prep

Run locally from `E:\CellGemma` (zero GPU required):

```powershell
cd E:\CellGemma

# 1. Verify code syntax and full test suite
python -m py_compile src\cellgemma_client.py scripts\00_prepare_op3_pseudobulk.py scripts\00_verify_inference_parity.py scripts\01_run_cellgemma_zeroshot.py scripts\02_train_op3_decoder_and_qlora.py scripts\03_audit_vs_baselines.py scripts\04_run_tahoex1_control.py scripts\05_causal_control_and_baselines.py scripts\06_eval_cap_sensitivity.py scripts\07_aggregate_paper_results.py
python -m pytest -v

# 2. Materialize canonical raw/X protein-coding pseudobulk OP3 bundle + SHA-256 checksums
python scripts\00_prepare_op3_pseudobulk.py `
  --op3-h5ad "E:\Virtual Cell Paper\cmonge_reusability\data\op3\GSE279945_sc_counts_processed.h5ad" `
  --manifest "E:\Virtual Cell Paper\cmonge_reusability\manifests\stage1_op3_manifest.json" `
  --hallmark-json "E:\Virtual Cell Paper\cmonge_reusability\manifests\hallmark_gene_sets.json" `
  --out-dir "E:\CellGemma\data\op3_raw_pc_pseudobulk" `
  --use-raw-counts `
  --protein-coding-only `
  --target-depth 1543.0 `
  --revision 6212145e0131d3744171739ea5232afc6aaa7c76
```

**Pass Gate for Phase 0:**
- `110/110` `pytest` tests pass (`0` failed).
- `data/op3_raw_pc_pseudobulk/bundle_checksums.json`, `normalization_audit.json`, `op3_pseudobulk_meta.csv`, `op3_pseudobulk_bundle.npz`, and `fold_mean_deltas.json` exist and pass `verify_bundle_checksums()`, with finite nonnegative integer UMI counts verified (`raw_counts_validated_nonnegative_int: true`).
- `13,691` protein-coding genes, integer raw counts normalized to depth `1,543` + `log1p`, `24` pure DMSO controls, and `104`, `104`, and `107` unseen strata across Donors 1–3 (`28` common unseen drugs).

---

## Phase 1 — Remote A100 Environment Setup

1. Open your remote GPU workspace (`<YOUR_CLOUD_WORKSPACE_URL>`), attach an **A100 80GB**, and authorize your SSH public key (`<YOUR_SSH_PUBLIC_KEY>`) in `~/.ssh/authorized_keys` if connecting via `cloudflared` tunnel.
2. Upload the codebase and canonical `data/op3_raw_pc_pseudobulk/` bundle to `/project/CellGemma` (all `remote/*.sh` launchers enforce LF line endings via `.gitattributes`), then run bootstrap and preflight:

```bash
cd /project/CellGemma
export HF_SYNC_REPO="<your-org-or-user>/<private-repo>"
# Creates .venv and runs .venv/bin/python remote/preflight.py automatically;
# pass --with-tahoex1 when provisioning the separate .venv_tahoex1 environment for Phase 4.
bash remote/bootstrap_a100.sh
# Manual re-check if needed:
.venv/bin/python remote/preflight.py
```

**Verified A100 Inference Requirement:** Always use the verified manual KV-cache loop (`cache=` + `logits_to_keep=1` + CPU sampler) implemented in [src/cellgemma_client.py](file:///E:/CellGemma/src/cellgemma_client.py); do not use `model.generate()` at `batch_size >= 2` or `vllm`.

---

## Phase 2 — Parity Gate, Cap Pilot, Pinned 3-Donor Frozen Replication & Eq. M.10 Decoders

1. **Job 1 (`BF16` parity gate + paired `2048/4096/8192`-cap pilot on Donor 1):**
   ```bash
   bash remote/run_job1_parity_and_cap.sh
   ```
   Confirms `bf16_parity.json` (`passed: true`) and runs [scripts/06_eval_cap_sensitivity.py](file:///E:/CellGemma/scripts/06_eval_cap_sensitivity.py) on `2048/4096/8192` token caps (`16` Donor 1 strata across `5` unseen drugs).

2. **Fold-Local Eq. M.10 Stage-2 Decoders (Donors 1, 2, 3):**
   Fit each donor's leak-free local `ExpressionDecoder` via [scripts/02_train_op3_decoder_and_qlora.py](file:///E:/CellGemma/scripts/02_train_op3_decoder_and_qlora.py) (`--mode decoder --decoder-train-source ground_truth`) strictly on training-fold seen drugs (`donor_id != test_donor & is_seen_drug == True`), outputting `results_raw_pc/donor{1,2,3}_local_decoder_gt/`.

3. **Job 2 & Job 6 (Pinned Frozen Replication Across Donors 1, 2, 3):**
   Run [remote/run_job6_donor1_pinned.sh](file:///E:/CellGemma/remote/run_job6_donor1_pinned.sh) and [remote/run_job2_donors23_frozen.sh](file:///E:/CellGemma/remote/run_job2_donors23_frozen.sh) at pinned HF revision `6212145e0131d3744171739ea5232afc6aaa7c76` (`max_new_tokens=2048`), evaluating all `5` frozen arms (`strict_zs_tahoe`, `calibrated_fold_local_{tahoe,sciplex,parse,op3_local}`) and both exact-control causal gates (`--n-perms 20 --n-uniform-perms 200 --n-boot 1000 --seed 42`) via [scripts/05_causal_control_and_baselines.py](file:///E:/CellGemma/scripts/05_causal_control_and_baselines.py).
   *(Note: Legacy pre-amendment launchers [remote/run_donor1.sh](file:///E:/CellGemma/remote/run_donor1.sh), [remote/run_donor1_frozen_pilot.sh](file:///E:/CellGemma/remote/run_donor1_frozen_pilot.sh), [remote/run_donor1_stage34.sh](file:///E:/CellGemma/remote/run_donor1_stage34.sh), and [remote/run_confirmation.sh](file:///E:/CellGemma/remote/run_confirmation.sh) are retained for historical auditability only and are superseded by `run_job1_parity_and_cap.sh`, `run_job6_donor1_pinned.sh`, `run_job2_donors23_frozen.sh`, `run_job3_tahoex1.sh`, and `run_qlora_donor.sh`.)*

---

## Phase 3 — Post-Negative-Gate 2×2 QLoRA × Local-Decoder Factorial Rescue (`--allow-negative-stage1-gate`)

Per the 2026-12-03 Protocol Amendment in [PROTOCOL_LOCK.md](file:///E:/CellGemma/PROTOCOL_LOCK.md), QLoRA requires explicit `--allow-negative-stage1-gate` opt-in when frozen causal gates return `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`. For each donor (`Donor 1`, `Donor 2`, `Donor 3`):

```bash
bash remote/run_qlora_donor.sh "Donor 1" donor1 --allow-negative-stage1-gate
bash remote/run_qlora_donor.sh "Donor 2" donor2 --allow-negative-stage1-gate
bash remote/run_qlora_donor.sh "Donor 3" donor3 --allow-negative-stage1-gate
```

Each donor pipeline executes (default `EVAL_BATCH_SIZE=8`, validating fold artifact provenance against pinned revision `expected_revision=6212145e0131d3744171739ea5232afc6aaa7c76`):
1. Single-longest-example VRAM smoke test (`--vram-smoke-test`).
2. 2-epoch 4-bit NF4 QLoRA fine-tuning (`r=16`, `batch_size=1`, `grad_accum=16`, `lr=2e-4`, `max_seq_len=8192`, Eq. M.8 interleaved targets).
3. Mandatory 4-bit greedy KV-cache parity gates (`parity_4bit_adapter_off.json` and `parity_4bit_qlora_on.json`).
4. 2×2 factorial evaluation across `{eval_4bit_off_tahoe, eval_4bit_off_op3_local, eval_4bit_qlora_tahoe, eval_4bit_qlora_op3_local}` + causal control gates.

---

## Phase 4 — `Tahoe-x1 (Tx1-70M)` & Clean Raw-Expression Controls

Run [remote/run_job3_tahoex1.sh](file:///E:/CellGemma/remote/run_job3_tahoex1.sh) ([scripts/04_run_tahoex1_control.py](file:///E:/CellGemma/scripts/04_run_tahoex1_control.py)) to compare `Tx1-70M` control embeddings + RDKit Morgan drug fingerprints against matched `expr_raw` Ridge across Donors 1–3 (`unseen` and `seen` splits), plus clean `FoldLocal_MeanShift`, `GroupedCV_Ridge`, and `SameDrug_TrainDonor_Mean` baselines in `results_raw_pc/baselines_only/`. `scripts/04_run_tahoex1_control.py` enforces `bundle_checksums.json` verification by default (`--allow-unverified-bundle` is reserved exclusively for synthetic/unmanifested test fixtures).

---

## Phase 5 — Local CPU Causal Standardization, Aggregation & Verification

1. Synchronize remote Donor 2/3 LFS checkpoints and prediction caches locally via [remote/hf_sync.py](file:///E:/CellGemma/remote/hf_sync.py) so all factorial binaries and digests pass local verification (`all_factorial_local_binaries_present=true`, `all_factorial_local_hashes_verified=true`, `factorial_provenance_scope="metadata_stage1_and_local_binary_hashes_verified"`).
2. Upgrade/verify any frozen causal-control CSVs on local CPU so all 27 arms share the uniform 32-column schema via [scripts/05_causal_control_and_baselines.py](file:///E:/CellGemma/scripts/05_causal_control_and_baselines.py).
3. Run deterministic publication aggregation and full unit tests locally (`110` passing `pytest` tests); `scripts\07_aggregate_paper_results.py` accepts optional `--bundle-dir` (defaulting to `data/op3_raw_pc_pseudobulk`) to populate `posthoc_controls` and verify local binary SHA-256 digests:

```powershell
cd E:\CellGemma
python scripts\07_aggregate_paper_results.py `
  --results-root results_raw_pc `
  --out-dir paper `
  --bundle-dir data\op3_raw_pc_pseudobulk `
  --n-boot 2000 `
  --seed 42 `
  --require-complete-campaign

python -m pytest -v
```

All verified manuscript and publication deliverables reside in `E:\CellGemma\paper\`: [paper/MANUSCRIPT.md](file:///E:/CellGemma/paper/MANUSCRIPT.md), [paper/RESULTS_SUMMARY.md](file:///E:/CellGemma/paper/RESULTS_SUMMARY.md), [paper/paper_summary.json](file:///E:/CellGemma/paper/paper_summary.json), `paper/tables/table1`–`table5`, `paper/figures/fig1`–`fig4` (`.png`/`.svg`), [paper/figures/graphical_abstract.png](file:///E:/CellGemma/paper/figures/graphical_abstract.png), and [paper/figures/GRAPHICAL_ABSTRACT_BIORENDER_GUIDE.md](file:///E:/CellGemma/paper/figures/GRAPHICAL_ABSTRACT_BIORENDER_GUIDE.md).
