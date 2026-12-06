# CellGemma Multi-Atlas Reusability & Adaptation Audit (`E:\CellGemma`)

**Goal:** Independent, leak-free multi-atlas evaluation and adaptation of Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Apache-2.0, pinned revision `6212145e0131d3744171739ea5232afc6aaa7c76`) alongside [`tahoebio/Tahoe-x1` (`Tx1-70M`)](https://huggingface.co/tahoebio/Tahoe-x1) (Apache-2.0), benchmarked on the NeurIPS 2023 Open Problems v1.0 / `OP3` (`GSE279945`) primary human PBMC corpus against leak-free fold-local and frozen baselines (`Identity`, `FoldLocal_MeanShift`, `GroupedCV_Ridge`, `SameDrug_TrainDonor_Mean`).

---

## Key Experimental Design

1. **Canonical `raw/X` Pseudobulk Bundle (`13,691` Protein-Coding Genes):**
   Built by [scripts/00_prepare_op3_pseudobulk.py](file:///E:/CellGemma/scripts/00_prepare_op3_pseudobulk.py) (`--use-raw-counts --protein-coding-only --target-depth 1543.0 --revision 6212145e0131d3744171739ea5232afc6aaa7c76`) with finite nonnegative integer UMI validation from `adata.raw.X` in `E:\Virtual Cell Paper` (kept strictly read-only), library-size normalized to target depth `1,543` + `log1p`. From `144` source screen compounds (`24` pure DMSO controls), `138` manifest-eligible `1.0 µM` compounds (`110` seen training drugs per fold; `28` common unseen drugs) yield `1,479` treated strata (`104`, `104`, and `107` unseen test strata across Donors 1–3). Checksums are locked in [bundle_checksums.json](file:///E:/CellGemma/data/op3_raw_pc_pseudobulk/bundle_checksums.json).
2. **Exact-Control Reassignment & Paired Baselines:**
   [scripts/05_causal_control_and_baselines.py](file:///E:/CellGemma/scripts/05_causal_control_and_baselines.py) tests whether Stage-1 residual gene lists carry drug-specific signal beyond length-conditioned exact-control swaps (`20` permutations) and unconditional uniform exact-control derangements (`200` permutations), paired against `FoldLocal_MeanShift` and `GroupedCV_Ridge`.
3. **2×2 QLoRA × Local-Decoder Factorial Rescue Test:**
   Per [PROTOCOL_LOCK.md](file:///E:/CellGemma/PROTOCOL_LOCK.md), after all `15/15` frozen arms returned `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`, 4-bit NF4 QLoRA (2 epochs, Eq. M.8 alternating targets, explicit `--allow-negative-stage1-gate` opt-in) was crossed with `{Shipped Tahoe Decoder, OP3-Local Eq. M.10 Decoder}` across all 3 donors.
4. **Publication Aggregation:**
   [scripts/07_aggregate_paper_results.py](file:///E:/CellGemma/scripts/07_aggregate_paper_results.py) (with optional `--bundle-dir` verification) runs a shared drug-cluster bootstrap (`n_boot=2000`, `seed=42`, equal cell-type within donor/drug, equal donor, equal drug weighting), computes `posthoc_controls` (drug-blind `CellType_MeanShift`, paired `expr_raw - Tx1`, paired QLoRA sign-accuracy matched-minus-length-null gain contrast, `108`-interval pathway CI summary, and equal-drug vs. true-magnitude Eq. M.8 oracle RMSE), verifies local binary SHA-256 digests (`all_factorial_local_binaries_present=true`, `all_factorial_local_hashes_verified=true`, `factorial_provenance_scope="metadata_stage1_and_local_binary_hashes_verified"`), and writes certified tables, figures, and JSON outputs to [paper/](file:///E:/CellGemma/paper), synthesized in [paper/RESULTS_SUMMARY.md](file:///E:/CellGemma/paper/RESULTS_SUMMARY.md) and the sole-author manuscript [paper/MANUSCRIPT.md](file:///E:/CellGemma/paper/MANUSCRIPT.md) with companion graphical abstract [paper/figures/graphical_abstract.png](file:///E:/CellGemma/paper/figures/graphical_abstract.png) and rebuild notes [paper/figures/GRAPHICAL_ABSTRACT_BIORENDER_GUIDE.md](file:///E:/CellGemma/paper/figures/GRAPHICAL_ABSTRACT_BIORENDER_GUIDE.md).

---

## Headline Results (3-Donor Pool, `K = 28` Common Unseen Drugs)

- **Frozen Stage-1 Causal Gate (`15/15` donor-arm pairs, all five pooled arms):** `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`.
- **Delta Natural-Log Pearson `r` [95% CI]:** `strict_zs_tahoe` `-0.00095` (`[-0.01631, +0.01453]`), `calibrated_fold_local_op3_local` `+0.18479` (`[+0.13695, +0.22794]`), `eval_4bit_qlora_op3_local` `+0.17790` (`[+0.13594, +0.21531]`), and `eval_4bit_qlora_tahoe` `+0.07809` (6-decimal tables are in [paper/RESULTS_SUMMARY.md](file:///E:/CellGemma/paper/RESULTS_SUMMARY.md)).
- **2×2 QLoRA Rescue Verdict:** `NO_RESCUE_SIGNAL` (Donor 1 and 3-donor pool). Paired QLoRA Stage-1 simple effect is `-0.01935` at Tahoe and `+0.00799` at OP3-Local, whereas Local Stage-2 decoding adds `+0.07247` (Adapter-Off) and `+0.09981` (QLoRA-On) while `2,048`-token truncation rises from `69.8%` to `91.1%`.
- **Clean & Post-Hoc Baselines:** `FoldLocal_MeanShift` (`0.24803`), `GroupedCV_Ridge` (`0.27006`), and post-hoc drug-blind `CellType_MeanShift` (`0.27971`; `GroupedCV_Ridge - CellType_MeanShift = -0.00965`) outperform all CellGemma arms; `Tahoe-x1 (Tx1-70M)` Ridge (`0.24922`) trails matched raw-expression Ridge (`0.26368`; paired `expr_raw - Tx1 = +0.01446` unseen, `+0.01307` seen).

---

## Directory Map

```text
E:\CellGemma\
├── README.md                                  # Project overview, pipeline & reproducibility commands
├── PROTOCOL_LOCK.md                           # Anti-leakage rules, splits, post-negative-gate amendment & completion log
├── PROCEDURE.md                               # Operational runbook (local CPU + remote A100 GPU)
├── requirements.txt                           # Python dependencies
├── .gitattributes                             # Enforces LF line endings on scripts, Python, Markdown, JSON, CSV, and SVG
├── .gitignore                                 # Excludes heavy caches, bundles, and binary weights
├── src\
│   ├── __init__.py
│   └── cellgemma_client.py                    # Prompt formatter, Eq. M.8 serializer, ExpressionDecoder, manual KV loop
├── scripts\
│   ├── 00_prepare_op3_pseudobulk.py           # Exports checksummed raw/X OP3 bundle (pinned --revision, integer UMI check)
│   ├── 00_verify_inference_parity.py          # Greedy KV-cache vs uncached parity gate (BF16 & 4-bit)
│   ├── 01_run_cellgemma_zeroshot.py           # Resumable Stage-1 + Stage-2 inference on OP3
│   ├── 02_train_op3_decoder_and_qlora.py      # Fold-local Eq. M.10 Stage-2 decoder & 4-bit QLoRA trainer
│   ├── 03_audit_vs_baselines.py               # Legacy/auxiliary audit & baseline merge helper
│   ├── 04_run_tahoex1_control.py              # Tahoe-x1 vs Ridge control (enforces bundle_checksums.json by default)
│   ├── 05_causal_control_and_baselines.py     # Length-conditioned & 200-uniform causal gate + clean baselines
│   ├── 06_eval_cap_sensitivity.py             # Paired 2048/4096/8192 token-cap sensitivity evaluator
│   └── 07_aggregate_paper_results.py          # Joint 3-donor bootstrap, local binary SHA-256 audit, posthoc_controls, tables & figures
├── remote\                                    # Remote GPU launch scripts & private HF sync (`HF_SYNC_REPO`)
├── tests\                                     # Full local CPU verification suite (110 pytest tests across 6 modules)
├── data\op3_raw_pc_pseudobulk\                # Canonical checksummed OP3 bundle (gitignored)
├── results_raw_pc\                            # Complete 3-donor pinned, factorial, Tahoe-x1 & baseline artifacts
└── paper\                                     # Manuscript, results summary, tables, figures & certified JSON
    ├── MANUSCRIPT.md                          # Complete sole-author research manuscript ("CellGemma and Tahoe-x1 trail simple linear baselines in primary human immune cells")
    ├── RESULTS_SUMMARY.md                     # Quantitative audit tables & provenance inventory
    ├── paper_summary.json                     # Deterministic 3-donor summary & provenance JSON
    ├── tables\                                # table1–table5 (.csv and .md)
    └── figures\                               # fig1–fig4 (.png/.svg), graphical_abstract.png & BioRender guide
```

---

## Reproducing Local Verification & Paper Outputs (Zero GPU Required)

```powershell
cd E:\CellGemma

# 1. Run full unit & contract test suite (110 tests across 6 modules, including test_preprocessing_and_parity.py)
python -m pytest -v

# 2. Regenerate certified 3-donor paper tables, figures, and paper_summary.json
# (--bundle-dir is optional and defaults to data\op3_raw_pc_pseudobulk relative to the repository root)
python scripts\07_aggregate_paper_results.py `
  --results-root results_raw_pc `
  --out-dir paper `
  --bundle-dir data\op3_raw_pc_pseudobulk `
  --n-boot 2000 `
  --seed 42 `
  --require-complete-campaign
```

## Paper & Visual Deliverables

- **Manuscript:** [paper/MANUSCRIPT.md](file:///E:/CellGemma/paper/MANUSCRIPT.md)
- **Results & Provenance Summary:** [paper/RESULTS_SUMMARY.md](file:///E:/CellGemma/paper/RESULTS_SUMMARY.md)
- **Certified Summary JSON:** [paper/paper_summary.json](file:///E:/CellGemma/paper/paper_summary.json)
- **Graphical Abstract (BioRender-style):** [paper/figures/graphical_abstract.png](file:///E:/CellGemma/paper/figures/graphical_abstract.png)
- **BioRender Rebuild Guide:** [paper/figures/GRAPHICAL_ABSTRACT_BIORENDER_GUIDE.md](file:///E:/CellGemma/paper/figures/GRAPHICAL_ABSTRACT_BIORENDER_GUIDE.md)
