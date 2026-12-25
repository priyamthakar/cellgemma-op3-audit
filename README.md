# Assay mean shift and linear baselines outperform virtual-cell foundation models CellGemma and Tahoe-x1 in primary human immune cells

**Authors:** Priyam Thakar¹, Tejal A. Mehta¹\*  
¹ Department of Pharmaceutics, Institute of Pharmacy, Nirma University, S. G. Highway, Ahmedabad 382481, Gujarat, India.  
\*Corresponding author: Prof. Tejal A. Mehta (`tjshah3@gmail.com`)

**Overview:** Independent, leak-free multi-donor evaluation and adaptation audit of Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Apache-2.0, pinned revision `6212145e0131d3744171739ea5232afc6aaa7c76`) alongside [`tahoebio/Tahoe-x1` (`Tx1-70M`)](https://huggingface.co/tahoebio/Tahoe-x1) (Apache-2.0, SHA-256 `ee1cdfa841066b9bce9c3705b112b17a2b459750d20696cbfedc6a3c397686c9`), benchmarked on the NeurIPS 2023 Open Problems v1.0 / `OP3` (`GSE279945`) primary human PBMC corpus against leak-free fold-local and frozen baselines (`Identity`, `FoldLocal_MeanShift`, `GroupedCV_Ridge`, `SameDrug_TrainDonor_Mean`, and post-hoc `CellType_MeanShift`).

---

## Submission Package (`paper/submission/`)

| Artifact | Description |
|---|---|
| [`paper/submission/CellGemma_OP3_JCIM_Manuscript.pdf`](paper/submission/CellGemma_OP3_JCIM_Manuscript.pdf) | Formatted manuscript PDF (27 pages; Figures 1–4 + Tables 1–2) |
| [`paper/submission/CellGemma_OP3_JCIM_Manuscript.docx`](paper/submission/CellGemma_OP3_JCIM_Manuscript.docx) | Editable Word manuscript with live Zotero citation fields |
| [`paper/submission/CellGemma_OP3_JCIM_Manuscript.md`](paper/submission/CellGemma_OP3_JCIM_Manuscript.md) | Authoritative Markdown manuscript source (synced to [`paper/MANUSCRIPT.md`](paper/MANUSCRIPT.md)) |
| [`paper/submission/Supporting_Information_JCIM.pdf`](paper/submission/Supporting_Information_JCIM.pdf) | Supporting Information PDF (9 pages; Tables S1–S5, hyperparameters, scripts & cryptographic provenance digests) |
| [`paper/submission/Supporting_Information_JCIM.docx`](paper/submission/Supporting_Information_JCIM.docx) | Editable Word Supporting Information |
| [`paper/submission/Source_Data_Per_Drug_28_Unseen.csv`](paper/submission/Source_Data_Per_Drug_28_Unseen.csv) | Machine-readable 252-row × 26-column per-drug breakdown (28 unseen compounds × 9 CellGemma arms) |
| [`paper/submission/TOC_Graphic_JCIM.tif`](paper/submission/TOC_Graphic_JCIM.tif) | ACS *JCIM* Table of Contents graphic (`3.25 × 1.75 in`, `600 DPI`, flat RGB TIFF; proofs in [`paper/submission/toc_graphic/`](paper/submission/toc_graphic/)) |
| [`paper/submission/figures/`](paper/submission/figures/) | Publication-grade Figures 1–4 (`600 DPI` flat RGB `.png`, vector `.pdf`, and `.svg`) |
| [`paper/submission/SHA256SUMS.txt`](paper/submission/SHA256SUMS.txt) | SHA-256 manifest covering every file in `paper/submission/` |

---

## Key Experimental Design

1. **Canonical `raw/X` Pseudobulk Bundle (`13,691` Protein-Coding Genes):**
   Built by [`scripts/00_prepare_op3_pseudobulk.py`](scripts/00_prepare_op3_pseudobulk.py) (`--use-raw-counts --protein-coding-only --target-depth 1543.0 --revision 6212145e0131d3744171739ea5232afc6aaa7c76`) with finite nonnegative integer UMI validation from raw `GSE279945` counts, library-size normalized to target depth `1,543` + `log1p`. From `144` source screen entries (`24` pure DMSO controls), `138` manifest-eligible `1.0 µM` compounds (`110` seen training drugs per fold; `28` common OP3-split unseen drugs) yield `1,479` treated strata (`104`, `104`, and `107` unseen test strata across Donors 1–3).
2. **Exact-Control Reassignment & Paired Baselines:**
   [`scripts/05_causal_control_and_baselines.py`](scripts/05_causal_control_and_baselines.py) tests whether Stage-1 residual gene lists carry compound-specific signal beyond length-conditioned exact-control swaps (`20` Jonker–Volgenant bijections) and unconditional uniform exact-control derangements (`200` permutations), paired against `FoldLocal_MeanShift` and `GroupedCV_Ridge`.
3. **2×2 QLoRA × Local-Decoder Factorial Rescue Test:**
   Per [`PROTOCOL_LOCK.md`](PROTOCOL_LOCK.md), after all `15/15` frozen donor-decoder evaluations returned `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`, 4-bit NF4 QLoRA (2 epochs, Eq. M.8 alternating targets, explicit `--allow-negative-stage1-gate` opt-in) was crossed with `{Shipped Tahoe Decoder, OP3-Local Eq. M.10 Decoder}` across all 3 donors.
4. **Deterministic Publication Aggregation & Figures:**
   [`scripts/07_aggregate_paper_results.py`](scripts/07_aggregate_paper_results.py) runs the shared drug-cluster bootstrap (`n_boot=2000`, `seed=42`, equal cell-type within donor/drug, equal donor, equal drug weighting), verifies local binary SHA-256 digests, and writes certified tables and [`paper/paper_summary.json`](paper/paper_summary.json); [`scripts/08_build_pub_figures.py`](scripts/08_build_pub_figures.py) regenerates publication-grade Figures 1–4.

---

## Headline Results (3-Donor Pool, `K = 28` OP3-Split Unseen Drugs)

- **Frozen Stage-1 Causal Gate (`15/15` donor-decoder evaluations):** `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`.
- **Delta Natural-Log Pearson `r` [95% CI]:** `strict_zs_tahoe` `-0.00095` (`[-0.01631, +0.01453]`), `calibrated_fold_local_op3_local` `+0.18479` (`[+0.13695, +0.22794]`), `eval_4bit_qlora_op3_local` `+0.17790` (`[+0.13594, +0.21531]`), and `eval_4bit_qlora_tahoe` `+0.07809`.
- **2×2 QLoRA Rescue Verdict:** `NO_RESCUE_SIGNAL` (Donor 1 and 3-donor pool). Paired QLoRA Stage-1 simple effect is `-0.01935` at Tahoe and `+0.00799` at OP3-Local, whereas Local Stage-2 decoding adds `+0.07247` (Adapter-Off) and `+0.09981` (QLoRA-On) while `2,048`-token truncation rises from `69.8%` to `91.1%`.
- **Clean & Post-Hoc Baselines:** `FoldLocal_MeanShift` (`0.24803`), `GroupedCV_Ridge` (`0.27006`), and post-hoc drug-blind `CellType_MeanShift` (`0.27971`; `GroupedCV_Ridge - CellType_MeanShift = -0.00965`) outperform all CellGemma arms; `Tahoe-x1 (Tx1-70M)` Ridge (`0.24922`) trails matched `log1p` control-expression Ridge (`0.26368`; paired `expr_raw - Tx1 = +0.01446` unseen, `+0.01307` seen).

---

## Directory Map

```text
cellgemma-op3-audit/
├── LICENSE                                    # MIT License
├── README.md                                  # Project overview, submission package & reproducibility guide
├── PROTOCOL_LOCK.md                           # Anti-leakage rules, splits, post-negative-gate amendment & completion log
├── PROCEDURE.md                               # Operational runbook (local CPU + remote A100 GPU)
├── requirements.txt                           # Python dependencies
├── src/
│   ├── __init__.py
│   └── cellgemma_client.py                    # Prompt formatter, Eq. M.8 serializer, ExpressionDecoder, manual KV loop
├── scripts/
│   ├── 00_prepare_op3_pseudobulk.py           # Exports checksummed raw/X OP3 bundle (pinned --revision, integer UMI check)
│   ├── 00_verify_inference_parity.py          # Greedy KV-cache vs uncached parity gate (BF16 & 4-bit)
│   ├── 01_run_cellgemma_zeroshot.py           # Resumable Stage-1 + Stage-2 inference on OP3
│   ├── 02_train_op3_decoder_and_qlora.py      # Fold-local Eq. M.10 Stage-2 decoder & 4-bit QLoRA trainer
│   ├── 03_audit_vs_baselines.py               # Auxiliary audit & baseline merge helper
│   ├── 04_run_tahoex1_control.py              # Tahoe-x1 vs log1p control-expression Ridge control
│   ├── 05_causal_control_and_baselines.py     # Length-conditioned & 200-uniform causal gate + clean baselines
│   ├── 06_eval_cap_sensitivity.py             # Paired 2048/4096/8192 token-cap sensitivity evaluator
│   ├── 07_aggregate_paper_results.py          # Joint 3-donor bootstrap, local binary SHA-256 audit, posthoc_controls & tables
│   └── 08_build_pub_figures.py                # Publication-grade 600-DPI RGB figure generator (Figures 1–4)
├── remote/                                    # Remote GPU launch scripts & sync utilities
├── tests/                                     # Full local CPU verification suite (110 pytest tests across 6 modules)
└── paper/
    ├── MANUSCRIPT.md                          # Authoritative manuscript source
    ├── RESULTS_SUMMARY.md                     # Quantitative audit tables & provenance inventory
    ├── paper_summary.json                     # Deterministic 3-donor summary & provenance JSON
    ├── tables/                                # table1–table5 (.csv and .md)
    ├── figures/                               # Publication-grade fig1–fig4 (.png/.pdf/.svg) & TOC graphic
    └── submission/                            # Self-contained submission package (PDF/DOCX/MD, SI, Source Data, Figures, TOC, SHA256SUMS)
```

---

## Reproducing Verification Tests & Paper Outputs (Zero GPU Required)

```bash
# 1. Run full unit & regression test suite (110 tests across 6 modules)
python -m pytest -v

# 2. Regenerate certified 3-donor paper tables, summary JSON, and figures
python scripts/07_aggregate_paper_results.py \
  --results-root results_raw_pc \
  --out-dir paper \
  --bundle-dir data/op3_raw_pc_pseudobulk \
  --n-boot 2000 \
  --seed 42 \
  --require-complete-campaign

python scripts/08_build_pub_figures.py
```
