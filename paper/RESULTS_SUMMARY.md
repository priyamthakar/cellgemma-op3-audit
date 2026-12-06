# CellGemma OP3 Multi-Atlas Audit & Adaptation Results Summary

**Study Scope & Locked Provenance:** Complete 3-donor leave-one-donor-out evaluation of [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (pinned revision `6212145e0131d3744171739ea5232afc6aaa7c76`), `tahoebio/Tahoe-x1` (`Tx1-70M`, `70m-model/model.safetensors` SHA-256 `ee1cdfa841066b9bce9c3705b112b17a2b459750d20696cbfedc6a3c397686c9`), and fold-local baselines on the canonical raw-count protein-coding NeurIPS 2023 Open Problems v1.0 / `OP3` (`GSE279945`) pseudobulk bundle (`13,691` protein-coding genes, library-size normalized to depth `1,543` + `log1p`, bundle SHA-256 `158716983e958d32ae479bb7352224289230016f67919eb4376c33fec134df26`, `fold_mean_deltas.json` SHA-256 `9098104c84c054d86a393ccdad894e5830863d4b3c2d817ac29b9e46d20ff6d2`, `24` pure DMSO controls, `1,479` treated strata including `104`, `104`, and `107` unseen test strata across Donors 1–3 = `315` unseen strata covering `28` common unseen drugs, `110` seen training drugs per fold). All pooled metrics use a shared drug-cluster bootstrap (`n_boot=2000`, `seed=42`) with equal cell-type weighting within donor/drug, equal donor weighting, and equal drug weighting, conditional on the observed OP3 donors.

---

## Executive Verdict

1. **Frozen Stage-1 Causal Gate (`15/15` donor-arm pairs, `5/5` pooled arms): `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`.** All five frozen evaluations fail both length-conditioned (`20` permutations) and unconditional uniform (`200` permutations) exact-control reassignment gates, and all five underperform `FoldLocal_MeanShift` and `GroupedCV_Ridge` (`beats_baseline_95ci = False`).
2. **2×2 QLoRA × Local-Decoder Rescue Test: `NO_RESCUE_SIGNAL` (Donor 1 and 3-donor pool).** Under the prespecified rescue criteria in [PROTOCOL_LOCK.md](file:///E:/CellGemma/PROTOCOL_LOCK.md), 4-bit NF4 QLoRA fails to improve Tahoe-decoded delta Pearson over 4-bit Adapter-Off (`-0.019345`, `95% CI [-0.048492, 0.007906]`) and fails the primary length-conditioned exact-control gate (`+0.008659`, `[-0.006350, 0.023045]`). While pooled `eval_4bit_qlora_tahoe` narrowly clears `0` against `200`-permutation uniform reassignment (`+0.014335`, `[+0.000192, +0.027865]`), the vast majority of QLoRA's Stage-1 sign-accuracy increase (`0.435948` → `0.535831`, `+0.099883`) persists after swapping drug labels (`0.437840` → `0.530988`, `+0.093148`).
3. **Stage-2 Calibration Drives the Accuracy Lift, Yet Trails Simple Baselines:** Replacing the shipped Tahoe Stage-2 decoder with a fold-local Eq. M.10 `ExpressionDecoder` lifts 4-bit Pearson by `+0.072472` (`[+0.051670, +0.092111]`) at Adapter-Off and `+0.099807` (`[+0.064869, +0.134365]`) at QLoRA-On, yet even the best joint arm (`eval_4bit_qlora_op3_local`, Pearson `0.177899`) remains `-0.070127` (`[-0.095245, -0.041431]`) below `FoldLocal_MeanShift` and `-0.092159` (`[-0.116125, -0.065555]`) below `GroupedCV_Ridge`.
4. **`Tahoe-x1 (Tx1-70M)` Control:** Inside the matched Ridge pipeline, `Tx1-70M` trails raw-expression Ridge on both unseen (`0.249218` vs `0.263682` Pearson) and seen (`0.378289` vs `0.391363` Pearson) splits.

---

## 1. Frozen 3-Donor Unseen Audit & Causal Controls (`28` Common Unseen Drugs)

Source artifacts: [table1_frozen_3donor_unseen.csv](file:///E:/CellGemma/paper/tables/table1_frozen_3donor_unseen.csv), [table2_causal_gate_and_uniform.csv](file:///E:/CellGemma/paper/tables/table2_causal_gate_and_uniform.csv), and Figure 1.

![Figure 1](figures/fig1_frozen_audit_and_causal_gate.png)

**Figure 1.** Frozen 3-donor unseen audit (`28` common unseen drugs) and paired causal control / baseline forest plot across all five frozen configurations.

| Arm | Delta Pearson `r` [95% CI] | Delta RMSE [95% CI] | Stage-1 Sign Acc | Matched − Length Null `r` | Matched − Uniform Null `r` | Matched − FoldLocal MeanShift `r` | Pooled Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `strict_zs_tahoe` | -0.000954 [-0.016309, 0.014529] | 0.037146 [0.034367, 0.040313] | 0.423815 | -0.001973 [-0.013624, 0.009739] | -0.000736 [-0.013142, 0.011561] | -0.248980 [-0.315157, -0.172199] | `NO_DRUG_SPECIFIC_STAGE1_SIGNAL` |
| `calibrated_fold_local_tahoe` | 0.122191 [0.090565, 0.152330] | 0.035374 [0.032476, 0.038890] | 0.435276 | +0.003379 [-0.009497, 0.017486] | +0.007344 [-0.009903, 0.025577] | -0.125834 [-0.165801, -0.078663] | `NO_DRUG_SPECIFIC_STAGE1_SIGNAL` |
| `calibrated_fold_local_sciplex` | 0.127680 [0.094367, 0.159166] | 0.034895 [0.032015, 0.038426] | 0.435276 | +0.002098 [-0.010989, 0.015697] | +0.007032 [-0.011141, 0.025549] | -0.120346 [-0.160098, -0.074877] | `NO_DRUG_SPECIFIC_STAGE1_SIGNAL` |
| `calibrated_fold_local_parse` | 0.052687 [0.029198, 0.080548] | 0.136897 [0.128904, 0.144898] | 0.435276 | +0.003934 [-0.009773, 0.018156] | +0.009140 [-0.013919, 0.033754] | -0.195339 [-0.254567, -0.126037] | `NO_DRUG_SPECIFIC_STAGE1_SIGNAL` |
| `calibrated_fold_local_op3_local` | 0.184787 [0.136953, 0.227938] | 0.032374 [0.029347, 0.036162] | 0.435276 | +0.003768 [-0.003375, 0.011787] | +0.005144 [-0.003670, 0.014186] | -0.063238 [-0.084579, -0.038573] | `NO_DRUG_SPECIFIC_STAGE1_SIGNAL` |

All five frozen arms also lose to `GroupedCV_Ridge` (`strict_zs_tahoe`: `-0.271012`; `calibrated_fold_local_tahoe`: `-0.147867`; `calibrated_fold_local_sciplex`: `-0.142378`; `calibrated_fold_local_parse`: `-0.217371`; `calibrated_fold_local_op3_local`: `-0.085271`), and `Matched - MeanShift` equals `Matched - FoldLocal_MeanShift` on every `fold_local` arm while `strict_zs_tahoe` (`decoder_pretrained` mean) trails its own `MeanShift` by `-0.025279` (`[-0.042576, -0.007618]`).

---

## 2. 2×2 QLoRA × OP3-Local Eq. M.10 Factorial & Rescue Evaluation

Source artifacts: [table3_qlora_local_decoder_factorial.csv](file:///E:/CellGemma/paper/tables/table3_qlora_local_decoder_factorial.csv), [table2_causal_gate_and_uniform.csv](file:///E:/CellGemma/paper/tables/table2_causal_gate_and_uniform.csv), Figure 2, and Figure 3.

![Figure 2](figures/fig2_2x2_qlora_local_decoder_factorial.png)

**Figure 2.** 2×2 QLoRA × OP3-Local Eq. M.10 factorial cell means and paired simple effects, joint adaptation contrast, and interaction across `28` common unseen drugs (`3` donors).

![Figure 3](figures/fig3_per_drug_heterogeneity.png)

**Figure 3.** Per-drug delta natural-log Pearson heterogeneity across all `9` frozen and 4-bit factorial methods, sorted by cross-method mean correlation (`K=28` unseen drugs).

### 2.1 Factorial Cell Means & Causal Gates (`28` Common Unseen Drugs, `3` Donors)

| Factorial Cell | Delta Pearson `r` [95% CI] | Delta RMSE [95% CI] | Stage-1 Sign Acc | Matched − Length Null `r` | Matched − Uniform Null `r` | Matched − FoldLocal MeanShift `r` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval_4bit_off_tahoe` | 0.097438 [0.068365, 0.123450] | 0.035714 [0.032904, 0.039091] | 0.435948 | -0.005519 [-0.012792, 0.001917] | -0.016229 [-0.030309, -0.002910] | -0.150588 [-0.190111, -0.104568] |
| `eval_4bit_off_op3_local` | 0.169910 [0.122865, 0.209171] | 0.032630 [0.029630, 0.036402] | 0.435948 | -0.002643 [-0.007235, 0.002035] | -0.010332 [-0.020642, -0.001245] | -0.078116 [-0.101579, -0.051057] |
| `eval_4bit_qlora_tahoe` | 0.078092 [0.057036, 0.096941] | 0.038450 [0.035670, 0.041917] | 0.535831 | +0.008659 [-0.006350, 0.023045] | +0.014335 [+0.000192, +0.027865] | -0.169934 [-0.225233, -0.107818] |
| `eval_4bit_qlora_op3_local` | 0.177899 [0.135942, 0.215315] | 0.033786 [0.030880, 0.037486] | 0.535831 | +0.001753 [-0.002332, 0.006677] | +0.003193 [-0.002008, +0.009635] | -0.070127 [-0.095245, -0.041431] |

### 2.2 Paired 2×2 Contrasts (Simple Effects, Joint Effect, and Interaction)

| Contrast | Reference Cell | Delta Pearson `r` [95% CI] | Delta RMSE [95% CI] | Stage-1 Sign Acc Δ |
| --- | --- | ---: | ---: | ---: |
| `QLoRA_Stage1_Effect` | `Tahoe` | -0.019345 [-0.048492, 0.007906] | +0.002735 [+0.002242, +0.003247] | +0.099883 [+0.081880, +0.118687] |
| `QLoRA_Stage1_Effect_OP3Local` | `OP3-Local` | +0.007989 [-0.003387, 0.019739] | +0.001156 [+0.000666, +0.001603] | +0.099883 [+0.081880, +0.118687] |
| `LocalDecoder_Stage2_Effect` | `Adapter-Off` | +0.072472 [+0.051670, +0.092111] | -0.003084 [-0.003514, -0.002543] | 0.000000 [0.000000, 0.000000] |
| `LocalDecoder_Stage2_Effect_QLoRAOn` | `QLoRA-On` | +0.099807 [+0.064869, +0.134365] | -0.004663 [-0.005231, -0.004079] | 0.000000 [0.000000, 0.000000] |
| `Joint_Adaptation_Effect` | `4-bit Adapter-Off + Tahoe` | +0.080461 [+0.058822, +0.101038] | -0.001928 [-0.002510, -0.001280] | +0.099883 [+0.081880, +0.118687] |
| `Interaction` | `2x2` | +0.027334 [+0.003011, +0.052933] | -0.001579 [-0.002149, -0.001026] | 0.000000 [0.000000, 0.000000] |

### 2.3 Per-Donor Heterogeneity, Drug-Agnostic Shift, and BF16-to-4-Bit Bridge

- **Opposite-signed donor effects:** For `QLoRA_Stage1_Effect` (at Tahoe), Donor 1 (development fold) drops by `-0.061394` (`[-0.115192, -0.009162]`), Donor 2 increases by `+0.050811` (`[+0.003790, +0.098082]`), and Donor 3 drops by `-0.047453` (`[-0.097177, +0.001547]`). Across the 28 common unseen drugs in [table5_per_drug_28_unseen.csv](file:///E:/CellGemma/paper/tables/table5_per_drug_28_unseen.csv), `eval_4bit_qlora_tahoe` improves Pearson over `eval_4bit_off_tahoe` on `15/28` drugs (ranging from `-0.240575` on `Vorinostat` to `+0.105112` on `SB525334`) while improving sign accuracy on `28/28`.
- **Why sign accuracy rises while Tahoe Pearson falls:** QLoRA increases mean emitted genes from `633.585` to `756.244` and pushes `2,048`-token cap hits from `220/315` (`69.8%`: `65/104`, `78/104`, `77/107`) to `287/315` (`91.1%`: `89/104`, `97/104`, `101/107`). Length-conditioned reassigned sign accuracy rises nearly identically (`0.437840` → `0.530988`, `+0.093148`), leaving `eval_4bit_qlora_tahoe` at `0.535831` vs `0.530988` (`NO_DRUG_SPECIFIC_STAGE1_SIGNAL` under primary length-conditioned reassignment; `SIGNAL_CONFIRMED` only under `200`-permutation uniform sensitivity with lower bound `+0.000192`).
- **4-bit vs. BF16 bridge (`bf16_to_4bit_bridge`):** Comparing 4-bit Adapter-Off (`batch_size=8`) against BF16 calibrated runs (`batch_size=16`) shows a small negative offset of `-0.024754` (`[-0.041970, -0.007285]`) on Tahoe and `-0.014877` (`[-0.025345, -0.004458]`) on OP3-Local, keeping the within-4-bit comparison essential for causal attribution.

---

## 3. `Tahoe-x1 (Tx1-70M)`, Donor 1 Cap Pilot, and Oracle Stage-2 Diagnostic

Source artifacts: [table4_tahoex1_and_cap_sensitivity.csv](file:///E:/CellGemma/paper/tables/table4_tahoex1_and_cap_sensitivity.csv) and Figure 4.

![Figure 4](figures/fig4_cap_sensitivity_and_tahoex1.png)

**Figure 4.** `Tahoe-x1 (Tx1-70M)` vs. matched raw-expression Ridge (`K=28` unseen, `K=110` seen), Donor 1 paired token-cap sensitivity pilot (`K=5`, `16` frozen strata across `2048`/`4096`/`8192` tokens), and `ORACLE_GT_LIST_DIAGNOSTIC` Stage-2 RMSE across Donors 1–3.

- **`Tahoe-x1` vs. Matched `expr_raw` Ridge (`3` Donors):**
  - Unseen (`K=28`): `Tx1-70M` Pearson `0.249218` (`[0.189879, 0.304088]`), RMSE `0.030544` vs `expr_raw` Pearson `0.263682` (`[0.202630, 0.321080]`), RMSE `0.030161`.
  - Seen (`K=110`): `Tx1-70M` Pearson `0.378289` (`[0.327283, 0.428301]`), RMSE `0.027954` vs `expr_raw` Pearson `0.391363` (`[0.340914, 0.442584]`), RMSE `0.027661`.
- **Donor 1 Paired Cap-Sensitivity Pilot (`K=5` drugs, `16` frozen strata):** Extending `max_new_tokens` from `2048` → `4096` → `8192` degrades `strict_zs_tahoe` RMSE from `0.031471` → `0.033199` → `0.049817` (`+58.3%` drug-clustered; stratum-weighted `0.031386` → `0.053049`, `+69.0%`) and `calibrated_fold_local_tahoe` RMSE from `0.026420` → `0.028002` → `0.035154` (`+33.1%` drug-clustered; stratum-weighted `0.026774` → `0.037353`, `+39.5%`), while Pearson falls from `0.200662` → `0.194137` → `0.186822`.
- **`ORACLE_GT_LIST_DIAGNOSTIC` (Non-Causal Upper Bound):** Feeding held-out ground-truth residual lists into the Eq. M.10 local decoder yields stratum-weighted RMSEs from `oracle_gt_eval.json` of `0.024541` (Donor 1), `0.026031` (Donor 2), and `0.032497` (Donor 3) — corresponding equal-drug RMSEs `0.024551`, `0.026382`, and `0.032102`, versus `0.015124`, `0.016101`, and `0.016718` under true-magnitude Eq. M.8 selection in Section 4 — cleanly isolated from all primary tables.

---

## 4. Secondary Outcomes & Clean Baselines Supplement

- **Matched Decoded Spearman (`secondary_metrics`):** `strict_zs_tahoe` `0.010450` (`[0.003997, 0.018302]`), `calibrated_fold_local_tahoe` `0.057518` (`[0.030972, 0.082253]`), `calibrated_fold_local_op3_local` `0.062103` (`[0.035180, 0.088077]`), `eval_4bit_off_tahoe` `0.055170`, `eval_4bit_off_op3_local` `0.060003`, `eval_4bit_qlora_tahoe` `0.047386`, `eval_4bit_qlora_op3_local` `0.061689`. Top-100 signed recall rises from `0.146558` (`4-bit Off`) to `0.434613` (`4-bit QLoRA-On`).
- **Pathway Diagnostics (`pathway_diagnostics`):** All `27` arms × `2` nulls report `0` missing `ifng_n_finite_boot` / `ifna_n_finite_boot` counts. Across all `108` exploratory matched-minus-reassigned intervals, `0/108` are strictly positive, `107/108` span zero, and `1/108` is strictly negative favoring reassignment (Donor 1 `eval_4bit_off_op3_local` length-conditioned IFN-alpha: `-0.418281`, `95% CI [-0.701334, -0.081469]`).
- **Equal-Donor Clean Baselines & Post-Hoc Controls (`clean_baselines_summary`, `posthoc_controls`):**
  - Unseen (`K=28`): `FoldLocal_MeanShift` Pearson `0.248026` (RMSE `0.029227`, Spearman `0.066165`); `GroupedCV_Ridge` Pearson `0.270058` (RMSE `0.029312`, Spearman `0.076079`). Post-hoc drug-blind `CellType_MeanShift` achieves `0.279708` (`[0.205625, 0.342887]`, RMSE `0.029152`), with paired `GroupedCV_Ridge - CellType_MeanShift = -0.009650` (`[-0.022401, +0.005054]`). Paired `expr_raw - Tx1` Pearson difference is `+0.014464` (`[+0.009788, +0.018681]`), paired QLoRA sign-accuracy matched-minus-length-null gain contrast is `+0.006735` (`[-0.011205, +0.025129]`), and equal-drug oracle RMSEs (`0.024551` / `0.026382` / `0.032102`) sit above true-magnitude Eq. M.8 selection (`0.015124` / `0.016101` / `0.016718`).
  - Seen (`K=110`): `FoldLocal_MeanShift` Pearson `0.336285` (RMSE `0.028734`); `GroupedCV_Ridge` Pearson `0.403603` (RMSE `0.027438`, Spearman `0.158104`); `SameDrug_TrainDonor_Mean` Pearson `0.384194` (RMSE `0.028857`, Spearman `0.165819`); post-hoc `CellType_MeanShift` Pearson `0.366409` (`[0.328553, 0.403402]`, RMSE `0.028390`); paired `expr_raw - Tx1` Pearson difference `+0.013074` (`[+0.010427, +0.015716]`).

---

## 5. Provenance, Parity & Reproducibility Inventory

- **Deterministic Aggregation:** Re-running [scripts/07_aggregate_paper_results.py](file:///E:/CellGemma/scripts/07_aggregate_paper_results.py) with `--require-complete-campaign` emits `warnings: []` (`is_final_3donor_pinned=true`, `is_complete_campaign_3donor_pinned=true`, `all_calibration_checks_verified=true`, `all_factorial_provenance_verified=true`) and produces bit-for-bit identical SHA-256 outputs across [paper/paper_summary.json](file:///E:/CellGemma/paper/paper_summary.json), all 10 files in [paper/tables/](file:///E:/CellGemma/paper/tables), and all 8 chart PNG/SVG files (`fig1`–`fig4`) in [paper/figures/](file:///E:/CellGemma/paper/figures).
- **Parity & Binary Storage Scope:** BF16 (`job1_parity_and_cap/bf16_parity.json`) and all `6/6` 4-bit greedy KV-cache parity gates (`parity_4bit_{adapter_off,qlora_on}.json`, Donors 1–3) pass (`passed=true`). `paper_summary.json` records `all_factorial_local_binaries_present=true`, `all_factorial_local_hashes_verified=true`, and `factorial_provenance_scope="metadata_stage1_and_local_binary_hashes_verified"`: all Stage-1 JSONLs, metadata, SHA-256 digests, QLoRA adapters across Donors 1–3 (`adapter_model.safetensors` single-file SHA-256 digests `986a1523279545219cfcb98dff73a2ca88864f10133e390db874905ac5035f27`, `0664c8361e066270c02d38324d4f50cbddc5264de2eac1bd7c7836ab39e76b14`, and `59c67f95587496bc182a0882ceec0b82c7e223709a709b7dedb3e16821e4596e`; corresponding PEFT directory SHA-256 digests `58238b96f4328f3754cb91f45fc510a8b0c38ec4ae7f4561eb41e46fe95cf482`, `a332a62f176492abbd974f9286a5351756a9570e8c1728af21afcebc80f6ab18`, and `d0b1f554053289800cb0e60c08d6f731008df2c8e44ed5916364ee5d532a5c48`), and factorial `predictions.npz` matrices are hash-verified locally and mirrored in private Hugging Face storage.
- **Verification Suite, Manuscript & Visual Deliverables:** Backed by the verified unit and contract test suite (`110/110` passing `pytest` tests across `6` modules). The sole-author research manuscript (*CellGemma and Tahoe-x1 trail simple linear baselines in primary human immune cells*) is in [paper/MANUSCRIPT.md](file:///E:/CellGemma/paper/MANUSCRIPT.md), accompanied by the BioRender-style graphical abstract [paper/figures/graphical_abstract.png](file:///E:/CellGemma/paper/figures/graphical_abstract.png) and rebuild guide [paper/figures/GRAPHICAL_ABSTRACT_BIORENDER_GUIDE.md](file:///E:/CellGemma/paper/figures/GRAPHICAL_ABSTRACT_BIORENDER_GUIDE.md).
