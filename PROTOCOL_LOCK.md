# PROTOCOL LOCK — Independent Audit & Adaptation of google/cellgemma-e4b

**Status:** Methodology corrected before causal-gate execution (2026-12-02 IST).
This lock specifies analyses, not completed experiments or positive findings.
**Read-only reference root:** `E:\Virtual Cell Paper\cmonge_reusability\`.
Never modify that repository. Target venues remain Nature Machine Intelligence,
CMPB, Briefings in Bioinformatics, and Cell Systems.

## 1. Research questions and claim boundaries

1. **RQ1 — External transfer to OP3 / GSE279945:** Assess transfer across
   **3-donor leave-one-donor-out cross-validation**, four cell types (B, Myeloid,
   NK, T), and the locked 110 seen / 28 unseen drug split. Donor 1 is the
   development fold. Donors 2 and 3 contribute treatment labels to Donor 1's
   training statistics; they are **not wholly untouched prospective donors**.
   Freeze analysis choices after development and report all folds as
   cross-validation, disclosing donor outcome inspection or subsequent tuning.
2. **RQ2 — Mean reliance and drug-specific Stage-1 information:** Test whether
   matched residual text improves over both mean shift and reassigned text.
   Unemitted genes have zero residual and **bypass the Stage-2 MLP**. Their
   contraction toward baseline is **Stage-1 residual omission / mean-reliance**,
   not evidence that the MLP contracts those genes. Evaluate intrinsic token
   sign/rank separately from decoded magnitude calibration on emitted genes.
3. **RQ3 — Target-assay calibration:** Compare fold-local means, Stage-2 refits,
   and (only after the gate below) Stage-1 QLoRA with clean same-scale baselines.
   Frozen CMonge, PCA50+OT, scGen, chemCPA, Tahoe-x1, or GENESIS results require
   matched preprocessing, gene scope, split, and estimand before superiority
   claims. Single-cell two-draw scores cannot be compared directly with
   equal-drug pseudobulk scores.
4. **RQ4 — In-corpus calibration:** SciPlex3 and Parse-10M are in CellGemma's
   training corpus; their analyses are calibration checks, not external
   generalization evidence.

OP3 is an external assay relative to the documented ten training screens.
**OP3-split unseen drugs** means the 28 drugs withheld from OP3 fitting.
It does **not** establish absence from CellGemma's ten pretraining/fine-tuning
screens. Drug-level corpus novelty requires a separate identity/alias audit;
do not call these 28 drugs globally novel without that evidence.

## 2. Canonical count preprocessing and provenance

Source: `data/op3/GSE279945_sc_counts_processed.h5ad` under the read-only
reference root (298,087 cells; processed X has 21,265 genes). Processed `X`
is transformed and must not be treated as UMI counts. Canonical pipeline:

1. Read **raw/X integer UMI counts**; validate finite nonnegative integer values.
2. Subset/map to **13,691 canonical HGNC protein-coding genes from
   kg_sentences.json**. Preserve ordered genes and mapping/filter decisions;
   fail or disclose any departure from this universe.
3. Sum counts into treated/control pseudobulks; normalize each pseudobulk's
   retained-gene library sum to **target depth 1,543**, matching Tahoe Table M.4,
   then apply **log1p**. Do not substitute averaged transformed cell expression.
4. Export `data/op3_raw_pc_pseudobulk/op3_pseudobulk_bundle.npz`, metadata,
   `fold_mean_deltas.json`, `normalization_audit.json`, and `bundle_checksums.json`.
   Retain `X_ctrl_counts`, `X_treat_counts`, `X_ctrl_unique`, `X_treat`, ordered
   genes, IFN panels, and present locked donor-panel indices.

Legacy transformed-X `data/op3_pseudobulk/` is diagnostic only. Primary results
use the canonical bundle. Retain normalization audits, source/split/gene hashes,
model/decoder revisions, and generation settings. Check distributions against
`controls_sample.json`; matching depth alone does not prove domain match.

All deltas are **natural-log expression differences**:
`log1p(normalized_treat) - log1p(normalized_control)`, not log2 LFC and not an
exact log expression ratio. Legacy NPZ `pred_lfc`/`true_lfc` retain these units;
new continuous metric columns use `delta_natlog_*`.

Reference artifacts: `manifests/stage1_op3_manifest.json` and
`manifests/hallmark_gene_sets.json`; frozen Stage-3 summaries are contextual,
not automatically same-scale baseline evidence.

## 3. Leakage rules and distinct experimental tracks

Pure DMSO controls must satisfy `sm_name.strip().lower() == "dimethyl sulfoxide"`,
match `(donor_id, plate_name, cell_type)`, have zero treated/control plate-well
overlap and at least 30 cells per treated and control stratum.

**Strict Zero-Shot Transfer:** shipped Stage-1 model, shipped Stage-2 decoder,
and that decoder's shipped `mean_delta_global`; **zero OP3 treatment labels**
for fitting, mean estimation, or selection. OP3 DMSO source profiles and treatment
labels have input and evaluation roles respectively. Report
`--mean-source decoder_pretrained` and decoder identity.

**Target-Assay Calibration:** any fold-local OP3 mean and/or refit Stage-2
uses target-assay treatment information and must be labeled calibration, even
with frozen Stage-1 weights. For each held-out donor, all training statistics,
decoder parameters/BatchNorm statistics, adapters, and hyperparameter selection
use **donor_id != test_donor AND is_seen_drug** only. Fold-local mean with a
shipped decoder is calibrated transfer, not strict zero-shot.

Prompt fidelity: exact model-card PREAMBLE and ordering, Drug name, Drug SMILES,
available concentration, Source, Mean Global prediction, Target; uppercase genes,
descending top-1,000 positive genes; exact Gemma wrapper
`<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`,
`add_special_tokens=False`, no system or think token. Preserve Stage-1 text and
provenance; parser/decoder ablations do not regenerate text.

## 4. Mandatory Stage-1 causal gate before QLoRA

**Spend no QLoRA budget until matched-vs-reassigned Stage-1 control on all
28 OP3-split unseen drugs is complete.** Run
`scripts/05_causal_control_and_baselines.py` with
`--subset unseen_drugs --n-perms 20 --n-boot 1000` and full cached coverage.
Partial coverage, small smoke tests, or seen/all-drug diagnostics cannot satisfy
this gate. Record donor and transfer/calibration track; one fold is not
three-fold confirmation.

Hold donor, cell type, control, baseline mean, decoder, and scored genes fixed:

- **Matched first_wins:** own drug text, first-valid-token conflict handling,
  nonnegative expression clamp.
- **Matched hf_reference:** exact same text, duplicate-token/overwrite reference
  parser and no clamp, quantifying parser/clamp drift.
- **Reassigned first_wins:** 20 seeded one-to-one permutations of cached text
  within donor/cell type, always a different drug. Minimum-cost matching prefers
  close dose then generated-token count, with random tie jitter. Preserve every
  stratum; fail if a different-drug bijection is impossible. Repeated assignments
  are allowed when constraints force them. Save maps. Average metrics across
  permutations, not expression vectors.
- **Mean shift alone:** empty text, zero residual, identical fixed baseline.

Average strata within drug then drugs equally. Report levels and paired
Matched-minus-Reassigned and Matched-minus-MeanShift differences, with
1,000-resample drug-clustered percentile 95% CIs and shared paired draws.
CIs condition on cached generations and the fixed reassignment ensemble;
they do not capture generation-seed uncertainty or establish causal biology.

**Gate verdict:** SIGNAL_CONFIRMED only if the lower 95% bound for paired
Matched-minus-Reassigned delta Pearson is strictly positive **and** intrinsic
matched sign accuracy exceeds reassigned. Otherwise report
NO_DRUG_SPECIFIC_STAGE1_SIGNAL; overall Pearson alone cannot justify QLoRA.
Diagnostic verdicts must state mandatory coverage/resampling eligibility.
Undefined statistics cannot count as a pass.

### Protocol Amendment (2026-12-03): Post-Negative-Gate Stage-1 Adaptation & 2×2 Factorial

All 15/15 frozen Stage-1 causal gate arms across Donors 1, 2, and 3 (`315` unseen
strata, `28` unseen drugs × 3 donors; strict Tahoe, fold-local Tahoe/SciPlex/Parse,
and fold-local OP3 Eq. M.10 Stage-2 decoder) returned `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`
under both length-conditioned exact-control reassignment (`n_perms=20`) and
unconditional uniform exact-control derangement (`n_uniform_perms=200`).

Following pre-GPU methodological review (2026-12-03), we record
an explicit **post-negative-gate adaptation amendment**:

1. **Scientific purpose:** Frozen inference cannot justify QLoRA as an
   *improvement on an already-working transfer signal*. Instead, Stage-1 QLoRA
   (4-bit NF4, Eq. M.8 alternating residual targets, `min_abs_res=0.05`,
   `max_target_genes=256`, `max_seq_len=8192`, 2 epochs on training-fold seen
   drugs only) is executed explicitly as a **rescue test** to answer whether
   in-domain PBMC fine-tuning creates drug-specific Stage-1 residual signal where
   frozen CellGemma had none.
2. **2×2 Factorial Decomposition:** On each held-out donor's unseen drugs, cross
   `{4-bit Adapter-Off, 4-bit QLoRA Adapter-On} × {Shipped Tahoe Decoder, OP3-Local Eq. M.10 Decoder}`
   under identical fold-local mean shift, 2,048-token cap, pinned HF revision
   (`6212145e0131d3744171739ea5232afc6aaa7c76`), and exact-control + 200-uniform
   causal gates.
3. **Prospective rescue criterion & null preservation:** A Donor 1 *rescue signal*
   requires (a) positive 95% drug-clustered lower bound for `(QLoRA − Adapter-Off)`
   delta Pearson with the shipped Tahoe decoder, (b) positive `Matched − Reassigned`
   lower bound, and (c) higher matched than reassigned Stage-1 sign accuracy; report
   the separate contrast against `FoldLocal_MeanShift` for practical utility. When
   compute allows, replicate the unchanged recipe across Donors 2 and 3 regardless
   of whether Donor 1 is positive or null to preserve a complete 3-fold adaptation
   claim (never tune LR/rank/epochs on Donor 1 unseen outcomes).
4. **Explicit opt-in safeguard:** Automated QLoRA launchers require explicit
   opt-in (`--allow-negative-stage1-gate`) when frozen causal gate verdicts are
   `NO_DRUG_SPECIFIC_STAGE1_SIGNAL`, so future runs cannot silently bypass Section 4.
5. **Distinction between trained local decoder and oracle diagnostic:**
   `OP3-Local Eq. M.10 Decoder` (`decoder_train_source="ground_truth_eq_m8"`,
   trained on training-fold seen drugs per DeepMind §M.1.3 Eq. M.10) evaluated on
   **generated** Stage-1 text is a legitimate leak-free Stage-2 adaptation arm, NOT
   an oracle diagnostic. Only `oracle_gt_eval.json` (`label="ORACLE_GT_LIST_DIAGNOSTIC"`,
   evaluating held-out ground-truth residual gene lists) is labeled an oracle
   decoder-fidelity diagnostic.

## 5. Intrinsic metrics, continuous metrics, and clean baselines

Stage-1 metrics use parsed signs/ranks against **true_expr - baseline**, with
**zero Stage-2 MLP involvement**: emitted scored-gene fraction, emitted sign
accuracy, top-50 emitted sign accuracy, emitted signed-rank Spearman
(+/-1/(1+r)), and correct-sign recall of true top-100 absolute residual genes.
Compare matched and reassigned on all metrics. Ranks are within up/down lists;
top-50 interleaves by rank, ties by up before down then symbol. Empty emission
has undefined sign accuracy and zero coverage/recall. Zero true residual has no
correct positive/negative sign. Undefined metrics are null, not imputed.

Stage-2: delta_natlog_pearson, delta_natlog_spearman, delta_natlog_rmse,
residual_lift_pearson over mean shift, matched_minus_reassigned_pearson with CI,
and ifng_drug_spearman / ifna_drug_spearman. Pathways average genes per stratum
then strata per drug and correlate across drugs; bootstrap paired drug clusters.
Average nonlinear null pathway correlations over permutations. Full canonical
genome is primary; locked donor panels are labeled secondary analyses and fixed
across conditions.

Clean baselines use identical canonical bundle, fold, subset, and scored genes:

- **Identity:** zero predicted delta.
- **FoldLocal_MeanShift:** max(0, ctrl + mean_train_delta) - ctrl, using training
  donors and seen drugs only.
- **GroupedCV_Ridge:** SMILES char n-gram TF-IDF plus cell-type one-hot, predicting
  residual over fold-local mean shift. GroupKFold by sm_name selects alpha;
  fit vocabularies and means separately inside each training split, then refit
  all permissible training strata.
- **SameDrug_TrainDonor_Mean:** seen-only empirical reference/ceiling; same
  (sm_name, cell_type) training-donor mean delta, fallback same drug. It is not
  an unseen-drug predictor or guaranteed mathematical bound.

Secondary diagnostics: delta std ratio, across-stratum contraction, emitted
fraction, IFN top/bottom responder signed errors. Pseudobulk variance does not
establish single-cell variance preservation. Deliver clean_baselines_summary.csv,
causal_control_summary.csv, and causal_control_summary.json with gate eligibility.

## 6. Completed Campaign & Post-Hoc Controls Record (2026-12-05)

1. **Completed Prespecified Execution:** All `15/15` frozen arms and all
   `12/12` amended 2×2 factorial arms completed across Donors 1, 2, and 3
   (`315` unseen test strata across `K = 28` common OP3-split unseen drugs,
   `13,691` canonical HGNC protein-coding genes, pinned revision
   `6212145e0131d3744171739ea5232afc6aaa7c76`, canonical bundle SHA-256
   `158716983e958d32ae479bb7352224289230016f67919eb4376c33fec134df26`),
   returning `NO_DRUG_SPECIFIC_STAGE1_SIGNAL` on `15/15` frozen donor-arm pairs
   and `NO_RESCUE_SIGNAL` on both Donor 1 and the pooled 3-donor cohort.
2. **Post-Hoc Controls Demarcation:** Secondary post-hoc checks added in
   `paper/paper_summary.json` under `posthoc_controls`—specifically drug-blind
   `CellType_MeanShift` (unseen `K = 28` and seen `K = 110`) and paired
   `GroupedCV_Ridge - CellType_MeanShift`, paired `expr_raw - Tx1` contrasts
   (unseen and seen), paired QLoRA sign-accuracy matched-minus-length-null gain
   contrast, the `108`-interval exploratory pathway CI summary, and equal-drug
   vs. true-magnitude Eq. M.8 oracle RMSE—are explicitly separated from the
   prespecified gates in Sections 4–5 and did not alter any locked gate rule.
3. **Final Verification Enforcement:** Raw integer UMI finiteness and
   nonnegativity checks plus `--revision` pinning are enforced in
   `scripts/00_prepare_op3_pseudobulk.py`, `bundle_checksums.json` verification
   is enforced by default in `scripts/04_run_tahoex1_control.py`, and
   `scripts/07_aggregate_paper_results.py` verifies local binary SHA-256 digests
   across all factorial `predictions.npz` and `adapter_model.safetensors` files
   (`all_factorial_local_hashes_verified=true`, backed by `110/110` passing
   `pytest` unit and contract tests).
