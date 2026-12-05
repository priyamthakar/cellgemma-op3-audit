"""Publication tables and figures with a joint, paired drug-cluster bootstrap.

Reads saved artifacts without loading model weights or modifying inputs. Missing experiments are reported, not
imputed. CIs condition on observed donors and saved predictions/reassignments.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cellgemma_client import atomic_write_text, sha256_directory, sha256_file, verify_bundle_checksums

PINNED_REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
PREVIEW_BANNER = "**[EXPLORATORY PARTIAL PREVIEW — NOT FINAL 3-DONOR PINNED]**"
CI_NOTE = "CI conditional on the observed OP3 donors; equal donor and equal drug weighting"
FROZEN = ["strict_zs_tahoe", "calibrated_fold_local_tahoe", "calibrated_fold_local_sciplex",
          "calibrated_fold_local_parse", "calibrated_fold_local_op3_local"]
FACTORIAL = ["eval_4bit_off_tahoe", "eval_4bit_off_op3_local",
             "eval_4bit_qlora_tahoe", "eval_4bit_qlora_op3_local"]
METRICS = ["delta_natlog_pearson", "delta_natlog_rmse", "stage1_sign_acc"]
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
TABLES = ["table1_frozen_3donor_unseen", "table2_causal_gate_and_uniform",
          "table3_qlora_local_decoder_factorial", "table4_tahoex1_and_cap_sensitivity",
          "table5_per_drug_28_unseen"]
METHOD_LABELS = {
    "strict_zs_tahoe": "Strict ZS Tahoe",
    "calibrated_fold_local_tahoe": "Cal. Tahoe",
    "calibrated_fold_local_sciplex": "Cal. SciPlex",
    "calibrated_fold_local_parse": "Cal. Parse",
    "calibrated_fold_local_op3_local": "Cal. OP3-Local",
    "eval_4bit_off_tahoe": "4-bit Off Tahoe",
    "eval_4bit_off_op3_local": "4-bit Off OP3-Local",
    "eval_4bit_qlora_tahoe": "4-bit QLoRA Tahoe",
    "eval_4bit_qlora_op3_local": "4-bit QLoRA OP3-Local",
}
CONTRAST_LABELS = {
    "QLoRA_Stage1_Effect": "QLoRA Stage-1 (at Tahoe)",
    "QLoRA_Stage1_Effect_OP3Local": "QLoRA Stage-1 (at OP3-Local)",
    "LocalDecoder_Stage2_Effect": "OP3-Local Stage-2 (at Adapter-Off)",
    "LocalDecoder_Stage2_Effect_QLoRAOn": "OP3-Local Stage-2 (at QLoRA-On)",
    "Joint_Adaptation_Effect": "Joint Adaptation (2\u00d72 vs Off+Tahoe)",
    "Interaction": "2\u00d72 Interaction",
}
REF_CELLS = {
    "QLoRA_Stage1_Effect": "Tahoe",
    "QLoRA_Stage1_Effect_OP3Local": "OP3-Local",
    "LocalDecoder_Stage2_Effect": "Adapter-Off",
    "LocalDecoder_Stage2_Effect_QLoRAOn": "QLoRA-On",
    "Joint_Adaptation_Effect": "4-bit Adapter-Off + Tahoe",
    "Interaction": "2x2",
}


def _rel_posix(val, base_dir):
    if not isinstance(val, str) or not val:
        return val
    try:
        base = Path(base_dir).resolve()
        p = Path(val)
        p_res = p.resolve() if p.is_absolute() else (Path.cwd() / p).resolve()
        return p_res.relative_to(base).as_posix()
    except Exception:
        return val.replace("\\", "/")


def _slim_embedded(obj, base_dir, key_name=None):
    path_keys = {"path", "run_summary_path", "fold_mean_deltas_path", "lora_adapter",
                 "stage1_generations_jsonl", "pred_dir", "out_dir", "bundle_dir",
                 "custom_decoder_path", "reuse_stage1_jsonl"}
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in {"symbol_to_ensembl", "assignment_indices", "uniform_assignment_indices"}:
                continue
            if k == "sources" and isinstance(v, list):
                out[k] = [_rel_posix(x, base_dir) if isinstance(x, str) else _slim_embedded(x, base_dir) for x in v]
            elif k in path_keys or (k == "decoder" and isinstance(v, str) and ("/" in v or "\\" in v)):
                out[k] = _rel_posix(v, base_dir)
            else:
                out[k] = _slim_embedded(v, base_dir, k)
        return out
    if isinstance(obj, list):
        return [_slim_embedded(v, base_dir, key_name) for v in obj]
    return obj


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def donor_tags(donors):
    return dict(n_donors_present=len(donors), donors_included=";".join(sorted(donors)))


def joint_bootstrap(frame, columns, n_boot=2000, seed=42, drugs=None, draws=None):
    """Return estimates, per-drug means, replicates and shared draw indices.

    All columns must be paired on the same rows. Replicates sample drugs ONCE
    for all donors/columns; never resample donors or cell types. Repeated rows
    within a cell type are averaged first to retain equal cell-type weighting.
    Missing values invalidate that metric's CI rather than changing its weights.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    donors = sorted(frame.donor.unique())
    common = set.intersection(*(set(frame.loc[frame.donor == d, "drug"]) for d in donors)) if donors else set()
    drugs = sorted(common) if drugs is None else list(drugs)
    if not drugs or not set(drugs) <= common:
        raise ValueError("Every included donor must contain every bootstrap drug")
    cell = frame.groupby(["donor", "drug", "cell_type"], sort=True)[columns].agg(lambda x: x.mean(skipna=False))
    donor_drug = cell.groupby(level=["donor", "drug"])[columns].agg(lambda x: x.mean(skipna=False))
    index = pd.MultiIndex.from_product([donors, drugs], names=["donor", "drug"])
    cube = donor_drug.reindex(index).to_numpy().reshape(len(donors), len(drugs), len(columns))
    per_drug = cube.mean(axis=0)
    if draws is None:
        draws = np.random.default_rng(seed).integers(0, len(drugs), size=(n_boot, len(drugs)))
    if draws.shape != (n_boot, len(drugs)):
        raise ValueError("draws must have shape (n_boot, n_drugs)")
    samples = per_drug[draws].mean(axis=1)
    estimates = []
    for i, name in enumerate(columns):
        valid = np.isfinite(per_drug[:, i]).all()
        lo, hi = np.percentile(samples[:, i], [2.5, 97.5]) if valid else (np.nan, np.nan)
        estimates.append(dict(metric=name, estimate=per_drug[:, i].mean(), ci95_lo=lo, ci95_hi=hi,
                              n_drugs=len(drugs), status="ok" if valid else "missing_metric_values",
                              ci_note=CI_NOTE, **donor_tags(donors)))
    return estimates, pd.DataFrame(per_drug, index=drugs, columns=columns), samples, draws


def normalize(frame, donor):
    if "donor_id" in frame and not set(frame["donor_id"].astype(str).unique()) <= {donor}:
        raise ValueError(f"Unexpected donor_id in paired input for {donor}")
    frame = frame.copy()
    if "is_seen_drug" in frame:
        seen = frame.is_seen_drug.astype(str).str.lower()
        frame = frame.loc[~seen.isin(["true", "1", "1.0"])].copy()
    frame["donor"] = donor
    if "sm_name" in frame:
        frame["drug"] = frame.sm_name.astype(str)
    if "drug" not in frame or "cell_type" not in frame:
        parts = frame.stratum_id.astype(str).str.split("|", regex=False)
        if parts.map(len).min() < 4:
            raise ValueError("stratum_id must encode donor|plate|drug|cell_type")
        frame["drug"] = parts.str[-2]
        frame["cell_type"] = parts.str[-1]
    if "stratum_id" not in frame:
        frame["stratum_id"] = frame.drug + "|" + frame.cell_type
    if frame.stratum_id.duplicated().any():
        raise ValueError("Duplicate stratum_id in paired input")
    for src, dst in [("matched_pearson", METRICS[0]), ("matched_rmse", METRICS[1])]:
        if src in frame:
            frame[dst] = frame[src]
    return frame


def companion_metadata(root, directory, path):
    summary_path = path / "causal_control_summary.json"
    causal = read_json(summary_path) if summary_path.exists() else {}
    # Gate directories are companions of the evaluation directory, not evaluations.
    evaluation = path.name.removeprefix("causal_exactctrl_").removeprefix("causal_")
    candidates = [directory / evaluation / "run_summary.json", path / "run_summary.json"]
    run_path = next((p for p in candidates if p.exists()), None)
    run = read_json(run_path) if run_path else {}
    decoder = str(run.get("decoder", causal.get("decoder", ""))).replace("\\", "/")
    decoder_paths = [path / "decoder_provenance.json", directory / evaluation / "decoder_provenance.json"]
    if decoder:
        ref = Path(decoder)
        decoder_paths += [ref / "decoder_provenance.json",
                          root.parent / ref / "decoder_provenance.json",
                          root / ref.name / "decoder_provenance.json"]
    dp = next((p for p in decoder_paths if p.is_file()), None)
    provenance = read_json(dp) if dp else {}
    return causal, run, provenance, str(run_path) if run_path else None


def stage1_is_pinned(run, run_path, evaluation_dir):
    if run.get("revision") != PINNED_REVISION or run.get("resolved_revision") != PINNED_REVISION:
        return False
    effective_rev = run.get("effective_stage1_resolved_revision", run.get("resolved_revision"))
    if effective_rev != PINNED_REVISION:
        return False
    prov_paths = {Path(run_path).parent, evaluation_dir}
    provenances = [read_json(p / "stage1_provenance.json") for p in sorted(prov_paths)
                   if (p / "stage1_provenance.json").is_file()]
    reuse_recorded = run.get("reuse_stage1_jsonl") or "source_stage1_resolved_revision" in run
    if reuse_recorded and not any(p.get("source_stage1_resolved_revision") == PINNED_REVISION for p in provenances):
        return False
    for record in [run, *provenances]:
        if record.get("stage1_revision_verified") is False:
            return False
        for key in ("resolved_revision", "effective_stage1_resolved_revision", "source_stage1_resolved_revision"):
            if record.get(key, PINNED_REVISION) != PINNED_REVISION:
                return False
    return True


def discover(root):
    groups = {"frozen": {}, "factorial": {}}
    sources, warnings = [], []
    for number in range(1, 4):
        donor = f"Donor {number}"
        pinned = root / f"donor{number}_unseen_pinned"
        historical = number == 1 and not pinned.exists()
        base = root / "donor1_unseen" if historical else pinned
        for group, methods, directory in [("frozen", FROZEN, base),
                                           ("factorial", FACTORIAL, root / f"donor{number}_qlora_factorial")]:
            for method in methods:
                prefix = "causal_exactctrl_" if group == "frozen" and historical else "causal_"
                path = directory / (prefix + method)
                # This is filename discovery only. Identity and oracle status come from metadata.
                if not path.exists() and method.endswith("op3_local"):
                    path = directory / (prefix + method + "_gt")
                csv = path / "per_stratum_paired_metrics.csv"
                if not csv.exists():
                    continue
                causal, run, decoder, run_path = companion_metadata(root, directory, path)
                oracle = any(m.get("label") == "ORACLE_GT_LIST_DIAGNOSTIC" for m in [causal, run, decoder])
                if oracle:
                    warnings.append(f"Oracle-labelled gate excluded from primary arms: {path}")
                    continue
                if method.endswith("op3_local") and not (
                    decoder.get("decoder_train_source") == "ground_truth_eq_m8"
                    and decoder.get("loss") == "asymmetric_eq_m10"
                    and run.get("mean_source") == "fold_local"
                ):
                    warnings.append(f"Unverified fold-local decoder metadata: {path}")
                    continue
                frame = normalize(pd.read_csv(csv), donor)
                if frame.empty:
                    warnings.append(f"No unseen strata: {csv}")
                    continue
                groups[group].setdefault(method, []).append(frame)
                evaluation = path.name.removeprefix("causal_exactctrl_").removeprefix("causal_")
                revision_verified = stage1_is_pinned(run, run_path, directory / evaluation)
                provenance = ("historical_unpinned" if historical else "pinned" if revision_verified else "unverified_revision") if group == "frozen" else "factorial"
                extra = {}
                if group == "factorial":
                    qp = directory / "adapter" / "qlora_provenance.json"
                    po = directory / "parity_4bit_adapter_off.json"
                    pq = directory / "parity_4bit_qlora_on.json"
                    extra = dict(
                        qlora_provenance=read_json(qp) if qp.is_file() else {},
                        parity_4bit_adapter_off=read_json(po) if po.is_file() else {},
                        parity_4bit_qlora_on=read_json(pq) if pq.is_file() else {},
                    )
                sources.append(dict(group=group, method=method, donor=donor, path=str(path),
                                    provenance=provenance, stage1_revision_pinned=revision_verified,
                                    oracle_diagnostic=False,
                                    decoder_train_source=decoder.get("decoder_train_source"),
                                    decoder_provenance=decoder, run_summary=run,
                                    run_summary_path=run_path, summary=causal, **extra))
                if not causal:
                    warnings.append(f"Missing companion summary: {path}")
    return groups, sources, warnings


def _factorial_source_issues(source, all_factorial, bundle_sha=None):
    issues = []
    run = source.get("run_summary") or {}
    donor = source["donor"]
    method = source["method"]
    if run.get("mean_source") != "fold_local":
        issues.append(f"{source['path']}: mean_source must be 'fold_local'")
    if run.get("load_in_4bit") is not True:
        issues.append(f"{source['path']}: load_in_4bit must be True")
    if run.get("max_new_tokens") != 2048:
        issues.append(f"{source['path']}: max_new_tokens must be 2048")
    if bundle_sha and run.get("bundle_sha256") != bundle_sha:
        issues.append(f"{source['path']}: bundle_sha256 mismatch")
    elif not run.get("bundle_sha256"):
        issues.append(f"{source['path']}: missing bundle_sha256")

    if method.startswith("eval_4bit_off_"):
        if run.get("lora_adapter_sha256") is not None or run.get("lora_adapter"):
            issues.append(f"{source['path']}: adapter-off arm unexpectedly records lora_adapter")
        po = source.get("parity_4bit_adapter_off") or {}
        if po.get("passed") is not True or po.get("load_in_4bit") is not True:
            issues.append(f"{source['path']}: missing or failed parity_4bit_adapter_off.json")
        if po.get("revision") != PINNED_REVISION:
            issues.append(f"{source['path']}: parity_4bit_adapter_off revision mismatch")
        if not po.get("bundle_sha256") or (bundle_sha and po.get("bundle_sha256") != bundle_sha):
            issues.append(f"{source['path']}: parity_4bit_adapter_off bundle_sha256 mismatch")
    elif method.startswith("eval_4bit_qlora_"):
        ahash = run.get("lora_adapter_sha256")
        if not isinstance(ahash, str) or not ahash:
            issues.append(f"{source['path']}: missing lora_adapter_sha256")
        siblings = [s for s in all_factorial if s["donor"] == donor and s["method"].startswith("eval_4bit_qlora_")]
        if any((s.get("run_summary") or {}).get("lora_adapter_sha256") != ahash for s in siblings):
            issues.append(f"{source['path']}: mismatched lora_adapter_sha256 across {donor} QLoRA arms")
        qp = source.get("qlora_provenance") or {}
        if qp.get("test_donor") != donor or qp.get("revision") != PINNED_REVISION:
            issues.append(f"{source['path']}: invalid or missing adapter/qlora_provenance.json")
        if bundle_sha and qp.get("bundle_sha256") != bundle_sha:
            issues.append(f"{source['path']}: qlora_provenance bundle_sha256 mismatch")
        elif not qp.get("bundle_sha256"):
            issues.append(f"{source['path']}: qlora_provenance missing bundle_sha256")
        pq = source.get("parity_4bit_qlora_on") or {}
        if pq.get("passed") is not True or pq.get("load_in_4bit") is not True or not pq.get("lora_adapter"):
            issues.append(f"{source['path']}: missing or failed parity_4bit_qlora_on.json")
        if pq.get("revision") != PINNED_REVISION:
            issues.append(f"{source['path']}: parity_4bit_qlora_on revision mismatch")
        if not pq.get("bundle_sha256") or (bundle_sha and pq.get("bundle_sha256") != bundle_sha):
            issues.append(f"{source['path']}: parity_4bit_qlora_on bundle_sha256 mismatch")
        if pq.get("lora_adapter_sha256") != ahash:
            issues.append(f"{source['path']}: parity_4bit_qlora_on adapter hash mismatch")

    if method.endswith("op3_local"):
        dp = source.get("decoder_provenance") or {}
        if dp.get("decoder_train_source") != "ground_truth_eq_m8" or dp.get("loss") != "asymmetric_eq_m10":
            issues.append(f"{source['path']}: invalid local decoder provenance")
        if dp.get("test_donor") != donor or dp.get("revision") != PINNED_REVISION:
            issues.append(f"{source['path']}: local decoder fold/revision mismatch")
        if not dp.get("bundle_sha256") or (bundle_sha and dp.get("bundle_sha256") != bundle_sha):
            issues.append(f"{source['path']}: local decoder bundle_sha256 mismatch")
        base_method = method.replace("_op3_local", "_tahoe")
        base_src = next((s for s in all_factorial if s["donor"] == donor and s["method"] == base_method), None)
        if base_src is not None:
            s1 = run.get("stage1_generations_sha256")
            b1 = (base_src.get("run_summary") or {}).get("stage1_generations_sha256")
            if not s1 or not b1 or s1 != b1:
                issues.append(f"{source['path']}: Stage-1 cache SHA does not match {base_method}")
    return issues


def provenance_audit(root, sources, bundle_dir=None):
    bundle_dir = Path(bundle_dir) if bundle_dir is not None else (root.parent / "data" / "op3_raw_pc_pseudobulk")
    fold_path = bundle_dir / "fold_mean_deltas.json"
    bundle_path = bundle_dir / "op3_pseudobulk_bundle.npz"
    folds = read_json(fold_path) if fold_path.exists() else {}
    bundle_sha = sha256_file(bundle_path) if bundle_path.is_file() else None
    fold_sha = sha256_file(fold_path) if fold_path.is_file() else None
    checksums_path = bundle_dir / "bundle_checksums.json"
    checksums = read_json(checksums_path) if checksums_path.exists() else {}
    fold_checksum_verified = bool(fold_sha) and fold_sha == checksums.get("fold_mean_deltas.json")
    records, factorial_records = [], []
    all_factorial = [s for s in sources if s["group"] == "factorial"]
    for source in sources:
        run = source["run_summary"]
        vector = folds.get(source["donor"], {})
        fold_valid = bool(vector) and all(isinstance(v, (int, float)) and np.isfinite(v) for v in vector.values())
        if source["group"] == "frozen":
            expected_mean = "decoder_pretrained" if source["method"] == "strict_zs_tahoe" else "fold_local"
            records.append(dict(donor=source["donor"], method=source["method"],
                                mean_source=run.get("mean_source"), expected_mean_source=expected_mean,
                                mean_source_verified=run.get("mean_source") == expected_mean,
                                fold_mean_present_and_finite=fold_valid,
                                bundle_sha256=run.get("bundle_sha256"),
                                bundle_sha256_verified=bool(bundle_sha) and run.get("bundle_sha256") == bundle_sha,
                                resolved_revision=run.get("resolved_revision"),
                                stage1_generations_sha256=run.get("stage1_generations_sha256"),
                                provenance=source["provenance"]))
        elif source["group"] == "factorial":
            f_issues = _factorial_source_issues(source, all_factorial, bundle_sha=bundle_sha)
            src_dir = Path(source["path"]).parent
            eval_dir = (Path(source["run_summary_path"]).parent if source.get("run_summary_path")
                        else (src_dir / Path(source["path"]).name.removeprefix("causal_")))
            pred_npz_path = eval_dir / "predictions.npz"
            pred_npz_present = pred_npz_path.is_file()
            pred_npz_sha = sha256_file(pred_npz_path) if pred_npz_present else None
            pred_npz_valid = False
            if pred_npz_present and zipfile.is_zipfile(pred_npz_path):
                try:
                    with np.load(pred_npz_path, allow_pickle=False) as zf:
                        pred_key = next((k for k in ("pred_expr", "pred_lfc", "pred_delta") if k in zf), None)
                        if pred_key is not None and np.isfinite(zf[pred_key]).all():
                            pred_npz_valid = True
                except Exception:
                    pred_npz_valid = False
            adapter_dir = src_dir / "adapter" / "adapter"
            adapter_weights_path = adapter_dir / "adapter_model.safetensors"
            is_qlora_arm = source["method"].startswith("eval_4bit_qlora_")
            adapter_weights_present = adapter_weights_path.is_file() if is_qlora_arm else None
            adapter_dir_sha = sha256_directory(adapter_dir) if is_qlora_arm and adapter_weights_present else None
            adapter_file_sha = sha256_file(adapter_weights_path) if is_qlora_arm and adapter_weights_present else None
            adapter_hash_ok = (adapter_dir_sha == run.get("lora_adapter_sha256")) if is_qlora_arm else None
            factorial_records.append(dict(
                donor=source["donor"], method=source["method"],
                mean_source=run.get("mean_source"), load_in_4bit=run.get("load_in_4bit"),
                max_new_tokens=run.get("max_new_tokens"),
                lora_adapter_sha256=run.get("lora_adapter_sha256"),
                qlora_provenance_present=bool(source.get("qlora_provenance")),
                parity_4bit_adapter_off_passed=(source.get("parity_4bit_adapter_off") or {}).get("passed"),
                parity_4bit_qlora_on_passed=(source.get("parity_4bit_qlora_on") or {}).get("passed"),
                bundle_sha256_verified=bool(bundle_sha) and run.get("bundle_sha256") == bundle_sha,
                fold_mean_present_and_finite=fold_valid,
                resolved_revision=run.get("resolved_revision"),
                local_predictions_npz_present=pred_npz_present,
                local_predictions_npz_valid=pred_npz_valid if pred_npz_present else False,
                local_predictions_npz_sha256=pred_npz_sha,
                local_adapter_weights_present=adapter_weights_present,
                local_adapter_dir_sha256=adapter_dir_sha,
                local_adapter_weights_sha256=adapter_file_sha,
                local_adapter_hash_verified=adapter_hash_ok,
                verified=not f_issues and fold_valid, issues=f_issues,
            ))
    all_local_binaries = bool(factorial_records) and all(
        r["local_predictions_npz_present"] and (r["local_adapter_weights_present"] is not False)
        for r in factorial_records
    )
    all_local_hashes = bool(factorial_records) and all(
        r["local_predictions_npz_present"] and r["local_predictions_npz_valid"]
        and (not r["method"].startswith("eval_4bit_qlora_") or r["local_adapter_hash_verified"] is True)
        for r in factorial_records
    )
    scope = ("metadata_stage1_and_local_binary_hashes_verified"
             if all_local_hashes else "metadata_and_stage1_hashes_verified")
    return dict(fold_mean_deltas_path=_rel_posix(str(fold_path), root.parent), fold_mean_deltas_sha256=fold_sha,
                fold_mean_deltas_checksum_verified=fold_checksum_verified,
                bundle_sha256=bundle_sha, records=records, factorial_records=factorial_records,
                all_calibration_checks_verified=fold_checksum_verified and bool(records) and all(
                    r["mean_source_verified"] and r["fold_mean_present_and_finite"] and r["bundle_sha256_verified"] for r in records),
                all_factorial_provenance_verified=fold_checksum_verified and bool(factorial_records) and all(
                    r["verified"] for r in factorial_records),
                factorial_provenance_scope=scope,
                all_factorial_local_binaries_present=all_local_binaries,
                all_factorial_local_hashes_verified=all_local_hashes)


def paired_wide(methods):
    """Inner join available methods within each donor on exact stratum identity."""
    donors = sorted({d for frames in methods.values() for f in frames for d in f.donor.unique()})
    output = {m: [] for m in methods}
    for donor in donors:
        available = {m: pd.concat([f for f in fs if donor in set(f.donor)])
                     for m, fs in methods.items() if any(donor in set(f.donor) for f in fs)}
        ids = set.intersection(*(set(f.stratum_id) for f in available.values()))
        for m, f in available.items():
            output[m].append(f.loc[f.stratum_id.isin(ids)].copy())
    return {m: pd.concat(fs, ignore_index=True) for m, fs in output.items() if fs}


def factorial_contrasts(frame, metric):
    off, local, q, both = [frame[f"{m}::{metric}"] for m in FACTORIAL]
    return {
        "QLoRA_Stage1_Effect": q - off,
        "QLoRA_Stage1_Effect_OP3Local": both - local,
        "LocalDecoder_Stage2_Effect": local - off,
        "LocalDecoder_Stage2_Effect_QLoRAOn": both - q,
        "Joint_Adaptation_Effect": both - off,
        "Interaction": (both - q) - (local - off),
    }


def compute_per_donor_factorial_contrasts(groups, common, n_boot, seed, draws):
    methods = groups.get("factorial") or {}
    if not common or not all(m in methods for m in FACTORIAL):
        return {}
    keys = ["donor", "drug", "cell_type", "stratum_id"]
    out = {}
    for donor in ["Donor 1", "Donor 2", "Donor 3"]:
        if not all(donor in set(methods[m].donor) for m in FACTORIAL):
            continue
        merged = None
        for m in FACTORIAL:
            f = methods[m].loc[methods[m].donor == donor].copy()
            for metric in METRICS:
                if metric not in f:
                    f[metric] = np.nan
            f = f[keys + METRICS].rename(columns={v: f"{m}::{v}" for v in METRICS})
            merged = f if merged is None else merged.merge(f, on=keys, validate="one_to_one")
        if merged is None or merged.empty or not set(common) <= set(merged.drug):
            continue
        effect_cols = []
        for metric in METRICS:
            for contrast, values in factorial_contrasts(merged, metric).items():
                col = contrast + "::" + metric
                merged[col] = values
                effect_cols.append(col)
        estimates, _, _, _ = joint_bootstrap(merged, effect_cols, n_boot, seed, common, draws)
        donor_rows = []
        for row in estimates:
            row["contrast"], row["metric"] = row["metric"].split("::")
            row["reference_cell"] = REF_CELLS.get(row["contrast"])
            donor_rows.append(row)
        out[donor] = donor_rows
    return clean(out)


def compute_bf16_to_4bit_bridge(groups, common, n_boot, seed, draws):
    frozen = groups.get("frozen") or {}
    factorial = groups.get("factorial") or {}
    if not common or not frozen or not factorial:
        return {}
    keys = ["donor", "drug", "cell_type", "stratum_id"]
    bridge = {}
    for dec, bf16_m, q4_m in [
        ("tahoe", "calibrated_fold_local_tahoe", "eval_4bit_off_tahoe"),
        ("op3_local", "calibrated_fold_local_op3_local", "eval_4bit_off_op3_local"),
    ]:
        if bf16_m not in frozen or q4_m not in factorial:
            continue
        b_df, q_df = frozen[bf16_m], factorial[q4_m]
        donors = sorted(set(b_df.donor) & set(q_df.donor))
        if not donors:
            continue
        merged = q_df[keys + METRICS].merge(
            b_df[keys + METRICS].rename(columns={m: f"bf16::{m}" for m in METRICS}),
            on=keys,
            validate="one_to_one",
        )
        if merged.empty or any(not set(common) <= set(part.drug) for _, part in merged.groupby("donor")):
            continue
        cols = []
        for m in METRICS:
            col = f"off_minus_bf16::{m}"
            merged[col] = merged[m] - merged[f"bf16::{m}"]
            cols.append(col)
        pooled_est, _, _, _ = joint_bootstrap(merged, cols, n_boot, seed, common, draws)
        per_donor = {}
        for donor in donors:
            sub = merged.loc[merged.donor == donor]
            d_est, _, _, _ = joint_bootstrap(sub, cols, n_boot, seed, common, draws)
            per_donor[donor] = d_est
        bridge[dec] = dict(pooled=pooled_est, per_donor=per_donor)
    return clean(bridge)


def load_clean_baselines_summary(root):
    out = {}
    for split in ["unseen", "seen"]:
        frames = []
        for n in range(1, 4):
            p = root / "baselines_only" / f"donor{n}_{split}" / "clean_baselines_summary.csv"
            if p.is_file():
                frames.append(pd.read_csv(p))
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        agg_rows = []
        for cond, sub in df.groupby("condition", sort=False):
            agg_rows.append({
                "condition": cond,
                "n_donors_present": int(sub["test_donor"].nunique()),
                "donors_included": ";".join(sorted(sub["test_donor"].unique())),
                "mean_n_drugs": float(sub["n_drugs"].mean()),
                "delta_natlog_pearson_equal_donor_mean": float(sub["delta_natlog_pearson"].mean(skipna=False)) if sub["delta_natlog_pearson"].notna().all() else None,
                "delta_natlog_rmse_equal_donor_mean": float(sub["delta_natlog_rmse"].mean(skipna=False)) if sub["delta_natlog_rmse"].notna().all() else None,
                "delta_natlog_spearman_equal_donor_mean": float(sub["delta_natlog_spearman"].mean(skipna=False)) if "delta_natlog_spearman" in sub and sub["delta_natlog_spearman"].notna().all() else None,
                "summary_note": "Equal-donor unweighted mean across per-donor clean_baselines_summary.csv",
            })
        out[split] = dict(per_donor=df.to_dict(orient="records"), equal_donor_summary=agg_rows)
    return clean(out)


def aggregate_main(groups, sources, n_boot, seed, warnings, fallback_drugs=None):
    paired = {g: paired_wide(methods) for g, methods in groups.items()}
    frames = [f for methods in paired.values() for f in methods.values() if not f.empty]
    drug_sets = [set(part.drug) for f in frames for _, part in f.groupby("donor")]
    common = sorted(set.intersection(*drug_sets)) if drug_sets else (fallback_drugs or [])
    if len(common) != 28:
        warnings.append(f"Common unseen cohort has {len(common)} drugs; expected 28. No drugs are fabricated.")
    draws = np.random.default_rng(seed).integers(0, len(common), (n_boot, len(common))) if common else None
    tables = [[] for _ in range(5)]
    secondary_metrics = []
    for group, methods in paired.items():
        for method, f in methods.items():
            if not common or f.empty:
                continue
            f = f.copy()
            for metric in METRICS:
                if metric not in f:
                    f[metric] = np.nan
            contrasts = []
            null_sign_cols = {"Matched - Reassigned": "stage1_reassigned_sign_acc",
                              "Matched - Reassigned_uniform": "stage1_uniform_sign_acc"}
            comparators = [("Matched - Reassigned", "reassigned_mean"),
                           ("Matched - Reassigned_uniform", "reassigned_uniform_mean"),
                           ("Matched - MeanShift", "meanshift")]
            if "fold_local_meanshift_pearson" in f and f["fold_local_meanshift_pearson"].notna().all():
                comparators.append(("Matched - FoldLocal_MeanShift", "fold_local_meanshift"))
            if "ridge_pearson" in f and f["ridge_pearson"].notna().all():
                comparators.append(("Matched - GroupedCV_Ridge", "ridge"))
            for label, prefix in comparators:
                for suffix, metric in [("pearson", METRICS[0]), ("rmse", METRICS[1])]:
                    col = label + "::" + metric
                    f[col] = f[metric] - f.get(prefix + "_" + suffix, np.nan)
                    contrasts.append(col)
            for column in null_sign_cols.values():
                if column not in f:
                    f[column] = np.nan
            sec_cols = [c for c in ("matched_spearman", "stage1_n_emitted", "stage1_top100_signed_recall", "stage1_emitted_fraction") if c in f]
            estimates, per_drug, _, _ = joint_bootstrap(
                f, METRICS + contrasts + list(null_sign_cols.values()) + sec_cols, n_boot, seed, common, draws,
            )
            metric_estimates = {row["metric"]: row["estimate"] for row in estimates}
            provenance = sorted({s["provenance"] for s in sources if s["group"] == group and s["method"] == method})
            run_summaries = [s["summary"] or {} for s in sources if s["group"] == group and s["method"] == method]
            uniform_counts = [s.get("n_uniform_perms") for s in run_summaries]
            perm_counts = [s.get("n_perms") for s in run_summaries]
            for row in estimates:
                if row["metric"] in null_sign_cols.values():
                    continue
                if row["metric"] in sec_cols:
                    secondary_metrics.append(dict(row, group=group, method=method, provenance=";".join(provenance),
                                                  cohort="common_unseen"))
                    continue
                row.update(method=method, provenance=";".join(provenance), cohort="common_unseen",
                           expected_n_drugs=28, complete_28_drug_cohort=len(common) == 28)
                if "::" in row["metric"]:
                    row["contrast"], row["metric"] = row["metric"].split("::")
                    row["group"] = group
                    contrast = row["contrast"]
                    row["reassignment_scheme"] = ("length_conditioned" if contrast == "Matched - Reassigned"
                                                  else "uniform" if contrast == "Matched - Reassigned_uniform" else None)
                    row["n_perms_by_donor"] = (
                        ";".join(str(v) for v in perm_counts) if contrast == "Matched - Reassigned"
                        else ";".join(str(v) for v in uniform_counts) if contrast == "Matched - Reassigned_uniform"
                        else None
                    )
                    row["n_uniform_perms_by_donor"] = (
                        ";".join(str(v) for v in uniform_counts) if contrast == "Matched - Reassigned_uniform" else None
                    )
                    row["uniform_200_perms_verified"] = bool(uniform_counts) and all(v == 200 for v in uniform_counts)
                    positive_ci = bool(np.isfinite(row["ci95_lo"]) and row["ci95_lo"] > 0)
                    lower_better_ci = bool(np.isfinite(row["ci95_hi"]) and row["ci95_hi"] < 0)
                    row["pooled_gate"] = None
                    if contrast not in null_sign_cols:
                        row["beats_baseline_95ci"] = (
                            (lower_better_ci if row["metric"] == METRICS[1] else positive_ci)
                            if row["status"] == "ok" else None
                        )
                    elif row["metric"] == METRICS[0]:
                        matched_sign = metric_estimates["stage1_sign_acc"]
                        null_sign = metric_estimates[null_sign_cols[contrast]]
                        row["pooled_gate"] = ("SIGNAL_CONFIRMED"
                                              if row["status"] == "ok" and positive_ci and np.isfinite(matched_sign) and np.isfinite(null_sign) and matched_sign > null_sign
                                              else "NO_DRUG_SPECIFIC_STAGE1_SIGNAL" if row["status"] == "ok" else "UNAVAILABLE")
                        row.update(matched_stage1_sign_acc=matched_sign, reassigned_stage1_sign_acc=null_sign)
                    tables[1].append(row)
                else:
                    tables[0 if group == "frozen" else 2].append(row)
            for drug, vals in per_drug.iterrows():
                tables[4].append(dict(method=method, experiment=group, drug=drug,
                                      provenance=";".join(provenance), n_drugs=len(common),
                                      **donor_tags(sorted(f.donor.unique())), **vals.to_dict()))
        if group != "factorial" or not all(m in methods for m in FACTORIAL) or not common:
            continue
        # Full factorial effects use only donors with all four arms and exact paired strata.
        donors = set.intersection(*(set(methods[m].donor) for m in FACTORIAL))
        merged = None
        keys = ["donor", "drug", "cell_type", "stratum_id"]
        for m in FACTORIAL:
            f = methods[m].loc[methods[m].donor.isin(donors)].copy()
            for metric in METRICS:
                if metric not in f:
                    f[metric] = np.nan
            f = f[keys + METRICS].rename(columns={v: f"{m}::{v}" for v in METRICS})
            merged = f if merged is None else merged.merge(f, on=keys, validate="one_to_one")
        if merged is None or merged.empty:
            continue
        effect_cols = []
        for metric in METRICS:
            for contrast, values in factorial_contrasts(merged, metric).items():
                col = contrast + "::" + metric
                merged[col] = values
                effect_cols.append(col)
        estimates, _, _, _ = joint_bootstrap(merged, effect_cols, n_boot, seed, common, draws)
        for row in estimates:
            row["contrast"], row["metric"] = row["metric"].split("::")
            row.update(
                method="2x2 factorial", provenance="factorial", cohort="common_unseen",
                expected_n_drugs=28, complete_28_drug_cohort=len(common) == 28,
                reference_cell=REF_CELLS.get(row["contrast"]),
            )
            tables[2].append(row)
    return tables, common, draws, secondary_metrics


def evaluate_qlora_rescue(groups, sources, n_boot, seed, common, draws, canonical_ids=None, bundle_sha=None):
    """Apply protocol-locked rescue criteria to Donor 1 and the three-donor pool on one certified cohort."""
    methods = groups["factorial"]
    off, _, qlora, local = FACTORIAL
    pearson, _, sign = METRICS
    reassigned_sign = "stage1_reassigned_sign_acc"
    uniform_sign = "stage1_uniform_sign_acc"
    keys = ["donor", "drug", "cell_type", "stratum_id"]

    def cohort_estimates(frame, columns, donors):
        if frame.empty or set(frame.donor) != donors or not common:
            return {}
        if any(not set(common) <= set(part.drug) for _, part in frame.groupby("donor")):
            return {}
        estimates, _, _, _ = joint_bootstrap(frame, columns, n_boot, seed, common, draws)
        return {row["metric"]: row for row in estimates}

    report = {}
    all_factorial_sources = [s for s in sources if s["group"] == "factorial"]
    for cohort, donors in [("donor1", {"Donor 1"}), ("pooled_3donor", {f"Donor {n}" for n in range(1, 4)})]:
        cert_issues = []
        if len(common) != 28 or draws is None:
            cert_issues.append(f"Expected 28 common unseen drugs, found {len(common)}")
        available = {}
        for method in (off, qlora, local):
            frames = [f.loc[f.donor.isin(donors)] for f in methods.get(method, [])]
            available[method] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=keys)
        on = available[qlora].copy()
        base = available[off].copy()
        if on.empty or base.empty or set(on.donor) != donors or set(base.donor) != donors:
            cert_issues.append("Missing required Adapter-Off or QLoRA-On Tahoe factorial arms for cohort")
        paired = on.merge(
            base.reindex(columns=keys + [pearson, "stage1_n_emitted", "stage1_top100_signed_recall"]).rename(
                columns={
                    pearson: "off_pearson",
                    "stage1_n_emitted": "off_stage1_n_emitted",
                    "stage1_top100_signed_recall": "off_stage1_top100_signed_recall",
                }
            ),
            on=keys,
            validate="one_to_one",
        )
        if not on.empty and (len(paired) != len(on) or len(paired) != len(base)):
            cert_issues.append("Adapter-Off and QLoRA-On strata are not 1-to-1 matched")
        if canonical_ids:
            if not paired.empty:
                for d in sorted(donors):
                    got_ids = set(paired.loc[paired.donor == d, "stratum_id"])
                    if got_ids != canonical_ids.get(d, set()):
                        cert_issues.append(f"{d} paired rescue strata do not match canonical unseen fold")
        elif sources:
            cert_issues.append("Missing canonical unseen stratum IDs for rescue certification")
        if sources:
            cohort_sources = [s for s in all_factorial_sources if s["donor"] in donors and s["method"] in {off, qlora}]
            cert_groups = {"factorial": {off: [paired], qlora: [paired]}}
            cert_issues.extend(certification_issues(cert_groups, cohort_sources, "factorial", [off, qlora], donors, canonical_ids, bundle_sha=bundle_sha))
            for s in all_factorial_sources:
                if s["donor"] in donors and s["method"] == local:
                    cert_issues.extend(_factorial_source_issues(s, all_factorial_sources, bundle_sha=bundle_sha))

        paired["qlora_minus_adapter_off"] = paired.get(pearson, np.nan) - paired["off_pearson"]
        paired["matched_minus_reassigned"] = paired.get(pearson, np.nan) - paired.get("reassigned_mean_pearson", np.nan)
        paired["matched_minus_reassigned_uniform"] = paired.get(pearson, np.nan) - paired.get("reassigned_uniform_mean_pearson", np.nan)
        paired["matched_minus_fold_local_meanshift"] = paired.get(pearson, np.nan) - paired.get("fold_local_meanshift_pearson", np.nan)
        cols = ["qlora_minus_adapter_off", "matched_minus_reassigned", "matched_minus_reassigned_uniform",
                "matched_minus_fold_local_meanshift", sign, reassigned_sign]
        if uniform_sign in paired:
            cols.append(uniform_sign)
        for col in ("stage1_n_emitted", "off_stage1_n_emitted", "stage1_top100_signed_recall", "off_stage1_top100_signed_recall"):
            if col in paired and paired[col].notna().all():
                cols.append(col)
        estimates = cohort_estimates(paired, cols, donors) if not cert_issues else {}
        effect = estimates.get("qlora_minus_adapter_off")
        causal = estimates.get("matched_minus_reassigned")
        causal_uniform = estimates.get("matched_minus_reassigned_uniform")
        matched_sign = estimates.get(sign, {}).get("estimate", np.nan)
        null_sign = estimates.get(reassigned_sign, {}).get("estimate", np.nan)
        null_uniform_sign = estimates.get(uniform_sign, {}).get("estimate", np.nan)
        evaluable = (not cert_issues and effect is not None and causal is not None
                     and np.isfinite([effect["ci95_lo"], causal["ci95_lo"], matched_sign, null_sign]).all())
        criteria = {
            "qlora_minus_adapter_off_positive_ci": bool(evaluable and effect["ci95_lo"] > 0),
            "matched_minus_reassigned_positive_ci": bool(evaluable and causal["ci95_lo"] > 0),
            "matched_sign_accuracy_higher": bool(evaluable and matched_sign > null_sign),
        }
        uniform_ok = bool(causal_uniform is not None and np.isfinite([causal_uniform["ci95_lo"], matched_sign, null_uniform_sign]).all())
        uniform_sensitivity = dict(
            matched_minus_reassigned_uniform=causal_uniform,
            reassigned_uniform_stage1_sign_acc=null_uniform_sign,
            uniform_positive_ci=bool(uniform_ok and causal_uniform["ci95_lo"] > 0),
            uniform_sign_higher=bool(uniform_ok and matched_sign > null_uniform_sign),
        )
        practical = {qlora: estimates.get("matched_minus_fold_local_meanshift")}
        local_frame = available[local].copy()
        if not cert_issues and not local_frame.empty and set(local_frame.donor) == donors:
            local_frame["matched_minus_fold_local_meanshift"] = local_frame.get(pearson, np.nan) - local_frame.get("fold_local_meanshift_pearson", np.nan)
            practical[local] = cohort_estimates(local_frame, ["matched_minus_fold_local_meanshift"], donors).get("matched_minus_fold_local_meanshift")
        else:
            practical[local] = None
        emission_diagnostics = {
            "mean_stage1_n_emitted_off": estimates.get("off_stage1_n_emitted", {}).get("estimate"),
            "mean_stage1_n_emitted_on": estimates.get("stage1_n_emitted", {}).get("estimate"),
            "top100_signed_recall_off": estimates.get("off_stage1_top100_signed_recall", {}).get("estimate"),
            "top100_signed_recall_on": estimates.get("stage1_top100_signed_recall", {}).get("estimate"),
            "by_donor_run_summary": [
                {
                    "donor": s["donor"],
                    "method": s["method"],
                    "mean_generated_tokens": (s.get("run_summary") or {}).get("mean_generated_tokens"),
                    "n_hit_max_new_tokens": (s.get("run_summary") or {}).get("n_hit_max_new_tokens"),
                    "n_strata": (s.get("run_summary") or {}).get("n_strata"),
                }
                for s in all_factorial_sources if s["donor"] in donors and s["method"] in {off, qlora}
            ],
        }
        report[cohort] = dict(
            status=("RESCUE_SIGNAL" if all(criteria.values()) else "NO_RESCUE_SIGNAL") if evaluable else "UNAVAILABLE",
            certification_passed=not cert_issues,
            certification_issues=cert_issues,
            criteria=criteria, qlora_minus_adapter_off=effect, matched_minus_reassigned=causal,
            uniform_sensitivity=uniform_sensitivity,
            matched_stage1_sign_acc=matched_sign, reassigned_stage1_sign_acc=null_sign,
            contrasts_vs_fold_local_meanshift=practical,
            emission_diagnostics=emission_diagnostics,
            sources=[s["path"] for s in sources if s["group"] == "factorial" and s["donor"] in donors],
            donors_required=sorted(donors), **donor_tags(set(paired.donor)),
        )
    return clean(report)


def prediction_metrics(path, donor):
    """Read the actual script-04 cache format, plus explicit delta arrays."""
    with np.load(path, allow_pickle=False) as z:
        pred = z["pred_lfc"] if "pred_lfc" in z else z["pred_delta"] if "pred_delta" in z else z["pred_expr"] - z["ctrl_expr"]
        true = z["true_lfc"] if "true_lfc" in z else z["true_delta"] if "true_delta" in z else z["true_expr"] - z["ctrl_expr"]
        if pred.shape != true.shape or pred.ndim != 2:
            raise ValueError(f"Invalid prediction shapes: {path}")
        p, t = pred - pred.mean(1, keepdims=True), true - true.mean(1, keepdims=True)
        denom = np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1)
        corr = np.divide((p*t).sum(1), denom, out=np.full(len(p), np.nan), where=denom > 0)
        f = pd.DataFrame({"stratum_id": z["stratum_ids"].astype(str), METRICS[0]: corr,
                          METRICS[1]: np.sqrt(((pred-true)**2).mean(1))})
        for key in ["sm_name", "cell_type"]:
            if key in z:
                f[key] = z[key].astype(str)
    return normalize(f, donor)


def optional_results(root, common, draws, n_boot, seed, warnings):
    rows, diagnostics, tahoe = [], {}, {}
    for number in range(1, 4):
        donor = f"Donor {number}"
        gt = root / f"donor{number}_local_decoder_gt"
        diagnostics[donor] = {name: read_json(gt / name) for name in ["decoder_provenance.json", "oracle_gt_eval.json"] if (gt / name).exists()}
        oracle = diagnostics[donor].get("oracle_gt_eval.json", {})
        if oracle.get("label") == "ORACLE_GT_LIST_DIAGNOSTIC":
            values = [r["rmse"] for r in oracle.get("strata", []) if "rmse" in r]
            rows.append(dict(method="ORACLE_GT_LIST_DIAGNOSTIC", metric="delta_natlog_rmse",
                             estimate=float(np.mean(values)) if values else None,
                             status="oracle_ground_truth_lists_no_cluster_CI", **donor_tags([donor])))
        for split in ["unseen", "seen"]:
            for mode in ["tx1", "expr_raw"]:
                path = root / "tahoex1_control" / f"donor{number}_{split}_{mode}"
                sp = next((path / n for n in ["tahoex1_summary.json", "run_summary.json"] if (path/n).exists()), None)
                pp = next((path / n for n in ["preds.npz", "predictions.npz"] if (path/n).exists()), None)
                if sp is None and pp is None:
                    continue
                method = f"Tahoe-x1 {split} {mode}"
                summary = read_json(sp) if sp else {}
                diagnostics[_rel_posix(str(path), root.parent)] = summary
                if pp:
                    f = prediction_metrics(pp, donor)
                    tahoe.setdefault((method, split), []).append(f)
                else:
                    # Summary means cannot be assigned a drug-cluster CI.
                    rows.extend(summary_rows(summary, method, [donor], "summary_only_no_cluster_CI"))
    for (method, split), frames in tahoe.items():
        f = pd.concat(frames, ignore_index=True)
        drugs = common if split == "unseen" else sorted(set.intersection(*(set(x.drug) for x in frames)))
        if not drugs or any(not set(drugs) <= set(x.drug) for x in frames):
            warnings.append(f"{method}: missing common unseen drugs; no comparable pooled CI")
            rows.append(dict(method=method, status="incomplete_common_drug_cohort", **donor_tags(sorted(f.donor.unique()))))
            continue
        estimates, _, _, _ = joint_bootstrap(f, METRICS[:2], n_boot, seed, drugs, draws if split == "unseen" else None)
        rows.extend(dict(r, method=method, cohort="common_unseen" if split == "unseen" else "seen_diagnostic") for r in estimates)
    job = root / "job1_parity_and_cap"
    parity = job / "bf16_parity.json"
    if parity.exists():
        diagnostics["bf16_parity"] = read_json(parity)
        rows.append(dict(method="bf16 parity", metric="diagnostic", status="see_paper_summary", **donor_tags(["Donor 1"])))
    for mode in ["strict_zs_tahoe", "calibrated_fold_local_tahoe"]:
        path = job / ("eval_" + mode)
        sp = path / "cap_sensitivity_summary.json"
        if not sp.exists():
            continue
        summary = read_json(sp)
        diagnostics[_rel_posix(str(sp), root.parent)] = summary
        cp = path / "per_stratum_cap_metrics.csv"
        if cp.exists():
            cap = pd.read_csv(cp)
            for token, f in cap.groupby("cap_tokens"):
                f = normalize(f.rename(columns={"pearson": METRICS[0], "rmse": METRICS[1], "sign_accuracy": METRICS[2]}), "Donor 1")
                cols = [m for m in METRICS if m in f]
                estimates, _, _, _ = joint_bootstrap(f, cols, n_boot, seed)
                rows.extend(dict(r, method=f"Cap {mode} {token}", cap_tokens=int(token), cohort="cap_pilot_only") for r in estimates)
        else:
            caps = summary.get("caps", [])
            if isinstance(caps, dict):
                caps = [dict(v, cap_tokens=k) for k, v in caps.items()]
            for rec in caps:
                rows.extend(summary_rows(rec, f"Cap {mode} {rec.get('cap_tokens', '?')}", ["Donor 1"], "summary_only_no_cluster_CI", cap_tokens=rec.get("cap_tokens")))
    return rows, diagnostics


def summary_rows(summary, method, donors, status, **extra):
    rows = []
    for metric in METRICS:
        aliases = [metric, "mean_"+metric]
        if metric == "stage1_sign_acc":
            aliases += ["mean_stage1_sign_accuracy", "stage1_sign_accuracy"]
        key = next((k for k in aliases if isinstance(summary.get(k), (int, float))), None)
        if key:
            rows.append(dict(method=method, metric=metric, estimate=summary[key], ci95_lo=None, ci95_hi=None,
                             status=status, **donor_tags(donors), **extra))
    if not rows:
        rows.append(dict(method=method, metric="diagnostic", status=status, **donor_tags(donors), **extra))
    return rows


def write_table(rows, path, preview=False):
    columns = ["method", "metric", "estimate", "ci95_lo", "ci95_hi", "n_donors_present", "donors_included", "status"]
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    lead = [c for c in ["group", "method", "contrast", "reference_cell", "metric", "estimate", "ci95_lo", "ci95_hi",
                        "n_drugs", "n_donors_present", "donors_included", "status"] if c in df.columns]
    rest = [c for c in df.columns if c not in lead]
    df = df[lead + rest]
    atomic_write_text(path.with_suffix(".csv"), df.to_csv(index=False))
    def fmt(x):
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return ""
        return (f"{x:.6g}" if isinstance(x, float) else str(x)).replace("|", "\\|").replace("\n", " ")
    text = "| " + " | ".join(df.columns) + " |\n| " + " | ".join(["---"]*len(df.columns)) + " |\n"
    text += "\n".join("| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False, name=None))
    atomic_write_text(path.with_suffix(".md"), (PREVIEW_BANNER + "\n\n" if preview else "") + text + "\n\n" + CI_NOTE + ".\n" + ("No available runs.\n" if df.empty else ""))


def _format_forest_label(row):
    if "contrast" in row and row["contrast"] is not None:
        raw_method = METHOD_LABELS.get(row.get("method", ""), row.get("method", ""))
        raw_contrast = CONTRAST_LABELS.get(row["contrast"], row["contrast"])
        for src, dst in [("Matched - Reassigned_uniform", "Matched \u2212 uniform"),
                         ("Matched - Reassigned", "Matched \u2212 length-conditioned"),
                         ("Matched - MeanShift", "Matched \u2212 MeanShift"),
                         ("Matched - FoldLocal_MeanShift", "Matched \u2212 FoldLocal MeanShift"),
                         ("Matched - GroupedCV_Ridge", "Matched \u2212 GroupedCV Ridge")]:
            raw_contrast = raw_contrast.replace(src, dst)
        label = raw_contrast if row.get("method") == "2x2 factorial" else f"{raw_method}: {raw_contrast}"
    else:
        label = METHOD_LABELS.get(row.get("method", ""), row.get("method", ""))
        label = label.replace("Tahoe-x1 ", "Tahoe-x1 ").replace("Cap calibrated_fold_local_tahoe ", "Cap Cal. Tahoe ")
        label = label.replace("Cap strict_zs_tahoe ", "Cap Strict ZS Tahoe ")
        if label == "ORACLE_GT_LIST_DIAGNOSTIC":
            label = f"Oracle GT List ({row.get('donors_included', 'n=1')})"
    n_donors = row.get("n_donors_present")
    n_drugs = row.get("n_drugs")
    if n_drugs is not None and pd.notna(n_drugs):
        return f"{label} (n={n_donors}, K={int(n_drugs)})"
    return f"{label} (n={n_donors})"


COMPARATOR_COLORS = {
    "Matched - Reassigned": "#0072B2",
    "Matched - Reassigned_uniform": "#56B4E9",
    "Matched - MeanShift": "#009E73",
    "Matched - FoldLocal_MeanShift": "#D55E00",
    "Matched - GroupedCV_Ridge": "#CC79A7",
}


def forest(ax, rows, title, metric=METRICS[0], xlabel=None, zero_line=True, group_dividers=False):
    usable = [r for r in rows if r.get("metric") == metric and r.get("estimate") is not None and np.isfinite(r["estimate"])]
    if not usable:
        ax.text(.5, .5, "Awaiting results", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return
    labels = []
    prev_method = None
    for i, r in enumerate(usable):
        labels.append(_format_forest_label(r))
        lo, hi, val = r.get("ci95_lo"), r.get("ci95_hi"), r["estimate"]
        color = COMPARATOR_COLORS.get(r.get("contrast"), PALETTE[i % len(PALETTE)])
        if group_dividers and prev_method is not None and r.get("method") != prev_method:
            ax.axhline(i - 0.5, color="0.88", lw=0.7)
        prev_method = r.get("method")
        if lo is not None and hi is not None and np.isfinite([lo, hi]).all():
            ax.hlines(i, lo, hi, color=color, linewidth=2)
            ax.plot([lo, hi], [i, i], "|", color=color)
            ax.plot(val, i, "o", color=color)
        else:
            ax.plot(val, i, "D", color=color)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    if zero_line:
        ax.axvline(0, color="0.65", lw=.8)
    ax.set_xlabel(xlabel or ("Delta natural-log Pearson r (95% drug-clustered CI)" if metric == METRICS[0]
                             else "Delta natural-log RMSE (95% drug-clustered CI)"))
    ax.set_title(title)
    ax.grid(axis="x", alpha=.2)


def figures(tables, out, common):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "svg.hashsalt": "cellgemma-op3", "savefig.dpi": 300})
    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight")
        fig.savefig(out / (name + ".svg"), bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)
    frozen_causal = [r for r in tables[1] if r.get("group", "frozen") == "frozen"]
    fig, axes = plt.subplots(2, 1, figsize=(12, max(8.5, len(frozen_causal) * .13)), layout="constrained", gridspec_kw={"height_ratios": [1, 2.2]})
    historical = any("historical_unpinned" in r.get("provenance", "") for r in tables[0])
    forest(axes[0], tables[0], "Frozen unseen audit" + (" (includes historical unpinned runs)" if historical else ""))
    forest(axes[1], frozen_causal, "Frozen causal controls: matched minus comparator", group_dividers=True)
    save(fig, "fig1_frozen_audit_and_causal_gate")
    if tables[2]:
        fig, axes = plt.subplots(2, 1, figsize=(12, 10), layout="constrained", gridspec_kw={"height_ratios": [1, 1.3]})
        forest(axes[0], [r for r in tables[2] if "contrast" not in r], "2 \u00d7 2 factorial arms")
        forest(axes[1], [r for r in tables[2] if "contrast" in r], "Paired factorial effects (simple effects + interaction)")
        save(fig, "fig2_2x2_qlora_local_decoder_factorial")
    fig, ax = plt.subplots(figsize=(max(12, len(common)*.40), 6.2), layout="constrained")
    df = pd.DataFrame(tables[4])
    if not df.empty:
        drug_order = list(df.groupby("drug")[METRICS[0]].mean().reindex(common).sort_values(ascending=False).index)
        style_map = {
            "strict_zs_tahoe": dict(color="#E69F00", ls="-", marker="o"),
            "calibrated_fold_local_tahoe": dict(color="#0072B2", ls="-", marker="o"),
            "calibrated_fold_local_sciplex": dict(color="#009E73", ls="-", marker="o"),
            "calibrated_fold_local_parse": dict(color="#CC79A7", ls="-", marker="o"),
            "calibrated_fold_local_op3_local": dict(color="#D55E00", ls="-", marker="o"),
            "eval_4bit_off_tahoe": dict(color="#0072B2", ls="--", marker="s"),
            "eval_4bit_off_op3_local": dict(color="#D55E00", ls="--", marker="s"),
            "eval_4bit_qlora_tahoe": dict(color="#0072B2", ls=":", marker="^"),
            "eval_4bit_qlora_op3_local": dict(color="#D55E00", ls=":", marker="^"),
        }
        ordered_methods = [m for m in FROZEN + FACTORIAL if m in set(df["method"])]
        for i, method in enumerate(ordered_methods):
            f = df.loc[df["method"] == method]
            values = f.set_index("drug").reindex(drug_order)[METRICS[0]]
            st = style_map.get(method, dict(color=PALETTE[i % len(PALETTE)], ls="-", marker="o"))
            ax.plot(range(len(drug_order)), values, linestyle=st["ls"], marker=st["marker"],
                    ms=4.2, lw=(1.5 if st["ls"] == "-" else 1.3), alpha=0.88,
                    color=st["color"], label=METHOD_LABELS.get(method, method))
        ax.set_xticks(range(len(drug_order)), drug_order, rotation=60, ha="right")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8, frameon=True)
    else:
        ax.text(.5, .5, "Awaiting results", transform=ax.transAxes, ha="center")
    ax.set_ylabel("Delta natural-log Pearson r")
    ax.set_title(f"Unseen drug heterogeneity sorted by cross-method mean r (equal donor means; K={len(common)})")
    ax.grid(axis="y", alpha=.2)
    save(fig, "fig3_per_drug_heterogeneity")
    if tables[3]:
        fig, axes = plt.subplots(1, 2, figsize=(16, max(5.2, len(tables[3]) * .18)), layout="constrained")
        forest(axes[0], tables[3], "Tahoe-x1 & Donor 1 Cap Pilot (K=5, 16 frozen strata): Pearson r", metric=METRICS[0])
        forest(axes[1], tables[3], "Tahoe-x1, Cap Pilot (+RMSE blow-up) & Oracle GT Diag.: RMSE", metric=METRICS[1], zero_line=False)
        save(fig, "fig4_cap_sensitivity_and_tahoex1")


def certification_issues(groups, sources, group, methods, donors, canonical_ids, bundle_sha=None):
    issues = []
    all_group_sources = [s for s in sources if s["group"] == group]
    for method in methods:
        runs = [s for s in all_group_sources if s["method"] == method and s["donor"] in donors]
        if {s["donor"] for s in runs} != donors or any(
            not s["stage1_revision_pinned"] or s["provenance"] == "historical_unpinned" for s in runs
        ):
            issues.append(f"{method} requires all {len(donors)} donors pinned at matching resolved_revision")
        for source in runs:
            summary = source.get("summary") or {}
            if summary.get("mandatory_unseen_gate_eligible") is not True:
                issues.append(f"{source['path']} lacks an eligible causal_control_summary.json")
            scope = summary.get("gene_scope") or ((summary.get("conditions") or [{}])[0].get("gene_scope"))
            if scope != "full_genome":
                issues.append(f"{source['path']} gene_scope={scope!r} must be 'full_genome'")
            if summary.get("n_uniform_perms") != 200:
                issues.append(f"{source['path']} requires n_uniform_perms == 200")
            if group == "factorial":
                issues.extend(_factorial_source_issues(source, all_group_sources, bundle_sha=bundle_sha))
        if canonical_ids:
            method_frames = groups.get(group, {}).get(method, [])
            for frame in method_frames:
                for donor, dframe in frame.groupby("donor"):
                    if donor in donors and set(dframe.stratum_id) != canonical_ids[donor]:
                        issues.append(f"{method} {donor} does not match the {len(canonical_ids[donor])} canonical unseen strata")
    return issues


def compute_posthoc_controls(bundle_dir, root, groups, common, n_boot, seed, draws, pathway_diagnostics):
    """Compute post-hoc audit controls from saved bundle, baselines, oracle, and pathway tables."""
    out = {}
    neg_intervals, pos_intervals, zero_spanning, total_intervals = [], [], 0, 0
    for row in pathway_diagnostics or []:
        if row.get("condition") not in {"Matched_minus_Reassigned", "Matched_minus_Reassigned_uniform"}:
            continue
        for pw in ("ifng", "ifna"):
            lo = row.get(f"{pw}_drug_spearman_ci95_lo")
            hi = row.get(f"{pw}_drug_spearman_ci95_hi")
            est = row.get(f"{pw}_drug_spearman")
            if lo is None or hi is None or not np.isfinite([lo, hi]).all():
                continue
            total_intervals += 1
            rec = dict(donor=row.get("donor"), group=row.get("group"), method=row.get("method"),
                       condition=row.get("condition"), pathway=pw, estimate=est, ci95_lo=lo, ci95_hi=hi,
                       n_finite_boot=row.get(f"{pw}_n_finite_boot"))
            if lo > 0:
                pos_intervals.append(rec)
            elif hi < 0:
                neg_intervals.append(rec)
            else:
                zero_spanning += 1
    out["pathway_ci_summary"] = dict(
        total_matched_minus_reassigned_intervals=total_intervals,
        strictly_positive=len(pos_intervals),
        strictly_negative=len(neg_intervals),
        spanning_zero=zero_spanning,
        positive_records=pos_intervals,
        negative_records=neg_intervals,
    )

    bundle_path = Path(bundle_dir) / "op3_pseudobulk_bundle.npz"
    meta_path = Path(bundle_dir) / "op3_pseudobulk_meta.csv"
    if not (bundle_path.is_file() and zipfile.is_zipfile(bundle_path) and meta_path.is_file() and common):
        return clean(out)

    with np.load(bundle_path, allow_pickle=False) as z:
        if not {"X_ctrl_unique", "X_treat", "genes"} <= set(z.files):
            return clean(out)
        X_ctrl = z["X_ctrl_unique"].astype(np.float64)
        X_treat = z["X_treat"].astype(np.float64)
        genes = [str(g) for g in z["genes"]]
    meta = pd.read_csv(meta_path)
    if not {"donor_id", "sm_name", "cell_type", "ctrl_idx", "is_seen_drug", "stratum_id"} <= set(meta.columns):
        return clean(out)
    seen_mask = meta["is_seen_drug"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
    donors = ["Donor 1", "Donor 2", "Donor 3"]
    if not set(donors) <= set(meta["donor_id"].astype(str)):
        return clean(out)

    def _p_rows(a, b):
        ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        denom = np.linalg.norm(ac, axis=1) * np.linalg.norm(bc, axis=1)
        return np.where(denom > 1e-12, (ac * bc).sum(1) / denom, np.nan)

    def _r_rows(a, b):
        return np.sqrt(np.mean((a - b) ** 2, axis=1))

    # 1. Drug-blind CellType_MeanShift on unseen (K=28) and seen (K=110), plus paired Ridge contrast
    for split_name, is_seen_eval in [("unseen", False), ("seen", True)]:
        rows_ct, rows_ridge = [], []
        for n, d in enumerate(donors, start=1):
            tr_m = (meta["donor_id"] != d).to_numpy() & seen_mask
            te_m = (meta["donor_id"] == d).to_numpy() & (seen_mask if is_seen_eval else ~seen_mask)
            if not tr_m.any() or not te_m.any():
                continue
            tr_deltas = X_treat[tr_m] - X_ctrl[meta.loc[tr_m, "ctrl_idx"].to_numpy(int)]
            tr_cts = meta.loc[tr_m, "cell_type"].astype(str).to_numpy()
            ct_means = {ct: tr_deltas[tr_cts == ct].mean(axis=0) for ct in np.unique(tr_cts)}
            te_df = meta.loc[te_m].reset_index(drop=True)
            te_ctrl = X_ctrl[te_df["ctrl_idx"].to_numpy(int)]
            te_true = X_treat[te_m] - te_ctrl
            pred = np.vstack([np.maximum(0.0, te_ctrl[i] + ct_means[str(te_df.loc[i, "cell_type"])]) - te_ctrl[i]
                              for i in range(len(te_df))])
            pc, rc = _p_rows(pred, te_true), _r_rows(pred, te_true)
            for i in range(len(te_df)):
                rows_ct.append(dict(donor=d, drug=str(te_df.loc[i, "sm_name"]),
                                    cell_type=str(te_df.loc[i, "cell_type"]),
                                    stratum_id=str(te_df.loc[i, "stratum_id"]),
                                    delta_natlog_pearson=float(pc[i]), delta_natlog_rmse=float(rc[i])))
            if not is_seen_eval:
                pcsv = root / f"donor{n}_unseen_pinned/causal_strict_zs_tahoe/per_stratum_paired_metrics.csv"
                if pcsv.is_file():
                    pdf = pd.read_csv(pcsv)
                    if {"ridge_pearson", "ridge_rmse"} <= set(pdf.columns):
                        for _, rr in pdf.iterrows():
                            rows_ridge.append(dict(donor=d, drug=str(rr["sm_name"]),
                                                   cell_type=str(rr["cell_type"]),
                                                   stratum_id=str(rr["stratum_id"]),
                                                   delta_natlog_pearson=float(rr["ridge_pearson"]),
                                                   delta_natlog_rmse=float(rr["ridge_rmse"])))
        if rows_ct:
            df_ct = pd.DataFrame(rows_ct)
            drugs = common if not is_seen_eval else sorted(set.intersection(*(set(g["drug"]) for _, g in df_ct.groupby("donor"))))
            if set(drugs) <= set.intersection(*(set(g["drug"]) for _, g in df_ct.groupby("donor"))):
                use_draws = draws if not is_seen_eval else None
                est_ct, _, _, d_used = joint_bootstrap(df_ct, METRICS[:2], n_boot, seed, drugs, use_draws)
                out[f"celltype_meanshift_{split_name}"] = est_ct
                if rows_ridge:
                    m = pd.DataFrame(rows_ridge).merge(df_ct, on=["donor", "drug", "cell_type", "stratum_id"], suffixes=("_ridge", "_ct"))
                    diff = m[["donor", "drug", "cell_type", "stratum_id"]].copy()
                    diff[METRICS[0]] = m[f"{METRICS[0]}_ridge"] - m[f"{METRICS[0]}_ct"]
                    diff[METRICS[1]] = m[f"{METRICS[1]}_ridge"] - m[f"{METRICS[1]}_ct"]
                    out["groupedcv_ridge_minus_celltype_meanshift_unseen"], _, _, _ = joint_bootstrap(diff, METRICS[:2], n_boot, seed, drugs, d_used)

    # 2. Paired expr_raw - Tx1 contrasts
    for split_name in ["unseen", "seen"]:
        dfs = {"tx1": [], "expr_raw": []}
        for n, d in enumerate(donors, start=1):
            for mode in ["tx1", "expr_raw"]:
                p = root / "tahoex1_control" / f"donor{n}_{split_name}_{mode}/predictions.npz"
                if not p.is_file():
                    p = p.with_name("preds.npz")
                if p.is_file():
                    dfs[mode].append(prediction_metrics(p, d))
        if len(dfs["tx1"]) == 3 and len(dfs["expr_raw"]) == 3:
            df_tx, df_er = pd.concat(dfs["tx1"], ignore_index=True), pd.concat(dfs["expr_raw"], ignore_index=True)
            drugs = common if split_name == "unseen" else sorted(set.intersection(*(set(g["drug"]) for _, g in df_tx.groupby("donor"))))
            m = df_er.merge(df_tx, on=["donor", "drug", "cell_type", "stratum_id"], suffixes=("_er", "_tx"))
            diff = m[["donor", "drug", "cell_type", "stratum_id"]].copy()
            diff[METRICS[0]] = m[f"{METRICS[0]}_er"] - m[f"{METRICS[0]}_tx"]
            diff[METRICS[1]] = m[f"{METRICS[1]}_er"] - m[f"{METRICS[1]}_tx"]
            est, _, _, _ = joint_bootstrap(diff, METRICS[:2], n_boot, seed, drugs, draws if split_name == "unseen" else None)
            out[f"tahoex1_paired_expr_raw_minus_tx1_{split_name}"] = est

    # 3. Oracle equal-drug vs stratum-mean RMSE + true-magnitude selection under identical Eq. M.8 rule
    fold_path = Path(bundle_dir) / "fold_mean_deltas.json"
    if fold_path.is_file():
        fmd = read_json(fold_path)
        idx_map = {str(sid): i for i, sid in enumerate(meta["stratum_id"])}
        oracle_diag = {}
        for n, d in enumerate(donors, start=1):
            op = root / f"donor{n}_local_decoder_gt/oracle_gt_eval.json"
            if not op.is_file() or d not in fmd:
                continue
            oe = read_json(op)
            odf = pd.DataFrame(oe.get("strata", []))
            if odf.empty:
                continue
            om = odf.merge(meta[["stratum_id", "sm_name", "cell_type", "ctrl_idx"]], on="stratum_id", how="left")
            eq_drug = om.groupby("sm_name").apply(lambda g: g.groupby("cell_type")["rmse"].mean().mean(), include_groups=False).mean()
            base_vec = np.array([fmd[d][g] for g in genes], dtype=np.float64)
            tm_rmses = []
            for _, row in om.iterrows():
                i = idx_map[str(row["stratum_id"])]
                c, t = X_ctrl[int(row["ctrl_idx"])], X_treat[i]
                b = np.maximum(0.0, c + base_vec)
                res = t - b
                cand = np.where(np.abs(res) >= 0.05)[0]
                if len(cand) > 256:
                    cand = np.array(sorted(cand.tolist(), key=lambda j: (-abs(res[j]), genes[j]))[:256], dtype=int)
                pred = b.copy()
                pred[cand] = t[cand]
                tm_rmses.append(float(np.sqrt(np.mean((pred - t) ** 2))))
            om["tm_rmse"] = tm_rmses
            eq_drug_tm = om.groupby("sm_name").apply(lambda g: g.groupby("cell_type")["tm_rmse"].mean().mean(), include_groups=False).mean()
            oracle_diag[d] = dict(oracle_stratum_rmse=float(odf["rmse"].mean()),
                                  oracle_equal_drug_rmse=float(eq_drug),
                                  true_magnitude_stratum_rmse=float(np.mean(tm_rmses)),
                                  true_magnitude_equal_drug_rmse=float(eq_drug_tm))
        if oracle_diag:
            out["oracle_equal_drug_and_true_magnitude_rmse"] = oracle_diag

    # 4. QLoRA paired sign-accuracy difference-in-gains (Matched - Length-conditioned Null)
    fact = groups.get("factorial") or {}
    if "eval_4bit_off_tahoe" in fact and "eval_4bit_qlora_tahoe" in fact:
        off_df = pd.concat(fact["eval_4bit_off_tahoe"], ignore_index=True)
        on_df = pd.concat(fact["eval_4bit_qlora_tahoe"], ignore_index=True)
        if {"stage1_sign_acc", "stage1_reassigned_sign_acc"} <= set(off_df.columns) and {"stage1_sign_acc", "stage1_reassigned_sign_acc"} <= set(on_df.columns):
            mm = on_df.merge(off_df, on=["donor", "drug", "cell_type", "stratum_id"], suffixes=("_on", "_off"))
            if not mm.empty:
                sd = mm[["donor", "drug", "cell_type", "stratum_id"]].copy()
                sd["sign_acc_matched_minus_length_null_gain"] = (
                    (mm["stage1_sign_acc_on"] - mm["stage1_sign_acc_off"])
                    - (mm["stage1_reassigned_sign_acc_on"] - mm["stage1_reassigned_sign_acc_off"])
                )
                est_s, _, _, _ = joint_bootstrap(sd, ["sign_acc_matched_minus_length_null_gain"], n_boot, seed, common, draws)
                out["qlora_sign_acc_matched_minus_length_null_gain"] = est_s[0]
    return clean(out)


def run(results_root, out_dir, n_boot=2000, seed=42, allow_partial_preview=False, require_complete_campaign=False, bundle_dir=None):
    root, out = Path(results_root), Path(out_dir)
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    bundle_dir = Path(bundle_dir) if bundle_dir is not None else (root.parent / "data" / "op3_raw_pc_pseudobulk")
    verified = verify_bundle_checksums(bundle_dir) if bundle_dir.is_dir() else {}
    bundle_sha = verified.get("op3_pseudobulk_bundle.npz")
    groups, sources, warnings = discover(root)
    required = {f"Donor {n}" for n in range(1, 4)}
    canonical_ids = {}
    if verified:
        meta = pd.read_csv(bundle_dir / "op3_pseudobulk_meta.csv")
        seen = meta.is_seen_drug.astype(str).str.lower().isin(["true", "1", "1.0"])
        canonical_ids = {donor: set(meta.loc[(meta.donor_id == donor) & ~seen, "stratum_id"]) for donor in required}
    issues = certification_issues(groups, sources, "frozen", FROZEN, required, canonical_ids, bundle_sha=bundle_sha)
    factorial_issues = certification_issues(groups, sources, "factorial", FACTORIAL, required, canonical_ids, bundle_sha=bundle_sha)
    audit = provenance_audit(root, sources, bundle_dir=bundle_dir)
    if not bundle_dir.is_dir():
        issues.append("Canonical bundle directory missing")
    elif not verified or not audit["all_calibration_checks_verified"]:
        issues.append("Canonical bundle checksums or calibration provenance are unverified")
    # A Tahoe-only partial results tree can still support a clustered analysis.
    fallback_sets = []
    if not any(groups.values()):
        for number in range(1, 4):
            for mode in ["tx1", "expr_raw"]:
                path = root / "tahoex1_control" / f"donor{number}_unseen_{mode}"
                pp = next((path/n for n in ["preds.npz", "predictions.npz"] if (path/n).exists()), None)
                if pp:
                    fallback_sets.append(set(prediction_metrics(pp, f"Donor {number}").drug))
    fallback = sorted(set.intersection(*fallback_sets)) if fallback_sets else []
    tables, common, draws, secondary_metrics = aggregate_main(groups, sources, n_boot, seed, warnings, fallback)
    paired = {g: paired_wide(methods) for g, methods in groups.items()}
    if len(common) != 28:
        issues.append(f"Expected 28 common unseen drugs, found {len(common)}")
    is_final = not issues
    is_complete = is_final and not factorial_issues
    has_any_factorial = any(bool(frames) for frames in groups["factorial"].values())
    output_issues = issues + (factorial_issues if (require_complete_campaign or has_any_factorial) else [])
    if output_issues:
        if not allow_partial_preview:
            raise ValueError("Final paper outputs require " + "; ".join(output_issues))
        if out.name.lower() != "preview":
            out = out / "preview" if out.name.lower() not in {"tables", "figures"} else out.parent / "preview"
        warnings.append("Exploratory partial preview: " + "; ".join(output_issues))
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    tables[3], diagnostics = optional_results(root, common, draws, n_boot, seed, warnings)
    stage1_diagnostics, pathway_diagnostics = [], []
    for source in sources:
        if source["group"] not in {"frozen", "factorial"}:
            continue
        run_sum = source["run_summary"]
        row = dict(group=source["group"], method=source["method"], metric="stage1_generation_diagnostics",
                   status="per_donor_run_summary", **donor_tags([source["donor"]]))
        row.update({key: run_sum.get(key) for key in ["n_strata", "n_hit_max_new_tokens", "mean_generated_tokens",
                                                    "mean_unknown_tokens", "mean_conflict_tokens", "resolved_revision", "max_new_tokens", "load_in_4bit"]})
        stage1_diagnostics.append(row)
        conds = (source.get("summary") or {}).get("conditions") or []
        for c in conds:
            if c.get("condition") in {"Matched_first_wins", "Matched_minus_Reassigned", "Matched_minus_Reassigned_uniform"}:
                pathway_diagnostics.append({
                    "group": source["group"],
                    "method": source["method"],
                    "donor": source["donor"],
                    "condition": c.get("condition"),
                    "ifng_drug_spearman": c.get("ifng_drug_spearman"),
                    "ifng_drug_spearman_ci95_lo": c.get("ifng_drug_spearman_ci95_lo"),
                    "ifng_drug_spearman_ci95_hi": c.get("ifng_drug_spearman_ci95_hi"),
                    "ifng_n_finite_boot": c.get("ifng_n_finite_boot"),
                    "ifna_drug_spearman": c.get("ifna_drug_spearman"),
                    "ifna_drug_spearman_ci95_lo": c.get("ifna_drug_spearman_ci95_lo"),
                    "ifna_drug_spearman_ci95_hi": c.get("ifna_drug_spearman_ci95_hi"),
                    "ifna_n_finite_boot": c.get("ifna_n_finite_boot"),
                })
    tables[3].extend([r for r in stage1_diagnostics if r["group"] == "frozen"])
    for name, rows in zip(TABLES, tables):
        write_table(rows, out / "tables" / name, preview=bool(output_issues))
    present_donors = sorted({donor for rows in tables for row in rows
                             for donor in row.get("donors_included", "").split(";") if donor})
    summary = dict(is_final_3donor_pinned=is_final, provenance_audit=audit,
                   is_complete_campaign_3donor_pinned=is_complete,
                   qlora_rescue_evaluation=_slim_embedded(
                       evaluate_qlora_rescue(groups, sources, n_boot, seed, common, draws, canonical_ids=canonical_ids, bundle_sha=bundle_sha),
                       root.parent,
                   ),
                   per_donor_factorial_contrasts=compute_per_donor_factorial_contrasts(paired, common, n_boot, seed, draws),
                   bf16_to_4bit_bridge=compute_bf16_to_4bit_bridge(paired, common, n_boot, seed, draws),
                   clean_baselines_summary=load_clean_baselines_summary(root),
                   posthoc_controls=compute_posthoc_controls(bundle_dir, root, groups, common, n_boot, seed, draws, pathway_diagnostics),
                   stage1_diagnostics=stage1_diagnostics, pathway_diagnostics=pathway_diagnostics,
                   secondary_metrics=secondary_metrics,
                   ci_note=CI_NOTE, n_boot=n_boot, seed=seed, expected_n_drugs=28,
                   common_unseen_drugs=common, n_common_unseen_drugs=len(common),
                   weighting="Equal cell types within donor/drug, then equal donors, then equal sampled drugs",
                   bootstrap="One shared drug-index draw across all paired columns and observed donors",
                   missing_metric_policy="Nonfinite metric invalidates its CI; no donor/drug weight renormalization",
                   sources=_slim_embedded(sources, root.parent),
                   diagnostics=_slim_embedded(diagnostics, root.parent),
                   warnings=warnings,
                   tables=dict(zip(TABLES, tables)),
                   **donor_tags(present_donors))
    atomic_write_text(out / "paper_summary.json", json.dumps(clean(summary), indent=2, allow_nan=False))
    figures(tables, out / "figures", common)
    print(f"Wrote {out}: {len(common)} common unseen drugs; {summary['n_donors_present']} donor(s)")
    for warning in warnings:
        print("NOTE:", warning)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results_raw_pc"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper"))
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-partial-preview", action="store_true")
    parser.add_argument("--require-complete-campaign", action="store_true")
    args = parser.parse_args()
    run(args.results_root, args.out_dir, args.n_boot, args.seed, args.allow_partial_preview,
        args.require_complete_campaign, args.bundle_dir)


if __name__ == "__main__":
    main()
