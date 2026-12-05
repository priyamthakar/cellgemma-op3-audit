"""
Phase 2: Resumable, provenance-safe, batched CellGemma (`google/cellgemma-e4b`) Stage-1 + Stage-2
inference on OP3 pseudobulks.

Supports zero-shot pretrained decoders (`tahoe`, `sciplex`, `parse`), fold-local custom decoders,
batched left-padded A100 inference, torn-tail JSONL recovery, exact stop-token & optional token-ID
recording (for paired multi-cap trajectory analysis), and strict provenance-validated Stage-1 reuse.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cellgemma_client import (
    MODEL_ID,
    atomic_savez_compressed,
    atomic_write_text,
    build_prompt,
    build_small_molecule_perturbation_text,
    generate_residual_texts_batch,
    load_cellgemma_model,
    load_jsonl_with_recovery,
    load_pretrained_decoder,
    reconstruct_from_text,
    resolve_lora_adapter_dir,
    sha256_directory,
    sha256_file,
    sha256_json_obj,
    validate_fold_artifact_provenance,
    verify_bundle_checksums,
)


def _resolve_model_revision(model_id: str, requested_revision: Optional[str]) -> Optional[str]:
    if requested_revision:
        return requested_revision
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(model_id)
        return str(info.sha) if getattr(info, "sha", None) else None
    except Exception:
        return None


def _stage1_provenance(
    bundle_sha256: str,
    genes: List[str],
    mean_vec: np.ndarray,
    args: argparse.Namespace,
    resolved_revision: Optional[str],
    adapter_hash: Optional[str],
) -> Dict[str, Any]:
    return {
        "bundle_sha256": bundle_sha256,
        "genes_sha256": sha256_json_obj(genes),
        "mean_vec_sha256": sha256_json_obj([round(float(x), 7) for x in mean_vec.tolist()]),
        "model_id": args.model_id,
        "revision": args.revision,
        "resolved_revision": resolved_revision,
        "lora_adapter": str(args.lora_adapter.resolve()) if args.lora_adapter else None,
        "lora_adapter_sha256": adapter_hash,
        "load_in_4bit": bool(args.load_in_4bit),
        "test_donor": args.test_donor,
        "split_role": args.split_role,
        "mean_source": args.mean_source,
        "temperature": float(args.temperature),
        "top_k": int(args.top_k),
        "top_p": float(args.top_p),
        "max_new_tokens": int(args.max_new_tokens),
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
    }


def _check_provenance(
    existing_path: Path,
    expected: Dict[str, Any],
    allow_mismatch: bool,
    is_reuse: bool = False,
) -> Dict[str, Any]:
    if not existing_path.exists():
        if allow_mismatch:
            return {}
        raise FileNotFoundError(
            f"Required provenance file missing: {existing_path}. "
            "Refusing unverified cache reuse/resume (pass --allow-provenance-mismatch to override)."
        )
    saved = json.loads(existing_path.read_text(encoding="utf-8"))
    keys = [
        "bundle_sha256",
        "genes_sha256",
        "mean_vec_sha256",
        "model_id",
        "revision",
        "lora_adapter_sha256",
        "load_in_4bit",
        "test_donor",
        "split_role",
        "mean_source",
        "temperature",
        "top_k",
        "top_p",
        "max_new_tokens",
        "seed",
    ]
    if not is_reuse:
        keys.append("batch_size")
    # Also enforce resolved_revision when both sides resolved it
    if saved.get("resolved_revision") and expected.get("resolved_revision"):
        keys.append("resolved_revision")

    diffs = {k: {"saved": saved.get(k), "expected": expected.get(k)} for k in keys if saved.get(k) != expected.get(k)}
    if (bool(saved.get("lora_adapter")) != bool(expected.get("lora_adapter"))
            or (saved.get("lora_adapter") and not saved.get("lora_adapter_sha256"))):
        diffs["lora_adapter"] = {"saved": saved.get("lora_adapter"), "expected": expected.get("lora_adapter")}
    if diffs and not allow_mismatch:
        raise RuntimeError(
            f"Stage-1 provenance mismatch against {existing_path}: {json.dumps(diffs, indent=2)}. "
            "Pass --allow-provenance-mismatch to override intentionally."
        )
    return saved


def stage1_lineage(source, source_jsonl, resolved_revision, source_sha):
    effective_revision = source.get("effective_stage1_resolved_revision", source.get("resolved_revision"))
    verified = (bool(resolved_revision) and source.get("resolved_revision") == resolved_revision
                and effective_revision == resolved_revision
                and source.get("source_stage1_resolved_revision", resolved_revision) == resolved_revision
                and source.get("stage1_revision_verified") is not False)
    return {
        "reuse_stage1_jsonl": str(source_jsonl),
        "source_stage1_resolved_revision": source.get("resolved_revision"),
        "source_stage1_sha256": source_sha,
        "effective_stage1_resolved_revision": effective_revision,
        "stage1_revision_verified": verified,
    }


def verify_stage1_cache_hash(path, provenance):
    digest = sha256_file(path)
    expected = provenance.get("stage1_generations_sha256")
    if expected is not None and expected != digest:
        raise ValueError(f"Stage-1 generations checksum mismatch: {path}")
    return digest


def validate_requested_ids(requested, available):
    missing = set(requested) - set(available)
    if missing:
        raise ValueError(f"Requested stratum IDs missing from fold: {sorted(missing)}")


def validate_cached_token_ids(records):
    for sid, rec in records.items():
        ids = rec.get("generated_token_ids")
        count = rec.get("n_generated_tokens", rec.get("generated_tokens"))
        if not isinstance(ids, list) or any(type(x) is not int for x in ids) or (not ids and count != 0):
            raise ValueError(f"Cached record {sid} missing or invalid generated_token_ids")
        if count is not None and len(ids) != count:
            raise ValueError(f"Cached record {sid} generated_token_ids length mismatch")


def _push_stage1_checkpoint_safe(
    out_dir: Path,
    hf_repo: Optional[str],
    hf_prefix: Optional[str],
    done_gen: int,
    total_pending: int,
    test_donor: str,
) -> bool:
    """Best-effort per-batch push of Stage-1 generations and progress provenance to private HF."""
    if not hf_repo or not hf_prefix:
        return False
    try:
        from remote.hf_sync import push_folder

        push_folder(
            hf_repo,
            out_dir,
            path_in_repo=hf_prefix.rstrip("/"),
            commit_message=f"Stage-1 {test_donor} progress {done_gen}/{total_pending}",
        )
        return True
    except Exception as exc:
        print(f"[Stage-1 Checkpoint Warning] HF push failed (local JSONL safe): {exc}", flush=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CellGemma Stage-1 + Stage-2 evaluation on OP3.")
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--test-donor", type=str, required=True, choices=["Donor 1", "Donor 2", "Donor 3"])
    ap.add_argument("--split-role", type=str, default="test", choices=["test", "train"])
    ap.add_argument("--drug-subset", type=str, default="all", choices=["all", "unseen", "seen"], help="Restrict test split to unseen_drugs (28) or seen_drugs (110).")
    ap.add_argument("--stratum-ids-file", type=Path, default=None, help="Optional newline-delimited or JSON list of exact stratum_ids to run.")
    ap.add_argument("--decoder", type=str, default="tahoe", help="HF decoder name (`tahoe`, `sciplex`, `parse`) or `custom`.")
    ap.add_argument("--custom-decoder-path", type=Path, default=None)
    ap.add_argument("--mean-source", type=str, default="fold_local", choices=["fold_local", "decoder_pretrained"])
    ap.add_argument("--model-id", type=str, default=MODEL_ID)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--lora-adapter", type=Path, default=None)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--attn-implementation", type=str, default="sdpa")
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--reuse-stage1-jsonl", type=Path, default=None)
    ap.add_argument("--allow-generation-on-reuse", action="store_true")
    ap.add_argument("--allow-provenance-mismatch", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--conflict-policy", type=str, default="first_wins", choices=["first_wins", "allow_overwrite"])
    ap.add_argument("--parser-mode", type=str, default="first_wins", choices=["first_wins", "hf_reference"])
    ap.add_argument("--no-clamp-nonneg", action="store_true", help="Disable final max(0, baseline+residual) clamp for exact HF reference parity.")
    ap.add_argument("--save-token-ids", action="store_true", help="Save exact generated_token_ids in stage1_generations.jsonl for paired multi-cap analysis.")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke tests (0 = all strata).")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hf-checkpoint-repo", type=str, default=None, help="Optional private HF repo ID for per-batch Stage-1 checkpoints.")
    ap.add_argument("--hf-checkpoint-prefix", type=str, default=None, help="Optional path_in_repo prefix for per-batch Stage-1 checkpoints.")
    ap.add_argument("--allow-unverified-bundle", action="store_true")
    args = ap.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be >= 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    verify_bundle_checksums(args.bundle_dir, require_manifest=not getattr(args, "allow_unverified_bundle", False))
    bundle_path = args.bundle_dir / "op3_pseudobulk_bundle.npz"
    bundle_sha = sha256_file(bundle_path)
    resolved_adapter = resolve_lora_adapter_dir(args.lora_adapter)
    for artifact_path, kind in [(args.custom_decoder_path, "decoder"), (resolved_adapter, "qlora")]:
        if artifact_path is not None:
            validate_fold_artifact_provenance(
                artifact_path,
                kind,
                args.test_donor,
                bundle_sha,
                args.allow_provenance_mismatch,
                expected_revision=args.revision,
            )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = np.load(bundle_path, allow_pickle=False)
    X_ctrl_unique = bundle["X_ctrl_unique"]
    X_treat = bundle["X_treat"]
    genes = [str(g).upper() for g in bundle["genes"].tolist()]

    meta = pd.read_csv(args.bundle_dir / "op3_pseudobulk_meta.csv")
    if args.split_role == "test":
        mask = (meta["donor_id"] == args.test_donor).to_numpy(copy=True)
        if args.drug_subset == "unseen":
            mask = mask & (~meta["is_seen_drug"].to_numpy(bool))
        elif args.drug_subset == "seen":
            mask = mask & meta["is_seen_drug"].to_numpy(bool)
    else:
        mask = ((meta["donor_id"] != args.test_donor) & meta["is_seen_drug"]).to_numpy(copy=True)

    if args.stratum_ids_file is not None:
        raw_txt = args.stratum_ids_file.read_text(encoding="utf-8").strip()
        if raw_txt.startswith("["):
            wanted_sids = set(json.loads(raw_txt))
        else:
            wanted_sids = {l.strip() for l in raw_txt.splitlines() if l.strip()}
        validate_requested_ids(wanted_sids, meta.loc[mask, "stratum_id"].astype(str))
        mask = mask & meta["stratum_id"].astype(str).isin(wanted_sids).to_numpy(bool)

    eval_indices = np.where(mask)[0]
    if args.limit > 0:
        eval_indices = eval_indices[: args.limit]
    if len(eval_indices) == 0:
        raise RuntimeError(f"No strata selected for test_donor={args.test_donor}, split_role={args.split_role}")

    if args.decoder == "custom":
        if args.custom_decoder_path is None:
            raise ValueError("--custom-decoder-path is required when --decoder=custom")
        decoder, dec_mean_deltas = load_pretrained_decoder(args.custom_decoder_path, is_local_dir=True)
    else:
        decoder, dec_mean_deltas = load_pretrained_decoder(
            args.decoder,
            model_id=args.model_id,
            is_local_dir=False,
            revision=args.revision,
        )

    if args.mean_source == "fold_local":
        fold_deltas_all = json.loads((args.bundle_dir / "fold_mean_deltas.json").read_text(encoding="utf-8"))
        mean_deltas = {str(k).upper(): float(v) for k, v in fold_deltas_all[args.test_donor].items()}
    else:
        mean_deltas = dec_mean_deltas

    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    resolved_rev = _resolve_model_revision(args.model_id, args.revision)
    adapter_hash = sha256_directory(resolved_adapter)
    prov = _stage1_provenance(bundle_sha, genes, mean_vec, args, resolved_rev, adapter_hash)

    jsonl_path = args.out_dir / "stage1_generations.jsonl"
    prov_path = args.out_dir / "stage1_provenance.json"
    progress_path = args.out_dir / "stage1_provenance.in_progress.json"
    summary_path = args.out_dir / "run_summary.json"
    lineage = {"effective_stage1_resolved_revision": resolved_rev, "stage1_revision_verified": bool(resolved_rev)}

    cached_records: Dict[str, Dict[str, Any]] = {}
    resuming_output = args.resume and args.reuse_stage1_jsonl is None and jsonl_path.exists()
    if args.reuse_stage1_jsonl is not None:
        src_jsonl = args.reuse_stage1_jsonl.resolve()
        dst_jsonl = jsonl_path.resolve()
        if src_jsonl == dst_jsonl:
            raise ValueError("--reuse-stage1-jsonl cannot point to the exact same path as --out-dir/stage1_generations.jsonl")
        if not src_jsonl.exists():
            raise FileNotFoundError(f"--reuse-stage1-jsonl not found: {src_jsonl}")
        src_prov_path = src_jsonl.parent / "stage1_provenance.json"
        src_prov = _check_provenance(
            src_prov_path, prov, allow_mismatch=args.allow_provenance_mismatch, is_reuse=True,
        )
        lineage = stage1_lineage(src_prov, src_jsonl, resolved_rev, verify_stage1_cache_hash(src_jsonl, src_prov))
        cached_records = load_jsonl_with_recovery(src_jsonl, repair_truncated_tail=False)
    elif resuming_output:
        resume_path = prov_path if prov_path.exists() else progress_path
        saved = _check_provenance(resume_path, prov, allow_mismatch=args.allow_provenance_mismatch)
        verify_stage1_cache_hash(jsonl_path, saved)
        lineage = stage1_lineage(saved, jsonl_path, resolved_rev, None)
        for key in ("reuse_stage1_jsonl", "source_stage1_resolved_revision", "source_stage1_sha256"):
            if key in saved:
                lineage[key] = saved[key]
            else:
                del lineage[key]
        cached_records = load_jsonl_with_recovery(jsonl_path, repair_truncated_tail=True)
    elif jsonl_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{jsonl_path} already exists. Pass --resume to continue or --overwrite to replace."
        )

    if args.save_token_ids:
        validate_cached_token_ids(cached_records)
    selected_sids = [str(meta.iloc[idx]["stratum_id"]) for idx in eval_indices]
    if args.stratum_ids_file is not None:
        validate_requested_ids(wanted_sids, selected_sids)
    missing_indices = [idx for idx, sid in zip(eval_indices, selected_sids) if sid not in cached_records]

    if args.reuse_stage1_jsonl is not None and missing_indices and not args.allow_generation_on_reuse:
        raise RuntimeError(
            f"--reuse-stage1-jsonl is missing {len(missing_indices)}/{len(eval_indices)} selected strata. "
            "Pass --allow-generation-on-reuse to generate missing strata."
        )

    if not resuming_output:
        jsonl_path.unlink(missing_ok=True)
    prov.update(lineage)
    atomic_write_text(progress_path, json.dumps(prov, indent=2))
    prov_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)
    if not resuming_output:
        initial_lines = [json.dumps(cached_records[sid]) + "\n" for sid in selected_sids if sid in cached_records]
        atomic_write_text(jsonl_path, "".join(initial_lines))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    gen_timings: List[float] = []
    prompt_tok_counts: Dict[str, int] = {}
    gen_tok_counts: Dict[str, int] = {}
    hit_max_flags: Dict[str, bool] = {}
    stop_reason_counts: Dict[str, int] = {}

    if missing_indices:
        model, tokenizer = load_cellgemma_model(
            args.model_id,
            lora_adapter=args.lora_adapter,
            load_in_4bit=args.load_in_4bit,
            revision=args.revision,
            require_cuda=args.require_cuda,
            attn_implementation=args.attn_implementation,
        )

        pending_items: List[Dict[str, Any]] = []
        for row_idx in missing_indices:
            row = meta.iloc[row_idx]
            sid = str(row["stratum_id"])
            ctrl_expr = X_ctrl_unique[int(row["ctrl_idx"])].astype(np.float32)
            baseline = np.maximum(0.0, ctrl_expr + mean_vec).astype(np.float32)
            pert_txt = build_small_molecule_perturbation_text(
                str(row["sm_name"]),
                str(row["SMILES"]),
                float(row["dose_uM"]) if pd.notna(row["dose_uM"]) else None,
            )
            prompt = build_prompt(pert_txt, genes, ctrl_expr, baseline)
            pending_items.append({"row_idx": int(row_idx), "row": row, "sid": sid, "prompt": prompt})

        if args.batch_size > 1:
            pending_items.sort(key=lambda x: len(x["prompt"]))

        stop_signal: Dict[str, Optional[int]] = {"signum": None}
        prev_sig_handlers: Dict[int, Any] = {}

        def _handle_stop_signal(signum: int, _frame: Any) -> None:
            if stop_signal["signum"] is None:
                stop_signal["signum"] = int(signum)
                print(
                    f"[Stage-1 Signal] Caught signal {signum}; flushing completed batch and exiting cleanly.",
                    flush=True,
                )

        sigs = [signal.SIGTERM, signal.SIGINT]
        if hasattr(signal, "SIGHUP"):
            sigs.append(signal.SIGHUP)
        for sig in sigs:
            prev_sig_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_stop_signal)

        try:
            with jsonl_path.open("a", encoding="utf-8", newline="\n") as jf:
                done_gen = 0
                for b_start in range(0, len(pending_items), args.batch_size):
                    batch = pending_items[b_start : b_start + args.batch_size]
                    prompts_b = [item["prompt"] for item in batch]
                    t0 = time.time()
                    texts_b, metas_b = generate_residual_texts_batch(
                        model,
                        tokenizer,
                        prompts_b,
                        temperature=args.temperature,
                        max_new_tokens=args.max_new_tokens,
                        top_k=args.top_k,
                        top_p=args.top_p,
                        return_token_ids=args.save_token_ids,
                    )
                    dt_per = (time.time() - t0) / float(len(batch))
                    for item, txt, gm in zip(batch, texts_b, metas_b):
                        row = item["row"]
                        sid = item["sid"]
                        rec: Dict[str, Any] = {
                            "stratum_id": sid,
                            "donor_id": str(row["donor_id"]),
                            "sm_name": str(row["sm_name"]),
                            "cell_type": str(row["cell_type"]),
                            "is_seen_drug": bool(row["is_seen_drug"]),
                            "stage1_text": txt,
                            "prompt_tokens": gm["prompt_tokens"],
                            "generated_tokens": gm["generated_tokens"],
                            "stopped_by_eos": gm["stopped_by_eos"],
                            "stop_token_id": gm["stop_token_id"],
                            "stop_reason": gm["stop_reason"],
                            "hit_max_new_tokens": gm["hit_max_new_tokens"],
                            "sec_per_stratum": dt_per,
                        }
                        if args.save_token_ids and "generated_token_ids" in gm:
                            rec["generated_token_ids"] = gm["generated_token_ids"]
                        jf.write(json.dumps(rec) + "\n")
                        cached_records[sid] = rec
                        gen_timings.append(dt_per)
                    jf.flush()
                    os.fsync(jf.fileno())
                    done_gen += len(batch)
                    if done_gen % 25 == 0 or done_gen == len(pending_items) or done_gen <= args.batch_size:
                        print(
                            f"[Stage-1 Gen {done_gen}/{len(pending_items)}] last={batch[-1]['sid']} | "
                            f"gen_toks={metas_b[-1]['generated_tokens']} ({metas_b[-1]['stop_reason']}) | {dt_per:.2f}s/stratum",
                            flush=True,
                        )
                    _push_stage1_checkpoint_safe(
                        args.out_dir,
                        getattr(args, "hf_checkpoint_repo", None),
                        getattr(args, "hf_checkpoint_prefix", None),
                        done_gen,
                        len(pending_items),
                        args.test_donor,
                    )
                    if stop_signal["signum"] is not None:
                        raise SystemExit(128 + int(stop_signal["signum"]))
        finally:
            for sig, prev in prev_sig_handlers.items():
                signal.signal(sig, prev)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    decoder = decoder.to(device).eval()

    n_eval = len(eval_indices)
    n_genes = len(genes)
    ctrl_arr = np.zeros((n_eval, n_genes), dtype=np.float32)
    true_arr = np.zeros((n_eval, n_genes), dtype=np.float32)
    base_arr = np.zeros((n_eval, n_genes), dtype=np.float32)
    pred_arr = np.zeros((n_eval, n_genes), dtype=np.float32)
    up_arr = np.zeros((n_eval,), dtype=np.int32)
    down_arr = np.zeros((n_eval,), dtype=np.int32)
    unknown_arr = np.zeros((n_eval,), dtype=np.int32)
    conflict_arr = np.zeros((n_eval,), dtype=np.int32)
    frac_nz_arr = np.zeros((n_eval,), dtype=np.float32)
    stratum_ids: List[str] = []

    for out_i, row_idx in enumerate(eval_indices):
        row = meta.iloc[row_idx]
        sid = str(row["stratum_id"])
        rec = cached_records[sid]
        text = str(rec["stage1_text"])
        if "prompt_tokens" in rec:
            prompt_tok_counts[sid] = int(rec["prompt_tokens"])
        if "generated_tokens" in rec:
            gen_tok_counts[sid] = int(rec["generated_tokens"])
        if "hit_max_new_tokens" in rec:
            hit_max_flags[sid] = bool(rec["hit_max_new_tokens"])
        sr = str(rec.get("stop_reason", "unknown"))
        stop_reason_counts[sr] = stop_reason_counts.get(sr, 0) + 1

        ctrl_expr = X_ctrl_unique[int(row["ctrl_idx"])].astype(np.float32)
        true_expr = X_treat[row_idx].astype(np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec).astype(np.float32)

        pred_expr, _, stats = reconstruct_from_text(
            text,
            genes,
            ctrl_expr,
            baseline,
            decoder,
            device=device,
            conflict_policy=args.conflict_policy,
            parser_mode=args.parser_mode,
            clamp_nonneg=not args.no_clamp_nonneg,
        )
        ctrl_arr[out_i] = ctrl_expr
        true_arr[out_i] = true_expr
        base_arr[out_i] = baseline
        pred_arr[out_i] = pred_expr
        up_arr[out_i] = int(stats["n_up_parsed"])
        down_arr[out_i] = int(stats["n_down_parsed"])
        unknown_arr[out_i] = int(stats["n_unknown_tokens"])
        conflict_arr[out_i] = int(stats["n_conflict_tokens"])
        frac_nz_arr[out_i] = float(stats["frac_non_zero_residuals"])
        stratum_ids.append(sid)

    pred_lfc = (pred_arr - ctrl_arr).astype(np.float32)
    true_lfc = (true_arr - ctrl_arr).astype(np.float32)
    if not np.all(np.isfinite(pred_arr)) or not np.all(np.isfinite(pred_lfc)):
        raise RuntimeError("Non-finite predictions detected prior to saving predictions.npz")

    atomic_savez_compressed(
        args.out_dir / "predictions.npz",
        stratum_ids=np.asarray(stratum_ids),
        genes=np.asarray(genes),
        ctrl_expr=ctrl_arr,
        true_expr=true_arr,
        baseline_expr=base_arr,
        pred_expr=pred_arr,
        pred_lfc=pred_lfc,
        true_lfc=true_lfc,
        n_up_parsed=up_arr,
        n_down_parsed=down_arr,
        n_unknown_tokens=unknown_arr,
        n_conflict_tokens=conflict_arr,
        frac_non_zero_residuals=frac_nz_arr,
    )
    atomic_write_text(jsonl_path, "".join(json.dumps(cached_records[sid]) + "\n" for sid in selected_sids))
    lineage["stage1_generations_sha256"] = sha256_file(jsonl_path)

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        if torch.cuda.is_available()
        else 0.0
    )

    summary = {
        "test_donor": args.test_donor,
        "split_role": args.split_role,
        "drug_subset": args.drug_subset,
        "model_family": "cellgemma_e4b",
        "model_id": args.model_id,
        "revision": args.revision,
        "resolved_revision": resolved_rev,
        "decoder": str(args.custom_decoder_path if args.decoder == "custom" else args.decoder),
        "mean_source": args.mean_source,
        "lora_adapter": str(args.lora_adapter) if args.lora_adapter else None,
        "lora_adapter_sha256": adapter_hash,
        "load_in_4bit": bool(args.load_in_4bit),
        "conflict_policy": args.conflict_policy,
        "parser_mode": args.parser_mode,
        "clamp_nonneg": not args.no_clamp_nonneg,
        "temperature": float(args.temperature),
        "top_k": int(args.top_k),
        "top_p": float(args.top_p),
        "max_new_tokens": int(args.max_new_tokens),
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
        "n_strata": int(n_eval),
        "n_generated_now": int(len(missing_indices)),
        "n_reused_from_cache": int(n_eval - len(missing_indices)),
        "avg_sec_per_stratum": float(np.mean(gen_timings)) if gen_timings else 0.0,
        "mean_up_parsed": float(up_arr.mean()),
        "mean_down_parsed": float(down_arr.mean()),
        "mean_unknown_tokens": float(unknown_arr.mean()),
        "mean_conflict_tokens": float(conflict_arr.mean()),
        "mean_frac_non_zero_residuals": float(frac_nz_arr.mean()),
        "mean_prompt_tokens": float(np.mean(list(prompt_tok_counts.values()))) if prompt_tok_counts else None,
        "mean_generated_tokens": float(np.mean(list(gen_tok_counts.values()))) if gen_tok_counts else None,
        "n_hit_max_new_tokens": int(sum(1 for v in hit_max_flags.values() if v)),
        "stop_reason_counts": stop_reason_counts,
        "bundle_sha256": bundle_sha,
        "peak_vram_gb": peak_vram_gb,
    }
    atomic_write_text(prov_path, json.dumps({**prov, **lineage}, indent=2))
    atomic_write_text(summary_path, json.dumps({**summary, **lineage}, indent=2))
    progress_path.unlink(missing_ok=True)
    print("Run complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
