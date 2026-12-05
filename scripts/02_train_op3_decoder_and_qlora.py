"""
Phase 3: Strictly fold-local adaptation on OP3 (`donor_id != test_donor` & `is_seen_drug == True`):
  - `--mode decoder`: teacher-force Stage-2 on fold-local Eq. M.8 ground-truth lists
    with Eq. M.10 asymmetric loss (or explicitly use provenance-verified generated lists).
  - `--mode qlora`: 4-bit QLoRA fine-tuning of CellGemma Stage-1 on training-fold residual DEGs
    formatted per CellGemma Technical Report Eq. M.8 (interleaved `+up_0 -down_0 +up_1 -down_1 ...`
    plus surviving majority-sign tail).

Pre-GPU engineering and methodological safeguards:
  - Eq. M.8 alternating target serializer (select strongest `max_target_genes` with `|res| >= min_abs_res`,
    sort within sign, interleave `+up_i -down_i`, append remaining majority-sign tail).
  - Pre-tokenizes all training examples on CPU BEFORE allocating the GPU model.
  - Supervised-position `lm_head` projection via `logits_to_keep=suffix_len` (predictor positions
    `P-1 .. P+T-2`, 9x less logits VRAM than full-sequence projection with exact FP32 cross-entropy
    and `final_logit_softcapping` parity!).
  - `--vram-smoke-test` runs the single longest actual training example through forward + backward +
    optimizer step to validate peak VRAM before full training.
  - Strict provenance verification on `--train-stage1-jsonl` before Stage-2 decoder fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import random
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import safetensors.torch
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.cellgemma_client import (
    MODEL_ID,
    ExpressionDecoder,
    atomic_write_text,
    build_decoder_features,
    build_prompt,
    build_small_molecule_perturbation_text,
    format_gemma4_turn,
    load_cellgemma_model,
    load_jsonl_with_recovery,
    parse_genes,
    reconstruct_from_text,
    resolve_lora_adapter_dir,
    sha256_directory,
    sha256_file,
    verify_bundle_checksums,
)


def make_residual_target_text(
    true_expr: np.ndarray,
    baseline: np.ndarray,
    genes: List[str],
    min_abs_res: float = 0.05,
    max_genes: int = 256,
) -> str:
    """
    Format Stage-1 residual target text per CellGemma Technical Report Eq. M.8:
      1. Filter eligible genes with `|true_expr - baseline| >= min_abs_res`.
      2. Keep the strongest `max_genes` eligible genes overall by `|res|` descending
         (stable deterministic tie-break by uppercase gene symbol), preserving strong one-sided responses.
      3. Partition into upregulated (`res > 0`, ranked by `res` desc) and downregulated
         (`res < 0`, ranked by `|res|` desc).
      4. Interleave `+up_0 -down_0 +up_1 -down_1 ...` then append the surviving majority-sign tail.
    """
    res = np.asarray(true_expr, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    eligible = [
        (abs(float(res[i])), str(genes[i]).upper(), float(res[i]))
        for i in range(len(genes))
        if np.isfinite(res[i]) and abs(float(res[i])) >= float(min_abs_res)
    ]
    if not eligible or int(max_genes) <= 0:
        return ""

    # Sort by |res| desc, deterministic tie-break by gene symbol ascending
    eligible.sort(key=lambda x: (-x[0], x[1]))
    selected = eligible[: int(max_genes)]

    up = [f"+{g}" for _, g, val in selected if val > 0.0]
    down = [f"-{g}" for _, g, val in selected if val < 0.0]

    tokens: List[str] = []
    n_pair = min(len(up), len(down))
    for i in range(n_pair):
        tokens.append(up[i])
        tokens.append(down[i])
    if len(up) > n_pair:
        tokens.extend(up[n_pair:])
    elif len(down) > n_pair:
        tokens.extend(down[n_pair:])
    return " ".join(tokens)


def build_qlora_tokenized_example(
    tokenizer,
    prompt_str: str,
    target_txt: str,
    max_seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    """
    Tokenize one Stage-1 QLoRA training pair WITHOUT silent target truncation.
    Raises ValueError if prompt + target + `<turn|>` exceeds `max_seq_len` or has 0 supervised tokens.
    """
    p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(f"{target_txt}<turn|>", add_special_tokens=False)["input_ids"]
    if len(t_ids) == 0:
        raise ValueError("Tokenized target sequence is empty.")
    total_len = len(p_ids) + len(t_ids)
    if total_len > max_seq_len:
        raise ValueError(
            f"Complete example length ({total_len} = {len(p_ids)} prompt + {len(t_ids)} target) "
            f"exceeds --max-seq-len={max_seq_len}. Increase --max-seq-len or reduce --max-target-genes."
        )
    full_ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    n_supervised = sum(1 for x in labels if x != -100)
    if n_supervised <= 0:
        raise ValueError("Zero supervised tokens in QLoRA training example.")
    return (
        torch.tensor(full_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        {"prompt_len": len(p_ids), "target_len": len(t_ids), "total_len": total_len},
    )


def compute_supervised_causal_lm_loss(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    use_logits_to_keep: bool = True,
) -> torch.Tensor:
    """
    Compute exact next-token FP32 cross-entropy strictly over supervised target positions (`labels != -100`).
    When `use_logits_to_keep=True` and supported, slices `lm_head` to the minimal suffix starting at
    `min_supervised_pos - 1`, avoiding a multi-GB prompt-logits projection across Gemma-4's 282,240 vocab
    while preserving `final_logit_softcapping` and bit-exact loss/LoRA gradient parity.
    """
    sup_positions = (labels != -100).nonzero(as_tuple=False)
    if sup_positions.numel() == 0:
        raise ValueError("Batch contains zero supervised target tokens.")
    min_sup_pos = int(sup_positions[:, 1].min().item())
    if min_sup_pos < 1:
        raise ValueError("First supervised label must be at position >= 1 for next-token prediction.")

    seq_len = int(input_ids.shape[1])
    # Predictor positions start at (min_sup_pos - 1); suffix length includes final position for standard shift
    suffix_len = seq_len - (min_sup_pos - 1)
    fwd_kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
    }
    if use_logits_to_keep:
        fwd_kwargs["logits_to_keep"] = suffix_len
        out = model(**fwd_kwargs)
        logits_suffix = out.logits  # shape (B, suffix_len, V) covering positions [min_sup_pos-1 .. seq_len-1]
        shift_logits = logits_suffix[:, :-1, :].contiguous()  # predictor positions [min_sup_pos-1 .. seq_len-2]
        shift_labels = labels[:, min_sup_pos:].contiguous()   # target positions    [min_sup_pos   .. seq_len-1]
    else:
        out = model(**fwd_kwargs)
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

    return F.cross_entropy(
        shift_logits.float().view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def compute_grad_accum_windows(n_batches: int, grad_accum: int) -> List[int]:
    """Return exact number of microbatches in each optimizer accumulation window (handles partial final window)."""
    if n_batches <= 0:
        return []
    if grad_accum < 1:
        raise ValueError("grad_accum must be >= 1")
    windows: List[int] = []
    remaining = n_batches
    while remaining > 0:
        w = min(grad_accum, remaining)
        windows.append(w)
        remaining -= w
    return windows


def _validate_train_stage1_provenance(
    train_jsonl: Path,
    bundle_sha: str,
    test_donor: str,
    expected_lora_adapter: Optional[Path],
    allow_unverified: bool,
) -> Optional[Dict[str, Any]]:
    prov_path = train_jsonl.parent / "stage1_provenance.json"
    if not prov_path.exists():
        if allow_unverified:
            return None
        raise FileNotFoundError(
            f"Missing Stage-1 provenance file next to training JSONL: {prov_path}. "
            "Pass --allow-unverified-train-jsonl only for synthetic tests."
        )
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    checks = {
        "bundle_sha256": bundle_sha,
        "test_donor": test_donor,
        "split_role": "train",
        "mean_source": "fold_local",
    }
    if expected_lora_adapter is not None:
        checks["lora_adapter_sha256"] = sha256_directory(resolve_lora_adapter_dir(expected_lora_adapter))
    diffs = {k: {"saved": prov.get(k), "expected": v} for k, v in checks.items() if prov.get(k) != v}
    if diffs and not allow_unverified:
        raise RuntimeError(f"Training Stage-1 provenance mismatch: {json.dumps(diffs, indent=2)}")
    return prov


def decoder_loss(pred, target, loss="asymmetric_eq_m10"):
    squared = (pred - target).square()
    if loss == "asymmetric_eq_m10":
        squared = squared * torch.where(pred.abs() > target.abs(), 50.0, 1.0)
    elif loss != "mse":
        raise ValueError(f"Unknown decoder loss: {loss}")
    return squared.mean()


def train_decoder_mode(args: argparse.Namespace) -> None:
    verify_bundle_checksums(args.bundle_dir, require_manifest=not getattr(args, "allow_unverified_bundle", False))
    ground_truth = args.decoder_train_source == "ground_truth"
    if not ground_truth and args.train_stage1_jsonl is None:
        raise ValueError("--stage1-jsonl is required for generated decoder training")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = args.bundle_dir / "op3_pseudobulk_bundle.npz"
    bundle_sha = sha256_file(bundle_path)
    src_prov = None if ground_truth else _validate_train_stage1_provenance(
        args.train_stage1_jsonl,
        bundle_sha=bundle_sha,
        test_donor=args.test_donor,
        expected_lora_adapter=args.expected_lora_adapter,
        allow_unverified=args.allow_unverified_train_jsonl,
    )

    bundle = np.load(bundle_path, allow_pickle=False)
    X_ctrl_unique = bundle["X_ctrl_unique"]
    X_treat = bundle["X_treat"]
    genes = [str(g).upper() for g in bundle["genes"].tolist()]
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    meta = pd.read_csv(args.bundle_dir / "op3_pseudobulk_meta.csv")
    train_mask = ((meta["donor_id"] != args.test_donor) & meta["is_seen_drug"]).to_numpy(copy=True)
    train_idx = np.where(train_mask)[0]
    if len(train_idx) == 0:
        raise RuntimeError(f"Zero training strata found for test_donor={args.test_donor}")
    # Compute only from this fold's training rows; held-out outcomes never enter the mean.
    mean_vec = np.mean(X_treat[train_idx] - X_ctrl_unique[meta.iloc[train_idx]["ctrl_idx"].to_numpy(int)], axis=0).astype(np.float32)
    if not ground_truth:
        fold_deltas = json.loads((args.bundle_dir / "fold_mean_deltas.json").read_text(encoding="utf-8"))
        mean_vec = np.array([fold_deltas[args.test_donor][g] for g in genes], dtype=np.float32)
    mean_deltas = dict(zip(genes, map(float, mean_vec)))
    stage1_records = {} if ground_truth else load_jsonl_with_recovery(args.train_stage1_jsonl, repair_truncated_tail=False)
    if len(train_idx) == 0:
        raise RuntimeError(f"Zero training strata found for test_donor={args.test_donor}")

    feats_all: List[np.ndarray] = []
    ctrls_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    used_sids: List[str] = []
    missing_sids: List[str] = []
    empty_parse_sids: List[str] = []

    for idx in train_idx:
        row = meta.iloc[idx]
        sid = str(row["stratum_id"])
        if not ground_truth and sid not in stage1_records:
            missing_sids.append(sid)
            continue
        ctrl_expr = X_ctrl_unique[int(row["ctrl_idx"])].astype(np.float32)
        true_expr = X_treat[idx].astype(np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec).astype(np.float32)
        text = make_residual_target_text(true_expr, baseline, genes, args.min_abs_res, args.max_target_genes) if ground_truth else str(stage1_records[sid]["stage1_text"])
        up, down = parse_genes(
            text,
            gene_to_idx,
            deduplicate=True,
            conflict_policy=args.conflict_policy,
        )
        f_mat, c_vec, g_idx = build_decoder_features(up, down, gene_to_idx, baseline)
        if len(g_idx) == 0:
            empty_parse_sids.append(sid)
            continue
        feats_all.append(f_mat)
        ctrls_all.append(c_vec)
        targets_all.append((true_expr[g_idx] - baseline[g_idx]).astype(np.float32))
        used_sids.append(sid)

    coverage = len(used_sids) / float(len(train_idx))
    if missing_sids and not args.allow_partial_train:
        raise RuntimeError(
            f"Stage-1 training JSONL is missing {len(missing_sids)}/{len(train_idx)} training strata. "
            "Pass --allow-partial-train only for deliberate smoke tests."
        )
    if not feats_all:
        raise RuntimeError("No matched non-empty Stage-1 training examples found for decoder training.")

    X_f_np = np.concatenate(feats_all, axis=0)
    X_c_np = np.concatenate(ctrls_all, axis=0)
    Y_t_np = np.concatenate(targets_all, axis=0)
    if len(X_f_np) < 2:
        raise RuntimeError(f"Need at least 2 token examples for BatchNorm1d, got {len(X_f_np)}.")
    if not (np.all(np.isfinite(X_f_np)) and np.all(np.isfinite(X_c_np)) and np.all(np.isfinite(Y_t_np))):
        raise RuntimeError("Non-finite features or targets detected in decoder training dataset.")

    X_f = torch.from_numpy(X_f_np)
    X_c = torch.from_numpy(X_c_np)
    Y_t = torch.from_numpy(Y_t_np).view(-1, 1)

    ds = TensorDataset(X_f, X_c, Y_t)
    bs = max(2, min(int(args.batch_size), len(ds)))
    # Keep every emitted instance while avoiding singleton BatchNorm batches.
    while len(ds) % bs == 1:
        bs += 1
    dl = DataLoader(ds, batch_size=bs, shuffle=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    decoder = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32]).to(device)
    opt = torch.optim.Adam(decoder.parameters(), lr=float(args.lr))

    losses: List[float] = []
    for ep in range(1, int(args.epochs) + 1):
        decoder.train()
        ep_loss, n_steps = 0.0, 0
        for bf, bc, by in dl:
            bf, bc, by = bf.to(device), bc.to(device), by.to(device)
            pred = decoder(bf, bc)
            loss = decoder_loss(pred, by, args.decoder_loss)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite decoder loss encountered at epoch {ep}")
            opt.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError("Non-finite decoder gradients")
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        mean_l = ep_loss / max(1, n_steps)
        losses.append(mean_l)
        if ep == 1 or ep % 10 == 0 or ep == int(args.epochs):
            print(f"[Epoch {ep}/{args.epochs}] {args.decoder_loss}={mean_l:.6f}", flush=True)

    decoder_cpu = decoder.eval().cpu()
    state_to_save = {k: v.detach().clone().contiguous() for k, v in decoder_cpu.state_dict().items()}
    safetensors.torch.save_file(state_to_save, str(args.out_dir / "model.safetensors"))
    safetensors.torch.save_file(state_to_save, str(args.out_dir / "op3_local_decoder.safetensors"))
    atomic_write_text(args.out_dir / "decoder_provenance.json", json.dumps({
        "decoder_train_source": "ground_truth_eq_m8" if ground_truth else "generated",
        "loss": args.decoder_loss, "overpredict_weight": 50.0 if args.decoder_loss == "asymmetric_eq_m10" else 1.0,
        "min_abs_res": args.min_abs_res, "max_target_genes": args.max_target_genes,
        "test_donor": args.test_donor, "n_train_strata": len(train_idx),
        "bundle_sha256": bundle_sha, "mean_source": "fold_local",
        "n_gene_instances": len(ds), "train_loss_final": losses[-1], "revision": args.revision,
    }, indent=2))
    if args.eval_oracle_gt:
        oracle_rows = []
        for idx in np.where((meta["donor_id"] == args.test_donor) & ~meta["is_seen_drug"].to_numpy(bool))[0]:
            ctrl = X_ctrl_unique[int(meta.iloc[idx]["ctrl_idx"])].astype(np.float32)
            base = np.maximum(0.0, ctrl + mean_vec)
            text = make_residual_target_text(X_treat[idx], base, genes, args.min_abs_res, args.max_target_genes)
            pred, _, _ = reconstruct_from_text(text, genes, ctrl, base, decoder_cpu)
            oracle_rows.append({"stratum_id": str(meta.iloc[idx]["stratum_id"]), "rmse": float(np.sqrt(np.mean((pred - X_treat[idx]) ** 2)))})
        atomic_write_text(args.out_dir / "oracle_gt_eval.json", json.dumps({"label": "ORACLE_GT_LIST_DIAGNOSTIC", "strata": oracle_rows}, indent=2))
    atomic_write_text(
        args.out_dir / "config.json",
        json.dumps({"input_dim": 12, "hidden_dims": [32, 32, 32]}, indent=2),
    )
    atomic_write_text(args.out_dir / "mean_delta_global.json", json.dumps(mean_deltas))
    atomic_write_text(
        args.out_dir / "decoder_train_metrics.json",
        json.dumps(
            {
                "test_donor": args.test_donor,
                "bundle_sha256": bundle_sha,
                "train_stage1_jsonl": str(args.train_stage1_jsonl),
                "train_stage1_jsonl_sha256": sha256_file(args.train_stage1_jsonl) if not ground_truth else None,
                "source_stage1_provenance": src_prov,
                "n_train_strata_expected": int(len(train_idx)),
                "n_train_strata_used": int(len(used_sids)),
                "n_train_strata_missing": int(len(missing_sids)),
                "n_train_strata_empty_parse": int(len(empty_parse_sids)),
                "coverage_fraction": float(coverage),
                "n_token_examples": int(len(ds)),
                "final_mse": float(losses[-1]),
                "loss_curve": losses,
            },
            indent=2,
        ),
    )
    print(f"Saved fold-local ExpressionDecoder to {args.out_dir}")


def check_frozen_stage1_gate(args: argparse.Namespace) -> bool:
    """Fail-closed protocol guard requiring an eligible full-genome frozen Stage-1 gate summary."""
    if getattr(args, "pretokenize_only", False) or getattr(args, "allow_missing_frozen_gate_for_tests", False):
        path = getattr(args, "frozen_gate_summary", None)
        if path is None:
            return False
    path = getattr(args, "frozen_gate_summary", None)
    if path is None:
        raise ValueError(
            "Missing --frozen-gate-summary (required per PROTOCOL_LOCK Section 4; "
            "pass --pretokenize-only or --allow-missing-frozen-gate-for-tests only for pretokenization/tests)."
        )
    gate = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(gate, dict) or gate.get("mandatory_unseen_gate_eligible") is not True:
        raise ValueError("Frozen Stage-1 causal gate is ineligible")
    conditions = gate.get("conditions") or []
    scope = gate.get("gene_scope") or (conditions[0].get("gene_scope") if conditions else None)
    if scope != "full_genome":
        raise ValueError(f"Frozen Stage-1 causal gate is ineligible (gene_scope={scope!r}, expected 'full_genome')")
    n_uniform = gate.get("n_uniform_perms")
    if not isinstance(n_uniform, int) or isinstance(n_uniform, bool) or n_uniform < 200:
        raise ValueError("Frozen Stage-1 causal gate is ineligible (requires n_uniform_perms >= 200)")
    donor = gate.get("test_donor") if "test_donor" in gate else (conditions[0].get("test_donor") if conditions else None)
    if donor != args.test_donor:
        raise ValueError(f"Frozen Stage-1 causal gate donor mismatch: {donor!r}, expected {args.test_donor!r}")
    verdict = gate.get("verdict")
    if verdict not in ("SIGNAL_CONFIRMED", "NO_DRUG_SPECIFIC_STAGE1_SIGNAL"):
        raise ValueError(f"Unknown frozen Stage-1 causal gate verdict: {verdict!r}")
    negative = verdict == "NO_DRUG_SPECIFIC_STAGE1_SIGNAL"
    if negative and not getattr(args, "allow_negative_stage1_gate", False):
        raise ValueError("Frozen Stage-1 causal gate is negative; pass --allow-negative-stage1-gate per 2026-12-03 Protocol Amendment to run post-negative-gate QLoRA rescue.")
    return negative


def build_deterministic_epoch_orders(n_examples: int, epochs: int, seed: int) -> List[List[int]]:
    """Build deterministic per-epoch shuffled index lists upfront for exact mid-epoch resume."""
    rng = random.Random(int(seed) + 10007)
    orders: List[List[int]] = []
    base = list(range(int(n_examples)))
    for _ in range(int(epochs)):
        perm = list(base)
        rng.shuffle(perm)
        orders.append(perm)
    return orders


def push_qlora_checkpoint_to_hf(
    latest_dir: Path,
    meta: Dict[str, Any],
    hf_repo: str,
    hf_prefix: str,
) -> bool:
    """Best-effort push of a locally committed `<out_dir>/checkpoint_latest` directory to private HF."""
    try:
        from remote.hf_sync import push_folder

        push_folder(
            hf_repo,
            latest_dir,
            path_in_repo=f"{hf_prefix.rstrip('/')}/checkpoint_latest",
            commit_message=(
                f"QLoRA {meta['test_donor']} checkpoint "
                f"step {meta['completed_steps']}/{meta['total_opt_steps']}"
            ),
        )
        return True
    except Exception as exc:
        print(f"[QLoRA Checkpoint Warning] HF push failed (local checkpoint safe): {exc}", flush=True)
        return False


def save_qlora_checkpoint_atomic(
    model,
    opt: torch.optim.Optimizer,
    sched: Any,
    out_dir: Path,
    meta: Dict[str, Any],
    trainer_state: Dict[str, Any],
    hf_repo: Optional[str] = None,
    hf_prefix: Optional[str] = None,
) -> Path:
    """Atomically write `<out_dir>/checkpoint_latest` and optionally push to private HF."""
    tmp_dir = out_dir / "checkpoint_tmp"
    latest_dir = out_dir / "checkpoint_latest"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp_dir / "adapter"))
    torch.save(
        {
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
            **trainer_state,
        },
        tmp_dir / "trainer_state.pt",
    )
    atomic_write_text(tmp_dir / "checkpoint_meta.json", json.dumps(meta, indent=2))
    backup_dir = out_dir / "checkpoint_prev"
    shutil.rmtree(backup_dir, ignore_errors=True)
    if latest_dir.exists():
        latest_dir.rename(backup_dir)
    tmp_dir.rename(latest_dir)
    shutil.rmtree(backup_dir, ignore_errors=True)

    if hf_repo and hf_prefix:
        push_qlora_checkpoint_to_hf(latest_dir, meta, hf_repo, hf_prefix)
    return latest_dir


def recover_qlora_checkpoint_dir(out_dir: Path) -> Path:
    """Recover `checkpoint_latest` from `checkpoint_tmp` or `checkpoint_prev` after mid-swap crash."""
    latest_dir = out_dir / "checkpoint_latest"
    if (latest_dir / "checkpoint_meta.json").is_file():
        return latest_dir
    tmp_dir = out_dir / "checkpoint_tmp"
    backup_dir = out_dir / "checkpoint_prev"
    for cand in (tmp_dir, backup_dir):
        if (cand / "checkpoint_meta.json").is_file() and (cand / "trainer_state.pt").is_file():
            if latest_dir.exists():
                shutil.rmtree(latest_dir, ignore_errors=True)
            cand.rename(latest_dir)
            print(f"[QLoRA Resume Recovery] Restored {cand.name} -> checkpoint_latest", flush=True)
            break
    return latest_dir


def validate_qlora_checkpoint_meta(saved_meta: Dict[str, Any], expected_meta: Dict[str, Any]) -> None:
    keys = (
        "test_donor",
        "bundle_sha256",
        "model_id",
        "revision",
        "epochs",
        "batch_size",
        "grad_accum",
        "lr",
        "lora_r",
        "seed",
        "n_examples",
    )
    diffs = {k: (saved_meta.get(k), expected_meta.get(k)) for k in keys if saved_meta.get(k) != expected_meta.get(k)}
    recipe_keys = ("min_abs_res", "max_target_genes", "max_seq_len", "examples_sha256")
    missing_legacy: List[str] = []
    for k in recipe_keys:
        if k in saved_meta:
            if saved_meta.get(k) != expected_meta.get(k):
                diffs[k] = (saved_meta.get(k), expected_meta.get(k))
        elif k in expected_meta:
            missing_legacy.append(k)
    if missing_legacy:
        print(f"[QLoRA Resume Warning] Legacy checkpoint missing target-recipe keys {missing_legacy}; proceeding on core metadata.", flush=True)
    if diffs:
        raise ValueError(f"QLoRA checkpoint provenance mismatch: {diffs}")


def save_qlora_artifacts(model, out_dir: Path, metrics: Dict[str, Any]) -> Path:
    adapter_dir = out_dir / "adapter"
    provenance_path = out_dir / "qlora_provenance.json"
    provenance_path.unlink(missing_ok=True)
    model.save_pretrained(str(adapter_dir))
    atomic_write_text(out_dir / "qlora_train_metrics.json", json.dumps(metrics, indent=2))
    provenance = {key: metrics[key] for key in ("test_donor", "bundle_sha256", "model_id", "revision")}
    atomic_write_text(provenance_path, json.dumps(provenance, indent=2))
    return adapter_dir


def train_qlora_mode(args: argparse.Namespace) -> None:
    post_negative_stage1_gate_opt_in = check_frozen_stage1_gate(args)
    verify_bundle_checksums(args.bundle_dir, require_manifest=not getattr(args, "allow_unverified_bundle", False))
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = args.bundle_dir / "op3_pseudobulk_bundle.npz"
    bundle_sha = sha256_file(bundle_path)
    bundle = np.load(bundle_path, allow_pickle=False)
    X_ctrl_unique = bundle["X_ctrl_unique"]
    X_treat = bundle["X_treat"]
    genes = [str(g).upper() for g in bundle["genes"].tolist()]

    meta = pd.read_csv(args.bundle_dir / "op3_pseudobulk_meta.csv")
    fold_deltas = json.loads((args.bundle_dir / "fold_mean_deltas.json").read_text(encoding="utf-8"))
    mean_vec = np.array([float(fold_deltas[args.test_donor][g]) for g in genes], dtype=np.float32)

    train_mask = ((meta["donor_id"] != args.test_donor) & meta["is_seen_drug"]).to_numpy(copy=True)
    train_idx = np.where(train_mask)[0]
    if len(train_idx) == 0:
        raise RuntimeError(f"Zero training strata found for test_donor={args.test_donor}")

    # Step 1 (CPU FIRST): Pre-tokenize all examples & verify lengths BEFORE allocating GPU memory!
    tok_kwargs: Dict[str, Any] = {}
    if args.revision is not None:
        tok_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples: List[Tuple[torch.Tensor, torch.Tensor]] = []
    len_stats: List[Dict[str, int]] = []
    n_empty_target = 0

    for idx in train_idx:
        row = meta.iloc[idx]
        ctrl_expr = X_ctrl_unique[int(row["ctrl_idx"])].astype(np.float32)
        true_expr = X_treat[idx].astype(np.float32)
        baseline = np.maximum(0.0, ctrl_expr + mean_vec).astype(np.float32)
        target_txt = make_residual_target_text(
            true_expr,
            baseline,
            genes,
            min_abs_res=float(args.min_abs_res),
            max_genes=int(args.max_target_genes),
        )
        if not target_txt:
            n_empty_target += 1
            continue
        pert_txt = build_small_molecule_perturbation_text(
            str(row["sm_name"]),
            str(row["SMILES"]),
            float(row["dose_uM"]) if pd.notna(row["dose_uM"]) else None,
        )
        prompt_str = format_gemma4_turn(build_prompt(pert_txt, genes, ctrl_expr, baseline))
        ids_t, lbl_t, ls = build_qlora_tokenized_example(
            tokenizer,
            prompt_str,
            target_txt,
            max_seq_len=int(args.max_seq_len),
        )
        examples.append((ids_t, lbl_t))
        len_stats.append(ls)

    if not examples:
        raise RuntimeError("Zero valid QLoRA training examples constructed.")

    ex_digest = hashlib.sha256()
    for ids_t, lbl_t in examples:
        ex_digest.update(ids_t.detach().cpu().numpy().astype(np.int64, copy=False).tobytes())
        ex_digest.update(b"\x00")
        ex_digest.update(lbl_t.detach().cpu().numpy().astype(np.int64, copy=False).tobytes())
        ex_digest.update(b"\n")
    examples_sha256 = ex_digest.hexdigest()

    prompt_lens = [x["prompt_len"] for x in len_stats]
    target_lens = [x["target_len"] for x in len_stats]
    total_lens = [x["total_len"] for x in len_stats]
    print(
        f"[CPU Pre-Tokenize] {len(examples)} QLoRA examples (skipped_empty={n_empty_target}) | "
        f"prompt_len=[{min(prompt_lens)}..{max(prompt_lens)}] "
        f"target_len=[{min(target_lens)}..{max(target_lens)}] "
        f"total_len=[{min(total_lens)}..{max(total_lens)}] (max_seq_len={args.max_seq_len})",
        flush=True,
    )

    if args.pretokenize_only:
        atomic_write_text(
            args.out_dir / "pretokenize_stats.json",
            json.dumps(
                {
                    "test_donor": args.test_donor,
                    "n_examples": len(examples),
                    "examples_sha256": examples_sha256,
                    "prompt_len_min_med_max": [int(min(prompt_lens)), int(np.median(prompt_lens)), int(max(prompt_lens))],
                    "target_len_min_med_max": [int(min(target_lens)), int(np.median(target_lens)), int(max(target_lens))],
                    "total_len_min_med_max": [int(min(total_lens)), int(np.median(total_lens)), int(max(total_lens))],
                },
                indent=2,
            ),
        )
        return

    if not torch.cuda.is_available() and not getattr(args, "allow_cpu_for_tests", False):
        raise RuntimeError("QLoRA training requires a CUDA GPU.")

    model, _ = load_cellgemma_model(
        args.model_id,
        load_in_4bit=True,
        revision=args.revision,
        require_cuda=not getattr(args, "allow_cpu_for_tests", False),
        attn_implementation=args.attn_implementation,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    ckpt_dir = recover_qlora_checkpoint_dir(args.out_dir)
    ckpt_meta_path = ckpt_dir / "checkpoint_meta.json"
    expected_ckpt_meta = {
        "test_donor": args.test_donor,
        "bundle_sha256": bundle_sha,
        "model_id": args.model_id,
        "revision": args.revision,
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "lr": float(args.lr),
        "lora_r": int(args.lora_r),
        "seed": int(args.seed),
        "n_examples": int(len(examples)),
        "min_abs_res": float(args.min_abs_res),
        "max_target_genes": int(args.max_target_genes),
        "max_seq_len": int(args.max_seq_len),
        "examples_sha256": examples_sha256,
    }
    resuming_ckpt = bool(getattr(args, "resume_from_checkpoint", False) and not args.vram_smoke_test and ckpt_meta_path.exists())
    if resuming_ckpt:
        saved_ckpt_meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
        validate_qlora_checkpoint_meta(saved_ckpt_meta, expected_ckpt_meta)
        model = PeftModel.from_pretrained(model, str(ckpt_dir / "adapter"), is_trainable=True)
        print(
            f"[QLoRA Resume] Loaded PEFT adapter from {ckpt_dir} "
            f"(completed_steps={saved_ckpt_meta.get('completed_steps')}/{saved_ckpt_meta.get('total_opt_steps')})",
            flush=True,
        )
    else:
        lora_cfg = LoraConfig(
            r=int(args.lora_r),
            lora_alpha=int(args.lora_r) * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters found after get_peft_model.")

    import transformers as _tf
    _tf_major = int(str(_tf.__version__).split(".")[0]) if str(_tf.__version__).split(".")[0].isdigit() else 4
    use_ltk = _tf_major >= 5 or ("logits_to_keep" in inspect.signature(model.forward).parameters)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _collate(batch_items: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_l = max(x[0].shape[0] for x in batch_items)
        inp_pad = torch.full((len(batch_items), max_l), pad_id, dtype=torch.long)
        lbl_pad = torch.full((len(batch_items), max_l), -100, dtype=torch.long)
        attn_mask = torch.zeros((len(batch_items), max_l), dtype=torch.long)
        for bi, (ids, lbl) in enumerate(batch_items):
            L = ids.shape[0]
            inp_pad[bi, :L] = ids
            lbl_pad[bi, :L] = lbl
            attn_mask[bi, :L] = 1
        return inp_pad, attn_mask, lbl_pad

    # Mandatory VRAM Gate mode: run single longest example through fwd + bwd + optimizer step
    if args.vram_smoke_test:
        assert use_ltk is True, "VRAM smoke requires use_logits_to_keep=True"
        torch.cuda.synchronize()
        smoke_start = time.perf_counter()
        longest_i = int(np.argmax(total_lens))
        longest_ex = examples[longest_i]
        opt_s = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.01)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free_before, total_dev = torch.cuda.mem_get_info()
        model.train()
        inp_pad, attn_mask, lbl_pad = _collate([longest_ex])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = compute_supervised_causal_lm_loss(
                model,
                inp_pad.to(model.device),
                attn_mask.to(model.device),
                lbl_pad.to(model.device),
                use_logits_to_keep=use_ltk,
            )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss in VRAM smoke test.")
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        if not np.isfinite(float(gnorm)) or float(gnorm) <= 0.0:
            raise RuntimeError("VRAM smoke gradient norm must be finite and positive")
        opt_s.step()
        torch.cuda.synchronize()
        opt_s.zero_grad(set_to_none=True)
        peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_res = torch.cuda.max_memory_reserved() / (1024 ** 3)
        free_after, _ = torch.cuda.mem_get_info()
        report = {
            "vram_smoke_passed": True,
            "step_wall_seconds": time.perf_counter() - smoke_start,
            "longest_example_tokens": int(total_lens[longest_i]),
            "prompt_tokens": int(prompt_lens[longest_i]),
            "target_tokens": int(target_lens[longest_i]),
            "use_logits_to_keep": bool(use_ltk),
            "loss": float(loss.item()),
            "grad_norm": float(gnorm),
            "peak_allocated_gb": round(peak_alloc, 3),
            "peak_reserved_gb": round(peak_res, 3),
            "device_free_before_gb": round(free_before / (1024 ** 3), 3),
            "device_free_after_gb": round(free_after / (1024 ** 3), 3),
            "device_total_gb": round(total_dev / (1024 ** 3), 3),
        }
        atomic_write_text(args.out_dir / "vram_smoke_report.json", json.dumps(report, indent=2))
        print("VRAM SMOKE PASS:", json.dumps(report, indent=2), flush=True)
        return

    n_microbatches_per_ep = math.ceil(len(examples) / int(args.batch_size))
    windows = compute_grad_accum_windows(n_microbatches_per_ep, int(args.grad_accum))
    total_opt_steps = len(windows) * int(args.epochs)
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    opt = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loss_log: List[float] = []
    epoch_orders = build_deterministic_epoch_orders(len(examples), int(args.epochs), int(args.seed))
    start_ep = 1
    start_win_idx = 0
    completed_steps = 0
    resumed_running_loss = 0.0
    model_device = next((p.device for p in model.parameters()), torch.device("cpu"))
    use_cuda_amp = model_device.type == "cuda" and torch.cuda.is_available()

    if resuming_ckpt:
        st = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        start_ep = int(st["epoch"])
        start_win_idx = int(st["next_win_idx"])
        completed_steps = int(st["completed_steps"])
        resumed_running_loss = float(st.get("running_loss", 0.0))
        loss_log = list(st.get("loss_log", []))
        if st.get("torch_rng_state") is not None:
            torch.set_rng_state(st["torch_rng_state"])
        if use_cuda_amp and st.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng_state_all"])

    if use_cuda_amp:
        torch.cuda.reset_peak_memory_stats()
    model.train()

    training_start = time.perf_counter()
    steps_since_resume = 0
    ckpt_every = int(getattr(args, "checkpoint_every_steps", 16) or 0)
    hf_push_every = int(getattr(args, "hf_push_every_steps", 0) or 0)
    hf_repo = getattr(args, "hf_checkpoint_repo", None)
    hf_prefix = getattr(args, "hf_checkpoint_prefix", None)

    last_local_saved_step = completed_steps
    last_hf_pushed_step = completed_steps
    last_local_saved_meta: Optional[Dict[str, Any]] = (
        {
            **expected_ckpt_meta,
            "completed_steps": completed_steps,
            "total_opt_steps": total_opt_steps,
            "epoch": start_ep,
            "next_win_idx": start_win_idx,
        }
        if completed_steps > 0
        else None
    )
    last_step_meta: Optional[Dict[str, Any]] = last_local_saved_meta
    last_step_trainer_state: Optional[Dict[str, Any]] = None

    stop_signal: Dict[str, Optional[int]] = {"signum": None}
    prev_sig_handlers: Dict[int, Any] = {}

    def _handle_stop_signal(signum: int, _frame: Any) -> None:
        if stop_signal["signum"] is None:
            stop_signal["signum"] = int(signum)
            print(
                f"[QLoRA Signal] Caught signal {signum}; flushing latest completed step and exiting cleanly.",
                flush=True,
            )

    sigs = [signal.SIGTERM, signal.SIGINT]
    if hasattr(signal, "SIGHUP"):
        sigs.append(signal.SIGHUP)
    for sig in sigs:
        prev_sig_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle_stop_signal)

    try:
        for ep in range(start_ep, int(args.epochs) + 1):
            ep_order = epoch_orders[ep - 1]
            ep_examples = [examples[i] for i in ep_order]
            opt.zero_grad(set_to_none=True)
            batch_starts = list(range(0, len(ep_examples), int(args.batch_size)))
            win_offset = start_win_idx if ep == start_ep else 0
            cursor = sum(windows[:win_offset])
            running_loss = resumed_running_loss if (ep == start_ep and win_offset > 0) else 0.0

            for win_idx in range(win_offset, len(windows)):
                win_size = windows[win_idx]
                for _ in range(win_size):
                    start = batch_starts[cursor]
                    cursor += 1
                    batch = ep_examples[start : start + int(args.batch_size)]
                    inp_pad, attn_mask, lbl_pad = _collate(batch)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
                        raw_loss = compute_supervised_causal_lm_loss(
                            model,
                            inp_pad.to(model_device),
                            attn_mask.to(model_device),
                            lbl_pad.to(model_device),
                            use_logits_to_keep=use_ltk,
                        )
                    if not torch.isfinite(raw_loss):
                        raise RuntimeError(f"Non-finite QLoRA loss at epoch {ep}, window {win_idx}")
                    (raw_loss / float(win_size)).backward()
                    running_loss += float(raw_loss.item())
                    if stop_signal["signum"] is not None:
                        opt.zero_grad(set_to_none=True)
                        if (
                            completed_steps > last_local_saved_step
                            and last_step_meta is not None
                            and last_step_trainer_state is not None
                        ):
                            save_qlora_checkpoint_atomic(
                                model,
                                opt,
                                sched,
                                args.out_dir,
                                last_step_meta,
                                last_step_trainer_state,
                                hf_repo=None,
                                hf_prefix=None,
                            )
                            last_local_saved_step = completed_steps
                            last_local_saved_meta = last_step_meta
                        raise SystemExit(128 + int(stop_signal["signum"]))

                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite gradient norm at epoch {ep}, window {win_idx}")
                opt.step()
                sched.step()
                completed_steps += 1
                steps_since_resume += 1
                if completed_steps % 50 == 0:
                    elapsed = time.perf_counter() - training_start
                    sec_per = elapsed / max(1, steps_since_resume)
                    print(f"[QLoRA ETA] step={completed_steps}/{total_opt_steps} elapsed_s={elapsed:.1f} remaining_s={sec_per * (total_opt_steps - completed_steps):.1f}", flush=True)
                opt.zero_grad(set_to_none=True)

                if (win_idx + 1) % 10 == 0 or (win_idx + 1) == len(windows):
                    print(
                        f"[QLoRA Ep {ep}/{args.epochs} Step {win_idx + 1}/{len(windows)}] "
                        f"avg_loss={running_loss / max(1, cursor):.4f} lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

                is_ep_end = (win_idx + 1) == len(windows)
                if not is_ep_end:
                    step_meta = {
                        **expected_ckpt_meta,
                        "completed_steps": completed_steps,
                        "total_opt_steps": total_opt_steps,
                        "epoch": ep,
                        "next_win_idx": win_idx + 1,
                    }
                    step_trainer_state = {
                        "epoch": ep,
                        "next_win_idx": win_idx + 1,
                        "completed_steps": completed_steps,
                        "running_loss": running_loss,
                        "loss_log": list(loss_log),
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state_all": (torch.cuda.get_rng_state_all() if use_cuda_amp else None),
                    }
                    last_step_meta = step_meta
                    last_step_trainer_state = step_trainer_state

                    need_hf_push = bool(hf_repo and hf_prefix) and (
                        (hf_push_every <= 0 and ckpt_every > 0 and completed_steps % ckpt_every == 0)
                        or (hf_push_every > 0 and (completed_steps - last_hf_pushed_step) >= hf_push_every)
                    )
                    need_local_save = (ckpt_every > 0 and completed_steps % ckpt_every == 0) or need_hf_push
                    if need_local_save:
                        save_qlora_checkpoint_atomic(
                            model,
                            opt,
                            sched,
                            args.out_dir,
                            step_meta,
                            step_trainer_state,
                            hf_repo=None,
                            hf_prefix=None,
                        )
                        last_local_saved_step = completed_steps
                        last_local_saved_meta = step_meta
                    if need_hf_push and last_local_saved_step > last_hf_pushed_step and last_local_saved_meta is not None:
                        if push_qlora_checkpoint_to_hf(
                            args.out_dir / "checkpoint_latest",
                            last_local_saved_meta,
                            hf_repo,
                            hf_prefix,
                        ):
                            last_hf_pushed_step = last_local_saved_step
                    if stop_signal["signum"] is not None:
                        if completed_steps > last_local_saved_step:
                            save_qlora_checkpoint_atomic(
                                model,
                                opt,
                                sched,
                                args.out_dir,
                                step_meta,
                                step_trainer_state,
                                hf_repo=None,
                                hf_prefix=None,
                            )
                            last_local_saved_step = completed_steps
                            last_local_saved_meta = step_meta
                        raise SystemExit(128 + int(stop_signal["signum"]))

            mean_ep = running_loss / max(1, len(batch_starts))
            loss_log.append(mean_ep)
            print(f"[QLoRA Epoch {ep}/{args.epochs}] loss={mean_ep:.4f}", flush=True)
            ep_dir = args.out_dir / f"adapter_epoch{ep}"
            model.save_pretrained(str(ep_dir))
            if ep < int(args.epochs):
                ep_meta = {
                    **expected_ckpt_meta,
                    "completed_steps": completed_steps,
                    "total_opt_steps": total_opt_steps,
                    "epoch": ep + 1,
                    "next_win_idx": 0,
                }
                ep_trainer_state = {
                    "epoch": ep + 1,
                    "next_win_idx": 0,
                    "completed_steps": completed_steps,
                    "running_loss": 0.0,
                    "loss_log": list(loss_log),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state_all": (torch.cuda.get_rng_state_all() if use_cuda_amp else None),
                }
                last_step_meta = ep_meta
                last_step_trainer_state = ep_trainer_state
                save_qlora_checkpoint_atomic(
                    model,
                    opt,
                    sched,
                    args.out_dir,
                    ep_meta,
                    ep_trainer_state,
                    hf_repo=None,
                    hf_prefix=None,
                )
                last_local_saved_step = completed_steps
                last_local_saved_meta = ep_meta
                if hf_repo and hf_prefix:
                    if push_qlora_checkpoint_to_hf(
                        args.out_dir / "checkpoint_latest",
                        ep_meta,
                        hf_repo,
                        hf_prefix,
                    ):
                        last_hf_pushed_step = completed_steps
                if stop_signal["signum"] is not None:
                    raise SystemExit(128 + int(stop_signal["signum"]))
    except BaseException as exc:
        latest_dir = args.out_dir / "checkpoint_latest"
        if (
            hf_repo
            and hf_prefix
            and last_local_saved_step > last_hf_pushed_step
            and last_local_saved_meta is not None
            and (latest_dir / "checkpoint_meta.json").is_file()
        ):
            print(
                f"[QLoRA Emergency Sync] Flushing saved checkpoint_latest "
                f"(step {last_local_saved_step}/{total_opt_steps}) to private HF on {type(exc).__name__}...",
                flush=True,
            )
            if push_qlora_checkpoint_to_hf(latest_dir, last_local_saved_meta, hf_repo, hf_prefix):
                last_hf_pushed_step = last_local_saved_step
        raise
    finally:
        for sig, prev in prev_sig_handlers.items():
            signal.signal(sig, prev)

    peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda_amp else 0.0
    adapter_dir = save_qlora_artifacts(
        model,
        args.out_dir,
        {
            "post_negative_stage1_gate_opt_in": post_negative_stage1_gate_opt_in,
            "test_donor": args.test_donor,
            "bundle_sha256": bundle_sha,
            "examples_sha256": examples_sha256,
            "model_id": args.model_id,
            "revision": args.revision,
            "target_format": "eq_m8_interleaved_top_abs_with_majority_tail",
            "loss_weighting": "equal_microbatch_mean_token_ce",
            "use_logits_to_keep": bool(use_ltk),
            "n_examples": int(len(examples)),
            "n_skipped_empty_target": int(n_empty_target),
            "prompt_len_min_max": [int(min(prompt_lens)), int(max(prompt_lens))],
            "target_len_min_max": [int(min(target_lens)), int(max(target_lens))],
            "total_len_min_max": [int(min(total_lens)), int(max(total_lens))],
            "max_seq_len": int(args.max_seq_len),
            "lora_r": int(args.lora_r),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "grad_accum": int(args.grad_accum),
            "lr": float(args.lr),
            "min_abs_res": float(args.min_abs_res),
            "max_target_genes": int(args.max_target_genes),
            "peak_vram_gb": peak_vram_gb,
            "loss_curve": loss_log,
        },
    )
    print(f"Saved fold-local Stage-1 QLoRA adapter to {adapter_dir} (peak_vram={peak_vram_gb:.2f} GB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Adapt CellGemma Stage-2 ExpressionDecoder or Stage-1 QLoRA on OP3.")
    ap.add_argument("--frozen-gate-summary", type=Path, default=None)
    ap.add_argument("--allow-negative-stage1-gate", action="store_true")
    ap.add_argument("--allow-missing-frozen-gate-for-tests", action="store_true")
    ap.add_argument("--allow-unverified-bundle", action="store_true")
    ap.add_argument("--mode", type=str, required=True, choices=["decoder", "qlora"])
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--test-donor", type=str, required=True, choices=["Donor 1", "Donor 2", "Donor 3"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-stage1-jsonl", "--stage1-jsonl", type=Path, default=None)
    ap.add_argument("--decoder-train-source", choices=["ground_truth", "generated"], default=None)
    ap.add_argument("--decoder-loss", choices=["asymmetric_eq_m10", "mse"], default="asymmetric_eq_m10")
    ap.add_argument("--decoder-epochs", type=int)
    ap.add_argument("--decoder-lr", type=float)
    ap.add_argument("--decoder-batch-size", type=int)
    ap.add_argument("--eval-oracle-gt", action="store_true")
    ap.add_argument("--expected-lora-adapter", type=Path, default=None)
    ap.add_argument("--allow-unverified-train-jsonl", action="store_true")
    ap.add_argument("--model-id", type=str, default=MODEL_ID)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--attn-implementation", type=str, default="sdpa")
    ap.add_argument("--conflict-policy", type=str, default="first_wins", choices=["first_wins", "allow_overwrite"])
    ap.add_argument("--allow-partial-train", action="store_true")
    ap.add_argument("--pretokenize-only", action="store_true")
    ap.add_argument("--vram-smoke-test", action="store_true")
    ap.add_argument("--checkpoint-every-steps", type=int, default=16, help="Save resumable QLoRA checkpoint every K optimizer steps (0=disable).")
    ap.add_argument("--hf-push-every-steps", type=int, default=0, help="Push checkpoint_latest to private HF every M optimizer steps (0 = push on every saved checkpoint).")
    ap.add_argument("--resume-from-checkpoint", action="store_true", help="Resume QLoRA from <out-dir>/checkpoint_latest if valid.")
    ap.add_argument("--hf-checkpoint-repo", type=str, default=None, help="Optional private HF repo ID for mid-run QLoRA checkpoints.")
    ap.add_argument("--hf-checkpoint-prefix", type=str, default=None, help="Optional path_in_repo prefix for mid-run QLoRA checkpoints.")
    ap.add_argument("--epochs", type=int, default=None, help="Defaults: 1 (decoder) / 2 (qlora).")
    ap.add_argument("--batch-size", type=int, default=None, help="Defaults: 4096 (decoder) / 1 (qlora).")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="Defaults: 1e-3 (decoder) / 2e-4 (qlora).")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--min-abs-res", type=float, default=0.05)
    ap.add_argument("--max-target-genes", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "decoder":
        args.decoder_train_source = args.decoder_train_source or ("generated" if args.train_stage1_jsonl else "ground_truth")
        args.epochs = args.decoder_epochs if args.decoder_epochs is not None else (args.epochs if args.epochs is not None else 1)
        args.batch_size = args.decoder_batch_size if args.decoder_batch_size is not None else (args.batch_size if args.batch_size is not None else 4096)
        args.lr = args.decoder_lr if args.decoder_lr is not None else (args.lr if args.lr is not None else 1e-3)
    else:
        if args.epochs is None:
            args.epochs = 2
        if args.batch_size is None:
            args.batch_size = 1
        if args.lr is None:
            args.lr = 2e-4

    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1 or args.lr <= 0:
        raise ValueError("Invalid training hyperparameters: epochs/batch_size/grad_accum must be >=1 and lr > 0.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.mode == "decoder":
        train_decoder_mode(args)
    else:
        train_qlora_mode(args)


if __name__ == "__main__":
    main()
